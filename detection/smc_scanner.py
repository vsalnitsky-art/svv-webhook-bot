"""
Smart Money Scanner v1.1 — Background watchlist scanner with Telegram alerts.

For each symbol in the user's watchlist:
  1. Fetches 15m klines (300 bars) every 60 seconds
  2. Runs SMC structure detection TWICE:
     - On all bars (including the live unclosed one) → cached for chart display
     - On closed bars only (live bar dropped) → used for alert detection
  3. Compares against last detected event ID to find newly formed events
  4. Sends Telegram alert based on user's chosen alert mode

Why two passes?
  Pine `alertcondition()` defaults to fire once per bar close. A BOS/CHoCH that
  forms intra-bar but later "un-forms" before close would otherwise produce
  a false alert. Detecting on closed bars only prevents this. The chart still
  shows live structure for visual feedback.

Alert modes:
  'choch'       — Alert on every new CHoCH
  'choch_bos'   — Alert only when CHoCH is followed by a BOS in the same direction
  'choch_or_bos'— Alert on EITHER: the fresh CHoCH itself, OR its later
                  BOS confirmation (union of the two modes above; never a
                  standalone BOS without a preceding CHoCH)

Settings persisted in DB:
  smc_watchlist:    list of symbols
  smc_settings:     {alert_mode, interval_secs, enabled, telegram_alerts}

Uses MarketData (Binance → OKX → Bybit fallback) for klines.
"""

import sys
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional


ENTRY_LEVEL_MAX_DEV_PCT = 2.0


def entry_level_ok(level, live, max_dev_pct: float = ENTRY_LEVEL_MAX_DEV_PCT) -> bool:
    """Чи можна входити за РІВНЕМ події структури (ЧИСТА функція).

    Свіжий BOS/CHoCH ламає рівень біля поточної ціни, тож рівень ≈ ціна.
    Далеко від ціни → подія історична, і вхід за нею — вигадана ціна.
    Немає живої ціни → перевіряти нічим, рівень лишаємо (fail-open).
    """
    try:
        level = float(level or 0); live = float(live or 0)
    except (TypeError, ValueError):
        return True
    if level <= 0 or live <= 0:
        return True
    return abs(level / live - 1.0) * 100.0 <= max_dev_pct


_MM_GATE_TAG = {'new': ('🧮VSV-Trend', '🧮 VSV-Trend'),
                'old': ('🧮VSV-монітор', '🧮 VSV-МОНІТОР'),
                # ⚡ VSV-CTR (вимога 15.10) — та сама умова, книга STC 1H+4H.
                'ctr': ('⚡VSV-CTR', '⚡ VSV-CTR'),
                # 🔮 VSV-Local (вимога 15.10) — книга Forecast 1H+4H.
                'fc': ('🔮VSV-Local', '🔮 VSV-LOCAL'),
                # 🧭 VSV-Pull (вимога 20.10) — книга скану ліквідності «куди тягне».
                'pull': ('🧭VSV-Pull', '🧭 VSV-PULL'),
                # 🧠 VSV-Decision (вимога 22.10) — книга вердиктів банера Decision.
                'dec': ('🧠VSV-Decision', '🧠 VSV-DECISION'),
                # 🧩 VSV-Готовність (вимога 25.10) — книга SMC-«Готовності».
                'rdy': ('🧩VSV-Готовність', '🧩 VSV-ГОТОВНІСТЬ'),
                # 🔔 VSV-SBR (вимога 29.10) — книга сигналів Session Band Reversal.
                'sbr': ('🔔VSV-SBR', '🔔 VSV-SBR')}


def mm_gate_decide(view, side, need_banner: bool = False, book: str = 'new',
                   need_strength: bool = False, need_coin: bool = True):
    """🧮 ЧИСТЕ правило воріт «Через VSV-Trend» / «Через VSV-МОНІТОР».

    `view` — `FuelFilterDaemon.mm_gate_view(symbol, book)`; `book` = 'new'
    (🧮 VSV-Trend, Новий VSV) | 'old' (🧮 VSV-монітор, VSV LiQ). Правило одне.
    → `(applies, ok, chip, reason)`:
      • `applies=False` — блок вимкнено / недоступний: умова не діє;
      • інакше сигнал проходить, лише коли монета стоїть у «Списку монет»
        блоку у вкладці ТОГО Ж напрямку, що й сигнал (LONG → вкладка LONG);
      • `need_banner=True` («за банером …», деф. ВИМК) — ще й банер блоку
        мусить мати напрямок і збігатися з боком сигналу.
    ⚠️ Монети немає в знімку → НЕ проходить: «невідомо» ≠ «за напрямком».
      • `need_strength=True` (`mm_gate_strength`, деф. ВИМК, вимога 12.10) —
        ще й сила монети ≥ порогу «Сила ≥» ЇЇ вкладки (`view['str_min']`),
        тобто монета мусить бути ВИДИМА в таблиці. Поріг 0 = фільтр вкладки
        не задіяно → умова не діє.
      • `need_coin=False` — ЛИШЕ «за банером …» (вимога 17.11: чекбокс банера
        працює й без «Через …»): судимо лише напрямок банера блоку, таблицю
        («Список монет») не питаємо.
    """
    side = str(side or '').upper()
    tag, name = _MM_GATE_TAG.get(book, _MM_GATE_TAG['new'])
    v = view if isinstance(view, dict) else {}
    if not v or not v.get('on'):
        return False, True, '', ''
    if v.get('stale'):
        # 🔒 Бар щойно закрився, а стан блоку ще не оновлено (кейс OKBUSDT
        # 31.10) — судити за старим означало б пропустити сигнал проти
        # щойно зміненого напрямку. «Невідомо» ≠ «за напрямком».
        return (True, False, f'{tag}[оновлюється після закриття бару]:✗',
                f'{name}: бар щойно закрився, стан ще не оновлено — сигнал не '
                f'пропускаємо за старими даними')
    b = v.get('dir')
    c = v.get('coin')
    ua = {'LONG': 'LONG', 'SHORT': 'SHORT', 'FLAT': '⚖ Рівновага'}
    bn = f' · банер {b or "⚖"}' if need_banner else ''
    if need_banner:
        if b not in ('LONG', 'SHORT'):
            return (True, False, f'{tag}[банер ⚖]:✗',
                    f'{name}: банер без напрямку (⚖) — сигнал не пропускаємо')
        if b != side:
            return (True, False, f'{tag}[банер {b}]:✗',
                    f'{name}: банер {b}, а сигнал {side}')
    if not need_coin:
        return True, True, f'{tag}[банер {b}]:✓', ''
    if c is None:
        return (True, False, f'{tag}[монети немає в списку{bn}]:✗',
                f'{name}: монети немає у «Списку монет» (VSV ще невідомий)')
    if c != side:
        return (True, False, f'{tag}[вкладка {ua.get(c, c)}{bn}]:✗',
                f'{name}: монета у вкладці «{ua.get(c, c)}», а сигнал {side}')
    thr = int(v.get('str_min') or 0) if need_strength else 0
    if thr > 0:
        st = int(v.get('strength') or 0)
        if st < thr:
            return (True, False, f'{tag}[вкладка {c} · сила {st}%<{thr}%{bn}]:✗',
                    f'{name}: сила монети {st}% нижча за поріг вкладки «Сила ≥ {thr}%» '
                    f'— у таблиці її не видно')
    # 🧠 «Вердикт ≥» блоку VSV-Decision (вимога 22.10) — та сама умова
    # «монету ВИДНО в таблиці», що й поріг «Сила ≥» вкладки.
    vmin = str(v.get('verdict_min') or '') if need_strength else ''
    _vr = {'poor': 1, 'marginal': 2, 'good': 3}
    _vu = {'poor': 'СЛАБКИЙ', 'marginal': 'СЕРЕДНІЙ', 'good': 'СИЛЬНИЙ'}
    if _vr.get(vmin, 0) > 0:
        vv = str(v.get('verdict') or '')
        if _vr.get(vv, 0) < _vr[vmin]:
            return (True, False,
                    f'{tag}[вкладка {c} · вердикт {_vu.get(vv, "—")}<{_vu[vmin]}{bn}]:✗',
                    f'{name}: вердикт монети {_vu.get(vv, "немає")} нижчий за фільтр '
                    f'«Вердикт ≥ {_vu[vmin]}» — у таблиці її не видно')
    if thr > 0:
        return True, True, f'{tag}[вкладка {c} · сила {st}%≥{thr}%{bn}]:✓', ''
    return True, True, f'{tag}[вкладка {c}{bn}]:✓', ''


# 🧮 ЗАГАЛЬНІ VSV-ВОРОТА (вимога 09.10) — для ВСІХ сигналів, усі деф. ВИМК.
# (ключ тумблера, ключ «за банером», книга)
MM_GATES = (('mm_gate_enabled', 'mm_gate_banner', 'new'),
            ('mmo_gate_enabled', 'mmo_gate_banner', 'old'),
            # ⚡ «Через VSV-CTR» (+ «за банером VSV-CTR»), вимога 15.10, деф. ВИМК.
            ('mmc_gate_enabled', 'mmc_gate_banner', 'ctr'),
            # 🔮 «Через VSV-Local» (+ «за банером»), вимога 15.10, деф. ВИМК.
            ('mmf_gate_enabled', 'mmf_gate_banner', 'fc'),
            # 🧭 «Через VSV-Pull» (+ «за банером»), вимога 20.10, деф. ВИМК.
            ('mmp_gate_enabled', 'mmp_gate_banner', 'pull'),
            # 🧠 «Через VSV-Decision» (+ «за банером»), вимога 22.10, деф. ВИМК.
            ('mmd_gate_enabled', 'mmd_gate_banner', 'dec'),
            # 🧩 «Через VSV-Готовність» (+ «за банером»), вимога 25.10, деф. ВИМК.
            ('mmr_gate_enabled', 'mmr_gate_banner', 'rdy'),
            # 🔔 «Через VSV-SBR» (+ «за банером»), вимога 29.10, деф. ВИМК.
            ('mms_gate_enabled', 'mms_gate_banner', 'sbr'))


def mm_gates_active(settings):
    """Які VSV-ворота увімкнено → `[(book, need_banner)]` (ЧИСТА). Діють на
    ВСІ сигнали однаково — окремого винятку для 🆕 Новий OB більше немає."""
    settings = settings or {}
    return [(book, bool(settings.get(bk, False)))
            for ek, bk, book in MM_GATES if settings.get(ek, False)]


def mm_gates_plan(settings):
    """`[(book, need_banner, need_coin)]` у порядку MM_GATES (ЧИСТА).
    «Через …» → таблиця (+ банер, якщо позначено); лише «за банером …»
    (вимога 17.11, чекбокс розблоковано) → лише напрямок банера блоку."""
    settings = settings or {}
    out = []
    for ek, bk, book in MM_GATES:
        g, b = bool(settings.get(ek, False)), bool(settings.get(bk, False))
        if g:
            out.append((book, b, True))
        elif b:
            out.append((book, True, False))
    return out


def liq_gate_decide(on, row, side):
    """💧 ЧИСТЕ правило воріт «Через Сканер ліквідності» (вимога 01.10).

    ОКРЕМА перевірка зі своїм тумблером (`liq_gate_enabled`, деф. ВИМК),
    незалежна від «🧮 Через VSV-Trend». → `(applies, ok, chip, reason)`:
      • `on=False` — 💧 Сканер ліквідності вимкнено / недоступний: його
        таблиці немає, тож умова НЕ діє (fail-open — інакше вимкнений сканер
        тихо зупинив би ВСІ сигнали);
      • інакше сигнал проходить, лише коли монета Є в таблиці Сканера і її
        рядок зібрано в ТОЙ САМИЙ бік, що й сигнал.
    """
    side = str(side or '').upper()
    if not on:
        return False, True, '', ''
    if not row:
        return (True, False, '💧Сканер[монети немає в таблиці]:✗',
                '💧 Сканер ліквідності: монети немає в його таблиці')
    r_side = str((row or {}).get('side') or '').upper()
    if r_side != side:
        return (True, False, f'💧Сканер[таблиця {r_side or "?"}]:✗',
                f'💧 Сканер ліквідності: таблицю зібрано під {r_side or "?"}, '
                f'а сигнал {side}')
    _m = row.get('mass_pct')
    _mt = f' · маса {_m}%' if _m is not None else ''
    return True, True, f'💧Сканер[{r_side}{_mt}]:✓', ''


def _liq_gate_row(symbol):
    """Читання таблиці 💧 Сканера для воріт → `(on, row)`. Немає рушія / збій
    → `(False, None)` (умова не діє). ЛИШЕ памʼять рушія, жодного запиту."""
    try:
        from detection.liq_hunter import get_liq_hunter
        lh = get_liq_hunter()
        if lh is None:
            return False, None
        on = bool((lh.get_settings() or {}).get('enabled'))
        return on, (lh.row_for(symbol) if on else None)
    except Exception:
        return False, None


def _mm_gate_view(symbol, book: str = 'new'):
    """Читання блоку VSV для воріт; немає FF / збій → `{}` (умова не діє)."""
    try:
        from detection.fuel_filter import get_fuel_filter
        ff = get_fuel_filter()
        if ff is None or not hasattr(ff, 'mm_gate_view'):
            return {}
        if book == 'new':
            return ff.mm_gate_view(symbol) or {}
        try:
            return ff.mm_gate_view(symbol, book=book) or {}
        except TypeError:
            return {}               # старіший fuel_filter — умова не діє
    except Exception:
        return {}


def _dg_mod():
    """🚦 Модуль воріт напрямку (`direction_gate`) — з кешем на рівні модуля.

    ⚠️ Чому не просто `from detection import direction_gate` у місці виклику:
    ЛЮБИЙ імпорт підмодуля виконує `detection/__init__.py`, а той тягне за собою
    `sleeper_scanner → core → pybit`, тобто ПІВПРОЄКТУ. У проді це нешкідливо
    (пакет уже завантажено), але сканер навмисно вміє вантажитись САМОСТІЙНО —
    саме так його беруть ізольовані тести. Прямий пакетний імпорт зламав
    `test_ob_choch_only.py` і `test_signal_gate_unified.py` на рівному місці.
    Тому: спершу звичайний шлях, а якщо пакет недоступний — вантажимо СУСІДНІЙ
    файл напряму (у `direction_gate` немає жодної важкої залежності).
    """
    return _sibling_mod('direction_gate', '_DG_CACHE')


def _sibling_mod(name: str, cache_key: str):
    """Завантажити СУСІДНІЙ модуль `detection/<name>.py` безпечно для тестів.

    Та сама причина, що в `_dg_mod` (див. докстрінг вище): звичайний пакетний
    імпорт тягне `detection/__init__.py` → `pybit`. Тому спершу звичайний шлях,
    а при невдачі — файл напряму. Працює ЛИШЕ для модулів без важких
    залежностей (`direction_gate`, `ob_alert`).
    """
    m = globals().get(cache_key)
    if m is not None:
        return m
    try:
        import importlib
        m = importlib.import_module(f'detection.{name}')   # звичайний шлях (прод)
    except Exception:
        import importlib.util as _ilu, os as _os
        _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                           f'{name}.py')
        _spec = _ilu.spec_from_file_location(f'detection.{name}', _p)
        m = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(m)
    globals()[cache_key] = m
    return m


def _dirstat_mod():
    """🧭 Журнал точності напрямку Пружини — ОДИН екземпляр на процес
    (сканер і 🔭 скан пишуть в один журнал), тому реєструємо в sys.modules."""
    import sys as _sys
    m = _sys.modules.get('detection.spring_dirstat')
    if m is not None:
        return m
    m = _sibling_mod('spring_dirstat', '_SPRDIR_MOD')
    _sys.modules.setdefault('detection.spring_dirstat', m)
    return _sys.modules['detection.spring_dirstat']


def _oba_mod():
    """🆕 Модуль алерту «новий OB» (`ob_alert`) — чисті функції, кеш на модулі."""
    return _sibling_mod('ob_alert', '_OBA_CACHE')


def _lh_mod():
    """💧 Сканер ліквідності — ЖИВИЙ модуль (той, що тримає синглтон).

    ⚠️ ТУТ НЕ МОЖНА користуватись `_sibling_mod`: він при невдачі вантажить
    файл НАПРЯМУ, а це ОКРЕМИЙ обʼєкт модуля з власним `_instance = None` —
    сканер мовчки вирішив би, що сканера немає, і шлях «VOB + таблиця» тихо не
    працював би. Тому лише вже завантажений модуль або звичайний імпорт;
    не вийшло — чесно None (шлях просто не спрацює).
    """
    import sys as _sys
    m = _sys.modules.get('detection.liq_hunter')
    if m is not None:
        return m
    try:
        import importlib
        return importlib.import_module('detection.liq_hunter')
    except Exception:
        return None



# Defaults
# Пауза МІЖ циклами. Сам цикл тепер швидкий (паралельний префетч),
# тож тримаємо коротку паузу — щоб перевірка йшла майже безперервно
# і жоден VOB не губився між проходами. Мінімум у валідації — 5с.
DEFAULT_INTERVAL_SECS = 10
DEFAULT_ALERT_MODE = 'choch'  # 'choch' or 'choch_bos'

# Signal recency window (minutes). A CHoCH/BOS must be no older than this to
# fire an alert / forward to TM. Set to 0 = OFF (no age restriction — every
# new structure event can fire regardless of how old it is). Default OFF per
# user request: the 30-min hardcoded window was silently dropping valid BOS
# confirmations on slower pairs / higher timeframes where bars are 15m+.
DEFAULT_RECENCY_MINUTES = 0   # 0 = off (no recency filter)
ALLOWED_RECENCY_MINUTES = (0, 30, 60, 120)
# 🛑 TF джерела «🛑 SL з 1H OB» — СПРАВЖНІЙ 1h, незалежно від TF воріт
# (`ob_filter_timeframe`). Сканер тримає рядок `sob_smc_ob_state` на цьому TF.
SL_SOURCE_TF = '1h'
SPRING_TF = '1h'   # 🌀 «Пружина» — TF аналізу заряду (spring_coil.TF)
# 🏷 Позначка «останній OB 4H» у таблицях ВІДКРИТИХ УГОД (вимога 12.10).
# Рахується тим самим `_ob_on_htf`, що дає рядок «OB 4H» в алерті 🆕 Новий OB,
# і кешується до закриття 4h-бару → ~1 запит на монету раз на 4 год.
OB_MARK_TF = '4h'
KLINES_LIMIT = 3000          # bars to fetch per scan via paginated API.
                              # 3000 × 15m = ~31 days. Larger lookback gives
                              # the SMC structure detector enough history to
                              # stabilize trend state — matches what TV does
                              # by default. Tested against TV ZECUSDT.P: 1000
                              # bars produced a different CHoCH/BOS sequence
                              # because of insufficient warmup; 3000+ converges.
DEFAULT_TIMEFRAME = '5m'      # default timeframe
DEFAULT_INTERNAL_SIZE = 5     # default Pine Internal Structure size
MAX_WATCHLIST = 100
SPRX_SIGNAL_CAP = 40   # 📡 скільки монет 🔭 скан-таблиці сканер сигналів веде понад WATCHLIST (15.11)

# Allowed timeframes (Binance format)
ALLOWED_TIMEFRAMES = ['1m', '3m', '5m', '15m', '30m', '1h', '4h']
ALLOWED_HTF_METHODS = ['EMA Cross', 'EMA Trend', 'Swing Structure', 'Internal Structure']

# Display labels (uppercase) for UI / Telegram
TIMEFRAME_LABELS = {
    '1m': '1M', '3m': '3M', '5m': '5M', '15m': '15M',
    '30m': '30M', '1h': '1H', '4h': '4H',
}

DB_KEY_WATCHLIST = 'smc_watchlist'
# ➕ 30.12: монети, стабільно в плюсі на архіві бірж (обидві половини року).
WL_SEED_3012 = ('BTWUSDT', 'USELESSUSDT', 'MONUSDT', 'GRASSUSDT', 'BATUSDT',
                'CAPUSDT', 'XTZUSDT', 'UBUSDT', 'FFUSDT')
WL_SEED_KEY = 'smc_wl_seed_3012'
DB_KEY_WATCHLIST_SOURCES = 'smc_watchlist_sources'
# Per-coin metadata for the Tickr auto-pipeline: {symbol: {ts, score}}.
# Only tickr-sourced coins carry meta (added_ts for the 24h TTL, plus the
# opportunity score at add-time, used for lowest-score eviction). Manual
# coins have no meta — they never expire.
DB_KEY_WATCHLIST_META = 'smc_watchlist_meta'
DB_KEY_TRADEABLE = 'smc_tradeable'   # subset of watchlist that's tradeable
DB_KEY_SETTINGS = 'smc_settings'
DB_KEY_STATE = 'smc_last_events'   # tracks last seen event per symbol
DB_KEY_SIGNALS_PREFIX = 'smc_signals_'   # per-symbol: smc_signals_BTCUSDT, etc.
DB_KEY_DEDUP_STATE = 'smc_dedup_state_v1'  # authoritative per-symbol dedup gate state
# 🔢 Стан VOB-нумерації («1 результативний сигнал на 1H-OB»). БЕЗ персисту кожен
# рестарт обнуляв лічильник і «епоху», тож бот міг ВДРУГЕ відкрити угоду на тому
# самому 1H-OB, а UI завжди показував «VOB 0 · чекаємо #1».
DB_KEY_VOB_STATE = 'smc_vob_state_v1'
# 🆕 Опрацьовані OB-блоки на TF воріт (щоб рестарт НЕ переоголошував поточний
# блок кожної монети як «новий» — це СТАН, а не подія).
DB_KEY_OB_ALERT = 'smc_ob_alert_v1'
DB_KEY_TRENDS_STATE = 'smc_trends_state_v1'  # last-known trend dot per symbol (restart cache)
# ▲/▼ Volumized-тренд watchlist — останній відомий стан (рестарт-кеш ПОКАЗУ).
DB_KEY_VOL_TRENDS_STATE = 'smc_vol_trends_state_v1'
VOL_TRENDS_RESTORE_MAX_AGE = 6 * 3600   # старший знімок після рестарту не показуємо
# 🏷 OB 4H по монетах — знімок для рестарту: позначка + сирий блок + момент
# закриття 4h-бару, до якого блок фізично не може змінитись (детекція по
# закритих барах). Старші за два 4h-бари позначки не показуємо.
DB_KEY_OB_MARK_STATE = 'smc_ob_mark_state_v1'
OB_MARK_RESTORE_MAX_AGE = 8 * 3600
# 💾 Похідні від скану (PD-зона до закриття бару) — див. `_persist_derived_state`.
DB_KEY_DERIVED_STATE = 'smc_derived_state_v1'
# 🌀 Поля `_spring_stats`, що переживають рестарт (накопичувальні лічильники
# воріт + останній перерахунок); `tick_*` — ознака живого скану, не зберігаємо.
SPRING_STATS_KEEP = ('calc_at', 'calc_n', 'calc_bar', 'pass', 'block', 'nodata',
                     'since', 'last')
SIGNALS_PERSIST_LIMIT = 50         # max signals stored per symbol

DEFAULT_SETTINGS = {
    'enabled': True,
    'alert_mode': 'choch_bos',
    'recency_minutes': DEFAULT_RECENCY_MINUTES,   # 0=off, else 30/60/120
    'interval_secs': DEFAULT_INTERVAL_SECS,
    'telegram_alerts': True,
    'swing_size': 50,
    'timeframe': '15m',
    'internal_size': DEFAULT_INTERNAL_SIZE,
    
    # Signal deduplication (Pine "Deduplicate Signals (1 per trend)").
    # When ON: only the FIRST signal in each direction is sent. Subsequent
    # same-direction signals are suppressed until direction flips.
    # User-requested default: True.
    'deduplicate_signals': False,
    # 🔁 Re-fire on fresh structure (default OFF = classic Pine «1 per trend»).
    # When ON, a NEW CHoCH+BOS of the SAME direction is allowed to fire AGAIN —
    # the seen-set + high-water-mark still prevent the SAME bar firing twice, so
    # this only lets the bot act on trend CONTINUATION instead of one-and-done.
    'smc_refire_same_dir': False,
    
    # HTF Bias filter (Pine PRO HTF Bias group + Internal Structure addition)
    'htf_enabled': False,
    'htf_timeframe': '1h',
    'htf_method': 'Internal Structure',
    'htf_ema_fast': 9,
    'htf_ema_slow': 21,
    'htf_ema_trend': 50,
    # 'Internal Structure' method — runs SMC structure detection on HTF and
    # uses the LAST CHoCH event's direction as the trend. Pine "Deduplicate
    # 1 per trend, CHoCH only" semantics: BOS events don't change trend.
    'htf_internal_size': 3,
    
    # === OB FILTER (Pine SMC_PRO_BOT__47_ Order Blocks) ===
    # Independent of HTF Bias filter. When enabled, every signal is gated
    # against the last valid Order Block on `ob_timeframe`:
    #   LONG signal requires last_ob.bias == BULLISH
    #   SHORT signal requires last_ob.bias == BEARISH
    # Missing OB (no BOS/CHoCH yet, or all OBs mitigated) blocks signals
    # in BOTH directions — user explicitly chose hard-block semantics for
    # this filter, identical to how HTF Bias works when no clear bias.
    # The OB itself is computed per-symbol on every scan tick and cached
    # in DB (table sob_smc_ob_state) so chart panel and signal gate share
    # the same source of truth.
    'ob_filter_enabled': False,
    'ob_filter_timeframe': '1h',  # 15m / 30m / 1h / 4h
    # 📐 «1H OB ЛИШЕ З CHoCH» — детектор створює Order Block на ОБИДВІ події
    # структури (`storeOrdeBlock` фаєриться і на BOS, і на CHoCH — це точна
    # Pine-семантика). Різниця змістова:
    #   CHoCH-блок = точка РОЗВОРОТУ (перший блок нової структури);
    #   BOS-блок   = ПРОДОВЖЕННЯ (тренд уже йде і пробиває черговий свінг).
    # Коли УВІМК (дефолт), ворота входу приймають лише CHoCH-створений блок —
    # вхід у точці зміни структури, а не в уже розтягнутому русі.
    # ⚠️ Перевіряється ОСТАННІЙ немітигований блок (детектор зберігає саме
    # його). Тобто «лише з CHoCH» = «поточний блок мусить бути CHoCH-створений»;
    # якщо після нього встиг сформуватись BOS-блок, вхід блокується.
    # ⚠️ Діє ЛИШЕ разом з `ob_filter_enabled` — це уточнення воріт, а не
    # окремий фільтр. На малюнок блоку, SL і такт `vob_one_per_ob` НЕ впливає.
    'ob_filter_choch_only': False,

    # === 🧮 ЗАГАЛЬНІ VSV-ВОРОТА для ВСІХ сигналів (вимога 09.10) ============
    # «Через VSV-Trend» / «Через VSV-МОНІТОР»: сигнал LONG → монета у вкладці
    # LONG «Списку монет» відповідного блоку. «за банером …» додає вимогу,
    # щоб і банер блоку мав той самий напрямок. Усі чотири — деф. ВИМК.
    # Діють, лише коли сам блок увімкнено (fail-open).
    'mm_gate_enabled': False,
    'mm_gate_banner': False,
    'mmo_gate_enabled': False,
    'mmo_gate_banner': False,
    'mmc_gate_enabled': False,
    'mmc_gate_banner': True,
    'mmf_gate_enabled': False,
    'mmf_gate_banner': False,
    'mmp_gate_enabled': False,
    'mmp_gate_banner': False,
    'mmd_gate_enabled': False,
    'mmd_gate_banner': False,
    'mmr_gate_enabled': False,
    'mmr_gate_banner': True,
    'mms_gate_enabled': False,
    'mms_gate_banner': False,
    # ⚑ VSV-ворота враховують поріг «Сила ≥» вкладки (вимога 12.10): сигнал
    # проходить, лише коли монета ВИДИМА у своїй вкладці. Деф. ВИМК.
    'mm_gate_strength': False,
    # 💧 «Через Сканер ліквідності» (вимога 01.10) — ОКРЕМА перевірка: сигнал
    # лише по монеті з таблиці 💧 Сканера, зібраній у той самий бік. Деф. ВИМК.
    'liq_gate_enabled': False,
    # 🌀 «ЧЕРЕЗ ПРУЖИНУ» (вимога 29.10) — ОКРЕМІ ворота, НЕ прив'язані до черг:
    # сигнал проходить, лише коли потенціал монети в бік сигналу ≥ порогу
    # (`spring_coil`, закриті 1h-бари WATCHLIST). Монета без потенціалу не
    # витрачає ресурсів далі (решта фільтрів не рахується). Немає даних →
    # не блокує.
    # 🌀 ГОЛОВНИЙ ТУМБЛЕР «Пружини» (вимога 29.10, деф. УВІМК): ВИМКНЕНО →
    # технологія не працює ЗОВСІМ — не рахується, ворота не діють, таблиця
    # порожня (памʼять чиститься).
    'spring_enabled': True,
    'spring_gate_enabled': True,
    'spring_min_pot': 30,
    # 🔋 ВОРОТА ПО «ЗАРЯДУ» (вимога 07.11): окремо від потенціалу — сигнал
    # проходить, лише коли ЗАРЯД монети (колонка «Заряд», без напрямку) ≥
    # порогу. Тумблер деф. ВИМК: новий фільтр не має мовчки звузити потік
    # (на ринку в русі заряд 2-12, тож 50 різав би майже все).
    'spring_charge_gate_enabled': False,
    'spring_min_charge': 65,
    # 🤖 СИГНАЛИ ШІ (вимога 17.11): розряд ЗАРЯДЖЕНОЇ Пружини → сигнал у ті самі
    # ворота `_signal_allowed`. Рушій — detection/ai_signals.py. Деф. ВИМК:
    # новий тип сигналу не має мовчки розширити потік угод.
    'ai_signal_enabled': False,
    'ai_min_charge': 65,      # «заряджена» = заряд ≥ (65 = 🌀 заряджена)
    # 🧠 графік 15m/1h/4h — частина 🤖 рішення завжди («єдиний мозок» 17.11);
    # окремих тумблерів професійного фільтра / OOS-моделі більше немає.
    'ai_learning_enabled': True,            # champion/challenger на закритих архівах
    # 🌀/🔭 «ЧЕРЕЗ ПРУЖИНУ-WL» і «ЧЕРЕЗ ПРУЖИНУ-СКАН» (вимога 10.11) — як
    # «🔔 Через VSV-SBR»: монета у вкладці свого боку таблиці (+ за бажанням
    # банер «Куди накручено» того самого боку). Усі деф. ВИМК.
    'sprw_gate_enabled': True,
    'sprw_gate_banner': False,
    'sprx_gate_enabled': True,
    'sprx_gate_banner': False,
    # 📡 Сканер сигналів веде ще й монети таблиці «🔭 Пружина — скан біржі»
    # (вимога 15.11: «Сигнали не проходять через "Пружина — скан біржі"»).
    # Деф. УВІМК: без цього монети таблиці не дають ЖОДНОГО сигналу.
    'sprx_scan_signals': True,
    # ⚖ ВОРОТА ЗА БАНЕРОМ «SMC Forecast» (вимога 11.11): банер 🔭 скану
    # (Binance) LONG → пропускаємо LONG-сигнали, SHORT → SHORT; ⚖ → нічого.
    # Окремо — банер 🌀 WATCHLIST (Bybit). Незалежні від таблиць. Деф. ВИМК.
    'spbx_gate_enabled': False,
    'spbw_gate_enabled': False,

    # === 🆕 АЛЕРТ «НОВИЙ OB НА ГРАФІКУ» (вимога 09.09) ===================
    # «Моментальна реакція на появу на графіку нового OB 1H і моментальна
    # відправка повідомлення в Лог роботи бота про появу нового OB в який саме
    # час і поточна ціна монети» + «який на даний момент останній і актуальний
    # OB 4H і також записати цю інформацію».
    #
    # ⚠️ Це ЛИШЕ ПОВІДОМЛЕННЯ. Ворота входу (`ob_filter_*`), такт
    # `vob_one_per_ob` і джерела Manual SL читають ТОЙ САМИЙ рядок БД і
    # поводяться РІВНО як раніше — алерт нічого не дозволяє й не блокує.
    # TF беремо з `ob_filter_timeframe` (тобто «той OB, що зазначено в
    # налаштуваннях»), окремого TF НЕ заводимо: два джерела розійшлись би.
    'ob_alert_enabled': False,
    # Старший TF, який дописуємо в те саме повідомлення. Порожньо = не питати.
    # Рахується ЛИШЕ в момент події (кілька разів на добу), а не щоцикл.
    'ob_alert_htf': '1h',
    # 🆕 ДРУГИЙ TF = ВИМОГА ЗБІГУ (вимога користувача 10.09).
    # УВІМК (дефолт): подія «новий OB» вважається такою, що СТАЛАСЬ, лише коли
    # напрямки ОСНОВНОГО (`ob_filter_timeframe`) і СТАРШОГО (`ob_alert_htf`) TF
    # ЗІЙШЛИСЬ. ВИМК: ідуть ВСІ нові OB основного TF, старший не питаємо
    # взагалі (ні запиту, ні рядка 4H у повідомленні).
    # ⚠️ Тумблер ОКРЕМО від самого TF: інакше «вимкнути при нагоді» стирало б
    # вибір користувача (той самий принцип, що чекбокс+TF в OB-фільтрі).
    'ob_alert_htf_enabled': True,
    # 🔁 Deduplicate Signals (1 per trend) ДЛЯ НОВОГО OB. Той самий напрямок у
    # ТІЙ САМІЙ комбінації TF глушиться; перебити може лише ПРОТИЛЕЖНИЙ.
    'ob_alert_dedup': True,
    # 📨 Чи йде 🆕 Новий OB у ТОРГІВЛЮ як окремий ТИП СИГНАЛУ (через ті самі
    # спільні ворота `_signal_allowed` → `tm.on_signal(opened_by='ob_alert')`).
    # ⚠️ Дефолт OFF — новий тип сигналу не має мовчки розширити потік угод на
    # робочій установці (та сама причина, що у `vob_alert_enabled`).
    'ob_alert_signal': False,
    # 📐 Які блоки вважаються «🆕 Новим OB» (вимога 30.09): 'both' — CHoCH і
    # BOS (стара поведінка), 'choch' — лише CHoCH-блоки (розворот).
    'ob_alert_tags': 'choch',
    # Вікно свіжості в секундах, 0 = АВТО = один бар `ob_filter_timeframe`.
    # Старший за вікно блок «щойно» не зʼявився → беремо за базу молча.
    'ob_alert_max_lag_sec': 0,

    # === 💧 Liquidity Filter (окремий незалежний фільтр) ===
    # Пропускає сигнал ЛИШЕ якщо ліквідність У БІК УГОДИ ≥ порогу.
    # Джерело — ТОЙ САМИЙ `liq_scan.scan_one`, що живить сторінку 📡 Tickr:
    # поточний OI розкладається по історії цін → ціни ліквідації → драбина.
    # «У бік угоди» = частка маси, яка ТЯГНЕ ціну туди, куди ми входимо:
    #   LONG  → `above_pct` (маса ВИЩЕ ціни тягне вгору);
    #   SHORT → `below_pct` (маса НИЖЧЕ ціни тягне вниз).
    # 75 означає «щонайменше 75% усієї ліквідності у вікні лежить у наш бік».
    'liq_filter_enabled': False,
    'liq_filter_exchange': 'binance',   # binance / bybit / mexc / bingx
    'liq_filter_bars': 720,             # годин історії (336 = 14 діб)
    'liq_filter_min_pct': 75.0,         # поріг частки у бік угоди
    # ⚠️ Кожна перевірка — 2-3 HTTP до біржі, а ворота кличуться і на сигнал,
    # і на КОЖЕН тік Q4-recheck. Без кешу це сотні запитів за хвилину.
    # Драбина будується з годинних барів і поточного OI, тож 5 хв застарілості
    # ФІЗИЧНО нічого не міняють.
    'liq_filter_ttl_sec': 300,

    # === PD Zone Filter (threshold-based) ===
    # Gates signals based on CURRENT PRICE position within the trailing
    # range. Two configurable thresholds:
    #   long_max_pct  — block LONG  if pos_pct >= this value (default 75%)
    #   short_min_pct — block SHORT if pos_pct <= this value (default 25%)
    #
    # Semantics:
    #   • LONG entries valid in lower portion of range, blocked when
    #     price is too high (≥75% by default — "no buying expensive")
    #   • SHORT entries valid in upper portion of range, blocked when
    #     price is too low (≤25% by default — "no selling cheap")
    #   • Middle zone (25% < pos_pct < 75%) — both LONG and SHORT
    #     allowed, no filter restriction
    #
    # Range is computed Pine-faithfully using `trailing.top`/`bottom`
    # (Pine SMC_PRO_BOT__47_ lines 835-841): the running max/min of
    # high/low from the latest swing pivot to the current bar. Pine
    # resets these to the pivot price when a new swing forms, then
    # maintains running max/min on every subsequent bar.
    #
    # Default ON — matches standard SMC sentiment "buy low, sell high".
    # Default TF is 1H — wider context produces more stable, meaningful
    # zones than a 15m range that compresses every few hours.
    'use_pd_zone_filter': False,
    'pd_zone_timeframe': '1h',     # 15m / 30m / 1h / 4h
    # Timeframe for CTR/STC (Cyclic Trend Reversal). GENERAL setting — drives
    # CTR everywhere (chart badge, WATCHLIST, FF queues), since all consumers
    # read the one forecast-engine cache. Default 1H.
    'ctr_timeframe': '1h',         # 5m / 15m / 30m / 1h / 2h / 4h
    'pd_long_max_pct': 75.0,       # block LONG  if pos_pct >= this (0-100)
    'pd_short_min_pct': 25.0,      # block SHORT if pos_pct <= this (0-100)
    
    # === Forecast Filter (Pine 1H/4H multi-horizon prediction) ===
    # Independent of OB / PD / HTF filters. Reads `forecast_1h` and
    # `forecast_4h` from the ForecastEngine cache (computed by 6 Fibonacci
    # horizons on the respective TF — trend + momentum + volatility scoring).
    #
    # Gate behaviour:
    #   - Filter enabled flag controls per-TF whether that forecast acts as
    #     a gate. When OFF, the forecast is ignored entirely.
    #   - `side` from each forecast: +1 = LONG, -1 = SHORT, 0 = neutral.
    #   - `side == 0` always blocks when the filter is ON ("no clear
    #     direction = no entry") regardless of combine mode.
    #   - Мін. СИЛА — ОКРЕМИЙ незалежний фільтр (`forecast_strength_filter_enabled`
    #     + поріг `forecast_min_strength`): пропускає, лише якщо є прогноз у бік
    #     сигналу з впевненістю ≥ порогу (1H або 4H). Не залежить від 1H/4H-match.
    #   - POC-фільтр (`poc_filter_enabled`) — ОКРЕМИЙ незалежний: пропускає лише
    #     сигнал у бік «краще за POC» (ціна нижче POC → LONG; вище → SHORT).
    #   - When both direction filters ON, `forecast_combine_mode` decides logic:
    #       AND — signal passes only if BOTH 1H and 4H sides match
    #       OR  — signal passes if at LEAST ONE matches AND the other is
    #             not actively contradicting (side != opposite)
    #
    # If the forecast cache is empty (engine hasn't computed yet, or fetch
    # error) → block. Same "err on the side of blocking" semantics as the
    # other filters.
    'forecast_1h_filter_enabled': True,
    'forecast_4h_filter_enabled': False,
    'forecast_combine_mode': 'AND',  # 'AND' or 'OR' — only used when BOTH enabled
    # 🔮 НЕЗАЛЕЖНИЙ фільтр МІН. СИЛИ прогнозу (окремий тумблер, не залежить від
    # 1H/4H-напрямкових). Увімк → пропускає лише якщо є прогноз у бік сигналу з
    # впевненістю ≥ поріг (`forecast_min_strength`). Поріг: 'moderate'≥40% /
    # 'strong'≥66% (('off' → фільтр ні на що не впливає).
    'forecast_strength_filter_enabled': False,
    'forecast_min_strength': 'moderate',
    # 🎯 НЕЗАЛЕЖНИЙ POC-фільтр («краще LONG / краще SHORT»). Увімк → пропускає лише
    # сигнал у бік, «кращий» за POC: ціна НИЖЧЕ POC → LONG; ВИЩЕ POC → SHORT.
    # Параметри — як на чарті (той самий compute_poc → вердикт 1:1 з бейджем):
    #   poc_filter_market — 'futures'|'spot'; poc_filter_tf — TF профілю;
    #   poc_filter_window_days — вікно (дні). Дефолти FUTURES / 1H / 3д.
    'poc_filter_enabled': False,
    'poc_filter_market': 'futures',
    'poc_filter_tf': '1h',
    'poc_filter_window_days': 3,
    # 🧠 НЕЗАЛЕЖНИЙ фільтр «Мін. Decision-вердикт»: пропускає сигнал лише якщо
    # банер Decision Center РЕКОМЕНДУЄ той самий напрямок (LONG/SHORT), що й
    # сигнал (достатньо бути в основному напрямку). NEUTRAL/протилежний → блок.
    # Дефолт OFF.
    'decision_filter_enabled': False,

    # === Volumized Order Blocks (port of TradingView "Volumized OBs" indicator) ===
    # Informational trend detector: finds the latest formed OB (Bull/Bear)
    # on the configured timeframe, and exposes its direction as a "trend"
    # signal in the UI panel and watchlist. Does NOT gate signals — works
    # alongside the existing CHoCH+BOS alert mode.
    #
    # All 5 algorithm-affecting Pine inputs are exposed verbatim:
    #   volumized_timeframe        — TF (15m/30m/1h/4h)
    #   volumized_swing_length     — Pine `swingLength`, default 10 (min 3)
    #   volumized_ob_end_method    — Pine `obEndMethod`: 'Wick' or 'Close'
    #   volumized_max_atr_mult     — Pine `maxATRMult`, default 3.5 (OB size filter)
    #   volumized_zone_count       — Pine `zoneCount`: 'One'/'Low'/'Medium'/'High'
    #   volumized_combine_obs      — Pine `combineOBs`, merge overlapping zones
    #
    # Default ON — gives user immediate visual feedback on trend direction.
    # Default TF is 1H — same rationale as PD Zone (stable structure).
    'use_volumized_ob': True,
    'volumized_timeframe': '5m',
    'volumized_swing_length': 8,
    'volumized_ob_end_method': 'Wick',     # 'Wick' or 'Close'
    'volumized_max_atr_mult': 3.5,
    'volumized_zone_count': 'One',          # 'One' / 'Low' / 'Medium' / 'High'
    'volumized_combine_obs': True,
    # 📦 Volumized OB · ІНФОСАЙТ — той самий детектор, ОКРЕМІ параметри лише
    # для графіка кабінету (web/info_portal.info_vob_params). None = «як у
    # блоці бота вище». На сигнали/▲▼/бокс бота НЕ впливає.
    'info_vob_enabled': True,
    'info_vob_swing_length': None,
    'info_vob_ob_end_method': None,
    'info_vob_max_atr_mult': None,
    'info_vob_zone_count': 'Low',
    'info_vob_combine_obs': None,
    # === Типи сигналів (ALERTS) — незалежні тумблери ===
    #   choch_alerts_enabled — CHoCH/CHoCH+BOS (керується Alert mode). Дефолт ON.
    #   vob_alert_enabled    — 🟪 НОВИЙ тип «Volumized OB Alerts»: сигнал на КОЖЕН
    #     НОВИЙ Volumized OB (за formation_time, edge) → у ту саму обробку, що й
    #     CHoCH (on_signal → черги FF). Напрямок = напрямок OB (Bull=LONG/Bear=SHORT).
    #     Параметри детектора беруться з блоку «Volumized OB Trend» вище
    #     (volumized_timeframe/swing/end_method/atr/zone_count/combine). Дефолт OFF.
    'choch_alerts_enabled': True,
    'vob_alert_enabled': False,
    # 🕒 ВАЛІДНІСТЬ VOB-алерту = СВІЖІСТЬ. Volumized OB підтверджується лише
    # через ~volumized_swing_length барів після своєї свічки (природа свінг-OB).
    # Фаєримо сигнал ЛИШЕ коли OB ЩОЙНО підтвердився (не застарілий, не фантом):
    # вік у барах (скільки барів утворилось після formation_time) ≤ поріг.
    # 0 = авто (= volumized_swing_length + 2). Це НЕ додає затримки — детекція
    # лишається на живому барі, сигнал іде в ту ж мить, щойно OB став валідним.
    'vob_alert_max_age_bars': 0,
    # 🔒 «1 VOB на 1H OB» — на одну «епоху» 1H-OB (той самий bar_time на
    # ob_filter_timeframe) фаєримо ЛИШЕ ОДИН VOB-сигнал (перший, що пройшов усі
    # фільтри). Решта 5хв-VOB на цьому ж OB — тихо ігноруються, поки не з'явиться
    # НОВИЙ 1H-OB (будь-який напрямок → інший bar_time). Дефолт OFF.
    'vob_one_per_ob': False,
    # === Display: Strong High / Weak Low (swing extremes) ===
    # Показ на графіку останнього НЕПРОБИТОГО swing-максимуму (Strong High) і
    # swing-мінімуму (Weak Low), порахованих на ОКРЕМОМУ таймфреймі
    # (за замовч. 1H — незалежно від основного TF структури). Дефолт OFF.
    'show_swing_hl_enabled': True,
    'swing_hl_timeframe': '1h',
}


def _ema(values, period):
    """Pine ta.ema(): exponential moving average. Returns array of EMA values
    aligned with input. Initial value is the first close."""
    if not values or period < 1:
        return []
    alpha = 2.0 / (period + 1)
    out = [values[0]]
    for i in range(1, len(values)):
        out.append(alpha * values[i] + (1 - alpha) * out[-1])
    return out


def calc_htf_bias(htf_klines, method, ema_fast=9, ema_slow=21, ema_trend=50,
                   swing_trend=None, internal_size=3):
    """Compute HTF bias on the given HTF klines.
    
    Args:
        htf_klines: list of {p (close), ...} dicts at the HTF timeframe.
        method: 'EMA Cross' | 'EMA Trend' | 'Swing Structure' | 'Internal Structure'
        swing_trend: int (1=BULL, -1=BEAR, 0=NEUTRAL) for Swing Structure method
        internal_size: pivot size for Internal Structure method
    
    Returns:
        dict with:
            'bias': 'bull' | 'bear' | 'neutral'
            'method': method used
            'fast_value', 'slow_value', 'trend_value', 'close' (for debug)
            'last_choch_t' (for Internal Structure)
    """
    if method == 'Swing Structure':
        if swing_trend == 1:
            return {'bias': 'bull', 'method': method}
        elif swing_trend == -1:
            return {'bias': 'bear', 'method': method}
        else:
            return {'bias': 'neutral', 'method': method}
    
    if not htf_klines or len(htf_klines) < 2:
        return {'bias': 'neutral', 'method': method, 'reason': 'not enough klines'}
    
    # === Internal Structure method ===
    # Run SMC structure detection on the HTF klines (incl. live bar — real-time)
    # and look at the LAST CHoCH event. Its direction = HTF trend.
    # BOS events don't change the trend (they continue it).
    if method == 'Internal Structure':
        if len(htf_klines) < internal_size + 5:
            return {'bias': 'neutral', 'method': method, 'reason': 'not enough HTF bars'}
        try:
            from detection.smc_structure import detect_smc_structure
            result = detect_smc_structure(htf_klines, internal_size=internal_size,
                                            swing_size=50)
            events = result.get('internal', {}).get('events', [])
            # Find the most recent CHoCH (BOS ignored — only CHoCH changes trend)
            last_choch = None
            for e in reversed(events):
                if e.get('tag') == 'CHoCH':
                    last_choch = e
                    break
            if last_choch is None:
                return {'bias': 'neutral', 'method': method, 'reason': 'no CHoCH yet on HTF'}
            return {
                'bias': last_choch['dir'],   # 'bull' or 'bear'
                'method': method,
                'last_choch_t': last_choch.get('to_t'),
                'last_choch_level': last_choch.get('level'),
            }
        except Exception as e:
            return {'bias': 'neutral', 'method': method, 'reason': f'error: {e}'}
    
    closes = [k.get('p', 0) for k in htf_klines]
    last_close = closes[-1]
    
    if method == 'EMA Cross':
        if len(closes) < ema_slow:
            return {'bias': 'neutral', 'method': method, 'reason': 'not enough bars for slow EMA'}
        fast = _ema(closes, ema_fast)
        slow = _ema(closes, ema_slow)
        is_bull = fast[-1] > slow[-1]
        return {
            'bias': 'bull' if is_bull else 'bear',
            'method': method,
            'fast_value': round(fast[-1], 6),
            'slow_value': round(slow[-1], 6),
            'close': round(last_close, 6),
        }
    
    # 'EMA Trend' (default)
    if len(closes) < ema_trend:
        return {'bias': 'neutral', 'method': method, 'reason': 'not enough bars for trend EMA'}
    trend = _ema(closes, ema_trend)
    is_bull = last_close > trend[-1]
    return {
        'bias': 'bull' if is_bull else 'bear',
        'method': method,
        'trend_value': round(trend[-1], 6),
        'close': round(last_close, 6),
    }



def spring_charge_of(rec):
    """🔋 ЗАРЯД запису «Пружини» (0-100) — те саме число, що колонка «Заряд».
    Немає запису / не порахований → None («невідомо» ≠ «нуль»)."""
    if not isinstance(rec, dict) or rec.get('ok') is False:
        return None
    try:
        v = rec.get('charge')
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None

class SMCScanner:
    
    def __init__(self, db=None, notifier=None):
        self.db = db
        self.notifier = notifier
        
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        
        # Cache of latest analysis per symbol (for instant chart display)
        self._cache: Dict[str, Dict] = {}
        
        # Pending CHoCH events waiting for BOS confirmation (mode 'choch_bos')
        # {symbol: {'from_t', 'level', 'dir', 'tag'}}
        self._pending_choch: Dict[str, Dict] = {}
        
        # Last alerted event identifier per (symbol, kind)
        # Identifier = (from_t, level, tag) tuple as string
        self._last_alerted: Dict[str, str] = {}
        
        # Track which symbols have completed their first scan.
        # On the first scan we only RECORD existing events as "already seen",
        # but do NOT send alerts. This prevents spam at startup or when a
        # symbol is added to the watchlist.
        # {symbol: set_of_event_ids_seen_on_first_scan}
        self._first_scan_done: Dict[str, bool] = {}
        self._seen_events: Dict[str, set] = {}  # {symbol: {ev_id, ...}}
        # High-water mark: newest crossover bar time (to_t, ms) we've ever
        # PROCESSED per symbol. The seen-set above is capped at 200 ids, so on
        # symbols with >200 lifetime events the oldest ids get evicted and would
        # re-enter "new events" on a later scan — making weeks-old structure
        # look new and (with recency OFF) fire at a stale level. This guard
        # ensures we never fire an event whose bar isn't strictly newer than
        # anything we've already acted on, independent of the recency setting.
        # Rebuilt on each first scan (incl. after a restart), so no persistence
        # needed: first scan never fires, it only records + sets the mark.
        self._event_hwm: Dict[str, int] = {}  # {symbol: newest_to_t_ms}
        
        # HTF Bias cache per symbol: {symbol: {'bias', 'method', ...}}
        self._htf_cache: Dict[str, Dict] = {}
        
        # PD Zone cache per symbol — Premium/Discount/Equilibrium classification
        # of CURRENT PRICE within the latest swing range. Updated on every
        # scan tick; consumed by the signal gate (when use_pd_zone_filter
        # is on) and the chart-header badge.
        # {symbol: {'zone': str|None, 'pct': float|None, 'updated_at': float}}
        self._pd_zone_cache: Dict[str, Dict] = {}
        # 💧 Кеш фільтра ліквідності: {(symbol, exchange, bars): (ts, зріз)}.
        # ОБОВʼЯЗКОВИЙ — див. `liq_filter_ttl_sec`: без нього ворота били б
        # у біржу на кожен тік Q4-recheck по КОЖНІЙ монеті черги.
        self._liq_filter_cache: Dict[tuple, tuple] = {}
        # Стан доступності біржі для фільтра (для індикатора в UI):
        # {'exchange','ok','reason','checked_at','took_ms'}
        self._liq_exchange_state: Dict = {}
        # Volumized OB Trend cache — keyed by symbol. Each entry holds
        # {'trend': 'LONG'|'SHORT'|None, 'meta': {...}, 'tf': '1h',
        #  'updated_at': float}. Populated per-scan-tick, consumed by
        # /api/smc/state for watchlist trend column, and by chart_data
        # for the chart-header trend badge. Cleared per-tick via the
        # same eviction path as _pd_zone_cache when a symbol falls out
        # of the watchlist.
        self._volumized_trend_cache: Dict[str, Dict] = {}
        # 🟪 Volumized OB Alerts: ПЕР-НАПРЯМКОВА база свіжості
        # {symbol: {'LONG': formation_time, 'SHORT': formation_time}} — щоб
        # обробляти бичачий і ведмежий VOB НЕЗАЛЕЖНО й НЕ губити протилежний новий
        # OB, коли за один цикл з'явились обидва. Edge за formation_time окремо на
        # кожен бік. (Раніше — один int/symbol → протилежний VOB зникав.)
        self._vob_alert_seen: Dict[str, Dict[str, int]] = {}
        # 🧹 Перебазування VOB після зміни детектора (див. VOB_BASELINE_VER).
        self._vob_rebase_pending = False
        self._vob_rebased = set()
        # 🔒 vob_one_per_ob: {symbol → bar_time 1H-OB, який ЗАРАЗ відстежуємо}.
        # 1H-OB = ТАКТ: свіжий 1H-OB скидає 5m-базу й чекає новий 5m-VOB.
        self._vob_ob_epoch: Dict[str, int] = {}
        # {symbol → bar_time 1H-OB, на якому ВЖЕ фактично спрацював сигнал} —
        # «1 сигнал на 1 1H-OB» (варіант A: витрачаємо лише на реальному спрацюванні).
        self._vob_epoch_fired: Dict[str, int] = {}
        # 🔢 Лічильник VOB у межах поточного 1H-OB (обнуляється на свіжому 1H-OB).
        # VOB #1 = СИГНАЛ; #2,3,… — лише нумеруються (не сигнали). Усі VOB рахуємо,
        # жодного не пропускаємо (обидва боки, будь-який вік).
        self._vob_counter: Dict[str, int] = {}
        # 🔎 ПРОЗОРІСТЬ VOB: {symbol → останнє рішення по VOB-алерту}. Джерело
        # правди «чому сигнал НЕ пішов»: кожен НОВИЙ OB лишає слід (fired/stale/
        # epoch/filtered/first_sight/no_candidate/duplicate) з віком і деталями.
        # Віддається в get_state (`vob_diag`) → видно в UI/інфосайті. Жодного
        # тихого відкидання: раніше stale/epoch гинули без сліду — тепер ні.
        self._vob_diag: Dict[str, Dict] = {}
        # 💧 VOB + 🧮 БАНЕР + ТАБЛИЦЯ 💧 СКАНЕРА → СИГНАЛ (вимога 19.09).
        # ВЛАСНА база опрацьованих блоків {symbol: {side: [formation_time,…]}} —
        # НЕ спільна з `_vob_alert_seen`: це два НЕЗАЛЕЖНІ споживачі тієї самої
        # події, і спільна база означала б, що ввімкнений 🟪 VOB-алерт мовчки
        # зʼїдає блоки у цього шляху (і навпаки).
        # ⚠️ У БД НЕ персиститься СВІДОМО: після рестарту базу тримає вікно
        # свіжості — блок у межах вікна це той, що ЩОЙНО зʼявився на графіку
        # (він і має дати сигнал), старший → тиха база.
        self._liqvob_seen: Dict[str, Dict[str, list]] = {}
        # {symbol → formation_time блоку, який щойно пішов як 🟪 VOB-алерт} —
        # щоб ОДИН блок не дав ДВА сигнали, коли увімкнені обидва шляхи.
        self._vob_fired_ft: Dict[str, int] = {}
        # 🔎 Прозорість шляху: {symbol → останнє рішення} (для get_state).
        self._liqvob_diag: Dict[str, Dict] = {}

        # 🖼 УСІ ЖИВІ 1H-БЛОКИ обох сімей (internal + swing) — ЛИШЕ ДЛЯ ПОКАЗУ,
        # щоб графік бота збігався з LuxAlgo. Пишеться в `_update_smc_ob` (той
        # самий скан-тік, ті самі бари), читається в `get_chart_data`.
        # {symbol: {'tf', 'ts', 'internal': [ob,…], 'swing': [ob,…]}}
        # ⚠️ IN-MEMORY, а НЕ в БД — свідомо: це похідні від скану дані, після
        # рестарту вони відновляться першим же циклом (як `_vob_diag`), і БД не
        # треба мігрувати. ⚠️ І НЕ рахувати їх інлайн у `get_chart_data`: саме
        # так колись зʼявився баг «бейдж каже 1H, а числа з чарт-TF».
        self._ob_zones: Dict[str, Dict] = {}

        # 🆕 АЛЕРТ «НОВИЙ OB»: які блоки вже ОПРАЦЬОВАНІ (список `bar_time` на
        # монету) + коли востаннє бачили закриття бару TF воріт.
        # ⚠️ СПИСОК, а не «водяний знак»: коли поточний OB стає breaker, він
        # випадає і «останнім» стає СТАРІШИЙ блок із МЕНШИМ bar_time — умова
        # `bt > prev` не спрацювала б НІКОЛИ (та сама пастка, що вже
        # задокументована для VOB).
        # ⚠️ ПЕРСИСТИТЬСЯ (`DB_KEY_OB_ALERT`): інакше кожен рестарт оголошував
        # би поточний блок КОЖНОЇ монети «новим» — це флуд станом, а не подія.
        self._ob_alert_seen: Dict[str, List[int]] = {}
        # 🔁 ДЕДУП «1 на тренд» для 🆕 Нового OB: останній ВИСТРІЛЕНИЙ сигнал
        # монети — {'side': 'SHORT', 'combo': '1H+4H', 'ts': …}.
        # ⚠️ Разом із `combo`, бо правило користувача прив'язане до КОМБІНАЦІЇ
        # TF: «1H+4H SHORT має право перебити лише 1H+4H LONG».
        # ⚠️ ПЕРСИСТИТЬСЯ разом із `seen` — інакше кожен рестарт знімав би
        # глушіння і той самий тренд давав би сигнал повторно.
        self._ob_alert_fired: Dict[str, Dict] = {}
        # 🔎 Діагностика ПРИДУШЕНИХ станів (збігу нема / дедуп) — IN-MEMORY,
        # у 🧾 Лог НЕ пишеться. Це СТАНИ, а не події: «новий 1H-блок без збігу»
        # трапляється на кожній монеті щокілька годин, і в лозі це був би рівно
        # той флуд, через який лог VOB уже довелось чистити.
        self._ob_alert_diag: Dict[str, Dict] = {}
        # Знімок OB старшого TF (4h) — {(symbol, tf): (valid_until, ob|None)}.
        # Рахується ЛИШЕ в момент події і живе до закриття свого бару, тож на
        # постійне навантаження не впливає (кілька запитів на добу на монету).
        self._ob_htf_cache: Dict[tuple, tuple] = {}
        # 🏷 Останній OB 4H по монеті — {symbol: {bias, tag, bar_time, high,
        # low, ts}}. IN-MEMORY (похідне від скану, відновиться першим циклом).
        # Читає `/api/tm/state` через `ob_mark_for` — БЕЗ розрахунків і БД.
        self._ob_mark: Dict[str, Dict] = {}
        # 🌀 «Пружина» (вимога 29.10) — заряд/напрямок/вистріл по ЗАКРИТИХ 1h
        # барах монет WATCHLIST: {SYM: запис spring_coil.analyze + 'ts'}.
        # Рахується РАЗ на закритий 1h-бар із тих самих барів `_get_tf_data`.
        self._spring: Dict[str, Dict] = {}
        # 🌀 Видимість роботи (лише памʼять): коли рахували, скільки монет,
        # і що вирішили ворота (пропущено/відхилено + останні рішення).
        self._spring_stats: Dict = {'calc_at': 0.0, 'calc_n': 0, 'calc_bar': 0,
                                    'pass': 0, 'block': 0, 'nodata': 0,
                                    'since': time.time(), 'last': []}
        # Монети, чия позначка прийшла зі знімка минулого запуску і ще не
        # перерахована цим запуском (див. `_load_ob_mark_state`).
        self._ob_mark_restored: set = set()
        # 🏷 Останній OB 1H по монеті (поруч із 4H у полі Side угод, 26.10).
        # Джерело — ТОЙ САМИЙ рядок `sob_smc_ob_state` на 1h, що пише скан
        # (`_upsert_ob_state` записує позначку разом із БД-рядком).
        self._ob_mark1h: Dict[str, Dict] = {}
        self._ob_mark1h_restored: set = set()
        # Номер циклу, у якому OB-стан монети вже порахований — щоб «швидка
        # смуга» на початку циклу і звичайний прохід НЕ робили роботу двічі.
        self._ob_done_cycle: Dict[str, int] = {}
        # Останнє бачене закриття бару TF воріт (щоб швидка смуга вмикалась
        # РІВНО на новому барі, а не щоцикл).
        self._ob_lane_bar: Optional[float] = None

        # Signal markers per symbol — points on the chart where Telegram alerts
        # actually fired. Used to display LONG/SHORT dots on the chart.
        # {symbol: [{'time': ts_sec, 'price': float, 'side': 'LONG'|'SHORT'}, ...]}
        # Persisted in DB per-symbol so they survive restarts.
        self._signal_markers: Dict[str, List[Dict]] = {}
        
        # Last sent signal direction per symbol — used by deduplicate logic.
        # {symbol: 'LONG' | 'SHORT' | None}.
        # Seeded from the most recent persisted signal marker at startup, so
        # dedup state survives restarts.
        self._last_signal_dir: Dict[str, str] = {}
        # ⏸ Анти-флуд «напрямок на паузі» (символ, бік) — див. _dir_paused.
        self._dir_pause_logged: set = set()
        # 🎯 Останній напрямок 1H OB (МАСТЕР стратегії) per symbol — {sym: 'LONG'|'SHORT'}.
        # Дедуп скидається САМЕ на фліпі 1H OB (не Volumized): напрямок задає
        # старший ТФ (Require OB Match), а 15m Vol OB + перший CHoCH — підпорядковані.
        self._last_ob_dir: Dict[str, str] = {}

        # Last-known trend dot per symbol — {symbol: 1|-1|0}. Persisted to DB
        # after every scan and reloaded at startup so the watchlist consensus
        # (and the colored circles) have an INSTANT value right after a restart
        # instead of all-flat until the first full scan of 40+ coins finishes
        # (which can take a while). get_state() falls back to this whenever a
        # symbol hasn't been freshly scanned yet this run.
        self._trends_persisted: Dict[str, int] = {}
        self._load_trends_state()
        # ▲/▼ Volumized-тренд із минулого запуску — {symbol: 'LONG'|'SHORT'}.
        # ⚠️ ЛИШЕ ПОКАЗ (watchlist + консенсус «▲ Volumized»): у
        # `_volumized_trend_cache` НЕ кладемо, бо звідти читає дедуп сигналів
        # (`_dedup_allows`) — торгувати за станом минулого запуску не можна.
        # Кожну монету перекриває її перший свіжий скан.
        self._vol_trends_persisted: Dict[str, str] = {}
        self._vol_trends_persisted_tf = None
        
        self._scan_count = 0
        self._errors = 0
        
        self._settings = self._load_settings()
        self._watchlist = self._load_watchlist()
        # ⚠️ ПІСЛЯ налаштувань: знімок звіряється з `volumized_timeframe`.
        self._load_vol_trends_state()
        self._load_ob_mark_state()
        self._load_derived_state()
        try:
            _dirstat_mod().load(self.db)
        except Exception:
            pass
        self._tradeable = self._load_tradeable()
        # Load signals only for symbols currently in watchlist
        self._load_all_signals()
        # Restore authoritative dedup gate state. On first run (no blob
        # yet) seed it from markers so legacy installs behave sensibly,
        # then persist so it becomes the source of truth going forward.
        if not self._load_dedup_state():
            self._seed_dedup_from_markers()
            self._persist_dedup_state()
        # 🔢 Стан VOB-нумерації (такт 1H-OB + «результативний сигнал уже був»)
        # мусить пережити рестарт, інакше бот почне такт заново.
        self._load_vob_state()
        # 🆕 Опрацьовані OB-блоки: без цього перший цикл після рестарту оголосив
        # би поточний блок КОЖНОЇ монети «новим» (флуд станом, а не подія).
        self._load_ob_alert_state()

    # ========================================
    # Persistence
    # ========================================
    
    def _load_settings(self) -> Dict:
        if not self.db:
            return DEFAULT_SETTINGS.copy()
        try:
            stored = self.db.get_setting(DB_KEY_SETTINGS, None)
            if isinstance(stored, dict):
                merged = DEFAULT_SETTINGS.copy()
                merged.update(stored)
                return merged
        except:
            pass
        return DEFAULT_SETTINGS.copy()
    
    def _load_watchlist(self) -> List[str]:
        if not self.db:
            return []
        try:
            stored = self.db.get_setting(DB_KEY_WATCHLIST, [])
            if isinstance(stored, list):
                return [s for s in stored if isinstance(s, str)]
        except:
            pass
        return []
    
    def _persist_settings(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_SETTINGS, self._settings)
            except Exception as e:
                print(f"[SMC] Settings persist error: {e}")
    
    def _persist_watchlist(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_WATCHLIST, self._watchlist)
            except Exception as e:
                print(f"[SMC] Watchlist persist error: {e}")

    def _get_sources(self) -> dict:
        """{symbol: 'manual'|'tickr'} — how each watchlist coin was added."""
        if not self.db:
            return {}
        try:
            s = self.db.get_setting(DB_KEY_WATCHLIST_SOURCES, {})
            return s if isinstance(s, dict) else {}
        except Exception:
            return {}

    def _set_symbol_source(self, symbol: str, source: str):
        src = self._get_sources()
        # 'tickr_ff' = the FF-optimized Tickr pick (user-managed, no auto-TTL/
        # eviction — those only touch plain 'tickr').
        src[symbol] = source if source in ('manual', 'tickr', 'tickr_ff') else 'manual'
        if self.db:
            try:
                self.db.set_setting(DB_KEY_WATCHLIST_SOURCES, src)
            except Exception as e:
                print(f"[SMC] Watchlist sources persist error: {e}")

    def _clear_symbol_source(self, symbol: str):
        src = self._get_sources()
        if symbol in src:
            del src[symbol]
            if self.db:
                try:
                    self.db.set_setting(DB_KEY_WATCHLIST_SOURCES, src)
                except Exception:
                    pass

    def get_watchlist_sources(self) -> dict:
        """Public: {symbol: source} for coins currently in the watchlist.
        Symbols with no recorded source default to 'manual' (legacy adds)."""
        with self._lock:
            src = self._get_sources()
            return {s: src.get(s, 'manual') for s in self._watchlist}

    def symbols_by_source(self, source: str) -> List[str]:
        """Watchlist symbols currently tagged with the given source."""
        with self._lock:
            src = self._get_sources()
            return [s for s in self._watchlist if src.get(s, 'manual') == source]

    def remove_by_source(self, source: str) -> list:
        """Remove every watchlist coin tagged with `source`. Returns removed
        symbols. Used to clear the whole 📡 Tickr-FF batch at once."""
        targets = self.symbols_by_source(source)
        removed = []
        for sym in targets:
            if self.remove_symbol(sym).get('ok'):
                removed.append(sym)
        if removed:
            print(f"[SMC] Removed {len(removed)} '{source}' coins: {removed}")
        return removed

    # ---- Tickr auto-pipeline metadata (added_ts + opportunity score) ----

    def _get_meta(self) -> dict:
        """{symbol: {'ts': float, 'score': float}} for tickr coins."""
        if not self.db:
            return {}
        try:
            m = self.db.get_setting(DB_KEY_WATCHLIST_META, {})
            return m if isinstance(m, dict) else {}
        except Exception:
            return {}

    def _set_meta(self, symbol: str, ts: float, score: float):
        m = self._get_meta()
        m[symbol] = {'ts': float(ts), 'score': float(score)}
        if self.db:
            try:
                self.db.set_setting(DB_KEY_WATCHLIST_META, m)
            except Exception as e:
                print(f"[SMC] Watchlist meta persist error: {e}")

    def _clear_meta(self, symbol: str):
        m = self._get_meta()
        if symbol in m:
            del m[symbol]
            if self.db:
                try:
                    self.db.set_setting(DB_KEY_WATCHLIST_META, m)
                except Exception:
                    pass

    def get_watchlist_meta(self) -> dict:
        """Public: meta for tickr coins currently in the watchlist.
        {symbol: {ts, score}}. Manual coins are absent (no TTL)."""
        with self._lock:
            m = self._get_meta()
            return {s: m[s] for s in self._watchlist if s in m}

    def touch_tickr_symbol(self, symbol: str, score: float) -> Dict:
        """A tickr coin already in the watchlist fired again → refresh its
        added_ts (extend the 24h TTL) and update its score. No-op for coins
        that aren't tickr-sourced (e.g. manual)."""
        symbol = self._normalize_symbol(symbol)
        with self._lock:
            if symbol not in self._watchlist:
                return {'ok': False, 'reason': 'not in watchlist'}
            src = self._get_sources().get(symbol, 'manual')
            if src != 'tickr':
                return {'ok': False, 'reason': 'not tickr-sourced'}
            self._set_meta(symbol, time.time(), score)
        return {'ok': True, 'symbol': symbol}

    def expire_tickr_symbols(self, ttl_secs: int) -> list:
        """Remove tickr coins whose added_ts is older than ttl_secs.
        Manual coins are never touched (no meta → skipped). Returns the
        list of removed symbols."""
        now = time.time()
        with self._lock:
            meta = self._get_meta()
            src = self._get_sources()
            expired = [
                sym for sym in list(self._watchlist)
                if src.get(sym) == 'tickr'
                and sym in meta
                and (now - float(meta[sym].get('ts', now))) >= ttl_secs
            ]
        removed = []
        for sym in expired:
            r = self.remove_symbol(sym)
            if r.get('ok'):
                removed.append(sym)
        if removed:
            print(f"[SMC] Tickr TTL expired → removed {removed}")
        return removed

    def evict_lowest_tickr(self, below_score: float) -> Optional[str]:
        """Make room near MAX_WATCHLIST by removing the tickr coin with the
        LOWEST stored score, but only if that score is below `below_score`
        (the incoming candidate). Manual coins are never evicted. Returns
        the evicted symbol, or None if nothing was evicted."""
        with self._lock:
            meta = self._get_meta()
            src = self._get_sources()
            tickr = [(sym, float(meta.get(sym, {}).get('score', 0)))
                     for sym in self._watchlist if src.get(sym) == 'tickr']
        if not tickr:
            return None
        tickr.sort(key=lambda t: t[1])  # lowest score first
        weakest_sym, weakest_score = tickr[0]
        if weakest_score >= below_score:
            return None  # incoming isn't stronger than our weakest → no evict
        r = self.remove_symbol(weakest_sym)
        if r.get('ok'):
            print(f"[SMC] Evicted weakest tickr {weakest_sym} "
                  f"(score {weakest_score}) for stronger candidate "
                  f"(score {below_score})")
            return weakest_sym
        return None
    
    def _load_tradeable(self) -> List[str]:
        """List of symbols flagged as tradeable for Trade Manager."""
        if not self.db:
            return []
        try:
            stored = self.db.get_setting(DB_KEY_TRADEABLE, [])
            if isinstance(stored, list):
                return [s for s in stored if isinstance(s, str)]
        except:
            pass
        return []
    
    def _persist_tradeable(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TRADEABLE, self._tradeable)
            except Exception as e:
                print(f"[SMC] Tradeable persist error: {e}")
    
    def _load_all_signals(self):
        """Load persisted signal markers for every watchlist symbol.
        
        NOTE: This NO LONGER seeds _last_signal_dir (the dedup gate state).
        Dedup state is now persisted independently (DB_KEY_DEDUP_STATE) and
        is authoritative — so a manual reset survives restarts and settings
        reloads instead of being clobbered by re-seeding from old markers.
        See _load_dedup_state / _seed_dedup_from_markers / _persist_dedup_state.
        """
        if not self.db:
            return
        loaded = 0
        for symbol in self._watchlist:
            try:
                key = DB_KEY_SIGNALS_PREFIX + symbol
                stored = self.db.get_setting(key, [])
                if isinstance(stored, list):
                    # Validate items
                    cleaned = []
                    for item in stored:
                        if isinstance(item, dict) and 'time' in item and 'side' in item:
                            cleaned.append({
                                'time': int(item['time']),
                                'price': float(item.get('price', 0)),
                                'side': str(item['side']),
                                # Legacy markers (pre-2026-06-22) have no
                                # status — they were only ever recorded for
                                # opened trades, so default to 'opened'.
                                'status': str(item.get('status', 'opened')),
                                'reason': str(item.get('reason', '')),
                                'paper': bool(item.get('paper', False)),
                            })
                    if cleaned:
                        self._signal_markers[symbol] = cleaned
                        loaded += len(cleaned)
            except Exception as e:
                print(f"[SMC] Signal load error for {symbol}: {e}")
        if loaded:
            print(f"[SMC] Loaded {loaded} persisted signal markers across "
                  f"{len(self._signal_markers)} symbols")
    
    def _seed_dedup_from_markers(self):
        """Seed _last_signal_dir from the most recent signal marker per
        symbol. Only used on FIRST run (when no authoritative persisted
        dedup state exists yet) so legacy installs get a sensible initial
        dedup gate. After that, _persist_dedup_state owns the truth.
        """
        for symbol, markers in self._signal_markers.items():
            if not markers:
                continue
            try:
                last = max(markers, key=lambda m: m['time'])
                self._last_signal_dir[symbol] = last['side']
            except Exception:
                pass
    
    def _persist_dedup_state(self):
        """Save the dedup gate state (_last_signal_dir) to DB as the
        authoritative source. Called after every mutation: signal fire,
        Vol-flip reset, manual reset, clear_signals. A symbol absent from
        the saved dict = OPEN gate (ready to fire / manually reset).
        """
        if not self.db:
            return
        try:
            self.db.set_setting(DB_KEY_DEDUP_STATE, dict(self._last_signal_dir))
        except Exception as e:
            print(f"[SMC] dedup state persist error: {e}")
    
    # ── 🆕 АЛЕРТ «НОВИЙ OB»: персист опрацьованих блоків ──────────────────
    # Тротл запису: подія рідка (кілька разів на добу на монету), але писати БД
    # на кожну монету в межах одного циклу все одно не треба.
    _OB_ALERT_PERSIST_GAP = 20.0

    def _persist_ob_alert_state(self, force: bool = False):
        """💾 Зберегти, які OB-блоки вже ОПРАЦЬОВАНІ.

        ⚠️ Без цього кожен рестарт (а `botupdate` робиться часто) оголошував би
        ПОТОЧНИЙ блок кожної монети watchlist «новим» і виливав у 🧾 Лог
        десятки рядків СТАНУ замість подій — рівно той флуд, через який лог
        VOB уже довелось чистити."""
        if not self.db:
            return
        _now = time.time()
        if not force and (_now - getattr(self, '_ob_alert_saved_at', 0.0)
                          ) < self._OB_ALERT_PERSIST_GAP:
            return
        try:
            self._ob_alert_saved_at = _now
            self.db.set_setting(DB_KEY_OB_ALERT, {
                'tf': self._settings.get('ob_filter_timeframe', '1h'),
                'seen': {k: list(v) for k, v in self._ob_alert_seen.items() if v},
                # 🔁 Позначка дедупу «1 на тренд» мусить ПЕРЕЖИТИ рестарт:
                # інакше `botupdate` (робиться часто) знімав би глушіння і той
                # самий тренд давав би другий сигнал.
                'fired': {k: dict(v) for k, v in self._ob_alert_fired.items()
                          if isinstance(v, dict) and v.get('side')},
            })
        except Exception as e:
            print(f"[SMC] OB alert state persist error: {e}")

    def _load_ob_alert_state(self):
        """Відновити опрацьовані OB-блоки після рестарту.

        ⚠️ Збережений TF звіряємо з поточним: користувач міг перемкнути
        `ob_filter_timeframe`, і тоді `bar_time` зі старого TF нічого не
        означають — починаємо з чистого (вікно свіжості все одно не дасть
        оголосити давній блок «новим»)."""
        if not self.db:
            return
        try:
            st = self.db.get_setting(DB_KEY_OB_ALERT, None)
            if not isinstance(st, dict):
                return
            if str(st.get('tf') or '') != str(
                    self._settings.get('ob_filter_timeframe', '1h')):
                return
            seen = st.get('seen') or {}
            if not isinstance(seen, dict):
                return
            for k, v in seen.items():
                if not isinstance(v, (list, tuple)):
                    continue
                out = []
                for x in v:
                    try:
                        out.append(int(float(x)))
                    except (TypeError, ValueError):
                        pass
                if out:
                    self._ob_alert_seen[str(k).upper()] = out[-_oba_mod().SEEN_CAP:]
            # 🔁 Позначки дедупу. `combo` зберігаємо ЯК БУЛО: якщо користувач
            # перемкнув другий TF, `dedup_allows` сам побачить іншу комбінацію і
            # не глушитиме новий тип сигналу старою позначкою.
            fired = st.get('fired') or {}
            if isinstance(fired, dict):
                for k, v in fired.items():
                    if not isinstance(v, dict):
                        continue
                    _sd = str(v.get('side') or '').upper().strip()
                    if _sd not in ('LONG', 'SHORT'):
                        continue
                    self._ob_alert_fired[str(k).upper()] = {
                        'side': _sd,
                        'combo': str(v.get('combo') or '').upper().strip(),
                        'ts': v.get('ts'),
                    }
        except Exception as e:
            print(f"[SMC] OB alert state load error: {e}")

    def _persist_vob_state(self):
        """💾 Зберегти стан VOB-нумерації, щоб він ПЕРЕЖИВАВ рестарт:
          • `_vob_alert_seen`  — пер-напрямкова база (який VOB уже опрацьовано);
          • `_vob_ob_epoch`    — на якому 1H-OB зараз такт;
          • `_vob_epoch_fired` — на якому 1H-OB уже був РЕЗУЛЬТАТИВНИЙ сигнал;
          • `_vob_counter`     — номер VOB у межах поточного 1H-OB.
        Без цього кожен рестарт починав такт заново (ризик ДРУГОЇ угоди на тому
        самому 1H-OB) і UI показував «VOB 0 · чекаємо #1»."""
        if not self.db:
            return
        try:
            self.db.set_setting(DB_KEY_VOB_STATE, {
                # `seen` = {symbol: {side: [опрацьовані formation_time]}}
                'seen': {k: {s: list(self._vob_seen_list(v, s))
                             for s in ('LONG', 'SHORT') if self._vob_seen_list(v, s)}
                         for k, v in self._vob_alert_seen.items()
                         if isinstance(v, dict)},
                'epoch': dict(self._vob_ob_epoch),
                'fired': dict(self._vob_epoch_fired),
                'counter': dict(self._vob_counter),
                'ver': self.VOB_BASELINE_VER,
            })
        except Exception as e:
            print(f"[SMC] VOB state persist error: {e}")

    def _persist_vob_state_if_changed(self):
        """💾 Кінець скан-циклу: зберегти стан VOB, якщо він змінився.

        ⚠️ Кейс 25.10: у гілці catch-all (`vob_one_per_ob` ВИМК) база
        «опрацьованих» блоків (`_vob_alert_seen`) НЕ персистилась НІКОЛИ —
        лише в гілці такту. Після рестарту відновлювалась давня база, і
        блок, що вже дав сигнал (або був відсіяний фільтром) до рестарту,
        виглядав «новим» і фаєрив ДРУГИЙ сигнал (CROUSDT/PONSUSDT/ZROUSDT).
        Один запис на цикл і лише при зміні — БД не навантажує."""
        try:
            sig = repr(sorted(
                (k, tuple((sd, tuple(self._vob_seen_list(v, sd)))
                          for sd in ('LONG', 'SHORT')))
                for k, v in self._vob_alert_seen.items() if isinstance(v, dict)))
        except Exception:
            return
        if sig == getattr(self, '_vob_seen_sig', None):
            return
        self._persist_vob_state()
        self._vob_seen_sig = sig

    def _load_vob_state(self):
        """Відновити стан VOB-нумерації після рестарту (див. _persist_vob_state)."""
        if not self.db:
            return
        try:
            st = self.db.get_setting(DB_KEY_VOB_STATE, None)
            if not isinstance(st, dict):
                return
            if st.get('ver') != self.VOB_BASELINE_VER:
                # База записана ІНШИМ детектором → перший прохід кожної монети
                # лише перебазовує поточні блоки (без сигналів).
                self._vob_rebase_pending = True
            seen = st.get('seen') or {}
            if isinstance(seen, dict):
                # Приймаємо і НОВИЙ формат (список ft), і СТАРИЙ (одиночний int).
                _out = {}
                for k, v in seen.items():
                    if not isinstance(v, dict):
                        continue
                    _side_map = {}
                    for s in ('LONG', 'SHORT'):
                        _lst = self._vob_seen_list(v, s)
                        if _lst:
                            _side_map[s] = [int(x) for x in _lst][-self.VOB_SEEN_CAP:]
                    if _side_map:
                        _out[str(k).upper()] = _side_map
                self._vob_alert_seen = _out
            for _key, _attr in (('epoch', '_vob_ob_epoch'),
                                ('fired', '_vob_epoch_fired'),
                                ('counter', '_vob_counter')):
                _src = st.get(_key) or {}
                if isinstance(_src, dict):
                    setattr(self, _attr, {str(k).upper(): int(v)
                                          for k, v in _src.items()
                                          if isinstance(v, (int, float))})
            print(f"[SMC] Restored VOB state: {len(self._vob_ob_epoch)} epoch(s), "
                  f"{len(self._vob_epoch_fired)} fired, {len(self._vob_counter)} counter(s)")
        except Exception as e:
            print(f"[SMC] VOB state load error: {e}")

    def _load_dedup_state(self) -> bool:
        """Restore _last_signal_dir from the persisted authoritative blob.
        Returns True if a blob existed (so we should NOT re-seed from
        markers), False if this is a first run.
        
        Symbols present with 'LONG'/'SHORT' → gate locked that direction.
        Symbols absent → gate OPEN (includes manually-reset symbols, whose
        absence is exactly what we want to preserve across restarts).
        """
        if not self.db:
            return False
        stored = self.db.get_setting(DB_KEY_DEDUP_STATE, None)
        if isinstance(stored, dict):
            self._last_signal_dir = {
                k: v for k, v in stored.items() if v in ('LONG', 'SHORT')
            }
            print(f"[SMC] Restored authoritative dedup state: "
                  f"{len(self._last_signal_dir)} symbols locked")
            return True
        return False
    
    def _persist_trends_state(self, trends: Dict[str, int]):
        """Save the latest trend-dot snapshot to DB so it survives restarts.
        Called at the end of each scan cycle. Only non-flat (±1) entries are
        worth keeping — a flat (0) reads the same as 'no data' on reload, so
        dropping them keeps the blob small.
        """
        if not self.db:
            return
        try:
            snapshot = {k: int(v) for k, v in trends.items() if v in (1, -1)}
            self._trends_persisted = snapshot
            self.db.set_setting(DB_KEY_TRENDS_STATE, snapshot)
        except Exception as e:
            print(f"[SMC] trends state persist error: {e}")

    def _load_trends_state(self):
        """Restore the last-known trend dots from DB at startup, so the
        watchlist consensus has an immediate (stale-but-useful) value before
        the first full scan completes. Overwritten per-symbol as fresh scans
        land.
        """
        if not self.db:
            return
        try:
            stored = self.db.get_setting(DB_KEY_TRENDS_STATE, None)
            if isinstance(stored, dict):
                self._trends_persisted = {
                    k: int(v) for k, v in stored.items() if int(v) in (1, -1)
                }
                print(f"[SMC] Restored {len(self._trends_persisted)} cached "
                      f"trend dots from last run")
        except Exception as e:
            print(f"[SMC] trends state load error: {e}")

    def _persist_vol_trends_state(self):
        """▲/▼ Volumized-тренд watchlist у БД (кінець КОЖНОГО скан-циклу), щоб
        після рестарту watchlist і консенсус «▲ Volumized» показували останній
        відомий стан одразу, а не порожнечу до кінця першого проходу.
        Пишемо ЛИШЕ свіжі значення цього запуску (+ ще не переписані старі), з
        TF і часом — інакше на іншому TF показувався б чужий тренд."""
        if not self.db:
            return
        try:
            with self._lock:
                vt = self._settings.get('volumized_timeframe', '1h')
                snap = ({k: v for k, v in self._vol_trends_persisted.items()
                         if k in self._watchlist}
                        if getattr(self, '_vol_trends_persisted_tf', None) == vt
                        else {})
                for sym, c in self._volumized_trend_cache.items():
                    t = (c or {}).get('trend')
                    if (c or {}).get('tf', vt) != vt:
                        continue
                    if t in ('LONG', 'SHORT'):
                        snap[sym] = t
                    else:
                        snap.pop(sym, None)
            self.db.set_setting(DB_KEY_VOL_TRENDS_STATE,
                                {'tf': vt, 'ts': time.time(), 'trends': snap})
        except Exception as e:
            print(f"[SMC] vol trends persist error: {e}")

    def _load_vol_trends_state(self):
        if not self.db:
            return
        try:
            st = self.db.get_setting(DB_KEY_VOL_TRENDS_STATE, None)
            if not isinstance(st, dict):
                return
            if st.get('tf') != self._settings.get('volumized_timeframe', '1h'):
                return
            if time.time() - float(st.get('ts') or 0) > VOL_TRENDS_RESTORE_MAX_AGE:
                return
            self._vol_trends_persisted = {
                k: v for k, v in (st.get('trends') or {}).items()
                if v in ('LONG', 'SHORT')}
            self._vol_trends_persisted_tf = st.get('tf')
            print(f"[SMC] Restored {len(self._vol_trends_persisted)} cached "
                  f"Volumized trends from last run")
        except Exception as e:
            print(f"[SMC] vol trends load error: {e}")

    def _vol_trends_view(self):
        """(тренди для показу, список відновлених) — свіжий скан сильніший за
        знімок минулого запуску. Caller must hold self._lock."""
        out = {sym: c.get('trend') for sym, c in self._volumized_trend_cache.items()}
        restored = []
        # Інший TF, ніж у знімку → старий тренд не про той масштаб.
        if (self._settings.get('use_volumized_ob', True)
                and getattr(self, '_vol_trends_persisted_tf', None)
                == self._settings.get('volumized_timeframe', '1h')):
            for sym, t in self._vol_trends_persisted.items():
                if sym not in out and sym in self._watchlist:
                    out[sym] = t
                    restored.append(sym)
        return out, restored

    def _persist_signals(self, symbol: str):
        """Save signal markers for one symbol to DB."""
        if not self.db:
            return
        try:
            key = DB_KEY_SIGNALS_PREFIX + symbol
            markers = self._signal_markers.get(symbol, [])
            self.db.set_setting(key, markers)
        except Exception as e:
            print(f"[SMC] Signal persist error for {symbol}: {e}")

    def _record_marker(self, symbol: str, event: Dict, side: str,
                       status: str, reason: str = '',
                       is_paper: bool = False, entry_price: float = 0.0):
        """Record a chart marker for a signal with an explicit status.

        status:
          'opened'   — a real or paper position was actually opened (bright
                       green LONG / red SHORT dot on the chart)
          'rejected' — the signal was blocked by a filter (OB / PD Zone /
                       Forecast / Quality Gate / tradeable list). Shown as a
                       muted grey marker; clicking it reveals `reason`.

        We deliberately do NOT record 'duplicate' (same-direction) signals —
        those are not new trades and only add chart noise.

        Markers are deduped on (time, side, status) so a re-scan of the same
        bar doesn't stack identical markers.
        """
        to_t = event.get('to_t', 0) or 0
        t_sec = int(to_t // 1000) if to_t > 1e12 else int(to_t)
        persisted = False
        with self._lock:
            markers = self._signal_markers.setdefault(symbol, [])
            if not any(m['time'] == t_sec and m.get('side') == side
                       and m.get('status', 'opened') == status
                       for m in markers):
                markers.append({
                    'time': t_sec,
                    'price': float(entry_price or 0),
                    'side': side,
                    'status': status,
                    'reason': reason,
                    'paper': bool(is_paper),
                })
                if len(markers) > SIGNALS_PERSIST_LIMIT:
                    self._signal_markers[symbol] = markers[-SIGNALS_PERSIST_LIMIT:]
                persisted = True
        if persisted:
            self._persist_signals(symbol)
    
    def clear_signals(self, symbol: Optional[str] = None) -> Dict:
        """Clear persisted signal markers. If symbol is None, clear ALL.
        Also resets dedup tracking so the next signal in any direction fires.
        """
        with self._lock:
            if symbol:
                sym = self._normalize_symbol(symbol)
                self._signal_markers.pop(sym, None)
                self._last_signal_dir.pop(sym, None)
                self._delete_signals(sym)
                self._persist_dedup_state()
                return {'ok': True, 'cleared': sym}
            else:
                cleared = list(self._signal_markers.keys())
                self._signal_markers.clear()
                self._last_signal_dir.clear()
                for s in cleared:
                    self._delete_signals(s)
                self._persist_dedup_state()
                return {'ok': True, 'cleared': cleared, 'count': len(cleared)}
    
    def reset_dedup(self, symbol: Optional[str] = None) -> Dict:
        """Manually reset the dedup gate (force OPEN) and PERSIST it.
        
        After this, the symbol's gate is open and — crucially — stays open
        across restarts and settings reloads because the dedup state is now
        authoritative in DB. The symbol then waits for the NEXT new
        algorithm action: _seen_events prevents re-firing the same event in
        the current session, and after a restart the first scan only records
        existing events (no alert). A genuinely new CHoCH/BOS (or a Vol flip)
        is what re-engages the gate.
        """
        with self._lock:
            if symbol:
                sym = self._normalize_symbol(symbol)
                self._last_signal_dir.pop(sym, None)
                self._persist_dedup_state()
                return {'ok': True, 'reset': sym}
            else:
                self._last_signal_dir.clear()
                self._persist_dedup_state()
                return {'ok': True, 'reset': 'all'}
    
    def _delete_signals(self, symbol: str):
        """Remove persisted signals for a symbol (e.g. on watchlist remove)."""
        if not self.db:
            return
        try:
            key = DB_KEY_SIGNALS_PREFIX + symbol
            # Set to empty list — DB doesn't have a delete API in our codebase
            self.db.set_setting(key, [])
        except Exception as e:
            print(f"[SMC] Signal delete error for {symbol}: {e}")
    
    # ========================================
    # Public API — Watchlist
    # ========================================
    
    def get_watchlist(self) -> List[str]:
        with self._lock:
            return list(self._watchlist)
    
    def get_tradeable_symbols(self) -> List[str]:
        with self._lock:
            # Only return tradeable that are also in watchlist (avoid stale)
            return [s for s in self._tradeable if s in self._watchlist]
    
    def set_tradeable(self, symbol: str, tradeable: bool) -> Dict:
        symbol = self._normalize_symbol(symbol)
        with self._lock:
            if symbol not in self._watchlist:
                return {'ok': False, 'reason': 'Symbol not in watchlist'}
            
            currently = symbol in self._tradeable
            if tradeable and not currently:
                self._tradeable.append(symbol)
                self._persist_tradeable()
            elif not tradeable and currently:
                self._tradeable.remove(symbol)
                self._persist_tradeable()
            
            return {'ok': True, 'symbol': symbol,
                    'tradeable': symbol in self._tradeable}
    
    def add_symbol(self, symbol: str, source: str = 'manual',
                   score: float = 0.0) -> Dict:
        symbol = self._normalize_symbol(symbol)
        if not symbol:
            return {'ok': False, 'reason': 'Invalid symbol'}
        
        with self._lock:
            if symbol in self._watchlist:
                return {'ok': False, 'reason': 'Already in watchlist', 'symbol': symbol}
            if len(self._watchlist) >= MAX_WATCHLIST:
                return {'ok': False, 'reason': f'Max {MAX_WATCHLIST} symbols'}
            
            # Validate via Binance
            try:
                from detection.market_data import get_market_data
                md = get_market_data()
                klines = md.fetch_klines(symbol, limit=10)
                if not klines:
                    return {'ok': False, 'reason': 'Symbol not found on any exchange'}
            except Exception as e:
                return {'ok': False, 'reason': f'Validation error: {e}'}
            
            self._watchlist.append(symbol)
            self._set_symbol_source(symbol, source)
            # Tickr coins carry meta (added_ts for TTL + score for eviction).
            # Manual coins get none — they never expire.
            if source == 'tickr':
                self._set_meta(symbol, time.time(), score)
            self._persist_watchlist()
            return {'ok': True, 'symbol': symbol, 'source': source,
                    'watchlist': list(self._watchlist)}
    
    def remove_symbol(self, symbol: str) -> Dict:
        symbol = self._normalize_symbol(symbol)
        with self._lock:
            if symbol in self._watchlist:
                self._watchlist.remove(symbol)
                self._clear_symbol_source(symbol)
                self._clear_meta(symbol)
                self._persist_watchlist()
                # Clean up state
                self._pending_choch.pop(symbol, None)
                self._first_scan_done.pop(symbol, None)
                self._seen_events.pop(symbol, None)
                self._htf_cache.pop(symbol, None)
                self._pd_zone_cache.pop(symbol, None)
                (getattr(self, '_spring', None) or {}).pop(symbol, None)
                self._volumized_trend_cache.pop(symbol, None)
                self._vol_trends_persisted.pop(symbol, None)
                self._signal_markers.pop(symbol, None)
                self._last_signal_dir.pop(symbol, None)
                self._persist_dedup_state()
                self._cache.pop(symbol, None)
                # 🏷 Стан монети, який показується в таблицях (OB 4H біля Side,
                # VSV-таблиці, бейджі VOB) — теж геть: монети вже не ведемо,
                # тож її «останній OB 4H» застиг би і виглядав живим.
                self._ob_mark.pop(symbol, None)
                getattr(self, '_ob_mark1h', {}).pop(symbol, None)
                self._ob_mark_restored.discard(symbol)
                self._ob_zones.pop(symbol, None)
                self._vob_diag.pop(symbol, None)
                self._liqvob_diag.pop(symbol, None)
                self._ob_alert_diag.pop(symbol, None)
                for _k in [k for k in self._ob_htf_cache
                           if isinstance(k, tuple) and k and k[0] == symbol]:
                    self._ob_htf_cache.pop(_k, None)
                # Tradeable cleanup
                if symbol in self._tradeable:
                    self._tradeable.remove(symbol)
                    self._persist_tradeable()
                for k in list(self._last_alerted.keys()):
                    if k.startswith(f"{symbol}:"):
                        del self._last_alerted[k]
                # Clear persisted signals from DB
                self._delete_signals(symbol)
                # Clear cached SMC OB state — consistent with user's spec
                # that OB info lives only as long as the symbol is watched.
                try:
                    from storage.db_operations import get_db
                    get_db().delete_smc_ob_state_for_symbol(symbol)
                except Exception as e:
                    print(f"[SMC] OB cleanup error for {symbol}: {e}")
                
                # === Volumized Radar hook ===
                # If the symbol was being tracked by the radar (24h TTL),
                # a manual remove counts as a "user rejection" — bump the
                # manual counter and set cooldown so the radar doesn't
                # immediately re-add the same symbol next scan. Best-effort:
                # if the DB call fails, the watchlist removal still completes.
                try:
                    from storage.db_operations import get_db as _gd
                    _gd().volradar_remove(symbol, reason='manual',
                                          cooldown_hours=6)
                except Exception as e:
                    print(f"[SMC] volradar manual hook error: {e}")
                
                return {'ok': True, 'watchlist': list(self._watchlist)}
        return {'ok': False, 'reason': 'Not in watchlist'}
    
    def _normalize_symbol(self, s: str) -> str:
        if not s:
            return ''
        s = s.strip().upper().replace('.P', '').replace(' ', '')
        if not s:
            return ''
        if not s.endswith('USDT'):
            s += 'USDT'
        return s
    
    # ========================================
    # Public API — Settings
    # ========================================
    
    def get_settings(self) -> Dict:
        with self._lock:
            return dict(self._settings)
    
    def update_settings(self, new: Dict) -> Dict:
        with self._lock:
            allowed = ['enabled', 'alert_mode', 'recency_minutes', 'interval_secs', 'telegram_alerts',
                       'swing_size', 'timeframe', 'internal_size',
                       'deduplicate_signals', 'smc_refire_same_dir',
                       'htf_enabled', 'htf_timeframe', 'htf_method',
                       'htf_ema_fast', 'htf_ema_slow', 'htf_ema_trend',
                       'htf_internal_size',
                       # OB filter
                       'ob_filter_enabled', 'ob_filter_timeframe',
                       'ob_filter_choch_only',
                       # 🧮 сигнали через VSV-монітор
                       'mm_gate_enabled', 'mm_gate_banner',
                       'mmo_gate_enabled', 'mmo_gate_banner',
                       'mmc_gate_enabled', 'mmc_gate_banner',
                       'mmf_gate_enabled', 'mmf_gate_banner',
                       'mmp_gate_enabled', 'mmp_gate_banner',
                       'mmd_gate_enabled', 'mmd_gate_banner',
                       'mmr_gate_enabled', 'mmr_gate_banner',
                       'mms_gate_enabled', 'mms_gate_banner',
                       'mm_gate_strength',
                       'liq_gate_enabled',
                       'spring_enabled', 'spring_gate_enabled', 'spring_min_pot',
                       'spring_charge_gate_enabled', 'spring_min_charge',
                       'sprw_gate_enabled', 'sprw_gate_banner',
                       'sprx_gate_enabled', 'sprx_gate_banner', 'sprx_scan_signals',
                       'spbx_gate_enabled', 'spbw_gate_enabled',
                       'ai_signal_enabled', 'ai_min_charge',
                       'ai_learning_enabled',
                       # 🆕 Алерт «новий OB на графіку» (лише повідомлення)
                       'ob_alert_enabled', 'ob_alert_htf',
                       'ob_alert_htf_enabled', 'ob_alert_dedup',
                       'ob_alert_signal', 'ob_alert_max_lag_sec',
                       'ob_alert_tags',
                       # 💧 Фільтр ліквідності за напрямком
                       'liq_filter_enabled', 'liq_filter_exchange',
                       'liq_filter_bars', 'liq_filter_min_pct',
                       'liq_filter_ttl_sec',
                       # PD Zone filter (threshold-based)
                       'use_pd_zone_filter', 'pd_zone_timeframe',
                       'pd_long_max_pct', 'pd_short_min_pct',
                       # CTR/STC timeframe (general — drives CTR everywhere)
                       'ctr_timeframe',
                       # Forecast filter (1H/4H multi-horizon prediction)
                       'forecast_1h_filter_enabled', 'forecast_4h_filter_enabled',
                       'forecast_combine_mode', 'forecast_min_strength',
                       'forecast_strength_filter_enabled',
                       # POC filter («краще LONG/SHORT») + параметри (як на чарті)
                       'poc_filter_enabled', 'poc_filter_market',
                       'poc_filter_tf', 'poc_filter_window_days',
                       # Decision-вердикт фільтр (осн. напрямок)
                       'decision_filter_enabled',
                       # Display: Strong High / Weak Low (swing extremes)
                       'show_swing_hl_enabled', 'swing_hl_timeframe',
                       # Volumized OB Trend (Pine port)
                       'use_volumized_ob', 'volumized_timeframe',
                       'volumized_swing_length', 'volumized_ob_end_method',
                       'volumized_max_atr_mult', 'volumized_zone_count',
                       'volumized_combine_obs',
                       'info_vob_enabled', 'info_vob_swing_length',
                       'info_vob_ob_end_method', 'info_vob_max_atr_mult',
                       'info_vob_zone_count', 'info_vob_combine_obs',
                       # Типи сигналів (ALERTS)
                       'choch_alerts_enabled', 'vob_alert_enabled',
                       'vob_alert_max_age_bars', 'vob_one_per_ob']
            
            # Detect changes that require cache reset
            old_tf = self._settings.get('timeframe', DEFAULT_TIMEFRAME)
            old_isize = self._settings.get('internal_size', DEFAULT_INTERNAL_SIZE)
            old_htf_tf = self._settings.get('htf_timeframe', '15m')
            old_htf_method = self._settings.get('htf_method', 'EMA Trend')
            old_htf_isize = self._settings.get('htf_internal_size', 3)
            
            for k in allowed:
                if k in new:
                    self._settings[k] = new[k]
            
            # Validate alert_mode
            if self._settings.get('alert_mode') not in ('choch', 'choch_bos', 'choch_or_bos'):
                self._settings['alert_mode'] = DEFAULT_ALERT_MODE

            # Типи сигналів — булеві тумблери
            self._settings['choch_alerts_enabled'] = bool(self._settings.get('choch_alerts_enabled', True))
            self._settings['vob_alert_enabled'] = bool(self._settings.get('vob_alert_enabled', False))
            self._settings['vob_one_per_ob'] = bool(self._settings.get('vob_one_per_ob', False))
            
            # Validate recency_minutes (0=off, or 30/60/120)
            try:
                rm = int(self._settings.get('recency_minutes', DEFAULT_RECENCY_MINUTES))
                if rm not in ALLOWED_RECENCY_MINUTES:
                    # Snap unknown values: <=0 → off, else nearest allowed
                    rm = 0 if rm <= 0 else min(
                        (a for a in ALLOWED_RECENCY_MINUTES if a > 0),
                        key=lambda a: abs(a - rm))
                self._settings['recency_minutes'] = rm
            except (TypeError, ValueError):
                self._settings['recency_minutes'] = DEFAULT_RECENCY_MINUTES
            
            # Clamp interval
            try:
                # ⚡ ОДНОРАЗОВА МІГРАЦІЯ: у старих інсталяціях збережено 60с
                # (тодішній дефолт), коли цикл був повільний. Тепер цикл швидкий
                # (паралельний префетч), тож така пауза лише додає затримку
                # сигналу. Переводимо на короткий інтервал ОДИН раз; після цього
                # значення користувача поважається завжди.
                if not self._settings.get('interval_migrated_v2'):
                    if int(self._settings.get('interval_secs', 60) or 60) >= 60:
                        self._settings['interval_secs'] = DEFAULT_INTERVAL_SECS
                    self._settings['interval_migrated_v2'] = True
                self._settings['interval_secs'] = max(5, min(600, int(self._settings.get('interval_secs', DEFAULT_INTERVAL_SECS))))
            except:
                self._settings['interval_secs'] = DEFAULT_INTERVAL_SECS
            
            # Clamp swing_size
            try:
                self._settings['swing_size'] = max(10, min(200, int(self._settings.get('swing_size', 50))))
            except:
                self._settings['swing_size'] = 50
            
            # Validate timeframe
            if self._settings.get('timeframe') not in ALLOWED_TIMEFRAMES:
                self._settings['timeframe'] = DEFAULT_TIMEFRAME
            
            # Clamp internal_size
            try:
                self._settings['internal_size'] = max(2, min(20, int(self._settings.get('internal_size', 5))))
            except:
                self._settings['internal_size'] = DEFAULT_INTERNAL_SIZE
            
            # === HTF settings validation ===
            # htf_enabled is bool — coerce
            self._settings['htf_enabled'] = bool(self._settings.get('htf_enabled', False))
            
            # deduplicate_signals — coerce to bool
            self._settings['deduplicate_signals'] = bool(self._settings.get('deduplicate_signals', True))
            self._settings['smc_refire_same_dir'] = bool(self._settings.get('smc_refire_same_dir', False))
            
            # htf_timeframe — same allowed set + 1d
            allowed_htf_tfs = ALLOWED_TIMEFRAMES + ['1d']
            if self._settings.get('htf_timeframe') not in allowed_htf_tfs:
                self._settings['htf_timeframe'] = '15m'
            
            # htf_method
            if self._settings.get('htf_method') not in ALLOWED_HTF_METHODS:
                self._settings['htf_method'] = 'EMA Trend'
            
            # EMA periods
            try:
                self._settings['htf_ema_fast'] = max(3, min(100, int(self._settings.get('htf_ema_fast', 9))))
            except:
                self._settings['htf_ema_fast'] = 9
            try:
                self._settings['htf_ema_slow'] = max(5, min(200, int(self._settings.get('htf_ema_slow', 21))))
            except:
                self._settings['htf_ema_slow'] = 21
            try:
                self._settings['htf_ema_trend'] = max(10, min(200, int(self._settings.get('htf_ema_trend', 50))))
            except:
                self._settings['htf_ema_trend'] = 50
            
            # Internal Structure size (Pine SMC pivot size on HTF)
            try:
                self._settings['htf_internal_size'] = max(2, min(20, int(self._settings.get('htf_internal_size', 3))))
            except:
                self._settings['htf_internal_size'] = 3
            
            # === OB Filter validation ===
            # Boolean toggle — coerce in case the UI sent string/None
            self._settings['ob_filter_enabled'] = bool(
                self._settings.get('ob_filter_enabled', False))
            # Timeframe — only allow the four user-requested options.
            # Anything else (including 5m, 1m, 1d) silently snaps to 1h.
            ALLOWED_OB_TFS = ('15m', '30m', '1h', '4h')
            if self._settings.get('ob_filter_timeframe') not in ALLOWED_OB_TFS:
                self._settings['ob_filter_timeframe'] = '1h'
            # «Лише з CHoCH» — булевий тумблер, дефолт УВІМК.
            self._settings['ob_filter_choch_only'] = bool(
                self._settings.get('ob_filter_choch_only', True))
            for _gk in ('mm_gate_enabled', 'mm_gate_banner',
                        'mmo_gate_enabled', 'mmo_gate_banner',
                        'mmc_gate_enabled', 'mmc_gate_banner',
                        'mmf_gate_enabled', 'mmf_gate_banner',
                        'mmp_gate_enabled', 'mmp_gate_banner',
                        'mmd_gate_enabled', 'mmd_gate_banner',
                        'mmr_gate_enabled', 'mmr_gate_banner',
                        'mms_gate_enabled', 'mms_gate_banner',
                        'sprw_gate_enabled', 'sprw_gate_banner',
                        'sprx_gate_enabled', 'sprx_gate_banner',
                        'spbx_gate_enabled', 'spbw_gate_enabled',
                        'mm_gate_strength'):
                self._settings[_gk] = bool(self._settings.get(_gk, False))
            self._settings['sprx_scan_signals'] = bool(self._settings.get('sprx_scan_signals', True))
            self._settings['liq_gate_enabled'] = bool(
                self._settings.get('liq_gate_enabled', False))
            self._settings['spring_enabled'] = bool(
                self._settings.get('spring_enabled', True))
            if not self._settings['spring_enabled']:
                self._spring = {}   # застиглі числа виглядали б живими
            self._settings['spring_gate_enabled'] = bool(
                self._settings.get('spring_gate_enabled', True))
            try:
                self._settings['spring_min_pot'] = max(0, min(100, int(float(
                    self._settings.get('spring_min_pot', 40)))))
            except (TypeError, ValueError):
                self._settings['spring_min_pot'] = 40
            self._settings['spring_charge_gate_enabled'] = bool(
                self._settings.get('spring_charge_gate_enabled', False))
            try:
                self._settings['spring_min_charge'] = max(0, min(100, int(float(
                    self._settings.get('spring_min_charge', 50)))))
            except (TypeError, ValueError):
                self._settings['spring_min_charge'] = 50
            # 🤖 Сигнали ШІ
            self._settings['ai_signal_enabled'] = bool(self._settings.get('ai_signal_enabled', False))
            for _k in ('ai_professional_enabled', 'ai_professional_require_model'):
                self._settings.pop(_k, None)      # прибрано 17.11 (єдиний мозок)
            self._settings['ai_learning_enabled'] = bool(
                self._settings.get('ai_learning_enabled', True))
            for _k, _d in (('ai_min_charge', 65),):
                try:
                    self._settings[_k] = max(0, min(100, int(float(self._settings.get(_k, _d)))))
                except (TypeError, ValueError):
                    self._settings[_k] = _d

            # === 🆕 Алерт «новий OB»: валідація ===
            self._settings['ob_alert_enabled'] = bool(
                self._settings.get('ob_alert_enabled', True))
            # Старший TF: той самий набір, що у воріт, АБО порожньо = не питати.
            _ah = str(self._settings.get('ob_alert_htf', '4h') or '').strip().lower()
            self._settings['ob_alert_htf'] = _ah if _ah in ALLOWED_OB_TFS else (
                '' if _ah in ('', 'off', 'none') else '4h')
            # 🆕 Другий TF (вимога ЗБІГУ) · дедуп «1 на тренд» · торговий сигнал
            self._settings['ob_alert_htf_enabled'] = bool(
                self._settings.get('ob_alert_htf_enabled', True))
            self._settings['ob_alert_dedup'] = bool(
                self._settings.get('ob_alert_dedup', True))
            self._settings['ob_alert_signal'] = bool(
                self._settings.get('ob_alert_signal', False))
            # Вікно свіжості: 0 = АВТО (один бар TF воріт). Відʼємне → 0.
            try:
                _aml = float(self._settings.get('ob_alert_max_lag_sec', 0) or 0)
            except (TypeError, ValueError):
                _aml = 0.0
            self._settings['ob_alert_max_lag_sec'] = max(0.0, _aml)
            self._settings['ob_alert_tags'] = _oba_mod().tag_mode_of(
                self._settings.get('ob_alert_tags', 'both'))

            # === 💧 Фільтр ліквідності: валідація ===
            self._settings['liq_filter_enabled'] = bool(
                self._settings.get('liq_filter_enabled', False))
            # Біржа — лише ті, для яких є поштучний OI (`liq_scan._OI_ONE`).
            if self._settings.get('liq_filter_exchange') not in (
                    'binance', 'bybit', 'mexc', 'bingx'):
                self._settings['liq_filter_exchange'] = 'binance'
            # Історія: 24 год … 1000 барів (стеля самого liq_scan).
            try:
                _lb = int(float(self._settings.get('liq_filter_bars', 336)))
            except (TypeError, ValueError):
                _lb = 336
            self._settings['liq_filter_bars'] = max(24, min(_lb, 1000))
            # Поріг 0..100. ⚠️ 0 НЕ вимикає фільтр — для цього є тумблер;
            # 0 означає «будь-яка ліквідність підходить» (усе проходить).
            try:
                _lp = float(self._settings.get('liq_filter_min_pct', 75.0))
            except (TypeError, ValueError):
                _lp = 75.0
            self._settings['liq_filter_min_pct'] = max(0.0, min(_lp, 100.0))
            try:
                _lt = float(self._settings.get('liq_filter_ttl_sec', 300))
            except (TypeError, ValueError):
                _lt = 300.0
            self._settings['liq_filter_ttl_sec'] = max(30.0, min(_lt, 3600.0))
            # Параметри змінились → старий зріз більше не описує те, що
            # питає користувач. Кеш скидаємо, інакше фільтр ще 5 хв відповідав
            # би за СТАРОЮ біржею/глибиною.
            try:
                self._liq_filter_cache.clear()
            except Exception:
                pass
            
            # === PD Zone Filter validation ===
            # Boolean toggle. Default True (set in DEFAULT_SETTINGS), but
            # update_settings can omit it — coerce explicitly so flipping
            # from True to False through the UI sticks. Without this cast,
            # an empty string from a missing form field would resolve as
            # truthy through `or` chains downstream.
            self._settings['use_pd_zone_filter'] = bool(
                self._settings.get('use_pd_zone_filter', True))
            # PD Zone TF: same allowed list as OB Filter. Falls back to
            # 1h if the supplied value is unknown — 1h is the default
            # because it gives a wider, more stable swing context than
            # 15m which compresses too often for clean PD zones.
            ALLOWED_PD_TFS = ('15m', '30m', '1h', '4h')
            if self._settings.get('pd_zone_timeframe') not in ALLOWED_PD_TFS:
                self._settings['pd_zone_timeframe'] = '1h'

            # CTR/STC timeframe (general setting).
            if self._settings.get('ctr_timeframe') not in ('5m', '15m', '30m', '1h', '2h', '4h'):
                self._settings['ctr_timeframe'] = '1h'
            
            # PD Zone thresholds — clamp to [0, 100] and ensure short ≤ long.
            # If the UI sends nonsense values (negative, >100, or short>long
            # which would create a contradictory gate), snap back to safe
            # defaults (75/25). We don't error — silent correction prevents
            # the filter from breaking signal flow when settings are typed
            # incorrectly.
            try:
                lm = float(self._settings.get('pd_long_max_pct', 75))
                sm = float(self._settings.get('pd_short_min_pct', 25))
                # Clamp to valid percentage range
                lm = max(0.0, min(100.0, lm))
                sm = max(0.0, min(100.0, sm))
                # Ensure short threshold ≤ long threshold. If user sets
                # them swapped, restore defaults — both being equal is
                # technically valid but creates a single fence point with
                # no buffer, which is unusual; let the user reset manually.
                if sm > lm:
                    lm, sm = 75.0, 25.0
                self._settings['pd_long_max_pct'] = lm
                self._settings['pd_short_min_pct'] = sm
            except (ValueError, TypeError):
                self._settings['pd_long_max_pct'] = 75.0
                self._settings['pd_short_min_pct'] = 25.0
            
            # === Volumized OB Trend validation ===
            # All 5 algorithm-affecting Pine parameters + the TF selector.
            # Each falls back to its DEFAULT_SETTINGS value on bad input,
            # never accepting silently corrupting values.
            ALLOWED_VOL_TFS = ('5m', '15m', '30m', '1h', '4h')
            if self._settings.get('volumized_timeframe') not in ALLOWED_VOL_TFS:
                self._settings['volumized_timeframe'] = '1h'
            
            try:
                sl = int(self._settings.get('volumized_swing_length', 10))
                # Pine minval = 3 (line 24: `input.int(10, ..., minval=3)`)
                self._settings['volumized_swing_length'] = max(3, sl)
            except (ValueError, TypeError):
                self._settings['volumized_swing_length'] = 10
            
            if self._settings.get('volumized_ob_end_method') not in ('Wick', 'Close'):
                self._settings['volumized_ob_end_method'] = 'Wick'
            
            try:
                mam = float(self._settings.get('volumized_max_atr_mult', 3.5))
                # Pine has no explicit max but 50× ATR is already absurd.
                # Negative or zero would disable all OBs (size > 0 always).
                self._settings['volumized_max_atr_mult'] = max(0.1, min(50.0, mam))
            except (ValueError, TypeError):
                self._settings['volumized_max_atr_mult'] = 3.5
            
            if self._settings.get('volumized_zone_count') not in ('One', 'Low', 'Medium', 'High'):
                self._settings['volumized_zone_count'] = 'Low'
            
            self._settings['volumized_combine_obs'] = bool(
                self._settings.get('volumized_combine_obs', True))

            # === 📦 Volumized OB · інфосайт (None = як у блоці бота) ===
            self._settings['info_vob_enabled'] = (
                self._settings.get('info_vob_enabled') is not False)
            _iv = self._settings.get('info_vob_swing_length')
            if _iv is not None:
                try:
                    self._settings['info_vob_swing_length'] = max(3, int(_iv))
                except (ValueError, TypeError):
                    self._settings['info_vob_swing_length'] = None
            if self._settings.get('info_vob_ob_end_method') not in (None, 'Wick', 'Close'):
                self._settings['info_vob_ob_end_method'] = None
            _iv = self._settings.get('info_vob_max_atr_mult')
            if _iv is not None:
                try:
                    self._settings['info_vob_max_atr_mult'] = max(0.1, min(50.0, float(_iv)))
                except (ValueError, TypeError):
                    self._settings['info_vob_max_atr_mult'] = None
            if self._settings.get('info_vob_zone_count') not in (None, 'One', 'Low', 'Medium', 'High'):
                self._settings['info_vob_zone_count'] = None
            _iv = self._settings.get('info_vob_combine_obs')
            if _iv is not None:
                self._settings['info_vob_combine_obs'] = bool(_iv)

            # === Forecast min-strength validation ===
            if str(self._settings.get('forecast_min_strength', 'strong')).lower() \
                    not in ('off', 'moderate', 'strong'):
                self._settings['forecast_min_strength'] = 'strong'
            self._settings['forecast_strength_filter_enabled'] = bool(
                self._settings.get('forecast_strength_filter_enabled', False))

            # === POC filter validation (параметри як на чарті) ===
            self._settings['poc_filter_enabled'] = bool(
                self._settings.get('poc_filter_enabled', False))
            _pm = str(self._settings.get('poc_filter_market', 'futures')).lower()
            self._settings['poc_filter_market'] = 'spot' if _pm.startswith('sp') else 'futures'
            if self._settings.get('poc_filter_tf') not in ('15m', '30m', '1h', '4h', '1d'):
                self._settings['poc_filter_tf'] = '1h'
            try:
                _wd = float(self._settings.get('poc_filter_window_days', 3) or 3)
                self._settings['poc_filter_window_days'] = max(1, min(30, _wd))
            except (TypeError, ValueError):
                self._settings['poc_filter_window_days'] = 3
            self._settings['decision_filter_enabled'] = bool(
                self._settings.get('decision_filter_enabled', False))

            # === Strong High / Weak Low (Display) validation ===
            self._settings['show_swing_hl_enabled'] = bool(
                self._settings.get('show_swing_hl_enabled', False))
            ALLOWED_SWINGHL_TFS = ('5m', '15m', '30m', '1h', '4h', '1d')
            if self._settings.get('swing_hl_timeframe') not in ALLOWED_SWINGHL_TFS:
                self._settings['swing_hl_timeframe'] = '1h'

            # Reset cache on relevant changes
            new_tf = self._settings['timeframe']
            new_isize = self._settings['internal_size']
            new_htf_tf = self._settings['htf_timeframe']
            new_htf_method = self._settings['htf_method']
            new_htf_isize = self._settings['htf_internal_size']
            
            tf_changed = (new_tf != old_tf or new_isize != old_isize)
            htf_changed = (new_htf_tf != old_htf_tf or 
                           new_htf_method != old_htf_method or
                           new_htf_isize != old_htf_isize)
            
            if tf_changed:
                self._cache.clear()
                self._first_scan_done.clear()
                self._seen_events.clear()
                self._pending_choch.clear()
                # Don't drop signal_markers from DB — they represent historical
                # facts (alerts that did fire). Just reload from DB to keep
                # in-memory copy fresh.
                self._signal_markers.clear()
                self._load_all_signals()
                print(f"[SMC] Settings changed: tf {old_tf}→{new_tf}, "
                      f"size {old_isize}→{new_isize}. Cache cleared.")
            if htf_changed or tf_changed:
                self._htf_cache.clear()
                if htf_changed:
                    print(f"[SMC] HTF changed: {old_htf_tf}/{old_htf_method} → "
                          f"{new_htf_tf}/{new_htf_method}. HTF cache cleared.")
            
            self._persist_settings()
            return dict(self._settings)
    
    def get_timeframe(self) -> str:
        return self._settings.get('timeframe', DEFAULT_TIMEFRAME)
    
    def get_display_label(self) -> str:
        return TIMEFRAME_LABELS.get(self.get_timeframe(), self.get_timeframe().upper())
    
    def get_internal_size(self) -> int:
        try:
            return int(self._settings.get('internal_size', DEFAULT_INTERNAL_SIZE))
        except:
            return DEFAULT_INTERNAL_SIZE

    def get_htf_settings(self) -> Dict:
        return {
            'enabled': bool(self._settings.get('htf_enabled', False)),
            'timeframe': self._settings.get('htf_timeframe', '15m'),
            'method': self._settings.get('htf_method', 'EMA Trend'),
            'ema_fast': int(self._settings.get('htf_ema_fast', 9)),
            'ema_slow': int(self._settings.get('htf_ema_slow', 21)),
            'ema_trend': int(self._settings.get('htf_ema_trend', 50)),
            'internal_size': int(self._settings.get('htf_internal_size', 3)),
        }
    
    def is_enabled(self) -> bool:
        return self._settings.get('enabled', True)
    
    def set_enabled(self, enabled: bool):
        self._settings['enabled'] = enabled
        self._persist_settings()
        if enabled and not self._running:
            self.start()
        elif not enabled and self._running:
            self._running = False
    
    # ========================================
    # Lifecycle
    # ========================================
    
    def _wl_seed_run(self):
        """➕ 30.12: разово додає монети, що стабільно в плюсі на архіві бірж.

        Лише ті, яких ще немає, і лише поки є місце (`MAX_WATCHLIST`);
        кожна проходить звичайну перевірку `add_symbol` (свічки на біржі).
        Позначка в БД — повторно не додаємо, вибір людини поважається
        (прибрану монету бот не поверне)."""
        try:
            if self.db.get_setting(WL_SEED_KEY, False):
                return
        except Exception:
            return
        done = []
        for sym in WL_SEED_3012:
            try:
                r = self.add_symbol(sym, source='manual')
                if r.get('ok'):
                    done.append(sym)
                else:
                    print(f"[SMC] ➕ {sym}: {r.get('reason')}")
            except Exception as e:
                print(f"[SMC] ➕ {sym}: {e}")
        try:
            self.db.set_setting(WL_SEED_KEY, {'t': time.time(), 'added': done})
        except Exception:
            pass
        print(f"[SMC] ➕ Watchlist: додано {len(done)} — {', '.join(done)}")

    def start(self):
        if self._running:
            return
        if not self.is_enabled():
            print("[SMC] Disabled in settings, not starting")
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="SMCScanner")
        self._thread.start()
        try:
            threading.Thread(target=self._wl_seed_run, daemon=True,
                             name='smc-wl-seed').start()
        except Exception:
            pass
        print(f"[SMC] ✅ Started: timeframe={self.get_timeframe()}, "
              f"interval={self._settings['interval_secs']}s, "
              f"watchlist={len(self._watchlist)}, "
              f"alert_mode={self._settings['alert_mode']}")
    
    def stop(self):
        self._running = False
    
    def _loop(self):
        print("[SMC] 🧵 Thread started")
        time.sleep(15)  # initial delay
        while self._running:
            try:
                self._scan()
            except Exception as e:
                self._errors += 1
                if self._errors <= 5:
                    print(f"[SMC] Scan error: {e}")
            
            interval = self._settings.get('interval_secs', DEFAULT_INTERVAL_SECS)
            for _ in range(interval):
                if not self._running:
                    return
                time.sleep(1)
    
    def _scan_extra(self) -> List[str]:
        """📡 Монети таблиці «🔭 Пружина — скан біржі», яких НЕМАЄ в WATCHLIST,
        але які сканер сигналів мусить вести (вимога 15.11: «Сигнали не
        проходять через "Пружина — скан біржі" — немає реакції на ці монети»).
        Без цього сигнали (CHoCH / VOB / 🆕 Новий OB) рахувались ЛИШЕ для
        WATCHLIST, і ворота «Через Пружину скан» фактично ніколи не бачили
        монет своєї таблиці. Тумблер `sprx_scan_signals` (деф. УВІМК), стеля
        `SPRX_SIGNAL_CAP`. Рушій скану — лише вже піднятий модуль процесу
        (`sys.modules`), без копії."""
        if not self._settings.get('sprx_scan_signals', True):
            return []
        mod = sys.modules.get('detection.spring_scan')
        if mod is None or not hasattr(mod, 'signal_symbols'):
            return []
        try:
            wl = set(self._watchlist)
            return [S for S in (mod.signal_symbols(SPRX_SIGNAL_CAP) or [])
                    if S and S not in wl]
        except Exception:
            return []

    def scan_universe(self) -> List[str]:
        """Усі монети, які веде скан-цикл: WATCHLIST + монети 🔭 скан-таблиці."""
        return list(self._watchlist) + SMCScanner._scan_extra(self)

    def _scan(self):
        _univ = self.scan_universe()
        if not _univ:
            return
        
        from detection.market_data import get_market_data
        from detection.smc_structure import detect_smc_structure

        md = get_market_data()
        self._scan_count += 1

        # CONTINUOUS LIQ-MAP REGISTRATION: register EVERY watchlist coin with
        # the liquidation-map daemon each scan cycle. The liq-map only tracks
        # BTC/ETH + on-demand symbols (30-min TTL). Without this, watchlist
        # coins that aren't FF-flagged or recently viewed in the UI have no
        # fuel data → "Liq-палива немає даних". Re-requesting every scan keeps
        # the whole watchlist inside the TTL so all coins always have data.
        try:
            from detection.liquidation_map.liquidation_map import get_liquidation_map
            lm = get_liquidation_map()
            if lm:
                for sym in _univ:
                    try:
                        lm.request_symbol(sym)
                    except Exception:
                        pass
        except Exception as e:
            if self._errors <= 5:
                print(f"[SMC] liqmap register error: {e}")

        # ⚡ ПАРАЛЕЛЬНИЙ ПРЕФЕТЧ БАРІВ — головний важіль швидкості циклу.
        # Заміряно: мережа ≈53% часу циклу, бо на монету йде ~7 HTTP-запитів
        # (3000 барів = 3 сторінки по 1000 на КОЖЕН TF). Обробка мусить лишатись
        # ПОСЛІДОВНОЮ (спільний стан, сигнали, БД), а ось ЗАВАНТАЖЕННЯ — суто
        # мережеве очікування, його безпечно робити паралельно: результат просто
        # кладеться в кеш `self._prefetch`, який далі читає той самий цикл.
        self._prefetch = {}

        # ⚡ ШВИДКА СМУГА OB — ЩОБ РЕАКЦІЯ НА НОВИЙ OB БУЛА СЕКУНДНОЮ.
        #
        # Вимога: «моментальна реакція на появу на графіку нового OB». Вузьке
        # місце було не в детекції, а в ЧЕРЗІ: `_update_smc_ob` викликається в
        # ПОСЛІДОВНОМУ проході, тож монета №33 дізнавалась про свій новий блок
        # аж у кінці циклу — затримка до повного циклу (хвилини).
        #
        # ⚠️ СТОЇТЬ ПЕРЕД ПОВНИМ ПРЕФЕТЧЕМ — і це головне. Повний префетч тягне
        # ~10 HTTP на монету (3000 барів × кілька TF) і сам з'їдає десятки
        # секунд; після нього «швидка» смуга вже не швидка. Тут вона тягне РІВНО
        # (ob_tf, 700) — один запит на монету, паралельно.
        # ⚠️ КЛЮЧОВА ЕКОНОМІЯ: OB рахується по ЗАКРИТИХ барах, отже змінитись він
        # може ЛИШЕ коли закрився бар TF воріт. Тому смуга працює НЕ щоцикл, а
        # РІВНО на першому циклі після закриття бару (для 1h — раз на годину);
        # решту циклів вона коштує один `if`.
        # ⚠️ Логіка НЕ дублюється: смуга кличе ТОЙ САМИЙ `_update_smc_ob`, а
        # `_ob_done_cycle` не дає звичайному проходу зробити ту саму роботу
        # вдруге в межах одного циклу.
        _lane_n = 0
        try:
            _lane_n = self._ob_fast_lane(md)
        except Exception as _fle:
            if self._errors <= 5:
                print(f"[SMC] OB fast lane error: {_fle}")

        try:
            _pf_specs = self._prefetch_specs()
            # ⚠️ Смуга вже стягнула і СПОЖИЛА (`pop`) бари `(ob_tf, 700)`, а
            # `_update_smc_ob` цього циклу пропускається по гейту — отже повний
            # префетч качав би ці 700 барів на КОЖНУ монету вдруге, і ніхто їх
            # не забрав би. Викидаємо саме цей набір (ліміт 700 унікальний для
            # OB-споживача: решта специфікацій бере 3000).
            if _lane_n:
                _ob_spec = (self._settings.get('ob_filter_timeframe', '1h'), 700)
                _pf_specs = [sp for sp in _pf_specs if sp != _ob_spec]
            if _pf_specs and len(_univ) > 1:
                _pf_t0 = time.time()
                self._prefetch_klines(md, _univ, _pf_specs)
                _pf_el = time.time() - _pf_t0
            else:
                _pf_el = 0.0
        except Exception as _pfe:
            _pf_el = 0.0
            if self._errors <= 5:
                print(f"[SMC] prefetch error: {_pfe}")

        # ⏱ ПРОФІЛЮВАННЯ циклу: скільки часу з'їдає кожен етап на монету.
        # Мережа (пагінація 3000 барів = ~3 запити на TF) — головний підозрюваний;
        # без вимірів оптимізувати наосліп не можна.
        _scan_t0 = time.time()
        _tm = {'main': 0.0, 'tf': 0.0, 'ob': 0.0, 'vob': 0.0}
        for symbol in _univ:
            if not self._running:
                return
            # ⚡ БАР TF ВОРІТ МІГ ЗАКРИТИСЬ ПРЯМО ЗАРАЗ, ПОСЕРЕД ПРОХОДУ.
            # Кейс LITUSDT (09.09): бар закрився о 21:00, а смуга кликалась лише
            # на ПОЧАТКУ циклу — реакція прийшла аж через **3хв 07с**, коли
            # почався наступний цикл. Перевірка тут коштує один `if` на монету
            # (`_ob_lane_due` — арифметика над `now // tf_secs`, без I/O), а
            # очікування зводить до однієї монети замість цілого циклу.
            try:
                self._ob_fast_lane(md)
            except Exception as _fle2:
                if self._errors <= 5:
                    print(f"[SMC] OB lane (mid-cycle) error: {_fle2}")
            try:
                # Fetch klines at configured timeframe
                tf = self.get_timeframe()
                _t0 = time.time()
                klines = self._pf_klines(md, symbol, tf, KLINES_LIMIT)
                _tm['main'] += time.time() - _t0

                if not klines or len(klines) < 50:
                    continue
                
                # ┌─────────────────────────────────────────────────────────┐
                # │ Two analyses, two purposes — matches TradingView:       │
                # │                                                         │
                # │ result_full     — live structure (all bars incl. live   │
                # │                   unclosed bar). Used for CHART display │
                # │                   so users see the same thing they'd    │
                # │                   see on TradingView in real time.      │
                # │                                                         │
                # │ result_closed   — confirmed structure (last bar dropped │
                # │                   so it's "frozen"). Used for ALERTS    │
                # │                   only. Mirrors Pine's default          │
                # │                   alertcondition() behavior of firing   │
                # │                   only on bar close.                    │
                # │                                                         │
                # │ Why both? On the chart we want responsiveness — see     │
                # │ structure form in real time. For alerts we want         │
                # │ stability — no signal until the bar is actually closed. │
                # │ This is exactly how TV indicators behave.               │
                # └─────────────────────────────────────────────────────────┘
                isize = self.get_internal_size()
                ssize = int(self._settings.get('swing_size', 50))
                
                result_full = detect_smc_structure(klines, internal_size=isize,
                                                     swing_size=ssize)
                
                klines_closed = klines[:-1] if len(klines) > 1 else klines
                result_closed = detect_smc_structure(klines_closed, internal_size=isize,
                                                       swing_size=ssize)
                
                # Cache full klines + full structure for chart display
                with self._lock:
                    self._cache[symbol] = {
                        'klines': klines,
                        'analysis': result_full,
                        'updated_at': time.time(),
                    }
                
                # === Compute HTF Bias (used by alert filter) ===
                htf_settings = self.get_htf_settings()
                htf_bias = self._compute_htf_bias(symbol, md, htf_settings,
                                                    swing_trend=result_closed.get('swing', {}).get('trend', 0))
                with self._lock:
                    self._htf_cache[symbol] = htf_bias
                
                # === Update Forecast 1H + CTR via forecast engine ===
                # Best-effort, never blocks scan loop on error.
                # IMPORTANT: we pass klines_closed (last bar dropped) so STC
                # is computed only on confirmed candles — matches Pine
                # behavior where ta.crossover() on barclose only fires after
                # the bar is sealed. Using full klines would let an in-progress
                # wick fire transient CTR signals that retract before close.
                try:
                    from detection.forecast_engine import get_forecast_engine
                    fe = get_forecast_engine()
                    if fe:
                        fe.update(symbol, ltf_klines=klines_closed,
                                  ctr_tf=self._settings.get('ctr_timeframe', '1h'))
                except Exception as fe_err:
                    if self._errors <= 5:
                        print(f"[SMC] Forecast update error for {symbol}: {fe_err}")
                
                # === Compute & persist OBs on all active timeframes ===
                # Three timeframes can need data this tick:
                #   1. main_tf (always — used for chart display, opposite_exit
                #      default, etc.)
                #   2. ob_filter_tf (entry gate, computed by _update_smc_ob)
                #   3. opposite_exit_tf (TM's exit rule, configurable)
                #   4. pd_zone_tf (PD Zone Filter — configurable, default 1h)
                # We build a per-TF cache so each unique TF is fetched and
                # SMC-detected at most once. Caches are scoped to this
                # symbol on this tick — discarded after.
                main_tf = self._settings.get('timeframe', '15m')
                ob_filter_tf = self._settings.get('ob_filter_timeframe', '1h')
                pd_zone_tf = self._settings.get('pd_zone_timeframe', '1h')
                
                # Collect TFs the TM might need (informational — TM gates
                # internally, but we still want OB rows ready in DB).
                opposite_exit_tf = main_tf  # safe default
                try:
                    from detection.trade_manager import get_trade_manager
                    tm = get_trade_manager()
                    if tm is not None:
                        # Always populate the configured exit TF, even when
                        # use_opposite_ob_exit is OFF — that way toggling it
                        # ON in the UI doesn't have to wait a full scan tick
                        # for the row to materialize.
                        opposite_exit_tf = tm._settings.get(
                            'opposite_ob_exit_timeframe', '15m')
                except Exception:
                    pass
                
                from detection.ob_detector import detect_last_order_block
                from detection.smc_structure import detect_smc_structure
                from storage.db_operations import get_db
                
                # Per-TF cache: avoids duplicate fetch+detect on the same
                # TF. Pre-populate main_tf with already-computed data.
                isize_v = self.get_internal_size()
                ssize_v = int(self._settings.get('swing_size', 50))
                tf_data = {
                    main_tf: {
                        'klines_closed': klines_closed,
                        'structure': result_closed,
                    },
                }
                
                def _tf_secs(t):
                    """Тривалість бару в секундах ('5m'→300, '1h'→3600)."""
                    t = (t or '').lower().strip()
                    try:
                        if t.endswith('m'):
                            return int(t[:-1]) * 60
                        if t.endswith('h'):
                            return int(t[:-1]) * 3600
                        if t.endswith('d'):
                            return int(t[:-1]) * 86400
                    except (TypeError, ValueError):
                        pass
                    return 900

                def _get_tf_data(tf, use_cache=True):
                    """Lazy fetch+compute structure for a given TF, with
                    per-tick caching. Returns dict or None on failure.
                    
                    Limit = 3000, щоб збігатися з кількістю барів, які TV
                    вантажить на графік (3000). Pine детектує OB у останніх
                    maxDistanceToLastBar=1750 барах і накопичує стан до 5000
                    (max_bars_back), тож 3000 барів дають той самий контекст
                    свінгів/ATR без runaway-вартості (один fetch на тік, кеш).
                    """
                    if tf in tf_data:
                        return tf_data[tf]
                    # ♻️ КЕШ МІЖ ЦИКЛАМИ (ZERO зміни якості): дані цього TF
                    # споживаються по ЗАКРИТИХ барах, тож вони НЕ змінюються,
                    # доки не закриється наступний бар. Цикл ~4хв, а 1H-бар
                    # закривається раз на годину → раніше ми даремно качали
                    # 3000 барів ~15 разів на годину. Кеш дійсний РІВНО до
                    # моменту закриття поточного (форміруючого) бару.
                    # Для Volumized TF викликаємо з use_cache=False — там
                    # потрібен ЖИВИЙ бар на кожному циклі.
                    _ck = f"{symbol}|{tf}"
                    _xc = getattr(self, '_tf_xcache', None)
                    if _xc is None:
                        self._tf_xcache = _xc = {}
                    if use_cache:
                        _hit = _xc.get(_ck)
                        if _hit and time.time() < _hit[0]:
                            tf_data[tf] = _hit[1]
                            return _hit[1]
                    _tf_t0 = time.time()
                    try:
                        kl = self._pf_klines(md, symbol, tf, 3000)
                        _tm['tf'] += time.time() - _tf_t0
                        if not kl or len(kl) < 220:
                            tf_data[tf] = None
                            return None
                        kl_closed = kl[:-1] if len(kl) >= 2 else kl
                        result = detect_smc_structure(
                            kl_closed,
                            internal_size=isize_v, swing_size=ssize_v)
                        tf_data[tf] = {
                            # 🔴 'klines' = СИРІ бари ВКЛЮЧНО з живим (форміруючим).
                            # РАНІШЕ цього ключа НЕ БУЛО → `vol_data.get('klines') or
                            # klines_closed` мовчки падало на ЗАКРИТІ бари, попри
                            # задокументовану вимогу «детекція на ЖИВОМУ барі».
                            # Через це VOB-сигнал спізнювався до 1 TF (5хв) і
                            # розходився з панеллю (яка рахує з живим баром).
                            'klines': kl,
                            'klines_closed': kl_closed,
                            'structure': result,
                        }
                        if use_cache:
                            # дійсний до моменту закриття ПОТОЧНОГО (останнього) бару
                            try:
                                _tl = int(kl[-1].get('t') or 0)
                                _tl = _tl / 1000.0 if _tl > 1e12 else float(_tl)
                                _xc[_ck] = (_tl + _tf_secs(tf), tf_data[tf])
                            except (TypeError, ValueError, IndexError):
                                pass
                        return tf_data[tf]
                    except Exception as e:
                        if self._errors <= 5:
                            print(f"[SMC] TF data fetch error {symbol}@{tf}: {e}")
                        tf_data[tf] = None
                        return None
                
                # 1) main_tf — always compute using already-fetched klines
                try:
                    ob_main = detect_last_order_block(
                        klines=klines_closed,
                        pivots=result_closed.get('internal', {}).get('pivots', []),
                        events=result_closed.get('internal', {}).get('events', []),
                    )
                    self._upsert_ob_state(symbol, main_tf, ob_main)
                except Exception as ob_main_err:
                    if self._errors <= 5:
                        print(f"[SMC] Main-TF OB compute error for {symbol}: {ob_main_err}")
                    ob_main = None
                
                # 2) ob_filter_tf — handled by _update_smc_ob below
                try:
                    _ob_t0 = time.time()
                    self._update_smc_ob(symbol, md)
                    _tm['ob'] += time.time() - _ob_t0
                except Exception as ob_err:
                    if self._errors <= 5:
                        print(f"[SMC] OB update error for {symbol}: {ob_err}")
                
                # 3) opposite_exit_tf — only compute OB if it's a NEW TF (not
                # main_tf and not ob_filter_tf). The cache helper handles the
                # lazy fetch; reuses prior compute if pd_zone_tf landed first.
                if opposite_exit_tf and \
                   opposite_exit_tf not in (main_tf, ob_filter_tf):
                    try:
                        td_extra = _get_tf_data(opposite_exit_tf)
                        if td_extra:
                            ob_extra = detect_last_order_block(
                                klines=td_extra['klines_closed'],
                                pivots=td_extra['structure'].get('internal', {}).get('pivots', []),
                                events=td_extra['structure'].get('internal', {}).get('events', []),
                            )
                            self._upsert_ob_state(symbol, opposite_exit_tf, ob_extra)
                    except Exception as extra_err:
                        if self._errors <= 5:
                            print(f"[SMC] Extra-TF OB ({opposite_exit_tf}) error for {symbol}: {extra_err}")
                
                # 4) 🛑 SL_SOURCE_TF (1h) — джерело «🛑 SL з 1H OB» читає рядок
                # САМЕ 1h, а не `ob_filter_timeframe` (кейс STABLEUSDT 30.09:
                # ворота стояли на 15m, і «1H OB» мовчки брав 15m-блок).
                # Кеш `_get_tf_data` тримає бари до закриття 1h-бару, тож це
                # ~1 запит на монету на годину (а при pd_zone_tf=1h — нуль).
                if SL_SOURCE_TF not in (main_tf, ob_filter_tf, opposite_exit_tf):
                    try:
                        td_sl = _get_tf_data(SL_SOURCE_TF)
                        if td_sl:
                            ob_sl = detect_last_order_block(
                                klines=td_sl['klines_closed'],
                                pivots=td_sl['structure'].get('internal', {}).get('pivots', []),
                                events=td_sl['structure'].get('internal', {}).get('events', []),
                            )
                            self._upsert_ob_state(symbol, SL_SOURCE_TF, ob_sl)
                    except Exception as sl_err:
                        if self._errors <= 5:
                            print(f"[SMC] SL-source OB ({SL_SOURCE_TF}) error for {symbol}: {sl_err}")

                # 6) 🌀 «Пружина» — із ТИХ САМИХ закритих 1h-барів (кеш до
                # закриття бару → нуль додаткових запитів; лише монети watchlist).
                try:
                    td_sp = (_get_tf_data(SPRING_TF)
                             if self._settings.get('spring_enabled', True) else None)
                    if td_sp:
                        self._spring_update(symbol, td_sp['klines_closed'])
                except Exception as sp_err:
                    if self._errors <= 5:
                        print(f"[SMC] spring error for {symbol}: {sp_err}")

                # 5) 🏷 OB 4H — позначка в таблицях відкритих угод. Кеш
                # `_ob_on_htf` живе до закриття 4h-бару, тож мережа ~раз на 4 год.
                try:
                    self._ob_mark_update(symbol, md)
                except Exception as mk_err:
                    if self._errors <= 5:
                        print(f"[SMC] OB-mark ({OB_MARK_TF}) error for {symbol}: {mk_err}")

                # === Compute PD Zone (Premium/Discount/Equilibrium) ===
                # PD Zone classifies the CURRENT PRICE within the trailing
                # range on the user-configured `pd_zone_timeframe` (default
                # 1H — wider context produces more stable zones than 15m).
                # _get_tf_data caches per-tick: if pd_zone_tf collides with
                # main_tf / ob_filter_tf / opposite_exit_tf we reuse the
                # already-fetched klines and structure. Otherwise one
                # additional API request fetches the right TF.
                # Cache stores percent for use by:
                #   1. Signal gate _pd_zone_filter_allows (when toggle on)
                #   2. chart_data badge in UI (with thresholds for color-coding)
                try:
                    pd_data = _get_tf_data(pd_zone_tf)
                    if pd_data:
                        pd_klines = pd_data['klines_closed']
                        pd_swing_pivots = pd_data['structure'].get(
                            'swing', {}).get('pivots', [])
                        pd_price = pd_klines[-1].get('p') if pd_klines else None
                        pd_pct = self._compute_pd_pct(
                            pd_klines, pd_swing_pivots, pd_price)
                    else:
                        pd_pct = None
                    # Рахується по ЗАКРИТИХ барах → значення не зміниться до
                    # закриття поточного бару pd_zone_tf (`until`, для рестарту).
                    _pd_until = 0.0
                    try:
                        if pd_data and pd_data.get('klines'):
                            _tl = float(pd_data['klines'][-1].get('t') or 0)
                            _tl = _tl / 1000.0 if _tl > 1e12 else _tl
                            _pd_until = _tl + _oba_mod().tf_secs(pd_zone_tf)
                    except (TypeError, ValueError, AttributeError):
                        _pd_until = 0.0
                    with self._lock:
                        self._pd_zone_cache[symbol] = {
                            'pct': pd_pct,
                            'tf': pd_zone_tf,
                            'updated_at': time.time(),
                            'until': _pd_until,
                        }
                except Exception as pd_err:
                    if self._errors <= 5:
                        print(f"[SMC] PD Zone compute error for {symbol}: {pd_err}")
                
                # === Compute Volumized OB Trend ===
                # Pine port — finds the LATEST formed OB (Bull or Bear) and
                # exposes its direction as `trend` (LONG/SHORT). Purely
                # informational — does NOT gate CHoCH/BOS signals. Shown
                # in the chart-header trend badge and the watchlist
                # "Trend" column so the user knows which direction the
                # last institutional impulse pointed before deciding
                # whether to trust the next CHoCH/BOS alert.
                #
                # We pass FULL klines (incl. the forming bar) — same
                # rationale as PD Zone Filter: trailing extremes must
                # see the live price's reach or the OB filter's ATR
                # filter compares against stale ATR. The detector is
                # idempotent on the unchanged closed bars; the only
                # difference is the last entry now reflects the forming
                # bar instead of being missing.
                _vob_alert_on = bool(self._settings.get('vob_alert_enabled', False))
                if self._settings.get('use_volumized_ob', True) or _vob_alert_on:
                    _vob_t0 = time.time()
                    try:
                        vol_tf = self._settings.get('volumized_timeframe', '1h')
                        # use_cache=False — Volumized детектується на ЖИВОМУ барі,
                        # тож ці бари МУСЯТЬ бути свіжими на кожному циклі.
                        vol_data = _get_tf_data(vol_tf, use_cache=False)
                        if vol_data:
                            from detection.volumized_ob import get_latest_ob_trend
                            vol_klines = vol_data.get('klines') or vol_data.get('klines_closed') or []
                            vol_result = get_latest_ob_trend(
                                vol_klines,
                                swing_length=int(self._settings.get('volumized_swing_length', 10)),
                                ob_end_method=self._settings.get('volumized_ob_end_method', 'Wick'),
                                max_atr_mult=float(self._settings.get('volumized_max_atr_mult', 3.5)),
                                zone_count=self._settings.get('volumized_zone_count', 'Low'),
                                combine_obs=bool(self._settings.get('volumized_combine_obs', True)),
                            )
                            if self._settings.get('use_volumized_ob', True):
                                # 🔒 ОДНЕ ДЖЕРЕЛО ПРАВДИ для ▲/▼ (watchlist), бейджа
                                # «5M» і намальованого боксу: беремо ТУ САМУ функцію,
                                # що й панель/чарт (`_latest_volumized_ob`, fetch 400,
                                # 30с-кеш). Раніше фон рахував з `vol_data['klines']`
                                # (живі бари) → інший «останній OB», ніж панель → «на
                                # панелі зелений, у списку червоний». Тепер вони
                                # ІДЕНТИЧНІ для всіх монет. (Сигнали VOB далі беруть
                                # `vol_result.newest_bull/bear` — окремий швидкий шлях.)
                                # Беремо ВЖЕ ПОРАХОВАНИЙ latest_ob із vol_result —
                                # БЕЗ повторного detect_volumized_obs (він щойно
                                # відпрацював на цих самих барах). Результат кладемо
                                # у ТОЙ САМИЙ `_vob_cache`, який читає панель/бокс →
                                # одне значення скрізь і половина CPU на монету.
                                _disp = self._format_vob(vol_result.get('latest_ob'), vol_tf)
                                try:
                                    _c = getattr(self, '_vob_cache', None)
                                    if _c is None:
                                        self._vob_cache = _c = {}
                                    _c[symbol] = (time.time(), _disp)
                                    self._vob_zones_put(symbol, vol_result, vol_tf)
                                except Exception:
                                    pass
                                _disp_trend = ('LONG' if (_disp and _disp.get('type') == 'Bull')
                                               else ('SHORT' if _disp else None))
                                with self._lock:
                                    self._volumized_trend_cache[symbol] = {
                                        'trend': _disp_trend,
                                        'meta': (_disp or vol_result.get('trend_meta', {})),
                                        'tf': vol_tf,
                                        'updated_at': time.time(),
                                    }
                            # === Дедуп БІЛЬШЕ НЕ скидається на фліпі Volumized ===
                            # Майстер-напрямок стратегії = 1H OB (Require OB Match).
                            # Тому скид дедупу перенесено на фліп 1H OB (у
                            # _update_smc_ob). Дрижання 15m Volumized у той самий
                            # бік НЕ має давати другий сигнал у ту саму фазу 1H OB.

                            # 🟪 VOLUMIZED OB ALERT — НОВИЙ тип сигналу. На КОЖЕН
                            # НОВИЙ Volumized OB (edge за formation_time) ОДНОРАЗОВО
                            # шлемо сигнал у ту саму обробку, що й CHoCH: on_signal →
                            # черги FF. Напрямок = напрямок OB (Bull=LONG/Bear=SHORT).
                            if _vob_alert_on:
                                # 🟪 Сигнал = САМЕ ОСТАННІЙ Volumized OB, що утворився
                                # на графіку: найбільший formation_time серед
                                # найновішого бичачого й найновішого ведмежого →
                                # беремо ОДИН, з пізнішим часом. Дедуп за
                                # formation_time (момент детекції), сид на першому
                                # показі (щоб не залити наявними OB), сигнал лише коли
                                # зʼявився СТРОГО новіший OB.
                                try:
                                    from detection.activity_log import log_activity
                                except Exception:
                                    log_activity = lambda *a, **k: None
                                try:
                                    # 🖼 ОБМЕЖЕНО ГРАФІКОМ: кандидат — САМЕ той блок,
                                    # що намальований на графіку (`latest_ob`).
                                    # «Що виводиться на графік, то і є VOB-сигнал».
                                    # Так у лог/нумерацію/сигнали більше не лізуть
                                    # невидимі блоки протилежного боку віком у дні.
                                    _cands = self._vob_chart_candidates(vol_result)
                                    if not _cands:
                                        self._vob_log_decision(symbol, None, 'no_candidate',
                                                               vol_tf=vol_tf)
                                    else:
                                        _seen = self._vob_alert_seen.get(symbol)
                                        if not isinstance(_seen, dict):
                                            _seen = {}          # per-side база (міграція зі старого int)
                                            self._vob_alert_seen[symbol] = _seen
                                        # 🧹 ПЕРЕБАЗУВАННЯ після зміни детектора (версія бази
                                        # у БД ≠ поточна): блоки, що ЗАРАЗ на графіку, лише
                                        # позначаємо опрацьованими — жодного сигналу. Інакше
                                        # нові formation_time (інша детекція) виглядали б
                                        # «новими» і давали потік сигналів по старих блоках.
                                        if (self._vob_rebase_pending
                                                and symbol not in self._vob_rebased):
                                            for (_s0, _o0, _f0) in _cands:
                                                self._vob_seen_add(_seen, _s0, _f0)
                                            _bt0 = self._current_ob_bartime(symbol)
                                            if _bt0 is not None:
                                                self._vob_ob_epoch[symbol] = _bt0
                                            self._vob_rebased.add(symbol)
                                            self._persist_vob_state()
                                        _sl = int(self._settings.get('volumized_swing_length', 10) or 10)
                                        _cfg_age = int(self._settings.get('vob_alert_max_age_bars', 0) or 0)
                                        # ⏱ ВІКНО СВІЖОСТІ (вимога користувача): сигнал = МОМЕНТ
                                        # ПОЯВИ блоку. Блок, що утворився пів дня тому, ми лише
                                        # БАЧИМО на графіку — сигналом він був тоді, а не тепер.
                                        # Дефолт (0) = авто `swing_length + 2` (при swing=5 це
                                        # 7 барів ≈ 35 хв на 5m): свінг-OB стає видимим лише через
                                        # ~swing_length барів після своєї свічки, тож на момент
                                        # ПЕРШОГО показу його вік уже ≈ swing_length — +2 бари дають
                                        # запас на скан-цикл. Хочеш ширше/вужче — постав
                                        # `vob_alert_max_age_bars` > 0 (у барах).
                                        _max_age = _cfg_age if _cfg_age > 0 else (_sl + 2)
                                        _one = bool(self._settings.get('vob_one_per_ob', False))
                                        if _one:
                                            # ═══ НУМЕРАЦІЯ VOB у межах 1H-OB ═══════════════════
                                            # Свіжий 1H-OB → лічильник=0 + скидаємо наявні 5m-VOB
                                            # (вони #0 — чекаємо НОВИЙ). Кожен НОВИЙ VOB (ОБИДВА
                                            # боки, БУДЬ-ЯКИЙ вік — жодного не пропускаємо)
                                            # нумерується: **VOB #1 = СИГНАЛ**, #2,3,… — лише номер
                                            # (не сигнал). Без валідного 1H-OB — сигналу нема.
                                            _ob_bt = self._current_ob_bartime(symbol)
                                            if _ob_bt is None:
                                                self._vob_log_decision(symbol, _cands[-1][0], 'no_1h_ob',
                                                                       vol_tf=vol_tf,
                                                                       num=self._vob_counter.get(symbol, 0))
                                            else:
                                                if self._vob_epoch_reset_needed(
                                                        self._vob_ob_epoch.get(symbol), _ob_bt):
                                                    # СВІЖИЙ 1H-OB → обнуляємо лічильник і скидаємо
                                                    # наявні 5m-VOB (базуємо їх → #0, чекаємо новий).
                                                    self._vob_counter[symbol] = 0
                                                    _seen = {}
                                                    for (_s0, _o0, _f0) in _cands:
                                                        # ⚠️ БАЗУЄМО ЛИШЕ блоки, що утворились ДО
                                                        # появи цього 1H-OB. Блок, який виник ПІСЛЯ
                                                        # нього, — це і Є очікуваний «новий VOB»
                                                        # такту, його базувати НЕ можна.
                                                        # ЧОМУ це критично: 1H-OB детектується на
                                                        # ЗАКРИТИХ 1h-барах, тож сканер бачить його
                                                        # із запізненням до ГОДИНИ. За цей час 5m-
                                                        # блоки встигають утворитись, і скидання
                                                        # «за фактом побачення» тихо ковтало саме
                                                        # той блок, який user бачить на графіку
                                                        # (кейс NEARUSDT: 🟢 LONG 5M висить, а
                                                        # фаєряться лише зустрічні SHORT).
                                                        if self._vob_before_ob(_f0, _ob_bt):
                                                            self._vob_seen_add(_seen, _s0, _f0)
                                                    self._vob_alert_seen[symbol] = _seen
                                                    self._vob_ob_epoch[symbol] = _ob_bt
                                                    self._persist_vob_state()   # новий такт → зберегти
                                                for _cside, _cand, _ft in _cands:   # старіші → новіші
                                                    _done = self._vob_seen_list(_seen, _cside)
                                                    _age = self._vob_age_bars(vol_klines, _ft)
                                                    if _ft in _done or (_done and _ft <= max(_done)):
                                                        # не новий (наявний/старіший) → лічильник НЕ
                                                        # росте. Показуємо ПОТОЧНИЙ стан лічильника,
                                                        # щоб у UI завжди було видно такт нумерації.
                                                        _cn = self._vob_counter.get(symbol, 0)
                                                        self._vob_log_decision(
                                                            symbol, _cside, 'duplicate',
                                                            age=_age, max_age=_max_age, ft=_ft,
                                                            vol_tf=vol_tf, num=_cn,
                                                            detail=(
                                                                f'лічильник VOB={_cn} на цьому 1H-OB · '
                                                                + ('результативний сигнал уже був — чекаємо НОВИЙ 1H-OB'
                                                                   if self._vob_epoch_already_fired(
                                                                       self._vob_epoch_fired.get(symbol), _ob_bt)
                                                                   else f'чекаємо НОВИЙ VOB #{_cn + 1} (кандидат у сигнал)')))
                                                        continue
                                                    # ⏱ МОМЕНТ ПОЯВИ: сигнал дає лише блок, який
                                                    # ЩОЙНО зʼявився. Старий блок ми БАЧИМО на
                                                    # графіку, але сигналом він був тоді, а не тепер
                                                    # (кейс SUIUSDT: блок утв. 03:55 не має фаєрити
                                                    # о 14:18). Позначаємо його ОПРАЦЬОВАНИМ, щоб
                                                    # БІЛЬШЕ до нього не повертатись, лічильник НЕ
                                                    # рухаємо — чекаємо НАСТУПНИЙ блок.
                                                    if _max_age is not None and _age > _max_age:
                                                        self._vob_seen_add(_seen, _cside, _ft)
                                                        self._persist_vob_state()
                                                        self._vob_log_decision(
                                                            symbol, _cside, 'stale', age=_age,
                                                            max_age=_max_age, ft=_ft, vol_tf=vol_tf,
                                                            num=self._vob_counter.get(symbol, 0),
                                                            detail=('сигнал був у момент появи блоку — '
                                                                    'зараз лише видно на графіку; '
                                                                    'чекаємо НАСТУПНИЙ VOB'))
                                                        continue
                                                    # ⏸ Кнопка напрямку вимкнена → блок НЕ опрацьовуємо:
                                                    # увімкнули (⏰ будильник) — цей самий свіжий блок
                                                    # піде в роботу наступним проходом.
                                                    if SMCScanner._dir_paused(self, symbol, _cside):
                                                        continue
                                                    # 🔢 НОВИЙ СВІЖИЙ VOB → нумеруємо (опрацьовуємо РАЗ)
                                                    self._vob_seen_add(_seen, _cside, _ft)
                                                    self._vob_counter[symbol] = self._vob_counter.get(symbol, 0) + 1
                                                    _n = self._vob_counter[symbol]
                                                    # 🎯 «1 РЕЗУЛЬТАТИВНИЙ сигнал на 1H-OB»: витрачає такт
                                                    # ЛИШЕ той VOB, що ПРОЙШОВ УСІ ФІЛЬТРИ й пішов на
                                                    # відкриття. Якщо цей 1H-OB уже дав такий сигнал —
                                                    # решта VOB лише нумеруються (не сигнали).
                                                    if self._vob_epoch_already_fired(
                                                            self._vob_epoch_fired.get(symbol), _ob_bt):
                                                        self._vob_log_decision(
                                                            symbol, _cside, 'numbered', age=_age,
                                                            max_age=_max_age, ft=_ft, vol_tf=vol_tf, num=_n,
                                                            detail=(f'VOB #{_n} — не сигнал: результативний '
                                                                    f'сигнал на цьому 1H-OB уже був '
                                                                    f'(чекаємо НОВИЙ 1H-OB)'))
                                                        continue
                                                    # 🟪 Кандидат → крізь УСІ фільтри. Відсів фільтром
                                                    # такт НЕ витрачає: наступний VOB спробує знову.
                                                    _entry = (self._get_live_price(symbol)
                                                              or (_cand.get('top') if _cside == 'SHORT'
                                                                  else _cand.get('bottom')) or 0)
                                                    _vok, _vreason, _vdetail = self._signal_allowed(
                                                        symbol, _cside, at_intake=True)
                                                    log_activity(symbol, 'signal',
                                                                 f'Volumized OB ({vol_tf}) {_cside} · VOB #{_n} · '
                                                                 f'{self._vob_age_label(_ft, _age, vol_tf)} · {_vdetail}',
                                                                 side=_cside, source='scanner')
                                                    if _vok:
                                                        # ✅ РЕЗУЛЬТАТИВНИЙ — такт 1H-OB витрачено.
                                                        self._vob_epoch_fired[symbol] = _ob_bt
                                                        self._persist_vob_state()   # переживе рестарт
                                                        self._vob_log_decision(
                                                            symbol, _cside, 'fired', age=_age,
                                                            max_age=_max_age, ft=_ft, vol_tf=vol_tf,
                                                            num=_n, detail=_vdetail)
                                                        from detection.trade_manager import get_trade_manager
                                                        _tm = get_trade_manager()
                                                        if _tm:
                                                            _tm.on_signal(symbol=symbol, side=_cside,
                                                                          entry_price=_entry, opened_by='vob_alert')
                                                        # 💧 ЦЕЙ БЛОК УЖЕ ВІДПРАЦЮВАВ як 🟪 VOB-алерт —
                                                        # шлях «VOB + таблиця» його НЕ дублює.
                                                        self._vob_fired_ft[symbol] = _ft
                                                    else:
                                                        # ⛔ Відсіяно — такт НЕ витрачено, чекаємо
                                                        # наступний VOB на цьому ж 1H-OB.
                                                        log_activity(symbol, 'rejected', _vreason,
                                                                     side=_cside, source='scanner')
                                                        self._vob_log_decision(
                                                            symbol, _cside, 'filtered', age=_age,
                                                            max_age=_max_age, ft=_ft, vol_tf=vol_tf,
                                                            num=_n, detail=_vreason)
                                        else:
                                            # ═══ OFF: catch-all по кожному боку (кожен новий свіжий
                                            # VOB фаєрить; вікно свіжості за _max_age, дефолт — без) ═══
                                            for _cside, _cand, _ft in _cands:
                                                _done = self._vob_seen_list(_seen, _cside)
                                                _age = self._vob_age_bars(vol_klines, _ft)
                                                _out = self._vob_outcome(_done, _ft, _age, _max_age)
                                                if _out == 'first_sight':
                                                    self._vob_seen_add(_seen, _cside, _ft)
                                                    self._vob_log_decision(symbol, _cside, 'first_sight',
                                                                           age=_age, max_age=_max_age,
                                                                           ft=_ft, vol_tf=vol_tf)
                                                    continue
                                                if _out == 'duplicate':
                                                    self._vob_log_decision(symbol, _cside, 'duplicate',
                                                                           age=_age, max_age=_max_age,
                                                                           ft=_ft, vol_tf=vol_tf)
                                                    continue
                                                if _out == 'stale':
                                                    # Опрацьовано назавжди — більше не повертаємось.
                                                    self._vob_seen_add(_seen, _cside, _ft)
                                                    self._vob_log_decision(
                                                        symbol, _cside, 'stale', age=_age, max_age=_max_age,
                                                        ft=_ft, vol_tf=vol_tf,
                                                        detail=(f'OB утворився {_age} барів тому, '
                                                                f'поріг свіжості {_max_age}'))
                                                    continue
                                                if SMCScanner._dir_paused(self, symbol, _cside):
                                                    continue    # ⏸ не опрацьовано
                                                self._vob_seen_add(_seen, _cside, _ft)
                                                _entry = (self._get_live_price(symbol)
                                                          or (_cand.get('top') if _cside == 'SHORT'
                                                              else _cand.get('bottom')) or 0)
                                                _vok, _vreason, _vdetail = self._signal_allowed(
                                                    symbol, _cside, at_intake=True)
                                                if _vok:
                                                    log_activity(symbol, 'signal',
                                                                 f'Volumized OB ({vol_tf}) {_cside} · '
                                                                 f'{self._vob_age_label(_ft, _age, vol_tf)} · {_vdetail}',
                                                                 side=_cside, source='scanner')
                                                    self._vob_log_decision(symbol, _cside, 'fired',
                                                                           age=_age, max_age=_max_age,
                                                                           ft=_ft, vol_tf=vol_tf, detail=_vdetail)
                                                    from detection.trade_manager import get_trade_manager
                                                    _tm = get_trade_manager()
                                                    if _tm:
                                                        _tm.on_signal(symbol=symbol, side=_cside,
                                                                      entry_price=_entry, opened_by='vob_alert')
                                                    # 💧 Блок уже відпрацював як 🟪 VOB-алерт.
                                                    self._vob_fired_ft[symbol] = _ft
                                                else:
                                                    log_activity(symbol, 'signal',
                                                                 f'Volumized OB ({vol_tf}) {_cside} · '
                                                                 f'{self._vob_age_label(_ft, _age, vol_tf)} · {_vdetail}',
                                                                 side=_cside, source='scanner')
                                                    log_activity(symbol, 'rejected', _vreason,
                                                                 side=_cside, source='scanner')
                                                    self._vob_log_decision(symbol, _cside, 'filtered',
                                                                           age=_age, max_age=_max_age,
                                                                           ft=_ft, vol_tf=vol_tf, detail=_vreason)
                                except Exception as _ve:
                                    if self._errors <= 5:
                                        print(f"[SMC] VOB-alert error for {symbol}: {_ve}")

                            # 💧 VOB + 🧮 БАНЕР + ТАБЛИЦЯ 💧 СКАНЕРА → СИГНАЛ
                            # (вимога 19.09). НЕЗАЛЕЖНИЙ від 🟪 VOB-алерта шлях:
                            # умова ввімкнення — саме «📦 Volumized OB Trend + 💧
                            # Сканер», як просив користувач.
                            if self._settings.get('use_volumized_ob', True):
                                self._liq_vob_check(symbol, vol_result, vol_tf,
                                                    vol_klines)
                        else:
                            # No TF data — clear cache so stale entries
                            # don't linger (e.g., user changed TF and
                            # the new TF has no klines yet).
                            with self._lock:
                                self._volumized_trend_cache.pop(symbol, None)
                                self._vol_trends_persisted.pop(symbol, None)
                    except Exception as vol_err:
                        if self._errors <= 5:
                            print(f"[SMC] Volumized OB error for {symbol}: {vol_err}")
                    finally:
                        _tm['vob'] += time.time() - _vob_t0
                
                # === Notify TM that OBs may have changed ===
                # TM reads its own configured TF from DB internally —
                # we just signal "hey, refresh your view".
                # Always fire (regardless of use_opposite_ob_exit toggle);
                # TM's gate keeps the toggle logic in one place.
                try:
                    from detection.trade_manager import get_trade_manager
                    tm = get_trade_manager()
                    if tm:
                        tm.on_main_ob_update(symbol)
                except Exception as tm_err:
                    if self._errors <= 5:
                        print(f"[SMC] TM main-OB hook error for {symbol}: {tm_err}")
                
                # Alerts run on CLOSED bars only — won't fire from intra-bar
                # wicks that retract before close
                self._process_alerts(symbol, result_closed)
                
                # Пауза між монетами. З ПАРАЛЕЛЬНИМ ПРЕФЕТЧЕМ бари вже в
                # пам'яті, тож у циклі майже немає мережі — тримати 200мс×N
                # (напр. 6.6с на 33 монети) немає сенсу. Лишаємо мінімальну
                # поступку планувальнику, щоб потік не монополізував CPU.
                time.sleep(0.01)
            except Exception as e:
                if self._errors <= 10:
                    print(f"[SMC] {symbol} scan error: {e}")
                self._errors += 1
        
        # Snapshot the freshly-computed trend dots to DB so they survive a
        # restart and the watchlist consensus has an instant value next run.
        try:
            with self._lock:
                fresh_trends = self._build_trends(use_restart_fallback=False)
            self._persist_trends_state(fresh_trends)
            self._persist_vol_trends_state()
            self._persist_ob_mark_state()
            self._persist_derived_state()
            self._persist_vob_state_if_changed()
        except Exception as e:
            if self._errors <= 5:
                print(f"[SMC] trends snapshot error: {e}")

        # ⏱ ОДИН рядок на КОЖЕН цикл: скільки тривав прохід і на що пішов час.
        # `tf` = довантаження TF-даних (Volumized/PD), `main` = основні 15m бари,
        # `ob` = 1H OB-стан, `vob` = детекція Volumized. Так одразу видно, чи
        # вузьке місце — мережа (пагінація 3000 барів) чи CPU-детектори.
        _el = time.time() - _scan_t0
        _n = max(1, len(_univ))
        _nx = len(_univ) - len(self._watchlist)
        print(f"[SMC] Scan #{self._scan_count}: {len(_univ)} symbols"
              f"{f' (+{_nx} 🔭 скан)' if _nx > 0 else ''} in "
              f"{_el:.1f}s ({_el / _n:.1f}s/coin) — prefetch {_pf_el:.1f}s · main {_tm['main']:.1f}s · "
              f"tf {_tm['tf']:.1f}s · ob {_tm['ob']:.1f}s · vob {_tm['vob']:.1f}s, "
              f"errors={self._errors}")
    
    def _compute_htf_bias(self, symbol: str, md, htf_settings: Dict,
                            swing_trend: int = 0) -> Dict:
        """Fetch HTF klines and compute bias. Returns the result dict.
        
        For 'Swing Structure' method: uses swing_trend from current chart's
        SMC analysis — no extra API call needed.
        For 'Internal Structure' method: fetches HTF klines (incl. live bar
        for real-time response) and runs SMC detection.
        """
        method = htf_settings['method']
        
        # Swing Structure method doesn't need HTF data
        if method == 'Swing Structure':
            return calc_htf_bias(None, method, swing_trend=swing_trend)
        
        # EMA / Internal Structure all need HTF klines
        try:
            htf_tf = htf_settings['timeframe']
            
            # Bar count budget per method
            if method == 'Internal Structure':
                # Need enough bars for stable structure: 200 is generous
                need_bars = 200
            else:
                # EMA methods: longest period + buffer
                need_bars = max(htf_settings['ema_slow'], htf_settings['ema_trend']) + 50
            need_bars = min(need_bars, 500)
            
            htf_klines = md.fetch_klines(symbol, limit=need_bars, interval=htf_tf) \
                if hasattr(md, 'fetch_klines') and 'interval' in md.fetch_klines.__code__.co_varnames \
                else None
            
            if not htf_klines:
                return {'bias': 'neutral', 'method': method, 'reason': 'fetch failed'}
            
            return calc_htf_bias(
                htf_klines, method,
                ema_fast=htf_settings['ema_fast'],
                ema_slow=htf_settings['ema_slow'],
                ema_trend=htf_settings['ema_trend'],
                internal_size=htf_settings.get('internal_size', 3),
            )
        except Exception as e:
            return {'bias': 'neutral', 'method': method, 'reason': f'error: {e}'}
    
    # ========================================
    # SMC Order Block — per-tick update
    # ========================================
    
    def _update_smc_ob(self, symbol: str, md):
        """Compute the last valid SMC OB for this symbol on the OB-filter
        timeframe and persist it to DB.
        
        Runs on every scan tick for every watchlist symbol. The DB row is
        the single source of truth shared between:
          - chart panel (reads via get_chart_data → DB)
          - signal gate (reads in _process_alerts → DB)
        
        Best-effort: any error is logged but doesn't abort the surrounding
        scan loop. We always upsert (even with `None` ob_data when the
        detector found nothing) so the gate can distinguish "scanner ran,
        no OB exists" from "scanner never ran on this symbol".
        """
        ob_tf = self._settings.get('ob_filter_timeframe', '1h')
        # ⚡ Уже пораховано в цьому циклі «швидкою смугою» (`_ob_fast_lane`) —
        # не робимо ту саму роботу (700 барів + детекція) вдруге. Саме цей
        # гейт дозволяє смузі бути РАННЬОЮ і при цьому НЕ додати навантаження.
        if self._ob_done_cycle.get(symbol) == self._scan_count:
            return
        # Whether or not the filter is enabled, we still maintain the OB
        # state so the chart panel always shows accurate info. Disabling
        # the filter just makes the gate skip the check.
        try:
            from detection.ob_detector import detect_last_order_block
            from storage.db_operations import get_db
        except Exception:
            return
        
        # Fetch klines for OB detection. We pull 700 bars to give ATR(200)
        # a 500-bar warmup (instead of just 200) — this stabilizes the
        # parsedHigh/Low volatility-filter classifications which are
        # sensitive to ATR jitter near the seed bar. Also gives a longer
        # pivot history so internal_size=5 has 700/5=140 potential pivots
        # to work with on the rolling window.
        OB_KLINES_LIMIT = 700
        try:
            # З паралельного префетчу (миттєво), інакше — звичайний запит.
            klines = self._pf_klines(md, symbol, ob_tf, OB_KLINES_LIMIT)
        except Exception as e:
            # Network blip or rate-limit — don't crash, just skip this tick.
            return
        
        # Insufficient history check: ATR(200) Wilder needs at least 200 bars
        # for the SMA seed plus a few more for stability. Below 220 the
        # parsedHigh/Low classifications are unreliable.
        if not klines or len(klines) < 220:
            # Insufficient history for stable ATR. Leave any prior DB row
            # intact (don't wipe it), so the gate can still use the older
            # snapshot until we accumulate enough bars.
            return
        
        # Drop in-progress bar — Pine OB detection runs on closed bars only,
        # otherwise parsedHigh/Low and mitigation flips on intrabar wicks
        klines_closed = klines[:-1] if len(klines) >= 2 else klines
        
        # We need pivots and events on the same TF as the klines. Run the
        # SMC structure detector on this TF specifically — it's a separate
        # analysis from the main scan TF (e.g. main=15m, OB=1h).
        from detection.smc_structure import detect_smc_structure
        isize = self.get_internal_size()
        ssize = int(self._settings.get('swing_size', 50))
        result = detect_smc_structure(klines_closed,
                                       internal_size=isize,
                                       swing_size=ssize)
        internal = result.get('internal', {})

        ob = detect_last_order_block(
            klines=klines_closed,
            pivots=internal.get('pivots', []),
            events=internal.get('events', []),
        )

        # 🖼 УСІ ЖИВІ БЛОКИ — ДЛЯ ПОКАЗУ (щоб графік збігався з TradingView).
        #
        # ⚠️ ДВІ ПРИЧИНИ, чому бот НЕ малював те, що видно в LuxAlgo (кейс
        # BTCUSDT 07.09: на TV ведмежий 1H-OB, у боті «🟢 OB Long 1H ★»):
        #  1) `detect_last_order_block` віддає РІВНО ОДИН блок — `obs[0]`.
        #     Живий блок протилежного боку рахувався і викидався на `return`.
        #  2) `result['swing']` рахувався ТУТ ЖЕ (один прохід із internal) —
        #     і не використовувався взагалі. Тобто **Swing Order Blocks**
        #     (`swing_size`, LuxAlgo «Swing Order Blocks») бот не мав у
        #     принципі, а в LuxAlgo це ОКРЕМА сім'я блоків зі своїм тумблером.
        #
        # Тепер віддаємо ОБИДВІ сім'ї повністю. Мережі це не коштує НІЧОГО:
        # ті самі `klines_closed` і той самий `result`, лише ще один прохід
        # Pine по вже завантажених барах.
        #
        # ⚠️ ВОРОТА ВХОДУ НЕ ЧІПАЄМО: `sob_smc_ob_state` (рядок для
        # `Require OB Match` / «лише з CHoCH» / такту `vob_one_per_ob`) і далі
        # пише РІВНО `ob` — поточний internal-блок. Зміна суто показова.
        try:
            from detection.ob_detector import detect_order_blocks
            _swing = result.get('swing', {})
            self._ob_zones[symbol] = {
                'tf': ob_tf,
                'ts': time.time(),
                'internal': detect_order_blocks(
                    klines=klines_closed,
                    pivots=internal.get('pivots', []),
                    events=internal.get('events', []),
                    limit=self.OB_ZONES_SHOW),
                'swing': detect_order_blocks(
                    klines=klines_closed,
                    pivots=_swing.get('pivots', []),
                    events=_swing.get('events', []),
                    limit=self.OB_ZONES_SHOW),
            }
            if len(self._ob_zones) > self.OB_ZONES_CAP:
                self._ob_zones.clear()      # проста стеля памʼяті
        except Exception as e:
            if self._errors <= 5:
                print(f"[SMC] OB zones error for {symbol}@{ob_tf}: {e}")

        # Persist (None ob means "computed but no valid OB" — explicit clear)
        try:
            self._upsert_ob_state(symbol, ob_tf, ob)
        except Exception as e:
            if self._errors <= 5:
                print(f"[SMC] DB upsert OB error for {symbol}@{ob_tf}: {e}")
        # 🎯 МАСТЕР-напрямок = 1H OB. Коли він фліпає (BULLISH↔BEARISH) — «ситуація»
        # змінилась → скидаємо дедуп, щоб перший ПРОТИЛЕЖНИЙ CHoCH міг спрацювати
        # (за наявності протилежного 15m Vol OB — це перевіряє Layer 1). Дрижання
        # Volumized у той самий бік дедуп НЕ скидає — сигнал один на фазу 1H OB.
        try:
            _nb = (ob or {}).get('bias')
            _nd = 'LONG' if _nb == 'BULLISH' else ('SHORT' if _nb == 'BEARISH' else None)
            if _nd in ('LONG', 'SHORT'):
                _pd = self._last_ob_dir.get(symbol)
                if _pd in ('LONG', 'SHORT') and _pd != _nd:
                    with self._lock:
                        _p = self._last_signal_dir.pop(symbol, None)
                    if _p is not None:
                        self._persist_dedup_state()
                        print(f"[SMC] {symbol} 1H OB flipped {_pd}→{_nd}, dedup reset (was {_p})")
                self._last_ob_dir[symbol] = _nd
        except Exception:
            pass

        # 🆕 МОМЕНТАЛЬНЕ ПОВІДОМЛЕННЯ ПРО НОВИЙ OB — тут і зараз.
        # Пишемо ОДРАЗУ в місці детекції (а не в кінці циклу), бо вимога —
        # «моментальна відправка». Ціна беремо з `klines[-1]` — це ЖИВИЙ
        # (форміруючий) бар, тобто РІВНО та ціна, що на графіку, і вона не
        # коштує жодного зайвого запиту.
        try:
            self._ob_alert_tick(symbol, md, ob_tf, ob, klines)
        except Exception as e:
            if self._errors <= 5:
                print(f"[SMC] OB alert error for {symbol}: {e}")

    def _ob_lane_due(self, tf: str, now: float) -> bool:
        """Чи настав час швидкої смуги: чи ЗАКРИВСЯ новий бар TF воріт?

        ЧИСТА-за-духом перевірка (єдиний стан — `_ob_lane_bar`): рахуємо номер
        поточного бару як `now // tf_secs`. Змінився — бар закрився, блок МОЖЕ
        бути новим. Не змінився — перевіряти нічого, бо детекція йде по
        ЗАКРИТИХ барах і новішого блоку фізично не існує.
        ⚠️ Перший виклик після старту теж «настав»: ми ще не знаємо стану і
        мусимо взяти базу (тихо, через вікно свіжості)."""
        _sec = max(1, _oba_mod().tf_secs(tf))
        _slot = float(int(now // _sec))
        if self._ob_lane_bar is None or _slot != self._ob_lane_bar:
            self._ob_lane_bar = _slot
            return True
        return False

    def _ob_fast_lane(self, md) -> int:
        """⚡ Порахувати OB-стан УСІХ монет — один раз на КОЖНЕ закриття бару.

        Повертає, скільки монет опрацьовано (0 = смуга не була потрібна).

        ⚠️ **КЛИЧЕТЬСЯ З ДВОХ МІСЦЬ** (кейс LITUSDT 09.09): на початку циклу і
        МІЖ МОНЕТАМИ в самому проході. Спершу було лише «на початку циклу» — і
        якщо бар закривався в СЕРЕДИНІ проходу, реакція чекала до кінця циклу:
        на проді це дало **3хв 07с** замість очікуваних секунд. Другий виклик
        зводить очікування до однієї монети (~7с).
        """
        if not self._settings.get('ob_alert_enabled', True):
            return 0
        syms = SMCScanner.scan_universe(self)
        if not syms:
            return 0
        ob_tf = self._settings.get('ob_filter_timeframe', '1h')
        if not self._ob_lane_due(ob_tf, time.time()):
            return 0
        # ⚠️ ЗАКРИВСЯ НОВИЙ БАР → усе, пораховане в цьому циклі ДО нього, стало
        # СТАРИМ. Без цього гейт `_ob_done_cycle` мовчки пропустив би саме ті
        # монети, які вже пройшли на початку циклу, — тобто найгірший випадок
        # (бар закрився одразу після монети №1) лишився б без реакції на цілий
        # цикл, попри другий виклик смуги.
        self._ob_done_cycle.clear()
        _t0 = time.time()
        # Один запит на монету, паралельно — той самий пул, що й повний префетч.
        try:
            self._prefetch_klines(md, syms, [(ob_tf, 700)])
        except Exception:
            pass        # не вийшло — `_update_smc_ob` довантажить сам
        _n = 0
        for sym in syms:
            if not self._running:
                break
            try:
                self._update_smc_ob(sym, md)
                self._ob_done_cycle[sym] = self._scan_count
                _n += 1
            except Exception as e:
                if self._errors <= 5:
                    print(f"[SMC] fast-lane OB error {sym}: {e}")
        _el = time.time() - _t0
        print(f"[SMC] ⚡ OB lane ({ob_tf}): {_n} symbols in {_el:.1f}s "
              f"({(_el / _n if _n else 0):.2f}s/coin)")
        return _n

    # ═══════════ 🆕 АЛЕРТ «НОВИЙ OB НА ГРАФІКУ» ═══════════════════════════
    def _ob_alert_tick(self, symbol: str, md, ob_tf: str,
                       ob: Optional[Dict], klines) -> Optional[str]:
        """Порівняти поточний блок із опрацьованими і, якщо він НОВИЙ і ЩОЙНО
        зʼявився, написати ОДИН рядок у 🧾 Лог роботи бота (і — за тумблером —
        відправити СИГНАЛ у ту саму обробку, що й решта типів сигналу).

        Повертає outcome — зручно для тестів і діагностики:
          `off` · `no_ob` · `duplicate` · `stale` · `wait_htf` · `dedup` · `new`.

        ⚠️ **ВОРОТА ВХОДУ НЕ ЧІПАЄМО.** `_ob_filter_allows`, «1H OB лише з
        CHoCH», такт `vob_one_per_ob` і джерела Manual SL читають ТОЙ САМИЙ
        рядок БД і працюють РІВНО як раніше. Торговий сигнал (коли увімкнено)
        іде через ЄДИНІ спільні ворота `_signal_allowed` — як і кожен інший шлях
        (урок ASTERUSDT: VOB-alert колись кликав `on_signal` напряму й обходив
        усі фільтри).
        """
        oba = _oba_mod()
        if not self._settings.get('ob_alert_enabled', True):
            return 'off'
        _seen = self._ob_alert_seen.get(symbol) or []
        # Порожня база = монету бачимо ВПЕРШЕ (старт / новий символ). Вік блоку
        # тоді НЕ є мірою нашої швидкості — підпис у рядку буде інший.
        _first = not _seen
        _now = time.time()
        _out = oba.outcome(_seen, ob, ob_tf, _now,
                           self._settings.get('ob_alert_max_lag_sec', 0))
        if _out in ('no_ob', 'duplicate'):
            return _out

        if _out != 'new':
            # Старий блок → ТИХА база (позначаємо опрацьованим, інакше
            # перевірявся б щоцикл). У лог не пишемо: це СТАН, не подія.
            self._ob_alert_seen[symbol] = oba.seen_add(_seen, ob.get('bar_time'))
            self._persist_ob_alert_state()
            return _out

        _side1 = oba.side_of(ob.get('bias'))
        # 📐 ЯКІ БЛОКИ БЕРЕМО (`ob_alert_tags`: 'choch' | 'both', вимога 30.09).
        # Перевірка ДО старшого TF — відсіяний блок не коштує запиту до біржі.
        # Відсіяний блок = тиха база (опрацьовано, у лог НЕ пишемо — це СТАН),
        # причина — у `ob_alert_diag`.
        _tag_ok, _tag_note = oba.tag_allows(
            ob.get('created_by_tag'), self._settings.get('ob_alert_tags', 'both'))
        if not _tag_ok:
            self._ob_alert_seen[symbol] = oba.seen_add(_seen, ob.get('bar_time'))
            self._ob_alert_diag[symbol] = {
                'outcome': 'tag', 'side': _side1, 'combo': '',
                'note': _tag_note, 'ts': _now}
            self._persist_ob_alert_state()
            return 'tag'
        _app = oba.appeared_at(ob, ob_tf)
        # Поточна ціна = закриття ЖИВОГО бару (той самий масив, що малює графік).
        # ⚠️ Ключ закриття у `fetch_klines` — `p`, а не `close` (див.
        # `ob_alert.close_of`). Через це в перших рядках логу замість ціни
        # стояв прочерк.
        _price = oba.close_of(klines[-1]) if klines else None

        # 🔎 ДРУГИЙ (СТАРШИЙ) TF — рахуємо ЛИШЕ ЗАРАЗ, у момент події.
        # Вимкнений тумблер = біржу НЕ питаємо взагалі (ні запиту, ні рядка 4H).
        _htf = str(self._settings.get('ob_alert_htf', '4h') or '').strip()
        _htf_on = bool(self._settings.get('ob_alert_htf_enabled', True)) and bool(_htf)
        _side4, _tf4, _note = None, None, ''
        if _htf_on:
            _tf4 = _htf
            _ob4, _note = self._ob_on_htf(symbol, md, _htf, ob_tf, ob)
            _side4 = oba.side_of((_ob4 or {}).get('bias'))

        _combo = oba.combo_label(ob_tf, _tf4, _htf_on)
        _conv_ok, _conv_note = oba.converge(_side1, _side4, _htf_on)
        if not _conv_ok:
            # ⏳ ЗБІГУ ЩЕ НЕМА → блок опрацьованим НЕ позначаємо: старший TF
            # оновлюється СВОЇМ баром, тож збіг може настати за кілька хвилин, і
            # тоді це буде та сама поява. Поки блок у вікні свіжості — спробуємо
            # знову; далі `outcome` сам зробить його 'stale' і тихо візьме за
            # базу (тож вічного перебору не буде).
            # ⚠️ У 🧾 Лог НЕ пишемо — це СТАН, а не подія (урок флуду VOB).
            self._ob_alert_diag[symbol] = {
                'outcome': 'wait_htf', 'side': _side1, 'combo': _combo,
                'note': _conv_note or (_note or ''), 'ts': _now}
            return 'wait_htf'

        # ⏸ 🆕 Новий OB як ТИП СИГНАЛУ, а кнопка напрямку вимкнена → блок НЕ
        # опрацьовуємо і тренд дедупу НЕ витрачаємо (як `wait_htf`): щойно
        # кнопку увімкнено (⏰ будильник SBR), блок, поки свіжий, піде в роботу.
        if (self._settings.get('ob_alert_signal', False)
                and SMCScanner._dir_paused(self, symbol, _side1)):
            self._ob_alert_diag[symbol] = {
                'outcome': 'paused', 'side': _side1, 'combo': _combo,
                'note': f'⏸ кнопку {_side1} вимкнено', 'ts': _now}
            return 'paused'

        # 🔁 ДЕДУП «1 на тренд»: той самий напрямок у ТІЙ САМІЙ комбінації TF
        # глушиться — перебити може ЛИШЕ протилежний.
        _ded_note = ''
        if self._settings.get('ob_alert_dedup', True):
            _ded_ok, _ded_note = oba.dedup_allows(
                self._ob_alert_fired.get(symbol), _side1, _combo)
        else:
            _ded_ok = True

        # Блок ОПРАЦЬОВАНО (і при дедупі теж — інакше придушений блок
        # перевірявся б щоцикл до кінця вікна свіжості).
        self._ob_alert_seen[symbol] = oba.seen_add(_seen, ob.get('bar_time'))
        if not _ded_ok:
            self._ob_alert_diag[symbol] = {
                'outcome': 'dedup', 'side': _side1, 'combo': _combo,
                'note': _ded_note, 'ts': _now}
            self._persist_ob_alert_state()
            return 'dedup'

        self._ob_alert_fired[symbol] = {'side': _side1, 'combo': _combo,
                                        'ts': _now}
        self._ob_alert_diag[symbol] = {
            'outcome': 'new', 'side': _side1, 'combo': _combo,
            'note': _conv_note, 'ts': _now}
        self._persist_ob_alert_state(force=True)

        _parts = oba.build_parts(
            symbol=symbol, tf1=ob_tf, side1=_side1,
            tag1=ob.get('created_by_tag'), tf4=_tf4, side4=_side4,
            price=_price, appeared=_app, now=_now,
            htf_note=(_conv_note if _htf_on else ''),
            first=_first, bar_time=ob.get('bar_time'), combo=_combo)
        _text = oba.build_text(_parts)
        try:
            from detection.activity_log import log_activity
        except Exception:
            return _out
        log_activity(symbol, 'ob_new', _text, side=_side1, source='OB',
                     extra={'parts': _parts})
        print(f"[SMC] 🆕 OB {ob_tf} {symbol}: {_text}")

        # 📨 ТИП СИГНАЛУ (за тумблером) — у ту саму обробку, що й решта.
        if self._settings.get('ob_alert_signal', False):
            try:
                self._ob_alert_signal(symbol, _side1, _combo, _price, _text)
            except Exception as e:
                if self._errors <= 5:
                    print(f"[SMC] OB-alert signal error {symbol}: {e}")
        return _out

    def _ob_alert_signal(self, symbol: str, side: str, combo: str,
                         price, head: str) -> bool:
        """📨 Відправити 🆕 Новий OB як ТИП СИГНАЛУ → черги / відкриття.

        ⚠️ **ЧЕРЕЗ `_signal_allowed`, І НІЯК ІНАКШЕ.** Це ЄДИНІ спільні ворота
        всіх фільтрів (OB/PD/Forecast/Decision/POC/Ліквідність + головні кнопки
        напрямку). Був дефект, коли VOB-alert кликав `on_signal` напряму й
        обходив усі фільтри — бот відкрив ASTERUSDT SHORT попри прогноз LONG.
        Кожен НОВИЙ шлях відкриття мусить заходити сюди, інакше налаштування
        користувача — фікція.
        """
        from detection.activity_log import log_activity
        if SMCScanner._dir_paused(self, symbol, side):
            return False
        _ok, _reason, _detail = self._signal_allowed(symbol, side, at_intake=True,
                                                     origin='ob_alert')
        log_activity(symbol, 'signal',
                     f'🆕 Новий OB ({combo}) {side} · {_detail}',
                     side=side, source='scanner')
        if not _ok:
            log_activity(symbol, 'rejected', _reason, side=side, source='scanner')
            return False
        _entry = price or self._get_live_price(symbol) or 0
        from detection.trade_manager import get_trade_manager
        _tm = get_trade_manager()
        if _tm:
            _tm.on_signal(symbol=symbol, side=side, entry_price=_entry,
                          opened_by='ob_alert')
        return True

    def _ob_on_htf(self, symbol: str, md, tf: str, ob_tf: str,
                   ob_same: Optional[Dict]):
        """OB старшого TF (деф. 4h) → `(ob|None, note)`.

        ⚠️ ЧОМУ ЛИШЕ В МОМЕНТ ПОДІЇ, а не щоцикл: це ЄДИНЕ місце фічі, що
        ходить у мережу. Новий OB на монеті трапляється кілька разів на добу,
        тож тут це одиничні запити; рахувати 4h для 33 монет КОЖЕН цикл
        означало б +33 HTTP на цикл заради рядка, який майже ніколи не пишеться
        (той самий принцип, що у 💧 фільтра ліквідності — «останнім у ланцюгу і
        лише якщо справді потрібно»).

        ⚠️ Коли старший TF ЗБІГАЄТЬСЯ з TF воріт — НЕ питаємо біржу вдруге,
        беремо вже порахований блок: два різні числа для того самого TF були б
        прямим протиріччям.
        """
        oba = _oba_mod()
        if str(tf).lower() == str(ob_tf).lower():
            return ob_same, 'той самий TF, що й ворота'
        _key = (symbol, str(tf).lower())
        _hit = self._ob_htf_cache.get(_key)
        if _hit and time.time() < _hit[0]:
            return _hit[1], ''
        try:
            from detection.ob_detector import detect_last_order_block
            from detection.smc_structure import detect_smc_structure
        except Exception:
            return None, 'детектор недоступний'
        try:
            kl = self._pf_klines(md, symbol, tf, 700)
        except Exception as e:
            return None, f'бари {tf} не завантажились ({e})'
        if not kl or len(kl) < 220:
            return None, f'мало історії {tf}'
        kl_closed = kl[:-1] if len(kl) >= 2 else kl
        try:
            _res = detect_smc_structure(kl_closed,
                                        internal_size=self.get_internal_size(),
                                        swing_size=int(self._settings.get('swing_size', 50)))
            _int = _res.get('internal', {})
            _ob4 = detect_last_order_block(klines=kl_closed,
                                           pivots=_int.get('pivots', []),
                                           events=_int.get('events', []))
        except Exception as e:
            return None, f'{tf} не порахувався ({e})'
        # Кеш дійсний РІВНО до закриття поточного бару цього TF — раніше за це
        # блок змінитись не може (детекція по закритих барах).
        try:
            _tl = kl[-1].get('t')
            _tl = float(_tl) / 1000.0 if float(_tl) > 1e12 else float(_tl)
            self._ob_htf_cache[_key] = (_tl + oba.tf_secs(tf), _ob4)
            if len(self._ob_htf_cache) > self.OB_ZONES_CAP:
                self._ob_htf_cache.clear()
        except (TypeError, ValueError, AttributeError):
            pass
        # Рядок старшого TF теж персистимо — хай буде доступний і решті
        # споживачів (чарт/панель), зайвої роботи це не додає.
        try:
            self._upsert_ob_state(symbol, tf, _ob4)
        except Exception:
            pass
        return _ob4, ''

    def _ob_mark_update(self, symbol: str, md) -> None:
        """🏷 Оновити позначку «останній OB 4H» монети (`self._ob_mark`).

        ⚠️ Джерело — ТОЙ САМИЙ `_ob_on_htf`, що дає «OB 4H» в алерті 🆕 Новий
        OB: два різні розрахунки одного блоку розійшлися б (урок PD-зони).
        ⚠️ Невдача завантаження НЕ стирає попередню позначку — «бари не
        прийшли» ≠ «блоку немає».
        """
        ob, note = self._ob_on_htf(symbol, md, OB_MARK_TF, '', None)
        if ob is None and note:
            return
        sym = str(symbol).upper()
        # Момент закриття 4h-бару — до нього блок не зміниться; іде в знімок
        # для рестарту разом із сирим блоком (див. `_load_ob_mark_state`).
        _hit = (getattr(self, '_ob_htf_cache', None) or {}).get((symbol, OB_MARK_TF))
        until = float(_hit[0]) if _hit else 0.0
        getattr(self, '_ob_mark_restored', set()).discard(sym)
        if not ob or ob.get('bias') not in ('BULLISH', 'BEARISH'):
            self._ob_mark[sym] = {'bias': None, 'ts': time.time(), 'until': until}
            return
        self._ob_mark[sym] = {
            'bias': ob.get('bias'),
            'tag': ob.get('created_by_tag'),
            'bar_time': ob.get('bar_time'),
            'high': ob.get('bar_high'),
            'low': ob.get('bar_low'),
            'tf': OB_MARK_TF,
            'ts': time.time(),
            'until': until,
            'ob': dict(ob),
        }

    def _upsert_ob_state(self, symbol: str, tf: str, ob) -> None:
        """Запис рядка `sob_smc_ob_state` + позначка «останній OB 1H» у памʼяті.

        ЄДИНА точка запису OB-рядків скану: позначка 1H для таблиць угод
        береться з ТОГО САМОГО блоку, що йде в БД (два розрахунки одного
        блоку розійшлися б). Помилку БД кидаємо далі — кожен виклик її вже
        обробляє.
        """
        from storage.db_operations import get_db
        get_db().upsert_smc_ob_state(symbol, tf, ob)
        if str(tf or '').lower() != '1h':
            return
        sym = str(symbol).upper()
        if not hasattr(self, '_ob_mark1h'):
            self._ob_mark1h, self._ob_mark1h_restored = {}, set()
        self._ob_mark1h_restored.discard(sym)
        if not ob or ob.get('bias') not in ('BULLISH', 'BEARISH'):
            self._ob_mark1h[sym] = {'bias': None, 'tf': '1h', 'ts': time.time()}
            return
        self._ob_mark1h[sym] = {
            'bias': ob.get('bias'),
            'tag': ob.get('created_by_tag'),
            'bar_time': ob.get('bar_time'),
            'high': ob.get('bar_high'),
            'low': ob.get('bar_low'),
            'tf': '1h',
            'ts': time.time(),
        }

    def _persist_derived_state(self):
        """💾 Похідні від скану дані, яким рестарт не має обнуляти роботу:
        • PD-зона (`_pd_zone_cache`) — рахується по ЗАКРИТИХ барах, тож до
          `until` (закриття бару) вона ТОЧНА і йде назад у робочий кеш;
        • прогноз 1H/4H (`forecast_engine`) — власний знімок рушія."""
        if not self.db:
            return
        try:
            with self._lock:
                wl = set(self._watchlist)
                pd = {s: dict(c) for s, c in self._pd_zone_cache.items()
                      if s in wl and isinstance(c, dict) and c.get('until')}
                spr = {s: dict(c) for s, c in (getattr(self, '_spring', None) or {}).items()
                       if s in wl}
                # 🌀 Лічильники воріт і останній перерахунок — накопичуються
                # між рестартами (tick_* — ознака ЖИВОГО скану, її не зберігаємо).
                sst = {k: v for k, v in self._spring_stats_ref().items()
                       if k in SPRING_STATS_KEEP}
                sst['last'] = [dict(x) for x in (sst.get('last') or [])]
            self.db.set_setting(DB_KEY_DERIVED_STATE,
                                {'ts': time.time(), 'pd': pd, 'spring': spr,
                                 'spring_stats': sst})
        except Exception as e:
            print(f"[SMC] derived persist error: {e}")
        try:
            _dirstat_mod().flush(self.db)
        except Exception as e:
            print(f"[SMC] spring dirstat persist error: {e}")
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is not None and hasattr(fe, 'persist'):
                fe.persist(self.db)
        except Exception as e:
            print(f"[SMC] forecast persist error: {e}")

    def _load_derived_state(self):
        """PD відновлюється ЛИШЕ поки її бар не закрився (тоді вона збігається з
        тим, що дав би скан) і лише на тому самому `pd_zone_timeframe`;
        інакше PD-фільтр чесно чекає першого скану монети, як і раніше."""
        if not self.db:
            return
        now = time.time()
        try:
            st = self.db.get_setting(DB_KEY_DERIVED_STATE, None)
            tf = self._settings.get('pd_zone_timeframe', '1h')
            wl = set(self._watchlist)
            n = 0
            for sym, c in ((st or {}).get('pd') or {}).items() if isinstance(st, dict) else ():
                if (sym not in wl or not isinstance(c, dict) or c.get('tf') != tf
                        or float(c.get('until') or 0) <= now):
                    continue
                self._pd_zone_cache[sym] = dict(c)
                n += 1
            if n:
                print(f"[SMC] Restored {n} PD zones (bar still open)")
            # 🌀 «Пружина»: бар ще відкритий → запис ТОЧНИЙ; старший (до 6 год) —
            # лише показ із позначкою ↻, доки скан не перерахує монету.
            m = 0
            for sym, c in ((st or {}).get('spring') or {}).items() if isinstance(st, dict) else ():
                if sym not in wl or not isinstance(c, dict) or not c.get('ok'):
                    continue
                bt = float(c.get('bar_t') or 0)
                if now - bt > 6 * 3600 + 7200:
                    continue
                rec = dict(c)
                if now >= bt + 7200:
                    rec['restored'] = True
                if getattr(self, '_spring', None) is None:
                    self._spring = {}
                self._spring[sym] = rec
                m += 1
            if m:
                print(f"[SMC] Restored {m} spring records")
            sst = (st or {}).get('spring_stats') if isinstance(st, dict) else None
            if isinstance(sst, dict):
                ref = self._spring_stats_ref()
                for k in SPRING_STATS_KEEP:
                    if k in sst:
                        ref[k] = sst[k]
                ref['last'] = [dict(x) for x in (ref.get('last') or []) if isinstance(x, dict)][:8]
        except Exception as e:
            print(f"[SMC] derived load error: {e}")
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is not None and hasattr(fe, 'restore'):
                fe.restore(self.db)
        except Exception as e:
            print(f"[SMC] forecast restore error: {e}")

    def _persist_ob_mark_state(self):
        """🏷 Знімок позначок OB 4H у БД (кінець КОЖНОГО скан-циклу), щоб після
        рестарту колонки угод і таблиці VSV показували 4H одразу, а не через
        повний прохід watchlist."""
        if not self.db:
            return
        try:
            with self._lock:
                wl = set(self._watchlist)
                marks = {s: dict(m) for s, m in self._ob_mark.items() if s in wl}
                marks1h = {s: dict(m) for s, m in getattr(self, '_ob_mark1h', {}).items() if s in wl}
            self.db.set_setting(DB_KEY_OB_MARK_STATE,
                                {'tf': OB_MARK_TF, 'ts': time.time(), 'marks': marks,
                                 'marks1h': marks1h})
        except Exception as e:
            print(f"[SMC] OB-mark persist error: {e}")

    def _load_ob_mark_state(self):
        """Відновлення OB 4H після рестарту — два рівні:
        • бар, на якому рахувався блок, ще НЕ закрився (`until` попереду) →
          позначка ТОЧНА, і сирий блок іде в `_ob_htf_cache`: скан не тягне
          700 4h-барів на монету до закриття бару (втрати даних немає —
          детекція по закритих барах, блок змінитись не може);
        • бар уже закрився → позначка показується як ↻ «з минулого запуску»
          (`restored`), доки скан її не перерахує; старша за
          `OB_MARK_RESTORE_MAX_AGE` — не показується зовсім."""
        if not self.db:
            return
        try:
            st = self.db.get_setting(DB_KEY_OB_MARK_STATE, None)
            if not isinstance(st, dict) or st.get('tf') != OB_MARK_TF:
                return
            now = time.time()
            wl = set(self._watchlist)
            n_exact = 0
            for sym, m in (st.get('marks') or {}).items():
                if sym not in wl or not isinstance(m, dict):
                    continue
                if now - float(m.get('ts') or 0) > OB_MARK_RESTORE_MAX_AGE:
                    continue
                until = float(m.get('until') or 0)
                self._ob_mark[sym] = dict(m)
                if until > now:
                    n_exact += 1
                    self._ob_htf_cache[(sym, OB_MARK_TF)] = (until, m.get('ob') if m.get('bias') else None)
                else:
                    self._ob_mark_restored.add(sym)
            # 1H: блок міняється лише на закритті 1h-бару → поки той самий бар
            # відкритий, позначка точна; інакше ↻ до першого скану монети.
            if not hasattr(self, '_ob_mark1h'):
                self._ob_mark1h, self._ob_mark1h_restored = {}, set()
            for sym, m in (st.get('marks1h') or {}).items():
                if sym not in wl or not isinstance(m, dict):
                    continue
                ts = float(m.get('ts') or 0)
                if now - ts > OB_MARK_RESTORE_MAX_AGE:
                    continue
                self._ob_mark1h[sym] = dict(m)
                if now >= (ts // 3600 + 1) * 3600:
                    self._ob_mark1h_restored.add(sym)
            print(f"[SMC] Restored {len(self._ob_mark)} OB-{OB_MARK_TF} marks "
                  f"from last run ({n_exact} still current), "
                  f"{len(self._ob_mark1h)} OB-1h")
        except Exception as e:
            print(f"[SMC] OB-mark load error: {e}")

    def _spring_update(self, symbol: str, klines_closed) -> None:
        """🌀 Перерахувати «Пружину», лише коли закрився НОВИЙ 1h-бар."""
        S = str(symbol or '').upper()
        if not klines_closed:
            return
        try:
            _t = int(float(klines_closed[-1].get('t') or 0))
            _t = _t // 1000 if _t > 10 ** 12 else _t
        except (TypeError, ValueError):
            _t = 0
        if getattr(self, '_spring', None) is None:
            self._spring = {}
        # 👁 Ознака живого сканування: монету ПЕРЕВІРЕНО цим проходом (навіть
        # коли бар той самий і перераховувати нічого) — сторінка бачить рух.
        # ⚠️ Лічильники рядка стану — лише монети WATCHLIST (монети 🔭 скану
        # сканер теж веде з 15.11, але «N / watchlist %» має лишатись чесним).
        _in_wl = S in set(getattr(self, '_watchlist', None) or [S])
        st = self._spring_stats_ref() if _in_wl else {}
        cyc = int(getattr(self, '_scan_count', 0) or 0)
        if st.get('tick_cycle') != cyc:
            st['tick_cycle'], st['tick_n'] = cyc, 0
        st['tick_n'] = int(st.get('tick_n') or 0) + 1
        st['tick_sym'], st['tick_at'] = S, time.time()
        sc = _sibling_mod('spring_coil', '_SPRING_MOD')
        prev = self._spring.get(S)
        if (prev and _t and prev.get('bar_t') == _t
                and prev.get('ver') == getattr(sc, 'VERSION', None)):
            return
        rec = sc.analyze(klines_closed)
        if not rec.get('ok'):
            return
        rec['ts'] = time.time()
        self._spring[S] = rec
        try:        # 🧭 точність напрямку (09.12): лише показ, нічого не блокує
            _dirstat_mod().note(S, rec, 'wl' if _in_wl else 'scan')
        except Exception:
            pass
        if _t and st.get('calc_bar') != _t:
            st['calc_bar'], st['calc_n'] = _t, 0
        st['calc_n'] = int(st.get('calc_n') or 0) + 1
        st['calc_at'] = rec['ts']

    def spring_put(self, symbol: str, rec: Dict) -> bool:
        """🌀 Записати «Пружину» монети WATCHLIST, пораховану ПРИМУСОВИМ сканом
        (ручний / автоскан, вимога 11.11). Той самий `analyze`, ті самі закриті
        1h-бари — тож таблиця, ворота й банер читають ОДНЕ джерело `_spring`."""
        if not (getattr(self, '_settings', None) or {}).get('spring_enabled', True):
            return False
        if not isinstance(rec, dict) or not rec.get('ok'):
            return False
        S = str(symbol or '').upper()
        try:
            wl = {str(x).upper() for x in (self.get_watchlist() or [])}
        except Exception:
            wl = set()
        if wl and S not in wl:
            return False
        if getattr(self, '_spring', None) is None:
            self._spring = {}
        rec = dict(rec)
        rec['ts'] = time.time()
        self._spring[S] = rec
        st = self._spring_stats_ref()
        st['calc_at'] = rec['ts']
        return True

    def _spring_stats_ref(self) -> Dict:
        st = getattr(self, '_spring_stats', None)
        if not isinstance(st, dict):
            st = {'calc_at': 0.0, 'calc_n': 0, 'calc_bar': 0, 'pass': 0,
                  'block': 0, 'nodata': 0, 'since': time.time(), 'last': []}
            self._spring_stats = st
        return st

    def _spring_note(self, symbol: str, side: str, outcome: str, pot) -> None:
        """🌀 Запамʼятати рішення воріт (для рядка стану на сторінці)."""
        st = self._spring_stats_ref()
        st[outcome] = int(st.get(outcome) or 0) + 1
        st['last'] = ([{'symbol': str(symbol).upper(), 'side': side, 'outcome': outcome,
                        'pot': (round(float(pot)) if pot is not None else None),
                        'ts': time.time()}] + list(st.get('last') or []))[:8]

    def spring_stats(self) -> Dict:
        """🌀 Копія лічильників роботи «Пружини» (лише памʼять)."""
        st = self._spring_stats_ref()
        return {**{k: v for k, v in st.items() if k != 'last'},
                'last': [dict(x) for x in (st.get('last') or [])]}

    def _spring_gate(self, symbol: str, side: str):
        """🌀 (applies, ok, chip, reason) воріт «Через Пружину».
        Немає запису → умова не діє (fail-open): «невідомо» ≠ «без потенціалу»."""
        try:
            sc = _sibling_mod('spring_coil', '_SPRING_MOD')
        except Exception:
            return (False, True, '', '')
        rec = (getattr(self, '_spring', None) or {}).get(str(symbol or '').upper())
        need = int(self._settings.get('spring_min_pot', 40) or 0)
        pot = sc.potential(rec, side)
        if pot is None:
            try:
                self._spring_note(symbol, side, 'nodata', None)
            except Exception:
                pass
            return (True, True, f'🌀Пружина[≥{need}](немає даних):✓', '')
        ok, why = sc.gate(rec, side, 'require', need)
        try:
            self._spring_note(symbol, side, 'pass' if ok else 'block', pot)
        except Exception:
            pass
        chip = (f"🌀Пружина[≥{need}]({side} {pot:.0f} · "
                f"{rec.get('label', '')}):{'✓' if ok else '✗'}")
        return (True, ok, chip, '' if ok else why.replace(' — чекає в черзі', ''))

    def _spring_charge_gate(self, symbol: str, side: str):
        """🔋 (applies, ok, chip, reason) воріт «Пружина · заряд ≥ N».

        Те саме число, що колонка «Заряд» (`rec['charge']`, без напрямку).
        Немає запису → не блокує («невідомо» ≠ «без заряду»)."""
        rec = (getattr(self, '_spring', None) or {}).get(str(symbol or '').upper())
        need = int(self._settings.get('spring_min_charge', 50) or 0)
        ch = spring_charge_of(rec)
        if ch is None:
            return (True, True, f'🔋Заряд[≥{need}](немає даних):✓', '')
        ok = ch >= need
        chip = f"🔋Заряд[≥{need}]({ch:.0f} · {rec.get('label', '')}):{'✓' if ok else '✗'}"
        why = '' if ok else (f'🔋 Пружина: заряд {ch:.0f} < {need} — '
                             f'монета не накручена (сигнал {side} відхилено)')
        return (True, ok, chip, why)

    def spring_banner(self) -> Optional[Dict]:
        """🌀 Банер «Куди накручено» WATCHLIST — `spring_coil.aggregate` над тими
        самими записами, що таблиця (кеш 15с; лише памʼять)."""
        now = time.time()
        c = getattr(self, '_spring_agg_c', None)
        if c and now - c[0] < 15:
            return c[1]
        recs = self.spring_for()
        agg = None
        if recs:
            try:
                sc = _sibling_mod('spring_coil', '_SPRING_MOD')
                agg = sc.aggregate(recs, total=len(recs))
            except Exception:
                agg = None
        self._spring_agg_c = (now, agg)
        return agg

    def _anom_dir(self, symbol: str) -> Optional[Dict]:
        """🧭 Напрямок за ⚠ аномаліями (вимога 18.11) — кеш рушія ШІ (той самий
        екземпляр, що веде flask_app; лише памʼять). Немає рушія → None
        (ворота «Пружини» тоді йдуть за вкладкою)."""
        import sys as _sys
        m = _sys.modules.get('detection.ai_signals')
        eng = m.get_ai_engine() if m is not None and hasattr(m, 'get_ai_engine') else None
        if eng is None or not hasattr(eng, 'anomaly_dir'):
            return None
        try:
            return eng.anomaly_dir(symbol)
        except Exception:
            return None

    def spring_pass_map(self) -> Dict[str, Dict]:
        """🌀 Монети WATCHLIST, що ПРОХОДЯТЬ ворота «Пружини» у бік своєї вкладки
        → {SYM: {'side', 'ok', 'why'}} (виділення в таблиці і «Рекомендовані»)."""
        try:
            sg = _sibling_mod('spring_gates', '_SPRING_GATES_MOD')
            sc = _sibling_mod('spring_coil', '_SPRING_MOD')
        except Exception:
            return {}
        s = getattr(self, '_settings', None) or {}
        out = {}
        for S, rec in self.spring_for().items():
            ad = self._anom_dir(S)
            try:
                ok, side, why = sg.passes_gates(rec, s, getattr(sc, 'potential', None), ad)
            except TypeError:                 # старіший spring_gates без adir
                ok, side, why = sg.passes_gates(rec, s, getattr(sc, 'potential', None))
            out[S] = {'ok': ok, 'side': side, 'why': why, 'adir': ad}
        return out

    def _spring_coin(self, S: str) -> bool:
        """28.12: монета з двох Пружин — «🌀 заряджена» у WATCHLIST або рядок 🔭 скану."""
        try:
            rec = (self.spring_for([S]) or {}).get(S) or {}
            if rec.get('state') == 'charged':
                return True
        except Exception:
            pass
        try:
            import sys as _sys
            _m = _sys.modules.get('detection.spring_scan')
            eng = _m.get_spring_scan() if _m is not None else None
            if eng is not None and hasattr(eng, 'row_for') and eng.row_for(S):
                return True
        except Exception:
            pass
        return False

    def _spring_book_gates(self, symbol: str, side: str):
        """🌀/🔭 Список (applies, ok, chip, reason) увімкнених воріт «Через
        Пружину-WL» і «Через Пружину-скан»."""
        s = getattr(self, '_settings', None) or {}
        if not (s.get('sprw_gate_enabled') or s.get('sprx_gate_enabled')
                or s.get('spbx_gate_enabled') or s.get('spbw_gate_enabled')
                or s.get('sprw_gate_banner') or s.get('sprx_gate_banner')):
            return []
        try:
            sg = _sibling_mod('spring_gates', '_SPRING_GATES_MOD')
        except Exception:
            return []
        S = str(symbol or '').upper()
        out = []
        # 28.12: ворота «⚖ за банером SMC» діють ЛИШЕ на угоди двох Пружин —
        # монета заряджена в 🌀 Пружині WATCHLIST або стоїть у таблиці 🔭 скану.
        _sp_coin = None
        if s.get('spbx_gate_enabled') or s.get('spbw_gate_enabled'):
            _sp_coin = self._spring_coin(S)
        # ⚖ ЗА БАНЕРОМ «SMC Forecast» — ТІ САМІ банери, що на сторінці.
        if s.get('spbx_gate_enabled') and _sp_coin:
            import sys as _sys
            _m = _sys.modules.get('detection.spring_scan')
            eng = _m.get_spring_scan() if _m is not None else None
            if eng is not None and hasattr(eng, 'banner_agg'):
                try:
                    ex = str(((eng.state() or {}).get('result') or {}).get('exchange') or 'binance')
                except Exception:
                    ex = 'binance'
                out.append(sg.banner_decide(f'⚖{ex.title()}', sg.banner_side(eng.banner_agg()), side))
        if s.get('spbw_gate_enabled') and _sp_coin and s.get('spring_enabled', True):
            out.append(sg.banner_decide('⚖Bybit', sg.banner_side(self.spring_banner()), side))
        # «за банером Пружини-…» БЕЗ «Через Пружину-…» (вимога 17.11, чекбокс
        # розблоковано): лише напрямок банера «Куди накручено» тієї Пружини,
        # таблицю не питаємо.
        if (s.get('sprw_gate_banner') and not s.get('sprw_gate_enabled')
                and s.get('spring_enabled', True)):
            out.append(sg.banner_only_decide(sg.TAG_WL, sg.banner_side(self.spring_banner()), side))
        if s.get('sprx_gate_banner') and not s.get('sprx_gate_enabled'):
            import sys as _sys
            _m = _sys.modules.get('detection.spring_scan')
            eng = _m.get_spring_scan() if _m is not None else None
            if eng is not None and hasattr(eng, 'banner_agg'):
                out.append(sg.banner_only_decide(sg.TAG_XS, sg.banner_side(eng.banner_agg()), side))
        if not (s.get('sprw_gate_enabled') or s.get('sprx_gate_enabled')):
            return out
        wl_rec = (self.spring_for([S]) or {}).get(S) if s.get('spring_enabled', True) else None
        wl_on = bool(s.get('sprw_gate_enabled') and s.get('spring_enabled', True))
        xs_on = bool(s.get('sprx_gate_enabled'))
        # ⚠️ Увімкнені ОБИДВА → кожна монета судиться ЛИШЕ своєю таблицею
        # (вимога 10.11): монета WATCHLIST — 🌀 Пружиною-WL, решта — 🔭 скан.
        # В обох таблицях одночасно монета бути не може (скан WATCHLIST не бере).
        if wl_on and xs_on:
            try:
                in_wl = S in {str(x).upper() for x in (self.get_watchlist() or [])}
            except Exception:
                in_wl = wl_rec is not None
            if in_wl:
                xs_on = False
            else:
                wl_on = False
        _gad = getattr(self, '_anom_dir', None)
        ad = _gad(S) if callable(_gad) else None
        try:
            _pot = getattr(_sibling_mod('spring_coil', '_SPRING_MOD'), 'potential', None)
        except Exception:
            _pot = None
        if wl_on:
            bn = sg.banner_side(self.spring_banner()) if s.get('sprw_gate_banner') else None
            out.append(sg.book_decide(sg.TAG_WL, wl_rec, bn, side,
                                      bool(s.get('sprw_gate_banner')), adir=ad,
                                      settings=s, potential=_pot))
        if xs_on:
            # ⚠️ Той самий екземпляр, що веде flask_app (не копія модуля):
            # рушій скану не піднято → умова не діє.
            import sys as _sys
            _m = _sys.modules.get('detection.spring_scan')
            eng = _m.get_spring_scan() if _m is not None else None
            if eng is not None:
                row = eng.row_for(S) if hasattr(eng, 'row_for') else None
                mc = (eng.settings() or {}).get('min_charge', 80)
                rec, src = sg.scan_member(row, wl_rec, mc)
                bn = (sg.banner_side(eng.banner_agg()) if s.get('sprx_gate_banner')
                      and hasattr(eng, 'banner_agg') else None)
                out.append(sg.book_decide(sg.TAG_XS, rec, bn, side,
                                          bool(s.get('sprx_gate_banner')), src, adir=ad,
                                          settings=s, potential=_pot))
        return out

    def spring_for(self, symbols=None) -> Dict[str, Dict]:
        """🌀 Записи «Пружини» (лише памʼять) для монет WATCHLIST."""
        if not (getattr(self, '_settings', None) or {}).get('spring_enabled', True):
            return {}
        try:
            wl = {str(x).upper() for x in (self.get_watchlist() or [])}
        except Exception:
            wl = None
        src = dict(getattr(self, '_spring', None) or {})
        want = ({str(x).upper() for x in symbols} if symbols is not None else None)
        out = {}
        for S, rec in src.items():
            if wl is not None and wl and S not in wl:
                continue
            if want is not None and S not in want:
                continue
            out[S] = rec
        return out

    def ob_mark_for(self, symbols, tf: str = OB_MARK_TF) -> Dict[str, Dict]:
        """🏷 ПУБЛІЧНЕ читання позначки «останній OB 4H» по монетах.

        Для `/api/tm/state` (опитується кожні 5с): ЛИШЕ памʼять, жодних
        розрахунків, мережі чи БД. Монети, яку сканер ще не бачив (не в
        watchlist / перший цикл після рестарту), у відповіді НЕМАЄ.
        """
        out = {}
        # ⚠️ Лише монети WATCHLIST (вимога 26.10): монету, яку прибрали зі
        # списку, сканер більше не веде — її позначка застигла. Навіть якщо по
        # ній ще відкрита угода, показувати застиглий стан не можна.
        _wl = getattr(self, '_watchlist', None)
        watched = set(_wl) if _wl else None   # список невідомий → не фільтруємо
        is1h = str(tf or '').lower() == '1h'
        marks = getattr(self, '_ob_mark1h', {}) if is1h else self._ob_mark
        restored = getattr(self, '_ob_mark1h_restored' if is1h else '_ob_mark_restored', ())
        for x in (symbols or []):
            if not x:
                continue
            s = str(x).upper()
            if watched is not None and s not in watched:
                continue
            m = marks.get(s)
            if m:
                d = {k: v for k, v in m.items() if k not in ('ob', 'until')}
                if s in restored:
                    d['restored'] = True
                out[s] = d
        return out

    def _current_ob_bartime(self, symbol: str):
        """bar_time поточного 1H-OB (з sob_smc_ob_state на ob_filter_timeframe) —
        ідентифікатор «епохи» для `vob_one_per_ob`. None, коли валідного OB нема
        (bias=None або рядка ще немає) → у цьому стані VOB не фаєримо (чекаємо OB)."""
        try:
            from storage.db_operations import get_db
            ob_tf = self._settings.get('ob_filter_timeframe', '1h')
            row = get_db().get_smc_ob_state(symbol, ob_tf)
            if not row or row.get('bias') is None:
                return None
            return row.get('bar_time')
        except Exception:
            return None

    @staticmethod
    def _vob_epoch_decision(seen, ob_bt):
        """Рішення для `vob_one_per_ob` (чиста функція, `seen`=запам'ятований
        bar_time 1H-OB, `ob_bt`=поточний):
          • 'skip'     — немає валідного 1H-OB (None) → VOB не фаєримо;
          • 'baseline' — ПЕРШИЙ показ монети (`seen` None): запам'ятати ІСНУЮЧИЙ
            OB і НЕ фаєрити — він НЕ «новий» (відлік починаємо з наступного OB);
          • 'used'     — той самий OB, що вже базований/спожитий → ігнор;
          • 'fire'     — з'явився НОВИЙ 1H-OB (інший bar_time) → можна сигнал.
        Так прибираємо «фантом» на вже наявному OB: 1 сигнал лише на НОВИЙ OB."""
        if ob_bt is None:
            return 'skip'
        if seen is None:
            return 'baseline'
        if ob_bt == seen:
            return 'used'
        return 'fire'

    def _ob_filter_allows(self, symbol: str, side: str) -> bool:
        """OB Filter gate decision for a fresh signal.
        
        Returns True only when ALL of these hold:
          1) DB has a computed row for this (symbol, ob_timeframe)
          2) Row has a non-null bias matching the signal side
          3) `ob_filter_choch_only` (дефолт УВІМК) → блок мусить бути
             створений подією CHoCH, а не BOS.

        ⚠️ Пункт (3) — ОКРЕМИЙ тумблер, а не завжди-правило. Детектор фаєрить
        `storeOrdeBlock` на ОБИДВІ події (точна Pine-семантика), і тег осідає
        в `created_by_tag`:
          • CHoCH-блок — точка РОЗВОРОТУ, перший блок нової структури;
          • BOS-блок   — ПРОДОВЖЕННЯ, тренд уже йде і пробиває черговий свінг.
        Вхід по CHoCH-блоку — суттєво тісніший сетап (входимо у точці зміни
        структури, а не в розтягнутому русі), тому дефолт УВІМК. Вимкнено →
        стара поведінка: годиться БУДЬ-ЯКИЙ блок потрібного напрямку.

        Перевіряється ОСТАННІЙ блок і цього достатньо: obs[] у детекторі
        впорядкований найновішим уперед, і кожна нова подія (BOS або CHoCH)
        кладе свіжий блок згори. Тобто «лише з CHoCH» означає саме «ПОТОЧНИЙ
        блок мусить бути CHoCH-створений» — якщо після нього вже сформувався
        BOS-блок, вхід блокується (рух пішов у продовження).

        We err on the side of blocking: any uncertainty = block.
        """
        try:
            from storage.db_operations import get_db
        except Exception:
            return False
        
        ob_tf = self._settings.get('ob_filter_timeframe', '1h')
        try:
            row = get_db().get_smc_ob_state(symbol, ob_tf)
        except Exception:
            return False
        
        if row is None:
            # Never computed — block until next scan tick produces a row.
            return False
        
        bias = row.get('bias')
        if bias is None:
            # Computed, but no valid OB exists at this timeframe right now.
            return False
        
        # Direction match.
        if side == 'LONG' and bias != 'BULLISH':
            return False
        if side == 'SHORT' and bias != 'BEARISH':
            return False

        # 📐 «Лише з CHoCH» — окремий тумблер (див. docstring).
        if self._settings.get('ob_filter_choch_only', True):
            if (row.get('created_by_tag') or '').upper() != 'CHOCH':
                return False

        return True

    def _ob_state_label(self, symbol: str) -> str:
        """Стан 1H-OB словами — ЛИШЕ для розкладу у 🧾 Лозі.

        Рішення ухвалює `_ob_filter_allows`; тут ми показуємо ЧОМУ воно таке:
        «BEARISH/BOS» одразу пояснює відмову при увімкненому «лише з CHoCH»,
        інакше в лозі стояло б голе «OB(1h):✗»."""
        return (self._ob_state_info(symbol) or {}).get('label', '?')

    def _ob_state_info(self, symbol: str) -> Dict:
        """ПОВНИЙ опис блоку, за яким ухвалює рішення OB-фільтр.

        **Питання користувача (10.09): «що це за OB? Їх немає на графіку».**
        Раніше в лозі стояло лише `BEARISH/BOS` — бік і тег, і НІ ОДНОГО
        орієнтира, за яким блок можна знайти очима. А подія «🆕 Новий OB»
        поруч несе і свічку блоку, і ціну — тобто ДВА повідомлення про ТОЙ
        САМИЙ рядок БД описували його ПО-РІЗНОМУ.

        Тепер `label` несе те саме, що й рядок алерту:
        `BEARISH/BOS · свічка 10.09.26 о 03:00 UTC · $122.50–123.40`.

        ⚠️ **Джерело ОДНЕ** — той самий рядок `sob_smc_ob_state` на
        `ob_filter_timeframe`, який читає `_ob_filter_allows`. Ми нічого не
        перераховуємо: інакше повернувся б баг «мітка каже 1H, а числа з
        іншого TF».
        ⚠️ **Форматування теж ОДНЕ** — `ob_alert.fmt_utc` / `fmt_price`, ті
        самі функції, що друкують подію «🆕 Новий OB». Свій формат тут
        означав би два різні написання одного числа.

        Повертає `{label, bias, tag, bar_time, low, high, where}`; `where` —
        готовий «де шукати» (свічка + межі) або порожньо.
        """
        try:
            from storage.db_operations import get_db
            row = get_db().get_smc_ob_state(
                symbol, self._settings.get('ob_filter_timeframe', '1h'))
        except Exception:
            return {'label': '?', 'bias': None, 'tag': None, 'where': ''}
        if not row:
            return {'label': 'не рахувався', 'bias': None, 'tag': None, 'where': ''}
        bias = row.get('bias')
        if not bias:
            return {'label': 'нема блоку', 'bias': None, 'tag': None, 'where': ''}
        _tag_raw = (row.get('created_by_tag') or '?').upper()
        # ⚠️ Тег пишемо «CHoCH», а не «CHOCH» — у всьому проєкті саме так.
        tag = 'CHoCH' if _tag_raw == 'CHOCH' else _tag_raw
        bt = row.get('bar_time')
        lo, hi = row.get('bar_low'), row.get('bar_high')
        where = ''
        try:
            _oba = _oba_mod()
            bits = []
            if bt:
                bits.append(f"свічка {_oba.fmt_utc(_oba._to_sec(bt))} UTC")
            if lo and hi:
                bits.append(f"{_oba.fmt_price(lo)}–{_oba.fmt_price(hi)}")
            where = ' · '.join(bits)
        except Exception:
            where = ''
        return {'label': f"{bias}/{tag}" + (f" · {where}" if where else ''),
                'bias': bias, 'tag': tag, 'bar_time': bt,
                'low': lo, 'high': hi, 'where': where}


    @staticmethod
    def _compute_pd_pct(klines: List[Dict], swing_pivots: List[Dict],
                         current_price: float) -> Optional[float]:
        """Compute CURRENT PRICE position within the trailing range as a
        single percentage (0-100% in-range, can exceed for overshoots).
        
        Range definition is Pine-faithful (Pine SMC_PRO_BOT__47_ lines
        835-841 — `updateTrailingExtremes`). `trailing.top` and
        `trailing.bottom` are running max/min of high/low, RESET to the
        swing pivot's price when a new swing forms, then EXTEND via
        `max(high, trailing.top)` and `min(low, trailing.bottom)` on
        every subsequent bar.
        Practical effect: if price has crept above the latest swing
        high (without yet forming a new pivot), trailing.top tracks
        that new max — Pine's range expands to include it. Plain
        "latest swing pivot" would lag behind.
        
        Returns:
          float (rounded to 1 decimal) — position percent. Values can
                exceed [0, 100] when price has overshot the trailing
                extremes between bar updates (rare).
          None  — range can't be determined (no pivots yet, or
                  inverted/zero range).
        
        Zone classification was removed — caller (signal gate) compares
        the raw pct against configurable thresholds (pd_long_max_pct /
        pd_short_min_pct) for the actual filter decision.
        """
        if current_price is None or current_price <= 0:
            return None

        trailing_top, trailing_bottom = SMCScanner._swing_trailing_range(
            klines, swing_pivots)
        if trailing_top is None or trailing_bottom is None:
            return None

        range_size = trailing_top - trailing_bottom
        pos_pct = (current_price - trailing_bottom) / range_size * 100
        return round(pos_pct, 1)

    @staticmethod
    def _vob_age_bars(vol_klines, formation_time) -> int:
        """Скільки барів утворилось ПІСЛЯ formation_time OB-а (його «вік»).
        Використовується гейтом свіжості VOB-алерту: щойно-підтверджений OB
        має малий вік (~volumized_swing_length), застарілий/фантомний — великий.
        Юніт-агностично (порівнює 't' як є). Порожньо/некоректно → 0."""
        try:
            ft = int(formation_time or 0)
        except (TypeError, ValueError):
            return 0
        if ft <= 0 or not vol_klines:
            return 0
        n = 0
        for _k in vol_klines:
            try:
                if int(_k.get('t') or 0) > ft:
                    n += 1
            except (TypeError, ValueError):
                continue
        return n

    # Людські підписи рішень VOB-алерту (єдине джерело для логу й UI).
    _VOB_OUTCOME_LABELS = {
        'fired':        '✅ VOB СПРАЦЮВАВ',
        'filtered':     '⛔ VOB відсіяно фільтром',
        'stale':        '⌛ VOB застарілий (не свіжий)',
        'epoch':        '🔒 VOB пропущено (1 VOB на 1H OB)',
        'first_sight':  '👁 VOB базова лінія (перший показ)',
        'no_candidate': '∅ немає валідного VOB',
        'duplicate':    '↺ той самий VOB (вже опрацьований)',
        'no_1h_ob':     '⏳ немає 1H-OB (чекаємо новий 1H-OB)',
        'numbered':     '🔢 VOB (номер, не сигнал)',
    }

    @staticmethod
    def _vob_edge_outcome(prev, ft, age, max_age):
        """Чисте рішення по кандидату VOB (edge за formation_time + свіжість):
          • 'fresh'       — блок СВІЖИЙ → це СИГНАЛ, одразу у фільтри/обробку.
                            Свіжий блок фаєримо і на ПЕРШОМУ показі монети (навіть
                            після рестарту) — НЕ ковтаємо «поточний» блок як базу;
          • 'first_sight' — перший показ, але блок СТАРИЙ → тиха базова лінія
                            (старий блок не є сигналом, лише фіксуємо, що бачили);
          • 'duplicate'   — той самий/старіший OB (ft <= prev) → стабільний стан;
          • 'stale'       — НОВИЙ OB (новіший за базу), але вік > поріг → не сигнал.
        Тестується юніт-тестом. Ключова зміна: «блок на графіку = сигнал» —
        поточний свіжий блок обробляється, а не відкладається до наступного."""
        _fresh = (age is None or max_age is None or age <= max_age)
        if prev is None:
            return 'fresh' if _fresh else 'first_sight'
        try:
            if int(ft) <= int(prev):
                return 'duplicate'
        except (TypeError, ValueError):
            return 'duplicate'
        return 'fresh' if _fresh else 'stale'

    @staticmethod
    def _vob_epoch_reset_needed(prev_epoch, ob_bt):
        """«1 VOB на 1H OB»: True, якщо зʼявився СВІЖИЙ 1H-OB (інший bar_time) →
        треба скинути 5m-базу свіжості й чекати НОВИЙ 5m-VOB. None-OB → False
        (без валідного 1H-OB сигналу не буває)."""
        return ob_bt is not None and ob_bt != prev_epoch

    # Скільки останніх formation_time тримаємо як «вже опрацьовані» на бік.
    VOB_SEEN_CAP = 12
    # Версія бази «опрацьованих» VOB. Підняти, коли змінюється детектор
    # (інші formation_time) — тоді перший прохід мовчки перебазує графік.
    # 2 = Zone Count до Combine (30.09).
    VOB_BASELINE_VER = 2
    # Скільки живих блоків віддавати на показ (LuxAlgo теж має ліміт показу)
    # і стеля памʼяті на кількість монет у `_ob_zones`.
    OB_ZONES_SHOW = 8
    OB_ZONES_CAP = 300

    # Скільки паралельних завантажень барів тримаємо. Це чисте мережеве
    # очікування (GIL відпускається), тож пул дає майже лінійне прискорення.
    # 8 — компроміс між швидкістю циклу і навантаженням на біржовий rate-limit.
    PREFETCH_WORKERS = 8

    def _prefetch_specs(self):
        """(tf, limit) — які саме набори барів потрібні КОЖНІЙ монеті за цикл.
        Рівно ті, що потім запитує сам скан: головний TF, Volumized TF, 1H для
        OB-стану та TF PD-зони. Дублікати (той самий tf+limit) прибираємо."""
        s = self._settings
        specs = {(s.get('timeframe', '15m'), KLINES_LIMIT)}
        if s.get('use_volumized_ob', True) or s.get('vob_alert_enabled', False):
            specs.add((s.get('volumized_timeframe', '1h'), 3000))
        specs.add((s.get('ob_filter_timeframe', '1h'), 700))
        specs.add((s.get('pd_zone_timeframe', '1h'), 3000))
        return [sp for sp in specs if sp[0]]

    def _prefetch_klines(self, md, symbols, specs):
        """Завантажує бари для (символ × spec) ПАРАЛЕЛЬНО в `self._prefetch`.
        Помилка окремого запиту не валить цикл — просто не буде префетчу, і
        скан довантажить сам (послідовно), як і раніше."""
        if not md or not hasattr(md, 'fetch_klines'):
            return
        try:
            from concurrent.futures import ThreadPoolExecutor
        except Exception:
            return
        _has_iv = 'interval' in md.fetch_klines.__code__.co_varnames

        def _one(job):
            sym, tf, lim = job
            try:
                kl = (md.fetch_klines(sym, limit=lim, interval=tf) if _has_iv
                      else md.fetch_klines(sym, limit=lim))
                if kl:
                    self._prefetch[(sym, tf, lim)] = kl
            except Exception:
                pass

        jobs = [(sym, tf, lim) for sym in symbols for (tf, lim) in specs]
        if not jobs:
            return
        workers = max(2, min(self.PREFETCH_WORKERS, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix='smc-pf') as ex:
            list(ex.map(_one, jobs))

    def _pf_klines(self, md, symbol, tf, limit):
        """Бари з префетчу (миттєво) або, якщо їх там немає, звичайний запит.
        ЄДИНА точка отримання барів у скані — щоб префетч не розходився з тим,
        що реально використовується."""
        kl = (self._prefetch or {}).pop((symbol, tf, limit), None)
        if kl:
            return kl
        try:
            if hasattr(md, 'fetch_klines') and \
               'interval' in md.fetch_klines.__code__.co_varnames:
                return md.fetch_klines(symbol, limit=limit, interval=tf)
            return md.fetch_klines(symbol, limit=limit)
        except Exception:
            return None

    @staticmethod
    def _vob_before_ob(ft, ob_bt):
        """Чи 5m-блок утворився ДО (або рівно на) барі 1H-OB.

        Використовується при скиданні такту: базувати (тобто «вважати вже
        врахованим») можна ЛИШЕ старі блоки. Блок, що виник ПІСЛЯ 1H-OB, — це
        очікуваний «новий VOB» такту й мусить дати сигнал. Обидва значення —
        епоха в мс (`kline['t']`). Якщо часу немає — вважаємо блок СТАРИМ
        (безпечніше: не фаєрити зайве)."""
        try:
            _ft = int(ft)
            _ob = int(ob_bt)
        except (TypeError, ValueError):
            return True
        if _ft <= 0 or _ob <= 0:
            return True
        return _ft <= _ob

    @staticmethod
    def _vob_seen_list(seen, side):
        """Список УЖЕ ОПРАЦЬОВАНИХ formation_time для боку (з міграцією зі
        старого формату — одиночного int-«водяного знаку»)."""
        v = (seen or {}).get(side)
        if isinstance(v, list):
            return v
        if isinstance(v, (int, float)) and v:
            return [int(v)]
        return []

    @staticmethod
    def _vob_seen_add(seen, side, ft, cap=None):
        """Позначити formation_time опрацьованим (з обмеженням довжини)."""
        cap = cap or SMCScanner.VOB_SEEN_CAP
        lst = SMCScanner._vob_seen_list(seen, side)
        ft = int(ft)
        if ft not in lst:
            lst.append(ft)
            if len(lst) > cap:
                del lst[:-cap]
        seen[side] = lst
        return lst

    @staticmethod
    def _vob_outcome(done_list, ft, age, max_age):
        """Рішення по кандидату VOB на основі НАБОРУ опрацьованих блоків.

        РАНІШЕ був «водяний знак» (`ft > prev`), і це створювало ПАСТКУ: коли
        поточний OB ставав breaker, він випадав зі списку, «найновішим» ставав
        СТАРІШИЙ блок із МЕНШИМ formation_time → він назавжди лишався
        'duplicate', і бот вічно «чекав #N+1», хоч на графіку блок змінився.
        ТЕПЕР (вимога 30.09: «VOB, що вже на графіку, не беремо — лише
        НОВОУТВОРЕНИЙ»):
          • 'duplicate'   — цей formation_time уже опрацьовано, АБО блок
                            СТАРІШИЙ за найновіший опрацьований (він уже був
                            на графіку — напр. проявився після breaker);
          • 'first_sight' — перший показ монети: ВСЕ, що зараз на графіку,
                            лише база, НЕЗАЛЕЖНО від віку (тиша);
          • 'stale'       — новіший блок, але старший за поріг свіжості;
          • 'fresh'       — НОВОУТВОРЕНИЙ блок у межах свіжості → сигнал.
        """
        try:
            ft = int(ft)
        except (TypeError, ValueError):
            return 'duplicate'
        done = [int(x) for x in (done_list or []) if isinstance(x, (int, float))]
        if ft in done:
            return 'duplicate'
        if not done:
            return 'first_sight'
        if ft <= max(done):
            return 'duplicate'
        _fresh = (age is None or max_age is None or age <= max_age)
        return 'fresh' if _fresh else 'stale'

    @staticmethod
    def _vob_is_signal_candidate(fired_epoch, ob_bt):
        """«1 РЕЗУЛЬТАТИВНИЙ сигнал на 1H-OB»: КОЖЕН новий VOB — кандидат у сигнал,
        доки на цьому 1H-OB ще НЕ було спрацювання, що пройшло всі фільтри.
        Відсів фільтром такт НЕ витрачає (наступний VOB пробує знову); такт
        витрачає ЛИШЕ реально відкритий сигнал. Нумерація — окремо, для показу."""
        return not SMCScanner._vob_epoch_already_fired(fired_epoch, ob_bt)

    @staticmethod
    def _vob_epoch_already_fired(fired_epoch, ob_bt):
        """«1 сигнал на 1 1H-OB»: True, якщо в ЦІЙ епосі 1H-OB сигнал уже
        фактично спрацював → чекаємо НОВИЙ 1H-OB."""
        return ob_bt is not None and fired_epoch == ob_bt

    @staticmethod
    def _vob_age_label(ft, age, tf=''):
        """Людський підпис блоку для логу: вік у барах + скільки це годин/хвилин
        + ЧАС ФОРМУВАННЯ у звичайному вигляді.

        РАНІШЕ в лог ішло «Свіжий Volumized OB» навіть для блоку віком 125 барів
        (10+ год) — слово «свіжий» брехало, бо вікно свіжості за замовчуванням
        вимкнене (фаєрить будь-який ще НЕ опрацьований блок). Плюс писався голий
        `ft=1787536500000`, який неможливо звірити з графіком очима."""
        bits = []
        if age is not None:
            _m = 0
            try:
                _tf = (tf or '').lower().strip()
                _per = (int(_tf[:-1]) if _tf[:-1].isdigit() else 0)
                _m = _per * (60 if _tf.endswith('h') else 1) * int(age)
            except (TypeError, ValueError):
                _m = 0
            _hum = ''
            if _m >= 60:
                _hum = f' (~{_m / 60:.1f} год)'
            elif _m > 0:
                _hum = f' (~{_m} хв)'
            bits.append(f'вік {age} барів{_hum}')
        try:
            _ft = int(ft or 0)
            if _ft > 0:
                _sec = _ft / 1000.0 if _ft > 1e12 else float(_ft)
                bits.append('утв. ' + datetime.fromtimestamp(
                    _sec, tz=timezone.utc).strftime('%d.%m %H:%M UTC'))
        except (TypeError, ValueError, OSError, OverflowError):
            pass
        return ' · '.join(bits)

    @staticmethod
    def _vob_chart_candidates(vol_result):
        """🖼 ЄДИНИЙ кандидат = блок, який РЕАЛЬНО намальований на графіку.

        Вимога користувача: «що виводиться на графік, то і вважається VOB-
        сигналом». Панель малює РІВНО ОДИН бокс — `d.volumized_ob`, тобто
        `latest_ob` (найновіший серед обох боків, та сама функція й ті самі
        бари). Тож і сигнал, і нумерація, і лог мусять іти САМЕ по ньому.

        РАНІШЕ бралися найновіші блоки ОБОХ боків. Протилежний бік часто був
        багатоденної давності (у лозі траплялись блоки віком 1500-2800 барів
        5m = 5-10 діб) — на графіку його не видно, але він крутив лічильник
        (ETH «VOB #8», LDO «#7») і навіть фаєрив сигнали.

        `breaker` пропускаємо: такий бокс малюється пунктиром із «✕», тобто
        зона ВЖЕ ЗНЕЦІНЕНА — вхід по ній був би помилкою.
        Повертає [] або [(side, ob, formation_time)] — рівно один елемент."""
        ob = (vol_result or {}).get('latest_ob')
        if not ob or ob.get('breaker'):
            return []
        try:
            ft = int(ob.get('formation_time') or 0)
        except (TypeError, ValueError):
            return []
        if ft <= 0:
            return []
        return [('LONG' if ob.get('type') == 'Bull' else 'SHORT', ob, ft)]

    @staticmethod
    def _vob_pick_candidates(newest_bull, newest_bear):
        """ОБИДВА напрямки НЕЗАЛЕЖНО → список (side, ob, formation_time),
        відсортований за часом (старіші першими). Пропускає breaker/невалідні.
        Так за один цикл обробляємо і бичачий, і ведмежий новий VOB — жоден не
        губиться (раніше брався ЛИШЕ один, максимальний за часом → інший зникав
        «між перевірками»). Найновіший — останній у списку, тож його статус
        лишається у vob_diag (це те, що user бачить на графіку)."""
        out = []
        for _s, _ob in (('LONG', newest_bull), ('SHORT', newest_bear)):
            if not _ob or _ob.get('breaker'):
                continue
            try:
                _oft = int(_ob.get('formation_time') or 0)
            except (TypeError, ValueError):
                continue
            if _oft <= 0:
                continue
            out.append((_s, _ob, _oft))
        out.sort(key=lambda c: c[2])
        return out

    def _vob_log_decision(self, symbol, side, outcome, *, age=None, max_age=None,
                          ft=None, vol_tf='', detail='', num=None, log_it=False):
        """Оновлює діагностику VOB (`self._vob_diag[symbol]`, для get_state/UI) І
        пише подію в 🧾 Лог роботи бота.

        ВИМОГА КОРИСТУВАЧА: **жоден VOB не має бути мовчки проігнорований** — у
        лозі мусить бути інформація про КОЖЕН блок і його вердикт
        (fired/filtered/numbered/duplicate/stale/first_sight/no_1h_ob/no_candidate).

        Анти-флуд (щоб лог лишався читабельним, а не 57 однакових рядків щоциклу):
        пишемо ЛИШЕ коли стан РЕАЛЬНО змінився — тобто змінилась хоч одна з ознак
        (outcome, formation_time, бік, номер). Той самий блок у тому самому стані
        повторно НЕ дублюється. `log_it` лишено для сумісності викликів."""
        try:
            rec = {'ts': time.time(), 'side': side, 'outcome': outcome,
                   'label': self._VOB_OUTCOME_LABELS.get(outcome, outcome),
                   'age': age, 'max_age': max_age, 'ft': ft,
                   'tf': vol_tf, 'detail': detail, 'num': num}
            with self._lock:
                _prev = self._vob_diag.get(symbol) or {}
                self._vob_diag[symbol] = rec
            # Ключ стану: якщо не змінився — не дублюємо рядок у лозі.
            _key = (outcome, ft, side, num)
            _prev_key = (_prev.get('outcome'), _prev.get('ft'),
                         _prev.get('side'), _prev.get('num'))
            if _key == _prev_key:
                return
        except Exception:
            return
        # ── ЩО ЙДЕ В 🧾 ЛОГ, А ЩО ЛИШЕ В БЕЙДЖ ─────────────────────────────
        # У лог — ЛИШЕ реальні події та реальні ПРОПУСКИ сигналу:
        #   • epoch     — такт 1H-OB уже витрачений результативним сигналом;
        #   • no_1h_ob  — немає 1H-OB, тому сигналів не буде.
        # НЕ в лог (це СТАБІЛЬНІ СТАНИ, а не події — вони видні в бейджі
        # `vob_diag` на панелі в реальному часі; у проді давали 51% обсягу логу:
        # duplicate 165 + numbered 93 + no_candidate 29 за 8.5 год):
        #   • duplicate     — блок уже опрацьований, чекаємо наступний;
        #   • numbered      — новий блок, але такт уже витрачено;
        #   • no_candidate  — валідного VOB просто немає;
        #   • first_sight   — тиха базова лінія;
        #   • stale         — старий блок (30.09: «VOB, що вже на графіку, не
        #                     беремо до уваги» — це НЕ подія, у лозі був спам).
        # 'fired'/'filtered' теж не дублюємо — основний шлях уже пише
        # `signal`/`rejected` з повним розкладом фільтрів.
        if outcome not in ('epoch', 'no_1h_ob'):
            return
        try:
            from detection.activity_log import log_activity
        except Exception:
            return
        _lbl = self._VOB_OUTCOME_LABELS.get(outcome, outcome)
        _bits = [f'{_lbl} ({vol_tf})' + (f' {side}' if side else '')]
        if num is not None:
            _bits.append(f'VOB #{num}')
        # Вік + ЧАС ФОРМУВАННЯ у людському вигляді (замість голого ft=...),
        # щоб рядок можна було звірити з боксом на графіку очима.
        _al = self._vob_age_label(ft, age, vol_tf)
        if _al:
            _bits.append(_al + (f' · поріг {max_age}' if max_age else ''))
        if detail:
            _bits.append(detail)
        try:
            log_activity(symbol, 'skipped', ' · '.join(_bits),
                         side=side, source='VOB')
        except Exception:
            pass

    # ═══ 💧 VOB + 🧮 БАНЕР + ТАБЛИЦЯ 💧 СКАНЕРА → СИГНАЛ (вимога 19.09) ═══
    def _liq_vob_check(self, symbol, vol_result, vol_tf, vol_klines):
        """НОВИЙ VOB звіряємо з таблицею 💧 Сканера ліквідності.

        **Вимога дослівно:** «Якщо увімкнено 📦 Volumized OB Trend і увімкнено
        "Сканер ліквідності", то кожен новоутворений VOB звіряємо з таблицею
        "Сканер ліквідності", і якщо співпадає напрямок VOB + напрямок банера
        "VSV-монітор" і є така ж монета у таблиці — одразу маємо сигнал і
        відправляємо монету далі по алгоритму в Чергу (якщо активно) або
        відразу відкриваємо угоду, перед цим перевіривши, чи не існує вже
        відкрита така угода.»

        Ключові рішення (кожне — урок, уже сплачений у цьому проєкті):
        • **Блок — САМЕ ТОЙ, ЩО НА ГРАФІКУ** (`_vob_chart_candidates`): та сама
          функція, що й у 🟪 VOB-алерта. Своєї «новизни» не вигадуємо.
        • **«НОВИЙ» = ще НЕ опрацьований** (`_vob_outcome` над СПИСКОМ
          formation_time) — інакше пастка breaker: коли поточний блок стає
          breaker, найновішим стає СТАРІШИЙ, і водяний знак завис би назавжди.
        • **ВІКНО СВІЖОСТІ** — те саме, що у VOB-алерта (`vob_alert_max_age_bars`,
          0 = авто `swing_length + 2`). «Новоутворений» — це момент появи; другого
          числа для того самого поняття не заводимо.
        • **РОЗБІГ НЕ КОВТАЄ БЛОК:** якщо збігу зараз немає (монети ще немає в
          таблиці, банер щойно розвернувся, угода відкрита) — блок НЕ
          позначаємо опрацьованим і спробуємо ще, доки він у вікні свіжості.
          Той самий прийом, що `wait_htf` у 🆕 Новому OB.
        • **ЧЕРЕЗ СПІЛЬНІ ВОРОТА `_signal_allowed`, І НІЯК ІНАКШЕ** (урок
          ASTERUSDT). «Далі по алгоритму в Чергу або відкрити» робить
          `tm.on_signal` → `intercept`: черги вирішують самі, а коли всі
          вимкнені — TM відкриває напряму.
        • **Угода вже відкрита → сигналу немає** (дослівна вимога): питаємо
          ПУБЛІЧНИЙ `tm.has_open_position` (обидві книги).
        """
        try:
            _cands = self._vob_chart_candidates(vol_result)
            if not _cands:
                return
            side, ob, ft = _cands[-1]
            lh_mod = _lh_mod()
            lh = lh_mod.get_liq_hunter() if lh_mod else None
            if not lh:
                return          # сканера немає/не піднявся — шлях просто мовчить
            # ⚠️ Гейт шляху питаємо ДО того, як чіпати базу: вимкнений сканер
            # НЕ має «зʼїдати» блоки — інакше після вмикання перший же реальний
            # блок виглядав би вже опрацьованим.
            if not lh.vob_signal_on():
                return
            ok, note, _row = lh.vob_match(symbol, side)
            _done = self._vob_seen_list(self._liqvob_seen.setdefault(symbol, {}),
                                        side)
            _age = self._vob_age_bars(vol_klines, ft)
            _sl = int(self._settings.get('volumized_swing_length', 10) or 10)
            _cfg_age = int(self._settings.get('vob_alert_max_age_bars', 0) or 0)
            _max_age = _cfg_age if _cfg_age > 0 else (_sl + 2)
            _out = self._vob_outcome(_done, ft, _age, _max_age)
            if _out == 'duplicate':
                return
            if _out in ('first_sight', 'stale'):
                # Старий блок: сигналом він був у момент появи, а не тепер.
                # Тиха база — у лог нічого (це СТАН, не подія).
                self._vob_seen_add(self._liqvob_seen[symbol], side, ft)
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': _out, 'ft': ft,
                    'tf': vol_tf, 'note': f'вік {_age} барів, поріг {_max_age}'}
                return
            # ── блок СВІЖИЙ і ще не опрацьований ────────────────────────────
            if self._vob_fired_ft.get(symbol) == ft:
                # Той самий блок щойно пішов як 🟪 VOB-алерт — ДРУГОГО сигналу
                # по ньому не робимо (у черзі це був би той самий запис).
                self._vob_seen_add(self._liqvob_seen[symbol], side, ft)
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'dup', 'ft': ft,
                    'tf': vol_tf, 'note': 'цей блок уже пішов як 🟪 VOB-алерт'}
                lh.note_vob_signal(symbol, side, 'dup',
                                   'блок уже пішов як 🟪 VOB-алерт')
                return
            if not ok:
                # Збігу немає → блок НЕ опрацьовуємо: таблиця оновлюється раз на
                # 15 хв, банер підтверджується хвилинами, і блок цілком може
                # «дочекатись» збігу, поки він свіжий.
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'wait', 'ft': ft,
                    'tf': vol_tf, 'note': note}
                return
            from detection.trade_manager import get_trade_manager
            _tm = get_trade_manager()
            if _tm and _tm.has_open_position(symbol):
                # Дослівна вимога: перед відправкою перевіряємо, чи немає вже
                # відкритої угоди. Блок НЕ опрацьовуємо — угода може закритись,
                # поки блок ще свіжий.
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'in_trade',
                    'ft': ft, 'tf': vol_tf, 'note': 'угода по монеті вже відкрита'}
                lh.note_vob_signal(symbol, side, 'in_trade',
                                   'угода по монеті вже відкрита')
                return
            if SMCScanner._dir_paused(self, symbol, side):
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'wait', 'ft': ft,
                    'tf': vol_tf, 'note': f'⏸ кнопку {side} вимкнено'}
                return          # ⏸ блок НЕ опрацьовано — чекає вмикання кнопки
            # Блок опрацьовано (сигнал або відсів фільтрами — обидва рази РАЗ).
            self._vob_seen_add(self._liqvob_seen[symbol], side, ft)
            try:
                from detection.activity_log import log_activity
            except Exception:
                log_activity = lambda *a, **k: None
            _entry = (self._get_live_price(symbol)
                      or (ob.get('top') if side == 'SHORT' else ob.get('bottom'))
                      or 0)
            _ok, _reason, _detail = self._signal_allowed(symbol, side,
                                                         at_intake=True)
            _head = (f'💧 VOB + Сканер ліквідності ({vol_tf}) {side} · {note} · '
                     f'{self._vob_age_label(ft, _age, vol_tf)}')
            log_activity(symbol, 'signal', f'{_head} · {_detail}',
                         side=side, source='LIQ-VOB')
            if _ok:
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'signal',
                    'ft': ft, 'tf': vol_tf, 'note': note}
                lh.note_vob_signal(symbol, side, 'signal', note)
                if _tm:
                    _tm.on_signal(symbol=symbol, side=side,
                                  entry_price=_entry, opened_by='liq_vob')
            else:
                log_activity(symbol, 'rejected', _reason, side=side,
                             source='LIQ-VOB')
                self._liqvob_diag[symbol] = {
                    'ts': time.time(), 'side': side, 'state': 'rejected',
                    'ft': ft, 'tf': vol_tf, 'note': _reason}
                lh.note_vob_signal(symbol, side, 'rejected', _reason)
        except Exception as _e:
            if self._errors <= 5:
                print(f"[SMC] LIQ-VOB error for {symbol}: {_e}")

    @staticmethod
    def _swing_hl_labels(trend):
        """TradingView / LuxAlgo naming for the swing extremes, by swing trend.
        Returns (high_label, low_label):
          • bull  (trend > 0) — ('Weak High', 'Strong Low')
            (у висхідному тренді high зазвичай знімають → слабкий; low породив
             BOS вгору → сильний)
          • bear  (trend < 0) — ('Strong High', 'Weak Low')
          • undefined (0)     — трактуємо як бичаче ('Weak High', 'Strong Low')
        """
        if (trend or 0) < 0:
            return 'Strong High', 'Weak Low'
        return 'Weak High', 'Strong Low'

    @staticmethod
    def _swing_trailing_range(klines: List[Dict],
                              swing_pivots: List[Dict]):
        """The DEALING RANGE — trailing swing extremes (top, bottom).

        Pine-faithful (`updateTrailingExtremes`): start from the latest swing
        high/low pivot price, then EXTEND with max(high)/min(low) of every bar
        since that pivot (so a creep above the last swing high grows the range).

        This is the SINGLE SOURCE OF TRUTH for the swing high/low: the PD-zone
        %, the chart badge, AND the Strong/Weak High-Low lines all read this,
        so they can never disagree. Returns (top, bottom) floats, or
        (None, None) when it can't be determined (no pivots / inverted range).
        """
        if not swing_pivots:
            return None, None

        latest_high_pivot = None
        latest_low_pivot = None
        for p in reversed(swing_pivots):
            ptype = p.get('type', '')
            if ptype in ('HH', 'LH') and latest_high_pivot is None:
                latest_high_pivot = p
            elif ptype in ('HL', 'LL') and latest_low_pivot is None:
                latest_low_pivot = p
            if latest_high_pivot is not None and latest_low_pivot is not None:
                break

        if latest_high_pivot is None or latest_low_pivot is None:
            return None, None

        high_pivot_idx = latest_high_pivot.get('idx', 0) or 0
        low_pivot_idx = latest_low_pivot.get('idx', 0) or 0

        trailing_top = float(latest_high_pivot.get('price', 0))
        trailing_bottom = float(latest_low_pivot.get('price', 0))

        n = len(klines) if klines else 0
        if n > 0:
            for i in range(min(high_pivot_idx, n), n):
                h = klines[i].get('h', klines[i].get('p', 0))
                if h > trailing_top:
                    trailing_top = h
            for i in range(min(low_pivot_idx, n), n):
                l = klines[i].get('l', klines[i].get('p', 0))
                if l < trailing_bottom:
                    trailing_bottom = l

        if trailing_top <= trailing_bottom:
            return None, None
        return trailing_top, trailing_bottom
    
    def _pd_zone_filter_allows(self, symbol: str, side: str) -> bool:
        """PD Zone gate — threshold-based.
        
        Two configurable thresholds:
          pd_long_max_pct  (default 75) — block LONG  if pos_pct >= this
          pd_short_min_pct (default 25) — block SHORT if pos_pct <= this
        
        Returns True (allow) when:
          • Filter is disabled
          • Pct unknown (defensive) — actually blocks instead, see below
          • For LONG:  pos_pct < pd_long_max_pct
          • For SHORT: pos_pct > pd_short_min_pct
        
        Returns False (block) when:
          • Pct hasn't been computed yet (insufficient pivots, fresh symbol)
          • Pct is at/beyond the side's threshold
        
        Note on "no pct → block": some users might prefer "no filter
        info → allow", but blocking on missing data is safer — SMC
        signals are rare enough that one extra scan tick of patience
        won't matter, and we avoid opening risky positions when the
        filter doesn't yet have data.
        """
        if not self._settings.get('use_pd_zone_filter', True):
            return True  # Filter disabled — pass through
        
        cached = self._pd_zone_cache.get(symbol)
        if not cached:
            print(f"[SMC] 🚫 PD Zone Filter blocked {symbol} {side}: "
                  f"pct not yet computed")
            return False
        
        pct = cached.get('pct')
        if pct is None:
            print(f"[SMC] 🚫 PD Zone Filter blocked {symbol} {side}: "
                  f"insufficient swing pivots (range undefined)")
            return False
        
        long_max = float(self._settings.get('pd_long_max_pct', 75.0))
        short_min = float(self._settings.get('pd_short_min_pct', 25.0))
        
        if side == 'LONG' and pct >= long_max:
            print(f"[SMC] 🚫 PD Zone Filter blocked {symbol} LONG: "
                  f"price at {pct}% — too high (threshold ≥{long_max}%)")
            return False
        if side == 'SHORT' and pct <= short_min:
            print(f"[SMC] 🚫 PD Zone Filter blocked {symbol} SHORT: "
                  f"price at {pct}% — too low (threshold ≤{short_min}%)")
            return False

        return True

    def get_pd_pct(self, symbol: str):
        """Cached Premium/Discount position % (0=bottom/Discount .. 100=top/
        Premium) for `symbol` on pd_zone_timeframe, or None if not computed.
        Public accessor for other modules (e.g. FF Queue-2 confluence)."""
        c = (self._pd_zone_cache.get((symbol or '').upper())
             or self._pd_zone_cache.get(symbol))
        return c.get('pct') if c else None

    def get_pd_thresholds(self):
        """(premium_min, discount_max) — pos_pct ≥ premium_min = Premium;
        pos_pct ≤ discount_max = Discount; else Equilibrium."""
        return (float(self._settings.get('pd_long_max_pct', 75.0)),
                float(self._settings.get('pd_short_min_pct', 25.0)))
    
    def _forecast_filter_allows(self, symbol: str, side: str, at_intake: bool = False) -> bool:
        """Forecast 1H / 4H gate.

        at_intake=True (момент appearance сигналу): блокуємо ЛИШЕ явну
        ПРОТИЛЕЖНІСТЬ прогнозу; nodata/neutral → пропускаємо В ЧЕРГУ (сигнал
        ЧЕКАЄ вердикту, а не викидається). Строга перевірка (потрібен match)
        робиться при ВІДКРИТТІ з черги (`_open` re-gate) — коли вердикт уже є.
        at_intake=False (дефолт, момент відкриття): строга логіка нижче.
        
        Settings consulted:
          forecast_1h_filter_enabled (bool)
          forecast_4h_filter_enabled (bool)
          forecast_combine_mode      ('AND' or 'OR')
        
        Forecast `side` values: +1 = LONG, -1 = SHORT, 0 = neutral.
        
        Decision matrix when only ONE filter is ON:
          - matches signal direction → allow
          - opposite                 → block
          - neutral (side == 0)      → block
          - cache miss / no data     → block (err on the side of caution,
            matches other filters' "no data → block" semantics)
        
        When BOTH filters are ON:
          AND — both 1H and 4H must individually allow the signal
          OR  — at least one must explicitly match the signal direction,
                AND the other must NOT be actively contradicting.
                Specifically, in OR mode:
                  - one filter allows + other allows  → pass
                  - one filter allows + other neutral → pass (no contradiction)
                  - one filter allows + other opposite → block
                  - both neutral                       → block
                  - any cache miss with the other not matching → block
        
        We block on cache miss because the ForecastEngine runs on its own
        cadence; if a symbol hasn't been processed yet, the safest answer
        is "wait". The next scan tick will revisit.
        """
        want_1h = bool(self._settings.get('forecast_1h_filter_enabled', False))
        want_4h = bool(self._settings.get('forecast_4h_filter_enabled', False))
        if not want_1h and not want_4h:
            return True  # No filter active
        
        # Map signal side label → forecast side value
        target = 1 if side == 'LONG' else -1

        # 🔮 ЦЕЙ фільтр — ЛИШЕ НАПРЯМОК (1H/4H match + AND/OR). Мін. СИЛА винесена
        # в ОКРЕМИЙ незалежний фільтр `_forecast_strength_allows`
        # (`forecast_strength_filter_enabled`), тож тут силу НЕ враховуємо.
        min_conf = 0

        # Pull cached forecast for this symbol
        forecast_1h = None
        forecast_4h = None
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is not None:
                cached = fe.get(symbol)
                if cached:
                    forecast_1h = cached.get('forecast_1h')
                    forecast_4h = cached.get('forecast_4h')
        except Exception:
            pass

        def evaluate(fc, label):
            """Return one of: 'match', 'weak', 'opposite', 'neutral', 'nodata'."""
            if not fc or not isinstance(fc, dict):
                return 'nodata'
            s = fc.get('side', None)
            if s is None:
                return 'nodata'
            if s == 0:
                return 'neutral'
            if s != target:
                return 'opposite'
            # Напрямок збігся — перевіряємо силу (впевненість), якщо задано поріг.
            if min_conf > 0:
                try:
                    conf = float(fc.get('confidence') or 0)
                except (TypeError, ValueError):
                    conf = 0.0
                if conf < min_conf:
                    return 'weak'
            return 'match'
        
        r1 = evaluate(forecast_1h, '1H') if want_1h else None
        r4 = evaluate(forecast_4h, '4H') if want_4h else None

        # 🕒 ІНТЕЙК: не викидаємо сигнал через відсутній вердикт — блокуємо ЛИШЕ
        # явну протилежність; решту (nodata/neutral/match) пускаємо в чергу чекати.
        if at_intake:
            if r1 == 'opposite' or r4 == 'opposite':
                print(f"[SMC] 🚫 Forecast (intake) blocked {symbol} {side}: opposite")
                return False
            return True
        
        # Single-filter mode — simple match check
        if want_1h and not want_4h:
            if r1 == 'match':
                return True
            print(f"[SMC] 🚫 Forecast 1H blocked {symbol} {side}: {r1}")
            return False
        if want_4h and not want_1h:
            if r4 == 'match':
                return True
            print(f"[SMC] 🚫 Forecast 4H blocked {symbol} {side}: {r4}")
            return False
        
        # Both ON — combine
        mode = str(self._settings.get('forecast_combine_mode', 'AND')).upper()
        if mode not in ('AND', 'OR'):
            mode = 'AND'
        
        if mode == 'AND':
            if r1 == 'match' and r4 == 'match':
                return True
            print(f"[SMC] 🚫 Forecast AND blocked {symbol} {side}: "
                  f"1H={r1}, 4H={r4}")
            return False
        else:  # OR
            # At least one explicit match, the other must not contradict
            if r1 == 'match' and r4 != 'opposite' and r4 != 'nodata':
                return True
            if r4 == 'match' and r1 != 'opposite' and r1 != 'nodata':
                return True
            # Edge: one match + other nodata — still block (we treat nodata
            # as caution; if user wants more permissive, they can disable
            # the unused TF entirely)
            print(f"[SMC] 🚫 Forecast OR blocked {symbol} {side}: "
                  f"1H={r1}, 4H={r4}")
            return False
    
    # ========================================
    # Alerts logic
    # ========================================
    
    @staticmethod
    def _alertable_ids(new_events) -> set:
        """🔇 Які з нових подій МАЮТЬ ПРАВО дати алерт — по ОДНІЙ на напрямок.

        ЧИСТА функція (без I/O, без стану) → юніт-тест.

        `new_events` = [(eid, ev), …]. Повертає множину `eid` НАЙНОВІШИХ подій
        кожного напрямку (`ev['dir']`), тобто максимум ДВА алерти за прохід:
        один бичачий, один ведмежий.

        **Чому це потрібно** (кейс 10.09): події приходять ПАЧКОЮ, і при
        вимкненому вікні свіжості (`recency_minutes = 0`) кожна ланка старого
        ланцюга CHoCH вважалась «свіжою» і фаєрила власний алерт. На проді один
        прохід дав 40 «сигналів» по BCHUSDT за 0.8 секунди.

        ⚠️ **Новизна тут вимірюється `to_t`** (бар, на якому close перетнув
        рівень), а НЕ `from_t` зі складу `eid`: `from_t` — це СТАРИЙ півот, що
        ламається, і за ним «найновіша» подія була б не тією, що на графіку.
        ⚠️ Порожній вхід → порожня множина (нічого не фаєримо, а не «все»).
        """
        best = {}
        for item in (new_events or []):
            try:
                eid, ev = item
            except (TypeError, ValueError):
                continue
            if not isinstance(ev, dict):
                continue
            d = ev.get('dir')
            try:
                t = int(ev.get('to_t', 0) or 0)
            except (TypeError, ValueError):
                t = 0
            cur = best.get(d)
            if cur is None or t > cur[0]:
                best[d] = (t, eid)
        return {eid for _t, eid in best.values()}

    def _process_alerts(self, symbol: str, result: Dict):
        # Note: SMC scanner no longer sends Telegram messages directly.
        # Telegram delivery is owned by Trade Manager (real or test mode),
        # which has its own per-mode toggles. The pipeline below still runs
        # regardless of any legacy 'telegram_alerts' setting in DB, because
        # it does signal markers, dedup state, and TM hooks — all of which
        # are independent of Telegram.
        events = result.get('internal', {}).get('events', [])
        # 🐞 «ПЕРШИЙ СКАН» НЕ МОЖНА ЗАРАХОВУВАТИ БЕЗ ВОДЯНОГО ЗНАКУ (кейс 29.09).
        # Раніше обидва ранні виходи нижче ставили `_first_scan_done=True`, а
        # `_event_hwm` лишався 0. Наступний прохід із подіями вважав УСЮ історію
        # «новою»: по RENDER/SKY/VVV/PONS/QNT за 50с пішло ~35 сигналів на
        # монету, а угоди відкрились за рівнем МІСЯЧНОЇ давності (RENDER $1.4250
        # при ціні $1.93 → «+35%» на папері). Тепер ранній вихід перший скан НЕ
        # зараховує: історію мовчки запише перший справжній прохід із подіями.
        if not events:
            self._first_scan_done.pop(symbol, None)
            return
        # 🟪 Тумблер CHoCH/CHoCH+BOS: якщо вимкнено — CHoCH-алерти НЕ спрацьовують
        # (працює лише вибраний тип, напр. Volumized OB Alerts). VOB-алерти йдуть
        # окремим шляхом у _scan і від цього тумблера не залежать.
        # ⚠️ Вимкнений тумблер теж НЕ зараховує перший скан — інакше його
        # УВІМКНЕННЯ вивалювало б усю історію структури як «свіжі» сигнали.
        if not self._settings.get('choch_alerts_enabled', True):
            self._first_scan_done.pop(symbol, None)
            return
        
        # === Stable event identifier ===
        # IMPORTANT: We use ONLY (from_t, dir) — NOT tag.
        # Reason: when the algorithm re-runs over a growing klines array,
        # the SAME pivot point may be re-classified between CHoCH and BOS
        # depending on what came before in the new window. If we included
        # tag in the key, the same logical event would appear "new" again
        # and trigger duplicate alerts (this caused the false NEOUSDT BOS
        # confirmation that wasn't visible on chart).
        def ev_id(e):
            return f"{e.get('from_t')}:{e.get('dir')}"
        
        # Crossover bar time (ms) — when the structure event actually fired.
        # This is the right notion of "how recent" an event is (from_t is the
        # OLD pivot being broken; to_t is when close crossed it).
        def ev_to_t(e):
            t = e.get('to_t', 0) or 0
            return int(t)
        
        seen = self._seen_events.setdefault(symbol, set())
        is_first_scan = not self._first_scan_done.get(symbol, False)
        
        # Candidate NEW events (their stable IDs aren't in `seen`). NOTE: due to
        # the 200-id cap below, this list can also contain RE-SURFACED old events
        # whose ids were evicted — the high-water-mark guard further down filters
        # those out before anything fires.
        candidate_new = []
        for ev in events:
            eid = ev_id(ev)
            if eid not in seen:
                candidate_new.append((eid, ev))
                seen.add(eid)
        
        # Bound seen set to avoid unbounded growth
        if len(seen) > 200:
            recent_ids = {ev_id(e) for e in events[-200:]}
            self._seen_events[symbol] = recent_ids
        
        if is_first_scan:
            # First scan: record existing events (NO alerts on history). Set the
            # high-water mark to the newest event so future scans never re-fire
            # any of this history (even after seen-set eviction).
            self._event_hwm[symbol] = max((ev_to_t(e) for e in events), default=0)
            self._first_scan_done[symbol] = True
            # SEED pending from the last CHoCH so a FRESH BOS after a (frequent)
            # restart can still confirm CHoCH+BOS — but ONLY if that CHoCH is the
            # MOST RECENT structure (NO BOS after it yet), i.e. a reversal awaiting
            # its FIRST BOS. If a BOS already followed the CHoCH, the confirmation
            # already happened → do NOT seed (else a late CONTINUATION BOS — the
            # 3rd/5th — would wrongly «confirm» the old top CHoCH). Fire = only the
            # FIRST BOS after a CHoCH, never subsequent ones. hwm-guard still blocks
            # any historical BOS from firing.
            _seeded = False
            _mode0 = self._settings.get('alert_mode', DEFAULT_ALERT_MODE)
            if _mode0 in ('choch_bos', 'choch_or_bos'):
                _last_choch = None
                _last_bos_t = 0
                for _e in events:
                    _tg = _e.get('tag'); _tt = _e.get('to_t', 0) or 0
                    if _tg == 'CHoCH':
                        if _last_choch is None or _tt > (_last_choch.get('to_t', 0) or 0):
                            _last_choch = _e
                    elif _tg == 'BOS' and _tt > _last_bos_t:
                        _last_bos_t = _tt
                if _last_choch and (_last_choch.get('to_t', 0) or 0) > _last_bos_t:
                    # CHoCH is the newest structure → awaiting its first BOS.
                    self._pending_choch[symbol] = {
                        'from_t': _last_choch.get('from_t'), 'to_t': _last_choch.get('to_t'),
                        'level': _last_choch.get('level'), 'dir': _last_choch.get('dir'),
                        'choch_event': _last_choch,
                    }
                    _seeded = True
            print(f"[SMC] {symbol}: first scan recorded {len(events)} historical events "
                  f"(no alerts; {'seeded pending CHoCH (awaiting 1st BOS)' if _seeded else 'no pending — CHoCH already confirmed / none'})")
            return
        
        # === High-water-mark guard (root fix for re-surfaced old events) ===
        # Keep only candidates whose crossover bar is strictly newer than the
        # newest bar we've already processed. A re-surfaced old event (evicted
        # from `seen` by the 200-cap) has an old to_t <= hwm and is dropped here
        # — it stays recorded in `seen` but never reaches the firing pipeline.
        # This makes correctness independent of the recency setting: even with
        # recency OFF, stale structure from days/weeks ago can no longer fire.
        hwm = self._event_hwm.get(symbol, 0)
        dropped_stale = 0
        new_events = []
        for eid, ev in candidate_new:
            if ev_to_t(ev) > hwm:
                new_events.append((eid, ev))
            else:
                dropped_stale += 1
        if dropped_stale:
            print(f"[SMC] {symbol}: dropped {dropped_stale} re-surfaced stale "
                  f"event(s) below high-water mark (seen-set eviction guard)")
        # Advance the mark to the newest event we're about to process.
        if new_events:
            self._event_hwm[symbol] = max(
                hwm, max(ev_to_t(ev) for _, ev in new_events))
        
        if not new_events:
            return  # nothing changed since last scan
        
        # === Recency guard ===
        # We have two different needs:
        #   - For DIRECT alerts (mode='choch' on CHoCH, or BOS confirming pending
        #     CHoCH in mode='choch_bos'): the event must be FRESH so we don't
        #     alert on something that happened hours ago.
        #   - For SEEDING pending state in choch_bos mode: a CHoCH that creates
        #     the "anchor" for a future BOS confirmation should NOT be filtered
        #     by age — it's just preparation, no alert is sent. BOS may arrive
        #     much later (sometimes hours), and as long as the BOS itself is
        #     fresh when it confirms, that's a valid setup.
        #
        # So: always seed pending_choch for CHoCH events in choch_bos mode.
        # Apply recency only when actually firing alerts.
        # Recency window — configurable. 0 = OFF (no age restriction): every
        # new structure event is treated as "recent" and can fire. Otherwise
        # the event's bar must be no older than recency_minutes.
        recency_min = int(self._settings.get('recency_minutes', DEFAULT_RECENCY_MINUTES))
        recency_off = recency_min <= 0
        recent_threshold_secs = recency_min * 60
        now_ms = int(time.time() * 1000)
        
        mode = self._settings.get('alert_mode', DEFAULT_ALERT_MODE)

        # 🔇 ОДИН АЛЕРТ НА НАПРЯМОК ЗА ОДИН ПРОХІД (кейс 10.09 — не зламати!).
        # `new_events` може прийти ПАЧКОЮ (десятки подій за один виклик), а при
        # `Свіжість сигналу: без ліміту` вікно віку нічого не відсіює — тож
        # старий ЛАНЦЮГ CHoCH фаєрив УСІ свої ланки поспіль. На проді: BCHUSDT
        # 40 «сигналів» за 0.8с з інтервалом 0.02с — це ОДИН прохід циклу, а не
        # 40 циклів. Тепер алерт дозволено лише НАЙНОВІШІЙ події кожного
        # напрямку: історія лишається в `seen`/hwm, але в лог і в торгівлю йде
        # РІВНО те, що зараз на графіку.
        # ⚠️ Обмежуємо САМЕ АЛЕРТ, а не весь цикл: `_pending_choch`, хук
        # `on_bos_event` і `queue2_on_choch` мусять бачити КОЖНУ подію —
        # інакше зламалась би логіка CHoCH+BOS і виходи TM.
        _alertable = self._alertable_ids(new_events)

        for _, ev in new_events:
            tag = ev.get('tag')
            to_t = ev.get('to_t', 0) or 0
            # to_t is in ms (kline open time)
            to_age_secs = (now_ms - to_t) / 1000 if to_t > 1e10 else (now_ms / 1000 - to_t)
            
            is_recent = recency_off or (to_age_secs <= recent_threshold_secs)
            
            # === Forward BOS events to Trade Manager (always, before mode logic) ===
            # TM uses these to:
            #   1) Update Health Score evaluator state (BOS counts) — ALWAYS,
            #      regardless of TM enabled / shadow mode.
            #   2) Trigger BOS-N partial closes — only when a real position
            #      exists and TM is enabled. The on_bos_event method itself
            #      enforces those preconditions; we don't gate at the
            #      scanner level so shadow positions can also receive
            #      counter updates for evaluator/UI consistency.
            # NOTE: We removed the prior `tm.is_enabled()` gate that lived
            # here. It blocked all BOS routing in test_mode (TM disabled
            # but shadow positions active) which prevented evaluator stats
            # and any future shadow-side partial logic from ever firing.
            if tag == 'BOS' and is_recent:
                try:
                    from detection.trade_manager import get_trade_manager
                    tm = get_trade_manager()
                    if tm:
                        tm.on_bos_event(symbol=symbol, direction=ev['dir'],
                                          level=ev['level'], bar_t=to_t)
                except Exception as e:
                    print(f"[SMC] TM BOS hook error: {e}")
            
            # === Forward fresh CHoCH events to TM (regardless of TM enabled) ===
            # TM uses these for: Reverse SMC exit, Forecast 1H Confluence exit.
            # Both rules can run in shadow mode (TM disabled but test_mode on)
            # to send Telegram-only signals without opening real positions.
            if tag == 'CHoCH' and is_recent:
                try:
                    from detection.trade_manager import get_trade_manager
                    tm = get_trade_manager()
                    if tm:
                        tm.on_choch_event(symbol=symbol, direction=ev['dir'],
                                           level=ev['level'], bar_t=to_t)
                except Exception as e:
                    print(f"[SMC] TM CHoCH hook error: {e}")
                # Let Fuel Filter drop a Queue-2 coin on an OPPOSITE chart CHoCH
                # (tracks the chart directly, independent of the signal pipeline).
                try:
                    from detection.fuel_filter import get_fuel_filter
                    ff = get_fuel_filter()
                    if ff:
                        ff.queue2_on_choch(symbol, ev['dir'])
                except Exception as e:
                    print(f"[SMC] FF Q2 CHoCH hook error: {e}")

            if mode == 'choch':
                # CHoCH-only mode — alerts must be on FRESH CHoCH
                if tag == 'CHoCH' and is_recent and ev_id(ev) in _alertable:
                    if not self._htf_allows(symbol, ev['dir']):
                        print(f"[SMC] {symbol} CHoCH {ev['dir']} blocked by HTF filter")
                        self._log_signal_block(symbol, ev['dir'], 'CHoCH заблоковано HTF-фільтром (проти старшого тренду)')
                    elif not self._dedup_allows(symbol, ev['dir']):
                        _r = self._dedup_reason(symbol, ev['dir'])
                        print(f"[SMC] {symbol} CHoCH {ev['dir']} blocked: {_r}")
                        self._log_signal_block(symbol, ev['dir'], f'CHoCH заблоковано: {_r}')
                    else:
                        self._send_alert(symbol, ev, mode='choch')
            
            elif mode == 'choch_or_bos':
                # "Either" mode (2026-06-14): fire if EITHER condition holds —
                #   (a) a fresh CHoCH (the 'choch' rule), OR
                #   (b) that CHoCH later confirmed by a BOS (the 'choch_bos'
                #       rule).
                # This is the UNION of the two existing modes, NOT a
                # standalone-BOS trigger: a BOS with no prior CHoCH never
                # alerts here. In practice (a) already fires on the CHoCH;
                # (b) adds a second alert when the same move is confirmed.
                if tag == 'CHoCH':
                    # (a) alert on the fresh CHoCH itself
                    if is_recent and ev_id(ev) in _alertable:
                        if not self._htf_allows(symbol, ev['dir']):
                            print(f"[SMC] {symbol} CHoCH {ev['dir']} blocked by HTF filter")
                            self._log_signal_block(symbol, ev['dir'], 'CHoCH заблоковано HTF-фільтром (проти старшого тренду)')
                        elif not self._dedup_allows(symbol, ev['dir']):
                            _r = self._dedup_reason(symbol, ev['dir'])
                            print(f"[SMC] {symbol} CHoCH {ev['dir']} blocked: {_r}")
                            self._log_signal_block(symbol, ev['dir'], f'CHoCH заблоковано: {_r}')
                        else:
                            self._send_alert(symbol, ev, mode='choch')
                    # ...and seed pending so a later BOS can confirm (b)
                    prev = self._pending_choch.get(symbol)
                    if not (prev and prev.get('to_t', 0) > to_t):
                        self._pending_choch[symbol] = {
                            'from_t': ev['from_t'], 'to_t': ev['to_t'],
                            'level': ev['level'], 'dir': ev['dir'],
                            'choch_event': ev,
                        }
                elif tag == 'BOS' and is_recent:
                    # (b) only fires when it confirms a pending CHoCH —
                    # never on its own.
                    pending = self._pending_choch.get(symbol)
                    if pending and pending['dir'] == ev['dir']:
                        # 🔇 лише НАЙНОВІША подія напрямку (див. _alertable_ids)
                        if ev.get('to_t', 0) > pending.get('to_t', 0) and ev_id(ev) in _alertable:
                            if not self._htf_allows(symbol, ev['dir']):
                                print(f"[SMC] {symbol} CHoCH+BOS {ev['dir']} blocked by HTF filter")
                                self._log_signal_block(symbol, ev['dir'], 'CHoCH+BOS заблоковано HTF-фільтром (проти старшого тренду)')
                            elif not self._dedup_allows(symbol, ev['dir']):
                                _r = self._dedup_reason(symbol, ev['dir'])
                                print(f"[SMC] {symbol} CHoCH+BOS {ev['dir']} blocked: {_r}")
                                self._log_signal_block(symbol, ev['dir'], f'CHoCH+BOS заблоковано: {_r}')
                                self._pending_choch.pop(symbol, None)
                            else:
                                self._send_alert(symbol, ev, mode='choch_bos',
                                                  choch_event=pending['choch_event'])
                                self._pending_choch.pop(symbol, None)
                    elif pending and pending['dir'] != ev['dir']:
                        self._pending_choch.pop(symbol, None)

            elif mode == 'choch_bos':
                if tag == 'CHoCH':
                    # Always seed pending — even if old. The BOS confirmation
                    # will check freshness on its own when it arrives.
                    # An opposite-direction CHoCH naturally overwrites the
                    # previous pending state (last-CHoCH wins).
                    prev = self._pending_choch.get(symbol)
                    if prev and prev.get('to_t', 0) > to_t:
                        # An older event arriving out of order — keep newer pending
                        pass
                    else:
                        self._pending_choch[symbol] = {
                            'from_t': ev['from_t'],
                            'to_t': ev['to_t'],
                            'level': ev['level'],
                            'dir': ev['dir'],
                            'choch_event': ev,
                        }
                elif tag == 'BOS' and is_recent:
                    # BOS must be fresh to fire alert (confirms recent breakout)
                    pending = self._pending_choch.get(symbol)
                    if pending and pending['dir'] == ev['dir']:
                        # Additional safety: BOS must be AFTER the CHoCH chronologically
                        # 🔇 + лише НАЙНОВІША подія напрямку за прохід (кейс 29.09:
                        # без цього кожен історичний BOS підтверджував свій CHoCH
                        # і давав окремий сигнал — гейт стояв лише в режимі 'choch').
                        if ev.get('to_t', 0) > pending.get('to_t', 0) and ev_id(ev) in _alertable:
                            if not self._htf_allows(symbol, ev['dir']):
                                print(f"[SMC] {symbol} CHoCH+BOS {ev['dir']} blocked by HTF filter")
                                self._log_signal_block(symbol, ev['dir'], 'CHoCH+BOS заблоковано HTF-фільтром (проти старшого тренду)')
                                # Don't pop pending — let next BOS in same direction try again
                            elif not self._dedup_allows(symbol, ev['dir']):
                                _r = self._dedup_reason(symbol, ev['dir'])
                                print(f"[SMC] {symbol} CHoCH+BOS {ev['dir']} blocked: {_r}")
                                self._log_signal_block(symbol, ev['dir'], f'CHoCH+BOS заблоковано: {_r}')
                                self._pending_choch.pop(symbol, None)
                            else:
                                self._send_alert(symbol, ev, mode='choch_bos',
                                                  choch_event=pending['choch_event'])
                                self._pending_choch.pop(symbol, None)
                    elif pending and pending['dir'] != ev['dir']:
                        # Opposite-direction BOS invalidates pending CHoCH
                        self._pending_choch.pop(symbol, None)
    
    def _log_signal_block(self, symbol: str, event_dir: str, reason: str):
        """Write a BLOCKED-signal record to the 🧾 activity log so a signal a
        gate suppresses is never lost without a trace (dedup/HTF/Volumized). This
        is why «bot loses signals» — they were silently blocked; now they show."""
        try:
            from detection.activity_log import log_activity
            side = 'LONG' if event_dir == 'bull' else 'SHORT'
            log_activity(symbol, 'blocked', reason, side=side, source='scanner')
        except Exception:
            pass

    def _dedup_reason(self, symbol: str, event_dir: str) -> str:
        """Human reason for WHY dedup blocked — Volumized-against vs 1-per-trend."""
        side_label = 'LONG' if event_dir == 'bull' else 'SHORT'
        vt = (self._volumized_trend_cache.get(symbol, {}) or {}).get('trend')
        if (self._settings.get('use_volumized_ob', True)
                and vt in ('LONG', 'SHORT') and vt != side_label):
            return f'проти Volumized-тренду (Vol={vt}, сигнал={side_label})'
        return 'дедуплікація (1/тренд): цей напрямок уже спрацював'

    def _dedup_allows(self, symbol: str, event_dir: str) -> bool:
        """Check if signal deduplication permits an alert in this direction.
        
        Two-layer gate:
        
        Layer 1 — Volumized direction filter (when use_volumized_ob is True
        AND Vol direction is determined for this symbol). Blocks signals
        that go AGAINST current Vol trend. This is what makes the dedup
        pip in the UI consistent with the Vol pip — there is no possible
        state where Vol says SHORT and dedup is locked LONG, because no
        LONG signal could have fired against a SHORT Vol direction in
        the first place. The exception is when Vol is None (warmup or
        rejected by ATR) — we let signals through since direction is
        undetermined.
        
        Layer 2 — Pine `proDeduplicateInput` behavior (when
        deduplicate_signals is True). Blocks signals matching the last
        fired direction. Скид _last_signal_dir відбувається на фліпі
        1H OB (МАСТЕР-напрямок, у _update_smc_ob), тож новий протилежний
        сигнал дозволяється лише коли перевернувся 1H OB.
        
        Returns False (blocked) if EITHER layer rejects. Returns True
        (allowed) if both layers pass or if both are disabled.
        """
        side_label = 'LONG' if event_dir == 'bull' else 'SHORT'
        
        # === Layer 1: Vol direction filter ===
        # Block signals that contradict the current Volumized trend.
        # Without this, a LONG signal could fire while Vol says SHORT,
        # locking dedup against the actual trend direction.
        if self._settings.get('use_volumized_ob', True):
            vol_trend = (self._volumized_trend_cache.get(symbol, {})
                         .get('trend'))
            if vol_trend in ('LONG', 'SHORT') and vol_trend != side_label:
                # Vol says one direction, signal says the other → block.
                # Don't touch _last_signal_dir; we never fired.
                return False
        
        # === Layer 2: Pine `proDeduplicateInput` ===
        if not self._settings.get('deduplicate_signals', True):
            return True
        # 🔁 Re-fire on fresh structure: allow a NEW same-direction CHoCH+BOS to
        # fire again (continuation). seen-set + high-water-mark already prevent
        # the SAME bar from re-firing, so this doesn't cause per-scan spam.
        if self._settings.get('smc_refire_same_dir', False):
            return True
        last_side = self._last_signal_dir.get(symbol)
        if last_side is None:
            return True  # first signal ever (or after Vol-flip reset)
        return last_side != side_label
    
    def _htf_allows(self, symbol: str, event_dir: str) -> bool:
        """Check if HTF bias permits an alert in the given direction.
        
        Returns True if filter is OFF, or if direction matches HTF bias.
        Returns False only when filter is ON and direction is opposite.
        Neutral HTF bias is treated as "allow" so symbols with insufficient
        data don't get blocked permanently.
        """
        htf = self.get_htf_settings()
        if not htf['enabled']:
            return True
        
        bias = self._htf_cache.get(symbol, {}).get('bias', 'neutral')
        if bias == 'neutral':
            return True  # don't block when HTF data is unavailable
        
        # event_dir = 'bull' | 'bear'; bias = 'bull' | 'bear'
        return bias == event_dir
    
    def _signal_allowed(self, symbol: str, side_label: str, at_intake: bool = False,
                        skip_liq: bool = False, origin: str = ''):
        """SPILNI VOROTA для БУДЬ-ЯКОГО входу сигналу (CHoCH/BOS ТА Volumized OB).

        Оцінює УСІ увімкнені фільтри (кожен — НЕЗАЛЕЖНИЙ, зі своїм тумблером) і
        повертає **(allowed, reason, detail)**:
          • allowed — чи пропустити сигнал;
          • reason  — укр. причина ПЕРШОГО блокувальника (для rejected);
          • detail  — розклад ЗНАЧЕНЬ КОЖНОГО увімкненого фільтра (для 🧾 логу),
            щоб було ВИДНО, що кожен фільтр реально відпрацював (✓/✗ + числа).

        at_intake=True (момент появи сигналу): Forecast-фільтри працюють м'яко
        (блок лише на явну протилежність; nodata → чекаємо в черзі); строга
        перевірка — при ВІДКРИТТІ з черги (`_open` re-gate). at_intake=False —
        строго (потрібен match + сила).

        Фільтри: OB (`ob_filter_enabled`) · PD (`use_pd_zone_filter`) · Forecast
        напрямок (1H/4H+AND/OR) · Forecast Мін.сила (`forecast_strength_filter_
        enabled`) · POC (`poc_filter_enabled`) · Decision · 💧 Ліквідність.

        ⚠️ ПОРЯДОК НЕ ДОВІЛЬНИЙ: **💧 Ліквідність стоїть ОСТАННЬОЮ і рахується
        ЛИШЕ якщо решта вже пропустила**. Це єдиний фільтр, що ходить у
        ЗОВНІШНЮ біржу (2-3 HTTP на монету); решта читає власну БД/кеші, тому
        вони рахуються завжди — розклад має показувати всі увімкнені фільтри.
        Додаючи новий фільтр із мережевим запитом, ставити його ТУДИ Ж.

        🚦 **ПЕРШИМИ стоять ГОЛОВНІ КНОПКИ напрямку** (Trade Direction). Вони
        НЕ фільтр — вони головний вимикач: вимкнений бік не породжує сигналів
        узагалі, обидва вимкнені = бот не приймає нічого. Тому вони йдуть ДО
        всіх фільтрів і не залежать від жодного тумблера."""
        parts = []
        allowed = True
        reason = ''
        _m = lambda ok: '✓' if ok else '✗'

        # 🚦 ГОЛОВНІ КНОПКИ НАПРЯМКУ — найперші, поза всіма тумблерами.
        # Раніше сканер про них не знав ВЗАГАЛІ (жодної згадки ключів у файлі),
        # тож сигнал вимкненого напрямку спокійно йшов у `on_signal` → чергу.
        # Сегмент у розкладі з'являється, лише коли хоч одна кнопка вимкнена
        # (при обох увімкнених вимикач нічого не робить — не шумимо).
        _dg = _dg_mod()
        _dg_s = _dg.live_settings()
        if _dg_s is not None:
            _dg_chip = _dg.chip(_dg_s, side_label)
            if _dg_chip:
                parts.append(_dg_chip)
            if not _dg.allows(_dg_s, side_label):
                # Далі не рахуємо НІЧОГО: решта фільтрів ходить у БД/кеші, а на
                # вимкненому напрямку їхній результат нікому не потрібен.
                return (False, _dg.reason(_dg_s, side_label), ' · '.join(parts))

        # 🧮 ЗАГАЛЬНІ VSV-ВОРОТА (вимога 09.10): «Через VSV-Trend» і «Через
        # VSV-МОНІТОР» (+ «за банером …») — для ВСІХ сигналів однаково, усі
        # деф. ВИМК. Сигнал лише по монеті з вкладки ТОГО Ж напрямку «Списку
        # монет» блоку. Одразу після головних кнопок — напрямкова умова, що
        # читає лише памʼять двигуна, тож після відмови решту не рахуємо.
        # Вимкнений блок → умова не діє (fail-open).
        _need_s = bool(self._settings.get('mm_gate_strength', False))
        for _book, _need_b, _need_c in mm_gates_plan(self._settings):
            _app, _mok, _mchip, _mwhy = mm_gate_decide(
                _mm_gate_view(symbol, _book), side_label, _need_b, _book,
                _need_s and _need_c, _need_c)
            if _app:
                parts.append(_mchip)
                if not _mok:
                    return (False, _mwhy, ' · '.join(parts))

        # 💧 ЧЕРЕЗ СКАНЕР ЛІКВІДНОСТІ (вимога 01.10): ОКРЕМА перевірка зі своїм
        # тумблером. Читає лише памʼять рушія (таблицю), тож стоїть поряд із
        # VSV-воротами, до решти фільтрів.
        if self._settings.get('liq_gate_enabled', False):
            _lon, _lrow = _liq_gate_row(symbol)
            _lapp, _lok, _lchip, _lwhy = liq_gate_decide(_lon, _lrow, side_label)
            if _lapp:
                parts.append(_lchip)
                if not _lok:
                    return (False, _lwhy, ' · '.join(parts))

        # 🌀 ЧЕРЕЗ ПРУЖИНУ (вимога 29.10): окремі ворота зі своїм тумблером.
        # Читають лише памʼять (`_spring`), тож стоять до решти фільтрів:
        # сигнал по монеті без потенціалу далі не рахується зовсім.
        _sg = getattr(self, '_spring_gate', None)
        if (_sg and self._settings.get('spring_enabled', True)
                and self._settings.get('spring_gate_enabled', True)):
            _sapp, _sok, _schip, _swhy = _sg(symbol, side_label)
            if _sapp:
                parts.append(_schip)
                if not _sok:
                    return (False, _swhy, ' · '.join(parts))
        # 🔋 ПРУЖИНА · ЗАРЯД ≥ N (вимога 07.11) — окремі ворота, той самий вузол.
        _cg = getattr(self, '_spring_charge_gate', None)
        if (_cg and self._settings.get('spring_enabled', True)
                and self._settings.get('spring_charge_gate_enabled', False)):
            _capp, _cok, _cchip, _cwhy = _cg(symbol, side_label)
            if _capp:
                parts.append(_cchip)
                if not _cok:
                    return (False, _cwhy, ' · '.join(parts))
        # 🌀/🔭 ЧЕРЕЗ ПРУЖИНУ-WL / ПРУЖИНУ-СКАН (вимога 10.11) — як «🔔 Через
        # VSV-SBR»: вкладка монети + (за бажанням) банер. Лише памʼять.
        _bg = getattr(self, '_spring_book_gates', None)
        if _bg:
            for _bapp, _bok, _bchip, _bwhy in _bg(symbol, side_label):
                if _bapp:
                    parts.append(_bchip)
                    if not _bok:
                        return (False, _bwhy, ' · '.join(parts))

        # OB
        if self._settings.get('ob_filter_enabled', False):
            ok = self._ob_filter_allows(symbol, side_label)
            _choch_only = bool(self._settings.get('ob_filter_choch_only', True))
            # Стан блоку в розкладі: «BEARISH/BOS» одразу пояснює відмову,
            # коли увімкнено «лише з CHoCH» (інакше було б голе ✗).
            _info = self._ob_state_info(symbol)
            _st = _info.get('label', '?')
            _obtf = str(self._settings.get('ob_filter_timeframe', '1h')).upper()
            parts.append(f"OB({self._settings.get('ob_filter_timeframe', '1h')}"
                         f"{' лише CHoCH' if _choch_only else ''}"
                         f" {_st}):{_m(ok)}")
            if not ok and allowed:
                # Причину розрізняємо: «немає блоку», «не той напрямок» і
                # «не той тип події» — це ТРИ РІЗНІ відмови, зливати не можна.
                #
                # ⚠️ **ПРИЧИНА МУСИТЬ НАЗВАТИ САМ БЛОК** (питання користувача
                # 10.09: «що це за напрямок? що це за OB? їх немає на
                # графіку»). Раніше стояло голе «Order Block проти напрямку» —
                # ні боку сигналу, ні боку блоку, ні свічки, ні цін. Знайти
                # той блок очима було НЕМОЖЛИВО, і рядок читався як вигадка.
                _want = 'BULLISH' if side_label == 'LONG' else 'BEARISH'
                _bias = _info.get('bias')
                _where = _info.get('where') or ''
                _tail = f' · {_where}' if _where else ''
                if not _bias:
                    _why = (f'OB-фільтр заблокував: на {_obtf} {_st} '
                            f'(сигнал {side_label})')
                elif _bias != _want:
                    _why = (f'OB-фільтр заблокував: {_obtf}-блок {_bias} ПРОТИ '
                            f'сигналу {side_label} (потрібен {_want}){_tail}')
                else:
                    _why = (f'OB-фільтр заблокував: {_obtf}-блок {_bias} '
                            f'створено BOS — продовження, а не CHoCH{_tail}')
                allowed, reason = False, _why

        # PD (сам гейтить свій тумблер; у розклад додаємо лише коли увімкнено)
        if self._settings.get('use_pd_zone_filter', True):
            ok = self._pd_zone_filter_allows(symbol, side_label)
            _pct = self.get_pd_pct(symbol)
            _ps = f"{_pct:.0f}%" if isinstance(_pct, (int, float)) else '—'
            parts.append(f"PD({_ps}):{_m(ok)}")
            if not ok and allowed:
                allowed, reason = False, 'PD-зона заблокувала (вхід проти Premium/Discount)'

        # Forecast — напрямок
        if (self._settings.get('forecast_1h_filter_enabled', False)
                or self._settings.get('forecast_4h_filter_enabled', False)):
            ok = self._forecast_filter_allows(symbol, side_label, at_intake=at_intake)
            _f1, _f4 = self._forecast_pair(symbol)
            _mode = str(self._settings.get('forecast_combine_mode', 'AND')).upper()
            parts.append(f"Прогноз[{_mode}] 1H:{_f1} 4H:{_f4}:{_m(ok)}")
            if not ok and allowed:
                allowed, reason = False, 'Forecast-фільтр заблокував (прогноз 1H/4H проти напрямку)'

        # Forecast — Мін. сила (окремий незалежний)
        if self._settings.get('forecast_strength_filter_enabled', False):
            ok = self._forecast_strength_allows(symbol, side_label, at_intake=at_intake)
            _th = str(self._settings.get('forecast_min_strength', 'strong'))
            parts.append(f"Мін.сила({_th}):{_m(ok)}")
            if not ok and allowed:
                allowed, reason = False, 'Мін. сила прогнозу: немає достатньо сильного прогнозу в бік сигналу'

        # POC — «краще LONG/SHORT» (незалежний)
        if self._settings.get('poc_filter_enabled', False):
            ok = self._poc_filter_allows(symbol, side_label)
            parts.append(f"POC:{_m(ok)}")
            if not ok and allowed:
                allowed, reason = False, 'POC-фільтр заблокував (сигнал проти «краще LONG/SHORT» за POC)'

        # Decision-вердикт — осн. напрямок (незалежний)
        if self._settings.get('decision_filter_enabled', False):
            ok, _dh = self._decision_gate(symbol, side_label, at_intake=at_intake)
            parts.append(f"Decision({_dh}):{_m(ok)}")
            if not ok and allowed:
                allowed, reason = False, 'Decision-вердикт: основний напрямок не збігається з сигналом'

        # ═══ 💧 ЛІКВІДНІСТЬ — ОСТАННЬОЮ І ЛИШЕ ЯКЩО РЕШТА ПРОПУСТИЛА ═══
        # ⚠️ Вимога користувача: «щоб не навантажувати біржу лишніми
        # зверненнями». Це ЄДИНИЙ фільтр ланцюга, що ходить у ЗОВНІШНЮ біржу
        # (2-3 HTTP на монету) — решта читає власну БД або кеші, тому вони
        # рахуються завжди (розклад мусить показувати ВСІ увімкнені фільтри).
        # Тут інакше: якщо сигнал уже зарізаний, питати біржу немає сенсу —
        # відповідь однаково нічого не змінить.
        # ⚠️ Мало ПЕРЕСУНУТИ блок у кінець — треба ще й пропускати виклик:
        # раніше кожен фільтр рахувався незалежно від `allowed`, тож саме
        # перевірка `if allowed` дає економію, а порядок лише робить її
        # можливою.
        if self._settings.get('liq_filter_enabled', False):
            _need = self._settings.get('liq_filter_min_pct', 75.0)
            _ex = str(self._settings.get('liq_filter_exchange', 'binance')).upper()
            if skip_liq:
                # ⚠️ Черга-4 фільтр ліквідності НЕ перевіряє (рішення
                # користувача — не смикати біржу на кожному тіку двигуна).
                # Монета вже пройшла його НА ІНТЕЙКУ, коли ставала в чергу.
                parts.append(f"Ліквідність[{_ex}≥{_need}%]:⏭ Черга-4 не "
                             f"перевіряє (пройдено на інтейку)")
            elif not allowed:
                # Чесно кажемо, що фільтр УВІМКНЕНИЙ, але не виконувався —
                # інакше в лозі виглядало б, ніби він мовчки пропустив.
                parts.append(f"Ліквідність[{_ex}≥{_need}%]:⏭ не перевірялась "
                             f"(сигнал уже зарізано раніше)")
            else:
                ok = self._liq_filter_allows(symbol, side_label)
                _ls = self._liq_state_label(symbol, side_label)
                parts.append(f"Ліквідність[{_ex}≥{_need}%]({_ls}):{_m(ok)}")
                if not ok:
                    allowed, reason = False, (
                        f'Ліквідність за напрямком нижча за поріг '
                        f'({_ls} < {_need}%)')

        detail = ' · '.join(parts) if parts else 'фільтри вимкнені'
        return allowed, reason, detail

    # ── 💧 ФІЛЬТР ЛІКВІДНОСТІ ЗА НАПРЯМКОМ ──────────────────────────────────
    LIQ_SIDE_KEY = {'LONG': 'above_pct', 'SHORT': 'below_pct'}
    # 🔁 Куди падати, коли обрана біржа не дала даних по монеті. Саме BYBIT:
    # це біржа, на якій бот ТОРГУЄ, отже кожна монета watchlist там є.
    LIQ_FALLBACK_EXCHANGE = 'bybit'

    def _liq_snapshot(self, symbol: str) -> Dict:
        """Зріз драбини ліквідності по монеті (з кешем).

        ⚠️ Рахує ТА САМА `liq_scan.scan_one`, що живить сторінку 📡 Tickr —
        щоб «68% вниз» у фільтрі й на сторінці означало ОДНЕ І ТЕ САМЕ число.
        Дублювати розрахунок тут не можна: розійдуться (урок PD-зони).

        Повертає `{ok, above_pct, below_pct, price, reason}`; `ok=False` —
        дані НЕ отримані (біржа не відповіла / немає OI / немає рівнів)."""
        s = self._settings
        ex = str(s.get('liq_filter_exchange', 'binance')).lower()
        try:
            bars = int(s.get('liq_filter_bars', 336) or 336)
        except (TypeError, ValueError):
            bars = 336
        try:
            ttl = float(s.get('liq_filter_ttl_sec', 300) or 300)
        except (TypeError, ValueError):
            ttl = 300.0

        key = (symbol.upper(), ex, bars)
        now = time.time()
        hit = self._liq_filter_cache.get(key)
        if hit and (now - hit[0]) < ttl:
            return hit[1]

        # 🔁 ФОЛБЕК НА BYBIT (кейс MNTUSDT — не зламати!).
        # На проді: `Ліквідність[BINANCE≥70%](немає даних: MNTUSDT не знайдено
        # на binance)` — монета просто НЕ ЛІСТОВАНА на Binance Futures, тож
        # фільтр проходив «порожняком» (fail-open), а магніт не рахувався.
        # ⚠️ Bybit — БІРЖА, НА ЯКІЙ БОТ ТОРГУЄ, отже КОЖНА монета з watchlist
        # там є ЗА ВИЗНАЧЕННЯМ. Тому будь-яка невдача обраної біржі (немає
        # монети / немає OI / біржа лягла) → пробуємо Bybit і беремо його
        # числа. Фолбек НЕ мовчазний: `exchange` у зрізі — та біржа, що
        # РЕАЛЬНО дала дані, і саме вона потрапляє в лог, у магніт і в бейдж.
        def _try(_ex):
            try:
                from detection import liq_scan
                # ⚠️ `rows=12`, а не 6: із цих сходинок Trade Manager обирає
                # магніт ЗА НАПРЯМКОМ угоди (`ladder.pick_magnet_ahead`), і
                # шести найбільших може не вистачити, щоб серед них узагалі
                # знайшлась хоч одна ПОПЕРЕДУ входу. Мережі це не коштує
                # НІЧОГО — драбина рахується з тих самих уже завантажених
                # рівнів, змінюється лише глибина зрізу.
                return liq_scan.scan_one(exchange=_ex, symbol=symbol,
                                         bars=bars, rows=12)
            except Exception as e:
                return {'ok': False, 'reason': f'збій розрахунку: {str(e)[:60]}'}

        r = _try(ex)
        used_ex, fell_back, first_reason = ex, False, (r.get('reason') or '')
        if not r.get('ok') and ex != self.LIQ_FALLBACK_EXCHANGE:
            fb = _try(self.LIQ_FALLBACK_EXCHANGE)
            if fb.get('ok'):
                r, used_ex, fell_back = fb, self.LIQ_FALLBACK_EXCHANGE, True
            else:
                # Обидві не дали — причину лишаємо ПЕРШУ (за обраною біржею),
                # але дописуємо, що фолбек теж пробували і теж не вийшло.
                r = dict(fb)
                r['reason'] = (f"{first_reason}; {self.LIQ_FALLBACK_EXCHANGE}: "
                               f"{fb.get('reason') or 'немає даних'}")
        snap = {
            'ok': bool(r.get('ok')),
            'above_pct': r.get('above_pct'),
            'below_pct': r.get('below_pct'),
            'price': r.get('price'),
            # 🧲 Сходинка-магніт СИРИМИ числами — з неї Trade Manager робить
            # ціль угоди / Manual TP-2. Формат для показу лишається окремо.
            'magnet_row': r.get('magnet_row'),
            'magnet_pct': r.get('magnet_pct'),
            # ⚠️ УСІ значущі сходинки, а не лише найбільша: ціль угоди мусить
            # бути ПОПЕРЕДУ входу, а найбільша сходинка драбини легко лежить
            # позаду (драбина симетрична навколо ціни). Без цього списку
            # вибрати магніт за напрямком просто НЕМА З ЧОГО.
            'rows': r.get('rows') or [],
            'reason': r.get('reason') or '',
            # ⚠️ `exchange` = хто РЕАЛЬНО дав числа (може бути фолбек);
            # `requested_exchange` — що обрано в налаштуваннях. Плутати не
            # можна: перше йде в підписи, друге — в UI-налаштування.
            'exchange': used_ex, 'requested_exchange': ex,
            'fallback': fell_back, 'bars': bars,
        }
        # Кешуємо і ВДАЧУ, і НЕВДАЧУ: коли біржа лежить (Binance регулярно
        # блокує IP дата-центрів), безкешна відмова означала б повторний
        # запит на КОЖЕН тік — тобто найбільший тиск саме тоді, коли гірше
        # за все. Стеля памʼяті — щоб словник не ріс безкінечно.
        if len(self._liq_filter_cache) > 500:
            self._liq_filter_cache.clear()
        self._liq_filter_cache[key] = (now, snap)
        # Побічно оновлюємо індикатор доступності біржі — «фільтр працює,
        # але дані не приходять» має бути ВИДНО, а не здогадуватись.
        self._liq_exchange_state = {
            'exchange': ex, 'ok': snap['ok'],
            'used_exchange': used_ex, 'fallback': fell_back,
            'reason': '' if snap['ok'] else snap['reason'],
            'checked_at': now, 'source': 'filter'}
        return snap

    def _liq_filter_allows(self, symbol: str, side: str) -> bool:
        """💧 Пропустити, якщо ліквідність У БІК УГОДИ ≥ `liq_filter_min_pct`.

        «У бік угоди» = частка маси, що ТЯГНЕ ціну туди, куди ми входимо:
        LONG → `above_pct`, SHORT → `below_pct` (та сама конвенція, що фарбує
        драбину: вище ціни зелений/вгору, нижче червоний/вниз).

        ⚠️ **FAIL-OPEN, коли даних немає.** Джерело — ЗОВНІШНЯ біржа, яка
        періодично блокує IP дата-центрів (Binance 418/451 — це вже задокумен-
        товано для банера настрою). Якби ми блокували на недоступності, одна
        відмова біржі тихо зупинила б ТОРГІВЛЮ цілком. Тому пропускаємо, але
        стан «біржа недоступна» видно і в UI-індикаторі, і в розкладі 🧾 логу.
        Це СВІДОМО інакше, ніж в OB-фільтрі: там дані наші власні (БД) і
        зʼявляться наступним тіком скану, тут — чужі й можуть не зʼявитись."""
        s = self._settings
        try:
            need = float(s.get('liq_filter_min_pct', 75.0) or 0)
        except (TypeError, ValueError):
            need = 75.0
        snap = self._liq_snapshot(symbol)
        if not snap.get('ok'):
            return True                      # fail-open, див. docstring
        val = snap.get(self.LIQ_SIDE_KEY.get(side, ''))
        if val is None:
            return True
        try:
            return float(val) >= need
        except (TypeError, ValueError):
            return True

    def _liq_state_label(self, symbol: str, side: str) -> str:
        """Стан для розкладу у 🧾 Лозі: «68.4% вниз» / «біржа недоступна».
        Голе «Ліквідність:✗» не пояснює НІЧОГО — має бути видно число."""
        snap = self._liq_snapshot(symbol)
        if not snap.get('ok'):
            return f"немає даних: {snap.get('reason') or 'біржа не відповіла'}"
        val = snap.get(self.LIQ_SIDE_KEY.get(side, ''))
        if val is None:
            return 'немає рівнів'
        arrow = 'вгору' if side == 'LONG' else 'вниз'
        # 🔁 Спрацював фолбек → кажемо це ПРЯМО в тому самому рядку. Інакше
        # в лозі стояв би поріг «BINANCE≥70%» біля числа, порахованого на
        # Bybit, і звірити його з біржею було б неможливо.
        if snap.get('fallback'):
            return (f"{val}% {arrow} · через "
                    f"{str(snap.get('exchange') or '').upper()} (фолбек)")
        return f"{val}% {arrow}"

    def check_liq_exchange(self, exchange: Optional[str] = None) -> Dict:
        """Разова ПЕРЕВІРКА ДОСТУПНОСТІ біржі для фільтра (для індикатора).

        Пробуємо найдешевше, що взагалі потрібно фільтру — відкритий інтерес
        по BTC (`_OI_ONE`). Це саме той виклик, який фільтр робить першим,
        тож зелений індикатор означає «фільтр реально працюватиме», а не
        «сайт біржі пінгується»."""
        ex = str(exchange or self._settings.get('liq_filter_exchange', 'binance')).lower()
        t0 = time.time()
        try:
            import requests
            from detection import liq_scan
            fn = liq_scan._OI_ONE.get(ex)
            if fn is None:
                out = {'ok': False, 'reason': f'біржа {ex} не підтримується'}
            else:
                px, oi = fn(requests.Session(), 'BTCUSDT')
                if px and px > 0 and oi and oi > 0:
                    out = {'ok': True, 'reason': ''}
                else:
                    out = {'ok': False,
                           'reason': 'біржа відповіла, але без відкритого інтересу'}
        except Exception as e:
            out = {'ok': False, 'reason': str(e)[:120]}
        # 🔁 Обрана біржа не відповіла — перевіряємо ФОЛБЕК, щоб індикатор
        # казав не просто «недоступна», а чи працюватиме фільтр узагалі.
        if not out.get('ok') and ex != self.LIQ_FALLBACK_EXCHANGE:
            try:
                import requests as _rq
                from detection import liq_scan as _ls
                _fn = _ls._OI_ONE.get(self.LIQ_FALLBACK_EXCHANGE)
                if _fn:
                    _px, _oi = _fn(_rq.Session(), 'BTCUSDT')
                    out['fallback_ok'] = bool(_px and _px > 0 and _oi and _oi > 0)
            except Exception:
                out['fallback_ok'] = False
            out['fallback'] = self.LIQ_FALLBACK_EXCHANGE
        out.update({'exchange': ex, 'checked_at': time.time(),
                    'took_ms': int((time.time() - t0) * 1000), 'source': 'probe'})
        self._liq_exchange_state = dict(out)
        return out

    def get_liq_magnet(self, symbol: str, side: str = None,
                       price_ref=None) -> Dict:
        """🧲 МАГНІТ драбини ліквідності по монеті — сирими числами.

        Публічний доступ для Trade Manager: із цієї сходинки він робить ціль
        угоди і Manual TP-2. Бере ТОЙ САМИЙ зріз (`_liq_snapshot`) із тим самим
        кешем і тими самими налаштуваннями біржі/історії, що й фільтр входу —
        щоб «магніт $78 000» у фільтрі, на 📡 Tickr і в TP-2 був ОДНИМ числом.

        ⚠️ ДВА РІЗНІ ПИТАННЯ — ДВІ РІЗНІ ВІДПОВІДІ (не плутати!):
          • **без `side`** → найбільша сходинка драбини ВЗАГАЛІ. Це відповідь
            на «куди тягне ціну», і саме її показує банер 💧.
          • **із `side` + `price_ref`** → найбільша сходинка ПОПЕРЕДУ входу в
            бік угоди (`ladder.pick_magnet_ahead`). Ціль за визначенням
            попереду, тож для TP-2 годиться лише вона.

        Навіщо розділення: драбина симетрична навколо ціни, і найтовща
        сходинка часто лежить ПОЗАДУ. Реальний кейс — маса зверху 66.2%
        (ліквідність підтримує LONG), а найбільша ОКРЕМА сходинка (14.2%)
        знизу: LONG лишався БЕЗ магнітного TP-2 саме в тому напрямку, який
        фільтр ліквідності щойно схвалив. Ті самі дані давали протилежні
        висновки у двох місцях.

        Повертає ще й `global_row` (магніт банера) і `directional` — щоб у
        лозі було видно, ЯКУ сходинку взято і чому вона не та, що в банері.

        ⚠️ Працює НЕЗАЛЕЖНО від `liq_filter_enabled`: фільтр вирішує, ЧИ пускати
        сигнал, а це — ЗВІДКИ брати ціль. Два різні питання.
        """
        snap = self._liq_snapshot(symbol)
        ok_snap = bool(snap.get('ok'))
        g_row = snap.get('magnet_row') if ok_snap else None
        sd = str(side or '').upper()

        row, directional, note = g_row, False, ''
        if ok_snap and sd in ('LONG', 'SHORT'):
            ref = price_ref if price_ref is not None else snap.get('price')
            try:
                from detection.liquidation_map import ladder as _lad
                row = _lad.pick_magnet_ahead(snap.get('rows') or [], ref, sd)
            except Exception:
                row = None
            directional = bool(row)
            if row and g_row and (row.get('price') != g_row.get('price')
                                  or row.get('price_hi') != g_row.get('price_hi')):
                note = (f"найбільший магніт драбини "
                        f"{g_row.get('pct')}% лежить ПОЗАДУ входу — взято "
                        f"найбільшу сходинку ПОПЕРЕДУ ({row.get('pct')}%)")

        if row and row.get('pct') is not None:
            pct = f"{row.get('pct')}%"
        else:
            pct = snap.get('magnet_pct')

        if not ok_snap:
            reason = snap.get('reason') or 'немає даних'
        elif row:
            reason = ''
        elif sd in ('LONG', 'SHORT'):
            reason = (f'жодної сходинки ліквідності ПОПЕРЕДУ входу в бік {sd}')
        else:
            reason = 'немає магніту'

        return {'ok': bool(ok_snap and row),
                'row': dict(row) if row else None,
                # 💧 УСІ сходинки драбини — для Manual TP-1 «щось із середини
                # шляху ціна → магніт» (вимога 09.09). Це ТОЙ САМИЙ зріз, що
                # вже порахований для магніту: мережі не коштує НІЧОГО, і
                # рівень TP-1 гарантовано з тієї самої драбини, що й TP-2
                # (інакше два рівні однієї угоди рахувались би з різних даних —
                # рівно та помилка, що з PD-зоною).
                'rows': [dict(r) for r in (snap.get('rows') or [])],
                'pct': pct,
                'directional': directional,
                'global_row': dict(g_row) if g_row else None,
                'global_pct': snap.get('magnet_pct'),
                'note': note,
                'price_now': snap.get('price'),
                'exchange': snap.get('exchange'), 'bars': snap.get('bars'),
                'reason': reason}

    def get_liq_exchange_state(self) -> Dict:
        """Останній відомий стан біржі (з проби АБО з роботи фільтра)."""
        return dict(self._liq_exchange_state or {})

    def _forecast_pair(self, symbol: str):
        """('1H SHORT 75%', '4H LONG 60%') — сирі значення прогнозу для 🧾 логу.
        '—' коли немає даних. Використовується у розкладі фільтрів."""
        f1 = f4 = None
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is not None:
                c = fe.get(symbol)
                if c:
                    f1 = c.get('forecast_1h'); f4 = c.get('forecast_4h')
        except Exception:
            pass

        def _fmt(fc):
            if not fc or not isinstance(fc, dict):
                return '—'
            s = fc.get('side')
            sd = 'LONG' if s == 1 else ('SHORT' if s == -1 else 'ней')
            try:
                cf = int(float(fc.get('confidence') or 0))
            except (TypeError, ValueError):
                cf = 0
            return f"{sd} {cf}%"
        return _fmt(f1), _fmt(f4)

    def _forecast_strength_allows(self, symbol: str, side: str, at_intake: bool = False) -> bool:
        """🔮 НЕЗАЛЕЖНИЙ фільтр МІН. СИЛИ прогнозу (окремо від напрямкових 1H/4H).
        Вимкнено → пропускає. Увімкнено → пропускає лише якщо ХОЧА Б ОДИН горизонт
        (1H або 4H) дає прогноз У БІК СИГНАЛУ з впевненістю ≥ поріг
        (`forecast_min_strength`: strong=66% / moderate=40%). Немає сильного
        прогнозу в бік сигналу → блок (як інші фільтри — «немає даних = обережно»).
        at_intake=True — відкладаємо (пропускаємо), щоб сигнал ЧЕКАВ вердикт у
        черзі; строга перевірка сили — при ВІДКРИТТІ (`_open` re-gate)."""
        if not self._settings.get('forecast_strength_filter_enabled', False):
            return True
        if at_intake:
            return True  # інтейк: відкладаємо силу до відкриття (чекаємо вердикт)
        _ms = str(self._settings.get('forecast_min_strength', 'strong')).lower()
        min_conf = 66 if _ms == 'strong' else (40 if _ms == 'moderate' else 0)
        if min_conf <= 0:
            return True  # поріг не заданий → фільтр ні на що не впливає
        target = 1 if side == 'LONG' else -1
        f1 = f4 = None
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe is not None:
                cached = fe.get(symbol)
                if cached:
                    f1 = cached.get('forecast_1h')
                    f4 = cached.get('forecast_4h')
        except Exception:
            pass
        for fc in (f1, f4):
            if not fc or not isinstance(fc, dict):
                continue
            if fc.get('side') == target:
                try:
                    conf = float(fc.get('confidence') or 0)
                except (TypeError, ValueError):
                    conf = 0.0
                if conf >= min_conf:
                    return True
        return False

    def _poc_filter_allows(self, symbol: str, side: str) -> bool:
        """🎯 НЕЗАЛЕЖНИЙ POC-фільтр («краще LONG / краще SHORT»).
        Вимкнено → пропускає. Увімкнено → пропускає лише сигнал У БІК, «кращий»
        за POC: ціна НИЖЧЕ POC → краще LONG; ВИЩЕ POC → краще SHORT.

        Використовує ТОЙ САМИЙ `compute_poc`/`price_vs_poc`, що й бейдж чарту, з
        ТИМИ САМИМИ налаштуваннями (`poc_filter_market`/`poc_filter_tf`/
        `poc_filter_window_days`, дефолти FUTURES/1H/3д) → вердикт фільтра 1:1
        збігається з тим, що бачить користувач на графіку. `compute_poc` має
        власний TTL-кеш, тож повторні сигнали не б'ють біржу.

        На POC (мертва зона price_vs_poc) — нейтрально, пропускаємо. Немає даних
        POC → блок (обережно, як інші фільтри)."""
        if not self._settings.get('poc_filter_enabled', False):
            return True
        market = str(self._settings.get('poc_filter_market', 'futures') or 'futures')
        tf = str(self._settings.get('poc_filter_tf', '1h') or '1h')
        try:
            days = float(self._settings.get('poc_filter_window_days', 3) or 3)
        except (TypeError, ValueError):
            days = 3.0
        try:
            from detection.volume_profile import compute_poc, price_vs_poc
            res = compute_poc(symbol, hours=days * 24.0, interval=tf, market=market)
            if not res.get('ok'):
                return False   # немає даних POC → блок
            price = self._get_live_price(symbol) or res.get('last_close') or 0
            v = price_vs_poc(res.get('poc'), price, side)
        except Exception:
            return False
        rel = v.get('rel')
        if rel == 'at':
            return True        # на POC — нейтрально, пропускаємо
        if rel is None:
            return False       # немає даних → блок
        return bool(v.get('ok'))

    def _decision_gate(self, symbol: str, side: str, at_intake: bool = False):
        """🧠 Фільтр «Мін. Decision-вердикт» — банер Decision Center має
        РЕКОМЕНДУВАТИ той самий напрямок (LONG/SHORT), що й сигнал (достатньо
        бути в основному напрямку). Повертає (ok, headline_text) — text для 🧾
        логу (напр. 'LONG 80%'). 10с-кеш, щоб не перераховувати щотіку в черзі.

        at_intake=True: блокуємо ЛИШЕ явну ПРОТИЛЕЖНУ рекомендацію (nodata/
        neutral → чекаємо в черзі); строго (reco == side) — при відкритті."""
        now = time.time()
        cache = getattr(self, '_decision_cache', None)
        if cache is None:
            self._decision_cache = cache = {}
        hit = cache.get(symbol)
        if hit and (now - hit[0]) < 10:
            reco, headline = hit[1], hit[2]
        else:
            reco = None
            headline = '—'
            try:
                from detection.trade_manager import get_trade_manager
                tm = get_trade_manager()
                if tm is not None and hasattr(tm, 'compute_decision'):
                    price = self._get_live_price(symbol) or 0
                    dec = tm.compute_decision(symbol, price) or {}
                    reco = (dec.get('recommended') or '').upper()
                    headline = dec.get('headline') or (reco or '—')
            except Exception:
                pass
            cache[symbol] = (now, reco, headline)
        target = (side or '').upper()
        opp = 'SHORT' if target == 'LONG' else 'LONG'
        if at_intake:
            ok = (reco != opp)          # інтейк: блок лише на явну протилежність
        else:
            ok = (reco == target)       # відкриття: суворо в бік сигналу
        return ok, headline

    def _decision_filter_allows(self, symbol: str, side: str, at_intake: bool = False) -> bool:
        """Bool-обгортка `_decision_gate` для re-gate у `fuel_filter._open`."""
        if not self._settings.get('decision_filter_enabled', False):
            return True
        return self._decision_gate(symbol, side, at_intake=at_intake)[0]

    def _dir_paused(self, symbol: str, side: str) -> str:
        """⏸ Головна кнопка цього напрямку ВИМКНЕНА → причина, інакше ''.

        ⚠️ ВИМКНЕНА КНОПКА = «бот не сканує» цей напрямок, тобто сигнал НЕ
        вважається опрацьованим (вимога 01.11: ⏰ будильник SBR вмикає кнопку,
        і бот мусить ОДРАЗУ запрацювати, а не лише «засвітити» кнопку). Тому
        всі шляхи сигналів питають це ДО того, як чіпати свою базу:
        CHoCH не «спалює» дедуп тренду, VOB-блок не стає опрацьованим — і
        щойно кнопку увімкнено, той самий ще свіжий блок / наступний CHoCH
        іде в роботу як звичайно. Fail-open, коли стан кнопок невідомий.
        Анти-флуд: рядок у 🧾 Лог ОДИН раз на (монета, бік) за паузу.
        """
        try:
            _dg = _dg_mod()
            _s = _dg.live_settings()
            if _s is None or _dg.allows(_s, side):
                getattr(self, '_dir_pause_logged', set()).discard((symbol, side))
                return ''
            why = _dg.reason(_s, side) or f'головну кнопку {side} вимкнено'
        except Exception:
            return ''
        _lg = getattr(self, '_dir_pause_logged', None)
        if _lg is None:
            _lg = self._dir_pause_logged = set()
        if (symbol, side) not in _lg:
            _lg.add((symbol, side))
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'rejected',
                             f'⏸ {why} — сигнал не опрацьовано, запрацює одразу '
                             f'після вмикання кнопки', side=side, source='scanner')
            except Exception:
                pass
        return why

    def _send_alert(self, symbol: str, event: Dict, mode: str, choch_event: Dict = None):
        try:
            is_bull = event['dir'] == 'bull'
            side_label = 'LONG' if is_bull else 'SHORT'
            # ⏸ Кнопка напрямку вимкнена → сигнал НЕ опрацьовано: без маркера,
            # без дедупу тренду (інакше після вмикання ⏰ будильником напрямок
            # «горів» би до фліпу 1H-OB і бот мовчав би).
            if SMCScanner._dir_paused(self, symbol, side_label):
                return

            # 🧾 Activity log: record EVERY fresh qualified signal at the EARLIEST
            # point (before the scanner's OB/PD/Forecast filters), so a signal a
            # filter blocks below is never lost without a trace.
            try:
                from detection.activity_log import log_activity
            except Exception:
                log_activity = lambda *a, **k: None
            # === Фільтри входу — СПІЛЬНІ ВОРОТА (at_intake) ===
            # Оцінюємо УСІ увімкнені фільтри й пишемо їхній РОЗКЛАД ЗНАЧЕНЬ у лог
            # разом із сигналом — щоб було видно, що кожен фільтр відпрацював.
            # Level for rejected-marker placement (entry computed later).
            evt_level = event.get('level', 0) or 0
            _allowed, _reason, _detail = self._signal_allowed(symbol, side_label, at_intake=True)
            log_activity(symbol, 'signal', f'Свіжий сигнал {mode} · {_detail}',
                         side=side_label, source='scanner')
            if not _allowed:
                print(f"[SMC] 🚫 {side_label} {symbol} заблоковано: {_reason}")
                self._record_marker(symbol, event, side_label,
                                    'rejected', _reason, entry_price=evt_level)
                log_activity(symbol, 'rejected', _reason, side=side_label, source='scanner')
                # 🔁 ДЕДУП СТАВИМО Й НА ВІДХИЛЕНОМУ СИГНАЛІ (кейс 10.09 —
                # не зламати!). Раніше позначка `_last_signal_dir` стояла ЛИШЕ
                # на успішному шляху, ~70 рядків нижче — тобто ПІСЛЯ цього
                # `return`. Наслідок на проді: напрямок, який ріже фільтр
                # (OB / Decision), НІКОЛИ не позначався опрацьованим і
                # фаєрився ЗНОВУ на КОЖНОМУ проході. Лог за 5.6 хв: ASTER
                # LONG 44 сигнали, FIL 42, BCH 39, ADA 35 — і рівно по ОДНОМУ
                # сигналу в протилежний бік (той пройшов фільтр і позначку
                # отримав). Асиметрія 44:1 і є доказом.
                #
                # ⚠️ «Дедуплікація 1/тренд» — про ТРЕНД, а не про «1 угоду»:
                # структурний сигнал СТАВСЯ, фільтр лише вирішив ним не
                # торгувати. Скид позначки лишається там, де й був — на
                # ФЛІПІ 1H-OB (`_update_smc_ob`), тобто «новий 1H-OB → новий
                # сигнал», рівно як просив користувач.
                self._last_signal_dir[symbol] = side_label
                self._persist_dedup_state()
                return

            # Entry price = the structural break LEVEL of the event that fired
            # the signal: the BOS break level in CHoCH+BOS mode, or the CHoCH
            # break level in CHoCH mode. This is the exact price `close` crossed
            # to confirm the structure — i.e. the actual trigger. Pinning the
            # entry to this level keeps it sitting ON the structure drawn on the
            # chart, instead of drifting to wherever live price happens to be at
            # scan time. Live price is only a last-resort fallback if, for some
            # reason, the event carries no usable level.
            entry_price = event.get('level', 0)
            _live = self._get_live_price(symbol) or 0
            if not entry_price or entry_price <= 0:
                entry_price = _live
            elif not entry_level_ok(entry_price, _live):
                # 🐞 Рівень ДАЛЕКО від живої ціни = подія НЕ свіжа (кейс 29.09:
                # RENDER відкрито за $1.4250 при ціні $1.93). Вхід за вигаданою
                # ціною дає фальшивий PnL і стоп «з того боку» — беремо живу.
                print(f"[SMC] {symbol}: рівень події {entry_price} далеко від ціни "
                      f"{_live} — вхід за живою ціною")
                log_activity(symbol, 'signal',
                             f'⚠️ рівень сигналу {self._fmt_price(entry_price)} далеко '
                             f'від ціни {self._fmt_price(_live)} (> {ENTRY_LEVEL_MAX_DEV_PCT:g}%)'
                             f' — вхід за живою ціною', side=side_label, source='scanner')
                entry_price = _live
            
            entry_str = self._fmt_price(entry_price)

            # Telegram notification is sent by Trade Manager — either via
            # _notify_open() for real positions (gated by tm.telegram_alerts)
            # or via _open_shadow() for test/paper mode (gated by
            # tm.test_telegram_alerts). The scanner itself does NOT send to
            # Telegram to avoid duplicate messages on a single signal.
            # When TM (real) AND test_mode are both off, no Telegram is sent —
            # this is the intended behavior (silent mode).

            # === Forward signal to Trade Manager FIRST ===
            # TM decides whether to actually open a position (real or shadow)
            # based on its filters (side gates, tradeable list, manual mode).
            # We only add a chart marker if TM confirms it opened something.
            trade_opened = False
            tm_status = 'rejected'
            tm_reason = 'Trade Manager unavailable'
            tm_is_paper = False
            try:
                from detection.trade_manager import get_trade_manager
                tm = get_trade_manager()
                if tm:
                    result = tm.on_signal(symbol=symbol, side=side_label,
                                          entry_price=entry_price, opened_by=mode)
                    # TM may return None (e.g. signal ignored: manual mode,
                    # side-gate disabled, dedup) — normalize so the .get()
                    # calls below never crash on NoneType.
                    result = result or {}
                    # TM returns {'real_opened','shadow_opened','status','reason','is_paper'}
                    trade_opened = result.get('real_opened') or result.get('shadow_opened')
                    tm_status = result.get('status',
                                           'opened' if trade_opened else 'rejected')
                    tm_reason = result.get('reason', '')
                    tm_is_paper = result.get('is_paper', False)
            except Exception as e:
                print(f"[SMC] TM hook error: {e}")
                tm_reason = f'TM error: {e}'

            # Record a chart marker based on the resolved status:
            #   opened    → bright LONG/SHORT dot (a new position was opened)
            #   rejected  → muted grey marker carrying the block reason
            #   duplicate → no marker (not a new trade; just chart noise)
            if tm_status == 'opened':
                self._record_marker(symbol, event, side_label, 'opened',
                                    is_paper=tm_is_paper, entry_price=entry_price)
                tag = '📝 Paper' if tm_is_paper else '✅ Position'
                print(f"[SMC] {tag} opened: {symbol} {side_label} @ {entry_str}")
            elif tm_status == 'duplicate':
                print(f"[SMC] ↺ Duplicate {symbol} {side_label} "
                      f"(already in position) — no marker")
            else:
                self._record_marker(symbol, event, side_label, 'rejected',
                                    tm_reason, entry_price=entry_price)
                print(f"[SMC] ⊘ Signal rejected: {symbol} {side_label} "
                      f"@ {entry_str} — {tm_reason}")

            # Update last-direction state (used by dedup gate). Pine updates
            # this even when dedup is OFF, so toggling dedup ON later doesn't
            # cause a sudden re-fire of the prior direction.
            self._last_signal_dir[symbol] = side_label
            self._persist_dedup_state()
            
            # === Volumized OB Radar hook ===
            # If this symbol was added by the radar (within the 24h TTL),
            # the SMC signal firing means it "graduated" out of radar tracking.
            # The DB call deletes the metadata row and bumps times_signal_fired.
            # The symbol stays in the watchlist as a normal item — same as
            # any other after a signal. Lazy import to avoid circular import.
            try:
                graduated = self.db.volradar_mark_signal_fired(symbol)
                if graduated:
                    print(f"[SMC] {symbol} graduated from Volumized Radar tracking (signal fired)")
            except Exception as e:
                print(f"[SMC] volradar_mark_signal_fired error: {e}")
        except Exception as e:
            print(f"[SMC] Alert send error: {e}")
    
    def _get_cached_klines(self, symbol: str) -> Optional[List[Dict]]:
        """Return the cached LTF klines for a symbol (the TF the bot trades),
        or None if not scanned yet. Used by the Hold-Confidence analyzer so
        it reuses scan data instead of refetching."""
        with self._lock:
            cached = self._cache.get(symbol)
        if cached and cached.get('klines'):
            return cached['klines']
        return None

    def _get_live_price(self, symbol: str) -> Optional[float]:
        """Return the most recent close price for the symbol.
        
        Uses the cached klines if available (last bar's close = newest price
        at the time of the most recent scan). Returns None if no cache.
        """
        with self._lock:
            cached = self._cache.get(symbol)
        if not cached or not cached.get('klines'):
            return None
        try:
            return float(cached['klines'][-1].get('p', 0))
        except:
            return None
    
    def _fmt_price(self, price: float) -> str:
        """Format price with appropriate precision."""
        if price <= 0:
            return '$0'
        if price < 0.0001:
            return f"${price:.8f}"
        if price < 0.01:
            return f"${price:.6f}"
        if price < 1:
            return f"${price:.5f}"
        if price < 100:
            return f"${price:.4f}"
        return f"${price:,.2f}"
    
    def _build_volumized_chart_meta(self, symbol: str) -> Dict:
        """Enrich the cached Volumized trend meta for chart rendering.
        
        Cache stores `start_time` in ms (matching klines `t` field which
        is ms-epoch). LightweightCharts expects time values in SECONDS,
        so we compute `start_time_sec` here and add it alongside the
        original. The frontend uses `start_time_sec` for the OB box's
        x-axis position; `start_time` (ms) is kept for tooltip display
        and any other consumers that prefer ms.
        
        Returns the meta dict (possibly empty if no trend cached yet).
        Empty/no-trend case still returns {} so frontend code can
        gate on `Object.keys(meta).length > 0` instead of null-checking.
        """
        meta = dict(self._volumized_trend_cache.get(symbol, {}).get('meta', {}))
        if not meta:
            return {}
        # Convert start_time (ms) → start_time_sec (s) for the chart.
        # break_time same treatment if present (breaker OBs).
        st_ms = meta.get('start_time')
        if isinstance(st_ms, (int, float)) and st_ms > 0:
            # ms epochs are ~1.7e12 in 2024; sec epochs are ~1.7e9. If the
            # value is already < 1e11, assume seconds and don't divide.
            if st_ms > 1e11:
                meta['start_time_sec'] = int(st_ms / 1000)
            else:
                meta['start_time_sec'] = int(st_ms)
        bt_ms = meta.get('break_time')
        if isinstance(bt_ms, (int, float)) and bt_ms > 0:
            if bt_ms > 1e11:
                meta['break_time_sec'] = int(bt_ms / 1000)
            else:
                meta['break_time_sec'] = int(bt_ms)
        return meta
    
    # ========================================
    # Public API — Chart data
    # ========================================
    
    # Скільки барів беремо для Volumized-OB. 3000 = стільки ж, скільки вантажить
    # графік і скан (`_get_tf_data`) → ОДНАКОВИЙ контекст свінгів/ATR, тож
    # «останній OB» ІДЕНТИЧНИЙ у списку, на панелі й у намальованому боксі.
    # РАНІШЕ тут було 400 → на коротких монетах OB у вікно не потрапляв
    # (трикутник зникав), а на інших виходив ІНШИЙ останній OB, ніж у скані.
    VOB_KLINES_LIMIT = 3000

    def _latest_volumized_ob(self, symbol: str, klines=None):
        """🟦 Останній Volumized OB (Pine «Volumized Order Blocks») на
        volumized_timeframe, порахований з ТОЧНИМИ параметрами користувача
        (swing_length=5 → саме 5). 30с-кеш, щоб чарт-поллінг не смикав біржу.

        ЄДИНЕ ДЖЕРЕЛО ПРАВДИ для: ▲/▼ у watchlist, бейджа «5M» на панелі та
        намальованого боксу. `klines` — необов'язково: скан передає СВОЇ вже
        завантажені бари (з живим баром), щоб НЕ робити зайвий мережевий запит
        на кожну монету; панель викликає без них і тягне сама.
        Повертає {type, top, bottom, start_time_sec, volume, pct, breaker, tf} або None."""
        if not self._settings.get('use_volumized_ob', True):
            return None
        now = time.time()
        cache = getattr(self, '_vob_cache', None)
        if cache is None:
            self._vob_cache = cache = {}
        hit = cache.get(symbol)
        if hit and (now - hit[0]) < 30 and klines is None:
            return hit[1]
        vob = None
        try:
            from detection.market_data import get_market_data
            from detection.volumized_ob import detect_volumized_obs
            vtf = self._settings.get('volumized_timeframe', '1h')
            vk = klines
            if not vk:
                md = get_market_data()
                vk = (md.fetch_klines(symbol, limit=self.VOB_KLINES_LIMIT, interval=vtf)
                      if md else None)
            if vk and len(vk) > 20:
                r = detect_volumized_obs(
                    vk,
                    swing_length=int(self._settings.get('volumized_swing_length', 10)),
                    ob_end_method=self._settings.get('volumized_ob_end_method', 'Wick'),
                    max_atr_mult=float(self._settings.get('volumized_max_atr_mult', 3.5)),
                    zone_count=self._settings.get('volumized_zone_count', 'Low'),
                    combine_obs=bool(self._settings.get('volumized_combine_obs', True)),
                )
                vob = self._format_vob(r.get('latest_ob'), vtf)
                self._vob_zones_put(symbol, r, vtf)
                # 🔒 ▲/▼ у watchlist = ТОЙ САМИЙ розрахунок, що бокс і бейдж.
                # Раніше свіжий результат панелі (кеш скану > 30с) НЕ писався в
                # `_volumized_trend_cache` → після переходу на іншу монету
                # трикутник повертався до СТАРОГО значення скану й міняв колір.
                self._vob_trend_put(symbol, vob, vtf)
        except Exception as e:
            print(f"[SMC] volumized OB chart error {symbol}: {e}")
        cache[symbol] = (now, vob)
        return vob

    def _vob_trend_put(self, symbol: str, vob, vtf):
        """Єдиний запис ▲/▼ (watchlist) з відформатованого останнього VOB."""
        trend = ('LONG' if (vob and vob.get('type') == 'Bull')
                 else ('SHORT' if vob else None))
        try:
            with self._lock:
                self._volumized_trend_cache[symbol] = {
                    'trend': trend, 'meta': (vob or {}), 'tf': vtf,
                    'updated_at': time.time(),
                }
        except Exception:
            pass

    def _vob_zones_put(self, symbol: str, res, vtf):
        """Усі ВИДИМІ Volumized OB обох боків (після zone_count), найновіший
        першим — для малювання на графіку як у TradingView. Беремо ТОЙ САМИЙ
        результат детектора, що дав `latest_ob`, тож бокси й ▲/▼ не розійдуться."""
        try:
            obs = list((res or {}).get('bullish_obs') or []) \
                + list((res or {}).get('bearish_obs') or [])
            _ft = lambda o: o.get('formation_time', o.get('start_time', 0)) or 0
            obs.sort(key=_ft, reverse=True)
            zones = [z for z in (self._format_vob(o, vtf) for o in obs) if z]
            z = getattr(self, '_vob_zones', None)
            if z is None:
                self._vob_zones = z = {}
            z[symbol] = zones
        except Exception as e:
            print(f"[SMC] _vob_zones_put error {symbol}: {e}")

    def _volumized_zones(self, symbol: str):
        """Видимі VOB для графіка (після `_latest_volumized_ob` — той самий прохід)."""
        return list((getattr(self, '_vob_zones', None) or {}).get(symbol) or [])

    # 🧮 Скільки секунд знімок блоків за напрямком вважається придатним для
    # ЧИТАЧІВ (VSV-монітор). Це НЕ «свіжість блоку», а вік самого розрахунку:
    # скан перераховує його щоцикл, тож у робочому стані читач НІКОЛИ не ходить
    # у мережу сам. Ширше за цикл скану СВІДОМО — інакше монітор почав би
    # тягнути по 3000 барів на монету паралельно скану.
    def _format_vob(self, lob, vtf):
        """Форматує сирий `latest_ob` (з `detect_volumized_obs`) у вигляд для
        панелі/боксу/трикутника. Винесено окремо, щоб СКАН міг перевикористати
        ВЖЕ ПОРАХОВАНИЙ `vol_result['latest_ob']` і НЕ ганяти детектор удруге
        на тих самих 3000 барах (це подвоювало CPU на кожну монету)."""
        if not lob:
            return None
        try:
            v = float(lob.get('ob_volume') or 0)     # quote (USD turnover) з клайнів
            lo = float(lob.get('ob_low_volume') or 0)
            hi = float(lob.get('ob_high_volume') or 0)
            st = lob.get('start_time') or 0
            top = lob.get('top')
            bottom = lob.get('bottom')
            # 🔧 КАЛІБРУВАННЯ під TradingView: наші клайни несуть QUOTE-обсяг
            # (USD), а індикатор TV показує BASE (контракти). Переводимо
            # quote→base ≈ обсяг / середню ціну OB, щоб число збігалося з TV.
            _mid = ((float(top) + float(bottom)) / 2.0) if (top and bottom) else 0.0
            vol_base = (v / _mid) if _mid > 0 else v
            # % = дисбаланс між двома половинами OB (min/max), як у Pine.
            _pct = (round(min(lo, hi) / max(lo, hi) * 100) if max(lo, hi) > 0 else None)
            # 📊 Розклад обсягу на дві частини блоку (як смуги IMB, вимога 10.11):
            # частка кожної половини від їх суми.
            _hi_pct = (round(hi / (hi + lo) * 100) if (hi + lo) > 0 else None)
            return {
                'type': lob.get('type'),                      # 'Bull' | 'Bear'
                'top': top,
                'bottom': bottom,
                'start_time_sec': int(st // 1000) if st > 1e12 else int(st),
                'volume': round(vol_base),
                'pct': _pct,
                'hi_pct': _hi_pct,
                'lo_pct': (100 - _hi_pct) if _hi_pct is not None else None,
                'breaker': bool(lob.get('breaker')),
                'tf': vtf,
            }
        except Exception as e:
            print(f"[SMC] _format_vob error: {e}")
            return None

    def _swing_hl_for_tf(self, symbol: str, tf: str):
        """🏁 Swing High / Low на ОКРЕМОМУ TF (Display-опція) — ТОЧНО як у
        TradingView / LuxAlgo «Smart Money Concepts».

        Рівні = trailing swing-екстремуми ДИЛІНГ-ДІАПАЗОНУ (той самий
        `_swing_trailing_range`, що живить PD-зону) → high-лінія на реальному
        swing-максимумі, low-лінія на swing-мінімумі (не на випадковому проміж-
        ному півоті, як було). НАЗВИ залежать від swing-тренду:
          • тренд БИЧАЧИЙ  → high = «Weak High»,  low = «Strong Low»
          • тренд ВЕДМЕЖИЙ → high = «Strong High», low = «Weak Low»
        (у висхідному ринку high слабкий — його зазвичай знімають; low сильний —
        він породив BOS вгору; у низхідному — дзеркально.)

        Повертає {'high': {'price','label'}, 'low': {'price','label'}} або None.
        30с-кеш (свій, окремий від сканера)."""
        now = time.time()
        cache = getattr(self, '_swinghl_cache', None)
        if cache is None:
            self._swinghl_cache = cache = {}
        ckey = f"{symbol}|{tf}"
        hit = cache.get(ckey)
        if hit and (now - hit[0]) < 30:
            return hit[1]
        out = None
        try:
            from detection.market_data import get_market_data
            from detection.smc_structure import detect_smc_structure
            md = get_market_data()
            kl = md.fetch_klines(symbol, limit=KLINES_LIMIT, interval=tf) if md else None
            if kl and len(kl) >= 50:
                analysis = detect_smc_structure(
                    kl, internal_size=self.get_internal_size(),
                    swing_size=int(self._settings.get('swing_size', 50)))
                sw = analysis.get('swing', {}) or {}
                top, bottom = self._swing_trailing_range(kl, sw.get('pivots', []) or [])
                if top is not None and bottom is not None:
                    # swing_trend: +1 бичачий, -1 ведмежий, 0 невизначений.
                    high_label, low_label = self._swing_hl_labels(sw.get('trend', 0))
                    out = {
                        'high': {'price': float(top), 'label': high_label},
                        'low':  {'price': float(bottom), 'label': low_label},
                    }
        except Exception as e:
            print(f"[SMC] swing HL error {symbol} {tf}: {e}")
        cache[ckey] = (now, out)
        return out

    def get_chart_data(self, symbol: str) -> Dict:
        """Return klines + structure for chart rendering. Uses cache if fresh."""
        symbol = self._normalize_symbol(symbol)
        
        with self._lock:
            cached = self._cache.get(symbol)
        
        # Use cache if < 30s old
        if cached and (time.time() - cached['updated_at']) < 30:
            return self._format_chart(symbol, cached['klines'], cached['analysis'])
        
        # Otherwise fetch fresh
        try:
            from detection.market_data import get_market_data
            from detection.smc_structure import detect_smc_structure
            
            md = get_market_data()
            tf = self.get_timeframe()
            klines = md.fetch_klines(symbol, limit=KLINES_LIMIT, interval=tf) \
                if hasattr(md, 'fetch_klines') and 'interval' in md.fetch_klines.__code__.co_varnames \
                else md.fetch_klines(symbol, limit=KLINES_LIMIT)
            
            if not klines or len(klines) < 50:
                return {'symbol': symbol, 'error': 'Not enough klines', 'klines': [], 'analysis': {}}
            
            # On-demand chart fetch: use full klines (incl. live bar) so the
            # chart shows what TradingView would show in real time.
            analysis = detect_smc_structure(klines,
                                              internal_size=self.get_internal_size(),
                                              swing_size=int(self._settings.get('swing_size', 50)))
            
            with self._lock:
                self._cache[symbol] = {
                    'klines': klines,
                    'analysis': analysis,
                    'updated_at': time.time(),
                }
            
            return self._format_chart(symbol, klines, analysis)
        except Exception as e:
            return {'symbol': symbol, 'error': str(e), 'klines': [], 'analysis': {}}
    
    def _format_chart(self, symbol: str, klines: List[Dict], analysis: Dict) -> Dict:
        """Convert internal kline format to Lightweight Charts format."""
        ohlc = []
        for k in klines:
            t = k.get('t', 0)
            # Lightweight Charts expects timestamp in seconds (unix)
            t_sec = t // 1000 if t > 1e12 else t
            ohlc.append({
                'time': int(t_sec),
                'open': k.get('o', k.get('p', 0)),
                'high': k.get('h', k.get('p', 0)),
                'low': k.get('l', k.get('p', 0)),
                'close': k.get('p', 0),
                'volume': k.get('v', 0),
            })
        
        internal = analysis.get('internal', {})
        swing = analysis.get('swing', {})
        
        # Format pivots and events with timestamps in seconds
        def to_sec(t):
            if t is None:
                return 0
            return int(t // 1000) if t > 1e12 else int(t)
        
        def fmt_pivots(struct):
            return [{
                'time': to_sec(p.get('t')),
                'price': p.get('price'),
                'type': p.get('type'),
            } for p in struct.get('pivots', [])]
        
        def fmt_events(struct):
            return [{
                'from_time': to_sec(e.get('from_t')),
                'to_time': to_sec(e.get('to_t')),
                'level': e.get('level'),
                'tag': e.get('tag'),
                'dir': e.get('dir'),
            } for e in struct.get('events', [])]
        
        # === HTF Bias info (Tasks 1+2) ===
        # We always return ALL Internal events for the chart — user toggles
        # display of structure independently in the UI. The HTF bias is shown
        # in the trend badge and used as the watchlist dot color when the
        # filter is active. Signal markers (where alerts fired) are also
        # returned so the chart can plot LONG/SHORT dots at exact moments.
        htf_settings = self.get_htf_settings()
        with self._lock:
            htf_data = dict(self._htf_cache.get(symbol, {}))
            # Normalize markers so the frontend always gets status/reason/paper,
            # even for legacy markers persisted before these fields existed.
            signals = [{
                'time': m.get('time'),
                'price': m.get('price', 0),
                'side': m.get('side'),
                'status': m.get('status', 'opened'),
                'reason': m.get('reason', ''),
                'paper': m.get('paper', False),
            } for m in self._signal_markers.get(symbol, [])]
        htf_filter_active = htf_settings.get('enabled', False)
        htf_bias = htf_data.get('bias', 'neutral')
        
        all_events = fmt_events(internal)
        
        # Effective trend for the badge:
        #   When HTF filter is active and HTF has a clear direction, use it.
        #   Otherwise use Internal Structure's own trend.
        if htf_filter_active and htf_bias in ('bull', 'bear'):
            display_trend = 1 if htf_bias == 'bull' else -1
        else:
            display_trend = internal.get('trend', 0)
        
        # Strong High / Weak Low — the last swing pivot in the active trend dir,
        # marked as "strong" if the trend is going through it without breaking
        # opposite direction. For simplicity: just mark the most recent unbroken
        # swing high and low.
        strong_high = None
        weak_low = None
        if swing.get('pivots'):
            for p in reversed(swing['pivots']):
                if p['type'] in ('HH', 'LH') and strong_high is None:
                    strong_high = {
                        'time': to_sec(p.get('t')),
                        'price': p.get('price'),
                        'type': p.get('type'),
                    }
                if p['type'] in ('HL', 'LL') and weak_low is None:
                    weak_low = {
                        'time': to_sec(p.get('t')),
                        'price': p.get('price'),
                        'type': p.get('type'),
                    }
                if strong_high and weak_low:
                    break

        # 🏁 Display: Swing High / Low на ОКРЕМОМУ TF (за замовч. 1H), назви й
        # рівні — як у TradingView (див. _swing_hl_for_tf). Коли увімкнено —
        # віддаємо `swing_levels` {high:{price,label}, low:{price,label}}; фронт
        # малює 2 лінії з ЦИМИ підписами. Коли вимкнено — None → фронт не малює.
        sh_enabled = bool(self._settings.get('show_swing_hl_enabled', False))
        sh_tf = self._settings.get('swing_hl_timeframe', '1h')
        swing_levels = self._swing_hl_for_tf(symbol, sh_tf) if sh_enabled else None

        # === Forecast 1H + 4H + CTR (from forecast_engine cache) ===
        forecast_1h = None
        forecast_4h = None
        ctr = None
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if fe:
                cached_fc = fe.get(symbol)
                if cached_fc:
                    forecast_1h = cached_fc.get('forecast_1h')
                    forecast_4h = cached_fc.get('forecast_4h')
                    ctr = cached_fc.get('ctr')
                    # ⚡ 1H CTR поряд із основним ТФ — щоб БАНЕР показував «· 1H»
                    # так само, як черга/бекенд. Гейт env CTR_1H. Копіюємо dict,
                    # щоб не мутувати кеш forecast-двигуна.
                    try:
                        import os as _os
                        if (_os.getenv('CTR_1H', '0').lower() in ('1', 'true', 'yes', 'on')
                                and isinstance(ctr, dict)
                                and str(ctr.get('tf') or '').lower() != '1h'):
                            _h1 = fe.get_ctr_tf(symbol, '1h')
                            if _h1 and _h1.get('stc') is not None:
                                _s1 = float(_h1['stc'])
                                ctr = dict(ctr)
                                ctr['stc_1h'] = round(_s1, 1)
                                ctr['lean_1h'] = ('SHORT' if _s1 > 50
                                                  else ('LONG' if _s1 < 50 else None))
                                ctr['lean_pct_1h'] = round(abs(_s1 - 50.0) / 50.0 * 100.0)
                        # ⚡ 4H CTR поряд — гейт env CTR_4H (як 1H). Skip коли ТФ уже 4h.
                        if (_os.getenv('CTR_4H', '0').lower() in ('1', 'true', 'yes', 'on')
                                and isinstance(ctr, dict)
                                and str(ctr.get('tf') or '').lower() != '4h'):
                            _h4 = fe.get_ctr_tf(symbol, '4h')
                            if _h4 and _h4.get('stc') is not None:
                                _s4 = float(_h4['stc'])
                                ctr = dict(ctr)
                                ctr['stc_4h'] = round(_s4, 1)
                                ctr['lean_4h'] = ('SHORT' if _s4 > 50
                                                  else ('LONG' if _s4 < 50 else None))
                                ctr['lean_pct_4h'] = round(abs(_s4 - 50.0) / 50.0 * 100.0)
                    except Exception:
                        pass
        except Exception:
            pass
        
        # === Decision Center verdict ===
        # ONE unified analytical output that combines:
        #   - Entry Score for both LONG and SHORT
        #   - Probability distribution (softmax)
        #   - Recommended direction with verdict (good/marginal/poor)
        #   - One-line plain-English rationale
        #   - Live Health Score for any open position on this symbol
        #
        # The chart panel renders this as a single Decision block — no more
        # 3 separate badges (Entry-Long / Entry-Short / Health) crowding
        # the header. The block expands on click to show the full breakdown
        # for users who want to verify the bot's reasoning.
        decision = None
        try:
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
            if tm:
                last_price = None
                if ohlc:
                    try:
                        last_price = float(ohlc[-1].get('close') or 0)
                    except Exception:
                        last_price = None
                if last_price and last_price > 0:
                    decision = tm.compute_decision(symbol, last_price)
        except Exception as e:
            print(f"[SMC] chart_data decision error: {e}")
        
        # === Compute last valid Order Block (Pine SMC_PRO_BOT__47_) ===
        # === Last valid Order Block (Pine SMC_PRO_BOT__47_) ===
        # Read from DB cache (table sob_smc_ob_state) — the SAME source
        # the OB Filter signal gate consults. This guarantees the chart
        # panel and the gate never disagree about the current OB state.
        # The DB row is updated by the scan loop on every tick via
        # _update_smc_ob() at the user-configured ob_filter_timeframe.
        # If no row exists yet (symbol just added; scanner hasn't run),
        # fall back to inline compute on the chart's TF — better to show
        # something approximate than a blank badge.
        last_ob = None
        ob_tf_used = self._settings.get('ob_filter_timeframe', '1h')
        try:
            from storage.db_operations import get_db
            row = get_db().get_smc_ob_state(symbol, ob_tf_used)
            if row and row.get('bias'):
                # DB row has actual OB data
                last_ob = {
                    'bias': row['bias'],
                    'bar_high': row['bar_high'],
                    'bar_low': row['bar_low'],
                    'bar_time': row['bar_time'],
                    'bar_idx': row['bar_idx'],
                    'created_at_idx': row['created_at_idx'],
                    'created_at_t': row['created_at_t'],
                    'created_by_tag': row.get('created_by_tag', ''),
                }
            # row is None (сканер ще не рахував) АБО bias=None → last_ob=None.
            # НЕ рахуємо інлайн на чарт-TF: раніше тут рахувався OB на TF ЧАРТА
            # (напр. 5m), але бейдж підписувався «OB 1H» → мітка не відповідала
            # дійсності («казна що»). Тепер бейдж 1H-OB з'являється ЛИШЕ коли є
            # РЕАЛЬНИЙ рядок на ob_filter_timeframe (перший скан порахує його).
        except Exception as e:
            print(f"[SMC] chart_data OB-read error for {symbol}: {e}")
        
        return {
            'symbol': symbol,
            'interval': self.get_display_label(),
            'tf': self.get_timeframe(),   # 15.11: TF для живого потоку свічок у браузері
            'ohlc': ohlc,
            # Internal Structure — ALL events, frontend toggles display
            'pivots': fmt_pivots(internal),
            'events': all_events,
            'trend': display_trend,
            # Signal markers — points where Telegram alerts actually fired
            'signals': signals,
            # HTF info for frontend display
            'htf_filter_active': htf_filter_active,
            'htf_bias': htf_bias,
            'htf_method': htf_data.get('method', ''),
            'htf_timeframe': htf_settings.get('timeframe', ''),
            # Forecast 1H + 4H + CTR (Pine PRO indicators) — kept for legacy
            # consumers and the chart's auxiliary debug tooltip
            'forecast_1h': forecast_1h,
            'forecast_4h': forecast_4h,
            'ctr': ctr,
            # Unified Decision Center verdict — primary advisory output
            'decision': decision,
            # === Last valid Order Block (Pine SMC_PRO_BOT__47_) ===
            # The user wants ONLY the most recent unmitigated internal OB.
            # Computed via the exact Pine algorithm: parsedHigh/parsedLow
            # volatility filter (ATR(200) seed), storeOrdeBlock on every
            # internal BOS/CHoCH event, deleteOrderBlocks mitigation each bar.
            # We use INTERNAL pivots/events (size=5) since the Pine input
            # `internalOrderBlocksSizeInput` defaults to 5 and the user works
            # primarily on internal structure for entries.
            # Returns None when no OB has survived mitigation.
            'last_ob': last_ob,
            # OB Filter UI metadata — chart panel uses these to show the
            # source TF in the badge tooltip and the filter status (active
            # vs informational). Independent from the OB itself: even when
            # ob_filter_enabled=False we still publish last_ob for display.
            'ob_filter_enabled': bool(self._settings.get('ob_filter_enabled', False)),
            'ob_filter_timeframe': ob_tf_used,
            # 🖼 УСІ ЖИВІ 1H-БЛОКИ обох сімей — щоб графік збігався з LuxAlgo.
            # `last_ob` вище лишається ОДНИМ поточним блоком (його читають
            # бейдж і ворота); тут — повна картина: {'internal': [...],
            # 'swing': [...]}. Готовий знімок зі скану, БЕЗ розрахунку тут:
            # інлайн-обчислення на цьому ендпоінті вже давало «мітка 1H, а
            # числа з чарт-TF» — не повторюємо.
            'ob_zones': dict(self._ob_zones.get(symbol) or {}),
            # 🟦 Останній Volumized OB (для малювання ОДНОГО боксу на графіку,
            # як у Pine «Volumized Order Blocks»). Порахований з ТОЧНИМИ параметрами.
            'volumized_ob': self._latest_volumized_ob(symbol),
            # Усі видимі VOB обох боків (як у TradingView: Zone Count One =
            # 1 бичачий + 1 ведмежий). Той самий прохід детектора, що й вище.
            'volumized_obs': self._volumized_zones(symbol),
            'volumized_enabled': bool(self._settings.get('use_volumized_ob', True)),
            'volumized_timeframe': self._settings.get('volumized_timeframe', '1h'),
            # === PD Zone (Premium/Discount/Equilibrium) badge data ===
            # Where current price sits within the latest swing range on
            # the Structure Detection TF. UI renders as a badge in the
            # chart-header next to OB / Forecast / CTR.
            # Filter toggle is published separately so the badge can show
            # a 🔒 prefix when the filter is actively gating signals.
            # === PD Zone — threshold-based filter data ===
            # No more zone classification — just the raw pct and the
            # configured thresholds. UI uses the thresholds for color-
            # coding the badge: green when within both bounds, red/yellow
            # when crossing either threshold.
            'pd_zone_pct': self._pd_zone_cache.get(symbol, {}).get('pct'),
            'pd_zone_filter_enabled': bool(self._settings.get('use_pd_zone_filter', True)),
            'pd_zone_timeframe': self._settings.get('pd_zone_timeframe', '1h'),
            'pd_long_max_pct': float(self._settings.get('pd_long_max_pct', 75.0)),
            'pd_short_min_pct': float(self._settings.get('pd_short_min_pct', 25.0)),
            # === Volumized OB Trend ===
            # Trend = direction of latest formed OB on volumized_timeframe.
            # 'LONG' = latest OB is Bull, 'SHORT' = latest OB is Bear,
            # None = no OB detected yet (warmup or filtered out by ATR).
            # trend_meta carries price levels + volume for the chart badge
            # to render e.g. "🟢 LONG • Bull OB $58k-$59k • vol 1.2M".
            # We also enrich meta with `start_time_sec` (seconds) so the
            # frontend doesn't need to know whether the raw start_time is
            # ms or seconds — LightweightCharts expects seconds.
            'volumized_trend': self._volumized_trend_cache.get(symbol, {}).get('trend'),
            'volumized_trend_meta': self._build_volumized_chart_meta(symbol),
            'volumized_timeframe': self._settings.get('volumized_timeframe', '1h'),
            'volumized_enabled': bool(self._settings.get('use_volumized_ob', True)),
            # Swing Structure (size=swing_size)
            'swing_pivots': fmt_pivots(swing),
            'swing_events': fmt_events(swing),
            'swing_trend': swing.get('trend', 0),
            'strong_high': strong_high,   # legacy (main-TF pivots) — не для UI
            'weak_low': weak_low,         # legacy (main-TF pivots) — не для UI
            # 🏁 Swing High/Low для UI: рівні + TradingView-назви, або None.
            'swing_levels': swing_levels,
            'show_swing_hl': sh_enabled,
            'swing_hl_tf': sh_tf,
            'klines_count': len(ohlc),
            'updated_at': int(time.time()),
        }
    
    def _build_trends(self, use_restart_fallback: bool = True) -> Dict[str, int]:
        """Compute the per-symbol trend dot map ({symbol: 1|-1|0}).

        When the HTF filter is active and a symbol has a clear HTF bias, the
        dot reflects the HTF direction (matches the chart and the alerts).
        Otherwise it falls back to the internal-structure trend from the live
        scan cache.

        When use_restart_fallback is True (UI/state path), symbols that haven't
        been freshly scanned yet this run reuse the trend persisted from the
        previous run, so the watchlist consensus has an immediate value after a
        restart instead of all-flat. When False (persistence path), only freshly
        computed values are returned so we never re-persist stale data as fresh.

        Caller must hold self._lock.
        """
        htf_settings = self.get_htf_settings()
        htf_active = htf_settings.get('enabled', False)
        trends = {}
        for sym in self._watchlist:
            effective = 0
            if htf_active:
                bias = self._htf_cache.get(sym, {}).get('bias', 'neutral')
                if bias == 'bull':
                    effective = 1
                elif bias == 'bear':
                    effective = -1
                # neutral → fall through to internal trend
            scanned = sym in self._cache
            if effective == 0:
                c = self._cache.get(sym)
                if c:
                    try:
                        effective = c.get('analysis', {}).get('internal', {}).get('trend', 0)
                    except:
                        effective = 0
            if effective == 0 and not scanned and use_restart_fallback:
                effective = self._trends_persisted.get(sym, 0)
            trends[sym] = effective
        return trends

    def get_state(self) -> Dict:
        with self._lock:
            htf_settings = self.get_htf_settings()
            htf_active = htf_settings.get('enabled', False)

            # Build per-symbol trend map (with restart fallback so the
            # watchlist consensus is populated immediately after a restart).
            trends = self._build_trends(use_restart_fallback=True)
            _vol_view, _vol_restored = self._vol_trends_view()

            # Per-symbol HTF biases
            htf_biases = {sym: dict(b) for sym, b in self._htf_cache.items()}
            
            # Per-symbol OB state (for watchlist colored star markers).
            # Only populated when the OB Filter is enabled — otherwise
            # the UI shouldn't show stars (would be visual noise when
            # filter isn't gating anything). Single batch DB query for
            # all watchlist symbols at the configured filter TF.
            ob_filter_enabled = self._settings.get('ob_filter_enabled', False)
            ob_filter_tf = self._settings.get('ob_filter_timeframe', '1h')
            ob_states = {}
            if ob_filter_enabled and self._watchlist:
                try:
                    from storage.db_operations import get_db
                    rows = get_db().get_smc_ob_states_bulk(
                        list(self._watchlist), ob_filter_tf)
                    # Flatten to compact dict — UI only needs bias and tag.
                    # Sending the full row would inflate /api/smc/state
                    # payload by ~400 bytes per symbol on every 10s poll.
                    for sym, row in rows.items():
                        ob_states[sym] = {
                            'bias': row.get('bias'),
                            'created_by_tag': row.get('created_by_tag'),
                        }
                except Exception as e:
                    # Don't fail the whole state call on a DB hiccup —
                    # UI just won't show stars this poll, refreshes next time
                    print(f"[SMC] ob_states fetch error: {e}")
            
            return {
                'running': self._running,
                'enabled': self._settings.get('enabled', True),
                'watchlist': list(self._watchlist),
                'watchlist_sources': {s: self._get_sources().get(s, 'manual')
                                      for s in self._watchlist},
                'tradeable': list(self._tradeable),
                'settings': dict(self._settings),
                'scan_count': self._scan_count,
                'errors': self._errors,
                'cached_symbols': list(self._cache.keys()),
                'trends': trends,
                'htf_filter_active': htf_active,
                'htf_biases': htf_biases,
                'ob_filter_enabled': ob_filter_enabled,
                'ob_filter_timeframe': ob_filter_tf,
                'ob_states': ob_states,
                # Volumized OB trend per symbol — flat map keyed by
                # symbol, value 'LONG'/'SHORT'/None. Watchlist table
                # renders a column from this. Small payload — single
                # token per symbol — so no need to gate by toggle.
                # ↻ Монети, ще не скановані цього запуску, показують останній
                # відомий тренд (`volumized_restored`) — лише показ.
                'volumized_trends': _vol_view,
                'volumized_restored': _vol_restored,
                'volumized_enabled': bool(self._settings.get('use_volumized_ob', True)),
                'volumized_timeframe': self._settings.get('volumized_timeframe', '1h'),
                # 🔎 ПРОЗОРІСТЬ VOB-алерту: останнє рішення по кожній монеті —
                # ЧОМУ сигнал пішов чи НЕ пішов (fired/stale/epoch/filtered/
                # first_sight/no_candidate/duplicate) з віком і деталями. Джерело
                # правди для UI/інфосайту «де ми втрачаємо сигнали».
                'vob_diag': {sym: dict(rec) for sym, rec in self._vob_diag.items()},
                'vob_alert_enabled': bool(self._settings.get('vob_alert_enabled', False)),
                # 💧 ПРОЗОРІСТЬ шляху «VOB + банер + таблиця 💧 Сканера»:
                # останнє рішення по монеті (signal/rejected/wait/in_trade/dup/
                # stale). Придушені стани в 🧾 Лог не пишуться (це СТАНИ), тож
                # «чому по монеті немає реакції» відповідає саме це поле.
                'liqvob_diag': {sym: dict(rec)
                                for sym, rec in self._liqvob_diag.items()},
                # 🆕 ПРОЗОРІСТЬ НОВОГО ТИПУ СИГНАЛУ «Новий OB»: останнє рішення
                # по монеті (`new`/`wait_htf`/`dedup`) + комбінація TF і причина.
                # ⚠️ Придушені стани у 🧾 Лог НЕ пишуться (це СТАНИ, а не
                # події — урок флуду VOB), тож відповідь на «чому по монеті
                # немає реакції» живе САМЕ тут.
                'ob_alert_diag': {sym: dict(rec)
                                  for sym, rec in self._ob_alert_diag.items()},
                'ob_alert_fired': {sym: dict(rec)
                                   for sym, rec in self._ob_alert_fired.items()},
                'ob_alert_enabled': bool(self._settings.get('ob_alert_enabled', True)),
                'ob_alert_signal': bool(self._settings.get('ob_alert_signal', False)),
                'pending_choch': {k: {'dir': v['dir'], 'level': v['level']}
                                   for k, v in self._pending_choch.items()},
                
                # === Dedup state (Pine "1 per trend") ===
                # Per-symbol record of the last-alerted direction. Three
                # possible states the UI surfaces as a pill in the watchlist:
                #
                #   not in dict      → "🔓 OPEN" (no signal fired yet — first
                #                       signal in either direction will alert)
                #   "LONG"           → "🟢 ↑ LONG fired" (next alert must be
                #                       SHORT to pass the dedup gate)
                #   "SHORT"          → "🔴 ↓ SHORT fired" (next must be LONG)
                #
                # The pill is rendered only when `deduplicate_signals: true`
                # in settings — otherwise every signal is alerted regardless
                # of prior state, so the pill carries no useful information.
                'dedup_state': dict(self._last_signal_dir),
                'dedup_enabled': bool(self._settings.get('deduplicate_signals', True)),
            }


# Singleton
_instance: Optional[SMCScanner] = None


def get_smc_scanner() -> Optional[SMCScanner]:
    return _instance


def init_smc_scanner(db=None, notifier=None) -> SMCScanner:
    global _instance
    if _instance is not None:
        _instance.stop()
    _instance = SMCScanner(db=db, notifier=notifier)
    return _instance
