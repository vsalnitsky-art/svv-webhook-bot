"""👤 ІНФОСАЙТ — ОСОБИСТА СТОРІНКА КОРИСТУВАЧА (вимоги 08.11).

Дослівно: «Це буде особиста сторінка кожного користувача окремо… Для кожного
користувача в базі має бути окрема збережена інформація… вигляд як у боті
WATCHLIST із своїм списком монет і графік…» + «Графік відобрази всі дані, що
на скріні… POC також нанеси на графік. Додай вибір таймфрейму в шапці
графіку, як на біржі, і вибір таймфреймів для OB і VOB.»

ГОЛОВНЕ ПРАВИЛО НАВАНТАЖЕННЯ: вартість НЕ росте з кількістю користувачів.
Графік складається з НЕЗАЛЕЖНИХ частин, кожна зі своїм TF і СПІЛЬНИМ кешем
на (частина, монета, TF):
- `bars`  — свічки графіка + структура CHoCH/BOS (той самий
  `detect_smc_structure`, що в боті) на TF графіка;
- `ob`    — Order Blocks (обидві сім'ї, `detect_order_blocks`) на TF OB,
  закриті бари → кеш до закриття бару;
- `vob`   — Volumized OB (`detect_volumized_obs` з параметрами сканера) на
  TF VOB, кеш до закриття бару (≤ `VOB_MAX_TTL`);
- `pd`    — Premium/Discount на `pd_zone_timeframe` сканера (лише монети поза
  ботом; для монет бота — `scanner.get_pd_pct`).
Монета бота + TF, що збігається з TF сканера → частина береться з ПАМ'ЯТІ
сканера (нуль запитів). Інакше частину рахує ОДИН фоновий потік
(`_worker`), і запит сторінки біржу НЕ чекає («⏳ рахується»). Навантаження =
кількість УНІКАЛЬНИХ (монета, TF), а не людей; частину, яку ніхто не просив
`IDLE_SEC`, більше не рахуємо (стеля `WANT_MAX`). POC — той самий
`compute_poc`, кеш на монету `POC_TTL`, рахує лише потік.

Особисті дані (список монет, обрана монета, TF графіка/OB/VOB) — у
`User.prefs['info']`, тобто в БД ОКРЕМО на кожного користувача.
"""
import json
import os
import sys
import threading
import time
from html import escape as _html_escape

IWL_MAX = 20                 # стеля особистого списку (вимога 08.11)
IWL_DEFAULT = ('BTCUSDT', 'ETHUSDT')
SWL_MAX = 20                 # 📈 21.12: стеля фондового списку (окремо від крипти)
# 1m/5m прибрано з графіка, 1m — з VOB (вимога 08.11: надто шумно і важко).
CHART_TFS = ('5m', '15m', '1h', '4h', '1d')   # 16.12: 30m прибрано   # 02.12: + 5m
OB_TFS = ('15m', '1h', '4h')
VOB_TFS = ('5m', '15m', '1h', '4h')
# 📈 HH / HL / LH / LL — свінг-структура на графіку кабінету (вимога 15.11):
# ті самі свінг-півоти `detect_smc_structure` (swing_size сканера), що дають
# swing-OB і High/Low; TF — свій, деф. вимкнено (новий шар).
HL_TFS = ('15m', '1h', '4h', '1d')
HL_TF_DEFAULT = '1h'
HL_SHOW = 40                 # скільки останніх півотів малюємо
OFF = 'off'
POC_TTL = 300.0              # спільний кеш POC на (монету, вікно, TF)
# ⚪ POC — СВОЇ параметри кабінету (вимога 08.11: «вибір POC параметрів, за
# замовчуванням 7 днів»). Ринок — як у бота (`poc_filter_market`).
POC_DAYS = (1, 2, 3, 5, 7, 14, 30)
POC_DAYS_DEFAULT = 7
POC_TFS = ('15m', '1h', '4h')
POC_TF_DEFAULT = '1h'
COIN_TTL = 3.0               # спільний кеш відповіді графіка (клієнт опитує кожні 5 с)
COIN_WAIT_TTL = 1.0          # 👥 23.12: відповідь «рахується» — спільна на 1 с (не рахуємо її для кожного)
OHLC_BARS = 2000             # скільки барів віддаємо на графік (02.12: було 400 — «урізаний графік»)
CHART_TAIL = 200             # повторні оновлення свічок — лише хвіст, історія з кешу
VOL_BARS = 400               # розклад обсягу (покупці/продавці) — останні N свічок
EVENTS_MAX = 80              # скільки останніх CHoCH/BOS малюємо
BARS_TTL = 10.0              # свічки графіка (живий бар); монети бота — напряму з його пам'яті
VOB_MAX_TTL = 300.0          # VOB рахується на живому барі — не рідше ніж раз на 5 хв
SHL_TTL = 120.0              # 🏁 High/Low: межі тягнуться за живим баром — раз на 2 хв
SETTLE_SEC = 3.0             # біржі треба кілька секунд, щоб віддати закритий бар
IDLE_SEC = 900.0             # ніхто не просив 15 хв → не рахуємо
WANT_MAX = 600               # стеля одночасно відстежуваних частин
RETRY_SEC = 120.0            # біржа не віддала / монети немає → повтор
OB_BARS = 700                # як у сканера (_update_smc_ob)
PD_BARS = 3000

_lock = threading.Lock()
_poc_cache = {}              # (SYM, днів, TF) → (ts, view|None)
_coin_cache = {}             # (SYM, tf, ob_tf, vob_tf) → (ts, payload)
_coin_wait = {}              # 👥 той самий ключ → (ts, payload «рахується»)
_comp = {}                   # (kind, SYM, tf) → {'data','at','until','err','err_at'}
_want = {}                   # (kind, SYM, tf) → коли востаннє просили
_poc_want = {}               # (SYM, днів, TF) → коли востаннє просили POC
_thread = None


# ── ЧИСТІ функції ─────────────────────────────────────────────────────────
def _sm():
    """📈 21.12: модуль фондових активів (без пакетного імпорту, як інші сусіди)."""
    try:
        from detection import stock_market as m
        return m
    except Exception:
        import importlib.util, os, sys
        m = sys.modules.get('detection.stock_market')
        if m is None:
            p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'detection', 'stock_market.py')
            spec = importlib.util.spec_from_file_location('detection.stock_market', p)
            m = importlib.util.module_from_spec(spec)
            sys.modules['detection.stock_market'] = m
            spec.loader.exec_module(m)
        return m


def is_stock(s):
    try:
        return _sm().is_stock(s)
    except Exception:
        return False


def swl_legacy(raw):
    """ЧИСТА: список Forex кабінету. Немає збереженого або там лише старі акції
    (`AAPL.US`, вкладку переведено на Forex 21.12) → стартовий набір (золото,
    срібло, пари з USD)."""
    if raw is None:
        return list(_sm().default_list())
    out = swl_norm(raw)
    if not out and any(str(x or '').upper().endswith('.US') for x in raw):
        return list(_sm().default_list())
    return out


def swl_norm(lst, cap=SWL_MAX):
    """ЧИСТА: список Forex кабінету — `<PAIR>.FX`, без дублів, стеля."""
    out = []
    for x in (lst or []):
        s = _sm().stock_norm(x)
        if s and s not in out:
            out.append(s)
        if len(out) >= cap:
            break
    return out


def norm_symbol(s):
    s = str(s or '').upper().strip().replace('/', '').replace('-', '').replace('_', '')
    if s and not s.endswith('USDT') and s.isalnum() and len(s) <= 12:
        s = s + 'USDT'
    return s


def valid_symbol(s):
    """Формат USDT-перпа (BTCUSDT, 1000PEPEUSDT). Наявність на біржі перевіряє
    перший розрахунок — монета, якої немає, отримає зрозумілу причину."""
    return bool(s) and s.endswith('USDT') and s.isalnum() and 6 <= len(s) <= 24


def norm_tf(v, allowed, default, allow_off=False):
    t = str(v or '').lower().strip()
    if allow_off and t == OFF:
        return OFF
    return t if t in allowed else default


def iwl_norm(lst, universe=None, cap=IWL_MAX):
    """Особистий список: верхній регістр, без дублів, стеля."""
    out, seen = [], set()
    uni = set(universe) if universe is not None else None
    for x in (lst or []):
        s = norm_symbol(x)
        if not valid_symbol(s) or s in seen:
            continue
        if uni is not None and s not in uni:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= cap:
            break
    return out


def pd_view(pct, premium_min, discount_max, tf):
    """{pct, zone: premium|discount|eq, tf} або None («ще не пораховано»)."""
    try:
        p = float(pct)
    except (TypeError, ValueError):
        return None
    zone = 'premium' if p >= float(premium_min) else (
        'discount' if p <= float(discount_max) else 'eq')
    return {'pct': round(p, 1), 'zone': zone, 'tf': str(tf or '').upper()}


def to_sec(t):
    try:
        t = float(t or 0)
    except (TypeError, ValueError):
        return 0
    return int(t // 1000) if t > 1e12 else int(t)


def bar_sec(tf):
    t = str(tf or '').lower()
    try:
        return int(t[:-1]) * {'m': 60, 'h': 3600, 'd': 86400}[t[-1]]
    except Exception:
        return 3600


def next_close(now, tf):
    b = bar_sec(tf)
    return (int(now // b) + 1) * b + SETTLE_SEC


OB_SHOW = {'swing': 3, 'internal': 5}   # скільки блоків сім'ї малювати
OB_OVERLAP_MAX = 0.7                     # перекриття з уже показаним → не малюємо


def _overlap_share(a_top, a_bot, b_top, b_bot):
    """ЧИСТА: частка перекриття двох цінових діапазонів (від МЕНШОГО з них)."""
    lo, hi = max(min(a_top, a_bot), min(b_top, b_bot)), min(max(a_top, a_bot), max(b_top, b_bot))
    span = min(abs(a_top - a_bot), abs(b_top - b_bot))
    if hi <= lo:
        return 0.0
    return 1.0 if span <= 0 else (hi - lo) / span


def ob_boxes(zones):
    """Знімок OB-сімей → бокси для графіка. Без дублів між сім'ями, не більше
    `OB_SHOW` найновіших на сімʼю і без блоків того самого боку, що майже
    повністю лежать в уже показаному (скрін 08.11: 4-5 боксів «OB 1H int»
    одне на одному в ±30 пунктах — графік ставав нечитабельним)."""
    out, seen = [], set()
    for fam in ('swing', 'internal'):
        n = 0
        for o in (zones or {}).get(fam) or []:
            if n >= OB_SHOW.get(fam, 5):
                break
            try:
                top, bot = float(o['bar_high']), float(o['bar_low'])
            except (KeyError, TypeError, ValueError):
                continue
            st = to_sec(o.get('bar_time'))
            key = (st, round(top, 10), round(bot, 10))
            if key in seen:
                continue
            seen.add(key)
            side = 'LONG' if o.get('bias') == 'BULLISH' else 'SHORT'
            if any(b['side'] == side and _overlap_share(top, bot, b['top'], b['bottom'])
                   >= OB_OVERLAP_MAX for b in out):
                continue
            n += 1
            out.append({'side': 'LONG' if o.get('bias') == 'BULLISH' else 'SHORT',
                        'top': top, 'bottom': bot, 'start': st, 'fam': fam,
                        'tag': str(o.get('created_by_tag') or '')})
    return out


def vob_boxes(zones):
    out = []
    for z in (zones or []):
        try:
            out.append({'side': 'LONG' if z.get('type') == 'Bull' else 'SHORT',
                        'top': float(z['top']), 'bottom': float(z['bottom']),
                        'start': to_sec(z.get('start_time_sec')),
                        'breaker': bool(z.get('breaker')), 'tf': str(z.get('tf') or '').upper(),
                        'volume': z.get('volume'), 'pct': z.get('pct'),
                        'hi_pct': z.get('hi_pct'), 'lo_pct': z.get('lo_pct')})
        except (KeyError, TypeError, ValueError):
            continue
    return out


VOB_CHOP_FLIPS = 2          # закриття перескочило зону туди-назад ≥ N разів → «пропиляна»


def vob_stale(v, ohlc):
    """Причина, чому VOB уже не відповідає ситуації (вимога 10.11), або ''.

    Лише ПОКАЗ кабінету — детектор і сигнали бота не чіпаємо.
    • `breaker` — детектор сам визнав зону знеціненою;
    • ціна вже ЗА зоною проти її сенсу (LONG — закриття нижче низу, SHORT —
      вище верху): детектор ще не встиг позначити breaker, а зона вже пробита;
    • «пропиляна»: після появи закриття перескакувало зону з одного боку на
      інший ≥ `VOB_CHOP_FLIPS` разів — рівень не тримає, ціна ходить крізь нього.
    """
    if v.get('breaker'):
        return 'breaker'
    try:
        top, bot = float(v['top']), float(v['bottom'])
    except (KeyError, TypeError, ValueError):
        return ''
    st = v.get('start') or 0
    after = [b for b in (ohlc or []) if (b.get('time') or 0) >= st]
    if not after:
        return ''
    last = float(after[-1]['close'])
    if v.get('side') == 'LONG' and last < bot:
        return 'below'
    if v.get('side') == 'SHORT' and last > top:
        return 'above'
    flips, prev = 0, None
    for b in after:
        c = float(b['close'])
        s = 1 if c > top else (-1 if c < bot else 0)
        if s == 0:
            continue
        if prev is not None and s != prev:
            flips += 1
        prev = s
    return 'chop' if flips >= VOB_CHOP_FLIPS else ''


def vob_fresh(boxes, ohlc):
    """VOB-бокси без тих, що вже не відповідають ситуації (`vob_stale`)."""
    return [v for v in (boxes or []) if not vob_stale(v, ohlc)]


def hl_points(pivots, n=HL_SHOW):
    """ЧИСТА: свінг-півоти → [{t, price, type, dir}] для HH/HL/LH/LL на графіку.
    Колір за напрямком структури: HH/HL — бичача (bull), LH/LL — ведмежа (bear)."""
    out = []
    for p in pivots or []:
        ty = str(p.get('type') or '').upper()
        if ty not in ('HH', 'HL', 'LH', 'LL'):
            continue
        try:
            out.append({'t': to_sec(p.get('t')), 'price': float(p['price']), 'type': ty,
                        'high': ty in ('HH', 'LH'),
                        'dir': 'bull' if ty in ('HH', 'HL') else 'bear'})
        except (KeyError, TypeError, ValueError):
            continue
    out.sort(key=lambda x: x['t'])
    return out[-int(n):]


def events_of(analysis, n=EVENTS_MAX):
    """CHoCH/BOS внутрішньої структури (як на графіку бота) → лінія від півота
    до бару пробою + мітка. Найновіші `n`."""
    out = []
    for e in ((analysis or {}).get('internal') or {}).get('events') or []:
        try:
            out.append({'from': to_sec(e.get('from_t')), 'to': to_sec(e.get('to_t')),
                        'level': float(e['level']), 'tag': str(e.get('tag') or ''),
                        'dir': 'bull' if e.get('dir') == 'bull' else 'bear'})
        except (KeyError, TypeError, ValueError):
            continue
    return out[-int(n):]


def merge_bars(prev, tail, n=OHLC_BARS):
    """ЧИСТА: історія `prev` + свіжий хвіст `tail` (той самий t → з хвоста),
    за часом, останні `n`. Хвіст не стикується з історією (розрив) → None
    (тоді тягнемо повну історію наново). `tail=None` → копія `prev`."""
    if not prev:
        return None
    if tail is None:
        return list(prev)[-int(n):]
    try:
        t_last = int(prev[-1].get('t'))
        t_first = min(int(k.get('t')) for k in tail)
    except (TypeError, ValueError, AttributeError):
        return None
    if t_first > t_last:
        return None
    m = {}
    for k in list(prev) + list(tail):
        try:
            m[int(k.get('t'))] = k
        except (TypeError, ValueError, AttributeError):
            continue
    return [m[t] for t in sorted(m)][-int(n):]


def ohlc_since(p, since):
    """ЧИСТА (02.12): відповідь графіка лише з НОВИМИ свічками.

    Браузер уже має історію і шле `since` = час своєї останньої ЗАКРИТОЇ свічки.
    Закриті свічки не змінюються, тож віддаємо лише свічки від `since` включно
    (вона сама — як точка зшивки) + `ohlc_tail`/`ohlc_n`. Немає такої свічки у
    вікні сервера (розрив, інший TF, стара історія) → повна відповідь (браузер
    перезбере історію). Спільний кеш НЕ змінюємо — повертаємо копію."""
    try:
        t0 = int(float(since))
    except (TypeError, ValueError):
        return p
    o = p.get('ohlc') if isinstance(p, dict) else None
    if t0 <= 0 or not o or not p.get('ok'):
        return p
    for i in range(len(o) - 1, -1, -1):
        tt = o[i].get('time')
        if tt == t0:
            return dict(p, ohlc=o[i:], ohlc_tail=t0, ohlc_n=len(o))
        if tt is not None and tt < t0:
            break
    return p


def ohlc_of(klines, n=OHLC_BARS):
    out = []
    for k in (klines or [])[-int(n):]:
        try:
            c = float(k.get('p', k.get('close', 0)))
            out.append({'time': to_sec(k.get('t')),
                        'open': float(k.get('o', c)), 'high': float(k.get('h', c)),
                        'low': float(k.get('l', c)), 'close': c,
                        'volume': bar_volume(k, c)})
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def bar_volume(k, close=None):
    """ЧИСТА: обсяг свічки в МОНЕТАХ (як TradingView): поле біржі `q`, інакше
    обіг $ / ціна закриття. Немає даних → 0."""
    try:
        q = float(k.get('q') or 0)
        if q > 0:
            return q
        c = float(close if close is not None else k.get('p', k.get('close', 0)) or 0)
        v = float(k.get('v') or 0)
        return (v / c) if (c > 0 and v > 0) else 0.0
    except (TypeError, ValueError, AttributeError):
        return 0.0


IMB_SHOW = 16               # скільки невідпрацьованих IMB малюємо (15.11: 12→16 — як у TV видно всю серію)
SBR_SHOW = 10               # 21.12: на графіку — лише ОСТАННІ N сигналів SBR (було 40)


IMB_MAX_FILLED = 100        # 15.11: як у TV — зону знімає лише ЗАКРИТТЯ за нею (детектор)
IMB_MIN_REST_ATR = 0.0      # 15.11: тонкі зони TV малює — не ховаємо


def _imb_atr(bars):
    """Останній ATR(14) барів графіка (та сама RMA, що в детекторі) або None."""
    try:
        from detection.imbalance import _atr, _close
        h = [float(b['h']) for b in bars]
        l = [float(b['l']) for b in bars]
        c = [_close(b) for b in bars]
        a = _atr(h, l, c)
        return next((x for x in reversed(a) if x), None)
    except Exception:
        return None


def imb_visible(z, atr):
    """ЧИСТА: чи малювати IMB. КАЛІБРОВКА 15.11 «як у TradingView»: зону
    відпрацьовано лише коли бар ЗАКРИВСЯ за нею — це вирішує детектор
    (`mitigation='close'`), тож тут лишилась тільки перевірка коректності
    (верх вище низу). Колишні пороги «≥80% заповнено» / «залишок < 0.25·ATR»
    ховали зони, які TV показує (проколоті ґнотом, тонкі)."""
    try:
        if float(z.get('filled_pct') or 0) > IMB_MAX_FILLED:
            return False
        rest = float(z['top']) - float(z['bottom'])
    except (KeyError, TypeError, ValueError):
        return False
    if atr and IMB_MIN_REST_ATR and rest < IMB_MIN_REST_ATR * float(atr):
        return False
    return rest > 0


IMB_BARS = 1500             # історія для Pine-фільтра розміру (1000-барний максимум)
_imb_split = {}             # (SYM, tf, t_ms) → (bull, bear) — закрита свічка не змінюється
_IMB_SPLIT_CAP = 4000
BB_KLINE_URL = 'https://api.bybit.com/v5/market/kline'


def sub_base_interval(sub_min):
    """Делегат `detection.imbalance.sub_base_interval` (одне джерело з ⚠ аномаліями)."""
    from detection.imbalance import sub_base_interval as _f
    return _f(sub_min)


def group_subbars(bars, base_min, sub_min, t0_ms):
    """Делегат `detection.imbalance.group_subbars`."""
    from detection.imbalance import group_subbars as _f
    return _f(bars, base_min, sub_min, t0_ms)


def _imb_sub_split(sym, tf, t_ms):
    """Розклад обсягу середньої свічки за ПІДСВІЧКАМИ — як
    request.security_lower_tf у Pine (TF/10). Кеш назавжди (свічка закрита)."""
    key = (sym, tf, int(t_ms))
    if key in _imb_split:
        return _imb_split[key]
    if is_stock(sym):
        return None                       # 📈 підсвічок біржі для акцій немає → Pine-фолбек
    from detection.imbalance import pine_sub_minutes, split_from_subbars
    bs = bar_sec(tf)
    sub = pine_sub_minutes(bs)
    base = sub_base_interval(sub)
    try:
        from detection.market_data import get_market_data
        md = get_market_data()
        r = md._session.get(BB_KLINE_URL, params={
            'category': 'linear', 'symbol': sym, 'interval': str(base),
            'start': int(t_ms), 'end': int(t_ms) + bs * 1000 - 1, 'limit': 1000}, timeout=10)
        rows = (r.json().get('result') or {}).get('list') or [] if r.status_code == 200 else []
        bars = [{'t': int(x[0]), 'o': float(x[1]), 'p': float(x[4]), 'v': float(x[5])}
                for x in rows if int(t_ms) <= int(x[0]) < int(t_ms) + bs * 1000]
    except Exception:
        bars = []
    if len(bars) < 2:
        return None                       # Pine-фолбек (частка за закриттям)
    sp = split_from_subbars(group_subbars(bars, base, sub, int(t_ms)))
    if len(_imb_split) > _IMB_SPLIT_CAP:
        _imb_split.clear()
    _imb_split[key] = sp
    return sp


# ── 📊 ОБСЯГ: покупці / продавці в кожній свічці (16.11) ──────────────────
# Історія: обсяг свічки розкладається за ПІДСВІЧКАМИ Bybit (зелена підсвічка →
# покупці, червона → продавці) — той самий метод, що «Volume Delta» у
# TradingView і що вже дає відсотки IMB (`split_from_subbars`). Живу свічку
# браузер уточнює СПРАВЖНІМИ угодами (publicTrade Bybit, сторона тейкера).
# На 15m / 30m / 1h підсвічка = TF/10 (як у Pine → число збігається з IMB);
# на 4h / 1d — крупніша, щоб перше заповнення не коштувало десятків запитів.
VOL_SUB_MIN = {'4h': 15, '1d': 60}
VOL_TTL = 30.0               # жива свічка: оновлення розкладу
VOL_PAGE = 1000              # барів Bybit на запит
VOL_PAGES_PER_PASS = 4       # запитів за один прохід потоку (найновіші бари — першими)


def vol_sub_plan(tf):
    """ЧИСТА: (підсвічка хв, базовий інтервал Bybit хв) для TF графіка."""
    t = str(tf or '').lower()
    sub = VOL_SUB_MIN.get(t)
    if not sub:
        from detection.imbalance import pine_sub_minutes
        sub = pine_sub_minutes(bar_sec(t))
    return int(sub), int(sub_base_interval(int(sub)))


def _sig6(x):
    try:
        return float('%.6g' % float(x))
    except (TypeError, ValueError):
        return 0.0


def vol_split_rows(rows, tf, sub, base):
    """ЧИСТА: бари `base` хв → {t свічки графіка (сек): (покупці, продавці)}."""
    from detection.imbalance import split_from_subbars
    bs = bar_sec(tf)
    groups = {}
    for r in rows or []:
        try:
            groups.setdefault(int(r['t']) // 1000 // bs * bs, []).append(r)
        except (KeyError, TypeError, ValueError):
            continue
    out = {}
    for t, g in groups.items():
        b, s = split_from_subbars(group_subbars(g, base, sub, t * 1000))
        out[t] = (_sig6(b), _sig6(s))
    return out


def vol_step(prev, tf, now, fetch, pages=VOL_PAGES_PER_PASS, bars=VOL_BARS, page=VOL_PAGE):
    """Один прохід розкладу обсягу. `fetch(base_min, end_ms)` → до `page`
    найновіших барів Bybit із t ≤ end_ms ([{t, o, p, v}], будь-який порядок).
    Заповнює ВІД НАЙНОВІШИХ: спершу жива свічка і свіжі закриті, далі історія
    вглиб — не більше `pages` запитів за прохід. Уже пораховані закриті свічки
    не перезапитуються (свічка закрита → розклад остаточний).
    → {'sub', 'sp': {t: (b, s)}, 'lo', 'hi', 'live': {t, b, s, asof}, 'done'}."""
    bs = bar_sec(tf)
    sub, base = vol_sub_plan(tf)
    t_live = int(now // bs) * bs
    t_from = t_live - (int(bars) - 1) * bs
    prev = prev or {}
    sp, lo, hi = {}, None, None
    if prev.get('sub') == sub and prev.get('lo') is not None and prev.get('hi') is not None \
            and int(prev['hi']) > t_from:
        lo, hi = max(int(prev['lo']), t_from), int(prev['hi'])
        sp = {int(t): tuple(v) for t, v in (prev.get('sp') or {}).items() if lo <= int(t) < hi}
    budget = [max(1, int(pages))]

    def fill(end_ms, floor_s):
        """Сторінки вниз від end_ms до межі floor_s. → (рядки, досягнута межа сек)."""
        rows, reached = [], None
        while budget[0] > 0:
            budget[0] -= 1
            pg = [r for r in (fetch(base, int(end_ms)) or []) if r.get('t') is not None]
            if not pg:
                return rows, floor_s                    # глибшої історії немає
            oldest = min(int(r['t']) for r in pg)
            if oldest <= floor_s * 1000 or len(pg) < page:
                rows += [r for r in pg if int(r['t']) >= floor_s * 1000]
                return rows, floor_s
            cut = -(-oldest // (bs * 1000)) * bs        # перша ПОВНІСТЮ покрита свічка
            if cut * 1000 > end_ms:
                return rows, floor_s                    # сторінка не вміщає й однієї свічки
            rows += [r for r in pg if int(r['t']) >= cut * 1000]
            reached, end_ms = cut, cut * 1000 - 1
        return rows, reached

    now_ms = int(now * 1000)
    live = prev.get('live') if (prev.get('live') or {}).get('t') == t_live else None
    # А) жива свічка + нові закриті (від «зараз» униз до вже покритого)
    rows, reached = fill(now_ms, hi if hi is not None else t_from)
    if reached is not None:
        got = vol_split_rows(rows, tf, sub, base)
        lv = got.pop(t_live, None)
        live = {'t': t_live, 'b': (lv or (0.0, 0.0))[0], 's': (lv or (0.0, 0.0))[1], 'asof': now_ms}
        if hi is None or reached > hi:                  # старе покриття не дістали → нове
            sp, lo = {}, reached
        sp.update({t: v for t, v in got.items() if t < t_live})
        hi = t_live
        # Б) історія вглиб, поки є бюджет запитів
        if lo > t_from and budget[0] > 0:
            rows, reached = fill(lo * 1000 - 1, t_from)
            if reached is not None:
                sp.update({t: v for t, v in vol_split_rows(rows, tf, sub, base).items()
                           if reached <= t < lo})
                lo = reached
    if lo is None:
        return {'sub': sub, 'sp': {}, 'lo': None, 'hi': None, 'live': None, 'done': False}
    return {'sub': sub, 'sp': sp, 'lo': lo, 'hi': hi, 'live': live, 'done': lo <= t_from}


def vol_view(data, ohlc):
    """ЧИСТА: розклад → на графік: `m` = [[t, покупці, продавці], …] лише для
    свічок графіка; `live` — жива свічка на момент `asof` (далі її веде браузер
    справжніми угодами); `fill` — історія ще дозаповнюється."""
    if not data or data.get('lo') is None:
        return None
    sp = data.get('sp') or {}
    m = []
    for b in ohlc or []:
        v = sp.get(b.get('time'))
        if v and (v[0] > 0 or v[1] > 0):
            m.append([b['time'], v[0], v[1]])
    return {'sub': data.get('sub'), 'm': m, 'live': data.get('live'),
            'fill': not data.get('done')}


def _vol_fetch(md):
    def fetch(base, end_ms):
        r = md._session.get(BB_KLINE_URL, params={
            'category': 'linear', 'symbol': fetch.sym, 'interval': str(int(base)),
            'end': int(end_ms), 'limit': VOL_PAGE}, timeout=10)
        if r.status_code != 200:
            raise ValueError('біржа не віддала підсвічки (HTTP %s)' % r.status_code)
        rows = (r.json().get('result') or {}).get('list') or []
        return [{'t': int(x[0]), 'o': float(x[1]), 'p': float(x[4]), 'v': float(x[5])}
                for x in rows]
    return fetch


def imb_of(klines, tf, now=None, sym=None, hist=None):
    """📐 IMB = «PRO Volumatic FVG» Pine-скрипту користувача (15.11, 1:1):
    той самий покроковий прогін (фільтр розміру від 1000-барного максимуму,
    мітигація закриттям, видалення накладок, ≤10 зон), відсотки — з підсвічок
    TF/10 (кеш `_imb_split`, тягне фоновий потік). `hist` — закриті бари
    глибокої історії (частина 'imb'); `klines` — бари графіка з живим."""
    try:
        from detection.imbalance import detect_volfvg
    except Exception:
        return []
    bars = [k for k in (hist or []) if k.get('t') is not None]
    tail = [k for k in (klines or []) if k.get('t') is not None]
    if bars and tail:
        last = int(bars[-1]['t'])
        bars = bars + [k for k in tail if int(k['t']) > last]
    elif not bars:
        bars = tail

    def _split(t):
        return _imb_split.get((sym, tf, int(t))) if sym else None
    out = []
    for z in detect_volfvg(bars, split=_split):
        out.append({'side': z['side'], 'top': z['top'], 'bottom': z['bottom'],
                    'start': z['t'], 'filled_pct': 0, 'vol': z.get('vol'),
                    'pct': z.get('pct'), 'sell_pct': z.get('sell_pct'),
                    'buy_pct': z.get('buy_pct'), 'approx': z.get('approx')})
    return out


SBR_TFS = ('1h', '4h')       # SBR — TF рушія бота («останній сигнал» у шапці графіка)
# 🔔 02.12 (ЗАМІЩУЄ 16.11/17.11): вибір SBR на інфосайті — ЛИШЕ 1H і 4H, і для
# особистих підписок WATCHLIST, і для графіка. Сигнали обраного TF стають на
# свічку графіка будь-якого TF (snapSec), інший TF рахує фоновий потік.
# 🔔 15.12: особисті підписки — ще й 15M (лише сигнали Score = 100%, те саме правило,
# що на графіку: `SBR_MIN_SCORE`).
SBR_SUB_TFS = ('15m',) + SBR_TFS
SBR_CHART = '1h'             # дефолт вибору SBR на графіку
SBR_CHART_TFS = ('15m',) + SBR_TFS
# 🔔 02.12 (друга правка): 15m повернуто ЛИШЕ для графіка і ЛИШЕ сигнали Score = 100%.
SBR_MIN_SCORE = {'15m': 100.0}


def sbr_tf_norm(v):
    """ЧИСТА: TF сигналів SBR на графіку → '15m' / '1h' / '4h' (старі 'chart'/інші → 1h)."""
    t = str(v or '').lower()
    return t if t in SBR_CHART_TFS else SBR_CHART


VSV_MARK_SHOW = 60           # 🔷 фірмових міток VSV на графіку — найсвіжіші N


def vsv_marks(sigs, tf, min_score, now=None):
    """ЧИСТА: 🔷 фірмові сигнали VSV із сигналів SBR — ТЕ САМЕ правило, що
    `vsv_signal.vsv_pick` (Score ≥ порогу, бік LONG/SHORT). Без Score / Ризику
    (вимога 02.12: картка VSV — бік, час і «зміни потребують уваги», без рівнів)."""
    b = bar_sec(tf)
    out = []
    for x in sigs or []:
        try:
            sc = float(x.get('score'))
        except (TypeError, ValueError):
            continue
        if sc + 1e-6 < float(min_score) or x.get('side') not in ('LONG', 'SHORT'):
            continue
        out.append({'side': x['side'], 't': to_sec(x.get('t')), 'ct': sig_close_sec(x, b),
                    'n': x.get('n'),
                    'tf': str(tf).upper(), 'vsv': True})
    return out[-VSV_MARK_SHOW:]


def vsv_chart_cfg():
    """Монета / TF / поріг фірмового сигналу — з налаштувань рушія SBR (лише памʼять)."""
    try:
        from detection.vsv_signal import vsv_cfg
        from detection.sbr_signals import get_sbr_engine
        eng = get_sbr_engine()
        return vsv_cfg(eng.get_settings() if eng else None)
    except Exception:
        return None


def sbr_of(klines, tf, now=None):
    """🔔 Сигнали Session Band Reversal на ЗАКРИТИХ барах — той самий
    `sbr_signals.compute_signals`, що рушій бота (1H/4H) і Telegram.
    Будь-який TF (вимога 16.11 скасувала «лише 1H / 4H» від 09.11)."""
    try:
        from detection.sbr_signals import compute_signals, closed_bars
    except Exception:
        return []
    now = time.time() if now is None else now
    b = bar_sec(tf)
    cb = closed_bars(klines or [], b, now)
    out = []
    ms = SBR_MIN_SCORE.get(str(tf).lower())
    sigs = compute_signals(cb, b)
    if ms is not None:                    # 15m — лише «чіткі» сигнали Score = 100%
        sigs = [x for x in sigs if float(x.get('score') or 0) >= ms - 1e-6]
    sigs = sbr_score_filter(sigs, tf)      # 🎚 діапазон Score 1H / 4H із налаштувань бота
    for x in sigs[-SBR_SHOW:]:
        out.append({'side': x['side'], 't': to_sec(x['t']), 'ct': sig_close_sec(x, b), 'n': x.get('n'),
                    'trigger': x.get('trigger'), 'score': x.get('score'),
                    'risk': x.get('risk'), 'sl': x.get('sl'),
                    'time_kyiv': x.get('time_kyiv'), 'tf': str(tf).upper()})
    return out


def sig_of(payload):
    o = payload.get('ohlc') or []
    last = o[-1] if o else {}
    ev = payload.get('events') or [{}]
    return '|'.join(str(x) for x in (
        payload.get('tf'), payload.get('ob_tf'), payload.get('vob_tf'), payload.get('hl_tf'),
        len(payload.get('hl') or []), ((payload.get('hl') or [{}])[-1]).get('t'),
        len(o), last.get('time'), last.get('close'),
        len(payload.get('ob') or []), (payload.get('ob') or [{}])[0].get('start'),
        len(payload.get('vob') or []), (payload.get('vob') or [{}])[0].get('start'),
        len(payload.get('events') or []), ev[-1].get('to'),
        len(payload.get('imb') or []), sum(round(float(z.get('top') or 0), 8) for z in payload.get('imb') or []),
        sum(round(float(z.get('bottom') or 0), 8) for z in payload.get('imb') or []),
        len(payload.get('sbr') or []), ((payload.get('sbr') or [{}])[-1]).get('t'),
        len(payload.get('vsv_sig') or []), ((payload.get('vsv_sig') or [{}])[-1]).get('t'),
        (payload.get('pd') or {}).get('pct'), (payload.get('poc') or {}).get('poc'),
        ((payload.get('shl') or {}).get('high') or {}).get('price'),
        ((payload.get('shl') or {}).get('low') or {}).get('price'),
        *[((payload.get('sbr_last') or {}).get(t) or {}).get('t') for t in SBR_TFS],
        len((payload.get('vsplit') or {}).get('m') or []) if payload.get('vsplit') else '-',
        payload.get('shl_tf'), len(payload.get('anom_sig') or []),
        ((payload.get('anom_sig') or [{}])[-1]).get('t'),
        # 22.12: стан «рахується» — інакше перехід «рахується → готово, блоків
        # немає» мав би той самий підпис і сторінка не дізналась би про нього
        ','.join(k for k in COIN_WAIT_KEYS if payload.get(k))))


# 22.12: прапорці «частина ще рахується» відповіді графіка
COIN_WAIT_KEYS = ('ob_wait', 'vob_wait', 'hl_wait', 'sbr_wait', 'vsv_wait', 'vol_wait')
# знімок «рахується» у веб-сервері живе стільки, а не повний період графіка
COIN_WAIT_SNAP_AGE = 2.0


def coin_waiting(payload):
    """ЧИСТА: відповідь графіка ще неповна (немає свічок або частина рахується)."""
    if not isinstance(payload, dict):
        return False
    if not payload.get('ohlc'):
        return True
    return any(payload.get(k) for k in COIN_WAIT_KEYS)


def due(kind, rec, now):
    """ЧИСТА: чи пора перерахувати частину."""
    rec = rec or {}
    if rec.get('err') and now - float(rec.get('err_at') or 0) < RETRY_SEC:
        return False
    if not rec.get('at'):
        return True
    if kind == 'bars':
        return now - float(rec['at']) >= BARS_TTL
    return now >= float(rec.get('until') or 0)


# ── Доступ до бота (лише памʼять) ─────────────────────────────────────────
def _scanner():
    try:
        from detection.smc_scanner import get_smc_scanner
        return get_smc_scanner()
    except Exception:
        return None


def universe(sc=None):
    sc = sc or _scanner()
    try:
        return [str(s).upper() for s in (sc.get_watchlist() or [])] if sc else []
    except Exception:
        return []


def _in_bot(sc, sym):
    return sym in set(universe(sc))


def defaults(sc):
    st = getattr(sc, '_settings', {}) or {}
    try:
        tf = sc.get_timeframe()
    except Exception:
        tf = '15m'
    return {'tf': norm_tf(tf, CHART_TFS, '15m'),
            'ob_tf': norm_tf(st.get('ob_filter_timeframe'), OB_TFS, '1h'),
            'vob_tf': (norm_tf(st.get('volumized_timeframe'), VOB_TFS, '5m')
                       if st.get('use_volumized_ob', True) else OFF)}


def _bot_part(sc, kind, sym, tf):
    """Частина з ПАМ'ЯТІ сканера, коли монета в боті й TF збігається. None →
    сканер цю частину на цьому TF не рахує."""
    if not _in_bot(sc, sym):
        return None
    st = sc._settings
    if kind == 'bars':
        try:
            if tf != str(sc.get_timeframe()).lower():
                return None
        except Exception:
            return None
        with sc._lock:
            c = sc._cache.get(sym)
        if not c or not c.get('klines'):
            return None
        return {'kl': c['klines'], 'events': events_of(c.get('analysis'))}
    if kind == 'ob':
        if tf != str(st.get('ob_filter_timeframe', '1h')).lower():
            return None
        with sc._lock:
            z = dict((getattr(sc, '_ob_zones', {}) or {}).get(sym) or {})
        return {'zones': z} if z else None
    if kind == 'vob':
        if not st.get('use_volumized_ob', True) or tf != str(st.get('volumized_timeframe', '')).lower():
            return None
        vp = info_vob_params(st)
        if vp['own']:                 # свої параметри інфосайту → рахує фоновий потік
            return None
        try:
            return {'vz': sc._volumized_zones(sym), 'pk': vp['pk']}
        except Exception:
            return None
    return None


# 📦 Volumized OB — ОКРЕМІ параметри для графіка інфосайту (блок
# «📦 Volumized OB · інфосайт» у налаштуваннях бота). Ключ не задано → береться
# значення блоку бота «📦 Volumized OB Trend» (стара поведінка без міграції).
INFO_VOB_KEYS = (('swing', 'swing_length', 10), ('end', 'ob_end_method', 'Wick'),
                 ('atr', 'max_atr_mult', 3.5), ('zone', 'zone_count', 'Low'),
                 ('combine', 'combine_obs', True))


def info_vob_params(st):
    """ЧИСТА: {on, swing, end, atr, zone, combine, own, pk}. `own` — параметри
    інфосайту відрізняються від ботових (пам'ять сканера тоді не годиться);
    `pk` — підпис параметрів (кеш, порахований іншими, не показуємо)."""
    st = st or {}
    out, own = {}, False
    for k, name, d in INFO_VOB_KEYS:
        bot = st.get('volumized_' + name, d)
        v = st.get('info_vob_' + name)
        if v is None:
            v = bot
        out[k] = v
        own = own or v != bot
    try:
        out['swing'] = max(3, int(out['swing']))
    except (TypeError, ValueError):
        out['swing'] = 10
    try:
        out['atr'] = max(0.1, min(50.0, float(out['atr'])))
    except (TypeError, ValueError):
        out['atr'] = 3.5
    out['combine'] = bool(out['combine'])
    out['on'] = st.get('info_vob_enabled') is not False
    out['own'] = own
    out['pk'] = '%s|%s|%s|%s|%s' % (out['swing'], out['end'], out['atr'], out['zone'],
                                    int(out['combine']))
    return out


def _engine_sbr_last(sym, tf):
    """🔔 Останній сигнал SBR із ПАМ'ЯТІ рушія бота (той самий, що блок
    🔔 VSV-SBR і Telegram). None → рушій монету на цьому TF не веде."""
    try:
        from detection.sbr_signals import get_sbr_engine
        eng = get_sbr_engine()
        snap = (eng.snaps(sym) or {}).get(tf) if eng else None
    except Exception:
        return None
    if not snap:
        return None
    return {'sig': sbr_last_view(snap.get('last'), tf)}


def sig_close_sec(sig, b=0):
    """ЧИСТА: момент СПРАЦЮВАННЯ сигналу (закриття його бару), epoch с.
    Саме його показуємо в картці/бейджі — той самий момент, коли сигнал іде в
    Telegram (вимога 10.11). Немає `close_t` → відкриття бару + тривалість."""
    try:
        ct = float(sig.get('close_t') or 0)
    except (TypeError, ValueError):
        ct = 0
    if ct > 0:
        return to_sec(ct)
    t = to_sec(sig.get('t'))
    return t + int(b or 0) if t else 0


SBR_RETRY_SEC = 5.0          # 21.12: біржа ще не віддала закритий бар → перепитати


def sbr_ttl(klines, tf, now):
    """Скільки тримати сигнали SBR / VSV у кеші графіка. Біржа вже віддала
    останній закритий бар → до наступного закриття (як і було); ще НЕ віддала
    (запит у перші секунди після закриття) → перепитати за `SBR_RETRY_SEC`,
    як робить рушій. Без цього графік годину жив без сигналу, що вже пішов у TG."""
    try:
        from detection.sbr_signals import closed_confirmed
        ok = closed_confirmed(klines or [], bar_sec(tf), now)
    except Exception:
        ok = True
    return next_close(now, tf) + SETTLE_SEC if ok else now + SBR_RETRY_SEC


def sbr_score_filter(sigs, tf, settings=None):
    """🎚 21.12: сигнали SBR лише в діапазоні Score свого TF (1H / 4H) — ТЕ САМЕ
    правило `sbr_signals.score_ok`, що в рушії (книга, TG, вихід). `settings`
    None → налаштування рушія; рушія немає → дефолти (4H 70…100)."""
    try:
        from detection import sbr_signals as _sb
    except Exception:
        return list(sigs or [])
    if settings is None:
        try:
            eng = _sb.get_sbr_engine()
            settings = eng.get_settings() if eng else {}
        except Exception:
            settings = {}
    return [x for x in (sigs or []) if _sb.score_ok(tf, (x or {}).get('score'), settings)]


def sbr_last_view(sig, tf):
    """ЧИСТА: останній сигнал SBR → поля для бейджа кабінету."""
    if not sig or not sig.get('trigger'):
        return None
    return {'side': sig.get('side'), 't': to_sec(sig.get('t')),
            'ct': sig_close_sec(sig, bar_sec(tf)), 'n': sig.get('n'),
            'trigger': float(sig['trigger']), 'score': sig.get('score'),
            'time_kyiv': sig.get('time_kyiv'), 'tf': str(tf).upper()}


def sbr_move(side, trigger, price):
    """ЧИСТА: рух ціни від ціни сигналу (Trigger) до поточної, % → {pct, fav}.
    fav=True — ціна пішла В БІК сигналу (LONG угору, SHORT униз)."""
    try:
        tr, px = float(trigger), float(price)
    except (TypeError, ValueError):
        return None
    if tr <= 0 or px <= 0:
        return None
    pct = (px - tr) / tr * 100.0
    fav = pct > 0 if side == 'LONG' else (pct < 0 if side == 'SHORT' else None)
    if abs(pct) < 1e-9:
        fav = None
    return {'pct': round(pct, 3), 'fav': fav}


def _get(key):
    with _lock:
        return dict(_comp.get(key) or {})


def _kick():
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_worker, name='info-portal', daemon=True)
        _thread.start()


# ⚡ 22.12: «ШВИДКА СМУГА». Частина, яку щойно попросили і яку ще НІКОЛИ не
# рахували (увімкнули VOB / OB, відкрили нову монету чи TF), рахує ОКРЕМИЙ потік —
# одразу, а не після проходу основного потоку по всіх частинах усіх монет (той
# прохід з оновленнями FVG / обсягу / SBR триває десятки секунд). Ті самі функції
# й параметри; одна частина ніколи не рахується двома потоками (`_inflight`).
_inflight = set()
_fresh_evt = threading.Event()
_fresh_thread = None
FRESH_IDLE_SEC = 30.0


def fresh_keys(want_map, comp, inflight, now=None):
    """ЧИСТА: частини, які ще жодного разу не пораховано (без даних і без
    свіжої помилки), не в роботі; спершу свічки, далі — у порядку запиту."""
    now = time.time() if now is None else now
    out = []
    for k, t in (want_map or {}).items():
        if k in inflight:
            continue
        rec = (comp or {}).get(k) or {}
        if rec.get('at'):
            continue
        if rec.get('err') and now - float(rec.get('err_at') or 0) < RETRY_SEC:
            continue
        out.append((0 if k[0] == 'bars' else 1, float(t or 0), k))
    out.sort(key=lambda x: (x[0], x[1]))
    return [k for _a, _b, k in out]


def _part_run(sc, key):
    """Порахувати одну частину (ті самі `_compute`); не двома потоками разом."""
    kind, sym, tf = key
    with _lock:
        if key in _inflight:
            return
        _inflight.add(key)
    try:
        if (_engine_sbr_last(sym, tf) if kind == 'sbrlast'
                else _bot_part(sc, kind, sym, tf)) is not None:
            return                        # бот уже веде цю частину
        if not due(kind, _get(key), time.time()):
            return
        try:
            data, until = _compute(sc, kind, sym, tf)
            upd = {'data': data, 'at': time.time(), 'until': until, 'err': ''}
        except Exception as e:
            upd = {'err': str(e)[:160], 'err_at': time.time()}
        with _lock:
            if key in _want:
                _comp.setdefault(key, {}).update(upd)
                _coin_drop(sym)
    finally:
        with _lock:
            _inflight.discard(key)


def _fresh_worker():
    global _fresh_thread
    idle = time.time()
    while True:
        try:
            _fresh_evt.wait(2.0)
            _fresh_evt.clear()
            sc = _scanner()
            if sc is None:
                time.sleep(2)
                continue
            while True:
                with _lock:
                    ks = fresh_keys(_want, _comp, _inflight)
                if not ks:
                    break
                idle = time.time()
                _part_run(sc, ks[0])
            if time.time() - idle > FRESH_IDLE_SEC:
                with _lock:
                    if not _fresh_evt.is_set():
                        _fresh_thread = None
                        return
        except Exception as e:
            print(f"[INFO] portal fresh lane: {e}")
            time.sleep(2)


def _kick_fresh():
    global _fresh_thread
    _fresh_evt.set()
    if _fresh_thread is None or not _fresh_thread.is_alive():
        _fresh_thread = threading.Thread(target=_fresh_worker, name='info-portal-fresh', daemon=True)
        _fresh_thread.start()


def want(key):
    """Сторінка попросила частину → поставити в роботу (без чекання)."""
    with _lock:
        if key not in _want and len(_want) >= WANT_MAX:
            return False
        _want[key] = time.time()
        _kick()
        if not (_comp.get(key) or {}).get('at'):
            _kick_fresh()                 # ⚡ ще не рахували → швидка смуга
    return True


def poc_norm(days=None, tf=None):
    """ЧИСТА: параметри POC кабінету → (днів, TF) з дозволених значень."""
    try:
        d = int(float(days))
    except (TypeError, ValueError):
        d = POC_DAYS_DEFAULT
    if d not in POC_DAYS:
        d = POC_DAYS_DEFAULT
    t = str(tf or '').lower()
    return d, (t if t in POC_TFS else POC_TF_DEFAULT)


def poc_unwant(sym):
    """POC вимкнено на графіку (16.12) → фоновий потік більше не рахує POC цієї
    монети (до наступного вмикання)."""
    with _lock:
        for k in [k for k in _poc_want if k and k[0] == sym]:
            _poc_want.pop(k, None)


def sbr_unwant(sym):
    """🔔 SBR вимкнено на графіку (21.12) → фоновий потік не рахує для цієї
    монети сигнали SBR, «останній сигнал» і мітки VSV (до наступного вмикання)."""
    with _lock:
        for k in [k for k in _want if k and k[0] in ('sbr', 'sbrlast', 'vsv') and k[1] == sym]:
            _want.pop(k, None)


def poc_want(sym, days=None, tf=None):
    key = (sym,) + poc_norm(days, tf)
    with _lock:
        if key in _poc_want or len(_poc_want) < WANT_MAX:
            _poc_want[key] = time.time()
            _kick()


def part(sc, kind, sym, tf):
    """(дані|None, помилка). Пам'ять сканера, інакше спільний кеш + фоновий потік."""
    d = _engine_sbr_last(sym, tf) if kind == 'sbrlast' else _bot_part(sc, kind, sym, tf)
    if d is not None:
        return d, ''
    key = (kind, sym, tf)
    want(key)
    rec = _get(key)
    return rec.get('data'), rec.get('err') or ''


# ── 🛰 Фоновий розрахунок — ТИМИ САМИМИ функціями й параметрами ──────────
def _compute(sc, kind, sym, tf):
    from detection.market_data import get_market_data
    md = get_market_data()
    st = sc._settings
    isize = sc.get_internal_size()
    ssize = int(st.get('swing_size', 50))
    now = time.time()
    if kind == 'bars':
        from detection.smc_structure import detect_smc_structure
        _pd = _get(('bars', sym, tf)).get('data') or {}
        prev = _pd.get('kl') if _pd.get('deep') == OHLC_BARS else None
        kl = merge_bars(prev, None, OHLC_BARS)
        if kl and len(prev) >= 20:
            # 02.12: глибока історія вже є — дотягуємо лише хвіст (1 запит замість 2-3)
            tail = md.fetch_klines(sym, limit=CHART_TAIL, interval=tf)
            kl = merge_bars(prev, tail, OHLC_BARS) if tail else None
        if not kl or not prev or len(prev) < 20:
            kl = md.fetch_klines(sym, limit=OHLC_BARS, interval=tf)
        if not kl or len(kl) < 20:
            raise ValueError('монету не знайдено на біржі (немає барів)')
        an = detect_smc_structure(kl, internal_size=isize, swing_size=ssize)
        return {'kl': kl, 'events': events_of(an), 'deep': OHLC_BARS}, now + BARS_TTL
    if kind == 'imb':
        # 📐 Глибока історія для Pine-фільтра + розклад обсягу живих зон.
        from detection.imbalance import detect_volfvg
        hk = md.fetch_klines(sym, limit=IMB_BARS, interval=tf)
        if not hk or len(hk) < 20:
            raise ValueError('немає барів ' + tf.upper())
        bs = bar_sec(tf)
        hk = [k for k in hk if (int(k['t']) // 1000 if int(k['t']) > 1e12 else int(k['t'])) + bs <= now]
        miss = 0
        for z in detect_volfvg(hk):
            if _imb_sub_split(sym, tf, z['mid_t']) is None:
                miss += 1
        if hk:
            _imb_sub_split(sym, tf, int(hk[-1]['t']))   # середня свічка для гепу на живому барі
        until = next_close(now, tf)
        return {'kl': hk}, (min(until, now + 120) if miss else until)
    if kind == 'vol':
        # 📊 Розклад обсягу свічок (покупці / продавці) за підсвічками Bybit.
        f = _vol_fetch(md)
        f.sym = sym
        d = vol_step(_get(('vol', sym, tf)).get('data'), tf, now, f)
        if d.get('lo') is None:
            raise ValueError('немає підсвічок ' + tf.upper())
        return d, (now + VOL_TTL if d.get('done') else now)
    if kind == 'ob':
        from detection.smc_structure import detect_smc_structure
        from detection.ob_detector import detect_order_blocks
        ok = md.fetch_klines(sym, limit=OB_BARS, interval=tf)
        zones = {'tf': tf}
        if ok and len(ok) > 60:
            cl = ok[:-1]
            res = detect_smc_structure(cl, internal_size=isize, swing_size=ssize)
            for fam in ('internal', 'swing'):
                f = res.get(fam, {}) or {}
                zones[fam] = detect_order_blocks(klines=cl, pivots=f.get('pivots', []),
                                                 events=f.get('events', []),
                                                 limit=getattr(sc, 'OB_ZONES_SHOW', 8))
        return {'zones': zones}, next_close(now, tf)
    if kind == 'vob':
        from detection.volumized_ob import detect_volumized_obs
        vk = md.fetch_klines(sym, limit=getattr(sc, 'VOB_KLINES_LIMIT', 3000), interval=tf)
        vz = []
        vp = info_vob_params(st)
        if vk and len(vk) > 20:
            r = detect_volumized_obs(
                vk, swing_length=vp['swing'], ob_end_method=vp['end'],
                max_atr_mult=vp['atr'], zone_count=vp['zone'],
                combine_obs=vp['combine'])
            obs = list(r.get('bullish_obs') or []) + list(r.get('bearish_obs') or [])
            obs.sort(key=lambda o: o.get('formation_time', o.get('start_time', 0)) or 0,
                     reverse=True)
            vz = [z for z in (sc._format_vob(o, tf) for o in obs) if z]
        return {'vz': vz, 'pk': vp['pk']}, min(next_close(now, tf), now + VOB_MAX_TTL)
    if kind == 'hl':
        # 📈 HH/HL/LH/LL — свінг-півоти на ЗАКРИТИХ барах свого TF (як OB).
        from detection.smc_structure import detect_smc_structure
        hk = md.fetch_klines(sym, limit=OB_BARS, interval=tf)
        pts = []
        if hk and len(hk) > 60:
            res = detect_smc_structure(hk[:-1], internal_size=isize, swing_size=ssize)
            pts = hl_points((res.get('swing') or {}).get('pivots') or [])
        return {'pts': pts}, next_close(now, tf)
    if kind == 'shl':
        # 🏁 Swing High / Low — ТА САМА функція бота, що лінії Strong/Weak на
        # графіку /smart-money (дилінг-діапазон = єдине джерело з PD-зоною).
        return {'levels': sc._swing_hl_for_tf(sym, tf)}, now + SHL_TTL
    if kind == 'sbr':
        # 🔔 SBR на ІНШОМУ TF, ніж графік (вибір у кабінеті): ті самі
        # compute_signals на закритих свічках свого TF, раз на закриття бару.
        from detection.sbr_signals import BARS as _SB
        sk = md.fetch_klines(sym, limit=_SB, interval=tf)
        if not sk or len(sk) < 30:
            raise ValueError('немає барів ' + tf.upper())
        return ({'sigs': sbr_of(sk, tf, now)}, sbr_ttl(sk, tf, now))
    if kind == 'vsv':
        # 🔷 фірмові сигнали VSV на графіку (02.12): ті самі compute_signals на
        # 1000 закритих барах TF сигналу, фільтр Score — `vsv_marks`.
        from detection.sbr_signals import compute_signals, closed_bars, BARS
        sk = md.fetch_klines(sym, limit=BARS, interval=tf)
        if not sk or len(sk) < 30:
            raise ValueError('немає барів ' + tf.upper())
        c = vsv_chart_cfg() or {}
        sigs = compute_signals(closed_bars(sk, bar_sec(tf), now), bar_sec(tf))
        return ({'marks': vsv_marks(sigs, tf, c.get('vsv_min_score', 100.0), now)},
                sbr_ttl(sk, tf, now))
    if kind == 'sbrlast':
        # 🔔 Монети немає в рушії SBR → ТА САМА compute_signals на тих самих
        # 1000 закритих барах (як рушій), раз на закриття бару.
        from detection.sbr_signals import compute_signals, closed_bars, BARS
        sk = md.fetch_klines(sym, limit=BARS, interval=tf)
        if not sk or len(sk) < 30:
            raise ValueError('немає барів ' + tf.upper())
        sigs = sbr_score_filter(compute_signals(closed_bars(sk, bar_sec(tf), now), bar_sec(tf)), tf)
        return ({'sig': sbr_last_view(sigs[-1] if sigs else None, tf)},
                sbr_ttl(sk, tf, now))
    if kind == 'pd':
        from detection.smc_structure import detect_smc_structure
        pk = md.fetch_klines(sym, limit=PD_BARS, interval=tf)
        pd_pct = None
        if pk and len(pk) > 60:
            pcl = pk[:-1]
            pres = detect_smc_structure(pcl, internal_size=isize, swing_size=ssize)
            pd_pct = sc._compute_pd_pct(pcl, (pres.get('swing', {}) or {}).get('pivots', []),
                                        pcl[-1].get('p'))
        return {'pd_pct': pd_pct}, next_close(now, tf)
    raise ValueError(kind)


def _worker():
    """ОДИН потік на всі частини — біржу не смикаємо паралельно."""
    global _thread
    while True:
        try:
            sc = _scanner()
            now = time.time()
            with _lock:
                for k in [k for k, t in _want.items() if now - t > IDLE_SEC]:
                    _want.pop(k, None)
                    _comp.pop(k, None)
                for k in [k for k, t in _poc_want.items() if now - t > IDLE_SEC]:
                    _poc_want.pop(k, None)
                # 14.12: свічки графіка — ПЕРШИМИ (сторінка відкривається, щойно є бари;
                # шари домальовуються), далі — найдавніше пораховане.
                keys = sorted(_want, key=lambda k: (0 if k[0] == 'bars' else 1,
                                                     float((_comp.get(k) or {}).get('at') or 0)))
                pwant = list(_poc_want)
                if not keys and not pwant:
                    _thread = None
                    return
            if sc is None:
                time.sleep(5)
                continue
            def _run(key):
                _part_run(sc, key)

            for key in keys:
                if key[0] != 'bars':
                    # 14.12: щойно відкритий графік не чекає важких шарів інших монет —
                    # нові свічки (ще не пораховані) рахуємо перед кожним шаром.
                    with _lock:
                        hot = [k for k in _want if k[0] == 'bars' and not (_comp.get(k) or {}).get('at')
                               and not (_comp.get(k) or {}).get('err')]
                    for hk in hot:
                        _run(hk)
                _run(key)
            for pk in pwant:
                sym, pdays, ptf = pk
                with _lock:
                    hit = _poc_cache.get(pk)
                if hit and time.time() - hit[0] < POC_TTL:
                    continue
                _poc(sc, sym, allow_compute=True, days=pdays, tf=ptf)
                with _lock:
                    _coin_drop(sym)
            time.sleep(1.0)
        except Exception as e:
            print(f"[INFO] portal worker: {e}")
            time.sleep(5)


def _coin_drop(sym):
    for k in [k for k in _coin_cache if k[0] == sym]:
        _coin_cache.pop(k, None)


def _price(sc, sym):
    d, _e = part(sc, 'bars', sym, defaults(sc)['tf'])
    kl = (d or {}).get('kl') or []
    try:
        return float(kl[-1].get('p') or 0) if kl else None
    except Exception:
        return None


def shl_tf(sc):
    """TF ліній High/Low — той самий, що в боті (`swing_hl_timeframe`, деф. 1H)."""
    try:
        return str(sc._settings.get('swing_hl_timeframe', '1h') or '1h').lower()
    except Exception:
        return '1h'


def shl_view(levels, tf):
    """ЧИСТА: {high:{price,label}, low:{price,label}} → для графіка (+ TF)."""
    out = {}
    for k in ('high', 'low'):
        v = (levels or {}).get(k) or {}
        try:
            p = float(v.get('price') or 0)
        except (TypeError, ValueError):
            p = 0.0
        if p > 0:
            out[k] = {'price': p, 'label': str(v.get('label') or k.title())}
    if not out:
        return None
    out['tf'] = str(tf).upper()
    return out


def _pd(sc, sym):
    try:
        prem, disc = sc.get_pd_thresholds()
        pd_tf = str(sc._settings.get('pd_zone_timeframe', '1h')).lower()
        if _in_bot(sc, sym):
            pct = sc.get_pd_pct(sym)
        else:
            d, _e = part(sc, 'pd', sym, pd_tf)
            pct = (d or {}).get('pd_pct')
        return pd_view(pct, prem, disc, pd_tf)
    except Exception:
        return None


def _poc_market(sc):
    s = getattr(sc, '_settings', {}) or {}
    return str(s.get('poc_filter_market', 'futures') or 'futures')


def _poc(sc, sym, allow_compute=True, price=None, days=None, tf=None):
    """POC через ТОЙ САМИЙ compute_poc, що бейдж графіка, зі спільним кешем.
    Вікно (днів) і TF — параметри кабінету (`poc_norm`, деф. 7 днів · 1H).
    Вікно прибите до години (to = поточна година) — ключ кешу стабільний."""
    days, tf = poc_norm(days, tf)
    ck = (sym, days, tf)
    now = time.time()
    with _lock:
        hit = _poc_cache.get(ck)
    if hit and now - hit[0] < POC_TTL:
        view = hit[1]
    elif not allow_compute:
        return ('pending', None)
    else:
        view = None
        try:
            from detection.volume_profile import compute_poc
            market = _poc_market(sc)
            to_s = int(now // 3600 * 3600)
            res = compute_poc(sym, from_sec=to_s - int(days * 86400), to_sec=to_s,
                              interval=tf, market=market)
            if res.get('ok') and res.get('poc'):
                view = {'poc': float(res['poc']), 'market': market.upper(),
                        'tf': tf.upper(), 'days': days, 'exchange': res.get('exchange')}
        except Exception as e:
            print(f"[INFO] POC {sym}: {e}")
        with _lock:
            _poc_cache[ck] = (now, view)
            if len(_poc_cache) > 600:
                _poc_cache.clear()
    if not view:
        return ('none', None)
    out = dict(view)
    if price is None and allow_compute is False:
        price = _price(sc, sym)
    try:
        from detection.volume_profile import price_vs_poc
        v = price_vs_poc(out['poc'], price)
        out['rel'], out['dist_pct'] = v.get('rel'), v.get('dist_pct')
    except Exception:
        out['rel'] = out['dist_pct'] = None
    return ('ok', out)


MM_TTL = 60.0                # кеш фолбеку VSV-бабло для монет поза знімком
MM_SYMBOLS = ('BTCUSDT',)    # 🧭 назва кольором VSV-бабло — лише BTC
_mm_cache = {}               # {SYM: (ts, mark|None)}


def mm_marks(symbols, ff=None, now=None):
    """🧭 «VSV-бабло» по монетах кабінету (вимога 08.11): напис монети фарбується
    так само, як рядок «VSV-бабло ↑ зверху → тягне в LONG / ↓ знизу → SHORT».

    Формула в боті ОДНА: (fa−fb)/den по liq-map, поріг ±0.1 — її рахує
    `FuelFilterDaemon._fuel_dir_legacy` (колонка «🧮 VSV LiQ»). Тут — ЛИШЕ
    читання: спершу готовий знімок двигуна (`mm_snapshot_for`), а для монет, яких
    у знімку немає, — той самий `_fuel_dir_legacy` над кешованим (20с) станом
    liq-map, з власним кешем MM_TTL. Біржу НЕ смикаємо і liq-map нових монет НЕ
    замовляємо: немає даних → кольору немає («невідомо» ≠ «рівновага»).
    → {SYM: {'dir': 'LONG'|'SHORT'|'FLAT', 'str': 0..100}}."""
    now = time.time() if now is None else now
    want = [norm_symbol(x) for x in (symbols or []) if x]
    want = [x for x in want if x]
    if not want:
        return {}
    if ff is None:
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
        except Exception:
            ff = None
    if ff is None:
        return {}
    out = {}
    try:
        snap = ff.mm_snapshot_for(want) or {}
    except Exception:
        snap = {}
    for sym in want:
        v = snap.get(sym)
        if v is not None:
            st = v.get('mm')
            out[sym] = {'dir': st if st in ('LONG', 'SHORT') else 'FLAT',
                        'str': int(v.get('strength') or 0)}
            continue
        hit = _mm_cache.get(sym)
        if hit and now - hit[0] < MM_TTL:
            m = hit[1]
        else:
            try:
                m = ff._fuel_dir_legacy(sym)
            except Exception:
                m = None
            _mm_cache[sym] = (now, m)
            if len(_mm_cache) > 600:
                _mm_cache.clear()
        if m:
            st = m.get('status')
            out[sym] = {'dir': st if st in ('LONG', 'SHORT') else 'FLAT',
                        'str': int(m.get('strength') or 0)}
    return out


def rows_for(symbols, sc=None):
    """Рядки особистого списку: лише назва, ціна і стан (PD/POC тепер на
    графіку — вимога 08.11). Ціна — з тих самих барів, що графік за TF бота."""
    sc = sc or _scanner()
    uni = set(universe(sc))
    rows = []
    for sym in [x for x in (symbols or []) if is_stock(x)][:SWL_MAX]:
        q = None
        try:
            q = _sm().quote(sym)
        except Exception:
            q = None
        try:
            ss = _sm().session_state(sym)        # розклад сесій — і без котирування
        except Exception:
            ss = {}
        rows.append({'symbol': sym, 'price': (q or {}).get('price'),
                     'chg24': (q or {}).get('chg_pct'), 'src': 'stock', 'market': 'stock',
                     'name': _sm().name_of(sym) or (q or {}).get('name'),
                     'state': ss.get('state'), 'kind': ss.get('kind'),
                     'open_at': ss.get('open_at'), 'close_at': ss.get('close_at'),
                     'next_open': ss.get('next_open'), 'weekend': ss.get('weekend'),
                     'holiday': ss.get('holiday'), 'tradable': True, 'tv': _sm().tv_symbol(sym), 'index': _sm().is_index(sym),
                     'err': '' if q else (_sm().quote_err(sym) or '⏳ котирування')})
    for sym in iwl_norm(symbols):
        src = 'bot' if sym in uni else 'ext'
        tf = defaults(sc)['tf'] if sc else '15m'
        d, err = part(sc, 'bars', sym, tf) if sc else (None, '')
        kl = (d or {}).get('kl') or []
        price = chg = None
        try:
            if kl:
                price = float(kl[-1].get('p') or 0) or None
                day = max(1, int(86400 // bar_sec(tf)))
                base = float(kl[-min(len(kl), day + 1)].get('p') or 0)
                if base > 0 and price:
                    chg = round((price / base - 1) * 100, 2)
        except Exception:
            pass
        rows.append({'symbol': sym, 'price': price, 'chg24': chg, 'src': src, 'err': err})
    # 🧭 Колір «VSV-бабло» — ЛИШЕ для BTC (вимога 08.11): решта монет без
    # кольору, тож і рахувати по них нічого.
    try:
        mm = mm_marks([r['symbol'] for r in rows if r['symbol'] in MM_SYMBOLS])
    except Exception:
        mm = {}
    for r in rows:
        r['mm'] = mm.get(r['symbol'])
    return rows


# ── ⚠ Сигнали «Аномалії обсягу» на графіку кабінету (вимога 24.11) ───────
# Той самий сигнал, що йде в Telegram (готовий сценарій входу ШІ). Рушій ШІ
# фіксує його по кожній монеті, яку веде (Пружини · підписки · графіки з
# увімкненим шаром ⚠). Монета з відкритого графіка ведеться ANOM_CHART_IDLE
# після останнього запиту; позначки зʼявляються з моменту, як її почали вести.
ANOM_CHART_IDLE = IDLE_SEC
ANOM_CHART_MAX = 60
_anom_chart = {}


def anom_chart_want(sym, now=None):
    now = time.time() if now is None else now
    S = norm_symbol(sym)
    if not valid_symbol(S):
        return
    with _lock:
        _anom_chart[S] = now
        if len(_anom_chart) > ANOM_CHART_MAX * 2:
            for k, _t in sorted(_anom_chart.items(), key=lambda x: x[1])[:len(_anom_chart) - ANOM_CHART_MAX]:
                _anom_chart.pop(k, None)


def anom_chart_symbols(now=None):
    """[SYM…] графіків кабінету з увімкненим шаром ⚠ (останні ANOM_CHART_IDLE)."""
    now = time.time() if now is None else now
    with _lock:
        live = [(k, t) for k, t in _anom_chart.items() if now - t <= ANOM_CHART_IDLE]
    live.sort(key=lambda x: -x[1])
    return [k for k, _t in live[:ANOM_CHART_MAX]]


def anom_marks_of(sym, ohlc=None):
    """⚠ позначки монети з рушія ШІ (памʼять), лише в межах графіка."""
    import sys
    m = sys.modules.get('detection.ai_signals')
    try:
        eng = m.get_ai_engine() if m is not None else None
        marks = eng.anom_marks(sym) if eng is not None else []
    except Exception:
        marks = []
    t0 = (ohlc or [{}])[0].get('time') if ohlc else None
    out = []
    for x in marks or []:
        try:
            t = int(x.get('t') or 0)
        except (TypeError, ValueError):
            continue
        if t0 is not None and int(x.get('at') or t) < t0:
            continue
        # ct — момент СПРАЦЮВАННЯ (коли рушій побачив готовий сценарій): позначка
        # стоїть на свічці графіка, де сигнал спрацював (як SBR, правило 10.11)
        out.append({'t': t, 'ct': int(x.get('at') or t), 'side': x.get('side'), 'name': x.get('name') or '',
                    'key': x.get('key') or '', 'px': x.get('px'), 'score': x.get('score'),
                    'stages': list(x.get('stages') or [])[:6], 'adir': x.get('adir')})
    return out


def _coin_payload_build(sym, sc=None, tf=None, ob_tf=None, vob_tf=None, poc_days=None, poc_tf=None,
                 hl_tf=None, vol=False, sbr_tf=None, shl_tfv=None, anom=False,
                 poc=None, sbr=None):
    sc = sc or _scanner()
    # 🔔 SBR (21.12): шар вимкнено (`sbr=False`) → сигнали SBR, «останній сигнал»
    # і мітки VSV не просимо і не рахуємо. None — старий клієнт (як раніше).
    sbr_on = sbr is None or bool(sbr)
    # ⚪ POC (16.12): вимкнено (`poc=False`) → не просимо і не рахуємо взагалі.
    # None — старий клієнт без параметра (як раніше, рахуємо).
    poc_on = poc is None or bool(poc)
    _stk = is_stock(sym)
    if _stk:
        # 📈 21.12: акція — POC / розклад обсягу / ⚠ сигнали рахуються з даних
        # крипто-бірж, для акцій їх немає
        sym = _sm().stock_norm(sym)
        poc_on, vol, anom = False, False, False
    if not poc_on:
        poc_unwant(norm_symbol(sym))
    if not sbr_on:
        sbr_unwant(norm_symbol(sym))
    sym = norm_symbol(sym)
    if not sc:
        return {'ok': False, 'reason': 'сканер бота недоступний'}
    if not (valid_symbol(sym) or _stk):
        return {'ok': False, 'reason': (sym or "?") + ' — некоректна назва монети'}
    dfl = defaults(sc)
    tf = norm_tf(tf, CHART_TFS, dfl['tf'])
    ob_tf = norm_tf(ob_tf, OB_TFS, dfl['ob_tf'], allow_off=True)
    vob_tf = norm_tf(vob_tf, VOB_TFS, dfl['vob_tf'], allow_off=True)
    poc_days, poc_tf = poc_norm(poc_days, poc_tf)
    hl_tf = norm_tf(hl_tf, HL_TFS, OFF, allow_off=True)
    in_bot = _in_bot(sc, sym)
    _vp = info_vob_params(getattr(sc, '_settings', None))
    vol = bool(vol)
    sbr_tf = sbr_tf_norm(sbr_tf)
    sbr_eff = sbr_tf                                       # TF, на якому рахуємо SBR (1H / 4H)
    _vc = vsv_chart_cfg() or {}
    vsv_tf = _vc.get('vsv_tf') if (sym == _vc.get('vsv_symbol') and not _stk and sbr_on) else None
    # 🏁 High/Low — свій TF кабінету (24.11); без вибору — як у боті
    _shl_tf = norm_tf(shl_tfv, HL_TFS, shl_tf(sc))
    # ⚠ сигнали «Аномалії обсягу» на графіку (24.11): монету веде рушій ШІ, поки
    # графік відкрито з увімкненим шаром
    anom = bool(anom)
    if anom:
        anom_chart_want(sym)
    ck = (sym, tf, ob_tf, vob_tf, poc_days, poc_tf, hl_tf, _vp['on'], _vp['pk'], vol, sbr_eff,
          _shl_tf, anom, poc_on, sbr_on)
    now = time.time()
    with _lock:
        hit = _coin_cache.get(ck)
        if not (hit and now - hit[0] < COIN_TTL):
            hit = _coin_wait.get(ck)
            if hit and now - hit[0] >= COIN_WAIT_TTL:
                hit = None
    if hit and now - hit[0] < COIN_TTL:
        # частини все одно «просимо», інакше кеш потоку їх забуде
        for k, t in (('bars', tf), ('ob', ob_tf), ('vob', vob_tf if _vp['on'] else OFF),
                     ('shl', _shl_tf), ('imb', tf),
                     ('hl', hl_tf), ('vol', tf if vol else OFF),
                     ('sbr', sbr_eff if (sbr_on and sbr_eff != tf) else OFF),
                     ('vsv', vsv_tf or OFF)):
            if t != OFF and _bot_part(sc, k, sym, t) is None:
                want((k, sym, t))
        for t in (SBR_TFS if sbr_on else ()):
            if _engine_sbr_last(sym, t) is None:
                want(('sbrlast', sym, t))
        if poc_on:
            poc_want(sym, poc_days, poc_tf)
        return hit[1]
    bars, err = part(sc, 'bars', sym, tf)
    ohlc = ohlc_of((bars or {}).get('kl'))
    events = list((bars or {}).get('events') or [])
    ob, ob_wait = [], False
    if ob_tf != OFF:
        d, _e = part(sc, 'ob', sym, ob_tf)
        ob, ob_wait = ob_boxes((d or {}).get('zones')), d is None
    vob, vob_wait = [], False
    vp = info_vob_params(getattr(sc, '_settings', None))
    if vob_tf != OFF and vp['on']:
        d, _e = part(sc, 'vob', sym, vob_tf)
        if d is not None and d.get('pk') != vp['pk']:
            # пораховано ІНШИМИ параметрами (їх щойно змінили) → перерахунок
            with _lock:
                _comp.pop(('vob', sym, vob_tf), None)
            want(('vob', sym, vob_tf))
            d = None
        vob, vob_wait = vob_fresh(vob_boxes((d or {}).get('vz')), ohlc), d is None
    hl, hl_wait = [], False
    if hl_tf != OFF:
        d, _e = part(sc, 'hl', sym, hl_tf)
        hl, hl_wait = list((d or {}).get('pts') or []), d is None
    if not sbr_on:
        sbr, sbr_wait = [], False
    elif sbr_eff == tf:
        sbr, sbr_wait = sbr_of((bars or {}).get('kl'), tf, now), False
    else:
        d, _e = part(sc, 'sbr', sym, sbr_eff)
        sbr, sbr_wait = list((d or {}).get('sigs') or []), d is None and not _e
    vsv_sig, vsv_wait = [], False
    if vsv_tf:
        d, _e = part(sc, 'vsv', sym, vsv_tf)
        vsv_sig = list((d or {}).get('marks') or [])[-SBR_SHOW:]   # 21.12: лише останні N
        vsv_wait = d is None and not _e and bool(sbr_on)
    vsplit, vol_wait = None, False
    if vol and ohlc:
        d, _e = part(sc, 'vol', sym, tf)
        vsplit = vol_view(d, ohlc)
        vol_wait = vsplit is None and not _e
    if ohlc:
        reason = ''
    elif err:
        reason = err
    elif _stk:
        reason = '⏳ завантаження свічок ' + tf.upper() + ' (' + _sm().SRC + ')'
    elif in_bot:
        reason = '⏳ завантаження барів ' + tf.upper()
    else:
        reason = '⏳ монети немає в боті — рахуємо окремо, кілька секунд'
    _shd, _e = part(sc, 'shl', sym, _shl_tf)
    shl = shl_view((_shd or {}).get('levels'), _shl_tf)
    sbr_last = {}
    for t in (SBR_TFS if sbr_on else ()):
        _sd, _e = part(sc, 'sbrlast', sym, t)
        # None = ще рахується · {'none': True} = сигналів немає · інакше сигнал
        sbr_last[t] = None if _sd is None else (_sd.get('sig') or {'none': True})
    if poc_on:
        poc_want(sym, poc_days, poc_tf)
        _st, poc = _poc(sc, sym, allow_compute=False,
                        price=(ohlc[-1]['close'] if ohlc else None),
                        days=poc_days, tf=poc_tf)
    else:
        _st, poc = 'off', None
    payload = {
        'ok': bool(ohlc), 'symbol': sym, 'src': 'bot' if in_bot else 'ext', 'reason': reason,
        'tf': tf, 'ob_tf': ob_tf, 'vob_tf': vob_tf, 'hl_tf': hl_tf, 'hl': hl, 'hl_wait': hl_wait,
        'poc_days': poc_days, 'poc_tf': poc_tf,
        'ohlc': ohlc, 'events': events,
        'imb': imb_of((bars or {}).get('kl'), tf, now, sym=sym,
                      hist=(part(sc, 'imb', sym, tf)[0] or {}).get('kl')),
        'sbr': sbr, 'sbr_tf': sbr_tf, 'sbr_eff': sbr_eff, 'sbr_wait': sbr_wait,
        'sbr_last': sbr_last, 'vsv_sig': vsv_sig, 'vsv_wait': vsv_wait,
        'ob': ob, 'vob': vob, 'ob_wait': ob_wait, 'vob_wait': vob_wait,
        'pd': _pd(sc, sym), 'poc': poc, 'poc_state': _st, 'shl': shl, 'ts': now,
        'vsplit': vsplit, 'vol_wait': vol_wait, 'shl_tf': _shl_tf,
        'anom_sig': anom_marks_of(sym, ohlc) if anom else [],
        'market': 'stock' if _stk else 'crypto',
    }
    if _stk:
        payload['src'] = 'stock'
        try:
            _q = _sm().quote(sym) or {}
        except Exception:
            _q = {}
        try:
            _ss = _sm().session_state(sym)
        except Exception:
            _ss = {}
        payload['stock'] = {'name': _sm().name_of(sym) or _q.get('name'),
                            'state': _ss.get('state'), 'kind': _ss.get('kind'),
                            'next_open': _ss.get('next_open'), 'open_at': _ss.get('open_at'),
                            'close_at': _ss.get('close_at'), 'weekend': _ss.get('weekend'),
                            'holiday': _ss.get('holiday'), 'tradable': True, 'tv': _sm().tv_symbol(sym), 'index': _sm().is_index(sym),
                            'src': _sm().SRC}
    payload['sig'] = sig_of(payload)
    if coin_waiting(payload):
        # «рахується»: у повний кеш не кладемо, але на COIN_WAIT_TTL ділимо
        # між користувачами — інакше кожен полл кожного перераховує FVG / SBR
        with _lock:
            _coin_wait[ck] = (now, payload)
            if len(_coin_wait) > 1200:
                _coin_wait.clear()
        return payload
    with _lock:
        _coin_cache[ck] = (now, payload)
        if len(_coin_cache) > 1200:
            _coin_cache.clear()
    return payload


# ── Особисті дані користувача ─────────────────────────────────────────────
def sbr_norm(raw, wl=None):
    """ЧИСТА: {SYM: ['1h','4h']} — персональні 🔔 SBR-підписки. Лише монети
    списку (якщо `wl` задано), лише TF із SBR_SUB_TFS (15M…1D); порожній вибір
    = немає підписки."""
    out = {}
    for k, v in (raw or {}).items() if isinstance(raw, dict) else []:
        S = _sm().stock_norm(k) if is_stock(k) else norm_symbol(k)   # 💱 21.12: + Forex / індекси
        if not (valid_symbol(S) or is_stock(S)) or (wl is not None and S not in wl):
            continue
        tfs = [t for t in SBR_SUB_TFS if t in [str(x).lower() for x in (v or [])]]
        if tfs:
            out[S] = tfs
    return out


def anom_norm(raw, wl=None):
    """ЧИСТА: [SYM…] — особисті ⚠ сповіщення «Аномалії обсягу» (вимога 18.11).
    Лише валідні монети списку (якщо `wl` задано), без дублів."""
    out = []
    for k in (raw or []) if isinstance(raw, (list, tuple)) else []:
        S = norm_symbol(k)
        if valid_symbol(S) and (wl is None or S in wl) and S not in out:
            out.append(S)
    return out


# 📈 02.12: графік, який ще ніколи не налаштовували, відкривається на 1H, і OB / VOB
# теж на 1H (особисті дефолти кабінету — НЕ залежать від TF сканера бота).
INFO_DFL = {'tf': '1h', 'ob_tf': OFF, 'vob_tf': OFF}   # 14.12: чистий графік 1H на старті


def user_info(prefs, uni, dfl=None):
    dfl = INFO_DFL
    info = (prefs or {}).get('info') or {}
    wl = info.get('wl')
    if wl is None:                       # перший вхід — стартовий набір
        wl = list(IWL_DEFAULT)
    wl = iwl_norm(wl)
    swl = swl_legacy(info.get('swl'))
    _s = info.get('sel')
    sel = _sm().stock_norm(_s) if is_stock(_s) else norm_symbol(_s)
    if sel not in wl and sel not in swl:
        sel = wl[0] if wl else (swl[0] if swl else '')
    return {'wl': wl, 'swl': swl, 'swl_max': SWL_MAX, 'sel': sel,
            'tf': norm_tf(info.get('tf'), CHART_TFS, dfl['tf']),
            'ob_tf': norm_tf(info.get('ob_tf'), OB_TFS, dfl['ob_tf'], allow_off=True),
            # Персональний дефолт InfoSite не залежить від TF VOB головного бота.
            'vob_tf': norm_tf(info.get('vob_tf'), VOB_TFS, dfl['vob_tf'], allow_off=True),
            'hl_tf': norm_tf(info.get('hl_tf'), HL_TFS, OFF, allow_off=True),
            'sbr_tf': sbr_tf_norm(info.get('sbr_tf')),
            # що малювати на графіку (лише показ, рахується завжди)
            'show_imb': bool(info.get('show_imb', False)),
            'show_sbr': bool(info.get('show_sbr', False)),
            'show_shl': bool(info.get('show_shl', False)),
            'shl_tf': norm_tf(info.get('shl_tf'), HL_TFS, '1h'),
            # ⚠ сигнали «Аномалії обсягу» на графіку (24.11, деф. вимк.)
            'show_anom': bool(info.get('show_anom', False)),
            # ⚪ POC: вікно (днів) і TF — свої для кабінету (деф. 7 днів · 1H)
            'poc_days': poc_norm(info.get('poc_days'), info.get('poc_tf'))[0],
            'poc_tf': poc_norm(info.get('poc_days'), info.get('poc_tf'))[1],
            # 🔔 особисті SBR-сповіщення в Telegram (вимога 09.11)
            'sbr': sbr_norm(info.get('sbr'), list(wl) + list(swl)),
            # ⚠ особисті сповіщення «Аномалії обсягу» (вимога 18.11)
            'anom': anom_norm(info.get('anom'), wl),
            # ⚠ вигляд повідомлення: коротке (деф.) | повне (вимога 24.11)
            'anom_fmt': anom_fmt_norm(info.get('anom_fmt')),
            # 🛰 особисто: поява «СЕТАП» у VSV SIGNALS → Telegram — ПО МОНЕТАХ (02.12)
            'vsv_setup': vsv_setup_norm(info.get('vsv_setup')),
            # 🔱 особисто: QM «готовий до входу» → Telegram (вимога 07.12, деф. вимк.)
            'qm_tg': bool(info.get('qm_tg', False)),
            # 👁 які блоки сигналів показувати на інфосайті (вимога 07.12)
            'sig_show': sig_show_norm(info.get('sig_show')),
            # 💰 23.12: дубль таблиці Funding-моніторингу на головній (деф. вимк.)
            'fund_show': (None if info.get('fund_show') is None else bool(info.get('fund_show'))),   # 30.12: None = не вибирав (адміну — показ)
            # 💰 23.12: монети, які користувач прибрав із неї для себе
            'fund_hide': fund_hide_norm(info.get('fund_hide')),
            # 💰 27.12: свій поріг зі ЗНАКОМ (деф. −1 %) + тумблер (деф. увімк.)
            'fund_thr': fund_thr_norm(info.get('fund_thr', FUND_THR_DFL)),
            'fund_thr_on': bool(info.get('fund_thr_on', True))}


# 👁 07.12: користувач сам обирає, які блоки сигналів бачити на інфосайті.
SIG_KINDS = ('vsv', 'qm', 'rdy')


def sig_show_norm(v):
    """ЧИСТА: {kind: bool} для кожного блоку сигналів; невідоме / не dict → усі увімкнені."""
    v = v if isinstance(v, dict) else {}
    return {k: bool(v.get(k, True)) for k in SIG_KINDS}


ANOM_FMTS = ('short', 'full')
VSV_SETUP_MAX = 60           # 🛰 стеля монет із «СЕТАП → Telegram» у користувача


FUND_HIDE_MAX = 300


FUND_MIN_MAX = 10.0
FUND_THR_DFL = -1.0          # 💰 27.12: поріг за замовчуванням −1 %


def fund_thr_norm(v):
    """ЧИСТА (27.12): поріг таблиці Funding ЗІ ЗНАКОМ, −10…10 %. Кома — як крапка;
    сміття → поріг за замовчуванням (−1). 0 — фільтр нічого не відсіює."""
    try:
        x = float(str(v).replace(',', '.').replace('−', '-'))
    except Exception:
        return FUND_THR_DFL
    if x != x:
        return FUND_THR_DFL
    return round(max(-FUND_MIN_MAX, min(FUND_MIN_MAX, x)), 4)


def fund_thr_filter(rows, thr, on=True):
    """ЧИСТА (27.12, друга правка): «Фандінг ≥ поріг» за МАКСИМУМОМ (найекстремальнішим
    фандінгом, якого монета досягала, — «макс» у комірці), а не за поточною ставкою.
    Поріг −1 → лишаються монети, чий максимум −1 і далі (−1.0, −2.5…), максимум −0.8 —
    ні; поріг +1 → +1 і вище. 0 або тумблер вимкнено → усі. Максимуму немає → поточна
    ставка; немає й її → ховаємо (невідомо ≠ «досить сильний»). Відкрита тіньова
    угода рядок НЕ рятує — поріг стосується монети, а не угоди."""
    thr = fund_thr_norm(thr)
    if not on or thr == 0:
        return list(rows or [])
    out = []
    for r in rows or []:
        v = None
        for k in ('fmax', 'rate'):
            try:
                v = float(r.get(k))
                break
            except Exception:
                continue
        if v is None:
            continue
        v = round(v, 3)        # як показано в комірці («макс −1.000%» = −1 → лишається)
        if (thr < 0 and v <= thr + 1e-9) or (thr > 0 and v + 1e-9 >= thr):
            out.append(r)
    return out


def fund_min_norm(v):
    """ЧИСТА (24.12): особистий поріг таблиці Funding — |фандінг| у %, 0…10
    (0 = показувати всі). Знак не важить: «-1» і «1» — той самий поріг."""
    try:
        x = abs(float(str(v).replace(',', '.')))
    except Exception:
        return 0.0
    if x != x:
        return 0.0
    return round(min(x, FUND_MIN_MAX), 4)


def fund_min_filter(rows, fmin):
    """ЧИСТА (24.12): лишити монети, чий ПОТОЧНИЙ фандінг за модулем ≥ порогу
    (-1.1 при пороозі 1 — так, -0.9 — ні). Монета з відкритою тіньовою угодою
    (вхід є, виходу ще немає) лишається, щоб угода не зникала з таблиці.
    Фандінгу немає → ховаємо (невідомо ≠ «досить сильний»)."""
    fmin = fund_min_norm(fmin)
    if fmin <= 0:
        return list(rows or [])
    out = []
    for r in rows or []:
        tr = r.get('trade') or {}
        if tr.get('entry') and not tr.get('res'):
            out.append(r); continue
        try:
            v = abs(float(r.get('rate')))
        except Exception:
            continue
        if v + 1e-9 >= fmin:
            out.append(r)
    return out


def fund_hide_norm(v):
    """ЧИСТА (23.12): монети 💰 Funding-моніторингу, які КОРИСТУВАЧ прибрав СОБІ
    (на сервері монета лишається). Без дублів, валідні назви, ≤ FUND_HIDE_MAX."""
    out = []
    for x in (v if isinstance(v, (list, tuple)) else []):
        S = norm_symbol(x)
        if valid_symbol(S) and S not in out:
            out.append(S)
    return out[-FUND_HIDE_MAX:]


def vsv_setup_norm(v):
    """ЧИСТА: монети, по яких користувач чекає «СЕТАП» у Telegram (без дублів,
    валідні назви, ≤ VSV_SETUP_MAX). Не список (старе булеве) → порожньо."""
    out = []
    for x in (v if isinstance(v, (list, tuple)) else []):
        S = norm_symbol(x)
        if valid_symbol(S) and S not in out:
            out.append(S)
    return out[-VSV_SETUP_MAX:]


def anom_fmt_norm(v):
    """ЧИСТА: формат ⚠ сповіщення — 'short' (деф., лише головне) | 'full'."""
    v = str(v or '').strip().lower()
    return v if v in ANOM_FMTS else 'short'


def apply_change(cur, body, uni):
    """ЧИСТА: зміна особистих даних з тіла запиту {add|remove|set|sel|tf|ob_tf|vob_tf}."""
    out = dict(cur)
    wl = list(cur.get('wl') or [])
    swl = swl_legacy(cur.get('swl'))
    sel = cur.get('sel') or ''
    err = ''
    if 'set' in body:
        wl = iwl_norm(body.get('set') or [])
    if 'set_stock' in body:
        swl = swl_norm(body.get('set_stock') or [])
    _mk = str(body.get('market') or '').lower()
    if body.get('add') and (_mk == 'stock' or is_stock(body.get('add'))):
        # 💱 21.12: Forex / метал — окремий список
        s = _sm().stock_norm(body.pop('add'))
        if not s:
            err = 'некоректний актив (приклад: EURUSD, XAUUSD, NAS100, GER40)'
        elif s not in swl:
            if len(swl) >= SWL_MAX:
                err = f'максимум {SWL_MAX} активів'
            else:
                swl.append(s)
                sel = s
        else:
            sel = s
    if body.get('remove') and is_stock(body.get('remove')):
        s = _sm().stock_norm(body.pop('remove'))
        swl = [x for x in swl if x != s]
    if 'sel' in body and is_stock(body.get('sel')):
        s = _sm().stock_norm(body.pop('sel'))
        if s in swl:
            sel = s
    if body.get('add'):
        s = norm_symbol(body['add'])
        if not valid_symbol(s):
            err = (s or "?") + ' — некоректна назва (приклад: BTC або BTCUSDT)'
        elif s not in wl:
            if len(wl) >= IWL_MAX:
                err = f'максимум {IWL_MAX} монет'
            else:
                wl.append(s)
                sel = s
    if body.get('remove'):
        s = norm_symbol(body['remove'])
        wl = [x for x in wl if x != s]
    if 'sel' in body:
        s = norm_symbol(body.get('sel'))
        if s in wl:
            sel = s
    if sel not in wl and sel not in swl:
        sel = wl[0] if wl else (swl[0] if swl else '')
    if 'tf' in body:
        out['tf'] = norm_tf(body.get('tf'), CHART_TFS, cur.get('tf') or '15m')
    if 'ob_tf' in body:
        out['ob_tf'] = norm_tf(body.get('ob_tf'), OB_TFS, cur.get('ob_tf') or '1h', allow_off=True)
    if 'vob_tf' in body:
        out['vob_tf'] = norm_tf(body.get('vob_tf'), VOB_TFS, cur.get('vob_tf') or '15m', allow_off=True)
    if 'hl_tf' in body:
        out['hl_tf'] = norm_tf(body.get('hl_tf'), HL_TFS, cur.get('hl_tf') or OFF, allow_off=True)
    if 'sbr_tf' in body:
        out['sbr_tf'] = sbr_tf_norm(body.get('sbr_tf'))
    if 'shl_tf' in body:
        out['shl_tf'] = norm_tf(body.get('shl_tf'), HL_TFS, cur.get('shl_tf') or '1h')
    for k in ('show_imb', 'show_sbr', 'show_shl', 'show_anom', 'qm_tg'):
        if k in body:
            out[k] = bool(body.get(k))
    if 'poc_days' in body or 'poc_tf' in body:
        out['poc_days'], out['poc_tf'] = poc_norm(
            body.get('poc_days', cur.get('poc_days')), body.get('poc_tf', cur.get('poc_tf')))
    sbr = dict(cur.get('sbr') or {})
    if isinstance(body.get('sbr'), dict):        # {symbol, tfs: ['1h','4h']}
        _bs = body['sbr'].get('symbol')
        S = _sm().stock_norm(_bs) if is_stock(_bs) else norm_symbol(_bs)
        tfs = sbr_norm({S: body['sbr'].get('tfs') or []}).get(S)
        if S in wl or S in swl:
            if tfs:
                sbr[S] = tfs
            else:
                sbr.pop(S, None)
    out['sbr'] = sbr_norm(sbr, list(wl) + list(swl))   # прибрана монета → і підписка
    anom = list(cur.get('anom') or [])
    if isinstance(body.get('anom'), dict):       # {symbol, on}
        S = norm_symbol(body['anom'].get('symbol'))
        if S in wl:
            anom = [x for x in anom if x != S] + ([S] if body['anom'].get('on') else [])
    out['anom'] = anom_norm(anom, wl)
    if 'anom_fmt' in body:
        out['anom_fmt'] = anom_fmt_norm(body.get('anom_fmt'))
    vs = vsv_setup_norm(cur.get('vsv_setup'))
    if isinstance(body.get('vsv_setup'), dict):  # {symbol, on}
        S = norm_symbol(body['vsv_setup'].get('symbol'))
        if valid_symbol(S):
            vs = [x for x in vs if x != S] + ([S] if body['vsv_setup'].get('on') else [])
    out['vsv_setup'] = vsv_setup_norm(vs)
    if isinstance(body.get('sig_show'), dict):   # {kind: bool}
        cs = sig_show_norm(cur.get('sig_show'))
        cs.update({k: bool(v) for k, v in body['sig_show'].items() if k in SIG_KINDS})
        out['sig_show'] = cs
    if 'fund_show' in body:
        out['fund_show'] = bool(body.get('fund_show'))
    fh = fund_hide_norm(cur.get('fund_hide'))
    if isinstance(body.get('fund_hide'), dict):  # {symbol, on}  (on = прибрати собі)
        S = norm_symbol(body['fund_hide'].get('symbol'))
        if valid_symbol(S):
            fh = [x for x in fh if x != S] + ([S] if body['fund_hide'].get('on') else [])
    if body.get('fund_unhide_all'):
        fh = []
    out['fund_hide'] = fund_hide_norm(fh)
    out['fund_min'] = fund_min_norm(body['fund_min']) if 'fund_min' in body else fund_min_norm(cur.get('fund_min'))
    out['fund_thr'] = fund_thr_norm(body['fund_thr'] if 'fund_thr' in body else cur.get('fund_thr', FUND_THR_DFL))
    out['fund_thr_on'] = bool(body['fund_thr_on'] if 'fund_thr_on' in body else cur.get('fund_thr_on', True))
    out['wl'], out['sel'] = wl, sel
    out['swl'] = swl_norm(swl)
    return out, err


# ── 🔔 Особисті SBR-сповіщення (вимога 09.11) ────────────────────────────
# Користувач у кабінеті вмикає 🔔 біля монети й обирає 1H / 4H → сигнал іде
# ЙОМУ в особистий чат із головним ботом (не в групу). Розрахунок — той самий
# рушій `sbr_signals` (монети підписок додаються в його набір), тож сигнал у
# кабінеті, у групі і в особистому чаті — один і той самий.
SUBS_TTL = 30.0
SUBS_EXTRA_MAX = 300           # стеля монет поза WATCHLIST бота, які веде рушій
ANOM_SUB_MAX = 60              # стеля монет ⚠ сповіщень (рушій ШІ тягне їх 1h-бари)
_subs = {'at': 0.0, 'data': []}
_subs_lock = threading.Lock()


def sbr_subs(force=False):
    """[(chat_id, {SYM: [tfs]})] активних користувачів (кеш 30с)."""
    now = time.time()
    with _subs_lock:
        if not force and now - _subs['at'] < SUBS_TTL:
            return _subs['data']
    try:
        from web.auth import info_sbr_subscribers
        data = info_sbr_subscribers()
    except Exception:
        data = []
    with _subs_lock:
        _subs['at'], _subs['data'] = now, data
    return data


def sbr_subs_invalidate():
    with _subs_lock:
        _subs['at'] = 0.0


def sbr_extra_symbols():
    """Монети особистих підписок на 1H/4H — рушій SBR рахує їх навіть поза
    WATCHLIST бота. Підписка лише на інші TF (15M…1D) сюди не потрапляє: її
    веде `sbr_extra_tfs`, і 1H/4H по такій монеті не тягнуться даремно."""
    out = []
    for _c, sub in sbr_subs():
        for S, tfs in sbr_norm(sub).items():
            if S not in out and any(t in SBR_TFS for t in tfs):
                out.append(S)
    return out[:SUBS_EXTRA_MAX]


def sbr_extra_tfs():
    """{tf: [монети]} особистих підписок на ДОДАТКОВІ TF (15M/30M/45M/1D) —
    рушій рахує ці TF лише для цих монет (вимога 17.11)."""
    return sbr_tfs_map(sbr_subs())


def sbr_tfs_map(subs):
    """ЧИСТА: [(chat, {SYM: tfs})] → {tf: [SYM…]} для TF поза 1H/4H."""
    out = {}
    n = 0
    for _c, sub in subs or []:
        for S, tfs in sbr_norm(sub).items():
            for t in tfs:
                if t in SBR_TFS:
                    continue
                lst = out.setdefault(t, [])
                if S not in lst and n < SUBS_EXTRA_MAX:
                    lst.append(S)
                    n += 1
    return out


def sbr_sub_score_ok(tf, sig):
    """ЧИСТА: сигнал TF зі стелею Score (15m — лише 100%) проходить у підписку?"""
    ms = SBR_MIN_SCORE.get(str(tf).lower())
    if ms is None:
        return True
    try:
        return float((sig or {}).get('score') or 0) >= ms - 1e-6
    except (TypeError, ValueError):
        return False


def sbr_recipients(subs, symbol, items):
    """ЧИСТА: {chat_id: [(tf, сигнал)…]} — хто що отримує з цих сигналів."""
    S = _sm().stock_norm(symbol) if is_stock(symbol) else norm_symbol(symbol)
    out = {}
    for chat, sub in subs or []:
        tfs = sbr_norm(sub).get(S) or []
        got = [(tf, sig) for tf, sig in items if tf in tfs and sbr_sub_score_ok(tf, sig)]
        if got:
            out[str(chat)] = got
    return out


def sbr_personal_send(symbol, items):
    """Розіслати свіжі сигнали монети підписникам. → (надіслано, помилок)."""
    rc = sbr_recipients(sbr_subs(), symbol, items)
    if not rc:
        return 0, 0
    try:
        from detection.sbr_signals import tg_text
        from web.tg_outbox import send as tg_send   # 👥 23.12: черга, не блокує рушій
    except Exception:
        return 0, len(rc)
    ok = bad = 0
    for chat, got in rc.items():
        by_side = {}
        for tf, sig in got:
            by_side.setdefault(sig.get('side'), []).append((tf, sig))
        for grp in by_side.values():
            try:
                if tg_send(chat, '👤 <i>Ваш сигнал з кабінету</i>\n' + tg_text(norm_symbol(symbol), grp)):
                    ok += 1
                else:
                    bad += 1
            except Exception:
                bad += 1
    return ok, bad


# ── ⚠ Особисті сповіщення «Аномалії обсягу» (вимога 18.11) ──────────────
# Користувач у кабінеті вмикає ⚠ біля монети → коли по ній СКЛАВСЯ сценарій
# входу ШІ (комплекс реакцій обсягу, точка свіжа), повідомлення йде ЙОМУ в
# особистий чат. Рахує рушій ШІ (`ai_signals`), монети підписок ведуть монітор
# аномалій і рушій навіть поза Пружинами.
_asubs = {'at': 0.0, 'data': []}


def anom_subs(force=False):
    """[(chat_id, [SYM…])] активних користувачів (кеш 30с)."""
    now = time.time()
    with _subs_lock:
        if not force and now - _asubs['at'] < SUBS_TTL:
            return _asubs['data']
    try:
        from web.auth import info_anom_subscribers
        data = info_anom_subscribers()
    except Exception:
        data = []
    with _subs_lock:
        _asubs['at'], _asubs['data'] = now, data
    return data


def anom_subs_invalidate():
    with _subs_lock:
        _asubs['at'] = 0.0


def anom_symbols(subs=None):
    """ЧИСТА над підписками: монети ⚠ сповіщень (без дублів, стеля)."""
    out = []
    for x in (anom_subs() if subs is None else subs) or []:
        for S in anom_norm(x[1]):
            if S not in out:
                out.append(S)
    return out[:ANOM_SUB_MAX]


def anom_recipients(subs, symbol):
    """ЧИСТА: [chat_id…] — хто підписаний на ⚠ по цій монеті."""
    return [c for c, _f in anom_recipients_fmt(subs, symbol)]


def anom_recipients_fmt(subs, symbol):
    """ЧИСТА: [(chat_id, формат)…] — підписники монети з їхнім форматом
    повідомлення (запис без формату = коротке)."""
    S = norm_symbol(symbol)
    out = []
    for x in subs or []:
        c, sub = x[0], x[1]
        if S in anom_norm(sub):
            out.append((str(c), anom_fmt_norm(x[2] if len(x) > 2 else None)))
    return out


def anom_text_for(text, fmt):
    """ЧИСТА: нейтральне спостереження у короткому або повному форматі.

    Це не «сигнал з кабінету»: аномалія привертає увагу до зміни активності,
    але не обіцяє напрямок і не є рекомендацією до входу.
    """
    if isinstance(text, dict):
        if fmt == 'full':
            return '👤 <i>Ваше спостереження з кабінету</i>\n' + (text.get('full') or text.get('short') or '')
        return text.get('short') or text.get('full') or ''
    return '👤 <i>Ваше спостереження з кабінету</i>\n' + str(text or '')


def anom_personal_send(symbol, text):
    """Розіслати ⚠ сигнал монети підписникам (кожному — у його форматі).
    → (надіслано, помилок)."""
    rc = anom_recipients_fmt(anom_subs(), symbol)
    if not rc:
        return 0, 0
    try:
        from web.tg_outbox import send as tg_send   # 👥 23.12: черга, не блокує рушій ШІ
    except Exception:
        return 0, len(rc)
    ok = bad = 0
    for chat, fmt in rc:
        try:
            if tg_send(chat, anom_text_for(text, fmt)):
                ok += 1
            else:
                bad += 1
        except Exception:
            bad += 1
    return ok, bad


# ── 🧪 ТЕСТОВІ (paper) угоди бота — лише читання (вимога 08.11) ─────────
PAPER_TTL = 2.0                 # спільний кеш знімка (сторінки опитують часто)
PAPER_CLOSED_SHOW = 50          # скільки останніх закритих paper-угод віддаємо
PAPER_CLOSED_PERIOD_MAX = 500   # 28.12: стеля закритих угод за ОБРАНИЙ період


def closed_in_period(rows, t_from=None, t_to=None, limit=PAPER_CLOSED_PERIOD_MAX):
    """28.12 (ЧИСТА): закриті угоди, чий closed_at у [from, to) — ТЕ САМЕ
    правило, що stats_for_period (картки P&L). Новіші першими. Без меж —
    останні PAPER_CLOSED_SHOW (як раніше)."""
    def _f(v):
        try:
            return float(v) if v not in (None, '') else None
        except (TypeError, ValueError):
            return None
    a, b = _f(t_from), _f(t_to)
    rows = list(rows or [])
    if a is None and b is None:
        return rows[-PAPER_CLOSED_SHOW:][::-1]
    out = []
    for c in rows:
        t = _f((c or {}).get('closed_at'))
        if t is None or (a is not None and t < a) or (b is not None and t >= b):
            continue
        out.append(c)
    return out[-int(limit):][::-1]
_PAPER_POS_KEYS = ('symbol', 'side', 'entry_price', 'current_price', 'pnl_pct',
                   'pnl_net', 'paper_size', 'opened_at', 'opened_by', 'manual_sl',
                   'manual_tp', 'manual_tp1', 'tp1_done', 'spring_open', 'mmd',
                   'spring_fire', 'exh_trail', 'exh', 'spring_open_tgt',
                   # 15.11: ті самі поля, що таблиця бота (Side, 📌, 🚨-трейл, SL-TF)
                   'ob4h', 'ob1h', 'manual_mode', 'manual_sl_tf', 'manual_sl_src',
                   'sl_breakeven', 'sbr_trail',
                   # ➕ усереднення (24.11)
                   'cab_avg_n', 'cab_tranches',
                   # 🧮 16.12: угода QM ↔ банер VSV-Trend
                   'qm_trend',
                   # 🏦 22.12: реальна книга — плече й ліквідація з Bybit
                   'leverage', 'liq_price', 'pnl_source', 'qty',
                   'ai_src')   # 28.12: з якої Пружини відкрив ШІ
_PAPER_CLOSED_KEYS = ('symbol', 'side', 'entry_price', 'exit_price', 'opened_at',
                      'closed_at', 'pnl_pct', 'reason', 'opened_by', 'peak_pnl_pct',
                      'was_manual', 'cab_avg_n', 'exit_pnl_pct', 'exit_avg_price',
                      # 15.12: тип стопа в причині · ✂️ часткові виходи (TP-1 50%)
                      'sl_kind', 'tp_src', 'partial', 'part_open', 'part_pct',
                      'remaining_pct', 'reason_detail', 'ai_src')   # 28.12: що саме спрацювало
_paper_cache = {'at': 0.0, 'data': None, 'sig': None}
# 👤 15.12: окремий кеш на КОЖЕН Trade Manager (бот + особисті TM користувачів) —
# інакше знімок однієї книги віддавався б іншому власнику.
_paper_caches = {}


def _tsf(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def trade_state_view(p):
    """ЧИСТА (24.12): колонка «Стан» відкритої угоди — що з угодою ЗАРАЗ.
    Список чипів {k, text, cls, tip}, найважливіший першим. Порожнім не буває:
    за браком подій — відстань до SL і до цілі від поточної ціни."""
    out = []
    side = str(p.get('side') or '').upper()
    sg = 1.0 if side == 'LONG' else -1.0
    en, cur = _tsf(p.get('entry_price')), _tsf(p.get('current_price'))
    lk = p.get('ai_lock') if isinstance(p.get('ai_lock'), dict) else {}
    if lk.get('armed') and lk.get('stop_pct') is not None:
        out.append({'k': 'lock', 'text': f"🔒 фіксація прибутку · стоп +{_tsf(lk['stop_pct']) or 0:.2f}%",
                    'cls': 'up', 'tip': 'Пік угоди пройшов поріг — стоп підтягнуто в прибуток'})
    tr = p.get('ai_trail') if isinstance(p.get('ai_trail'), dict) else {}
    key = tr.get('applied') or ''
    v = ((tr.get('v') or {}).get(key) or {}) if key else {}
    if key and v.get('on_t'):
        out.append({'k': 'trail', 'text': f'📈 трейл ШІ {key}R', 'cls': 'up',
                    'tip': 'Трейл прибутку ШІ озброєно — стоп іде за піком'})
    et = p.get('exh_trail') if isinstance(p.get('exh_trail'), dict) else {}
    if et.get('stop_px'):
        out.append({'k': 'exh', 'text': '🎯 відкат від вершини · стоп ' + f"{_tsf(et['stop_px']):.6g}",
                    'cls': 'up', 'tip': 'Кульмінація руху — стоп за вершиною'})
    if p.get('tp1_done'):
        out.append({'k': 'tp1', 'text': '✓ TP-1 виконано' + (' · БЗ' if p.get('sl_breakeven') else ''),
                    'cls': 'up', 'tip': 'Частину позиції зафіксовано' + (', стоп у беззбитку' if p.get('sl_breakeven') else '')})
    elif p.get('sl_breakeven'):
        out.append({'k': 'be', 'text': '⚖️ стоп у беззбитку', 'cls': 'up', 'tip': 'Стоп перенесено на вхід + комісії'})
    if p.get('manual_mode'):
        out.append({'k': 'manual', 'text': '📌 ручне керування', 'cls': 'mute',
                    'tip': 'Угоду закривають лише ваші рівні (бот не втручається)'})
    else:
        ax = p.get('ai_exit') if isinstance(p.get('ai_exit'), dict) else {}
        if ax.get('verdict_ua') and (p.get('ai_escort') or p.get('ai_owned')
                                    or str(p.get('opened_by') or '').strip().lower().startswith('ai')):
            vu = str(ax['verdict_ua'])
            out.append({'k': 'ai', 'text': '🤖 ШІ: ' + vu[:48], 'cls': 'dn' if ax.get('ready') else 'mute',
                        'tip': 'Вердикт виходу ШІ: ' + vu})
        elif p.get('ai_escort') or p.get('ai_owned'):
            out.append({'k': 'ai', 'text': '🤖 веде ШІ', 'cls': 'mute', 'tip': 'Угоду супроводжує ШІ бота'})
    if en and cur:
        sl = _tsf(p.get('manual_sl'))
        tp = _tsf(p.get('manual_tp')) or _tsf(p.get('manual_tp1'))
        bits, tip = [], []
        if sl:
            d = sg * (cur - sl) / cur * 100.0
            bits.append(f'SL {d:.2f}%')
            tip.append(f'до стоп-лосу {d:.2f}% від поточної ціни')
        if tp:
            d = sg * (tp - cur) / cur * 100.0
            bits.append(f'TP {d:.2f}%')
            tip.append(f'до тейк-профіту {d:.2f}%')
        if bits:
            out.append({'k': 'dist', 'text': 'до ' + ' · '.join(bits), 'cls': 'mute', 'tip': ' · '.join(tip)})
        elif not out:
            mv = sg * (cur - en) / en * 100.0
            out.append({'k': 'move', 'text': ('у плюсі' if mv >= 0 else 'у мінусі') + ' · без SL / TP',
                        'cls': 'up' if mv >= 0 else 'dn', 'tip': 'Рівні SL і TP не виставлено'})
    if not out:
        out.append({'k': 'open', 'text': 'відкрита', 'cls': 'mute', 'tip': ''})
    return out[:3]


def paper_pos_view(p, spring=None):
    """ЧИСТА: відкрита paper-позиція → поля для кабінету (без службових)."""
    out = {k: p.get(k) for k in _PAPER_POS_KEYS if p.get(k) is not None}
    try:
        out['state'] = trade_state_view(p)
    except Exception:
        pass
    try:                            # 🎨 24.12: рівні з джерелом + діючий стоп бота
        from detection.term_orders import levels_view as _lv
        out['lvl'] = _lv(p)
    except Exception:
        pass
    if spring:
        out['spring'] = {k: spring.get(k) for k in ('charge', 'state', 'label', 'dir', 'restored')}
    return out


# ═══ 🏷 28.12: ФІЛЬТР P&L ЗА ВИДАМИ УГОД (категорія = картинка угоди) ═══
TRADE_CAT_MAX = 40


def _signal_labels():
    """detection/signal_labels.py — без пакета (detection/__init__ тягне pybit)."""
    m = sys.modules.get('detection.signal_labels')
    if m is not None:
        return m
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'detection', 'signal_labels.py')
    spec = importlib.util.spec_from_file_location('detection.signal_labels', p)
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.signal_labels'] = m
    spec.loader.exec_module(m)
    return m


def trade_cat(raw):
    """ЧИСТА: вид угоди = ТЕ, що вирішує її картинку (правило signalIconHtml /
    signal_labels.icon_of): двигун з ENGINE_ICON_OVERRIDE, інакше код сигналу.
    Ручні варіанти (manual_ui…) — один вид 'manual'; без мітки — 'other'."""
    if not raw:
        return 'other'
    try:
        sl = _signal_labels()
        eng = sl.engine_code_of(raw)
        if eng and eng in sl.ENGINE_ICON_OVERRIDE:
            return eng
        code = sl.signal_code_of(raw)
    except Exception:
        code = str(raw).split(' · ', 1)[0].split(' → ', 1)[0].strip()
    if code.startswith('manual'):
        return 'manual'
    return code or 'other'


AI_SRC_CATS = {'ai_wl': 'ШІ · 🌀 Пружина WATCHLIST', 'ai_scan': 'ШІ · 🔭 Пружина — скан біржі'}


def trade_cat_of(c, wl=None):
    """ЧИСТА (28.12): вид угоди з урахуванням Пружини, з якої відкрив ШІ:
    'ai' → 'ai_wl' / 'ai_scan'. Джерело — `ai_src` угоди (з 28.12); старі
    угоди без нього — за WATCHLIST (скан монет WATCHLIST у таблицю не бере,
    🌀 Пружина — лише WATCHLIST), без WATCHLIST — 'ai'."""
    c = c or {}
    k = trade_cat(c.get('opened_by'))
    if k != 'ai':
        return k
    src = c.get('ai_src')
    if src not in ('wl', 'scan') and wl is not None:
        src = 'wl' if str(c.get('symbol') or '').upper() in wl else 'scan'
    return 'ai_' + src if src in ('wl', 'scan') else 'ai'


def trade_cat_label(cat):
    """ЧИСТА: людська назва виду (бейдж двигуна або сигналу)."""
    if cat == 'other':
        return 'Без мітки'
    if cat in AI_SRC_CATS:
        return AI_SRC_CATS[cat]
    try:
        sl = _signal_labels()
        return sl.ENGINE_BADGES.get(cat) or sl.SIGNAL_BADGES.get(cat) or cat
    except Exception:
        return cat


def xcat_norm(raw):
    """ЧИСТА: ?xcat=a,b → множина вимкнених видів (≤ TRADE_CAT_MAX)."""
    out = set()
    for x in str(raw or '').split(','):
        x = x.strip()
        if x and len(x) <= 40 and len(out) < TRADE_CAT_MAX:
            out.add(x)
    return out


def trade_cats(closed, positions=(), parts=(), wl=None):
    """ЧИСТА: види угод, що є в обраному періоді (закриті + часткові) і серед
    відкритих: [{key, label, sample, n, open}], більше закритих — першим."""
    agg = {}

    def _add(c, field):
        raw = (c or {}).get('opened_by') or ''
        k = trade_cat_of(c, wl)
        a = agg.setdefault(k, {'key': k, 'label': trade_cat_label(k), 'sample': raw,
                               'n': 0, 'open': 0})
        a[field] += 1
        if not a['sample'] and raw:
            a['sample'] = raw
    for c in closed or ():
        if not (c or {}).get('partial'):
            _add(c, 'n')
    for c in parts or ():
        k = trade_cat_of(c, wl)
        if k not in agg:
            _add(c, 'n')
    for p in positions or ():
        _add(p, 'open')
    return sorted(agg.values(), key=lambda a: (-a['n'], -a['open'], a['key']))[:TRADE_CAT_MAX]


def cat_keep(xcat, wl=None):
    """ЧИСТА: предикат «угода не вимкнена фільтром видів»."""
    xs = set(xcat or ())
    return lambda c: trade_cat_of(c, wl) not in xs


def paper_closed_view(c):
    """ЧИСТА: закрита paper-угода → поля кабінету + віртуальний нетто $."""
    out = {k: c.get(k) for k in _PAPER_CLOSED_KEYS if c.get(k) is not None}
    pr = c.get('paper_result') or {}
    if pr.get('net_usd') is not None:
        out['net_usd'] = pr.get('net_usd')
        out['roi_pct'] = pr.get('roi_margin_pct')
    parts = [p for p in (c.get('paper_parts') or []) if isinstance(p, dict)]
    if parts:                       # ✂️ угода мала часткові виходи
        out['parts_n'] = len(parts)
        out['parts'] = [{'t': p.get('t'), 'px': p.get('px'), 'pct': p.get('pct'),
                         'net_usd': p.get('net_usd'), 'reason': p.get('reason')} for p in parts]
    return out


def real_closed_view(c):
    """🏦 ЧИСТА (22.12): закрита РЕАЛЬНА угода → ті самі поля, що paper-рядок
    сайту. $ — `pnl_usd` (факт Bybit closedPnl, коли звірено), ROI — з
    розкладу біржі; часткові виходи — `real_parts`."""
    out = {k: c.get(k) for k in _PAPER_CLOSED_KEYS if c.get(k) is not None}
    if c.get('pnl_usd') is not None:
        out['net_usd'] = c.get('pnl_usd')
    ex = c.get('exchange') if isinstance(c.get('exchange'), dict) else {}
    if ex.get('roi_pct') is not None:
        out['roi_pct'] = ex.get('roi_pct')
    if ex.get('leverage') is not None:
        out['leverage'] = ex.get('leverage')
    out['pnl_source'] = c.get('pnl_source') or ''
    parts = [p for p in (c.get('real_parts') or []) if isinstance(p, dict)]
    if parts:
        out['parts_n'] = len(parts)
        out['parts'] = [{'t': p.get('t'), 'px': p.get('px'), 'pct': p.get('pct'),
                         'net_usd': p.get('net_usd'), 'reason': p.get('reason')} for p in parts]
    return out


def real_account_view(wallet, settings, n_open=0) -> dict:
    """🏦 ЧИСТА (22.12): рядок рахунку реальної книги — ті самі поля, що картка
    тестового балансу (equity / вільно / плече / комісія). Числа — ЛИШЕ біржа;
    немає відповіді → `ok: False` (не «$0»)."""
    w = wallet if isinstance(wallet, dict) else {}
    s = settings if isinstance(settings, dict) else {}

    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    out = {'book': 'real', 'ok': bool(w.get('ok')) and _f(w.get('wallet')) is not None,
           'wallet': _f(w.get('wallet')), 'equity': _f(w.get('equity')),
           'available': _f(w.get('available')), 'upnl': _f(w.get('upnl')),
           'stale': bool(w.get('stale')), 'at': w.get('at'),
           'leverage': s.get('leverage'), 'fee_pct': s.get('paper_fee_pct', 0.055),
           'max_open': s.get('max_open_positions'), 'open_n': int(n_open or 0),
           'enabled': bool(s.get('enabled'))}
    if out['equity'] is None:
        out['equity'] = out['wallet']
    out['balance'] = out['equity']
    out['closed_balance'] = out['wallet']
    out['deposit'] = out['wallet']
    if not out['ok'] and w.get('reason'):
        out['reason'] = str(w.get('reason'))[:200]
    return out


def paper_book_sig(tm, book='paper'):
    """Дешевий підпис paper-книги: склад відкритих і закритих угод. Будь-яке
    видалення / закриття / відкриття міняє його → кеш знімка не віддає
    угоду, якої в боті вже немає (кейс 08.11: видалена угода ще висіла)."""
    try:
        rl = book == 'real'
        cl = list(getattr(tm, '_closed_trades' if rl else '_shadow_closed', None) or [])
        op = dict(getattr(tm, '_positions' if rl else '_shadow_positions', None) or {})
        last = cl[-1] if cl else {}
        return (len(cl), last.get('symbol'), last.get('closed_at'),
                tuple(sorted((k, (v or {}).get('opened_at'),
                              len((v or {}).get('real_parts' if rl else 'paper_parts') or []))
                             for k, v in op.items())))
    except Exception:
        return None


def _paper_snapshot_build(tm, book='paper'):
    """Знімок paper-книги з TM (ТІ САМІ числа, що таблиця бота) + кеш.
    Кеш живе ≤ PAPER_TTL І лише поки склад книги не змінився.
    🏦 22.12: `book='real'` — РЕАЛЬНА книга того самого TM тим самим кодом:
    позиції з живими числами Bybit, закриті — факт біржі, рахунок — гаманець."""
    now = time.time()
    rl = book == 'real'
    sig = paper_book_sig(tm, book)
    cache = paper_cache_for(tm, book)
    with _lock:
        if (cache['data'] and now - cache['at'] < PAPER_TTL
                and sig is not None and sig == cache['sig']):
            return cache['data']
    st = tm.get_state()
    pos = st.get('positions' if rl else 'shadow_positions') or []
    spr = {}
    try:
        sc = _scanner()
        if sc is not None and hasattr(sc, 'spring_for'):
            spr = sc.spring_for([p.get('symbol') for p in pos]) or {}
    except Exception:
        spr = {}
    # 🏷 OB 4H / 1H у полі Side — та сама памʼять сканера, що в таблиці бота.
    try:
        sc = _scanner()
        if sc is not None and hasattr(sc, 'ob_mark_for'):
            syms = [p.get('symbol') for p in pos]
            m4 = sc.ob_mark_for(syms) or {}
            try:
                m1 = sc.ob_mark_for(syms, tf='1h') or {}
            except TypeError:
                m1 = {}
            for p in pos:
                S = str(p.get('symbol') or '').upper()
                if m4.get(S):
                    p['ob4h'] = m4[S]
                if m1.get(S):
                    p['ob1h'] = m1[S]
    except Exception:
        pass
    # 🧮 16.12: угоди QM ↔ банер VSV-Trend (та сама функція, що в таблиці бота)
    try:
        from detection.quasimodo import trade_trend_view
        from detection.fuel_filter import get_fuel_filter as _gff
        _ff = _gff()
        live = (_ff.banners_now() or {}).get('new') if _ff and hasattr(_ff, 'banners_now') else None
        for p in pos:
            tv = trade_trend_view(p, live)
            if tv:
                p['qm_trend'] = tv
    except Exception:
        pass
    # 🚨 Сигнал угоди (той самий `dec_trade_for`, що колонка 🚨 у боті).
    try:
        from detection.fuel_filter import get_fuel_filter, mmd_trade_key
        ff = get_fuel_filter()
        dm = ff.dec_trade_for([(p.get('symbol'), p.get('side'), p.get('opened_at'))
                               for p in pos]) if ff else {}
        for p in pos:
            k = mmd_trade_key(p.get('symbol'), p.get('side'), p.get('opened_at'))
            if k in (dm or {}):
                p['mmd'] = dm[k]
    except Exception:
        pass
    # 💥 Виснаження (процес вистрілу) — ЛИШЕ кеш TM, той самий, що колонка бота.
    for p in pos:
        try:
            sf = tm._spring_fire_view(p.get('symbol'), fetch=False)
        except Exception:
            sf = None
        if sf:
            p['spring_fire'] = sf
        try:
            ex = tm.trade_exh_for(p, sf, p.get('current_price'))
        except Exception:
            ex = None
        if ex:
            p['exh'] = ex
    if rl:
        try:
            wal = tm.wallet_info() if getattr(tm, 'bybit', None) is not None else {
                'ok': False, 'reason': 'ключі біржі не підключено'}
        except Exception as e:
            wal = {'ok': False, 'reason': str(e)[:200]}
        data = {
            'book': 'real',
            'account': real_account_view(wal, st.get('settings') or {}, len(pos)),
            'stats_all': st.get('stats') or {},
            'positions': [paper_pos_view(p, spr.get(str(p.get('symbol') or '').upper())) for p in pos],
            'closed': [real_closed_view(c) for c in (st.get('closed_trades') or [])[-PAPER_CLOSED_SHOW:]][::-1],
            'closed_parts': [real_closed_view(c) for c in (st.get('closed_parts') or [])][::-1],
            '_closed_src': list(st.get('closed_trades') or []),
            'enabled': bool(st.get('enabled')),
            'has_key': getattr(tm, 'bybit', None) is not None and bool(
                getattr(getattr(tm, 'bybit', None), 'api_key', None)),
        }
        with _lock:
            cache.update(at=now, data=data, sig=sig)
        return data
    data = {
        'book': 'paper',
        'account': st.get('paper_account') or {},
        'stats_all': st.get('shadow_stats') or {},
        'positions': [paper_pos_view(p, spr.get(str(p.get('symbol') or '').upper())) for p in pos],
        'closed': [paper_closed_view(c) for c in (st.get('shadow_closed') or [])[-PAPER_CLOSED_SHOW:]][::-1],
        # ✂️ 15.12: часткові виходи (TP-1 50%) ще ВІДКРИТИХ угод — окремі рядки закритих
        'closed_parts': [paper_closed_view(c) for c in (st.get('shadow_closed_parts') or [])][::-1],
        '_closed_src': list(st.get('shadow_closed') or []),
        'test_mode': bool((st.get('settings') or {}).get('test_mode', True)),
    }
    with _lock:
        cache.update(at=now, data=data, sig=sig)
    return data


def paper_cache_for(tm, book='paper'):
    """Кеш знімка paper-книги САМЕ цього Trade Manager (бот — спільний
    `_paper_cache`, користувач — свій запис за uid власника). 🏦 22.12: реальна
    книга — окремий запис (`<uid>|real`), знімки книг не змішуються."""
    uid = getattr(tm, 'owner_uid', None)
    if uid is None and book != 'real':
        return _paper_cache
    key = ('bot' if uid is None else str(uid)) + ('|real' if book == 'real' else '')
    with _lock:
        return _paper_caches.setdefault(key, {'at': 0.0, 'data': None, 'sig': None})


def real_source(perms, is_admin) -> str:
    """🏦 ЧИСТА (22.12): чию РЕАЛЬНУ книгу показати → 'bot' (адміністратор —
    реальні угоди бота) | 'own' (користувач з правом на реальну книгу —
    🏦 «Реальний термінал» або «Торгівля real») | '' (немає права)."""
    p = perms or {}
    if is_admin:
        return 'bot'
    return 'own' if (p.get('term_real') or p.get('trade_real')) else ''


TRADE_MAP_LIMIT = 30      # 📌 30.12: скільки закритих угод монети показати на графіку


def _tm_num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f > 0 else None


def trade_map_row(c, book, is_open=False, price=None):
    """📌 ЧИСТА (30.12): угода → об'єкт графіка. Рівні — ПЕРШІ, з якими угоду
    відкрито (`lv_open`), інакше останні з запису (старі угоди)."""
    lv = c.get('lv_open') if isinstance(c.get('lv_open'), dict) else {}
    side = str(c.get('side') or c.get('direction') or '').upper()
    if side not in ('LONG', 'SHORT'):
        return None
    entry = _tm_num(c.get('entry_price'))
    t0 = _tsf(c.get('opened_at'))
    if entry is None or t0 is None:
        return None
    parts = c.get('paper_parts') or c.get('real_parts') or []
    tp1_t = None
    for x in parts if isinstance(parts, list) else []:
        tt = _tsf((x or {}).get('t'))
        if tt is not None:
            tp1_t = tt if tp1_t is None else min(tp1_t, tt)
    row = {'book': book, 'side': side, 'entry': entry, 'opened_at': t0,
           'sl': _tm_num(lv.get('sl')) or _tm_num(c.get('manual_sl')) or _tm_num(c.get('sl_price')),
           'tp1': _tm_num(lv.get('tp1')) or _tm_num(c.get('manual_tp1')),
           'tp2': _tm_num(lv.get('tp2')) or _tm_num(c.get('manual_tp')) or _tm_num(c.get('tp_price')),
           'lv_first': bool(lv), 'tp1_t': tp1_t, 'opened_by': c.get('opened_by') or '',
           'open': bool(is_open)}
    if is_open:
        row['price'] = _tm_num(price) or _tm_num(c.get('current_price'))
        row['tp1_done'] = bool(c.get('tp1_done'))
    else:
        row['closed_at'] = _tsf(c.get('closed_at'))
        row['exit'] = _tm_num(c.get('exit_price'))
        row['pnl_pct'] = c.get('pnl_pct')
        row['reason'] = c.get('reason') or ''
        if row['closed_at'] is None or row['exit'] is None:
            return None
    return row


def trade_map_rows(closed, positions, symbol, book, prices=None, limit=TRADE_MAP_LIMIT):
    """📌 ЧИСТА (30.12): угоди ОДНІЄЇ монети книги → рядки графіка
    (відкриті + останні `limit` закритих, найновіші першими)."""
    S = str(symbol or '').upper()
    out = []
    for p in positions or ():
        if str((p or {}).get('symbol') or '').upper() != S:
            continue
        r = trade_map_row(p, book, True, (prices or {}).get(S))
        if r:
            out.append(r)
    cl = [c for c in closed or () if str((c or {}).get('symbol') or '').upper() == S]
    cl.sort(key=lambda c: _tsf(c.get('closed_at')) or 0, reverse=True)
    for c in cl[:int(limit)]:
        r = trade_map_row(c, book)
        if r:
            out.append(r)
    return out


def trade_manageable(perms, is_admin, book, tm) -> bool:
    """📌 30.12 (ЧИСТА): відкриту угоду книги можна вести з графіка — тобто панель
    торгівлі (`/api/me/terminal/*`) працює саме з цим Trade Manager: адміністратор →
    TM бота; користувач → лише ВЛАСНИЙ TM (owner_uid), книга з прав терміналу."""
    try:
        from web.user_perms import terminal_books
    except Exception:
        try:
            import importlib.util as _iu, os as _os
            _sp = _iu.spec_from_file_location('_vsv_up', _os.path.join(_os.path.dirname(__file__), 'user_perms.py'))
            _m = _iu.module_from_spec(_sp); _sp.loader.exec_module(_m)
            terminal_books = _m.terminal_books
        except Exception:
            terminal_books = None
    if terminal_books is None or book not in terminal_books(perms or {}):
        return False
    own = getattr(tm, 'owner_uid', None) is not None
    return bool(is_admin) != own


def fund_show_of(info, is_admin):
    """💰 ЧИСТА (30.12): чи показувати таблицю Funding на головній. Вибір
    людини (`fund_show`) сильніший; не вибирав — адміністратору ПОКАЗУЄМО
    (він веде бота), користувачу — ні."""
    v = (info or {}).get('fund_show')
    if v is None:
        return bool(is_admin)
    return bool(v)


def paper_source(perms, is_admin, want_own):
    """ЧИСТА: чию paper-книгу показати → 'bot' | 'own' | None (немає права).
    Адміністратор — завжди бот (його тестова книга і є книга бота).
    Користувач: own — його власна (право 🧪 «Тестовий термінал»), bot —
    перегляд книги бота (право «P&L тестових угод бота»)."""
    p = perms or {}
    if is_admin:
        return 'bot' if p.get('sec_paper', True) else None
    if want_own:
        return 'own' if p.get('term_paper') else None
    return 'bot' if p.get('sec_paper') else None


# ── 💧 ПРОФІЛЬ ЛІКВІДНОСТІ на графіку кабінету (вимога 09.11) ──────────────
# Розрахунок — ТОЙ САМИЙ `liq_scan.scan_one`, що режим однієї монети на
# 📡 Tickr (драбина + вердикт); відрізняється лише дрібніший крок сходинок,
# щоб профіль на графіку мав «рядки», як Volume Profile у TradingView.
# Рахується ЛИШЕ за кнопкою (через спільну чергу сканів біржі), спільний кеш.
LIQ_EXCHANGES = ('binance', 'bybit')
LIQ_BARS = (24, 48, 72, 120, 168, 240, 336, 504, 720, 1000)
LIQ_BARS_DEFAULT = 168
LIQ_RES = {'fine': 0.0025, 'mid': 0.005, 'coarse': 0.0125}
LIQ_RES_DEFAULT = 'mid'
LIQ_ROWS = 120
LIQ_MIN_ROW_PCT = 0.3        # профілю потрібні й дрібні сходинки (драбина Tickr — 1%)
LIQ_TTL = 120.0
# ⚖ НАВАНТАЖЕННЯ БІРЖІ (вимога 09.11). Запити кабінету йдуть з IP СЕРВЕРА —
# того самого, яким живе бот. Тому:
#  1) СИРІ дані (ціна · OI · свічки → рівні) кешуються на (монета, біржа,
#     глибина) — крок сходинок рахується з них БЕЗ мережі, тож сто кліків по
#     BTC з різним масштабом = один запит на `LIQ_TTL`;
#  2) кожен користувач може змусити сервер піти на біржу не частіше ніж раз
#     на `LIQ_USER_COOLDOWN` (кеш — без обмежень);
#  3) біржа відповіла лімітом / блоком IP → ПАУЗА всім запитам кабінету до
#     неї на `LIQ_PAUSE_SEC`, щоб не з'їсти ліміт бота;
#  4) основний шлях — БРАУЗЕР користувача тягне сирі дані сам (його IP) і
#     надсилає їх на розрахунок (`liq_from_client`); сервер — лише фолбек.
LIQ_USER_COOLDOWN = 30.0
LIQ_PAUSE_SEC = 300.0
LIQ_CALC_COOLDOWN = 2.0       # клієнтський шлях: лише арифметика (~10 мс)
LIQ_CLIENT_MAX_BARS = 1000
_liq_cache = {}               # (sym, ex, bars) → (ts, сирі дані + рівні)
_liq_user_at = {}             # користувач → час останнього походу на біржу
_liq_calc_at = {}             # користувач → час останнього розрахунку з браузера
_liq_pause = {}               # біржа → до коли пауза
_liq_lock = threading.Lock()


def liq_params(exchange=None, bars=None, res=None):
    """Нормалізувати параметри профілю: невідоме → дефолт."""
    ex = (exchange or '').lower()
    ex = ex if ex in LIQ_EXCHANGES else LIQ_EXCHANGES[0]
    try:
        b = int(bars)
    except (TypeError, ValueError):
        b = LIQ_BARS_DEFAULT
    b = b if b in LIQ_BARS else LIQ_BARS_DEFAULT
    r = res if res in LIQ_RES else LIQ_RES_DEFAULT
    return ex, b, r


def liq_view(out, sym, ex, bars, res):
    """Те, що потрібно графіку: сходинки + підсумок + вердикт (без зайвого)."""
    out = out or {}
    if not out.get('ok'):
        return {'ok': False, 'symbol': sym, 'exchange': ex, 'bars': bars, 'res': res,
                'reason': out.get('reason') or 'немає даних'}
    rows = []
    for r in out.get('rows') or []:
        try:
            lo, hi = float(r['price']), float(r.get('price_hi') or r['price'])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({'lo': lo, 'hi': hi, 'usd': float(r.get('usd') or 0),
                     'pct': float(r.get('pct') or 0), 'dir': r.get('dir'),
                     'dist': r.get('dist_pct')})
    # 🧲 магніт — найбільша сходинка (та сама, що «найбільший магніт» у
    # вердикті Tickr); сирі числа з `magnet_row`, а не форматований підпис.
    mag = None
    m = out.get('magnet_row') or {}
    try:
        if m.get('price') is not None:
            lo = float(m['price'])
            mag = {'lo': lo, 'hi': float(m.get('price_hi') or lo),
                   'pct': float(m.get('pct') or 0), 'usd': float(m.get('usd') or 0),
                   'dist': m.get('dist_pct'), 'dir': m.get('dir')}
    except (TypeError, ValueError):
        mag = None
    return {'ok': True, 'symbol': sym, 'exchange': out.get('exchange') or ex,
            'magnet': mag,
            'bars': bars, 'res': res, 'price': out.get('price'),
            'step': out.get('step'), 'total_usd': out.get('total_usd'),
            'above_pct': out.get('above_pct'), 'below_pct': out.get('below_pct'),
            'pull': out.get('pull'), 'verdict': out.get('verdict'),
            'verdict_parts': out.get('verdict_parts'),
            'oi_usd': out.get('oi_usd'), 'took_sec': out.get('took_sec'),
            'at': out.get('fetched_at') or time.time(), 'rows': rows}


def liq_step(v):
    """Явний крок сходинки (у ціні) від сторінки: число > 0, інакше None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return float('%.6g' % f) if f > 0 and f == f and f != float('inf') else None


def liq_pause_left(ex, now=None):
    """Скільки секунд ще триває пауза запитів кабінету до біржі (0 — немає)."""
    now = time.time() if now is None else now
    return max(0.0, _liq_pause.get(ex, 0.0) - now)


def _liq_render(raw, levels, sym, ex, b, r, st, now, src):
    """Драбина під потрібний крок із сирих даних — БЕЗ мережі."""
    from detection import liq_scan
    out = liq_scan.summarise_raw(raw, rows=LIQ_ROWS, step_pct=LIQ_RES[r],
                                 step_usd=st, min_row_pct=LIQ_MIN_ROW_PCT,
                                 levels=levels)
    v = liq_view(out, sym, ex, b, r)
    if v.get('ok'):
        v['src'] = src
        v['age'] = max(0, int(now - (raw.get('fetched_at') or now)))
    return v


def liq_profile(symbol, exchange=None, bars=None, res=None, now=None, runner=None,
                step=None, user=None):
    """Профіль ліквідності монети з сервера (фолбек браузерного шляху).

    Кеш — СИРІ дані на (монета, біржа, глибина), `LIQ_TTL`; крок (`step` з
    видимого діапазону графіка або `res` — % ціни) застосовується до них без
    нового запиту. Похід на біржу — не частіше `LIQ_USER_COOLDOWN` на
    користувача; блок біржі → пауза `LIQ_PAUSE_SEC`."""
    sym = norm_symbol(symbol)
    if not valid_symbol(sym):
        return {'ok': False, 'reason': 'невірна назва монети'}
    ex, b, r = liq_params(exchange, bars, res)
    st = liq_step(step)
    now = time.time() if now is None else now
    key = (sym, ex, b)
    hit = _liq_cache.get(key)
    if not (hit and now - hit[0] < LIQ_TTL):
        left = liq_pause_left(ex, now)
        if left > 0:
            return {'ok': False, 'paused': int(left) + 1,
                    'reason': f'{ex.upper()} тимчасово обмежила запити — '
                              f'пауза ще {int(left) + 1} с'}
        uk = str(user) if user is not None else None
        with _liq_lock:
            last = _liq_user_at.get(uk, 0.0) if uk else 0.0
            if uk and now - last < LIQ_USER_COOLDOWN:
                w = int(LIQ_USER_COOLDOWN - (now - last)) + 1
                return {'ok': False, 'retry_in': w,
                        'reason': f'зачекайте {w} с — запит до біржі не частіше '
                                  f'ніж раз на {int(LIQ_USER_COOLDOWN)} с'}
            if uk:
                _liq_user_at[uk] = now
                if len(_liq_user_at) > 2000:
                    for k in sorted(_liq_user_at, key=_liq_user_at.get)[:500]:
                        _liq_user_at.pop(k, None)
        if runner is None:
            from detection import liq_scan, scan_queue

            def runner(sym, ex, b):
                # Ім'я завдання БЕЗ кроку → однакові запити зливаються в черзі.
                return scan_queue.run(
                    f'info:liq:{sym}:{ex}:{b}',
                    lambda: liq_scan.fetch_one_raw(exchange=ex, symbol=sym, bars=b),
                    source='info', timeout=180.0)
        try:
            raw = runner(sym, ex, b)
        except Exception as e:
            raw = {'ok': False, 'reason': f'помилка: {str(e)[:100]}'}
        raw = raw or {}
        if raw.get('blocked'):
            _liq_pause[ex] = now + LIQ_PAUSE_SEC
            print(f'[INFO] 💧 {ex} відмовила ({raw.get("blocked")}) — пауза '
                  f'запитів кабінету {int(LIQ_PAUSE_SEC)} с')
            return {'ok': False, 'paused': int(LIQ_PAUSE_SEC),
                    'reason': f'{ex.upper()} обмежила запити — пауза '
                              f'{int(LIQ_PAUSE_SEC // 60)} хв'}
        if not raw.get('ok'):
            return liq_view(raw, sym, ex, b, r)
        from detection import liq_scan
        lv = liq_scan.build_levels(raw.get('klines') or [], raw['oi_usd'],
                                   raw['price'], symbol=sym)
        hit = (now, raw, lv)
        _liq_cache[key] = hit
        if len(_liq_cache) > 200:
            for k in sorted(_liq_cache, key=lambda k: _liq_cache[k][0])[:50]:
                _liq_cache.pop(k, None)
    return _liq_render(hit[1], hit[2], sym, ex, b, r, st, now, 'server')


def liq_client_raw(body):
    """Сирі дані, які браузер узяв у біржі сам → формат `fetch_one_raw`.

    Перевіряємо форму й межі; чужого кешу НЕ наповнюємо (дані від клієнта
    бачить лише він сам)."""
    body = body or {}
    try:
        price = float(body.get('price'))
        oi = float(body.get('oi_usd'))
    except (TypeError, ValueError):
        return None, 'немає ціни / OI'
    if not (price > 0 and oi > 0) or price != price or oi != oi \
            or price == float('inf') or oi == float('inf'):
        return None, 'невірні ціна / OI'
    kl = body.get('klines')
    if not isinstance(kl, list) or not (24 <= len(kl) <= LIQ_CLIENT_MAX_BARS):
        return None, 'невірна кількість свічок'
    bars = []
    for x in kl:
        if not isinstance(x, (list, tuple)) or len(x) < 4:
            continue
        try:
            h, l, c, v = (float(x[0]), float(x[1]), float(x[2]), float(x[3]))
        except (TypeError, ValueError):
            continue
        bars.append({'h': h, 'l': l, 'c': c, 'v': v})
    if len(bars) < 24:
        return None, 'замало свічок'
    return {'ok': True, 'price': price, 'oi_usd': oi, 'klines': bars,
            'took_sec': None, 'fetched_at': time.time()}, ''


def liq_from_client(body, user=None, now=None):
    """💧 Профіль із даних, завантажених БРАУЗЕРОМ (IP користувача)."""
    body = body or {}
    sym = norm_symbol(body.get('symbol') or '')
    if not valid_symbol(sym):
        return {'ok': False, 'reason': 'невірна назва монети'}
    ex, b, r = liq_params(body.get('exchange'), body.get('bars'), body.get('res'))
    now = time.time() if now is None else now
    uk = str(user) if user is not None else None
    if uk:
        with _liq_lock:
            if now - _liq_calc_at.get(uk, 0.0) < LIQ_CALC_COOLDOWN:
                return {'ok': False, 'retry_in': int(LIQ_CALC_COOLDOWN) + 1,
                        'reason': 'занадто часто — зачекайте секунду'}
            _liq_calc_at[uk] = now
            if len(_liq_calc_at) > 2000:
                for k in sorted(_liq_calc_at, key=_liq_calc_at.get)[:500]:
                    _liq_calc_at.pop(k, None)
    raw, why = liq_client_raw(body)
    if raw is None:
        return {'ok': False, 'reason': why}
    raw.update({'exchange': ex, 'symbol': sym, 'bars': len(raw['klines'])})
    try:
        return _liq_render(raw, None, sym, ex, b, r, liq_step(body.get('step')),
                           now, 'browser')
    except Exception as e:
        return {'ok': False, 'reason': f'помилка: {str(e)[:100]}'}


# ═══ 🤖 «РЕКОМЕНДОВАНІ БОТОМ» (вимога 10.11) ════════════════════════════════
# Монети 🌀 Пружини (WATCHLIST), що ПРОХОДЯТЬ її ворота у бік своєї вкладки, +
# усі монети таблиці 🔭 «Пружина — скан біржі». Лише читання памʼяті бота.
REC_TTL = 3.0               # свіже зведення сигналів і чотирьох VSV-банерів
REC_KEYS = ('state', 'label', 'charge', 'dir', 'lean', 'pot_long', 'pot_short',
            'prob_long', 'price', 'tgt_long', 'tgt_short', 'move_long_pct',
            'move_short_pct', 'box_pct', 'squeeze_bars', 'fired', 'bar_t',
            'charge_in')
_rec_cache = {}


def recommended_rows(wl_recs, wl_pass, scan_rows):
    """ЧИСТА: рядки «Рекомендовані ботом» → [{symbol, src, side, …}].

    `wl_pass` — {SYM: {ok, side}} (`SMCScanner.spring_pass_map`); зі скану —
    усі видимі рядки таблиці, бік = вкладка (`spring_gates.tab_side`).
    Монета, що є в обох, береться один раз (WATCHLIST сильніший)."""
    try:
        from detection import spring_gates as _sg
    except Exception:
        _sg = None
    out, seen = [], set()
    for S, rec in (wl_recs or {}).items():
        g = (wl_pass or {}).get(S) or {}
        if not g.get('ok') or g.get('side') not in ('LONG', 'SHORT'):
            continue
        row = {k: (rec or {}).get(k) for k in REC_KEYS}
        row.update({'symbol': S, 'src': 'wl', 'side': g['side']})
        out.append(row)
        seen.add(S)
    for r in scan_rows or []:
        S = str((r or {}).get('symbol') or '').upper()
        if not S or S in seen:
            continue
        side = _sg.tab_side(r) if _sg else (r.get('dir') or r.get('lean'))
        row = {k: r.get(k) for k in REC_KEYS}
        row.update({'symbol': S, 'src': 'scan', 'side': side if side in ('LONG', 'SHORT') else None,
                    'vol_usd': r.get('vol_usd'), 'bybit': r.get('bybit'),
                    'added_at': r.get('added_at')})
        out.append(row)
        seen.add(S)

    out.sort(key=lambda x: (-(rec_prob(x) if rec_prob(x) is not None else -1), x['symbol']))
    return out


def rec_ai_merge(rows, ai_map, ai_recs=None):
    """ЧИСТА: 🤖 ВИБІР ШІ для «Рекомендовані ботом» (вимога 22.11) — ті самі
    рішення, за якими ШІ відкриває СВОЇ угоди (`AiEngine.recommend`).
    • рядок, який ШІ оцінив, несе `ai` {ready, rank, side, scenario, sim, …};
    • готовий вхід ШІ задає бік рядка (ШІ вирішує), бік таблиці лишається в `tab_side`;
    • монета, яку ШІ вважає готовою, але якої немає в таблицях, додається (`src='ai'`);
    • порядок: готові входи ШІ (за рангом) → решта, оцінена ШІ (за рангом) → інші."""
    ai_map = ai_map or {}
    seen = set()
    for r in rows:
        S = r.get('symbol')
        seen.add(S)
        a = ai_map.get(S)
        if not a:
            continue
        r['ai'] = dict(a)
        if a.get('ready') and a.get('side') in ('LONG', 'SHORT'):
            if r.get('side') != a['side']:
                r['tab_side'] = r.get('side')
            r['side'] = a['side']
    for S, a in ai_map.items():
        if S in seen or not a.get('ready') or a.get('side') not in ('LONG', 'SHORT'):
            continue
        rec = (ai_recs or {}).get(S)
        if not rec:
            continue
        row = {k: rec.get(k) for k in REC_KEYS}
        row.update({'symbol': S, 'src': 'ai', 'side': a['side'], 'ai': dict(a)})
        rows.append(row)

    def _k(x):
        a = x.get('ai') or {}
        rk = a.get('rank') if isinstance(a.get('rank'), (int, float)) else -1
        pr = rec_prob(x)
        return (0 if a.get('ready') else (1 if a else 2), -rk if a else 0,
                -(pr if pr is not None else -1), x.get('symbol') or '')
    rows.sort(key=_k)
    return rows


def rec_ai_only(rows, scan_ex=None):
    """ЧИСТА (вимога 22.11): «VSV SIGNALS» = ЛИШЕ угоди, рекомендовані ШІ —
    готова точка входу (`ai.ready`). Кожен рядок отримує біржу джерела `ex`:
    🌀 WATCHLIST → bybit (бари бота), 🔭 скан → біржа скану."""
    sx = str(scan_ex or 'binance').lower()
    out = []
    for r in rows or []:
        a = r.get('ai') or {}
        if not a.get('ready') or r.get('side') not in ('LONG', 'SHORT'):
            continue
        src = r.get('src')
        if src == 'ai':
            src = 'scan' if a.get('src') == 'scan' else 'wl'
        r['ex'] = 'bybit' if src == 'wl' else sx
        out.append(r)
    return out


def rec_prob(row):
    """ЧИСТА: ймовірність у бік рядка (%), None — немає даних. Сортування
    таблиці «Рекомендовані ботом» — за нею (вимога 10.11)."""
    try:
        pl = float(row.get('prob_long'))
    except (TypeError, ValueError):
        return None
    side = row.get('side')
    if side == 'LONG':
        return pl
    if side == 'SHORT':
        return 100.0 - pl
    return None


# ─── 🛰 VSV SIGNALS — ВІДБІР ЗА ЕНЕРГІЄЮ СТИСНЕННЯ, БЕЗ НАПРЯМКУ (24.11) ──
# Вимога: «Відображай всі монети із обох пружин, але відбирай найкращий заряд і
# високу ймовірність відпрацювання. Напрямок не вказуй (він не має 100%
# гарантії) — це має бути інформаційного характеру.» Джерела — ті самі записи
# 🌀 Пружини WATCHLIST і рядки 🔭 скану біржі (лише памʼять); оцінка — ЧИСТА
# `vsv_signal_view`, відбір — ЧИСТА `vsv_signal_rows`. Сторона (LONG/SHORT,
# ймовірність боку, цілі, стопи) у відповідь НЕ потрапляє взагалі.
# 🧭 25.11: окремим полем `hint` — ЙМОВІРНИЙ напрямок (зведення 🌀 натягу ·
# ⚠ order flow · 🤖 сетапу · руху 24 год) з власною впевненістю моделі і
# ФАКТИЧНОЮ точністю з журналу перевірки (`vsv_direction`). Сирі поля Пружини
# (prob_long, tgt_*, …) у рядок і далі не потрапляють; SL / цілі — теж.
VSV_SHOW = 20                 # скільки монет показуємо (найвищий VSV Score)
VSV_MIN_CHARGE = 65.0         # «🌀 заряджена» — та сама межа, що в Пружині
VSV_SQUEEZE_FULL = 24         # годин стиснення, що дають повний бал
VSV_W = {'charge': 0.45, 'squeeze': 0.15, 'volat': 0.15, 'volume': 0.10, 'ai': 0.15}
VSV_GRADES = ((80.0, 'A', 'висока'), (65.0, 'B', 'підвищена'), (0.0, 'C', 'помірна'))
VSV_ROW_KEYS = ('state', 'label', 'phase', 'charge', 'charge_in', 'squeeze_bars',
                'box_pct', 'vol_ratio', 'atr_rank', 'price', 'bar_t', 'unit_r',
                'move24_pct')


def _vsv_f(x, d=None):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return d
    return v if v == v else d


def vsv_grade(score):
    """ЧИСТА: VSV Score → (клас, слово)."""
    sc = _vsv_f(score, 0.0)
    for lo, g, w in VSV_GRADES:
        if sc >= lo:
            return g, w
    return 'C', 'помірна'


def vsv_signal_view(rec, ai=None):
    """ЧИСТА: запис Пружини (+ вибір ШІ) → оцінка готовності до імпульсу БЕЗ
    напрямку: {score, grade, grade_ua, parts, amp_pct, impulse, ai_ready,
    ai_scenario, notes}. None — запису немає / не порахований."""
    if not isinstance(rec, dict) or rec.get('ok') is False or rec.get('charge') is None:
        return None
    ch = max(0.0, min(100.0, _vsv_f(rec.get('charge'), 0.0)))
    sq_b = max(0, int(_vsv_f(rec.get('squeeze_bars'), 0) or 0))
    rank = _vsv_f(rec.get('atr_rank'))
    vr = _vsv_f(rec.get('vol_ratio'))
    a = ai if isinstance(ai, dict) else {}
    ai_ready = bool(a.get('ready'))
    parts = {
        'charge': ch / 100.0,
        'squeeze': min(1.0, sq_b / float(VSV_SQUEEZE_FULL)),
        'volat': (max(0.0, min(1.0, 1.0 - rank / 100.0)) if rank is not None else 0.5),
        'volume': (max(0.0, min(1.0, (1.3 - vr) / 0.9)) if vr is not None else 0.5),
        'ai': 1.0 if ai_ready else 0.0,
    }
    score = round(100.0 * sum(VSV_W[k] * parts[k] for k in VSV_W), 1)
    g, gw = vsv_grade(score)
    impulse = (rec.get('state') == 'fired') or bool(rec.get('fired'))
    ml, ms = _vsv_f(rec.get('move_long_pct')), _vsv_f(rec.get('move_short_pct'))
    amps = [abs(x) for x in (ml, ms) if x is not None]
    amp = round(sum(amps) / len(amps), 2) if amps else None
    notes = []
    if impulse:
        notes.append('💥 вихід із діапазону вже почався (expansion)')
    if ch >= 80:
        notes.append(f'висока енергія стиснення ({ch:.0f})')
    elif ch >= VSV_MIN_CHARGE:
        notes.append(f'накопичення завершується ({ch:.0f})')
    if sq_b >= 12:
        notes.append(f'squeeze {sq_b} год')
    if rank is not None and rank <= 25:
        notes.append(f'ATR у нижніх {rank:.0f}% історії')
    if vr is not None and vr <= 0.75:
        notes.append(f'обсяг висох ×{vr:.2f}')
    if ai_ready:
        notes.append('🤖 VSV·AI бачить сетап' + (f' · {a.get("scenario_name")}' if a.get('scenario_name') else ''))
    return {'score': score, 'grade': g, 'grade_ua': gw,
            'parts': {k: round(v * 100.0, 1) for k, v in parts.items()},
            'amp_pct': amp, 'impulse': impulse, 'ai_ready': ai_ready,
            'ai_scenario': a.get('scenario_name') if ai_ready else None,
            'notes': notes}


def vsv_signal_rows(wl_recs, scan_rows, ai_map=None, scan_ex=None, limit=VSV_SHOW,
                    adir_map=None):
    """ЧИСТА: монети ОБОХ Пружин → відбір «VSV SIGNALS» (найвищий VSV Score).

    Береться монета, яка «🌀 заряджена» (заряд ≥ `VSV_MIN_CHARGE`) або вже
    почала імпульс, або в якій VSV·AI бачить сетап. Дубль (є в обох) —
    один раз, WATCHLIST сильніший. Сирих полів напрямку Пружини в рядку НЕМАЄ;
    🧭 ЙМОВІРНИЙ напрямок (25.11) — окремим зведенням `hint` (vsv_direction)."""
    ai_map = ai_map or {}
    adir_map = adir_map or {}
    sx = str(scan_ex or 'binance').lower()
    out, seen = [], set()

    def _take(S, rec, src, extra=None):
        S = str(S or '').upper()
        if not S or S in seen:
            return
        v = vsv_signal_view(rec, ai_map.get(S))
        if v is None:
            return
        if not (_vsv_f(rec.get('charge'), 0.0) >= VSV_MIN_CHARGE or v['impulse'] or v['ai_ready']):
            return
        row = {k: rec.get(k) for k in VSV_ROW_KEYS}
        row.update(v)
        row.update({'symbol': S, 'src': src, 'ex': 'bybit' if src == 'wl' else sx})
        row.update(extra or {})
        try:
            row['hint'] = _vd().direction(rec, adir_map.get(S), ai_map.get(S))
        except Exception:
            row['hint'] = None
        out.append(row)
        seen.add(S)

    for S, rec in (wl_recs or {}).items():
        _take(S, rec, 'wl')
    for r in scan_rows or []:
        _take((r or {}).get('symbol'), r or {}, 'scan',
              {'vol_usd': (r or {}).get('vol_usd'), 'bybit': (r or {}).get('bybit'),
               'added_at': (r or {}).get('added_at')})
    out.sort(key=lambda x: (-(x.get('score') or 0), -(_vsv_f(x.get('charge'), 0.0)), x['symbol']))
    total = len(out)
    out = out[:max(1, int(limit or VSV_SHOW))]
    return out, {'total': total, 'shown': len(out),
                 'impulse': sum(1 for r in out if r.get('impulse')),
                 'ai': sum(1 for r in out if r.get('ai_ready')),
                 'charged': sum(1 for r in out if not r.get('impulse'))}


# ─── 🛑 SL рекомендованих монет — СХОДИ ORDER BLOCK 1H → 15m → 5m (10.11) ──
# Вимога: «пріоритет 1Н за напрямком, а якщо немає — шукаємо OB на меншому
# таймфреймі… визначати з алгоритму OB, а не з VOB». Блоки — ТІ САМІ, що бокси
# OB на графіку кабінету (`part(sc, 'ob', …)`: памʼять сканера для TF воріт,
# інакше фоновий потік тим самим `detect_order_blocks`, кеш до закриття бару).
# Запит сторінки біржу НЕ чекає: молодший TF питаємо, лише коли старший блоку
# в бік угоди не дав. Буфер / стеля / гарантія % — ті самі налаштування, що в
# угод (`queue3_vob_sl_buffer_pct`, `autosl_max_pct`, `autosl_fallback_pct`).
REC_SL_TFS = ('1h', '15m', '5m')
# 📊 Дві групи розрахунку (вимога 11.11): 1H — SL з OB 1H; 15m — SL з OB
# 15m (→ 5m). 🎯 TP СПІЛЬНИЙ для обох (ціль «Ймовірного ходу» Пружини 1h),
# тож групи відрізняються лише стопом і R.
REC_GROUP_TFS = {'1h': ('1h',), '15m': ('15m', '5m')}


def rec_ob_level(zones, side, price, buf=0.0):
    """ЧИСТА: стоп із OB-сімей одного TF → (рівень, блок) або None.

    LONG — найновіший БИЧАЧИЙ блок ПІД ціною (стоп під його низом), SHORT —
    найновіший ВЕДМЕЖИЙ НАД ціною (стоп над верхом). Спершу internal-блоки
    (ті, що живлять ворота бота), потім swing. Блок, через який ціна вже
    пройшла, стопом бути не може."""
    try:
        px = float(price)
    except (TypeError, ValueError):
        return None
    if px <= 0 or side not in ('LONG', 'SHORT'):
        return None
    want = 'BULLISH' if side == 'LONG' else 'BEARISH'
    for fam in ('internal', 'swing'):
        blocks = sorted((zones or {}).get(fam) or [],
                        key=lambda o: to_sec(o.get('bar_time')), reverse=True)
        for o in blocks:
            if o.get('bias') != want:
                continue
            try:
                top, bot = float(o['bar_high']), float(o['bar_low'])
            except (KeyError, TypeError, ValueError):
                continue
            lvl = bot * (1.0 - buf) if side == 'LONG' else top * (1.0 + buf)
            if (side == 'LONG' and lvl < px) or (side == 'SHORT' and lvl > px):
                return lvl, dict(o, fam=fam)
    return None


def rec_sl_from_obs(zs, side, price, s=None, tfs=REC_SL_TFS):
    """ЧИСТА: сходи TF → {'sl', 'pct', 'label', 'tf', 'fb'} або {'wait': True}.

    `zs` = {tf: zones | None}; None = блоки цього TF ще рахуються → чекаємо
    (молодший TF не підставляємо раніше за старший). Жоден TF не дав → гарантія
    «% від ціни» (якщо увімкнена), інакше sl=None з причиною."""
    s = s or {}
    try:
        px = float(price)
    except (TypeError, ValueError):
        px = 0.0
    if px <= 0 or side not in ('LONG', 'SHORT'):
        return {'sl': None, 'label': 'немає ціни'}
    try:
        buf = max(0.0, float(s.get('queue3_vob_sl_buffer_pct', 0.10) or 0)) / 100.0
    except (TypeError, ValueError):
        buf = 0.001
    try:
        mx = float(s.get('autosl_max_pct', 0) or 0)
    except (TypeError, ValueError):
        mx = 0.0
    lvl, label, tf_hit, fb = None, '', '', False
    for i, tf in enumerate(tfs):
        if tf not in zs or zs.get(tf) is None:
            return {'wait': True, 'label': f'рахується OB {tf.upper()}'}
        got = rec_ob_level(zs.get(tf), side, px, buf)
        if got:
            lvl, o = got
            tf_hit, fb = tf, i > 0
            label = f'OB {tf.upper()} {o.get("fam", "")}'.strip()
            break
    if lvl is not None and mx > 0 and abs(lvl - px) / px * 100.0 > mx:
        lvl = px * (1 - mx / 100.0) if side == 'LONG' else px * (1 + mx / 100.0)
        label += f' · стеля {mx:g}%'
    if lvl is None:
        if not s.get('autosl_fallback_on', True):
            return {'sl': None, 'label': 'OB у бік угоди немає на ' + '/'.join(t.upper() for t in tfs)}
        try:
            p = float(s.get('autosl_fallback_pct', 2.0) or 2.0)
        except (TypeError, ValueError):
            p = 2.0
        lvl = px * (1 - p / 100.0) if side == 'LONG' else px * (1 + p / 100.0)
        label, tf_hit, fb = f'{p:g}% від ціни (OB немає)', '%', True
    return {'sl': round(float(lvl), 10), 'pct': round((lvl - px) / px * 100.0, 2),
            'label': label, 'tf': tf_hit, 'fb': fb}


def rec_sl_get(sc, sym, side, price, s=None, tfs=REC_SL_TFS):
    """Збирає блоки сходами (лише поки старший TF не дав рівня) → SL. Без мережі:
    чого немає в кеші — ставиться у фоновий потік і чекає («⏳»)."""
    zs = {}
    for tf in tfs:
        d, err = part(sc, 'ob', sym, tf) if sc is not None else (None, 'немає сканера')
        if d is None:
            zs[tf] = {} if err else None
            if not err:
                break
            continue
        zs[tf] = d.get('zones') or {}
        if rec_ob_level(zs[tf], side, price):
            break
    return rec_sl_from_obs(zs, side, price, s, tfs)


def rec_levels(row, sl=None):
    """ЧИСТА: SL/TP/R рядка. TP = ціль «Ймовірний хід» у бік рядка."""
    side = row.get('side')
    up = side == 'LONG'
    tp = row.get('tgt_long' if up else 'tgt_short')
    mv = row.get('move_long_pct' if up else 'move_short_pct')
    out = {'tp': tp, 'tp_pct': mv, 'sl': None, 'sl_pct': None, 'sl_label': '',
           'sl_fb': False, 'rr': None}
    if side not in ('LONG', 'SHORT'):
        return out
    if sl and sl.get('sl'):
        out.update(sl=sl['sl'], sl_pct=sl.get('pct'), sl_label=sl.get('label') or '',
                   sl_fb=bool(sl.get('fb')), sl_tf=sl.get('tf') or '')
        try:
            risk, gain = abs(float(sl['pct'])), abs(float(mv))
            out['rr'] = round(gain / risk, 2) if risk > 0 else None
        except (TypeError, ValueError, KeyError):
            pass
    elif sl:
        out['sl_label'] = sl.get('label') or ''
    return out


# ⚖ БАНЕР «SMC Forecast» — рахує й веде БОТ (`detection/spring_banner.py`,
# вимога 11.11); тут лише делегування (інфосайт транслює показники бота).
def _vd():
    """🧭 detection/vsv_direction.py — один екземпляр на процес (без пакета)."""
    import sys
    m = sys.modules.get('detection.vsv_direction')
    if m is not None:
        return m
    import importlib.util
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'detection', 'vsv_direction.py')
    spec = importlib.util.spec_from_file_location('detection.vsv_direction', p)
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.vsv_direction'] = m
    spec.loader.exec_module(m)
    return m


def _sb():
    import importlib
    import sys
    m = sys.modules.get('detection.spring_banner')
    if m is not None:
        return m
    try:
        return importlib.import_module('detection.spring_banner')
    except Exception:
        import importlib.util
        import os
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'detection', 'spring_banner.py')
        spec = importlib.util.spec_from_file_location('detection.spring_banner', p)
        m = importlib.util.module_from_spec(spec)
        sys.modules['detection.spring_banner'] = m
        spec.loader.exec_module(m)
        return m


def spb_lean_of(agg):
    return _sb().lean_of(agg)


def spb_track(prev, lean, now, data_ts=None):
    return _sb().track(prev, lean, now, data_ts)


def spb_view(key, label, agg, st):
    return _sb().view(key, label, agg, st)


def spb_combined(leans, warm=False):
    return _sb().combined(leans, warm)


def spring_banners(sc, eng, now):
    return _sb().compute(sc, eng, now)


BAN_TTL = 3.0               # 22.12: легкі банери (VSV Forecast + VSV · СИНХРОН)
_ban_cache = {}


def _banners_payload_build(now=None):
    """22.12: ЛИШЕ банери — ті самі `spring_banners` і `mm4_view`, що в
    `recommended`, але без важкого збору сигналів. Сторінка бере їх ПЕРШИМИ,
    тож банери не чекають таблиці сигналів."""
    now = time.time() if now is None else now
    hit = _ban_cache.get('p')
    if hit and now - hit[0] < BAN_TTL:
        return hit[1]
    sc = _scanner()
    eng = None
    try:
        from detection.spring_scan import get_spring_scan
        eng = get_spring_scan()
    except Exception:
        eng = None
    try:
        banners = spring_banners(sc, eng, now)
    except Exception:
        banners = []
    mm4 = None
    try:
        from detection.fuel_filter import get_fuel_filter
        _ff = get_fuel_filter()
        mm4 = _ff.mm4_view() if (_ff is not None and hasattr(_ff, 'mm4_view')) else None
    except Exception:
        mm4 = None
    sbr = None
    try:
        from detection.fuel_filter import get_fuel_filter
        _ff = get_fuel_filter()
        sbr = _ff.sbr_banner() if (_ff is not None and hasattr(_ff, 'sbr_banner')) else None
    except Exception:
        sbr = None
    p = {'ok': True, 'banners': banners, 'mm4': mm4, 'sbr': sbr, 'ts': now}
    _ban_cache['p'] = (now, p)
    return p


def _recommended_payload_build(now=None):
    now = time.time() if now is None else now
    hit = _rec_cache.get('p')
    if hit and now - hit[0] < REC_TTL:
        return hit[1]
    sc = _scanner()
    wl_recs, scan_rows, scan_meta = {}, [], {}
    eng = None
    try:
        if sc is not None and hasattr(sc, 'spring_for'):
            wl_recs = sc.spring_for() or {}
    except Exception:
        pass
    try:
        from detection.spring_scan import get_spring_scan
        eng = get_spring_scan()
        if eng is not None:
            scan_rows = eng.rows()
            st = eng.state().get('result') or {}
            scan_meta = {'ts': st.get('ts'), 'exchange': st.get('exchange')}
    except Exception:
        pass
    # 🛰 VSV SIGNALS (24.11): обидві Пружини, відбір за VSV Score, БЕЗ напрямку.
    # 🤖 ВИБІР ШІ лише підсилює оцінку (бік сетапу на сторінку не йде).
    amap, _ai = {}, None
    try:
        from detection.ai_signals import get_ai_engine
        _ai = get_ai_engine()
        amap = (_ai.recommend() or {}) if _ai is not None else {}
    except Exception:
        amap = {}
    try:
        from detection import funding_spring as _fs
        wl_shaped = {S: dict(_fs.shape_row(rec), charge_in=(rec or {}).get('charge_in'))
                     for S, rec in (wl_recs or {}).items()}
    except Exception:
        wl_shaped = dict(wl_recs or {})
    adir = {}
    try:
        if _ai is not None and hasattr(_ai, 'anomaly_dir'):
            for S in list(wl_shaped) + [str((r or {}).get('symbol') or '').upper() for r in scan_rows]:
                if S and S not in adir:
                    adir[S] = _ai.anomaly_dir(S)
    except Exception:
        pass
    rows, counts = vsv_signal_rows(wl_shaped, scan_rows, amap, scan_meta.get('exchange'),
                                   adir_map=adir)
    dir_acc = vsv_dir_attach(rows, now)
    try:
        vsv_analysis_attach(rows, now)
    except Exception:
        pass
    ai_n = counts.get('ai', 0)
    try:
        banners = spring_banners(sc, eng, now)
    except Exception:
        banners = []
    mm4 = None
    try:
        from detection.fuel_filter import get_fuel_filter
        _ff = get_fuel_filter()
        mm4 = _ff.mm4_view() if (_ff is not None and hasattr(_ff, 'mm4_view')) else None
    except Exception:
        mm4 = None
    p = {'ok': True, 'rows': rows, 'banners': banners, 'counts': counts, 'dir_acc': dir_acc,
         'mm4': mm4,
         'scan': scan_meta, 'wl_n': len(wl_recs), 'ai_ready': ai_n, 'ts': now}
    _rec_cache['p'] = (now, p)
    _rec_cache['amap'] = (now, amap)      # 🛰 бік / план сетапу — лише для особистих TG
    return p


# ─── 🧠 VSV·AI · АНАЛІЗ МОНЕТИ VSV SIGNALS (вимога 30.11) ──────────────────
# Розгорнутий аналіз (показники → режим → сценарії LONG/SHORT → оцінка →
# підтвердження → висновок) рахує ЧИСТИЙ `detection/vsv_analysis.analyze`
# з ТОГО САМОГО рядка таблиці. Живе, ПОКИ МОНЕТА В ТАБЛИЦІ: перерахунок раз
# на `VSV_AN_REFRESH` (або одразу, коли розвернулась перевага / змінився
# режим), історія змін ≤ `VSV_AN_HIST`. Монета вийшла з таблиці → аналіз
# забуваємо через `VSV_AN_GRACE`. Стан — БД `VSV_AN_KEY` (переживає рестарт).
# Підтримується фоновим потоком VSV (той кличе `recommended_payload` щохвилини),
# тож аналіз оновлюється й без відкритої сторінки.
VSV_AN_KEY = 'vsv_analysis_v1'
VSV_AN_REFRESH = 300.0
VSV_AN_GRACE = 1800.0
VSV_AN_HIST = 12
_vsv_an = {'m': None, 'saved': 0.0, 'dirty': False}
_vsv_an_lock = threading.Lock()


def _van():
    """🧠 detection/vsv_analysis.py — один екземпляр на процес (без пакета)."""
    import sys
    m = sys.modules.get('detection.vsv_analysis')
    if m is not None:
        return m
    import importlib.util
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'detection', 'vsv_analysis.py')
    spec = importlib.util.spec_from_file_location('detection.vsv_analysis', p)
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.vsv_analysis'] = m
    spec.loader.exec_module(m)
    return m


def _vsv_an_load():
    if _vsv_an['m'] is not None:
        return
    m = {}
    try:
        db = _vsv_db()
        raw = db.get_setting(VSV_AN_KEY, None) if db is not None else None
        if isinstance(raw, dict):
            m = {str(k): v for k, v in (raw.get('m') or {}).items() if isinstance(v, dict)}
    except Exception:
        pass
    _vsv_an['m'] = m


def vsv_analysis_step(st, row, now, refresh=VSV_AN_REFRESH):
    """ЧИСТА: стан аналізу монети + рядок таблиці → (новий стан, змінено?).
    Перерахунок: перший показ · минув `refresh` · розвернулась перевага /
    змінився режим (тоді одразу). Історія — що змінилось між аналізами."""
    van = _van()
    st = dict(st) if isinstance(st, dict) else {}
    st['seen'] = now
    st.setdefault('first', now)
    prev = st.get('a')
    fresh = van.analyze(row)
    old_key = (prev or {}).get('key') or {}
    k = fresh['key']
    due = (prev is None or (prev or {}).get('v') != van.VERSION
           or now - float(st.get('t') or 0) >= refresh
           or old_key.get('lead') != k.get('lead') or old_key.get('regime') != k.get('regime'))
    if not due:
        return st, False
    ch = van.changes(old_key, k) if prev else []
    hist = list(st.get('h') or [])
    if ch:
        hist.append({'t': now, 'ch': ch})
        hist = hist[-VSV_AN_HIST:]
    st.update(a=fresh, t=now, n=int(st.get('n') or 0) + 1, h=hist)
    return st, True


def vsv_analysis_attach(rows, now):
    """Підтримує аналіз КОЖНОЇ монети таблиці; рядку — лише позначки
    (`an_t` — час аналізу, `an_n` — скільки разів перераховано)."""
    with _vsv_an_lock:
        _vsv_an_load()
        m = _vsv_an['m']
        live = set()
        for r in rows or []:
            S = str((r or {}).get('symbol') or '').upper()
            if not S:
                continue
            live.add(S)
            st, ch = vsv_analysis_step(m.get(S), r, now)
            m[S] = st
            if ch:
                _vsv_an['dirty'] = True
            r['an_t'], r['an_n'] = st.get('t'), st.get('n')
        for S in [S for S, v in m.items()
                  if S not in live and now - float(v.get('seen') or 0) > VSV_AN_GRACE]:
            m.pop(S, None)
            _vsv_an['dirty'] = True
        save = _vsv_an['dirty'] and now - _vsv_an['saved'] >= 60
        blob = {'m': dict(m)} if save else None
        if save:
            _vsv_an['saved'], _vsv_an['dirty'] = now, False
    if blob is not None:
        try:
            db = _vsv_db()
            if db is not None:
                db.set_setting(VSV_AN_KEY, blob)
        except Exception:
            pass


def vsv_analysis_get(symbol, now=None):
    """Аналіз монети для сторінки (None — монети немає в таблиці)."""
    now = time.time() if now is None else now
    S = str(symbol or '').upper()
    try:
        recommended_payload(now)
    except Exception:
        pass
    with _vsv_an_lock:
        _vsv_an_load()
        st = (_vsv_an['m'] or {}).get(S)
        if not st or not st.get('a'):
            return None
        return {'symbol': S, 'analysis': st['a'], 'updated': st.get('t'),
                'first': st.get('first'), 'n': st.get('n') or 0,
                'history': list(reversed(st.get('h') or [])),
                'refresh': VSV_AN_REFRESH, 'in_table': now - float(st.get('seen') or 0) < 120}


# ─── 🧭 VSV SIGNALS: ЖУРНАЛ ТОЧНОСТІ НАПРЯМКУ + РОЗВОРОТИ (вимога 25.11) ────
# Кожен напрямок, що зʼявився в таблиці, перевіряє ринок (vsv_direction.journal_*):
# +поріг у бік прогнозу раніше за −поріг проти → ✅, навпаки → ❌. Журнал веде
# фоновий потік VSV раз на хвилину (живі ціни: стрічка Bybit / кеш сканера),
# незалежно від тумблера Telegram. Стан — БД `VSV_DIR_KEY` (переживає рестарт).
VSV_DIR_KEY = 'vsv_direction_journal_v1'
_vsv_dir = {'j': None, 'acc': None, 'flip': {}, 'saved': 0.0, 'dirty': False}
_vsv_dir_lock = threading.Lock()


def _vsv_dir_load():
    if _vsv_dir['j'] is not None:
        return
    j, fl = [], {}
    try:
        db = _vsv_db()
        raw = db.get_setting(VSV_DIR_KEY, None) if db is not None else None
        if isinstance(raw, dict):
            j = [e for e in (raw.get('j') or []) if isinstance(e, dict)]
            fl = {k: v for k, v in (raw.get('flip') or {}).items() if isinstance(v, dict)}
    except Exception:
        pass
    _vsv_dir['j'], _vsv_dir['flip'] = j, fl
    _vsv_dir['acc'] = _vd().accuracy(j)


def vsv_dir_attach(rows, now):
    """Рядкам — точність (кошик / загальна) і свіжий розворот напрямку.
    Повертає загальну точність для шапки."""
    try:
        vd = _vd()
        with _vsv_dir_lock:
            _vsv_dir_load()
            acc = _vsv_dir['acc'] or vd.accuracy([])
            fl = _vsv_dir['flip']
            for r in rows or []:
                h = r.get('hint')
                if not isinstance(h, dict):
                    continue
                S = r.get('symbol')
                rec = vd.track_flip(fl, S, h.get('side'), now)
                if rec != fl.get(S):
                    fl[S] = rec
                    _vsv_dir['dirty'] = True
                h['since'] = rec.get('since')
                h['flip'] = vd.flip_view(rec, now)
                h['acc'] = vd.row_accuracy(acc, h.get('prob')) if h.get('side') else None
        return {k: acc.get(k) for k in ('n', 'win', 'loss', 'flat', 'open', 'acc', 'min_n', 'buckets')}
    except Exception:
        return None


def _vsv_prices(syms):
    """Живі ціни монет журналу: стрічка Bybit (≤60с) → кеш сканера."""
    out = {}
    feed = None
    try:
        from detection.price_feed import get_price_feed
        feed = get_price_feed()
    except Exception:
        feed = None
    sc = _scanner()
    for S in syms:
        px = None
        if feed is not None:
            try:
                v = feed.price(S, max_age=60)
                px = v[0] if v else None
            except Exception:
                px = None
        if px is None and sc is not None and hasattr(sc, '_get_live_price'):
            try:
                px = sc._get_live_price(S)
            except Exception:
                px = None
        if px:
            out[S] = float(px)
    return out


def vsv_dir_tick(now=None, rows=None, prices=None):
    """Раз на хвилину: перевіряє відкриті прогнози і відкриває нові."""
    now = time.time() if now is None else now
    vd = _vd()
    if rows is None:
        try:
            rows = (recommended_payload(now) or {}).get('rows') or []
        except Exception:
            rows = []
    with _vsv_dir_lock:
        _vsv_dir_load()
        j = _vsv_dir['j']
    syms = sorted({e.get('S') for e in j if e.get('st') == 'open'}
                  | {str(r.get('symbol') or '').upper() for r in rows})
    px = prices if prices is not None else _vsv_prices([s for s in syms if s])
    with _vsv_dir_lock:
        j = vd.journal_update(_vsv_dir['j'], px, now)
        j = vd.journal_open(j, rows, now, px)
        changed = j != _vsv_dir['j']
        _vsv_dir['j'] = j
        _vsv_dir['acc'] = vd.accuracy(j)
        if changed:
            _vsv_dir['dirty'] = True
        save = _vsv_dir['dirty'] and now - _vsv_dir['saved'] >= 60
        blob = {'j': j, 'flip': dict(_vsv_dir['flip'])} if save else None
        if save:
            _vsv_dir['saved'], _vsv_dir['dirty'] = now, False
    if blob is not None:
        try:
            db = _vsv_db()
            if db is not None:
                db.set_setting(VSV_DIR_KEY, blob)
        except Exception:
            pass
    return _vsv_dir['acc']


# ─── 📨 VSV SIGNALS → Telegram «🔔 Сигнали» (вимога 25.11) ─────────────────
# Поява НОВОЇ монети у списку VSV SIGNALS (той самий `recommended_payload`, що
# малює сайт) → коротке повідомлення в спільну групу, тема «🔔 Сигнали»
# (категорія `sbr`). Напрямок і точність — ті самі, що на сайті.
VSV_TG_SET_KEY = 'vsv_signals_tg_settings'   # {enabled}
VSV_TG_KEY = 'vsv_signals_tg_v1'             # {init, in, sent}
VSV_TG_TICK_SEC = 60
VSV_TG_WARMUP_SEC = 300       # після старту бота дані Пружин ще доїжджають
VSV_TG_COOLDOWN = 6 * 3600    # монета, що «блимає» на межі списку, — не частіше
VSV_TG_MAX_LINES = 8          # компактне текстове повідомлення без GIF
_vsv_tg = {'boot': time.time(), 'thread': None, 'st': None, 'set': None,
           'last': None}


def _vsv_db():
    try:
        from storage.db_operations import get_db
        return get_db()
    except Exception:
        return None


def vsv_tg_settings():
    s = _vsv_tg.get('set')
    if s is None:
        s = {'enabled': False, 'grade': 'ALL'}
        db = _vsv_db()
        try:
            raw = db.get_setting(VSV_TG_SET_KEY, None) if db is not None else None
            if isinstance(raw, dict):
                if 'enabled' in raw:
                    s['enabled'] = bool(raw.get('enabled'))
                if str(raw.get('grade') or '').upper() in ('A', 'B', 'C', 'ALL'):
                    s['grade'] = str(raw.get('grade')).upper()
        except Exception:
            pass
        _vsv_tg['set'] = s
    return dict(s)


def vsv_tg_set(enabled, grade=None):
    current = vsv_tg_settings()
    grade = str(grade or current.get('grade') or 'A').upper()
    s = {'enabled': bool(enabled), 'grade': grade if grade in ('A', 'B', 'C', 'ALL') else 'A'}
    _vsv_tg['set'] = s
    db = _vsv_db()
    try:
        if db is not None:
            db.set_setting(VSV_TG_SET_KEY, s)
    except Exception:
        pass
    return dict(s)


def vsv_tg_new(rows, st, now, cooldown=VSV_TG_COOLDOWN):
    """ЧИСТА: які монети ЩОЙНО зʼявились у VSV SIGNALS → (нові рядки, новий стан).
    Перший прохід (стану ще немає) — тиха база; порожній список — «немає даних»,
    а не «усі пішли» (стан не чіпаємо); монета, про яку вже сказано менше ніж
    `cooldown` тому, не повторюється (блимання на межі топу)."""
    st = dict(st or {})
    syms = [str((r or {}).get('symbol') or '').upper() for r in rows or []]
    syms = [s for s in syms if s]
    if not syms:
        return [], st
    sent = {k: float(v) for k, v in (st.get('sent') or {}).items()}
    if not st.get('init'):
        return [], {'init': True, 'in': syms, 'sent': sent}
    prev = set(st.get('in') or [])
    new = []
    for r in rows:
        S = str((r or {}).get('symbol') or '').upper()
        if S and S not in prev and (S not in sent or now - sent[S] >= cooldown):
            new.append(r)
            sent[S] = now
    sent = {k: v for k, v in sent.items() if now - v < 2 * cooldown}
    if len(sent) > 300:
        sent = dict(sorted(sent.items(), key=lambda kv: kv[1])[-300:])
    return new, {'init': True, 'in': syms, 'sent': sent}


def vsv_tg_text(rows):
    """Compact VSV signal: direction, model confidence, score and real accuracy.

    LONG/SHORT, VSV and percentages stay language-neutral in the shared group.
    Accuracy is shown only after the direction journal has verified enough cases;
    no probability or accuracy is invented while the direction is undetermined.
    """
    lines = ['🛰 <b>VSV SIGNALS</b>']
    for r in (rows or [])[:VSV_TG_MAX_LINES]:
        symbol = _html_escape(str(r.get('symbol') or '').upper())
        hint = r.get('hint') if isinstance(r.get('hint'), dict) else {}
        side = str(hint.get('side') or '').upper()
        direction = ('🟢 <b>LONG</b>' if side == 'LONG'
                     else '🔴 <b>SHORT</b>' if side == 'SHORT' else '⚖ <b>NEUTRAL</b>')
        lines.append(f"🚀 <b>#{symbol}</b> · {direction}")
        details = []
        if side in ('LONG', 'SHORT') and hint.get('prob') is not None:
            details.append(f"🎯 {float(hint['prob']):.0f}%")
        grade = _html_escape(str(r.get('grade') or 'C'))
        details.append(f"🏆 VSV <b>{float(r.get('score') or 0):.0f} {grade}</b>")
        accuracy = hint.get('acc') if isinstance(hint.get('acc'), dict) else {}
        if side in ('LONG', 'SHORT') and accuracy.get('acc') is not None:
            sample = f" · {int(accuracy.get('n') or 0)}" if accuracy.get('n') is not None else ''
            details.append(f"📈 {float(accuracy['acc']):.0f}%{sample}")
        lines.append(' · '.join(details))
    if len(rows or []) > VSV_TG_MAX_LINES:
        lines.append(f"… +{len(rows) - VSV_TG_MAX_LINES}")
    return '\n'.join(lines)


def vsv_tg_tick(now=None, send=None):
    """Один прохід: нові монети → Telegram. Повертає список надісланих символів."""
    now = time.time() if now is None else now
    settings = vsv_tg_settings()
    if not settings.get('enabled'):
        return []
    if now - _vsv_tg['boot'] < VSV_TG_WARMUP_SEC:
        return []
    st = _vsv_tg.get('st')
    if st is None:
        db = _vsv_db()
        try:
            raw = db.get_setting(VSV_TG_KEY, None) if db is not None else None
        except Exception:
            raw = None
        st = raw if isinstance(raw, dict) else {}
    rows = (recommended_payload(now) or {}).get('rows') or []
    grade = str(settings.get('grade') or 'A').upper()
    if grade in ('A', 'B', 'C'):
        rows = [r for r in rows if str((r or {}).get('grade') or 'C').upper() == grade]
    new, st2 = vsv_tg_new(rows, st, now)
    if st2 != st:
        _vsv_tg['st'] = st2
        db = _vsv_db()
        try:
            if db is not None:
                db.set_setting(VSV_TG_KEY, st2)
        except Exception:
            pass
    else:
        _vsv_tg['st'] = st
    if not new:
        return []
    syms = [str(r.get('symbol') or '').upper() for r in new]
    ok, why = False, ''
    try:
        if send is not None:
            ok = bool(send(vsv_tg_text(new)))
        else:
            from web import tg_bot
            ok = bool(tg_bot.notify_category('sbr', vsv_tg_text(new)))
            if not ok:
                why = (getattr(tg_bot, 'last_send_error', lambda: '')() or '')
    except Exception as e:
        why = f'{type(e).__name__}: {e}'
    _vsv_tg['last'] = {'t': now, 'syms': syms, 'ok': ok, 'why': why}
    try:
        from detection.activity_log import log_activity
        txt = (f"🛰 VSV SIGNALS → Telegram «🔔 Сигнали»: {', '.join(syms)}" if ok
               else f"📨 Telegram НЕ прийняв VSV SIGNALS ({', '.join(syms)}): {why or 'тему вимкнено або не налаштовано'}")
        log_activity(syms[0] if len(syms) == 1 else 'VSV', 'signal', txt, source='VSV',
                     extra={'vsv': syms, 'ok': ok})
    except Exception:
        pass
    return syms if ok else []


# ─── 🛰 «СЕТАП» У VSV SIGNALS → ОСОБИСТО В TELEGRAM (вимога 02.12) ────────
# 🔔 у РЯДКУ монети таблиці VSV SIGNALS — свій у КОЖНОГО користувача і для
# КОЖНОЇ монети (`prefs['info']['vsv_setup']` = [SYM]), повідомлення — особисто з
# головного бота (не в групу). Подія = монета таблиці отримала «СЕТАП»
# (`ai_ready` — ТОЙ САМИЙ готовий сценарій VSV·AI, що й позначка в таблиці).
# Один сигнал на напрямок: той самий бік не повторюється, доки сетап тримається,
# і не частіше `VSV_SETUP_COOLDOWN` (блимання); протилежний бік — новий сигнал.
VSV_SETUP_KEY = 'vsv_setup_tg_v1'
VSV_SETUP_COOLDOWN = 6 * 3600
_vsv_setup = {'st': None}
_vsubs = {'at': 0.0, 'data': []}


def vsv_setup_subs(force=False):
    """[(chat_id, [SYM…])] — активні користувачі та їхні монети (кеш 30с)."""
    now = time.time()
    with _subs_lock:
        if not force and now - _vsubs['at'] < SUBS_TTL:
            return _vsubs['data']
    try:
        from web.auth import info_vsv_setup_subscribers
        data = info_vsv_setup_subscribers()
    except Exception:
        data = []
    with _subs_lock:
        _vsubs['at'], _vsubs['data'] = now, data
    return data


def vsv_setup_subs_invalidate():
    with _subs_lock:
        _vsubs['at'] = 0.0


def vsv_setup_recipients(subs, symbol):
    """ЧИСТА: [chat_id…] — хто чекає «СЕТАП» саме по цій монеті."""
    S = norm_symbol(symbol)
    return [str(c) for c, syms in (subs or []) if S in vsv_setup_norm(syms)]


def vsv_setup_new(rows, amap, st, now, cooldown=VSV_SETUP_COOLDOWN):
    """ЧИСТА: рядки VSV SIGNALS + рішення ШІ → ([(рядок, бік, рішення ШІ)], новий стан).

    Перший прохід — тиха база (сетапи, що вже стоять, не шлемо); порожня
    таблиця — «немає даних», стан не чіпаємо."""
    st = dict(st or {})
    if not rows:
        return [], st
    m = {k: dict(v) for k, v in (st.get('m') or {}).items() if isinstance(v, dict)}
    ready = {}
    for r in rows:
        S = str((r or {}).get('symbol') or '').upper()
        a = (amap or {}).get(S) or {}
        side = str(a.get('side') or '').upper()
        if S and (r or {}).get('ai_ready') and side in ('LONG', 'SHORT'):
            ready[S] = (r, side, a)
    out = []
    init = bool(st.get('init'))
    for S, (r, side, a) in ready.items():
        rec = m.get(S) or {}
        if rec.get('on') and rec.get('side') == side:
            continue
        if not init or (rec.get('side') == side and now - float(rec.get('t') or 0) < cooldown):
            m[S] = {'side': side, 't': float(rec.get('t') or now) if init else now, 'on': True}
            continue
        out.append((r, side, a))
        m[S] = {'side': side, 't': now, 'on': True}
    for S, rec in m.items():
        if S not in ready:
            rec['on'] = False
    m = {k: v for k, v in m.items() if v.get('on') or now - float(v.get('t') or 0) < 2 * cooldown}
    return out, {'init': True, 'm': m}


VSV_SETUP_GONE_SEC = 600     # 🔕 монета поза таблицею ≥10 хв → 🔔 «СЕТАП» вимикається


def vsv_setup_gone(rows, subs, seen, now, since, grace=VSV_SETUP_GONE_SEC):
    """ЧИСТА: 🔕 які підписані монети вже ВИЙШЛИ з таблиці VSV SIGNALS (рух
    відпрацьовано) → (set SYM, новий seen).

    `seen` {SYM: останній раз у таблиці}; `since` — відколи ведемо спостереження
    (старт потоку). Порожня таблиця = «немає даних» → нічого не вимикаємо.
    Відсутність коротша за `grace` (рядок блимнув на межі топ-20) — не вихід."""
    seen = dict(seen or {})
    if not rows:
        return set(), seen
    for r in rows:
        S = str((r or {}).get('symbol') or '').upper()
        if S:
            seen[S] = now
    gone = set()
    for _c, syms in (subs or []):
        for S in vsv_setup_norm(syms):
            if now - float(seen.get(S) or since) >= grace:
                gone.add(S)
    seen = {k: v for k, v in seen.items() if now - v < 7 * 86400}
    return gone, seen


def vsv_setup_autooff(rows, now, prune=None):
    """🔕 Один прохід автовимкнення 🔔 «СЕТАП» (вимога 07.12). → [(uid, [SYM])]."""
    subs = vsv_setup_subs()
    since = _vsv_setup.setdefault('since', now)
    gone, seen = vsv_setup_gone(rows, subs, _vsv_setup.get('seen'), now, since)
    _vsv_setup['seen'] = seen
    if not gone:
        return []
    if prune is None:
        from web.auth import info_vsv_setup_prune as prune
    res = prune(gone) or []
    if res:
        vsv_setup_subs_invalidate()
        try:
            from detection.activity_log import log_activity
            for uid, _chat, syms in res:
                for S in syms:
                    log_activity(S, 'vsv_setup_off',
                                 '🔕 VSV SIGNALS: монета вийшла з таблиці (рух відпрацьовано) — '
                                 '🔔 «СЕТАП → Telegram» вимкнено автоматично',
                                 source='VSV', extra={'uid': uid})
        except Exception:
            pass
    return [(uid, syms) for uid, _c, syms in res]


def _vsv_px(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '—'
    if v <= 0:
        return '—'
    d = 2 if v >= 100 else 4 if v >= 1 else 6 if v >= 0.01 else 8
    t = f'{v:,.{d}f}'
    return t.rstrip('0').rstrip('.') if '.' in t else t


def vsv_setup_text(row, side, ai):
    """ЧИСТА: коротке особисте повідомлення про «СЕТАП» — лише головне."""
    r, a = row or {}, ai or {}
    S = _html_escape(str(r.get('symbol') or '').upper())
    L = side == 'LONG'
    lines = ['🛰 <b>VSV SIGNALS · СЕТАП</b>',
             f"{'🟢' if L else '🔴'} <b>{'LONG' if L else 'SHORT'}</b> · <b>#{S}</b> · 💵 <code>{_vsv_px(r.get('price'))}</code>"]
    sc = _html_escape(str(a.get('scenario_name') or r.get('ai_scenario') or ''))
    meta = [f'🤖 {sc}'] if sc else []
    if a.get('confidence') is not None:
        meta.append(f"🎯 впевненість {float(a['confidence']):.0f}%")
    if meta:
        lines.append(' · '.join(meta))
    p = a.get('plan') if isinstance(a.get('plan'), dict) else {}
    lv = []
    if p.get('stop'):
        lv.append(f"🛑 SL <code>{_vsv_px(p['stop'])}</code>")
    if p.get('target'):
        lv.append(f"🎯 ціль <code>{_vsv_px(p['target'])}</code>")
    if p.get('rr') is not None:
        try:
            lv.append(f"R {float(p['rr']):.1f}")
        except (TypeError, ValueError):
            pass
    if lv:
        lines.append(' · '.join(lv))
    lines.append(f"🏆 VSV {float(r.get('score') or 0):.0f} {_html_escape(str(r.get('grade') or 'C'))}"
                 f" · 🌀 заряд {float(r.get('charge') or 0):.0f}")
    return '\n'.join(lines)


def vsv_setup_tick(now=None, send=None):
    """Один прохід: нові «СЕТАП» → особисто підписникам. → [(SYM, бік)]."""
    now = time.time() if now is None else now
    if now - _vsv_tg['boot'] < VSV_TG_WARMUP_SEC:
        return []
    st = _vsv_setup.get('st')
    if st is None:
        db = _vsv_db()
        try:
            raw = db.get_setting(VSV_SETUP_KEY, None) if db is not None else None
        except Exception:
            raw = None
        st = raw if isinstance(raw, dict) else {}
    rows = (recommended_payload(now) or {}).get('rows') or []
    amap = (_rec_cache.get('amap') or (0, {}))[1] or {}
    new, st2 = vsv_setup_new(rows, amap, st, now)
    _vsv_setup['st'] = st2
    try:
        vsv_setup_autooff(rows, now)
    except Exception as e:
        print(f"[VSV-SETUP] autooff: {type(e).__name__}: {e}")
    if st2 != st:
        db = _vsv_db()
        try:
            if db is not None:
                db.set_setting(VSV_SETUP_KEY, st2)
        except Exception:
            pass
    if not new:
        return []
    subs = vsv_setup_subs()
    if not subs:
        return []
    if send is None:
        from web.tg_outbox import send   # 👥 23.12: спільна черга Telegram
    done = []
    for r, side, a in new:
        chats = vsv_setup_recipients(subs, r.get('symbol'))
        if not chats:
            continue
        txt = vsv_setup_text(r, side, a)
        ok = 0
        for c in chats:
            try:
                ok += 1 if send(c, txt) else 0
            except Exception:
                pass
        S = str(r.get('symbol') or '').upper()
        done.append((S, side))
        try:
            from detection.activity_log import log_activity
            log_activity(S, 'signal', f"🛰 VSV SIGNALS · СЕТАП {side} → особисто в Telegram: {ok}/{len(chats)}",
                         side=side, source='VSV', extra={'vsv_setup': True, 'sent': ok})
        except Exception:
            pass
    return done


def _vsv_tg_loop():
    while True:
        try:
            vsv_dir_tick()
        except Exception as e:
            print(f"[VSV-DIR] {type(e).__name__}: {e}")
        try:
            vsv_setup_tick()
        except Exception as e:
            print(f"[VSV-SETUP] {type(e).__name__}: {e}")
        try:
            vsv_tg_tick()
        except Exception as e:
            print(f"[VSV-TG] {type(e).__name__}: {e}")
        try:
            qm_tg_tick()
        except Exception as e:
            print(f"[QM-TG] {type(e).__name__}: {e}")
        time.sleep(VSV_TG_TICK_SEC)


def vsv_tg_start():
    t = _vsv_tg.get('thread')
    if t is None or not t.is_alive():
        t = threading.Thread(target=_vsv_tg_loop, name='vsv-signals-tg', daemon=True)
        _vsv_tg['thread'] = t
        t.start()


# ── 🔱 Quasimodo на інфосайті: лише монети «біля входу» (вимога 07.12) ──────
# Процес QM: зародження → зняття ліквідності → MSS → ретест QML → сигнал.
# Користувачу досить бачити монети, що вже ДІЙШЛИ до входу (MSS / ретест / свіжий
# сигнал); зародження і sweep лишаються в боті. Дані — ТОЙ САМИЙ `QmEngine.state()`,
# що й блок 🔱 у боті (лише читання памʼяті, біржу не смикаємо).
QM_NEAR_STAGES = ('retest', 'signal')   # 15.12: на сайті — лише після ретесту зони QML

QM_SIG_FRESH = 4 * 3600         # сигнал показуємо ще 4 год після спрацювання
QM_TTL = 5.0
QM_SHOW = 30
_qm_cache = {'at': 0.0, 'data': None}
_QM_KEYS = ('symbol', 'key', 'side', 'stage', 'stage_ua', 'score', 'grade', 'qml', 'zone', 'head',
            'h1', 'l1', 'mss', 'sl', 'tp1', 'tgt', 'entry', 'touches', 'pd_pct', 'src', 'history',
            'mpl', 'tgt_ext', 'rr1', 'rr_ext', 'sl_plan', 'atr', 'parts', 'gate', 'entry_ok',
            # 🧮 16.12: тренд на вході й зараз (попередження «проти тренду»)
            'trend', 'trend_dir', 'trend_now', 'trend_dir_now', 'trend_block')
# 13.12: рішення по входу (професійні терміни) — режим «retest» (VOB 15m + VOB 5m)
QM_DECISION_UA = {'exec': 'Вхід виконано', 'trigger': 'Очікуємо тригер VOB 5m',
                  'notrade': 'No trade: VOB 15m не в бік', 'retest': 'Очікуємо ретест QML',
                  'check': 'Перевіряємо VOB 15m / 5m'}


def qm_decision(r):
    """ЧИСТА: рішення бота по входу для рядка QM. → {'state', 'label', 'why'} | None.
    exec — угоду відкрито · trigger — VOB 15m у бік, чекаємо VOB 5m · notrade — останній
    VOB 15m не в бік (вхід не розглядаємо) · retest — MSS є, ретесту ще немає."""
    r = r or {}
    v5 = r.get('v5') if isinstance(r.get('v5'), dict) else {}
    if r.get('entry_ok'):
        st, why = 'exec', ''
        en = r.get('entered') if isinstance(r.get('entered'), dict) else {}
        if en.get('trend') == 'against':
            why = 'проти тренду VSV-Trend: TP-1 на ½ шляху QML → точка 4'
        elif en.get('trend') == 'with':
            why = 'за трендом VSV-Trend'
    elif v5.get('state') in ('late', 'dead', 'trend') or r.get('trend_block'):   # 16.12: не за трендом — бот не входить
        return None                     # 15.12: ціна далеко від зони / патерн знято — не радимо
    elif v5.get('state') == 'wait5':
        st, why = 'trigger', v5.get('why') or ''
    elif v5.get('state') == 'no15':
        st, why = 'notrade', v5.get('why') or ''
    elif v5.get('state') == 'away':
        # 20.12: VOB 15m / 5m рахуються лише в момент ретесту — ціна зараз поза зоною
        # (на сайті не показуємо, як і «перевіряємо VOB» — вердикту VOB ще немає)
        st, why = 'check', 'ціна поза зоною QML — VOB 15m / 5m перевіряються лише на ретесті зони'
    elif r.get('stage') == 'mss':
        st, why = 'retest', 'MSS підтверджено — ціна ще не повернулась у зону QML'
    elif r.get('stage') in ('retest', 'signal'):
        # 14.12: ретест є, але перевірки останніх VOB 15m / 5m ще не було (вона йде на
        # закритті 5m) — не «сетап актуальний», а очікування рішення бота.
        st, why = 'check', 'ретест QML є — бот перевіряє останні VOB 15m і 5m на закритті 5m'
    else:
        return None
    return {'state': st, 'label': QM_DECISION_UA[st], 'why': why}
QM_SL_BUF_ATR = 0.1             # = quasimodo.SL_BUF_ATR (тест звіряє)
QM_TARGET_R = 2.0               # = quasimodo.TARGET_R
QM_SL_MIN_ATR = 1.0             # = quasimodo.SL_MIN_ATR (підлога стопу)
QM_LATE_R = 0.5                 # ціна пішла у бік угоди далі за 0.5R від входу → вхід запізно
QM_MIN_RR_NOW = 1.0             # з поточної ціни до 2R лишилось < 1R → не входити


def qm_plan(r):
    """ЧИСТА: план угоди сетапу. Сигнал → рівні детектора (вхід / SL / 2R).
    MSS / ретест → ПЛАНОВІ рівні: вхід = QML, SL = голова ± 0.1·ATR, ціль = 2R."""
    side = (r or {}).get('side')
    if (r or {}).get('stage') not in ('mss', 'retest', 'signal'):
        return None                # 08.12: до MSS плану немає — патерн ще не підтверджено
    lv = (r or {}).get('lv')
    if isinstance(lv, dict) and lv.get('entry') and lv.get('sl') and (lv.get('tp2') or lv.get('tp1')):
        # 08.12: ЄДИНЕ джерело рівнів — `quasimodo.plan_levels` (рушій кладе в рядок).
        # 13.12: TP-2 у QM не використовується → ціль угоди = TP-1.
        _t2 = float(lv['tp2']) if lv.get('tp2') else None
        return {'entry': float(lv['entry']), 'sl': float(lv['sl']), 'tgt': float(lv.get('tgt') or _t2 or lv['tp1']),
                'tp1': lv.get('tp1'), 'tp2': _t2, 'tp2_kind': lv.get('tp2_kind') if _t2 else None, 'tp1_kind': lv.get('tp1_kind'),
                'rr1': lv.get('rr1'), 'rr2': lv.get('rr2'), 'risk': float(lv['risk']),
                'risk_pct': lv.get('risk_pct'), 'planned': bool(lv.get('planned'))}
    sg = -1 if side == 'SHORT' else 1
    entry, sl, tgt = r.get('entry'), r.get('sl'), r.get('tgt')
    planned = False
    if not (entry and sl and tgt):
        head = (r.get('head') or {}).get('p') if isinstance(r.get('head'), dict) else r.get('head')
        entry = r.get('qml')
        if not (entry and head):
            return None
        a = float(r.get('atr') or 0)
        # = детектор: голова ± буфер, але не ближче QM_SL_MIN_ATR·ATR від входу
        sl = r.get('sl_plan') or (float(head) - sg * QM_SL_BUF_ATR * a)
        if (float(entry) - float(sl)) * sg < QM_SL_MIN_ATR * a:
            sl = float(entry) - sg * QM_SL_MIN_ATR * a
        risk = (sl - entry) * -sg
        if risk <= 0:
            return None
        tgt = entry + sg * QM_TARGET_R * risk
        planned = True
    risk = abs(float(sl) - float(entry))
    if risk <= 0:
        return None
    return {'entry': float(entry), 'sl': float(sl), 'tgt': float(tgt), 'tp1': r.get('tp1'),
            'tp2': None, 'tp2_kind': None,
            'risk': risk, 'risk_pct': round(risk / abs(float(entry)) * 100, 2), 'planned': planned}


def qm_actuality(side, plan, price):
    """ЧИСТА: чи сетап ще придатний для входу ЗАРАЗ, з поточної ціни.
    → {state, r_now, rr_now, why}; state: ok · late · tp1 · stop · nodata.
    r_now — де ціна від входу в R (+ = у бік угоди); rr_now — скільки R до цілі 2R
    лишилось на одиницю ризику до SL, якщо входити ЗАРАЗ."""
    if not plan or not price:
        return {'state': 'nodata', 'r_now': None, 'rr_now': None, 'why': 'немає ціни'}
    sg = -1 if side == 'SHORT' else 1
    e, sl, risk = plan['entry'], plan['sl'], plan['risk']
    # 13.12: TP-2 у QM не використовується — фінальна ціль = TP-1 (далі трейл ШІ)
    tgt = plan.get('tp2') or plan.get('tp1') or plan['tgt']
    r_now = round((price - e) * sg / risk, 2)
    to_sl, to_tgt = (price - sl) * sg, (tgt - price) * sg
    rr_now = round(to_tgt / to_sl, 2) if to_sl > 0 else None
    tp1 = plan.get('tp1')
    if to_sl <= 0:
        return {'state': 'stop', 'r_now': r_now, 'rr_now': None, 'why': 'ціна за SL — сетап зламано'}
    if to_tgt <= 0 and not plan.get('tp2') and tp1:
        return {'state': 'tp1', 'r_now': r_now, 'rr_now': rr_now, 'why': 'ціна вже пройшла TP1 — рух відпрацьовано'}
    if to_tgt <= 0:
        return {'state': 'tgt', 'r_now': r_now, 'rr_now': rr_now,
                'why': 'ціна вже за ціллю (TP1) — рух відпрацьовано' if not plan.get('tp2') else 'ціна вже за TP2 — рух відпрацьовано'}
    if tp1 and (price - float(tp1)) * sg >= 0:
        return {'state': 'tp1', 'r_now': r_now, 'rr_now': rr_now, 'why': 'ціна вже пройшла TP1 — рух відпрацьовано'}
    # 13.12: без TP-2 R:R «до TP-1» рішення не ухвалює (вимога: R:R не вирішує) —
    # «запізно» лише коли ціна пішла від входу далі QM_LATE_R.
    if r_now > QM_LATE_R or (plan.get('tp2') and rr_now is not None and rr_now < QM_MIN_RR_NOW):
        return {'state': 'late', 'r_now': r_now, 'rr_now': rr_now,
                'why': 'ціна відійшла від входу — R:R з поточної ціни слабкий'}
    return {'state': 'ok', 'r_now': r_now, 'rr_now': rr_now, 'why': ''}


def qm_near_rows(rows, now, fresh=QM_SIG_FRESH, limit=QM_SHOW, prices=None):
    """ЧИСТА: рядки `QmEngine.state()['rows']` → лише «біля входу», стиснені для сайту.
    Сигнал — лише свіжий (≤ fresh після спрацювання) І ще придатний з поточної ціни
    (не за SL, не пройшов TP1). Порядок: сигнал → ретест → MSS, далі Score ↓."""
    prices = prices or {}
    out = []
    for r in rows or []:
        st = (r or {}).get('stage')
        if st not in QM_NEAR_STAGES:
            continue
        hist = [h for h in (r.get('history') or []) if isinstance(h, dict)]
        en = r.get('entered')
        if r.get('entry_ok') is not None:
            # 09.12 режим VOB 5m: «сигнал» = бот реально ввійшов за VOB; детекторний
            # «сигнал» без VOB — ще очікування (показ як ретест)
            if r.get('entry_ok'):
                et = (en or {}).get('t') if isinstance(en, dict) else en
                if not et or now - float(et) > fresh:
                    continue
                r = dict(r, stage='signal')
                hist = [h for h in hist if h.get('stage') != 'signal'] + [{'stage': 'signal', 't': et}]
            elif st == 'signal':
                r = dict(r, stage='retest')
                hist = [h for h in hist if h.get('stage') != 'signal']
            st = r['stage']
        elif st == 'signal':
            ts = [h.get('t') for h in hist if h.get('stage') == 'signal' and h.get('t')]
            if not ts or now - float(ts[-1]) > fresh:
                continue
        if r.get('gate') not in (None, 'ok'):
            continue          # 08.12: ворота угоди бота не пройдено — бот не відкриє, сайт не радить
        d = {k: r.get(k) for k in _QM_KEYS}
        d['history'] = [{'stage': h.get('stage'), 't': h.get('t')} for h in hist]
        d['times'] = {k: v for k, v in (r.get('times') or {}).items() if isinstance(v, (int, float))}
        plan = qm_plan(r)
        px = prices.get(r.get('symbol'))
        act = qm_actuality(r.get('side'), plan, px)
        dec = qm_decision(r)
        if r.get('trend_block') or dec is None:
            # 22.12 (скрін BNB / BTC «проти тренду»): бот по сетапу нічого не вирішив —
            # не за трендом VSV-Trend / запізно / патерн знято. Раніше такий рядок НЕ
            # відкидався і показувався з «сетап актуальний», якщо ціна була біля входу.
            continue
        if dec['state'] in ('notrade', 'check'):
            # 13.12: бот угоду не розглядає — на сайті не радимо.
            # 14.12 (кейс XRP): «перевіряємо VOB» = вердикту VOB 15m / 5m ще НЕМАЄ;
            # невідомо ≠ «можна» — рядок з'явиться лише після перевірки бота.
            continue
        if act['state'] != 'ok' and not (dec and dec['state'] == 'exec' and act['state'] in ('late', 'nodata')):
            continue          # 07.12: запізно / пройшов TP1 / за SL / без ціни — на сайті не показуємо
        d['plan'], d['act'], d['price'], d['dec'] = plan, act, px, dec
        out.append(d)
    out.sort(key=lambda x: (-QM_NEAR_STAGES.index(x['stage']), -(x.get('score') or 0)))
    return out[:limit]


def _qm_payload_build(now=None):
    now = time.time() if now is None else now
    c = _qm_cache
    if c['data'] is not None and now - c['at'] < QM_TTL:
        return c['data']
    data = {'ok': True, 'rows': [], 'enabled': False, 'ts': now}
    try:
        import sys as _sys
        m = _sys.modules.get('detection.quasimodo')
        eng = m.get_qm_engine() if m and hasattr(m, 'get_qm_engine') else None
        if eng is not None:
            st = eng.state()
            syms = sorted({(r or {}).get('symbol') for r in st.get('rows') or []
                           if (r or {}).get('stage') in QM_NEAR_STAGES} - {None})
            data.update({'rows': qm_near_rows(st.get('rows'), now, prices=_vsv_prices(syms)),
                         'enabled': bool((st.get('settings') or {}).get('enabled')),
                         'tf': (st.get('settings') or {}).get('tf'),
                         'ltf': (st.get('settings') or {}).get('ltf'),
                         'stage_ua': st.get('stage_ua') or {}})
    except Exception as e:
        data['error'] = str(e)[:160]
    c['at'], c['data'] = now, data
    return data


# ─── 🧩 15.12: «VSV-ГОТОВНІСТЬ» У «ПОКАЗУВАТИ СИГНАЛИ» ───
# Монети банера 🧩 VSV-Готовність, що ГОТУЮТЬСЯ до руху: блок дав монеті
# напрямок (бал вищого боку ≥ СЕРЕДНІЙ і перевага > 10 п.п. — правило
# `fuel_filter.rdy_mm_dir`, ЄДИНЕ джерело). Свого розрахунку тут немає: лише
# ЧИТАННЯ готового знімка блоку (`mm_monitor_state(book='rdy')`).
RDY_TTL = 5.0
_rdy_cache = {'at': 0.0, 'data': None}
RDY_GRADE_CLS = {'ВІДМІННИЙ': 'A', 'ХОРОШИЙ': 'B', 'СЕРЕДНІЙ': 'C'}


def _fc_side(f):
    """ЧИСТА: прогноз {'side','pct','conf'} → 'LONG' / 'SHORT' / 'FLAT' / None."""
    if not isinstance(f, dict) or f.get('side') is None:
        return None
    try:
        sd = int(f.get('side') or 0)
    except (TypeError, ValueError):
        return None
    return 'LONG' if sd > 0 else 'SHORT' if sd < 0 else 'FLAT'


def rdy_sig_rows(rows):
    """ЧИСТА: рядки блоку 🧩 → рядки таблиці інфосайту. Лише монети з
    напрямком (LONG / SHORT); ⚖ рівновага і «немає даних» не показуються.
    Порядок: 🎯 HOT першими → вищий бал → більша перевага → символ."""
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        side = r.get('mm')
        if side not in ('LONG', 'SHORT') or r.get('rdy_score') is None:
            continue
        g = str(r.get('rdy_grade') or '')
        out.append({
            'symbol': str(r.get('symbol') or '').upper(), 'side': side,
            'score': int(r.get('rdy_score') or 0), 'grade': g,
            'cls': RDY_GRADE_CLS.get(g, 'C'), 'hot': bool(r.get('rdy_hot')),
            'l': r.get('rdy_l'), 's': r.get('rdy_s'),
            'edge': int(r.get('strength') or 0),
            'since': r.get('state_since'),
            'price': r.get('price'), 'chg': r.get('price_chg'),
            'pdir': r.get('price_dir'), 'span': r.get('price_span'),
            'f1': _fc_side(r.get('f1')), 'f4': _fc_side(r.get('f4')),
            'in_trade': bool(r.get('in_trade')),
        })
    out.sort(key=lambda x: (not x['hot'], -x['score'], -x['edge'], x['symbol']))
    return out


def _rdy_payload_build(now=None):
    now = time.time() if now is None else now
    c = _rdy_cache
    if c['data'] is not None and now - c['at'] < RDY_TTL:
        return c['data']
    data = {'ok': True, 'rows': [], 'enabled': False, 'ts': now}
    try:
        from detection.fuel_filter import get_fuel_filter
        ff = get_fuel_filter()
        if ff is not None and hasattr(ff, 'mm_monitor_state'):
            st = ff.mm_monitor_state(ff.get_settings(), book='rdy') or {}
            bias = st.get('bias') or {}
            sc = st.get('scan') or {}
            data.update({'rows': rdy_sig_rows(st.get('rows')),
                         'enabled': bool(st.get('enabled')),
                         'bias': {'dir': bias.get('dir'), 'pct': bias.get('pct'),
                                  'since': bias.get('since')},
                         'scan': {'ts': sc.get('ts'), 'next_at': sc.get('next_at'),
                                  'interval_min': sc.get('interval_min'),
                                  'graded': sc.get('graded')}})
    except Exception as e:
        data['error'] = str(e)[:160]
    c['at'], c['data'] = now, data
    return data


# ─── 🎢 23.12: Фаза імпульсу на головній інфосайту ───
PUMP_TTL = 5.0
_pump_cache = {'at': 0.0, 'data': None}


def _pump_payload_build(now=None):
    """Знімок рушія Фази імпульсу (лише читання памʼяті, кеш 5с)."""
    now = time.time() if now is None else now
    c = _pump_cache
    if c['data'] is not None and now - c['at'] < PUMP_TTL:
        return c['data']
    data = {'ok': True, 'rows': [], 'enabled': False, 'ts': now}
    try:
        from detection.pump_phase import get_pump_radar
        eng = get_pump_radar()
        if eng is not None:
            st = eng.state(now)
            data.update({'rows': st.get('rows') or [], 'enabled': st.get('enabled'),
                         'shadow': st.get('shadow'), 'pass_at': (st.get('stats') or {}).get('at')})
    except Exception as e:
        data['error'] = str(e)[:160]
    c['at'], c['data'] = now, data
    return data


# ─── 💰 23.12: «Funding — моніторинг дисбалансу» на головній інфосайту ───
FUND_TTL = 5.0
_fund_cache = {'at': 0.0, 'data': None}
_FUND_M_KEYS = ('rate', 'price', 'oi_1h', 'oi_4h', 'p_1h', 'p_4h', 'oi_0', 'p_0', 'span', 'basis', 'basis_1h')
_FUND_ST_KEYS = ('ext', 'ext_t', 'no_ext', 'mss', 'mss_t', 'mss_level', 'sweep', 'sweep_level')
_FUND_POST_KEYS = ('ext', 'pull_hi', 'level', 'mss_t')
FUND_EVENTS = 12


def _fund_post_view(p):
    """ЧИСТА: стан «після зламу» → поля для клітинки структури (екстремум, відкат, рівень зламу, рух)."""
    if not isinstance(p, dict):
        return None
    v = p.get('view') or {}
    out = {k: v.get(k) for k in _FUND_POST_KEYS}
    out['move'] = p.get('move')
    return out


_FUND_SQZ_KEYS = ('ext', 'no_ext', 'mss', 'mss_t', 'mss_level')


def _fund_sqz_view(q):
    """ЧИСТА (23.12): стан «після сквізу» → вершина, свічок без нової, рівень зламу,
    Фаза імпульсу (етап / бал виснаження), рух сквізу."""
    if not isinstance(q, dict):
        return None
    v = q.get('view') or {}
    out = {k: v.get(k) for k in _FUND_SQZ_KEYS}
    out['move'] = q.get('move')
    out['exh_src'] = q.get('exh_src')
    pm = q.get('pump') if isinstance(q.get('pump'), dict) else None
    out['pump_stage'] = pm.get('stage') if pm else None
    out['pump_exh'] = pm.get('exh') if pm else None
    return out


def fund_rows(rows):
    """ЧИСТА: рядки рушія `funding_watch.state()` → стислий вигляд для інфосайту
    (ті самі числа, що таблиця бота; хронологія, графіки й службові поля — ні)."""
    out = []
    for r in rows or []:
        if not isinstance(r, dict) or not r.get('symbol'):
            continue
        m = r.get('m') or {}
        tr = r.get('trade') or None
        out.append({'symbol': r['symbol'], 'stage': r.get('stage'), 'stage_ua': r.get('stage_ua'),
                    'stage_t': r.get('stage_t') or {}, 'side': r.get('side'), 'crowd': r.get('crowd'),
                    'rate': m.get('rate') if m.get('rate') is not None else r.get('rate_now'),
                    'f0': r.get('f0'), 'fmax': r.get('fmax'), 'next_ms': r.get('next_ms'),
                    'm': {k: m.get(k) for k in _FUND_M_KEYS},
                    'score': (r.get('sc') or {}).get('score'), 'band': (r.get('sc') or {}).get('band'),
                    'parts': (r.get('sc') or {}).get('parts') or {}, 'missing': (r.get('sc') or {}).get('missing') or [],
                    'f0_t': r.get('f0_t'), 'fmax_t': r.get('fmax_t'), 'f_1h': m.get('f_1h'),
                    'spark': [list(x) for x in (r.get('spark') or [])][-97:],
                    'trade': ({k: tr.get(k) for k in ('entry', 'sl', 'tp', 'r', 'res', 't')} if tr else None),
                    'post': bool(r.get('post')), 'repeat': r.get('repeat') or 0,
                    'since': r.get('promoted_at') or r.get('added_at'),
                    # 23.12: поля з таблиці бота — базис, натовп L/S, структура 15m, обсяг / тиск
                    'ls_buy': (r.get('ls') or {}).get('buy') if isinstance(r.get('ls'), dict) else None,
                    'pctl': (r.get('fh') or {}).get('pctl'), 'streak': (r.get('fh') or {}).get('streak') or 0,
                    'st': {k: (r.get('st') or {}).get(k) for k in _FUND_ST_KEYS},
                    'post_v': _fund_post_view(r.get('post')),
                    'sqz': bool(r.get('sqz')), 'sqz_v': _fund_sqz_view(r.get('sqz')),
                    'vol_x': (r.get('vv') or {}).get('vol_x'), 'press': (r.get('vv') or {}).get('press'),
                    'vol24h': r.get('vol24h'),
                    'events': [{'t': e.get('t'), 'stage': e.get('stage'), 'why': e.get('why')}
                               for e in (r.get('events') or [])[-FUND_EVENTS:] if isinstance(e, dict)]})
    return out


def fund_filter(rows, hide):
    """ЧИСТА: прибрати монети, які користувач сховав собі."""
    h = set(hide or [])
    return [r for r in rows or [] if r.get('symbol') not in h]


def _fund_payload_build(now=None):
    now = time.time() if now is None else now
    c = _fund_cache
    if c['data'] is not None and now - c['at'] < FUND_TTL:
        return c['data']
    data = {'ok': True, 'rows': [], 'enabled': False, 'ts': now}
    try:
        from detection.funding_watch import get_funding_watch
        eng = get_funding_watch()
        if eng is not None:
            st = eng.state(now)
            rows_ = fund_rows(st.get('rows'))
            try:
                from detection.pump_phase import get_pump_radar
                _pr = get_pump_radar()
                pv = _pr.view([r['symbol'] for r in rows_]) if _pr is not None else {}
            except Exception:
                pv = {}
            for r in rows_:
                r['pump'] = pv.get(r['symbol'])
            data.update({'rows': rows_, 'enabled': bool(st.get('enabled')),
                         'stages': st.get('stages') or {}, 'show_min_pct': st.get('show_min_pct'),
                         'pre_n': st.get('pre_n') or 0, 'server_now': now})
    except Exception as e:
        data['error'] = str(e)[:160]
    c['at'], c['data'] = now, data
    return data


# ─── 🔱 13.12: КАРТА QM ДЛЯ ГРАФІКА — з активних патернів і з угод (`pos['qm']`) ───
QM_MAP_DAYS = 7
QM_MAP_MAX = 6


def qm_map_from_ctx(ctx, sym=None):
    """ЧИСТА: контекст патерну угоди (`quasimodo.trade_context`) → рядок формату
    `qmRoadmap` інфосайту (точки, зона, рівні угоди, час етапів)."""
    if not isinstance(ctx, dict) or ctx.get('side') not in ('LONG', 'SHORT'):
        return None
    t = {k: v for k, v in (ctx.get('times') or {}).items() if isinstance(v, (int, float))}
    plan = None
    if ctx.get('entry') and ctx.get('sl'):
        try:
            e, sl = float(ctx['entry']), float(ctx['sl'])
            plan = {'entry': e, 'sl': sl, 'tp1': ctx.get('tp1'), 'tp2': ctx.get('tp2'),
                    'tgt': ctx.get('tp2') or ctx.get('tp1'), 'tp2_kind': ctx.get('tp2_kind'), 'rr1': ctx.get('rr1'),
                    'risk_pct': ctx.get('risk_pct'), 'planned': False, 'tp1_kind': ctx.get('tp1_kind')}
        except (TypeError, ValueError):
            plan = None
    return {'symbol': (sym or ctx.get('S') or '').upper(), 'side': ctx['side'], 'key': ctx.get('key'),
            'stage': 'signal' if plan else (ctx.get('pattern_stage') or 'retest'),
            'h1': ctx.get('h1'), 'l1': ctx.get('l1'), 'head': ctx.get('head'), 'mss': ctx.get('mss'),
            'zone': ctx.get('zone'), 'qml': ctx.get('qml'), 'times': t,
            'history': [{'stage': k, 't': v} for k, v in sorted(t.items(), key=lambda x: x[1])],
            'plan': plan, 'score': ctx.get('score'), 'grade': ctx.get('grade'),
            'trend': ctx.get('trend'), 'trend_dir': ctx.get('trend_dir'), 'tf': ctx.get('tf'), 'src': 'trade'}


def qm_map_from_arch(r, sym):
    """ЧИСТА (21.12): запис архіву рушія QM → рядок формату `qmRoadmap`."""
    if not isinstance(r, dict) or r.get('side') not in ('LONG', 'SHORT'):
        return None
    t = {k: v for k, v in (r.get('times') or {}).items() if isinstance(v, (int, float))}
    en = r.get('entry') if isinstance(r.get('entry'), dict) else None
    plan = None
    if en and en.get('entry') and en.get('sl'):
        plan = {'entry': en.get('entry'), 'sl': en.get('sl'), 'tp1': en.get('tp1'), 'tgt': en.get('tp1'),
                'tp1_kind': en.get('tp1_kind'), 'rr1': en.get('rr1'), 'risk_pct': en.get('risk_pct'),
                'planned': False}
        t.setdefault('signal', en.get('t'))
    return {'symbol': str(sym or '').upper(), 'side': r['side'], 'key': r.get('key'),
            'stage': r.get('stage') or 'mss', 'h1': r.get('h1'), 'l1': r.get('l1'), 'head': r.get('head'),
            'mss': r.get('mss'), 'zone': r.get('zone'), 'qml': r.get('qml'), 'times': t,
            'history': [{'stage': k, 't': v} for k, v in sorted(t.items(), key=lambda x: x[1])],
            'plan': plan, 'score': r.get('score'), 'grade': r.get('grade'),
            'trend': (en or {}).get('trend') or r.get('trend'), 'src': 'arch',
            'ended': r.get('ended'), 'why': r.get('why'), 'why_ua': r.get('why_ua'),
            'entered': bool(plan)}


QM_MAP_TTL = 5.0              # 👥 23.12: карта QM монети — спільна на всіх
_qm_map_cache = {}


def _qm_map_payload_build(sym, with_trades=False, now=None, hist=False):
    """🔱 Карта QM монети: активні патерни рушія (як таблиця) + за правом — угоди
    бота з контекстом патерну (відкриті й закриті за QM_MAP_DAYS). Лише читання."""
    now = time.time() if now is None else now
    S = str(sym or '').upper().strip()
    out = {'ok': True, 'symbol': S, 'maps': [], 'tf': None}
    if not S:
        return out
    try:
        import sys as _sys
        m = _sys.modules.get('detection.quasimodo')
        eng = m.get_qm_engine() if m and hasattr(m, 'get_qm_engine') else None
        if eng is not None:
            st = eng.state()
            out['tf'] = (st.get('settings') or {}).get('tf')
            for r in st.get('rows') or []:
                if (r or {}).get('symbol') == S and r.get('stage') in QM_NEAR_STAGES:
                    d = {k: r.get(k) for k in _QM_KEYS}
                    d['times'] = {k: v for k, v in (r.get('times') or {}).items() if isinstance(v, (int, float))}
                    d['plan'] = qm_plan(r)
                    d['src'] = 'pattern'
                    out['maps'].append(d)
    except Exception as e:
        out['error'] = str(e)[:160]
    if hist:
        # 21.12: УСЯ історія патернів монети з архіву рушія (кнопка QM на графіку)
        try:
            import sys as _sys
            m = _sys.modules.get('detection.quasimodo')
            eng = m.get_qm_engine() if m and hasattr(m, 'get_qm_engine') else None
            seen = {(x.get('side'), x.get('key')) for x in out['maps']}
            if eng is not None and hasattr(eng, 'archive'):
                for r in eng.archive(S):
                    mp = qm_map_from_arch(r, S)
                    if mp and (mp['side'], mp['key']) not in seen:
                        seen.add((mp['side'], mp['key']))
                        out['maps'].append(mp)
        except Exception as e:
            out['error'] = str(e)[:160]
    if with_trades:
        try:
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
            recs = []
            if tm is not None:
                with tm._lock:
                    for book in (tm._positions, tm._shadow_positions):
                        p = book.get(S)
                        if p and isinstance(p.get('qm'), dict):
                            recs.append((float(p.get('opened_at') or now), dict(p['qm'], _open=True)))
                    for c in list(tm._closed_trades) + list(tm._shadow_closed):
                        if (str(c.get('symbol') or '').upper() == S and isinstance(c.get('qm'), dict)
                                and now - float(c.get('closed_at') or 0) < QM_MAP_DAYS * 86400):
                            recs.append((float(c.get('opened_at') or 0), c['qm']))
            recs.sort(key=lambda x: -x[0])
            for _t, ctx in recs[:QM_MAP_MAX]:
                mp = qm_map_from_ctx(ctx, S)
                if mp:
                    mp['open'] = bool(ctx.get('_open'))     # 16.12: угода ще відкрита (кнопка QM)
                    out['maps'].append(mp)
        except Exception as e:
            out['error'] = str(e)[:160]
    if hist and out['maps']:
        # один патерн — одна карта: живий патерн > угода > архів (21.12)
        pri = {'pattern': 0, 'trade': 1, 'arch': 2}
        uniq, seen = [], set()
        for mp in sorted(out['maps'], key=lambda x: pri.get(x.get('src'), 3)):
            k = (mp.get('side'), mp.get('key'))
            if mp.get('key') and k in seen:
                continue
            seen.add(k)
            uniq.append(mp)
        out['maps'] = uniq
    return out


# ─── 🧠 13.12: ВЕРДИКТ DECISION ПО МОНЕТІ — у шапку графіка кабінету ────────
DEC_TTL = 30.0
_dec_cache = {}
DEC_VERDICT_UA = {'good': 'СИЛЬНИЙ', 'marginal': 'СЕРЕДНІЙ', 'poor': 'СЛАБКИЙ'}


def decision_view(dec):
    """ЧИСТА: `compute_decision` → два рядки шапки (як банер Decision бота)."""
    if not isinstance(dec, dict) or not dec.get('headline'):
        return None
    rec = str(dec.get('recommended') or 'NEUTRAL').upper()
    return {'recommended': rec, 'headline': str(dec.get('headline')),
            'verdict': dec.get('verdict'), 'verdict_ua': DEC_VERDICT_UA.get(dec.get('verdict'), ''),
            'confidence': dec.get('confidence'), 'rationale': str(dec.get('rationale') or ''),
            'parts': dec.get('rationale_parts') if isinstance(dec.get('rationale_parts'), dict) else None,
            'prob_long': dec.get('prob_long'), 'prob_short': dec.get('prob_short')}


def _decision_payload_build(sym, now=None):
    now = time.time() if now is None else now
    S = str(sym or '').upper().strip()
    if not S:
        return {'ok': False, 'error': 'symbol'}
    c = _dec_cache.get(S)
    if c and now - c[0] < DEC_TTL:
        return c[1]
    data = {'ok': False, 'symbol': S, 'ts': now}
    try:
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        px = (_vsv_prices([S]) or {}).get(S)
        if tm is not None and px:
            v = decision_view(tm.compute_decision(S, float(px), force=True))
            if v:
                data = dict(v, ok=True, symbol=S, ts=now)
            else:
                data['error'] = getattr(tm, '_decision_err', '') or 'немає вердикту'
        else:
            data['error'] = 'немає ціни' if tm is not None else 'TM недоступний'
    except Exception as e:
        data['error'] = str(e)[:160]
    if len(_dec_cache) > 300:
        _dec_cache.clear()
    _dec_cache[S] = (now, data)
    return data


# ─── 🔱 QM «ГОТОВИЙ ДО ВХОДУ» → ОСОБИСТО В TELEGRAM (вимога 07.12) ───────────
# Перемикач у картці 🔱 QUASIMODO інфосайту (`prefs['info']['qm_tg']`). Подія =
# патерн зʼявився у списку сайту (ТОЙ САМИЙ `qm_near_rows`: лише «можна входити»).
# Одне повідомлення на патерн і фазу: 🎯 ціна біля зони QML (MSS / ретест) і
# 🔱 сигнал входу. Перший прохід — тиха база.
QM_TG_KEY = 'qm_tg_v1'
QM_TG_KEEP = 3 * 86400
_qm_tg = {'st': None}
_qsubs = {'at': 0.0, 'data': []}


def qm_tg_subs(force=False):
    now = time.time()
    with _subs_lock:
        if not force and now - _qsubs['at'] < SUBS_TTL:
            return _qsubs['data']
    try:
        from web.auth import info_qm_tg_subscribers
        data = info_qm_tg_subscribers()
    except Exception:
        data = []
    with _subs_lock:
        _qsubs['at'], _qsubs['data'] = now, data
    return data


def qm_tg_subs_invalidate():
    with _subs_lock:
        _qsubs['at'] = 0.0


def qm_tg_phase(stage):
    return 'signal' if stage == 'signal' else 'zone'


def qm_tg_new(rows, st, now, keep=QM_TG_KEEP):
    """ЧИСТА: рядки сайту (лише «можна входити») → ([нові рядки], новий стан).
    Ключ = монета|патерн|фаза; перший прохід — тиха база; старі ключі (> keep) геть."""
    st = dict(st or {})
    sent = {k: v for k, v in (st.get('sent') or {}).items()
            if isinstance(v, (int, float)) and now - v < keep}
    first = not st.get('init')
    new = []
    for r in rows or []:
        # 09.12: «🎯 ціна біля зони QML» (MSS / ретест) у TG більше НЕ шлемо —
        # таких було багато, а продовження не підтверджувались. Лише сигнал входу.
        ok = r.get('entry_ok')
        if ok is None:
            ok = qm_tg_phase(r.get('stage')) == 'signal'
        if not ok:
            continue       # 09.12: у режимі VOB 5m — лише коли бот реально ввійшов
        k = f"{r.get('symbol')}|{r.get('key') or r.get('side')}|signal"
        if k in sent:
            continue
        sent[k] = now
        if not first:
            new.append(r)
    return new, {'init': True, 'sent': sent}


def qm_tg_text(r):
    """ЧИСТА: коротке особисте повідомлення «готовий до входу»."""
    r = r or {}
    S = _html_escape(str(r.get('symbol') or '').upper())
    L = r.get('side') == 'LONG'
    p = r.get('plan') if isinstance(r.get('plan'), dict) else {}
    a = r.get('act') if isinstance(r.get('act'), dict) else {}
    sig = r.get('stage') == 'signal'
    head = ('🔱 <b>QUASIMODO · СИГНАЛ ВХОДУ</b>' if sig
            else '🔱 <b>QUASIMODO · ціна біля зони QML</b>')
    lines = [head,
             f"{'🟢' if L else '🔴'} <b>{'LONG' if L else 'SHORT'}</b> · <b>#{S}</b> · 💵 <code>{_vsv_px(r.get('price'))}</code>"]
    lv = []
    if p.get('entry'):
        lv.append(f"{'вхід' if sig else 'план'} <code>{_vsv_px(p['entry'])}</code>")
    if p.get('sl'):
        lv.append(f"🛑 SL <code>{_vsv_px(p['sl'])}</code>")
    if p.get('tp1'):
        lv.append(f"🎯 TP1 <code>{_vsv_px(p['tp1'])}</code>")
    if p.get('tp2'):
        lv.append(f"🏁 TP2 <code>{_vsv_px(p['tp2'])}</code>")
    elif p.get('tp1'):
        lv.append("після TP1 → беззбиток + трейл ШІ")
    if lv:
        lines.append(' · '.join(lv))
    meta = [f"Score {float(r.get('score') or 0):.0f} {_html_escape(str(r.get('grade') or ''))}".strip()]
    if a.get('rr_now') is not None:
        meta.append(f"R:R зараз {float(a['rr_now']):.1f}")
    if not sig:
        meta.append('чекаємо підтвердження')
    lines.append(' · '.join(meta))
    # 🧮 16.12: угода ПРОТИ банера VSV-Trend — окремим рядком-попередженням
    tr = r.get('trend') or r.get('trend_now')
    if tr == 'against':
        td = str(r.get('trend_dir') or r.get('trend_dir_now') or '').upper()
        lines.append(f"⚠️ <b>Проти тренду</b> VSV-Trend ({_html_escape(td)}) · TP-1 на ½ шляху QML → точка 4")
    return '\n'.join(lines)


def qm_tg_tick(now=None, send=None, rows=None):
    """Один прохід: нові QM «біля входу» → особисто підписникам. → [SYM…]."""
    now = time.time() if now is None else now
    if rows is None:
        if now - _vsv_tg['boot'] < VSV_TG_WARMUP_SEC:
            return []
        rows = (qm_payload(now) or {}).get('rows') or []
    st = _qm_tg.get('st')
    if st is None:
        db = _vsv_db()
        try:
            raw = db.get_setting(QM_TG_KEY, None) if db is not None else None
        except Exception:
            raw = None
        st = raw if isinstance(raw, dict) else {}
    new, st2 = qm_tg_new(rows, st, now)
    _qm_tg['st'] = st2
    if st2 != st:
        db = _vsv_db()
        try:
            if db is not None:
                db.set_setting(QM_TG_KEY, st2)
        except Exception:
            pass
    if not new:
        return []
    chats = [str(c) for c in (qm_tg_subs() or [])]
    if not chats:
        return []
    if send is None:
        from web.tg_outbox import send   # 👥 23.12: спільна черга Telegram
    done = []
    for r in new:
        txt = qm_tg_text(r)
        ok = 0
        for c in chats:
            try:
                ok += 1 if send(c, txt) else 0
            except Exception:
                pass
        S = str(r.get('symbol') or '').upper()
        done.append(S)
        try:
            from detection.activity_log import log_activity
            log_activity(S, 'signal', f"🔱 QM готовий до входу ({r.get('stage')}) → особисто в Telegram: {ok}/{len(chats)}",
                         side=r.get('side'), source='QM', extra={'qm_tg': True, 'sent': ok})
        except Exception:
            pass
    return done


def register_info_portal(app):
    from flask import jsonify, request

    def _me():
        from web.auth import current_user
        return current_user()

    def _perms(u=None):
        from web.auth import _perms_mod
        return _perms_mod().of_user(_me() if u is None else u)

    def _no(key):
        """🛡 403, коли адміністратор не дав користувачу це право."""
        return jsonify({'ok': False, 'error': 'no_perm', 'perm': key,
                        'reason': 'Адміністратор не надав доступ до цього розділу'}), 403

    # 📨 VSV SIGNALS → Telegram «🔔 Сигнали»: тумблер живе в боті (шлях поза
    # /api/info і /api/me → гейт пускає лише користувачів із доступом до бота).
    @app.route('/api/vsv-signals/settings', methods=['GET', 'POST'])
    def api_vsv_signals_settings():
        if request.method == 'POST':
            body = request.get_json(silent=True) or {}
            current = vsv_tg_settings()
            vsv_tg_set(bool(body.get('enabled', current.get('enabled'))), body.get('grade'))
        return jsonify({'ok': True, 'settings': vsv_tg_settings(), 'last': _vsv_tg.get('last'),
                        'in': len(((_vsv_tg.get('st') or {}).get('in')) or [])})

    try:
        vsv_tg_start()
    except Exception as e:
        print(f"[VSV-TG] start: {e}")
    # 📊 етап 2: статистика користувачів, яку зібрав окремий веб-сервер
    try:
        _ss = _snapshot_store()
        if _ss and _ss.configured():
            from web import user_stats
            user_stats.start_remote_drain(_ss.usage_pop)
    except Exception as e:
        print(f"[USAGE] drain start: {e}")
    # 🔥 етап 2.6: фонове оновлення знімків, які переглядають
    try:
        warm_start()
    except Exception as e:
        print(f"[SNAP-WARM] start: {e}")

    @app.route('/api/front/warm')
    def api_front_warm():
        """🔥 Лише лічильники фонового оновлення знімків (жодних даних)."""
        _ss = _snapshot_store()
        return jsonify({'ok': True, 'role': 'bot', 'warm': warm_status(),
                        'redis': (_ss.status() if _ss else {'configured': False})})

    @app.route('/api/info/universe')
    def api_info_universe():
        if not _perms().get('sec_terminal'):
            return _no('sec_terminal')
        """Монети WATCHLIST бота — підказка при додаванні (дані вже пораховані).
        Додати можна й будь-яку іншу USDT-монету — її порахує фоновий потік."""
        return jsonify({'ok': True, 'symbols': sorted(universe()), 'stocks': _sm().catalog(),
                        'tfs': list(CHART_TFS), 'ob_tfs': list(OB_TFS),
                        'vob_tfs': list(VOB_TFS), 'hl_tfs': list(HL_TFS), 'sbr_chart_tfs': list(SBR_CHART_TFS), 'poc_days': list(POC_DAYS),
                        'poc_tfs': list(POC_TFS)})

    @app.route('/api/info/rows')
    def api_info_rows():
        if not _perms().get('sec_terminal'):
            return _no('sec_terminal')
        syms = [x for x in (request.args.get('symbols') or '').split(',') if x]
        return jsonify({'ok': True, 'rows': rows_for(syms), 'ts': time.time()})

    @app.route('/api/info/liq')
    def api_info_liq():
        """💧 Профіль ліквідності монети — ЛИШЕ за кнопкою (ходить на біржу)."""
        a = request.args
        u = _me()
        if not _perms(u).get('ly_liq'):
            return _no('ly_liq')
        return jsonify(liq_profile(a.get('symbol') or '', a.get('exchange'),
                                   a.get('bars'), a.get('res'), step=a.get('step'),
                                   user=getattr(u, 'id', None) if u else
                                   (request.remote_addr or None)))

    @app.route('/api/me/liq-calc', methods=['POST'])
    def api_info_liq_calc():
        """💧 Розрахунок профілю з сирих даних, які браузер узяв у біржі сам."""
        u = _me()
        if not _perms(u).get('ly_liq'):
            return _no('ly_liq')
        return jsonify(liq_from_client(request.get_json(silent=True) or {},
                                       user=getattr(u, 'id', None) if u else
                                       (request.remote_addr or None)))

    def _book():
        return 'real' if request.args.get('book') == 'real' else 'paper'

    def _paper_tm():
        """→ (TM, 'bot'|'own', відповідь-відмова|None). `?own=1` — ВЛАСНА
        тестова книга користувача (його особистий TM, 15.12)."""
        u = _me()
        own = request.args.get('own') in ('1', 'true')
        if _book() == 'real':
            # 🏦 22.12: РЕАЛЬНА книга. Користувач — ЛИШЕ свій TM (свої ключі);
            # ключі бота й дані бота йому недоступні.
            src = real_source(_perms(u), bool(getattr(u, 'is_admin', False)))
            if not src:
                return None, None, _no('term_real')
            if src == 'own':
                try:
                    from detection import user_tm
                    tm = user_tm.get(u.id) or user_tm.ensure(u.id, u.email)
                except Exception:
                    tm = None
                if tm is None or getattr(tm, 'bybit', None) is None:
                    return None, src, jsonify({'ok': False, 'need_keys': True,
                                               'reason': 'Підключіть свої ключі API Bybit в особистому кабінеті'})
                return tm, src, None
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
            if not tm:
                return None, src, jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
            return tm, src, None
        src = paper_source(_perms(u), bool(getattr(u, 'is_admin', False)), own)
        if src is None:
            return None, None, _no('term_paper' if own else 'sec_paper')
        if src == 'own':
            try:
                from detection import user_tm
                tm = user_tm.ensure(u.id, u.email)
            except Exception:
                tm = None
            if tm is None:
                return None, src, jsonify({'ok': False, 'reason': 'Ваш тестовий рахунок ще не створено'})
            return tm, src, None
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if not tm:
            return None, src, jsonify({'ok': False, 'reason': 'Trade Manager недоступний'})
        return tm, src, None

    @app.route('/api/info/paper')
    def api_info_paper():
        """🧪 Тестові угоди бота: віртуальний рахунок, статистика за період
        (?from&to — межі дня рахує сторінка за годинником ПК), відкриті й
        останні закриті paper-угоди. Лише читання."""
        tm, src, err = _paper_tm()
        if err is not None:
            return err
        bk = _book()
        d = dict(_paper_snapshot(tm, bk))
        d['source'] = src
        a = request.args
        # 28.12: «Останні закриті» — РІВНО той період, що картки P&L
        _src = d.pop('_closed_src', None)
        # 28.12 (друга правка): ПОВНА історія книги — та сама, з якої рахуються
        # картки (stats_for_period). Знімок стану несе лише останні 50, і види
        # угод / «Останні закриті» за довгий період розходились з картками.
        try:
            _full = tm.closed_all(shadow=(bk != 'real'))
            if _full is not None:
                _src = _full
        except Exception:
            pass
        _vw = real_closed_view if bk == 'real' else paper_closed_view
        if (a.get('from') or a.get('to')) and _src is not None:
            d['closed'] = [_vw(c) for c in closed_in_period(_src, a.get('from'), a.get('to'))]
            d['closed_parts'] = [c for c in (d.get('closed_parts') or [])
                                 if closed_in_period([c], a.get('from'), a.get('to'))]
        # 🏷 28.12: види угод періоду + фільтр «без цього виду» (?xcat=a,b)
        _xc = xcat_norm(a.get('xcat'))
        _per = (closed_in_period(_src, a.get('from'), a.get('to'), limit=10 ** 6)
                if (a.get('from') or a.get('to')) else list(_src or []))
        _wl = set(universe()) or None
        d['cats'] = trade_cats(_per, d.get('positions') or (), d.get('closed_parts') or (), _wl)
        _known = {c['key'] for c in d['cats']}
        _xc = {x for x in _xc if x in _known}
        d['xcat'] = sorted(_xc)
        _keep = cat_keep(_xc, _wl) if _xc else None
        if _keep is not None:
            if _src is not None:
                d['closed'] = [_vw(c) for c in closed_in_period(
                    [c for c in _src if _keep(c)], a.get('from'), a.get('to'))]
            d['closed_parts'] = [c for c in (d.get('closed_parts') or []) if _keep(c)]
            # відкриті угоди фільтр НЕ чіпає (вимога 28.12) — він лише про підсумки
        if bk == 'real':
            # 🏦 Панель P&L реальної книги — ФАКТ Bybit (той самий
            # exchange_stats_for_period, що панель бота) + звірка з ботом.
            try:
                ex = tm.exchange_stats_for_period(a.get('from') or None, a.get('to') or None)
            except (TypeError, ValueError) as e:
                return jsonify({'ok': False, 'reason': f'некоректний період: {e}'})
            except Exception as e:
                ex = {'ok': False, 'reason': str(e)[:200]}
            if _keep is not None:
                # факт Bybit не знає видів угод → розрахунок бота по обраних видах
                d['stats'] = tm.stats_for_period(a.get('from') or None, a.get('to') or None,
                                                 shadow=False, keep=_keep)
                ex = dict(ex or {}, ok=False,
                          reason='фільтр видів угод — розрахунок бота (факт Bybit видів не знає)')
            elif ex.get('ok') and isinstance(ex.get('stats'), dict):
                d['stats'] = ex['stats']
            else:
                try:
                    d['stats'] = (tm.stats_for_period(a.get('from'), a.get('to'), shadow=False)
                                  if (a.get('from') or a.get('to')) else (d.get('stats_all') or {}))
                except (TypeError, ValueError) as e:
                    return jsonify({'ok': False, 'reason': f'некоректний період: {e}'})
            d['recon'] = {'ok': bool(ex.get('ok')), 'stale': bool(ex.get('stale')),
                          'reason': ex.get('reason') or '', 'delta_usd': ex.get('delta_usd'),
                          'bot_n': (ex.get('bot') or {}).get('total_closed'),
                          'bot_usd': (ex.get('bot') or {}).get('total_pnl_usd')}
            d.pop('stats_all', None)
            r = jsonify({'ok': True, 'ts': time.time(), **d})
            r.headers['Cache-Control'] = 'no-store'
            return r
        if a.get('from') or a.get('to') or _keep is not None:
            try:
                d['stats'] = tm.stats_for_period(a.get('from') or None, a.get('to') or None,
                                                 shadow=True, keep=_keep)
            except (TypeError, ValueError) as e:
                return jsonify({'ok': False, 'reason': f'некоректний період: {e}'})
        else:
            d['stats'] = d.get('stats_all') or {}
        d.pop('stats_all', None)
        r = jsonify({'ok': True, 'ts': time.time(), **d})
        r.headers['Cache-Control'] = 'no-store'
        return r

    register_shared_routes(app, _me, _perms, _no)

    def _trade_books(u):
        """📌 30.12: книги, угоди яких користувач має право бачити на графіку.
        Адміністратор — книги бота; користувач — свої TM (тестовий / реальний),
        або перегляд тестової книги бота з правом «P&L тестових угод бота»."""
        p = _perms(u)
        adm = bool(getattr(u, 'is_admin', False))
        out = []
        bot = None
        try:
            from detection.trade_manager import get_trade_manager
            bot = get_trade_manager()
        except Exception:
            bot = None
        own = None
        if not adm:
            try:
                from detection import user_tm
                own = user_tm.get(u.id)
            except Exception:
                own = None
        if adm:
            if bot is not None and p.get('sec_paper', True):
                out.append(('paper', bot))
            if bot is not None:
                out.append(('real', bot))
            return out
        if p.get('term_paper') and own is not None:
            out.append(('paper', own))
        elif p.get('sec_paper') and bot is not None:
            out.append(('paper', bot))
        if real_source(p, False) == 'own' and own is not None and getattr(own, 'bybit', None) is not None:
            out.append(('real', own))
        return out

    @app.route('/api/info/trade-map')
    def api_info_trade_map():
        """📌 30.12: угоди монети (відкриті + закриті) для графіка: об'єкт
        LONG / SHORT з рівнями відкриття, період угоди. Лише читання."""
        u = _me()
        if u is None:
            return jsonify({'ok': False, 'error': 'auth'}), 401
        sym = str(request.args.get('symbol') or '').upper().strip()
        if not sym or len(sym) > 30:
            return jsonify({'ok': False, 'error': 'symbol'})
        rows = []
        for book, tm in _trade_books(u):
            try:
                with tm._lock:
                    src = tm._positions if book == 'real' else tm._shadow_positions
                    pos = [dict(v, symbol=v.get('symbol') or k) for k, v in src.items()
                           if str(k).upper() == sym]
                cl = tm.closed_all(shadow=(book != 'real'))
                px = None
                if pos:
                    try:
                        px = tm._get_current_price(sym, cache_only=True)
                    except TypeError:
                        px = None
                    except Exception:
                        px = None
                mg = trade_manageable(_perms(u), bool(getattr(u, 'is_admin', False)), book, tm)
                for r0 in trade_map_rows(cl, pos, sym, book, {sym: px}):
                    if r0.get('open'):
                        r0['manage'] = mg
                    rows.append(r0)
            except Exception:
                continue
        r = jsonify({'ok': True, 'symbol': sym, 'trades': rows, 'ts': time.time()})
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/vsv-analysis')
    def api_info_vsv_analysis():
        """🧠 Аналіз монети VSV SIGNALS (лише читання; права — як у сигналів)."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        d = vsv_analysis_get(request.args.get('symbol'))
        r = jsonify({'ok': bool(d), **(d or {'error': 'not_in_table'})})
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/paper/days')
    def api_info_paper_days():
        """📅 Дні з закритими paper-угодами — для календаря."""
        tm, _src, err = _paper_tm()
        if err is not None:
            return err
        r = jsonify({'ok': True, 'items': tm.trade_days(shadow=_book() != 'real')})
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/me/watchlist', methods=['GET', 'POST'])
    def api_me_watchlist():
        from web.auth import _load_prefs, _update_user
        u = _me()
        if u is None:
            return jsonify({'ok': False, 'error': 'auth_required'}), 401
        sc = _scanner()
        uni = universe(sc)
        prefs = _load_prefs(u)
        cur = user_info(prefs, uni, defaults(sc) if sc else None)
        err = ''
        pm = _perms(u)
        if request.method == 'POST':
            body = dict(request.get_json(silent=True) or {})
            # 🛡 підписка без права не вмикається (і не зберігається)
            for k, pk in (('sbr', 'ntf_sbr'), ('anom', 'ntf_anom'), ('vsv_setup', 'sec_signals'), ('qm_tg', 'sec_signals'),
                          ('fund_show', 'sec_signals'), ('fund_hide', 'sec_signals'),
                          ('fund_min', 'sec_signals'), ('fund_thr', 'sec_signals'),
                          ('fund_thr_on', 'sec_signals')):
                if k in body and not pm.get(pk):
                    body.pop(k)
                    err = err or 'Адміністратор не надав доступ до цих сповіщень'
            cur, err2 = apply_change(cur, body, uni)
            err = err2 or err
            prefs['info'] = cur
            _update_user(u.id, prefs=json.dumps(prefs)[:20000])
            if 'remove' in body or 'set' in body:
                # ✏️ 01.12: монета пішла з WATCHLIST → її малюнки теж
                try:
                    from web import user_drawings
                    user_drawings.sync_watchlist(u.id, list(cur.get('wl') or []) + list(cur.get('swl') or []))
                except Exception:
                    pass
            sbr_subs_invalidate()
            anom_subs_invalidate()
            vsv_setup_subs_invalidate()
            qm_tg_subs_invalidate()
        cur = dict(cur, fund_show=fund_show_of(prefs.get('info'), bool(getattr(u, 'is_admin', False))))
        return jsonify({'ok': not err, 'error': err, 'max': IWL_MAX, 'universe_n': len(uni),
                        'tg_linked': bool(getattr(u, 'telegram_chat_id', None)),
                        'sbr_tfs': list(SBR_SUB_TFS), **cur,
                        'perms': pm, 'is_admin': bool(getattr(u, 'is_admin', False))})

    @app.route('/api/me/drawings', methods=['GET', 'POST'])
    def api_me_drawings():
        """✏️ 01.12: малюнки графіка — свої в кожного користувача, лише монети WATCHLIST."""
        from web.auth import _load_prefs
        from web import user_drawings
        u = _me()
        if u is None:
            return jsonify({'ok': False, 'error': 'auth_required'}), 401
        if not _perms(u).get('sec_terminal'):
            return jsonify({'ok': False, 'error': 'no_perm'}), 403
        _ui = user_info(_load_prefs(u), [])
        wl = list(_ui.get('wl') or []) + list(_ui.get('swl') or [])   # 📈 21.12: і акції
        if request.method == 'POST':
            body = request.get_json(silent=True) or {}
            ok, err, store = user_drawings.set_coin(u.id, body.get('symbol'), body.get('items'), wl)
            return jsonify({'ok': ok, 'error': err, 'draw': store})
        return jsonify({'ok': True, 'draw': user_drawings.prune(user_drawings.load(u.id), wl)})

    @app.route('/api/i18n/<lang>', methods=['GET', 'POST'])
    def api_i18n_dictionary(lang):
        """Versioned dictionaries in BotSetting; local JSON is only a fallback."""
        from web.i18n import SUPPORTED_LANGUAGES, normalize_language
        from web.i18n_store import get_dictionary, save_dictionary
        code = normalize_language(lang, default='')
        if code not in SUPPORTED_LANGUAGES:
            return jsonify({'ok': False, 'error': 'unsupported_language'}), 404
        if request.method == 'GET':
            response = jsonify(get_dictionary(code))
            response.headers['Cache-Control'] = 'public, max-age=300'
            return response
        from flask import g
        from web.auth import admin_access_ok
        u = _me()
        if not admin_access_ok(u, getattr(g, '_via_token', False)):
            return jsonify({'ok': False, 'error': 'forbidden'}), 403
        body = request.get_json(silent=True) or {}
        strings = body.get('strings', body.get('dictionary'))
        try:
            return jsonify(save_dictionary(code, strings))
        except (TypeError, ValueError) as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc)[:200]}), 500

    @app.route('/api/me/language', methods=['GET', 'POST'])
    def api_me_language():
        """The saved profile choice is authoritative on every new site load."""
        from web.i18n import SUPPORTED_LANGUAGES, language_from_prefs, normalize_language
        from web.auth import _load_prefs, set_user_pref
        u = _me()
        if u is None:
            return jsonify({'ok': False, 'error': 'auth_required'}), 401
        _pr = _load_prefs(u) or {}
        current = language_from_prefs(_pr)
        explicit = bool(normalize_language(_pr.get('language'), default='')
                        in SUPPORTED_LANGUAGES)
        if request.method == 'POST':
            body = request.get_json(silent=True) or {}
            code = normalize_language(body.get('language'), default='')
            if code not in SUPPORTED_LANGUAGES:
                return jsonify({'ok': False, 'error': 'unsupported_language'}), 400
            set_user_pref(u.id, 'language', code)
            current = code
            explicit = True
        # set=False → мову в профілі ще не обирали (віддано дефолт): сайт
        # мусить надіслати свою, а не перейти на дефолтну.
        return jsonify({'ok': True, 'language': current, 'set': explicit,
                        'source': 'profile',
                        'supported': list(SUPPORTED_LANGUAGES)})


# ═══ 👥 23.12: БАГАТОКОРИСТУВАЦЬКИЙ РЕЖИМ — «ОДИН РОЗРАХУНОК НА ВСІХ» ═══════
# Кожен спільний знімок має кеш, але без замка кілька користувачів, що
# прийшли в мить, коли кеш протух, рахували ТЕ САМЕ одночасно (сотні
# користувачів → сотні однакових розрахунків). Тепер на кожен ключ — замок:
# перший рахує і кладе в кеш, решта чекають і беруть готове. Сам розрахунок
# не змінено — обгортки кличуть ті самі функції з тими самими аргументами.
FLIGHT_WAIT = 20.0            # не чекаємо довше — рахуємо самі (без зависання)
_flight = {}
_flight_lock = threading.Lock()


# 🗄 23.12 (етап 2): маршрути, які віддають СПІЛЬНІ знімки (без особистої книги).
# ОДИН код на бот і на окремий веб-сервер (web/web_front.py): бот рахує
# (`_once` → розрахунок), веб-сервер у FRONT_MODE читає готовий знімок із Redis
# (`_once` → SnapMiss, коли знімка немає або він застарів → запит іде боту).
# Перевірка прав і обробка відповіді (strip_coin, ohlc_since, fund_filter) —
# та сама в обох процесах.
SHARED_PATHS = ('/api/info/coin', '/api/info/recommended', '/api/info/banners',
                '/api/info/qm', '/api/info/rdy',
                '/api/info/pump', '/api/info/funding', '/api/info/qm-map',
                '/api/info/decision')


def register_shared_routes(app, _me, _perms, _no):
    from flask import jsonify, request

    @app.route('/api/info/coin')
    def api_info_coin():
        from web.auth import _perms_mod
        user_perms = _perms_mod()
        pm = _perms()
        if not pm.get('sec_terminal'):
            return _no('sec_terminal')
        a = request.args
        p = coin_payload(a.get('symbol') or '', tf=a.get('tf'), ob_tf=a.get('ob_tf'),
                         vob_tf=a.get('vob_tf'), poc_days=a.get('poc_days'),
                         poc_tf=a.get('poc_tf'), hl_tf=a.get('hl_tf'), sbr_tf=a.get('sbr_tf'),
                         shl_tfv=a.get('shl_tf'),
                         poc=(None if a.get('poc') is None
                              else str(a.get('poc')) in ('1', 'true')),
                         sbr=(None if a.get('sbr') is None
                              else str(a.get('sbr')) in ('1', 'true')),
                         anom=str(a.get('anom') or '') in ('1', 'true') and bool(pm.get('ly_anom')),
                         vol=str(a.get('vol') or '') in ('1', 'true') and bool(pm.get('ly_vol')))
        # 🛡 заборонені шари не віддаємо (кеш спільний — ріжемо копію); набір прав
        # входить у сигнатуру, щоб зміна прав одразу перемалювала графік
        p = user_perms.strip_coin(p, pm)
        if p.get('sig'):
            p = dict(p, sig=p['sig'] + '|' + user_perms.sig(pm))
        if p.get('ok') and a.get('sig') and a.get('sig') == p.get('sig'):
            return jsonify({'ok': True, 'same': True, 'sig': p['sig']})
        return jsonify(ohlc_since(p, a.get('since')))

    @app.route('/api/info/recommended')
    def api_info_recommended():
        """🤖 «Рекомендовані ботом» — лише читання памʼяті бота."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(recommended_payload())
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/banners')
    def api_info_banners():
        """22.12: лише банери (легко) — сторінка малює їх, не чекаючи сигналів."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(banners_payload())
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/qm')
    def api_info_qm():
        """🔱 Quasimodo — монети «біля входу» (лише читання; права — як у сигналів)."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(qm_payload())
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/rdy')
    def api_info_rdy():
        """🧩 VSV-Готовність — монети, що готуються до руху (лише читання; права — як у сигналів)."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(rdy_payload())
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/pump')
    def api_info_pump():
        """🎢 Фаза імпульсу — етапи пампу монет (лише читання; права — як у сигналів)."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(pump_payload())
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/funding')
    def api_info_funding():
        """💰 23.12: дубль таблиці «Funding — моніторинг» для головної інфосайту.
        Лише ЧИТАННЯ памʼяті рушія; монети, сховані користувачем, — без них."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        from web.auth import _load_prefs
        u = _me()
        _inf = (_load_prefs(u) if u else {}).get('info') or {}
        hide = fund_hide_norm(_inf.get('fund_hide'))
        thr = fund_thr_norm(_inf.get('fund_thr', FUND_THR_DFL))
        thr_on = bool(_inf.get('fund_thr_on', True))
        d = dict(fund_payload())
        rows = fund_filter(d.get('rows'), hide)
        d['rows'] = fund_thr_filter(rows, thr, thr_on)
        d['hidden'] = hide
        d['fund_thr'], d['fund_thr_on'] = thr, thr_on
        d['below_min'] = len(rows) - len(d['rows'])
        r = jsonify(d)
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/fund-map')
    def api_info_fund_map():
        """🗺 24.12: карта Funding-моніторингу монети для графіка — крива фандінгу,
        етапи з часом, вхід / тінь. Лише читання памʼяті рушія."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        try:
            from detection.funding_watch import get_funding_watch
            eng = get_funding_watch()
            m = eng.fund_map(request.args.get('symbol')) if eng else None
        except Exception:
            m = None
        r = jsonify({'ok': bool(m), 'map': m})
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/qm-map')
    def api_info_qm_map():
        """🔱 Карта QM монети для графіка (13.12): патерни рушія + угоди (адмін)."""
        if not _perms().get('sec_signals'):
            return _no('sec_signals')
        r = jsonify(qm_map_payload(request.args.get('symbol'), with_trades=bool(_perms().get('sec_paper')),
                                    hist=str(request.args.get('hist') or '') in ('1', 'true')))
        r.headers['Cache-Control'] = 'no-store'
        return r

    @app.route('/api/info/decision')
    def api_info_decision():
        """🧠 Вердикт Decision по монеті — у шапку графіка (13.12, кеш 30с)."""
        if not _perms().get('sec_terminal'):
            return _no('sec_terminal')
        r = jsonify(decision_payload(request.args.get('symbol')))
        r.headers['Cache-Control'] = 'no-store'
        return r


FRONT_MODE = False             # 🗄 етап 2: True лише в окремому веб-сервері (web_front)


class SnapMiss(Exception):
    """Веб-сервер: свіжого знімка в Redis немає → запит обробить бот."""


# 🔥 23.12 (етап 2.6): ФОНОВЕ ОНОВЛЕННЯ ЗНІМКІВ. Бот сам перераховує спільні дані,
# які хтось переглядав за останні WARM_IDLE с (графік відкритої монети, таблиці
# сигналів), раз на WARM_EVERY с — ТІЄЮ САМОЮ функцією й тими самими аргументами,
# що й запит. Тож веб-сервер майже завжди віддає знімок сам, а бот рахує кожен
# знімок один раз на всіх. Алгоритми не змінюються.
# WARM_EVERY ≥ кеш бота цього виду (інакше виклик повернув би той самий об'єкт) і
# ≈ частота опитування сторінки (частіше рахувати немає сенсу).
WARM_EVERY = {'rec': 5.0, 'ban': 5.0, 'qm': 5.0, 'rdy': 5.0, 'pump': 5.0, 'fund': 5.0,
              'dec': 30.0, 'coin': 4.0, 'qmmap': 5.0}
WARM_SLACK = 2.0               # запас на сам перерахунок і запис у Redis
WARM_IDLE = 60.0               # ніхто не дивиться довше → перестаємо оновлювати
WARM_MAX = 300                 # стеля ключів, що оновлюються
WARM_TICK = 0.5
WARM_RETRY = 1.0               # перерахунок не дав нового знімка → не частіше
WARM_TOUCH_EVERY = 10.0        # веб-сервер: позначка перегляду ключа ≤ раз на N с
WARM_WORKERS = 2
# 28.12: ключі, які бот тримає свіжими ЗАВЖДИ, навіть коли ніхто не дивиться —
# перший відвідувач (і перший після рестарту) одразу бере готовий знімок.
# Лише дешеві: банери = читання пам'яті рушіїв (spring_banners + mm4_view).
WARM_PINNED = ('ban',)
_warm = {}                     # key → {'fn', 'seen', 'busy', 'try'}
_warm_lock = threading.Lock()
_warm_stats = {'refreshed': 0, 'errors': 0, 'dropped': 0, 'last_err': ''}
_warm_thread = None
_snap_pub_t = {}               # key → час останньої публікації знімка
_touch_t = {}                  # веб-сервер: key → час останньої позначки перегляду


def _snap_max_age(kind):
    """Свіжість знімка для веб-сервера: кеш бота цього виду, а коли знімок тримає
    свіжим фонове оновлення — його період + запас на перерахунок і запис."""
    ttl = {'rec': REC_TTL, 'ban': BAN_TTL, 'qm': QM_TTL, 'rdy': RDY_TTL, 'pump': PUMP_TTL,
           'fund': FUND_TTL, 'dec': DEC_TTL, 'coin': COIN_TTL,
           'qmmap': QM_MAP_TTL}.get(kind)
    if ttl is None:
        return None
    return max(ttl, WARM_EVERY.get(kind, 0.0)) + WARM_SLACK


def _warm_touch(key, now=None):
    """Веб-сервер віддав знімок сам → позначка «переглядають» (≤ раз на N с)."""
    now = time.time() if now is None else now
    if now - _touch_t.get(key, 0.0) < WARM_TOUCH_EVERY:
        return False
    if len(_touch_t) > 5000:
        _touch_t.clear()
    _touch_t[key] = now
    try:
        ss = _snapshot_store()
        return bool(ss and ss.warm_touch(key, now))
    except Exception:
        return False


def _snap_take(key):
    kind = key[0] if isinstance(key, tuple) and key else None
    age = _snap_max_age(kind)
    ss = _snapshot_store() if age else None
    if not ss:
        raise SnapMiss(str(kind))
    got = ss.get(key, max_age=age)
    if got is None or got[1] is None:
        raise SnapMiss(str(kind))
    # 22.12: знімок «рахується» старший за кілька секунд — питаємо бота: частина
    # могла вже порахуватись, а фонове оновлення знімка йде раз на 4 с
    if kind == 'coin' and coin_waiting(got[1]) and \
            time.time() - float(got[0] or 0) > COIN_WAIT_SNAP_AGE:
        raise SnapMiss('coin-wait')
    _warm_touch(key)
    return got[1]


def _warm_note(key, fn, now=None):
    """Бот обробив запит спільного ключа → тримаємо його знімок свіжим."""
    kind = key[0] if isinstance(key, tuple) and key else None
    if kind not in WARM_EVERY:
        return
    now = time.time() if now is None else now
    with _warm_lock:
        w = _warm.get(key)
        if w is None:
            if len(_warm) >= WARM_MAX:
                old = min(_warm, key=lambda k: _warm[k]['seen'])
                _warm.pop(old, None)
                _warm_stats['dropped'] += 1
            _warm[key] = {'fn': fn, 'seen': now, 'busy': False, 'try': now}
        else:
            w['fn'] = fn
            w['seen'] = max(w['seen'], now)


def warm_plan(warm, pub_t, now):
    """ЧИСТА: (що прибрати, що перерахувати) для фонового оновлення."""
    drop, due = [], []
    for key, w in warm.items():
        kind = key[0] if isinstance(key, tuple) and key else None
        if now - w['seen'] > WARM_IDLE and not w.get('pin'):
            drop.append(key)
            continue
        if w.get('busy') or now - w.get('try', 0.0) < WARM_RETRY:
            continue
        if now - pub_t.get(key, 0.0) >= WARM_EVERY.get(kind, 1e9):
            due.append(key)
    return drop, due


def _warm_seen_from_front(now):
    """Перегляди, які веб-сервер обслужив сам (бот їх не бачив) → продовжити."""
    ss = _snapshot_store()
    if ss is None or not ss.configured():
        return
    got = ss.warm_recent(now - WARM_IDLE)
    if not got:
        return
    with _warm_lock:
        for key, w in _warm.items():
            t = got.get(ss.key_str(key))
            if t and t > w['seen']:
                w['seen'] = t


def _warm_run(key):
    with _warm_lock:
        w = _warm.get(key)
        fn = w['fn'] if w else None
    try:
        if fn is not None:
            _once_run(key, fn)
            _warm_stats['refreshed'] += 1
    except Exception as e:
        _warm_stats['errors'] += 1
        _warm_stats['last_err'] = f'{type(e).__name__}: {e}'[:200]
    finally:
        with _warm_lock:
            w = _warm.get(key)
            if w:
                w['busy'] = False
                w['try'] = time.time()


def _warm_loop():
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=WARM_WORKERS, thread_name_prefix='snap-warm-job')
    last_front = 0.0
    while True:
        try:
            now = time.time()
            if now - last_front >= 1.0:
                last_front = now
                _warm_seen_from_front(now)
            with _warm_lock:
                drop, due = warm_plan(_warm, _snap_pub_t, now)
                for k in drop:
                    _warm.pop(k, None)
                for k in due:
                    _warm[k]['busy'] = True
            for k in due:
                pool.submit(_warm_run, k)
        except Exception as e:
            _warm_stats['errors'] += 1
            _warm_stats['last_err'] = f'{type(e).__name__}: {e}'[:200]
        time.sleep(WARM_TICK)


def _warm_pin_seed(now=None):
    """28.12: закріплені ключі — у плані фонового оновлення з самого старту."""
    now = time.time() if now is None else now
    fns = {'ban': lambda: _banners_payload_build(None)}
    with _warm_lock:
        for kind in WARM_PINNED:
            fn = fns.get(kind)
            if fn is None:
                continue
            key = (kind,)
            w = _warm.get(key)
            if w is None:
                _warm[key] = {'fn': fn, 'seen': now, 'busy': False, 'try': 0.0, 'pin': True}
            else:
                w['pin'] = True


def warm_start():
    """Запуск фонового оновлення (лише бот і лише з налаштованим Redis)."""
    global _warm_thread
    if FRONT_MODE or (_warm_thread is not None and _warm_thread.is_alive()):
        return False
    ss = _snapshot_store()
    if ss is None or not ss.configured():
        return False
    _warm_pin_seed()
    _warm_thread = threading.Thread(target=_warm_loop, name='snap-warm', daemon=True)
    _warm_thread.start()
    return True


def warm_status():
    with _warm_lock:
        n = len(_warm)
    return {'keys': n, 'running': bool(_warm_thread and _warm_thread.is_alive()), **_warm_stats}


def _once(key, fn):
    """Single-flight: одночасні виклики з тим самим ключем → один розрахунок."""
    if FRONT_MODE:
        return _snap_take(key)      # веб-сервер НІЧОГО не рахує сам
    res = _once_run(key, fn)
    _warm_note(key, fn)
    return res


def _once_run(key, fn):
    with _flight_lock:
        lk = _flight.get(key)
        if lk is None:
            if len(_flight) > 5000:
                _flight.clear()
            lk = _flight[key] = threading.Lock()
    got = lk.acquire(timeout=FLIGHT_WAIT)
    try:
        res = fn()
    finally:
        if got:
            lk.release()
    _snap_publish(key, res)
    return res


# 🗄 23.12 (етап 1): готові СПІЛЬНІ відповіді → Redis для окремого веб-сервера.
# Ключ знімка = ключ single-flight; особисті дані ('paper' — книга конкретного
# TM) НЕ публікуємо. Пишемо лише НОВИЙ об'єкт (кеш повертає той самий об'єкт,
# тож повторні запити Redis не навантажують). Термін у Redis — лише межа
# прибирання; свіжість читач перевіряє за часом знімка.
SNAP_TTL = {'rec': 60, 'ban': 60, 'qm': 60, 'rdy': 60, 'pump': 60, 'fund': 60,
            'dec': 120, 'coin': 60, 'qmmap': 60}
_snap_last = {}
_snap_mod = None


def _snapshot_store():
    global _snap_mod
    if _snap_mod is None:
        m = sys.modules.get('storage.snapshot_store')
        if m is None:
            try:
                import importlib.util as _iu
                _p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'storage', 'snapshot_store.py')
                _sp = _iu.spec_from_file_location('storage.snapshot_store', _p)
                m = _iu.module_from_spec(_sp)
                _sp.loader.exec_module(m)
                sys.modules['storage.snapshot_store'] = m
            except Exception:
                m = False
        _snap_mod = m
    return _snap_mod or None


def _snap_publish(key, res):
    try:
        kind = key[0] if isinstance(key, tuple) and key else None
        ttl = SNAP_TTL.get(kind)
        if ttl is None or res is None:
            return
        ss = _snapshot_store()
        if ss is None or not ss.configured():
            return
        if _snap_last.get(key) is res:
            return
        if len(_snap_last) > 5000:
            _snap_last.clear()
        _snap_last[key] = res
        _snap_pub_t[key] = time.time()
        ss.put(key, res, ttl=ttl)
    except Exception:
        pass


def recommended_payload(now=None):
    return _once(('rec',), lambda: _recommended_payload_build(now))


def banners_payload(now=None):
    return _once(('ban',), lambda: _banners_payload_build(now))


def qm_payload(now=None):
    return _once(('qm',), lambda: _qm_payload_build(now))


def rdy_payload(now=None):
    return _once(('rdy',), lambda: _rdy_payload_build(now))


def pump_payload(now=None):
    return _once(('pump',), lambda: _pump_payload_build(now))


def fund_payload(now=None):
    return _once(('fund',), lambda: _fund_payload_build(now))


def decision_payload(sym, now=None):
    return _once(('dec', str(sym or '').upper().strip()), lambda: _decision_payload_build(sym, now))


def coin_payload(sym, sc=None, tf=None, ob_tf=None, vob_tf=None, poc_days=None, poc_tf=None,
                 hl_tf=None, vol=False, sbr_tf=None, shl_tfv=None, anom=False,
                 poc=None, sbr=None):
    key = ('coin', str(sym or '').upper().strip(), tf, ob_tf, vob_tf, poc_days, poc_tf, hl_tf,
           bool(vol), sbr_tf, shl_tfv, bool(anom), poc, sbr)
    return _once(key, lambda: _coin_payload_build(sym, sc=sc, tf=tf, ob_tf=ob_tf, vob_tf=vob_tf,
                                                  poc_days=poc_days, poc_tf=poc_tf, hl_tf=hl_tf,
                                                  vol=vol, sbr_tf=sbr_tf, shl_tfv=shl_tfv,
                                                  anom=anom, poc=poc, sbr=sbr))


def _paper_snapshot(tm, book='paper'):
    return _once(('paper', id(tm), book), lambda: _paper_snapshot_build(tm, book))


def qm_map_payload(sym, with_trades=False, now=None, hist=False):
    """Карта QM монети — спільний кеш QM_MAP_TTL на (монета, з угодами, історія)."""
    ck = (str(sym or '').upper().strip(), bool(with_trades), bool(hist))

    def _run():
        t = time.time() if now is None else now   # фонове оновлення — свіжий час
        hit = _qm_map_cache.get(ck)
        if hit and t - hit[0] < QM_MAP_TTL:
            return hit[1]
        d = _qm_map_payload_build(sym, with_trades=with_trades, now=now, hist=hist)
        if len(_qm_map_cache) > 500:
            _qm_map_cache.clear()
        _qm_map_cache[ck] = (t, d)
        return d
    return _once(('qmmap',) + ck, _run)
