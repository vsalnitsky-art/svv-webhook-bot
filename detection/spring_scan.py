"""🔭 «Пружина — скан біржі» (вимога 08.11).

Дослівно: «Організуй повністю ідентичний блок і алгоритм як "Пружина" тільки
працюватимемо не із WATCHLIST, а повністю в ручному режимі скануватимемо
повністю біржу (на вибір Bybit або Binance) на виявлення саме вже заряджених
на даний момент монети… відбиратимемо по об'єму за 24 години (за
замовчуванням 50М). І в таблицю додаємо лише заряджені на момент сканування
монети.» + «Організуй красиву візуалізацію процесу сканування.»

Принципи:
- Розрахунок — ТОЙ САМИЙ `spring_coil.analyze` і той самий `shape_row`, що й
  панелі 🌀 Пружина / 💰 Funding — Пружина (одна метрика — одне джерело).
- Лише РУЧНИЙ запуск. Монети = USDT-перпетуали обраної біржі з обігом за
  24 год ≥ порогу (без стейблів/обгорток). ЗАКРИТІ 1h-бари (живий бар
  відкидається), ОДИН запит на монету, паралельно.
- У таблицю потрапляють ЛИШЕ монети зі станом `charged` на момент скану.
- Через спільну `scan_queue` — за раз працює лише один скан біржі.
- Прогрес (етап, N/M, поточна монета, знайдені) живе в памʼяті й віддається
  сторінці — це і є візуалізація процесу.
- Результат персиститься (`DB_KEY`) і переживає рестарт.
- ЛИШЕ ПОКАЗ: нічого не відкриває. Telegram — лише попередження «монету
  взято в роботу» (кнопки 1H/4H у рядку + збіг сигналу SBR з напрямком).

Доповнення 09.11: фільтр заряду `min_charge` (деф. 80) · автоскан
(`auto_on`, раз на `auto_min`=30 хв) — повторний скан ДОПОВНЮЄ таблицю ·
перерахунок заряду ЛИШЕ монет таблиці на кожному закритому 1h-барі: статус
уже не «🌀 заряджена» → монета вибуває · 1H/4H → TG при сигналі SBR.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

EXCHANGES = ('bybit', 'binance')
DEFAULT_EXCHANGE = 'binance'
DEFAULT_MIN_VOL = 50_000_000.0
MIN_VOL_FLOOR = 1_000_000.0
LIMIT = 300                 # ≥ spring_coil.MIN_BARS (220) з запасом; 1 сторінка біржі
WORKERS = 8
MAX_SYMBOLS = 400           # стеля на випадок дуже низького порогу обігу
RECENT_N = 14               # стрічка «щойно перевірені»
DB_KEY = 'spring_scan_v1'
DB_SETTINGS = 'spring_scan_settings'
QUEUE_NAME = 'spring-scan'

PHASES = ('queued', 'tickers', 'bars', 'done')
DEFAULT_MIN_CHARGE = 60.0
DEFAULT_AUTO_MIN = 15
AUTO_MIN_RANGE = (5, 1440)
FAIL_RETRY_SEC = 300          # невдалий автоскан → повтор через 5 хв
RECALC_SETTLE_SEC = 8         # після закриття 1h-бару даємо біржі кілька секунд
TICK_SEC = 5
QUEUE_RECALC = 'spring-scan-recalc'
SBR_TFS = ('1h', '4h')
REMOVED_KEEP = 20
SENT_CAP = 400
TG_CATEGORY = 'sbr'
SRC_FUNDING = 'funding'         # 💰 рядок прийшов із «Funding — Пружина»
FUNDING_EXCHANGE = 'bybit'     # 💰 Funding Rate Scanner веде монети Bybit
# 🏦 Відбір монет (вимога 07.12): за обігом 24h (як було) АБО за капіталізацією —
# той самий принцип, що WATCHLIST бота / Tickr «🎯 Як у Watchlist»
# (`tickr_core.WL_LIKE['mcap_universe']` = топ-150 CoinGecko).
SELECT_MODES = ('vol', 'mcap')
DEFAULT_SELECT = 'vol'
DEFAULT_MCAP_TOP = 150           # фіксовано: топ-150 = рівень WATCHLIST (рішення 07.12)
MCAP_TOP_RANGE = (20, 250)       # CoinGecko /coins/markets віддає ≤250 за запит


def _fs():
    try:
        from detection import funding_spring
        return funding_spring
    except Exception:
        import importlib.util
        import os
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'funding_spring.py')
        spec = importlib.util.spec_from_file_location('_ss_funding_spring', p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def _dirstat_note(sym, rec, src):
    """🧭 Журнал точності напрямку Пружини (09.12) — той самий екземпляр, що в сканера."""
    try:
        import sys
        m = sys.modules.get('detection.spring_dirstat')
        if m is None:
            import importlib.util
            import os
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spring_dirstat.py')
            spec = importlib.util.spec_from_file_location('detection.spring_dirstat', p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            m = sys.modules.setdefault('detection.spring_dirstat', m)
        m.note(sym, rec, src)
    except Exception:
        pass


def _spring_banner():
    """⚖ Модуль банера — ОДИН екземпляр на процес (стан таймера)."""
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
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spring_banner.py')
        spec = importlib.util.spec_from_file_location('detection.spring_banner', p)
        m = importlib.util.module_from_spec(spec)
        sys.modules['detection.spring_banner'] = m
        spec.loader.exec_module(m)
        return m


def _excluded() -> set:
    try:
        from detection.tickr_core import WL_LIKE_EXCLUDE
        return set(WL_LIKE_EXCLUDE)
    except Exception:
        return {'USDC', 'FDUSD', 'TUSD', 'DAI', 'USDE', 'BUSD', 'USD1', 'WBTC',
                'WETH', 'PAXG', 'XAUT'}


def norm_exchange(x) -> str:
    x = str(x or '').strip().lower()
    return x if x in EXCHANGES else DEFAULT_EXCHANGE


def norm_min_vol(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return DEFAULT_MIN_VOL
    if v != v or v <= 0:
        return DEFAULT_MIN_VOL
    return max(MIN_VOL_FLOOR, v)


def norm_select(x) -> str:
    x = str(x or '').strip().lower()
    return x if x in SELECT_MODES else DEFAULT_SELECT


def norm_mcap_top(x) -> int:
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return DEFAULT_MCAP_TOP
    if v <= 0:
        return DEFAULT_MCAP_TOP
    return max(MCAP_TOP_RANGE[0], min(MCAP_TOP_RANGE[1], v))


def _base_variants(base: str):
    try:
        from detection.tickr_core import wl_base_variants
        return wl_base_variants(base)
    except Exception:
        b = (base or '').upper().strip()
        out = [b] if b else []
        for pref in ('1000000', '100000', '10000', '1000', '1M', '1K'):
            if b.startswith(pref) and len(b) > len(pref):
                out.append(b[len(pref):])
                break
        return out


def norm_min_charge(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return DEFAULT_MIN_CHARGE
    if v != v:
        return DEFAULT_MIN_CHARGE
    return max(0.0, min(100.0, v))


def norm_auto_min(x) -> int:
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return DEFAULT_AUTO_MIN
    return max(AUTO_MIN_RANGE[0], min(AUTO_MIN_RANGE[1], v))


def norm_tfs(tfs) -> List[str]:
    """Кнопки 1H/4H рядка → впорядкований список (порожньо = вимкнено)."""
    out = [str(t).lower() for t in (tfs or []) if str(t).lower() in SBR_TFS]
    return [t for t in SBR_TFS if t in out]


def takes_in_work(rec: Optional[Dict], min_charge: float) -> bool:
    """ЧИСТА: монету ВЗЯТО в таблицю — 🌀 заряджена І заряд ≥ фільтра."""
    if not rec or rec.get('state') != 'charged':
        return False
    try:
        return float(rec.get('charge') or 0) >= float(min_charge)
    except (TypeError, ValueError):
        return False


def stays_in_table(rec: Optional[Dict]) -> bool:
    """ЧИСТА: монета ЛИШАЄТЬСЯ в таблиці, поки її статус «🌀 заряджена».
    Фільтр заряду діє лише на ВХІД (дослівна вимога: «якщо статус монети не
    "🌀 заряджена" … монету видаляємо»)."""
    return bool(rec) and rec.get('state') == 'charged'


def row_side(row: Optional[Dict]) -> Optional[str]:
    """Напрямок монети в таблиці: куди ймовірніше вистрілить (`dir`), інакше
    бік більшого натягу (`lean`). ⚖ — None."""
    if not row:
        return None
    d = row.get('dir') or row.get('lean')
    return d if d in ('LONG', 'SHORT') else None


def open_plan(row: Optional[Dict], side=None):
    """ЧИСТА: чи можна ✋ відкрити угоду по рядку таблиці скану →
    (ok, side, причина). Бік — обраний людиною, інакше напрямок рядка."""
    if not row:
        return False, None, 'монети немає в таблиці скану'
    sd = str(side or '').upper().strip() or row_side(row)
    if sd not in ('LONG', 'SHORT'):
        return False, None, 'немає напрямку (⚖) — оберіть LONG або SHORT'
    if row.get('bybit') is False:
        return False, sd, 'монети немає на Bybit — бот торгує там, угоду не відкрити'
    return True, sd, ''


def sbr_hits(row: Optional[Dict], tfs, items) -> List[tuple]:
    """ЧИСТА: сигнали SBR [(tf, sig)], що відповідають кнопкам рядка (1H/4H)
    і НАПРЯМКУ монети в таблиці."""
    side = row_side(row)
    tfs = norm_tfs(tfs)
    if not side or not tfs:
        return []
    return [(tf, sig) for tf, sig in (items or [])
            if tf in tfs and (sig or {}).get('side') == side]


def next_bar_due(now: float, bar_sec: int = 3600, settle: float = RECALC_SETTLE_SEC) -> int:
    """Час відкриття ОСТАННЬОГО закритого 1h-бару (із запасом settle)."""
    return int((now - settle) // bar_sec) * bar_sec - bar_sec


def tg_text(symbol: str, row: Dict, hits: List[tuple]) -> str:
    """Попередження в Telegram: монету з таблиці 🔭 взято в роботу."""
    side = hits[0][1]['side']
    emo = '🟢' if side == 'LONG' else '🔴'
    tfs = '+'.join(tf.upper() for tf, _ in hits)
    sig = hits[-1][1]
    try:
        from detection.sbr_signals import fmt_price
    except Exception:
        fmt_price = lambda v: f"{float(v):g}"
    ch = row.get('charge')
    return '\n'.join([
        f"🔭 <b>Пружина → в роботу</b> · {emo} <b>{side}</b>",
        f"<b>#{symbol}</b> · 🔔 SBR <code>{tfs}</code> · 🌀 заряд <b>{float(ch or 0):.0f}</b>",
        f"🎯 Trigger: <code>{fmt_price(sig.get('trigger'))}</code> · 🛑 SL: <code>{fmt_price(sig.get('sl'))}</code>",
    ])


def pick_symbols(tickers: Dict[str, Dict], min_vol: float, cap: int = MAX_SYMBOLS,
                 mcap_map: Optional[Dict[str, Dict]] = None):
    """ЧИСТА: тікери біржі → (список монет, обіг {S: $}, розклад відсіву).

    Беремо лише `<BASE>USDT` (перпетуал; поставочні контракти з датою —
    відсіюються), без стейблів/обгорток, з ціною > 0, і далі:
    • `mcap_map` не задано → обіг ≥ порогу, за обігом ↓ (як було);
    • `mcap_map` = {BASE: {rank, mcap}} (топ-N CoinGecko) → лише монети з
      цього топу (помножені контракти 1000PEPE шукаються як PEPE), за рангом ↑.
      Поріг обігу тут НЕ діє — відбір робить капіталізація (як у WATCHLIST).
    """
    excl = _excluded()
    total = 0
    not_usdt = stable = low = no_mcap = 0
    keep = []
    ranks: Dict[str, int] = {}
    by_mcap = bool(mcap_map)
    for sym, t in (tickers or {}).items():
        total += 1
        s = str(sym or '').upper()
        if not s.endswith('USDT') or not s[:-4].isalnum():
            not_usdt += 1
            continue
        base = s[:-4]
        if base in excl:
            stable += 1
            continue
        try:
            vol = float((t or {}).get('vol_usd') or 0)
            last = float((t or {}).get('last') or 0)
        except (TypeError, ValueError):
            vol, last = 0.0, 0.0
        if by_mcap:
            mc = None
            for v in _base_variants(base):
                mc = mcap_map.get(v)
                if mc:
                    break
            if last <= 0 or not mc:
                no_mcap += 1
                continue
            try:
                rk = int((mc or {}).get('rank') or 0) or 10_000
            except (TypeError, ValueError):
                rk = 10_000
            prev = ranks.get(s)
            ranks[s] = rk if prev is None else min(prev, rk)
            keep.append((s, vol))
            continue
        if last <= 0 or vol < min_vol:
            low += 1
            continue
        keep.append((s, vol))
    if by_mcap:
        keep.sort(key=lambda x: (ranks.get(x[0], 10_000), -x[1], x[0]))
    else:
        keep.sort(key=lambda x: (-x[1], x[0]))
    capped = max(0, len(keep) - cap)
    keep = keep[:cap]
    brk = {'total': total, 'not_usdt': not_usdt, 'stable': stable,
           'low_vol': low, 'capped': capped, 'kept': len(keep),
           'select': 'mcap' if by_mcap else 'vol'}
    if by_mcap:
        brk['no_mcap'] = no_mcap
        brk['ranks'] = {s: ranks[s] for s, _ in keep if s in ranks}
    return ([s for s, _ in keep], {s: v for s, v in keep}, brk)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _klines_bybit(sess, sym: str, limit: int = LIMIT) -> List[Dict]:
    r = sess.get('https://api.bybit.com/v5/market/kline',
                 params={'category': 'linear', 'symbol': sym, 'interval': '60',
                         'limit': limit}, timeout=12)
    r.raise_for_status()
    lst = ((r.json() or {}).get('result') or {}).get('list') or []
    out = [{'t': int(_f(x[0])), 'o': _f(x[1]), 'h': _f(x[2]), 'l': _f(x[3]),
            'p': _f(x[4]), 'v': _f(x[6]) if len(x) > 6 else _f(x[5])} for x in lst]
    out.reverse()
    return out


def _klines_binance(sess, sym: str, limit: int = LIMIT) -> List[Dict]:
    r = sess.get('https://fapi.binance.com/fapi/v1/klines',
                 params={'symbol': sym, 'interval': '1h', 'limit': limit}, timeout=12)
    r.raise_for_status()
    return [{'t': int(_f(x[0])), 'o': _f(x[1]), 'h': _f(x[2]), 'l': _f(x[3]),
             'p': _f(x[4]), 'v': _f(x[7])} for x in (r.json() or [])]


_KLINES = {'bybit': _klines_bybit, 'binance': _klines_binance}


def _default_tickers(exchange: str) -> Dict[str, Dict]:
    from detection import tickr_core
    return tickr_core._ACTIVITY[exchange](tickr_core.MARKET_SWAP)


def _default_mcap(n: int) -> Dict[str, Dict]:
    """Топ-N за капіталізацією (CoinGecko) — ТА САМА функція, що Tickr
    «🎯 Як у Watchlist» (кеш 1 год, невдача → останній знімок або {})."""
    from detection import tickr_core
    return tickr_core.top_mcap_map(n)


def _default_watchlist() -> List[str]:
    """WATCHLIST бота — ті самі монети, що в 🌀 Пружині (сканер того самого
    процесу; не піднятий → порожньо, нічого не виключаємо)."""
    import sys
    m = sys.modules.get('detection.smc_scanner')
    sc = m.get_smc_scanner() if m is not None and hasattr(m, 'get_smc_scanner') else None
    try:
        return list(sc.get_watchlist() or []) if sc is not None else []
    except Exception:
        return []


def split_bybit(syms: List[str], bybit: Optional[set], show: bool):
    """ЧИСТА: скан Binance → (монети в роботу, {S: є на Bybit|None}, відсіяно).

    `bybit` — множина USDT-перпетуалів Bybit (None = перевірити не вдалось →
    нічого не відсіюємо і не позначаємо: «невідомо» ≠ «немає»). `show=False` —
    монети, яких немає на Bybit, не беремо взагалі (дефолт); `True` — беремо
    з позначкою."""
    if bybit is None:
        return list(syms), {S: None for S in syms}, 0
    flag = {S: (S in bybit) for S in syms}
    keep = [S for S in syms if flag[S] or show]
    return keep, flag, len(syms) - len(keep)


def _default_fetch(exchange: str):
    import requests
    sess = requests.Session()
    fn = _KLINES[exchange]
    return lambda sym: fn(sess, sym)


def _default_run(name, fn, source):
    from detection import scan_queue
    return scan_queue.run(name, fn, source, timeout=900)


def analyze_many(syms: List[str], fetch, now: float, workers: int, on_coin: Callable):
    """1h-бари → `spring_coil.analyze` паралельно; `on_coin(sym, rec, err=)` —
    прогрес. Спільне для 🔭 скану біржі й 🌀 скану WATCHLIST (той самий розрахунок)."""
    fs = _fs()
    sc = fs._sc()
    recs: Dict[str, Dict] = {}
    errors: List[str] = []

    def one(sym):
        bars = fs.closed_only(fetch(sym), now)
        if len(bars) < getattr(sc, 'MIN_BARS', 220):
            return sym, None
        return sym, sc.analyze(bars)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(one, s): s for s in syms}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                _, rec = fu.result()
            except Exception as e:
                errors.append(f"{s}: {str(e)[:80]}")
                on_coin(s, None, err=str(e))
                continue
            if rec:
                recs[s] = rec
            on_coin(s, rec)
    return recs, errors


class SpringScan:
    def __init__(self, db=None, tickers: Callable = None, fetch_factory: Callable = None,
                 run_queued: Callable = None, workers: int = WORKERS,
                 notify: Callable = None, clock: Callable = None,
                 watchlist: Callable = None, mcap: Callable = None):
        self._db = db
        self._watchlist = watchlist or _default_watchlist
        self._mcap = mcap or _default_mcap
        self._tickers = tickers or _default_tickers
        self._fetch_factory = fetch_factory or _default_fetch
        self._run_queued = run_queued or _default_run
        self._notify = notify
        self._clock = clock or time.time
        self._workers = workers
        self._lock = threading.Lock()
        self._settings = {'exchange': DEFAULT_EXCHANGE, 'min_vol_usd': DEFAULT_MIN_VOL,
                          'min_charge': DEFAULT_MIN_CHARGE, 'auto_on': True,
                          'auto_min': DEFAULT_AUTO_MIN, 'tg': {},
                          'show_non_bybit': False, 'select': DEFAULT_SELECT,
                          'mcap_top': DEFAULT_MCAP_TOP}
        self._result: Dict = {}
        self._table: Dict[str, Dict] = {}      # S → рядок таблиці
        self._removed: List[Dict] = []          # хто вибув і чому
        self._recalc: Dict = {}                 # останній перерахунок
        self._sent: List[str] = []              # 'S|tf|close_t' уже надіслано
        self._events: List[Dict] = []
        self._gone_at: Dict[str, float] = {}    # S → коли вибула (💰 не повертаємо той самий бар)
        self._prog: Dict = {'running': False}
        self._auto_fail_at = 0.0
        self._thread = None
        self._stop = threading.Event()
        self._load()

    # ── налаштування / персист ───────────────────────────────────────────
    def _load(self):
        if not self._db:
            return
        try:
            s = self._db.get_setting(DB_SETTINGS, None)
            if isinstance(s, dict):
                self._apply_settings(s)
        except Exception:
            pass
        try:
            r = self._db.get_setting(DB_KEY, None)
            if isinstance(r, dict) and r.get('ts'):
                rows = r.get('rows') or []
                self._table = {str(x.get('symbol')).upper(): dict(x) for x in rows
                               if isinstance(x, dict) and x.get('symbol')}
                self._removed = list(r.get('removed') or [])[-REMOVED_KEEP:]
                self._recalc = dict(r.get('recalc') or {})
                self._sent = list(r.get('sent') or [])[-SENT_CAP:]
                r['restored'] = True
                self._result = r
        except Exception as e:
            print(f"[SpringScan] restore error: {e}")

    def _apply_settings(self, s: Dict):
        if 'exchange' in s:
            self._settings['exchange'] = norm_exchange(s.get('exchange'))
        if 'min_vol_usd' in s:
            self._settings['min_vol_usd'] = norm_min_vol(s.get('min_vol_usd'))
        if 'min_charge' in s:
            self._settings['min_charge'] = norm_min_charge(s.get('min_charge'))
        if 'auto_on' in s:
            self._settings['auto_on'] = bool(s.get('auto_on'))
        if 'auto_min' in s:
            self._settings['auto_min'] = norm_auto_min(s.get('auto_min'))
        if 'show_non_bybit' in s:
            self._settings['show_non_bybit'] = bool(s.get('show_non_bybit'))
        if 'select' in s:
            self._settings['select'] = norm_select(s.get('select'))
        if 'mcap_top' in s:
            self._settings['mcap_top'] = norm_mcap_top(s.get('mcap_top'))
        if isinstance(s.get('tg'), dict):
            self._settings['tg'] = {str(k).upper(): norm_tfs(v) for k, v in s['tg'].items()
                                    if norm_tfs(v)}

    def settings(self) -> Dict:
        out = dict(self._settings)
        out['tg'] = {k: list(v) for k, v in self._settings['tg'].items()}
        return out

    def _save_settings(self):
        if self._db:
            try:
                self._db.set_setting(DB_SETTINGS, self.settings())
            except Exception:
                pass

    def update_settings(self, patch: Dict) -> Dict:
        self._apply_settings({k: v for k, v in (patch or {}).items() if k != 'tg'})
        self._save_settings()
        return self.settings()

    def set_tg(self, symbol: str, tfs) -> Dict:
        """Кнопки 1H/4H рядка. Лише монети таблиці."""
        S = str(symbol or '').upper()
        if S not in self._table:
            return {'ok': False, 'reason': f'{S} немає в таблиці'}
        t = norm_tfs(tfs)
        if t:
            self._settings['tg'][S] = t
        else:
            self._settings['tg'].pop(S, None)
        self._save_settings()
        return {'ok': True, 'symbol': S, 'tfs': t}

    def remove(self, symbol: str, now: Optional[float] = None) -> Dict:
        """✕ Прибрати монету з таблиці вручну (разом із кнопками 1H/4H).
        Наступний повний скан знову додасть її, якщо вона ще заряджена ≥ фільтра."""
        S = str(symbol or '').upper()
        if S not in self._table:
            return {'ok': False, 'reason': f'{S} немає в таблиці'}
        now = now if now is not None else self._clock()
        self._drop(S, self._table.get(S), '✕ прибрано вручну', now)
        self._save_settings()
        self._persist()
        return {'ok': True, 'symbol': S, 'left': len(self._table)}

    def clear(self, now: Optional[float] = None) -> Dict:
        """🗑 Очистити всю таблицю (і кнопки 1H/4H усіх монет)."""
        n = len(self._table)
        now = now if now is not None else self._clock()
        self._table = {}
        self._settings['tg'] = {}
        if n:
            self._removed.append({'symbol': f'усі ({n})', 'at': now,
                                  'why': '🗑 таблицю очищено вручну', 'state': None, 'charge': None})
            self._removed = self._removed[-REMOVED_KEEP:]
        self._save_settings()
        self._persist()
        return {'ok': True, 'cleared': n}

    def tg_symbols(self) -> List[str]:
        """Монети з увімкненими 1H/4H — рушій SBR рахує їх і поза WATCHLIST."""
        return [s for s in self._settings['tg'] if s in self._table]

    def _persist(self):
        if not self._db:
            return
        try:
            with self._lock:
                res = dict(self._result)
                res['rows'] = [dict(r) for r in self._table.values()]
                res['removed'] = list(self._removed)
                res['recalc'] = dict(self._recalc)
                res['sent'] = list(self._sent)
                res.pop('restored', None)
            self._db.set_setting(DB_KEY, res)
        except Exception as e:
            print(f"[SpringScan] persist error: {e}")

    # ── прогрес (візуалізація) ───────────────────────────────────────────
    def _p(self, **kw):
        with self._lock:
            self._prog.update(kw)

    def _p_coin(self, sym: str, rec: Optional[Dict], err: str = ''):
        if rec:
            _dirstat_note(sym, rec, 'scan')
        with self._lock:
            p = self._prog
            p['done'] = int(p.get('done') or 0) + 1
            p['cur'] = sym
            if err:
                p['errors'] = int(p.get('errors') or 0) + 1
                st, ch = 'err', None
            elif not rec:
                p['short'] = int(p.get('short') or 0) + 1
                st, ch = 'short', None
            else:
                st, ch = rec.get('state') or 'flat', rec.get('charge')
                if takes_in_work(rec, self._settings['min_charge']):
                    p['found'] = int(p.get('found') or 0) + 1
                    p.setdefault('found_syms', []).append(sym)
                bs = p.setdefault('by_state', {})
                bs[st] = int(bs.get(st) or 0) + 1
            rec_l = p.setdefault('recent', [])
            rec_l.insert(0, {'symbol': sym, 'state': st,
                             'charge': round(float(ch), 1) if ch is not None else None})
            del rec_l[RECENT_N:]

    def progress(self) -> Dict:
        with self._lock:
            p = dict(self._prog)
            for k in ('recent', 'found_syms', 'gone_syms'):
                if k in p:
                    p[k] = list(p[k])
            if 'by_state' in p:
                p['by_state'] = dict(p['by_state'])
        return p

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._prog.get('running'))

    # ── запуск ───────────────────────────────────────────────────────────
    def _begin(self, kind: str) -> bool:
        with self._lock:
            if self._prog.get('running'):
                return False
            self._prog = {'running': True, 'kind': kind, 'phase': 'queued',
                          'exchange': self._settings['exchange'],
                          'min_vol_usd': self._settings['min_vol_usd'],
                          'select': self._settings['select'],
                          'mcap_top': self._settings['mcap_top'],
                          'min_charge': self._settings['min_charge'],
                          'started_at': self._clock(), 'total': 0, 'done': 0,
                          'found': 0, 'errors': 0, 'short': 0, 'by_state': {},
                          'recent': [], 'found_syms': [], 'gone_syms': [], 'cur': ''}
            return True

    def start(self, exchange=None, min_vol_usd=None, min_charge=None, source='ui',
              select=None, mcap_top=None) -> Dict:
        """Скан біржі у фоні. Повторний клік під час роботи нічого не дублює."""
        patch = {k: v for k, v in (('exchange', exchange), ('min_vol_usd', min_vol_usd),
                                   ('min_charge', min_charge), ('select', select),
                                   ('mcap_top', mcap_top)) if v is not None}
        if patch:
            self.update_settings(patch)
        if not self._begin('scan'):
            return {'ok': True, 'started': False, 'reason': 'скан уже йде'}
        ex, mv = self._settings['exchange'], self._settings['min_vol_usd']
        threading.Thread(target=self._bg, args=(QUEUE_NAME, lambda: self.scan(ex, mv), source),
                         daemon=True, name='spring-scan').start()
        return {'ok': True, 'started': True}

    def start_recalc(self, source='bar') -> Dict:
        if not self._table:
            return {'ok': True, 'started': False, 'reason': 'таблиця порожня'}
        if not self._begin('recalc'):
            return {'ok': True, 'started': False, 'reason': 'скан уже йде'}
        threading.Thread(target=self._bg, args=(QUEUE_RECALC, self.recalc, source),
                         daemon=True, name='spring-recalc').start()
        return {'ok': True, 'started': True}

    def _bg(self, name: str, fn: Callable, source: str):
        try:
            res = self._run_queued(name, fn, source)
            if isinstance(res, dict) and res.get('error') and 'rows' not in res and 'checked' not in res:
                raise RuntimeError(res.get('error'))
        except Exception as e:
            self._auto_fail_at = self._clock()
            self._p(running=False, phase='error', error=str(e)[:200],
                    finished_at=self._clock())

    def _analyze_many(self, syms: List[str], fetch, now: float):
        return analyze_many(syms, fetch, now, self._workers, self._p_coin)

    def _row(self, S: str, rec: Dict, now: float, vol=None, bybit=None, rank=None) -> Dict:
        fs = _fs()
        row = fs.shape_row(rec)
        row['symbol'] = S
        old = self._table.get(S) or {}
        row['added_at'] = old.get('added_at') or now
        row['charge_in'] = old.get('charge_in', rec.get('charge'))
        row['vol_usd'] = vol if vol is not None else old.get('vol_usd')
        row['calc_at'] = now
        row['bybit'] = old.get('bybit') if bybit is None else bybit
        row['mcap_rank'] = rank if rank is not None else old.get('mcap_rank')
        for k in ('src', 'src_at'):        # 💰 монета прийшла з «Funding — Пружина»
            if old.get(k) is not None:
                row[k] = old[k]
        return row

    def _drop(self, S: str, rec: Optional[Dict], why: str, now: float):
        """Монета вибуває з таблиці — і її кнопки 1H/4H разом із нею."""
        self._table.pop(S, None)
        self._settings['tg'].pop(S, None)
        self._gone_at[S] = now
        self._removed.append({'symbol': S, 'at': now, 'why': why,
                              'state': (rec or {}).get('state'),
                              'charge': (rec or {}).get('charge')})
        self._removed = self._removed[-REMOVED_KEEP:]
        with self._lock:
            self._prog.setdefault('gone_syms', []).append(S)

    def scan(self, exchange: str, min_vol: float, now: Optional[float] = None) -> Dict:
        """Повний скан. Нові заряджені (≥ фільтра) ДОПОВНЮЮТЬ таблицю; монети
        таблиці, які скан щойно перерахував і вони вже не заряджені, — вибувають."""
        t0 = self._clock()
        self._p(phase='tickers', scan_started=t0)
        tickers = self._tickers(exchange) or {}
        sel, top = self._settings.get('select', DEFAULT_SELECT), self._settings.get('mcap_top', DEFAULT_MCAP_TOP)
        mmap, mcap_err = None, ''
        if sel == 'mcap':
            try:
                mmap = self._mcap(top) or {}
            except Exception as e:
                mmap, mcap_err = {}, str(e)[:120]
            if not mmap:
                # CoinGecko мовчить → не зупиняємо скан, а ЧЕСНО падаємо на обіг 24h
                mcap_err = mcap_err or 'CoinGecko не віддав капіталізацію'
        syms, vols, brk = pick_symbols(tickers, min_vol, mcap_map=mmap or None)
        ranks = brk.pop('ranks', {}) or {}
        if sel == 'mcap':
            brk['mcap_top'] = top
            if mcap_err:
                brk['mcap_err'] = mcap_err + ' — відбір за обігом 24h'
        now = now if now is not None else self._clock()
        # 🌀 Монети WATCHLIST беруть участь у РОЗРАХУНКАХ (банер/агрегат — уся
        # біржа, вимога 11.11), але в ТАБЛИЦЮ не потрапляють: вони вже є в
        # 🌀 Пружині WATCHLIST (не дублюємо, вимога 10.11).
        wl = self._wl_set()
        brk['in_wl'] = sum(1 for S in syms if S in wl)
        for S in [S for S in self._table if S in wl]:
            self._drop(S, self._table.get(S), 'монета в WATCHLIST — уже в 🌀 Пружині', now)
        # 🅱 Скан Binance: монети, яких немає на Bybit (там бот торгує).
        flags: Dict[str, Optional[bool]] = {}
        brk['bybit_check'] = None
        if exchange == 'binance':
            bys = None
            try:
                bys = {str(k).upper() for k in (self._tickers('bybit') or {})}
                if not bys:
                    bys = None
            except Exception as e:
                brk['bybit_err'] = str(e)[:120]
            syms, flags, brk['not_bybit'] = split_bybit(syms, bys, self._settings['show_non_bybit'])
            brk['bybit_check'] = bys is not None
        self._p(phase='bars', total=len(syms), breakdown=brk)
        recs, errors = self._analyze_many(syms, self._fetch_factory(exchange), now)
        mc = self._settings['min_charge']
        added = 0
        for S, rec in recs.items():
            if S in wl:                      # лише розрахунок, не таблиця
                continue
            if S in self._table:
                if stays_in_table(rec):
                    self._table[S] = self._row(S, rec, now, vols.get(S), flags.get(S),
                                               rank=ranks.get(S))
                else:
                    self._drop(S, rec, 'скан: статус уже не «🌀 заряджена»', now)
            elif takes_in_work(rec, mc):
                self._table[S] = self._row(S, rec, now, vols.get(S), flags.get(S),
                                           rank=ranks.get(S))
                added += 1
        by_state: Dict[str, int] = {}
        for rec in recs.values():
            k = rec.get('state') or 'flat'
            by_state[k] = by_state.get(k, 0) + 1
        try:
            agg = _fs()._sc().aggregate(recs, total=len(recs)) if recs else None
        except Exception:
            agg = None
        took = round(self._clock() - t0, 1)
        res = {'ts': self._clock(), 'exchange': exchange, 'min_vol_usd': min_vol,
               'select': brk.get('select', 'vol'), 'mcap_top': top if sel == 'mcap' else None,
               'min_charge': mc, 'agg': agg, 'breakdown': brk, 'scanned': len(syms),
               'analyzed': len(recs), 'charged': by_state.get('charged', 0),
               'added': added, 'by_state': by_state, 'errors': len(errors),
               'error_samples': errors[:5], 'took': took}
        with self._lock:
            self._result = res
            self._prog.update({'running': False, 'phase': 'done', 'finished_at': self._clock(),
                               'took': took, 'cur': '', 'added': added})
        self._auto_fail_at = 0.0
        self._save_settings()
        self._persist()
        _sel_txt = f"топ-{top} капіталізації" if brk.get('select') == 'mcap' else f"≥{min_vol/1e6:.0f}M"
        print(f"[SpringScan] {exchange} {_sel_txt}: {len(syms)} монет за {took}с, "
              f"нових у таблиці {added}, у таблиці {len(self._table)}, збоїв {len(errors)}")
        return dict(res, rows=self.rows())

    def recalc(self, now: Optional[float] = None) -> Dict:
        """Перерахунок заряду ЛИШЕ монет таблиці. Статус не «🌀 заряджена» →
        монета вибуває. Збій завантаження монету НЕ видаляє."""
        t0 = self._clock()
        now = now if now is not None else self._clock()
        wl = self._wl_set()
        for S in [S for S in self._table if S in wl]:
            self._drop(S, self._table.get(S), 'монета в WATCHLIST — уже в 🌀 Пружині', now)
        syms = list(self._table)
        self._p(phase='bars', total=len(syms))
        # 💰 монети з «Funding — Пружина» — з Bybit (там їх веде 💰 Funding Rate
        # Scanner); решта — з біржі скану.
        groups: Dict[str, List[str]] = {}
        for S in syms:
            ex = FUNDING_EXCHANGE if (self._table.get(S) or {}).get('src') == SRC_FUNDING \
                else self._settings['exchange']
            groups.setdefault(ex, []).append(S)
        recs, errors = {}, []
        for ex, part in groups.items():
            r, e = self._analyze_many(part, self._fetch_factory(ex), now)
            recs.update(r)
            errors += e
        gone = []
        for S in syms:
            rec = recs.get(S)
            if rec is None:
                continue
            if S not in self._table:        # прибрали вручну під час перерахунку
                continue
            if stays_in_table(rec):
                self._table[S] = self._row(S, rec, now)
            else:
                self._drop(S, rec, 'перерахунок: статус уже не «🌀 заряджена»', now)
                gone.append(S)
        took = round(self._clock() - t0, 1)
        self._recalc = {'at': self._clock(), 'bar': next_bar_due(now), 'checked': len(recs),
                        'removed': gone, 'errors': len(errors), 'took': took}
        with self._lock:
            self._prog.update({'running': False, 'phase': 'done', 'finished_at': self._clock(),
                               'took': took, 'cur': ''})
        self._save_settings()
        self._persist()
        if gone:
            print(f"[SpringScan] перерахунок: вибули {', '.join(gone)}")
        return dict(self._recalc)

    # ── 💰 «Funding — Пружина» → таблиця скану (вимога 24.11) ────────────
    def absorb_funding(self, recs: Dict[str, Dict], now: Optional[float] = None) -> List[str]:
        """Заряджені монети «Funding — Пружина» → у таблицю для подальшого
        контролю (перерахунок, 🔔 SBR, сигнали, ✋ угода) з позначкою 💰.
        Правило ЗАЛИШЕННЯ — те саме, що в усіх рядків (статус «🌀 заряджена»).
        Монета WATCHLIST — ні (вона в 🌀 Пружині); монета, що вибула, не
        повертається за записом бару, який закрився ДО її вибуття."""
        now = now if now is not None else self._clock()
        wl = self._wl_set()
        added = []
        for S, rec in (recs or {}).items():
            S = str(S or '').upper()
            if not S or S in wl or S in self._table or not stays_in_table(rec):
                continue
            gone = self._gone_at.get(S)
            try:
                bar_end = int(float((rec or {}).get('bar_t') or 0)) + 3600
            except (TypeError, ValueError):
                bar_end = 0
            if gone and bar_end <= gone:
                continue
            row = self._row(S, rec, now, bybit=True)
            row['src'], row['src_at'] = SRC_FUNDING, now
            self._table[S] = row
            self._gone_at.pop(S, None)
            added.append(S)
            try:
                from detection.activity_log import log_activity
                log_activity(S, 'xspr_in', f"💰 Funding — Пружина → 🔭 скан біржі: 🌀 заряд "
                             f"{float(rec.get('charge') or 0):.0f}"
                             + (f" · {rec.get('dir') or rec.get('lean')}" if (rec.get('dir') or rec.get('lean')) else '')
                             + ' · далі контроль у таблиці скану', side=rec.get('dir') or rec.get('lean'),
                             source='XSPR', extra={'charge': rec.get('charge'), 'from': 'funding'})
            except Exception:
                pass
        if added:
            self._persist()
            print(f"[SpringScan] 💰 з Funding — Пружина: {', '.join(added)}")
        return added

    def held_symbols(self) -> set:
        """Монети, що зараз у таблиці (у «Funding — Пружина» їх не показуємо)."""
        with self._lock:
            return set(self._table)

    # ── 🔔 сигнали SBR → Telegram ───────────────────────────────────────
    def on_sbr(self, symbol: str, items: List[tuple]) -> int:
        """Свіжі сигнали рушія SBR. Монета в таблиці + кнопка TF + сигнал у бік
        монети → одне попередження в Telegram (кожен сигнал — один раз)."""
        S = str(symbol or '').upper()
        row = self._table.get(S)
        hits = sbr_hits(row, self._settings['tg'].get(S), items)
        keys = [f"{S}|{tf}|{int(float(sig.get('close_t') or sig.get('t') or 0))}" for tf, sig in hits]
        fresh = [h for h, k in zip(hits, keys) if k not in self._sent]
        if not fresh:
            return 0
        ok, why = False, 'Telegram не налаштовано'
        if self._notify:
            try:
                ok, why = self._notify(tg_text(S, row, fresh))
            except Exception as e:
                ok, why = False, str(e)
        for h, k in zip(hits, keys):
            if h in fresh:
                self._sent.append(k)
        self._sent = self._sent[-SENT_CAP:]
        side = fresh[0][1]['side']
        tfs = '+'.join(tf.upper() for tf, _ in fresh)
        ev = {'symbol': S, 'side': side, 'tfs': tfs, 'at': self._clock(), 'tg': bool(ok),
              'err': '' if ok else str(why)[:160], 'charge': row.get('charge')}
        with self._lock:
            self._events.append(ev)
            self._events = self._events[-30:]
        try:
            from detection.activity_log import log_activity
            txt = (f"🔭 Пружина → в роботу: 🔔 SBR {tfs} {side} · 🌀 заряд "
                   f"{float(row.get('charge') or 0):.0f} · "
                   + ('📨 надіслано в «🔔 Сигнали»' if ok else f'📨 Telegram НЕ прийняв: {why}'))
            log_activity(S, 'signal', txt, side=side, source='XSPR', extra={'tfs': tfs})
        except Exception:
            pass
        self._persist()
        return 1

    # ── потік: автоскан + перерахунок на закритті 1h-бару ───────────────
    def tick(self, now: Optional[float] = None) -> Optional[str]:
        now = now if now is not None else self._clock()
        if self.is_running():
            return None
        bar = next_bar_due(now)
        if self._table and int(self._recalc.get('bar') or 0) < bar:
            if self.start_recalc('bar').get('started'):
                return 'recalc'
        s = self._settings
        if s['auto_on']:
            last = float(self._result.get('ts') or 0)
            if self._auto_fail_at and now - self._auto_fail_at < FAIL_RETRY_SEC:
                return None
            if now - last >= s['auto_min'] * 60:
                if self.start(source='auto').get('started'):
                    return 'scan'
        return None

    def next_auto_at(self) -> Optional[float]:
        if not self._settings['auto_on']:
            return None
        last = float(self._result.get('ts') or 0)
        nxt = last + self._settings['auto_min'] * 60
        if self._auto_fail_at:
            nxt = max(nxt, self._auto_fail_at + FAIL_RETRY_SEC)
        return nxt

    def _loop(self):
        while not self._stop.wait(TICK_SEC):
            try:
                self.tick()
            except Exception as e:
                print(f"[SpringScan] tick error: {e}")
            # ⚖ Банер «SMC Forecast» веде БОТ безперервно (таймер не залежить
            # від того, чи хтось відкрив сторінку).
            try:
                _spring_banner().compute(eng=self)
            except Exception as e:
                print(f"[SpringScan] banner error: {e}")

    def run_forever(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='spring-scan-loop')
        self._thread.start()

    def _wl_set(self) -> set:
        try:
            return {str(x).upper() for x in (self._watchlist() or [])}
        except Exception:
            return set()

    def _visible(self, r: Dict, wl: set) -> bool:
        """Рядок показуємо: не WATCHLIST і (є на Bybit або показ таких увімкнено)."""
        if str(r.get('symbol') or '').upper() in wl:
            return False
        return not (r.get('bybit') is False and not self._settings['show_non_bybit'])

    def row_for(self, symbol: str) -> Optional[Dict]:
        """Рядок таблиці монети (лише видимий) — для воріт «Через Пружину-скан»."""
        S = str(symbol or '').upper()
        with self._lock:
            r = self._table.get(S)
            r = dict(r) if r else None
        return r if r and self._visible(r, self._wl_set()) else None

    def banner_agg(self) -> Optional[Dict]:
        """Банер «Куди накручено» останнього скану."""
        with self._lock:
            return self._result.get('agg')

    def signal_symbols(self, cap: int = 40) -> List[str]:
        """📡 Монети таблиці, які сканер сигналів веде РАЗОМ із WATCHLIST
        (вимога 15.11: «щоб "Пружина — скан біржі" не ігнорувалась в
        алгоритмі»). Лише видимі рядки, що є на Bybit (бот торгує й бере бари
        там), найсильніший заряд першим, стеля `cap` (кожна монета — ~7с циклу)."""
        rows = [r for r in self.rows() if r.get('bybit') is not False]
        return [r['symbol'] for r in rows][:max(0, int(cap))]

    def rows(self) -> List[Dict]:
        wl = self._wl_set()
        with self._lock:
            rows = [dict(r) for r in self._table.values()]
        rows = [r for r in rows if self._visible(r, wl)]
        tg = self._settings['tg']
        for r in rows:
            r['tg'] = list(tg.get(r['symbol']) or [])
        rows.sort(key=lambda r: -(float(r.get('charge') or 0)))
        return rows

    def state(self) -> Dict:
        with self._lock:
            res = dict(self._result)
            removed = list(self._removed)
            recalc = dict(self._recalc)
            events = list(self._events)
        res['rows'] = self.rows()
        now = self._clock()
        return {'ok': True, 'settings': self.settings(), 'result': res,
                'progress': self.progress(), 'server_now': now,
                'exchanges': list(EXCHANGES), 'removed': removed[::-1],
                'recalc': recalc,
                'recalc_next': (int(now // 3600) + 1) * 3600 + RECALC_SETTLE_SEC,
                'auto_next': self.next_auto_at(), 'events': events[::-1],
                'running_loop': bool(self._thread and self._thread.is_alive())}


_instance: Optional[SpringScan] = None
_ilock = threading.Lock()


def _default_notify(text: str):
    from web.tg_bot import notify_category, last_send_error
    ok = bool(notify_category(TG_CATEGORY, text))
    return ok, ('' if ok else (last_send_error() or 'не надіслано'))


def init_spring_scan(db=None, start_loop: bool = False, **kw) -> SpringScan:
    global _instance
    with _ilock:
        if _instance is None:
            kw.setdefault('notify', _default_notify)
            _instance = SpringScan(db=db, **kw)
    if start_loop:
        _instance.run_forever()
    return _instance


def get_spring_scan() -> Optional[SpringScan]:
    return _instance


def signal_symbols(cap: int = 40) -> List[str]:
    """Для сканера сигналів: монети таблиці 🔭 (див. `SpringScan.signal_symbols`)."""
    return _instance.signal_symbols(cap) if _instance else []


def sbr_symbols() -> List[str]:
    """Для рушія SBR: монети таблиці з увімкненими 1H/4H."""
    return _instance.tg_symbols() if _instance else []


def on_sbr_signals(symbol: str, items: List[tuple]) -> int:
    return _instance.on_sbr(symbol, items) if _instance else 0


# ═══ 🌀 «ПРУЖИНА WATCHLIST» — ручний скан + автоскан (вимога 11.11) ═══════
# Дослівно: «Додай до "Пружина WATCHLIST" ручного сканування і автосканування
# як у "Пружина - скан біржі"… процес сканування зроби в такому ж стилі».
# Звичайно монети WATCHLIST рахує сканер (крок 6, раз на закритий 1h-бар); цей
# скан — ПРИМУСОВИЙ повний прохід: 300 закритих 1h-барів Bybit (біржа, на
# якій бот торгує, — ті самі дані, що в сканера) → ТОЙ САМИЙ `analyze` →
# `scanner.spring_put`. Таблиця й ворота читають ті самі записи `_spring`.
DB_WL = 'spring_wl_scan_v1'
DB_WL_SETTINGS = 'spring_wl_scan_settings'
QUEUE_WL = 'spring-wl-scan'
WL_EXCHANGE = 'bybit'


def _default_scanner():
    import sys
    m = sys.modules.get('detection.smc_scanner')
    return m.get_smc_scanner() if m is not None and hasattr(m, 'get_smc_scanner') else None


class SpringWlScan:
    def __init__(self, db=None, fetch_factory: Callable = None, run_queued: Callable = None,
                 workers: int = WORKERS, clock: Callable = None, watchlist: Callable = None,
                 scanner: Callable = None):
        self._db = db
        self._fetch_factory = fetch_factory or _default_fetch
        self._run_queued = run_queued or _default_run
        self._workers = workers
        self._clock = clock or time.time
        self._watchlist = watchlist or _default_watchlist
        self._scanner = scanner or _default_scanner
        self._lock = threading.Lock()
        self._settings = {'auto_on': True, 'auto_min': DEFAULT_AUTO_MIN}
        self._result: Dict = {}
        self._prog: Dict = {'running': False}
        self._auto_fail_at = 0.0
        self._thread = None
        self._stop = threading.Event()
        if db:
            try:
                st = db.get_setting(DB_WL_SETTINGS, None)
                if isinstance(st, dict):
                    self._apply(st)
                res = db.get_setting(DB_WL, None)
                if isinstance(res, dict):
                    self._result = dict(res, restored=True)
            except Exception as e:
                print(f"[SpringWlScan] load error: {e}")

    def _apply(self, s: Dict):
        if 'auto_on' in s:
            self._settings['auto_on'] = bool(s.get('auto_on'))
        if 'auto_min' in s:
            self._settings['auto_min'] = norm_auto_min(s.get('auto_min'))

    def settings(self) -> Dict:
        return dict(self._settings)

    def update_settings(self, patch: Dict) -> Dict:
        self._apply(patch or {})
        if self._db:
            try:
                self._db.set_setting(DB_WL_SETTINGS, self.settings())
            except Exception:
                pass
        return self.settings()

    def _enabled(self) -> bool:
        sc = self._scanner()
        return bool(sc is not None and (getattr(sc, '_settings', None) or {}).get('spring_enabled', True))

    # ── прогрес (та сама форма, що в 🔭 скані — сторінка малює її тим самим кодом)
    def _p(self, **kw):
        with self._lock:
            self._prog.update(kw)

    def _p_coin(self, sym: str, rec: Optional[Dict], err: str = ''):
        with self._lock:
            p = self._prog
            p['done'] = int(p.get('done') or 0) + 1
            p['cur'] = sym
            if err:
                p['errors'] = int(p.get('errors') or 0) + 1
                st, ch = 'err', None
            elif not rec:
                p['short'] = int(p.get('short') or 0) + 1
                st, ch = 'short', None
            else:
                st, ch = rec.get('state') or 'flat', rec.get('charge')
                if st == 'charged':
                    p['found'] = int(p.get('found') or 0) + 1
                    p.setdefault('found_syms', []).append(sym)
                bs = p.setdefault('by_state', {})
                bs[st] = int(bs.get(st) or 0) + 1
            rl = p.setdefault('recent', [])
            rl.insert(0, {'symbol': sym, 'state': st,
                          'charge': round(float(ch), 1) if ch is not None else None})
            del rl[RECENT_N:]

    def progress(self) -> Dict:
        with self._lock:
            p = dict(self._prog)
            for k in ('recent', 'found_syms'):
                if k in p:
                    p[k] = list(p[k])
            if 'by_state' in p:
                p['by_state'] = dict(p['by_state'])
        return p

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._prog.get('running'))

    def start(self, source: str = 'ui') -> Dict:
        if not self._enabled():
            return {'ok': False, 'started': False, 'reason': '🌀 Пружину вимкнено (або сканер ще не піднявся)'}
        with self._lock:
            if self._prog.get('running'):
                return {'ok': True, 'started': False, 'reason': 'скан уже йде'}
            self._prog = {'running': True, 'kind': 'wl', 'phase': 'queued', 'source': source,
                          'exchange': WL_EXCHANGE, 'started_at': self._clock(), 'total': 0,
                          'done': 0, 'found': 0, 'errors': 0, 'short': 0, 'by_state': {},
                          'recent': [], 'found_syms': [], 'cur': ''}
        threading.Thread(target=self._bg, args=(source,), daemon=True, name='spring-wl-scan').start()
        return {'ok': True, 'started': True}

    def _bg(self, source: str):
        try:
            res = self._run_queued(QUEUE_WL, self.scan, source)
            if isinstance(res, dict) and res.get('error') and 'scanned' not in res:
                raise RuntimeError(res.get('error'))
        except Exception as e:
            self._auto_fail_at = self._clock()
            self._p(running=False, phase='error', error=str(e)[:200], finished_at=self._clock())

    def scan(self, now: Optional[float] = None) -> Dict:
        t0 = self._clock()
        sc = self._scanner()
        if sc is None or not hasattr(sc, 'spring_put'):
            raise RuntimeError('сканер не піднявся')
        try:
            syms = [str(x).upper() for x in (self._watchlist() or []) if x]
        except Exception:
            syms = []
        syms = list(dict.fromkeys(syms))
        now = now if now is not None else self._clock()
        self._p(phase='bars', total=len(syms), scan_started=t0)
        recs, errors = analyze_many(syms, self._fetch_factory(WL_EXCHANGE), now,
                                    self._workers, self._p_coin)
        put = 0
        for S, rec in recs.items():
            try:
                if sc.spring_put(S, rec):
                    put += 1
            except Exception as e:
                errors.append(f"{S}: {str(e)[:80]}")
        by_state: Dict[str, int] = {}
        for rec in recs.values():
            k = rec.get('state') or 'flat'
            by_state[k] = by_state.get(k, 0) + 1
        took = round(self._clock() - t0, 1)
        res = {'ts': self._clock(), 'scanned': len(syms), 'analyzed': len(recs),
               'updated': put, 'charged': by_state.get('charged', 0), 'by_state': by_state,
               'errors': len(errors), 'error_samples': errors[:5], 'took': took}
        with self._lock:
            self._result = res
            self._prog.update({'running': False, 'phase': 'done', 'finished_at': self._clock(),
                               'took': took, 'cur': ''})
        self._auto_fail_at = 0.0
        if self._db:
            try:
                self._db.set_setting(DB_WL, res)
            except Exception:
                pass
        print(f"[SpringWlScan] WATCHLIST: {len(syms)} монет за {took}с, оновлено {put}, "
              f"заряджених {res['charged']}, збоїв {len(errors)}")
        return dict(res)

    def next_auto_at(self) -> Optional[float]:
        if not self._settings['auto_on']:
            return None
        nxt = float(self._result.get('ts') or 0) + self._settings['auto_min'] * 60
        if self._auto_fail_at:
            nxt = max(nxt, self._auto_fail_at + FAIL_RETRY_SEC)
        return nxt

    def tick(self, now: Optional[float] = None) -> Optional[str]:
        now = now if now is not None else self._clock()
        if self.is_running() or not self._settings['auto_on'] or not self._enabled():
            return None
        nxt = self.next_auto_at()
        if nxt is not None and now >= nxt and self.start('auto').get('started'):
            return 'scan'
        return None

    def _loop(self):
        while not self._stop.wait(TICK_SEC):
            try:
                self.tick()
            except Exception as e:
                print(f"[SpringWlScan] tick error: {e}")

    def run_forever(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='spring-wl-scan-loop')
        self._thread.start()

    def state(self) -> Dict:
        with self._lock:
            res = dict(self._result)
        return {'settings': self.settings(), 'result': res, 'progress': self.progress(),
                'auto_next': self.next_auto_at(), 'exchange': WL_EXCHANGE,
                'running_loop': bool(self._thread and self._thread.is_alive())}


_wl_instance: Optional[SpringWlScan] = None


def init_spring_wl_scan(db=None, start_loop: bool = False, **kw) -> SpringWlScan:
    global _wl_instance
    with _ilock:
        if _wl_instance is None:
            _wl_instance = SpringWlScan(db=db, **kw)
    if start_loop:
        _wl_instance.run_forever()
    return _wl_instance


def get_spring_wl_scan() -> Optional[SpringWlScan]:
    return _wl_instance
