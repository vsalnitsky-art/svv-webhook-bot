"""📈 Фондові активи для кабінету інфосайту (вимога 21.12).

Дослівно: «окремо для кожного користувача свою можливість відкривати тестові
угоди для тренувань не тільки крипто монети, а і фондові наприклад ТОП-10
активи… завантажувати графіки так само як для крипто монет».

ДЖЕРЕЛО — Yahoo Finance chart API (безкоштовне, без ключа, реальні ціни
біржі США). Формат свічок — ТОЙ САМИЙ, що `market_data.fetch_klines`
({t мс, o, h, l, p, v $, q штук, b, s}), тож OB / VOB / FVG / структура /
High-Low рахуються ТИМИ САМИМИ функціями, що для крипти.

Позначення активу — `<TICKER>.US` (AAPL.US, BRK.B.US). Крапка свідомо: крипто-
нормалізація (`norm_symbol`) додає USDT лише до буквено-цифрових назв, тож
акція НІКОЛИ не перетвориться на «AAPLUSDT», а перевірка USDT-перпа її
відкидає (жодного шляху на біржу крипти).

⚠️ ЛИШЕ ТЕСТОВІ (paper) угоди: реальної біржі для акцій бот не має.
⚠️ Свічки йдуть лише в торгові години (09:30–16:00 Нью-Йорк, без pre/post).
"""

import re
import threading
import time

SUFFIX = '.US'
SRC = 'Yahoo Finance'

# ТОП-10 за капіталізацією + популярні (лише підказки; додати можна будь-який тикер США)
TOP10 = ('NVDA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'AVGO', 'TSLA', 'BRK.B', 'TSM')
CATALOG = {
    'NVDA': 'NVIDIA', 'AAPL': 'Apple', 'MSFT': 'Microsoft', 'GOOGL': 'Alphabet (Google)',
    'AMZN': 'Amazon', 'META': 'Meta Platforms', 'AVGO': 'Broadcom', 'TSLA': 'Tesla',
    'BRK.B': 'Berkshire Hathaway B', 'TSM': 'TSMC', 'JPM': 'JPMorgan Chase', 'V': 'Visa',
    'LLY': 'Eli Lilly', 'WMT': 'Walmart', 'NFLX': 'Netflix', 'AMD': 'AMD', 'PLTR': 'Palantir',
    'COIN': 'Coinbase', 'MSTR': 'MicroStrategy', 'ORCL': 'Oracle', 'SPY': 'S&P 500 ETF',
    'QQQ': 'Nasdaq-100 ETF',
}

_TICK_RE = re.compile(r'^[A-Z]{1,6}(?:\.[A-Z]{1,2})?$')

# інтервал кабінету → (інтервал Yahoo, глибина, групування годин)
_YI = {'5m': ('5m', '60d', 0), '15m': ('15m', '60d', 0), '1h': ('60m', '730d', 0),
       '4h': ('60m', '730d', 4), '1d': ('1d', '10y', 0)}
CACHE_TTL = {'5m': 20.0, '15m': 30.0, '1h': 45.0, '4h': 60.0, '1d': 300.0}
QUOTE_TTL = 15.0
MIN_GAP = 0.35            # пауза між запитами до Yahoo
FAIL_TTL = 60.0           # невдачу кешуємо, щоб не бити джерело щосекунди
UA = 'Mozilla/5.0'        # ⚠️ повний UA браузера Yahoo відсікає 429 — лише короткий

_lock = threading.Lock()
_net = threading.Lock()
_bars = {}                # (ticker, tf) → (ts, bars | None, err)
_quotes = {}              # ticker → (ts, quote | None, err)
_last_req = [0.0]


# ── ЧИСТІ функції ─────────────────────────────────────────────────────────
def is_stock(sym) -> bool:
    s = str(sym or '').upper()
    return s.endswith(SUFFIX) and bool(_TICK_RE.match(s[:-len(SUFFIX)]))


def ticker_of(sym) -> str:
    s = str(sym or '').upper().strip()
    return s[:-len(SUFFIX)] if s.endswith(SUFFIX) else s


def stock_norm(x) -> str:
    """'aapl' / 'AAPL.US' / 'brk-b' / 'BRK/B' → 'AAPL.US' / 'BRK.B.US'; інакше ''."""
    s = str(x or '').upper().strip().replace(' ', '')
    if s.endswith(SUFFIX):
        s = s[:-len(SUFFIX)]
    s = s.replace('-', '.').replace('/', '.')
    return (s + SUFFIX) if _TICK_RE.match(s) else ''


def yahoo_ticker(sym) -> str:
    return ticker_of(sym).replace('.', '-')


def name_of(sym) -> str:
    return CATALOG.get(ticker_of(sym), '')


def catalog():
    return [{'symbol': t + SUFFIX, 'ticker': t, 'name': n, 'top': t in TOP10}
            for t, n in CATALOG.items()]


def parse_chart(js, group_h=0):
    """ЧИСТА: відповідь Yahoo chart → (свічки у форматі market_data, meta)."""
    res = ((js or {}).get('chart') or {}).get('result') or []
    if not res:
        err = ((js or {}).get('chart') or {}).get('error') or {}
        raise ValueError(err.get('description') or 'тикер не знайдено')
    r = res[0]
    meta = r.get('meta') or {}
    ts = r.get('timestamp') or []
    q = (((r.get('indicators') or {}).get('quote')) or [{}])[0]
    O, H, L, C, V = (q.get(k) or [] for k in ('open', 'high', 'low', 'close', 'volume'))
    out = []
    for i, t in enumerate(ts):
        try:
            o, h, l, c = float(O[i]), float(H[i]), float(L[i]), float(C[i])
        except (TypeError, ValueError, IndexError):
            continue                      # порожня свічка (пауза торгів)
        if not (o > 0 and h > 0 and l > 0 and c > 0):
            continue
        try:
            vol = float(V[i] or 0)
        except (TypeError, ValueError, IndexError):
            vol = 0.0
        if vol <= 0 and h == l:
            continue                      # «тік закриття» Yahoo о 16:00 без угод
        tv = vol * c
        br = 0.6 if c > o else (0.4 if c < o else 0.5)
        out.append({'t': int(t) * 1000, 'o': o, 'h': max(h, o, c), 'l': min(l, o, c), 'p': c,
                    'q': vol, 'v': round(tv), 'b': round(tv * br), 's': round(tv * (1 - br))})
    if group_h:
        out = group_hours(out, group_h)
    return out, meta


def group_hours(bars, hours):
    """ЧИСТА: годинні свічки → N-годинні блоки за UTC (як 4H на графіку крипти)."""
    step = int(hours) * 3600 * 1000
    out = []
    for b in bars:
        k = (b['t'] // step) * step
        if out and out[-1]['t'] == k:
            g = out[-1]
            g['h'] = max(g['h'], b['h']); g['l'] = min(g['l'], b['l']); g['p'] = b['p']
            for f in ('q', 'v', 'b', 's'):
                g[f] = g[f] + b[f]
        else:
            out.append(dict(b, t=k))
    return out


def next_open_ny(now=None):
    """ЧИСТА: найближче відкриття біржі США (09:30 Нью-Йорк, пн–пт) після `now`.
    Вихідні пропускаються; свята — за розкладом Yahoo (стан «закрита»)."""
    from datetime import datetime, timedelta
    try:
        from zoneinfo import ZoneInfo
        ny = ZoneInfo('America/New_York')
    except Exception:
        ny = None
    now = time.time() if now is None else float(now)
    if ny is None:
        return None
    d = datetime.fromtimestamp(now, ny)
    for i in range(0, 8):
        day = (d + timedelta(days=i)).date()
        if day.weekday() >= 5:                 # сб, нд — біржа не працює
            continue
        op = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ny).timestamp()
        if op > now:
            return op
    return None


def session_state(meta, now=None):
    """ЧИСТА: 'open' | 'closed' за currentTradingPeriod.regular + моменти
    відкриття / закриття (epoch) — сторінка рахує відлік годинником ПК."""
    now = time.time() if now is None else now
    reg = ((meta or {}).get('currentTradingPeriod') or {}).get('regular') or {}
    try:
        st, en = float(reg.get('start')), float(reg.get('end'))
    except (TypeError, ValueError):
        st = en = None
    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        wk = datetime.fromtimestamp(now, ZoneInfo('America/New_York')).weekday()
    except Exception:
        wk = None
    if st is not None and st <= now < en and wk is not None and wk < 5:
        return {'state': 'open', 'open_at': st, 'close_at': en}
    nxt = st if (st is not None and now < st) else next_open_ny(now)
    return {'state': 'closed' if (st is not None or wk is not None) else 'unknown',
            'open_at': st, 'close_at': en, 'next_open': nxt,
            'weekend': bool(wk is not None and wk >= 5)}


# ── Мережа ────────────────────────────────────────────────────────────────
def _get(url, params):
    import requests
    with _net:
        gap = MIN_GAP - (time.time() - _last_req[0])
        if gap > 0:
            time.sleep(gap)
        _last_req[0] = time.time()
        r = requests.get(url, params=params, headers={'User-Agent': UA}, timeout=12)
    if r.status_code == 404:
        raise ValueError('тикер не знайдено')
    if r.status_code != 200:
        raise ValueError(f'{SRC}: HTTP {r.status_code}')
    return r.json()


def _chart(ticker, interval, rng):
    p = {'interval': interval, 'range': rng, 'includePrePost': 'false'}
    try:
        return _get(f'https://query2.finance.yahoo.com/v8/finance/chart/{ticker}', p)
    except ValueError as e:
        if 'не знайдено' in str(e):
            raise
        return _get(f'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}', p)


def fetch_klines(sym, limit=2000, interval='1h'):
    """Свічки акції у форматі market_data (найстаріші першими) або None."""
    bars, _err = fetch_klines_ex(sym, limit, interval)
    return bars


def fetch_klines_ex(sym, limit=2000, interval='1h'):
    tf = str(interval or '1h').lower()
    if tf not in _YI or not is_stock(sym):
        return None, 'непідтримуваний TF або тикер'
    tk = yahoo_ticker(sym)
    key = (tk, tf)
    now = time.time()
    with _lock:
        hit = _bars.get(key)
    if hit and now - hit[0] < (CACHE_TTL[tf] if hit[1] else FAIL_TTL):
        return (hit[1][-int(limit):] if hit[1] else None), hit[2]
    yi, rng, grp = _YI[tf]
    try:
        bars, meta = parse_chart(_chart(tk, yi, rng), grp)
        err = '' if bars else 'немає свічок'
        _remember_meta(tk, meta, bars)
    except Exception as e:
        bars, err = None, str(e)[:120]
    with _lock:
        _bars[key] = (now, bars or None, err)
        if len(_bars) > 400:
            for k in sorted(_bars, key=lambda k: _bars[k][0])[:100]:
                _bars.pop(k, None)
    return (bars[-int(limit):] if bars else None), err


def _remember_meta(tk, meta, bars=None):
    if not meta:
        return
    try:
        px = float(meta.get('regularMarketPrice') or 0) or (float(bars[-1]['p']) if bars else 0)
    except (TypeError, ValueError):
        px = 0
    prev = meta.get('chartPreviousClose') or meta.get('previousClose')
    q = {'price': px or None, 'prev': prev, 'name': meta.get('shortName') or '',
         'meta': {'currentTradingPeriod': meta.get('currentTradingPeriod')},
         'exchange': meta.get('fullExchangeName') or meta.get('exchangeName') or '',
         'currency': meta.get('currency') or 'USD'}
    with _lock:
        old = _quotes.get(tk)
        # свіжіша котировка з 1-хв запиту не перекривається годинною
        if not old or not old[1] or time.time() - old[0] > 5:
            _quotes[tk] = (time.time(), q, '')


def quote(sym):
    """{price, chg_pct, state, name, exchange} або None. Кеш QUOTE_TTL."""
    if not is_stock(sym):
        return None
    tk = yahoo_ticker(sym)
    now = time.time()
    with _lock:
        hit = _quotes.get(tk)
    if not (hit and now - hit[0] < (QUOTE_TTL if hit[1] else FAIL_TTL)):
        try:
            js = _chart(tk, '1m', '1d')
            bars, meta = parse_chart(js)
            with _lock:
                _quotes.pop(tk, None)
            _remember_meta(tk, meta, bars)
        except Exception as e:
            with _lock:
                _quotes[tk] = (now, None, str(e)[:120])
        with _lock:
            hit = _quotes.get(tk)
    q = hit[1] if hit else None
    if not q or not q.get('price'):
        return None
    out = dict(q)
    try:
        prev = float(q.get('prev') or 0)
        out['chg_pct'] = round((q['price'] / prev - 1) * 100, 2) if prev > 0 else None
    except (TypeError, ValueError):
        out['chg_pct'] = None
    out.update(session_state(q.get('meta'), now))
    out.pop('meta', None)
    return out


def last_price(sym):
    q = quote(sym)
    return float(q['price']) if q and q.get('price') else None


def quote_err(sym):
    with _lock:
        hit = _quotes.get(yahoo_ticker(sym))
    return (hit[2] if hit else '') or ''
