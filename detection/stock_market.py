"""💱 Forex, метали і 📊 індекси для кабінету інфосайту (вимога 21.12, друга / третя правка).

Індекси (NAS100, SPX500, US30, US2000, GER40/DE40/DAX, UK100, FRA40, EU50, JP225):
США і Японія — ф'ючерси CME (розклад Globex = як у металів), Європа — сам індекс
у години своєї біржі (`EXCH`). Шукаються за будь-яким синонімом (`IDX_ALIAS`).

Дослівно: «Мені потрібно щось такого типу [Forex у TradingView] і видали ці 10
активів [акції], додай наприклад золото і срібло». Акції США ПРИБРАНО: вкладка
Watchlist тепер Forex — валютні пари + метали.

ДЖЕРЕЛО — Yahoo Finance chart API (без ключа): пара → `EURUSD=X`; спотового
XAUUSD / XAGUSD Yahoo не віддає, тому метали = ф'ючерси COMEX (`GC=F` золото,
`SI=F` срібло, `PL=F` платина, `PA=F` паладій) — ціна близька до споту, але НЕ
дорівнює їй (контанго кілька доларів). Формат свічок — ТОЙ САМИЙ, що
`market_data.fetch_klines`, тож OB / VOB / FVG / структура рахуються тими самими
функціями. ⚠️ Обсягу в Forex Yahoo НЕ дає (0) — для пар обсяг / VOB-обсяг нульові.

Позначення — `<PAIR>.FX` (EURUSD.FX, XAUUSD.FX). Крапка свідомо: крипто-
нормалізація до назви з крапкою USDT не дописує, перевірка USDT-перпа її
відкидає — на біржу крипти актив не піде (імена `is_stock` / `stock_norm`
лишились історичні).

⏰ Сесії (Нью-Йорк, з переходом на літній час):
  Forex   — нд 17:00 → пт 17:00 безперервно;
  метали  — нд–чт 18:00 → наступного дня 17:00 (щоденна перерва 17:00–18:00);
  25.12 і 01.01 — ринок закритий з 17:00 попереднього дня до вечора свята.
⚠️ ЛИШЕ ТЕСТОВІ (paper) угоди і лише пари з котируванням у USD (XXXUSD): P&L
інших пар (USDJPY…) був би у валюті котирування, а не в доларах.
"""

import re
import threading
import time

SUFFIX = '.FX'
SRC = 'Yahoo Finance'

CCY = ('USD', 'EUR', 'GBP', 'JPY', 'CHF', 'AUD', 'CAD', 'NZD', 'SEK', 'NOK', 'DKK',
       'PLN', 'CZK', 'HUF', 'TRY', 'ZAR', 'MXN', 'SGD', 'HKD', 'CNH')
METALS = {'XAU': ('GC=F', 'Золото', 'COMEX GC'), 'XAG': ('SI=F', 'Срібло', 'COMEX SI'),
          'XPT': ('PL=F', 'Платина', 'NYMEX PL'), 'XPD': ('PA=F', 'Паладій', 'NYMEX PA')}
# перший показ Watchlist — золото, срібло і пари з котируванням у USD (по них можна торгувати)
TOP10 = ('XAUUSD', 'XAGUSD', 'EURUSD', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'NAS100', 'GER40')
CATALOG = {
    'XAUUSD': 'Золото (COMEX GC)', 'XAGUSD': 'Срібло (COMEX SI)',
    'XPTUSD': 'Платина (NYMEX PL)', 'XPDUSD': 'Паладій (NYMEX PA)',
    'EURUSD': 'EUR/USD', 'GBPUSD': 'GBP/USD', 'AUDUSD': 'AUD/USD', 'NZDUSD': 'NZD/USD',
    'USDJPY': 'USD/JPY', 'USDCHF': 'USD/CHF', 'USDCAD': 'USD/CAD',
    'EURGBP': 'EUR/GBP', 'EURJPY': 'EUR/JPY', 'GBPJPY': 'GBP/JPY', 'EURCHF': 'EUR/CHF',
    'AUDJPY': 'AUD/JPY', 'USDPLN': 'USD/PLN', 'USDTRY': 'USD/TRY',
}
HOLIDAYS = ((12, 25), (1, 1))

# 📊 21.12 (третя правка): ІНДЕКСИ — «NAS100 / GER40 / DE40 / DAX…» (вимога).
# ключ → (тикер Yahoo, назва, сесія, валюта котирування, TradingView, синоніми).
# США — ф'ючерси CME (торгуються майже цілодобово, як CFD-індекси брокерів);
# Європа — сам індекс (ф'ючерсів FDAX тощо Yahoo не віддає) у години своєї біржі.
INDICES = {
    'NAS100': ('NQ=F', 'Nasdaq 100 (CME NQ)', 'cme', 'USD', 'OANDA:NAS100USD',
               ('NAS100', 'US100', 'NDX', 'NASDAQ', 'NASDAQ100', 'USTEC', 'NQ', 'NAS100USD')),
    'SPX500': ('ES=F', 'S&P 500 (CME ES)', 'cme', 'USD', 'OANDA:SPX500USD',
               ('SPX500', 'US500', 'SPX', 'SP500', 'SNP500', 'ES', 'SPX500USD')),
    'US30': ('YM=F', 'Dow Jones 30 (CBOT YM)', 'cme', 'USD', 'OANDA:US30USD',
             ('US30', 'DJI', 'DOW', 'DOWJONES', 'DJ30', 'WS30', 'YM', 'US30USD')),
    'US2000': ('RTY=F', 'Russell 2000 (CME RTY)', 'cme', 'USD', 'OANDA:US2000USD',
               ('US2000', 'RUT', 'RUSSELL', 'RUSSELL2000', 'RTY', 'US2000USD')),
    'GER40': ('^GDAXI', 'DAX 40 (Xetra)', 'xetra', 'EUR', 'OANDA:DE30EUR',
              ('GER40', 'DE40', 'DAX', 'DAX40', 'GER30', 'DE30', 'GDAXI', 'DE30EUR', 'DE40EUR')),
    'UK100': ('^FTSE', 'FTSE 100 (LSE)', 'lse', 'GBP', 'OANDA:UK100GBP',
              ('UK100', 'FTSE', 'FTSE100', 'UKX', 'UK100GBP')),
    'FRA40': ('^FCHI', 'CAC 40 (Euronext Paris)', 'paris', 'EUR', 'OANDA:FR40EUR',
              ('FRA40', 'FR40', 'CAC', 'CAC40', 'FCHI', 'FR40EUR')),
    'EU50': ('^STOXX50E', 'Euro Stoxx 50', 'xetra', 'EUR', 'OANDA:EU50EUR',
             ('EU50', 'EUSTX50', 'STOXX50', 'SX5E', 'EUROSTOXX', 'EU50EUR')),
    'JP225': ('NIY=F', 'Nikkei 225 (CME NIY, JPY)', 'cme', 'JPY', 'OANDA:JP225USD',
              ('JP225', 'JPN225', 'NIKKEI', 'NIKKEI225', 'N225', 'NKY')),
}
IDX_ALIAS = {al: k for k, v in INDICES.items() for al in v[5]}
# години бірж (місцевий час) і свята, коли біржа зачинена
EXCH = {'xetra': ('Europe/Berlin', (9, 0), (17, 30), ((12, 24), (12, 25), (12, 26), (12, 31), (1, 1))),
        'lse': ('Europe/London', (8, 0), (16, 30), ((12, 25), (12, 26), (1, 1))),
        'paris': ('Europe/Paris', (9, 0), (17, 30), ((12, 24), (12, 25), (12, 26), (12, 31), (1, 1)))}

_PAIR_RE = re.compile(r'^[A-Z]{6}$')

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
def _pair_ok(p) -> bool:
    if not _PAIR_RE.match(p or ''):
        return False
    b, q = p[:3], p[3:]
    if b in METALS:
        return q == 'USD'
    return b in CCY and q in CCY and b != q


def _idx_ok(t) -> bool:
    return t in INDICES


def is_stock(sym) -> bool:
    """Історична назва: True для активу Forex / метал / індекс (`EURUSD.FX`, `NAS100.FX`)."""
    s = str(sym or '').upper()
    if not s.endswith(SUFFIX):
        return False
    t = s[:-len(SUFFIX)]
    return _pair_ok(t) or _idx_ok(t)


def is_index(sym) -> bool:
    return ticker_of(sym) in INDICES


def ticker_of(sym) -> str:
    s = str(sym or '').upper().strip()
    return s[:-len(SUFFIX)] if s.endswith(SUFFIX) else s


def stock_norm(x) -> str:
    """'eurusd' / 'EUR/USD' / 'OANDA:XAUUSD' / 'DAX' / 'DE40' / 'NAS100' → 'EURUSD.FX' /
    'GER40.FX' / 'NAS100.FX'; інакше ''."""
    s = str(x or '').upper().strip().replace(' ', '')
    if ':' in s:
        s = s.split(':', 1)[1]
    if s.endswith(SUFFIX):
        s = s[:-len(SUFFIX)]
    s = s.lstrip('^')
    for ch in ('/', '-', '_', '.', '&'):
        s = s.replace(ch, '')
    if s in IDX_ALIAS:
        return IDX_ALIAS[s] + SUFFIX
    if s in ('GOLD',):
        s = 'XAUUSD'
    if s in ('SILVER',):
        s = 'XAGUSD'
    return (s + SUFFIX) if _pair_ok(s) else ''


def kind_of(sym) -> str:
    """'metal' | 'fx' | 'cme' | 'xetra' | 'lse' | 'paris' | ''."""
    p = ticker_of(sym)
    if p in INDICES:
        return INDICES[p][2]
    if not _pair_ok(p):
        return ''
    return 'metal' if p[:3] in METALS else 'fx'


def quote_ccy(sym) -> str:
    p = ticker_of(sym)
    if p in INDICES:
        return INDICES[p][3]
    return p[3:] if _pair_ok(p) else ''


def usd_quoted(sym) -> bool:
    """Котирування в USD (P&L одразу в доларах) — лише по таких активах угоди."""
    return is_stock(sym) and quote_ccy(sym) == 'USD'


def yahoo_ticker(sym) -> str:
    p = ticker_of(sym)
    if p in INDICES:
        return INDICES[p][0]
    if p[:3] in METALS:
        return METALS[p[:3]][0]
    return p + '=X'


def tv_symbol(sym) -> str:
    p = ticker_of(sym)
    if p in INDICES:
        return INDICES[p][4]
    return 'OANDA:' + p


def name_of(sym) -> str:
    p = ticker_of(sym)
    if p in INDICES:
        return INDICES[p][1]
    return CATALOG.get(p) or (p[:3] + '/' + p[3:] if _pair_ok(p) else '')


def catalog():
    out = [{'symbol': t + SUFFIX, 'ticker': t, 'name': n, 'top': t in TOP10,
            'kind': kind_of(t + SUFFIX), 'tradable': t.endswith('USD')}
           for t, n in CATALOG.items()]
    out += [{'symbol': t + SUFFIX, 'ticker': t, 'name': v[1], 'top': t in TOP10,
             'kind': v[2], 'index': True, 'tradable': v[3] == 'USD',
             'aliases': list(v[5][:6]), 'tv': v[4]} for t, v in INDICES.items()]
    return out


def default_list():
    return [t + SUFFIX for t in TOP10]


def _ny():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo('America/New_York')
    except Exception:
        return None


def _windows(kind, now, ny):
    """Сесії (start, end) у межах ~±9 діб навколо now, без закриття на свята."""
    from datetime import datetime, timedelta
    if kind in EXCH:
        return _exch_windows(kind, now)
    if kind == 'cme':
        kind = 'metal'                           # CME Globex: той самий розклад, що метали
    d0 = datetime.fromtimestamp(now, ny).date() - timedelta(days=9)
    out = []
    for i in range(0, 20):
        day = d0 + timedelta(days=i)
        wd = day.weekday()                       # пн=0 … нд=6
        if kind == 'fx':
            if wd != 6:
                continue
            st = datetime(day.year, day.month, day.day, 17, 0, tzinfo=ny)
            fri = day + timedelta(days=5)
            en = datetime(fri.year, fri.month, fri.day, 17, 0, tzinfo=ny)
        else:
            if wd not in (6, 0, 1, 2, 3):
                continue
            st = datetime(day.year, day.month, day.day, 18, 0, tzinfo=ny)
            nx = day + timedelta(days=1)
            en = datetime(nx.year, nx.month, nx.day, 17, 0, tzinfo=ny)
        out.append((st.timestamp(), en.timestamp()))
    # свята: закрито з 17:00 попереднього дня до відкриття ввечері свята
    for i in range(0, 20):
        day = d0 + timedelta(days=i)
        if (day.month, day.day) not in HOLIDAYS:
            continue
        pv = day - timedelta(days=1)
        b0 = datetime(pv.year, pv.month, pv.day, 17, 0, tzinfo=ny).timestamp()
        b1 = datetime(day.year, day.month, day.day, 17 if kind == 'fx' else 18, 0,
                      tzinfo=ny).timestamp()
        cut = []
        for st, en in out:
            if en <= b0 or st >= b1:
                cut.append((st, en))
                continue
            if st < b0:
                cut.append((st, b0))
            if en > b1:
                cut.append((b1, en))
        out = cut
    return sorted(w for w in out if w[1] > w[0])


def _exch_windows(kind, now):
    """Сесії біржі (пн–пт, місцевий час, без свят біржі) у межах ±9 діб."""
    from datetime import datetime, timedelta
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(EXCH[kind][0])
    except Exception:
        return []
    _tz, (h0, m0), (h1, m1), hol = EXCH[kind]
    d0 = datetime.fromtimestamp(now, tz).date() - timedelta(days=9)
    out = []
    for i in range(0, 20):
        day = d0 + timedelta(days=i)
        if day.weekday() > 4 or (day.month, day.day) in hol:
            continue
        st = datetime(day.year, day.month, day.day, h0, m0, tzinfo=tz).timestamp()
        en = datetime(day.year, day.month, day.day, h1, m1, tzinfo=tz).timestamp()
        out.append((st, en))
    return out


def session_state(sym, now=None):
    """ЧИСТА: стан ринку за РОЗКЛАДОМ (не за даними джерела) → {state 'open'|'closed',
    open_at, close_at, next_open, weekend, holiday, kind}. Сторінка порівнює ці
    моменти з годинником ПК; сервер — з time.time()."""
    now = time.time() if now is None else float(now)
    kind = sym if sym in ('fx', 'metal', 'cme') or sym in EXCH else kind_of(sym)
    ny = _ny()
    if not kind or ny is None:
        return {'state': 'unknown', 'kind': kind}
    from datetime import datetime
    ws = _windows(kind, now, ny)
    d = datetime.fromtimestamp(now, ny)
    hol = (d.month, d.day) in HOLIDAYS
    if kind in EXCH:
        try:
            from zoneinfo import ZoneInfo
            d = datetime.fromtimestamp(now, ZoneInfo(EXCH[kind][0]))
        except Exception:
            pass
        hol = (d.month, d.day) in EXCH[kind][3]
    for i, (st, en) in enumerate(ws):
        if st <= now < en:
            nxt = ws[i + 1][0] if i + 1 < len(ws) else None
            return {'state': 'open', 'open_at': st, 'close_at': en, 'next_open': nxt,
                    'weekend': False, 'holiday': False, 'kind': kind}
    fut = [w for w in ws if w[0] > now]
    st, en = fut[0] if fut else (None, None)
    nxt = fut[1][0] if len(fut) > 1 else None
    if kind in EXCH:
        wk = d.weekday() >= 5 or (d.weekday() == 4 and (d.hour, d.minute) >= EXCH[kind][2])
    else:
        wk = d.weekday() == 5 or d.weekday() == 6 or (d.weekday() == 4 and d.hour >= 17)
    return {'state': 'closed', 'open_at': st, 'close_at': en, 'next_open': nxt,
            'weekend': bool(wk), 'holiday': bool(hol), 'kind': kind}


def next_open_ny(now=None, kind='fx'):
    st = session_state(kind, now)
    return st.get('open_at') if st.get('state') == 'closed' else st.get('next_open')


def parse_chart(js, group_h=0, keep_flat=False):
    """ЧИСТА: відповідь Yahoo chart → (свічки у форматі market_data, meta).
    `keep_flat` — Forex: обсягу немає ніколи, тож рівна свічка без обсягу легітимна."""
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
        if vol <= 0 and h == l and not keep_flat:
            continue                      # службова свічка ф'ючерса без угод
        tv = vol * c
        br = 0.6 if c > o else (0.4 if c < o else 0.5)
        out.append({'t': int(t) * 1000, 'o': o, 'h': max(h, o, c), 'l': min(l, o, c), 'p': c,
                    'q': vol, 'v': round(tv), 'b': round(tv * br), 's': round(tv * (1 - br))})
    if group_h:
        out = group_hours(out, group_h)
    return out, meta


def align_bars(bars, sec):
    """ЧИСТА: Yahoo дописує ЖИВУ точку з часом «зараз» (не на межі свічки) —
    вирівнюємо час на межу TF і зливаємо з поточною свічкою."""
    step = int(sec) * 1000
    out = []
    for b in bars or []:
        k = (b['t'] // step) * step
        if out and out[-1]['t'] == k:
            g = out[-1]
            g['h'] = max(g['h'], b['h']); g['l'] = min(g['l'], b['l']); g['p'] = b['p']
            for f in ('q', 'v', 'b', 's'):
                g[f] = g[f] + b[f]
        else:
            out.append(dict(b, t=k))
    return out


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
    """Свічки пари / металу у форматі market_data (найстаріші першими) або None."""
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
        bars, _meta = parse_chart(_chart(tk, yi, rng), grp, keep_flat=kind_of(sym) not in ('metal', 'cme'))
        if bars and tf != '1d':
            bars = align_bars(bars, {'5m': 300, '15m': 900, '1h': 3600, '4h': 14400}[tf])
        err = '' if bars else 'немає свічок'
        # ⚠️ котирування з цього запиту НЕ пишемо: chartPreviousClose тут — початок
        # діапазону (2 роки тому), і «зміна за добу» вийшла б брехливою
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
         'exchange': meta.get('fullExchangeName') or meta.get('exchangeName') or '',
         'currency': meta.get('currency') or 'USD'}
    with _lock:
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
            bars, meta = parse_chart(js, keep_flat=True)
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
    out.update(session_state(sym, now))
    out['name'] = name_of(sym) or out.get('name') or ''
    return out


def last_price(sym):
    q = quote(sym)
    return float(q['price']) if q and q.get('price') else None


def quote_err(sym):
    with _lock:
        hit = _quotes.get(yahoo_ticker(sym))
    return (hit[2] if hit else '') or ''
