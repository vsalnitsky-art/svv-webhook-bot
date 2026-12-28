"""🎢 ФАЗА ІМПУЛЬСУ (23.12) — етапи пампу монети: перед пампом → старт → памп →
виснаження (пік) → розворот. Працює ЛИШЕ з монетами «💰 Funding — моніторинг
дисбалансу» (уточнення користувача: «саме із Funding монетами, в процесі
Funding монітора»).

Вимога користувача дослівно: «відслідковувати моменти, етапи, коли монета перед
пампом, а коли на максимальному піку, пампі (тобто виснажена) і ось-ось вже
готова падати. Щоб ці етапи візуалізувати (не коли вже пізно, а перед самим,
самим його ймовірним початком) і просигналізувати завчасно ці моменти (в
телеграм користувачу, в кабінеті зробити тумблер для таких повідомлень).»

ЕТАПИ (`STAGES`):
  🟡 pre    — ПЕРЕД ПАМПОМ: волатильність стиснута, обсяг росте БЕЗ руху ціни
              (набір позиції), тиск покупців, вищі мінімуми, ціна під верхом
              24-год коробки. Сигнал — ДО пробою.
  🚀 ignite — СТАРТ: закрита 15m-свічка вище верху коробки з обсягом ≥ ×2.
  📈 pump   — ПАМП ІДЕ: від бази ≥ `PUMP_MIN_PCT`, ціна над EMA20 1h.
  🔥 exhaust— ВИСНАЖЕННЯ (пік): після пампу ціна біля максимуму, але ознаки
              кінця: RSI ≥ 75 / дивергенція, відрив від EMA20 ≥ 3 ATR,
              кульмінаційний обсяг, верхній ґніт, 15m-свічки без нового
              максимуму, тіла слабшають. Сигнал — ДО падіння.
  📉 drop   — РОЗВОРОТ: віддано ≥ 30% руху або закриття 15m під EMA20(15m)
              після виснаження.

⚠️ ЛИШЕ ПОКАЗ І ПОПЕРЕДЖЕННЯ: модуль угод не відкриває (тест-замок).
⚠️ Рахуємо ЛИШЕ ЗАКРИТІ свічки (живу відкидаємо) — сигнал не «зникає».
⚠️ Пороги стартові (не бектест) — тому кожен сигнал перевіряє ТІНЬ:
   pre / ignite — +`WIN_UP_PCT` раніше −`LOSE_PCT` за 24 год;
   exhaust — −`WIN_DN_PCT` раніше +`LOSE_PCT` за 12 год.
"""
import json
import threading
import time
from typing import Dict, List, Optional

STAGES = ('calm', 'pre', 'ignite', 'pump', 'exhaust', 'drop')
STAGE_UA = {'calm': 'спокій', 'pre': '🟡 перед пампом', 'ignite': '🚀 старт пампу',
            'pump': '📈 памп іде', 'exhaust': '🔥 виснаження — пік', 'drop': '📉 розворот'}
SIGNAL_STAGES = ('pre', 'ignite', 'exhaust')       # про них — Telegram

BOX_BARS = 24            # 24-год коробка (1h)
BASE_BARS = 48           # база пампу — мінімум за 48 год
PUMP_MIN_PCT = 8.0       # памп = рух від бази ≥ 8%
PRE_MAX_MOVE_PCT = 6.0   # «перед пампом» лише поки рух від бази < 6%
IGNITE_VOL_X = 2.0
IGNITE_MAX_MOVE_PCT = 14.0
EXH_NEAR_PEAK = 0.35     # виснаження — ціна віддала < 35% руху
DROP_GIVE = 0.30         # розворот — віддано ≥ 30% руху
STALL_BARS = 4           # 15m-свічок без нового максимуму
DROP_HOLD_SEC = 12 * 3600
WIN_UP_PCT, WIN_DN_PCT, LOSE_PCT = 5.0, 3.0, 3.0
PRE_HORIZON_SEC, EXH_HORIZON_SEC = 24 * 3600, 12 * 3600

DEFAULTS = {'enabled': True, 'min_pre': 65, 'min_exh': 65, 'ignite_tg': True, 'cooldown_h': 6}
DB_STATE = 'pump_phase_v1'
DB_SETTINGS = 'pump_phase_settings'


# ─── індикатори (ЧИСТІ) ───
def _f(b, k, d=0.0):
    try:
        return float(b.get(k) if b.get(k) is not None else d)
    except (TypeError, ValueError, AttributeError):
        return d


def _ohlcv(bars):
    o = [_f(b, 'o', _f(b, 'p')) for b in bars]
    h = [_f(b, 'h', _f(b, 'p')) for b in bars]
    lo = [_f(b, 'l', _f(b, 'p')) for b in bars]
    c = [_f(b, 'p', _f(b, 'c')) for b in bars]
    v = [_f(b, 'v') for b in bars]
    return o, h, lo, c, v


def ema(vals, n):
    out, k, e = [], 2.0 / (n + 1), None
    for x in vals:
        e = x if e is None else e + k * (x - e)
        out.append(e)
    return out


def atr(h, lo, c, n=14):
    out, a = [], None
    for i in range(len(c)):
        tr = h[i] - lo[i] if i == 0 else max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        out.append(a)
    return out


def rsi(c, n=14):
    out, ag, al = [None] * len(c), None, None
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        g, l_ = max(d, 0.0), max(-d, 0.0)
        if ag is None:
            if i >= n:
                ag = sum(max(c[j] - c[j - 1], 0) for j in range(1, n + 1)) / n
                al = sum(max(c[j - 1] - c[j], 0) for j in range(1, n + 1)) / n
            else:
                continue
        else:
            ag, al = (ag * (n - 1) + g) / n, (al * (n - 1) + l_) / n
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def _median(xs):
    xs = sorted(x for x in xs if x > 0)
    if not xs:
        return 0.0
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def _slope(ys):
    n = len(ys)
    if n < 3:
        return 0.0
    mx, my = (n - 1) / 2.0, sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0


def closed(bars, tf_sec, now):
    """ЧИСТА: лише закриті свічки (t — мс відкриття)."""
    out = []
    for b in bars or []:
        try:
            t = int(b.get('t') or 0)
        except (TypeError, ValueError, AttributeError):
            continue
        if t and (t / 1000.0 + tf_sec) <= now + 1:
            out.append(b)
    return out


# ─── «перед пампом» (ЧИСТА) ───
def prepump(b1) -> Optional[Dict]:
    """→ {score, parts[(key, pts, text)], move, box_hi, box_lo, ...} або None."""
    if len(b1 or []) < BASE_BARS + 30:
        return None
    o, h, lo, c, v = _ohlcv(b1)
    a = atr(h, lo, c)
    i = len(c) - 1
    A = a[i]
    if not A > 0 or not c[i] > 0:
        return None
    box_hi = max(h[i - BOX_BARS + 1:i + 1])
    box_lo = min(lo[i - BOX_BARS + 1:i + 1])
    base = min(lo[i - BASE_BARS + 1:i + 1])
    move = (c[i] - base) / base * 100 if base > 0 else 0.0
    atr_pct = [a[j] / c[j] for j in range(max(0, i - 200), i + 1) if c[j] > 0]
    rank = sum(1 for x in atr_pct if x <= A / c[i]) / len(atr_pct) if atr_pct else 0.5
    rng = (box_hi - box_lo) / A
    v6 = sum(v[i - 5:i + 1]) / 6.0
    med = _median(v[i - BASE_BARS - 5:i - 5])
    vx = v6 / med if med > 0 else 0.0
    drift = abs(c[i] - c[i - 6]) / A
    clv = []
    for j in range(i - 5, i + 1):
        r = h[j] - lo[j]
        clv.append((c[j] - lo[j]) / r if r > 0 else 0.5)
    clv_m = sum(clv) / len(clv)
    sv = sum(v[i - 11:i + 1])
    flow = sum((1 if c[j] > o[j] else -1 if c[j] < o[j] else 0) * v[j] for j in range(i - 11, i + 1)) / sv if sv > 0 else 0.0
    hl = _slope(lo[i - 11:i + 1]) / A
    top = (box_hi - c[i]) / A
    parts = []

    def add(k, pts, txt):
        parts.append((k, round(pts), txt))

    comp = (1 - min(1.0, rank / 0.5)) * 0.6 + max(0.0, min(1.0, (8 - rng) / 5)) * 0.4
    add('comp', 25 * comp, f'волатильність стиснута (ATR p{int(rank * 100)}, коробка {rng:.1f} ATR)')
    acc = max(0.0, min(1.0, (vx - 1.0) / 0.8)) * (1.0 if drift < 1.5 else 0.4)
    add('vol', 25 * acc, f'обсяг ×{vx:.2f} без руху ціни ({drift:.1f} ATR)')
    buy = max(0.0, min(1.0, (clv_m - 0.45) / 0.25)) * 0.5 + max(0.0, min(1.0, flow / 0.4)) * 0.5
    add('buy', 20 * buy, f'тиск покупців: закриття {clv_m * 100:.0f}% діапазону' if flow >= 0
        else f'закриття {clv_m * 100:.0f}% діапазону, потік продавців')
    add('hl', 15 * max(0.0, min(1.0, hl / 0.08)), 'вищі мінімуми' if hl > 0 else 'мінімуми не ростуть')
    add('top', 15 * max(0.0, min(1.0, (1.5 - top) / 1.5)), f'до верху коробки {top:.1f} ATR')
    score = sum(p[1] for p in parts)
    if move >= PRE_MAX_MOVE_PCT or c[i] > box_hi:
        score = 0                                   # уже пішла — це не «перед»
    return {'score': int(max(0, min(100, score))), 'parts': parts, 'move': round(move, 2),
            'box_hi': box_hi, 'box_lo': box_lo, 'base': base, 'atr': A, 'price': c[i],
            'vx': round(vx, 2), 'rank': round(rank, 2)}


# ─── «виснаження» (ЧИСТА) ───
def exhaustion(b1, b15) -> Optional[Dict]:
    """→ {score, parts, move, peak, give, ...} або None (пампу немає)."""
    if len(b1 or []) < BASE_BARS + 20:
        return None
    o, h, lo, c, v = _ohlcv(b1)
    a = atr(h, lo, c)
    e20 = ema(c, 20)
    r = rsi(c)
    i = len(c) - 1
    A = a[i]
    lo_w = lo[i - BASE_BARS + 1:i + 1]
    base = min(lo_w)
    bi = i - BASE_BARS + 1 + lo_w.index(base)
    if bi >= i or not base > 0 or not A > 0:
        return None
    peak = max(h[bi:i + 1])
    pi = bi + h[bi:i + 1].index(peak)
    move = (peak - base) / base * 100
    if move < PUMP_MIN_PCT:
        return {'score': 0, 'pumped': False, 'move': round(move, 2), 'peak': peak, 'base': base,
                'give': 0.0, 'parts': [], 'price': c[i]}
    give = (peak - c[i]) / (peak - base) if peak > base else 0.0
    parts = []

    def add(k, pts, txt):
        parts.append((k, round(pts), txt))

    rv = r[i] or 50
    rpk = max((x for x in r[bi:i + 1] if x is not None), default=rv)
    div = pi == i and rv < rpk - 5 or pi < i and (r[pi] or 50) < rpk - 5
    add('rsi', 20 * max(0.0, min(1.0, (rpk - 68) / 14)), f'RSI 1h до {rpk:.0f}' + (' · дивергенція' if div else ''))
    if div:
        parts[-1] = ('rsi', min(20, parts[-1][1] + 8), parts[-1][2])
    ext = (max(h[max(bi, i - 3):i + 1]) - e20[i]) / A
    add('ext', 20 * max(0.0, min(1.0, (ext - 1.5) / 2.0)), f'відрив від EMA20 {max(0.0, ext):.1f} ATR')
    med = _median(v[max(0, bi - 48):bi + 1]) or _median(v[:bi + 1])
    vmax = max(v[max(bi, i - 6):i + 1]) if med > 0 else 0
    vx = vmax / med if med > 0 else 0.0
    add('vol', 20 * max(0.0, min(1.0, (vx - 1.8) / 2.2)), f'кульмінаційний обсяг ×{vx:.1f}')
    wick = 0.0
    for j in range(max(bi, i - 2), i + 1):
        rg = h[j] - lo[j]
        if rg > 0:
            wick = max(wick, (h[j] - max(o[j], c[j])) / rg)
    add('wick', 15 * max(0.0, min(1.0, (wick - 0.2) / 0.35)), f'верхній ґніт {wick * 100:.0f}% свічки')
    stall = 0
    if b15:
        h15 = [_f(b, 'h', _f(b, 'p')) for b in b15]
        top15 = max(h15)
        k = len(h15) - 1 - h15[::-1].index(top15)
        stall = len(h15) - 1 - k
    add('stall', 15 * max(0.0, min(1.0, stall / (STALL_BARS * 2.0))), f'{stall} св. 15m без нового максимуму')
    bodies = [abs(c[j] - o[j]) for j in range(i - 2, i + 1)]
    fade = bodies[0] > bodies[1] > bodies[2] or c[i] < o[i]
    add('fade', 10 if fade else 0, 'тіла свічок слабшають' if fade else 'тіла ще сильні')
    score = sum(p[1] for p in parts)
    if give > EXH_NEAR_PEAK:
        score = 0                                   # уже падає — це не «перед»
    return {'score': int(max(0, min(100, score))), 'pumped': True, 'parts': parts,
            'move': round(move, 2), 'peak': peak, 'base': base, 'give': round(give, 3),
            'price': c[i], 'rsi': round(rv, 1), 'ext': round(ext, 2), 'stall': stall,
            'peak_t': int(_f(b1[pi], 't')), 'above_ema': c[i] > e20[i]}


def ignition(b1, b15) -> Optional[Dict]:
    """ЧИСТА: остання закрита 15m — вище верху 24-год коробки з обсягом ≥ ×2."""
    if len(b1 or []) < BOX_BARS + 2 or len(b15 or []) < 30:
        return None
    _, h, lo, c, _ = _ohlcv(b1)
    box_hi = max(h[-BOX_BARS - 1:-1])
    base = min(lo[-BASE_BARS:])
    _, h15, l15, c15, v15 = _ohlcv(b15)
    med = _median(v15[-49:-1])
    vx = v15[-1] / med if med > 0 else 0.0
    move = (c15[-1] - base) / base * 100 if base > 0 else 0.0
    ok = c15[-1] > box_hi and c15[-2] <= box_hi * 1.003 and vx >= IGNITE_VOL_X and move < IGNITE_MAX_MOVE_PCT
    return {'ok': bool(ok), 'vx': round(vx, 2), 'box_hi': box_hi, 'move': round(move, 2),
            't': int(_f(b15[-1], 't'))}


def classify(b1, b15) -> Dict:
    """ЧИСТА: поточний етап за закритими свічками."""
    pre = prepump(b1) or {}
    exh = exhaustion(b1, b15) or {}
    ign = ignition(b1, b15) or {}
    stage = 'calm'
    if exh.get('pumped'):
        give = exh.get('give') or 0
        if give >= DROP_GIVE:
            stage = 'drop'
        elif exh.get('score', 0) > 0 and exh['score'] >= 50:
            stage = 'exhaust'
        else:
            stage = 'pump'
    elif ign.get('ok'):
        stage = 'ignite'
    elif pre.get('score', 0) >= 50:
        stage = 'pre'
    price = exh.get('price') or pre.get('price')
    return {'stage': stage, 'pre': pre.get('score', 0), 'exh': exh.get('score', 0),
            'pre_parts': pre.get('parts') or [], 'exh_parts': exh.get('parts') or [],
            'move': exh.get('move', pre.get('move', 0.0)), 'give': exh.get('give', 0.0),
            'peak': exh.get('peak'), 'base': exh.get('base', pre.get('base')),
            'box_hi': pre.get('box_hi'), 'price': price, 'ign': ign}


ORDER = {s: i for i, s in enumerate(STAGES)}


def step(st, cls, now, s=None) -> (Dict, List[Dict]):
    """ЧИСТА: стан монети + новий розрахунок → (стан, події-сигнали).
    Етап іде лише ВПЕРЕД у межах епізоду (calm → pre → ignite → pump → exhaust
    → drop); назад — лише в «calm» (епізод скинуто). Після drop — пауза 12 год."""
    s = dict(DEFAULTS, **(s or {}))
    first = not st                    # перший показ монети (рестарт, нова) — тиха база
    st = dict(st or {'stage': 'calm', 'times': {}})
    st.setdefault('times', {})
    cur, new = st.get('stage', 'calm'), cls.get('stage', 'calm')
    ev = []
    if cur == 'drop' and now - (st['times'].get('drop') or now) < DROP_HOLD_SEC:
        new = 'drop'
    if new == 'calm' and cur != 'calm':
        st = {'stage': 'calm', 'times': {}, 'sent': st.get('sent') or {}}
        cur = 'calm'
    elif ORDER.get(new, 0) > ORDER.get(cur, 0) or (new == 'pre' and cur == 'calm'):
        st['stage'] = new
        st['times'][new] = now
        thr = {'pre': s['min_pre'], 'exhaust': s['min_exh']}.get(new)
        val = {'pre': cls.get('pre'), 'exhaust': cls.get('exh')}.get(new)
        if not first and new in SIGNAL_STAGES and (thr is None or (val or 0) >= thr):
            if new != 'ignite' or s.get('ignite_tg', True):
                ev.append({'stage': new, 't': now, 'price': cls.get('price'),
                           'score': val, 'move': cls.get('move')})
    elif new == 'pump' and cur == 'exhaust' and (cls.get('exh') or 0) < 30:
        pass                                            # тримаємо пік, ще не розворот
    st['last'] = {k: cls.get(k) for k in ('pre', 'exh', 'move', 'give', 'peak', 'base', 'price', 'box_hi')}
    st['pre_parts'], st['exh_parts'] = cls.get('pre_parts'), cls.get('exh_parts')
    st['seen'] = now
    return st, ev


def outcome(sig, bars_after, now) -> Optional[str]:
    """ЧИСТА: тінь сигналу → 'win' | 'loss' | 'flat' | None (ще йде)."""
    px = sig.get('price') or 0
    if not px > 0:
        return 'flat'
    up = sig['stage'] in ('pre', 'ignite')
    horizon = PRE_HORIZON_SEC if up else EXH_HORIZON_SEC
    win = px * (1 + WIN_UP_PCT / 100) if up else px * (1 - WIN_DN_PCT / 100)
    lose = px * (1 - LOSE_PCT / 100) if up else px * (1 + LOSE_PCT / 100)
    for b in bars_after or []:
        t = _f(b, 't') / 1000.0
        if t < sig['t']:
            continue
        if t > sig['t'] + horizon:
            break
        hi, lo = _f(b, 'h'), _f(b, 'l')
        hit_w = hi >= win if up else lo <= win
        hit_l = lo <= lose if up else hi >= lose
        if hit_l:
            return 'loss'
        if hit_w:
            return 'win'
    return 'flat' if now > sig['t'] + horizon else None


def shadow_stats(log) -> Dict:
    out = {}
    for k in SIGNAL_STAGES:
        rs = [x for x in log or [] if x.get('stage') == k and x.get('res') in ('win', 'loss', 'flat')]
        wl = [x for x in rs if x['res'] in ('win', 'loss')]
        out[k] = {'n': len(rs), 'win': sum(1 for x in rs if x['res'] == 'win'),
                  'loss': sum(1 for x in rs if x['res'] == 'loss'),
                  'win_pct': round(100.0 * sum(1 for x in wl if x['res'] == 'win') / len(wl), 1) if wl else None,
                  'open': sum(1 for x in log or [] if x.get('stage') == k and not x.get('res'))}
    return out


def _px(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '—'
    return f'{v:.6g}' if v < 1 else f'{v:,.4f}'.rstrip('0').rstrip('.') if v < 1000 else f'{v:,.2f}'


def tg_text(sym, ev, row=None) -> str:
    """ЧИСТА: коротке повідомлення в Telegram (без сум $)."""
    S = str(sym).upper()
    k = ev.get('stage')
    head = {'pre': '🟡 <b>ПЕРЕД ПАМПОМ</b>', 'ignite': '🚀 <b>СТАРТ ПАМПУ</b>',
            'exhaust': '🔥 <b>ВИСНАЖЕННЯ — ПІК ПАМПУ</b>'}.get(k, STAGE_UA.get(k, k))
    lines = [f'🎢 {head} · #{S}', f'💵 Ціна: <code>{_px(ev.get("price"))}</code>']
    if k == 'pre':
        lines.append(f'📊 Готовність до пампу: <b>{int(ev.get("score") or 0)}%</b>')
        lines.append('⚡ Стиснення + набір позиції — рух може початись найближчим часом')
    elif k == 'ignite':
        lines.append(f'📈 Пробій 24-год коробки з обсягом · <b>{float(ev.get("move") or 0):+.1f}%</b>')
    elif k == 'exhaust':
        lines.append(f'📊 Виснаження: <b>{int(ev.get("score") or 0)}%</b> · <b>{float(ev.get("move") or 0):+.1f}%</b>')
        lines.append('⚠️ Ознаки кінця руху — ризик розвороту вниз')
    lines.append('<i>Не торгова рекомендація — попередження про етап руху.</i>')
    return '\n'.join(lines)


# ─── рушій ───
def _default_fetch(sym, tf, limit):
    from detection.market_data import get_market_data
    return get_market_data().fetch_klines(sym, limit=limit, interval=tf)


def _default_universe(s):
    """🎢 23.12 (уточнення): Фаза імпульсу працює ЛИШЕ з монетами «💰 Funding —
    моніторинг дисбалансу». 28.12: УСІ монети 💰 Funding Rate Scanner — ще до
    моніторингу, щоб памп було видно до порогу таблиці."""
    try:
        from detection.funding_watch import get_funding_watch
        fw = get_funding_watch()
        if fw is None or not fw.is_enabled():
            return []
        src = getattr(fw, 'pump_symbols', None) or fw.symbols   # 28.12: усі монети сканера
        return [str(x).upper() for x in (src() or []) if x and not str(x).upper().endswith('.FX')]
    except Exception:
        return []


def _default_send(chats_text):
    try:
        from web import tg_outbox      # 👥 23.12: спільна черга — рушій не чекає Telegram
    except Exception:
        return 0
    n = 0
    for chat, text in chats_text:
        try:
            if tg_outbox.send(chat, text):
                n += 1
        except Exception:
            pass
    return n


def _default_subscribers():
    try:
        from web.auth import info_pump_subscribers
        return info_pump_subscribers()
    except Exception:
        return []


class PumpRadar:
    TICK_SEC = 20
    WORKERS = 8
    MAX_COINS = 120
    LOG_MAX = 800

    def __init__(self, db=None, fetch=None, universe=None, send=None, subscribers=None, log_activity=None):
        self.db = db
        self._fetch = fetch or _default_fetch
        self._universe = universe or _default_universe
        self._send = send or _default_send
        self._subs = subscribers or _default_subscribers
        self._log_act = log_activity
        self._lock = threading.Lock()
        self._rows: Dict[str, Dict] = {}
        self._log: List[Dict] = []
        self._b1: Dict[str, tuple] = {}
        self._mark15 = 0
        self._stats = {'pass': 0, 'at': 0, 'coins': 0, 'errors': {}, 'sent': 0}
        self.settings = dict(DEFAULTS)
        self._load()

    # БД
    def _load(self):
        if self.db is None:
            return
        try:
            s = self.db.get_setting(DB_SETTINGS, None)
            if isinstance(s, str):
                s = json.loads(s)
            if isinstance(s, dict):
                self.settings.update({k: s[k] for k in DEFAULTS if k in s})
            st = self.db.get_setting(DB_STATE, None)
            if isinstance(st, str):
                st = json.loads(st)
            if isinstance(st, dict):
                self._rows = st.get('rows') or {}
                self._log = st.get('log') or []
        except Exception as e:
            print(f'[PUMP] load: {e}')

    def _persist(self):
        if self.db is None:
            return
        try:
            with self._lock:
                blob = {'rows': self._rows, 'log': self._log[-self.LOG_MAX:]}
            self.db.set_setting(DB_STATE, blob)
        except Exception as e:
            print(f'[PUMP] persist: {e}')

    def update_settings(self, d) -> Dict:
        d = d or {}
        s = dict(self.settings)
        for k in ('enabled', 'ignite_tg'):
            if k in d:
                s[k] = bool(d[k])
        for k, lo_, hi_ in (('min_pre', 40, 95), ('min_exh', 40, 95), ('cooldown_h', 1, 48)):
            if k in d:
                try:
                    s[k] = int(max(lo_, min(hi_, float(d[k]))))
                except (TypeError, ValueError):
                    pass
        self.settings = s
        if self.db is not None:
            try:
                self.db.set_setting(DB_SETTINGS, s)
            except Exception:
                pass
        return s

    # такт
    def _bars(self, S, now):
        c1 = self._b1.get(S)
        mark1 = int(now // 3600)
        if not c1 or c1[0] != mark1:
            b1 = closed(self._fetch(S, '1h', 300) or [], 3600, now)
            self._b1[S] = (mark1, b1)
        else:
            b1 = c1[1]
        b15 = closed(self._fetch(S, '15m', 200) or [], 900, now)
        return b1, b15

    def tick(self, now=None, force=False):
        now = time.time() if now is None else now
        if not self.settings.get('enabled'):
            return []
        mark = int(now // 900)
        if not force and (mark == self._mark15 or now - mark * 900 < 8):
            return []
        self._mark15 = mark
        syms = self._universe(self.settings)[:self.MAX_COINS]
        with self._lock:
            syms += [S for S, r in self._rows.items() if r.get('stage') not in ('calm', None) and S not in syms]
        res = {}
        errs = {}

        def one(S):
            try:
                res[S] = self._bars(S, now)
            except Exception as e:
                errs[S] = str(e)[:120]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.WORKERS) as ex:
            list(ex.map(one, syms))
        events = []
        with self._lock:
            keep = set(syms)
            for S, (b1, b15) in res.items():
                try:
                    cls = classify(b1, b15)
                    st, ev = step(self._rows.get(S), cls, now, self.settings)
                    self._rows[S] = st
                    for e in ev:
                        e['symbol'] = S
                        if self._cooldown_ok(S, e, now):
                            self._log.append(dict(e))
                            events.append((S, e, st))
                    for x in self._log:
                        if x.get('symbol') == S and not x.get('res'):
                            r = outcome(x, b1, now)
                            if r:
                                x['res'] = r
                except Exception as e:
                    errs[S] = str(e)[:120]
            for S in list(self._rows):
                if S not in keep and self._rows[S].get('stage') == 'calm':
                    self._rows.pop(S, None)
            self._log = self._log[-self.LOG_MAX:]
            self._stats.update({'pass': self._stats['pass'] + 1, 'at': now, 'coins': len(res), 'errors': errs})
        self._deliver(events)
        self._persist()
        return events

    def _cooldown_ok(self, S, e, now):
        cd = float(self.settings.get('cooldown_h', 6)) * 3600
        for x in reversed(self._log):
            if x.get('symbol') == S and x.get('stage') == e['stage']:
                return now - x.get('t', 0) >= cd
        return True

    def _deliver(self, events):
        if not events:
            return
        chats = list(self._subs() or [])
        for S, e, st in events:
            txt = tg_text(S, e, st)
            if self._log_act:
                try:
                    side = 'SHORT' if e['stage'] == 'exhaust' else 'LONG'
                    self._log_act(S, 'pump', f"{STAGE_UA.get(e['stage'])} · бал {int(e.get('score') or 0)} · "
                                  f"рух від бази {float(e.get('move') or 0):+.1f}% · ціна {_px(e.get('price'))}",
                                  side=side, source='PUMP',
                                  extra={'stage': e['stage'], 'score': e.get('score'), 'price': e.get('price')})
                except Exception:
                    pass
            if chats:
                self._stats['sent'] += self._send([(c, txt) for c in chats])

    def run_forever(self):
        while True:
            try:
                self.tick()
            except Exception as e:
                print(f'[PUMP] tick: {e}')
            time.sleep(self.TICK_SEC)

    def view(self, symbols=None) -> Dict[str, Dict]:
        """Стислий етап монет для таблиць Funding-монітора (лише памʼять)."""
        want = {str(x).upper() for x in symbols} if symbols else None
        out = {}
        with self._lock:
            for S, r in self._rows.items():
                if want is not None and S not in want:
                    continue
                L = r.get('last') or {}
                out[S] = {'stage': r.get('stage') or 'calm', 'times': dict(r.get('times') or {}),
                          'pre': L.get('pre'), 'exh': L.get('exh'), 'move': L.get('move'), 'give': L.get('give'),
                          'parts': [p[2] for p in sorted((r.get('exh_parts') if r.get('stage') in ('pump', 'exhaust', 'drop')
                                                          else r.get('pre_parts')) or [], key=lambda p: -p[1])[:3] if p[1] > 0]}
        return out

    def state(self, now=None) -> Dict:
        now = time.time() if now is None else now
        with self._lock:
            rows = []
            for S, r in self._rows.items():
                if r.get('stage') in (None, 'calm'):
                    continue
                L = r.get('last') or {}
                rows.append({'symbol': S, 'stage': r['stage'], 'times': dict(r.get('times') or {}),
                             'pre': L.get('pre'), 'exh': L.get('exh'), 'move': L.get('move'),
                             'give': L.get('give'), 'peak': L.get('peak'), 'base': L.get('base'),
                             'price': L.get('price'), 'box_hi': L.get('box_hi'),
                             'pre_parts': r.get('pre_parts') or [], 'exh_parts': r.get('exh_parts') or []})
            pri = {'exhaust': 0, 'pre': 1, 'ignite': 2, 'pump': 3, 'drop': 4}
            rows.sort(key=lambda x: (pri.get(x['stage'], 9), -(x['exh'] if x['stage'] == 'exhaust' else x['pre'] or 0)))
            return {'ok': True, 'enabled': bool(self.settings.get('enabled')), 'settings': dict(self.settings),
                    'rows': rows, 'stats': dict(self._stats), 'shadow': shadow_stats(self._log),
                    'signals': list(reversed(self._log[-30:])), 'ts': now}


_instance: Optional[PumpRadar] = None


def get_pump_radar() -> Optional[PumpRadar]:
    return _instance


def init_pump_radar(db=None, start=True) -> PumpRadar:
    global _instance
    if _instance is None:
        try:
            from detection.activity_log import log_activity as la
        except Exception:
            la = None
        _instance = PumpRadar(db=db, log_activity=la)
        if start:
            threading.Thread(target=_instance.run_forever, name='pump-radar', daemon=True).start()
    return _instance
