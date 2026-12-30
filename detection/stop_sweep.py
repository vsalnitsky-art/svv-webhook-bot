"""🪤 ВИНОС СТОПУ: тінь і правило «стоп за ліквідністю» (30.12).

Кейс ZRXUSDT 30.12: LONG, стоп 0.06306 стояв рівно під очевидним рівнем —
ґніт зібрав стопи до ~0.0623, ціна повернулась і пішла вище TP-2.

ЧИСТІ функції (жодного I/O):
  • `liq_stop`   — ВАРІАНТ 3, ДІЄ: стоп не НА ліквідності, а ЗА нею —
                   min(рівень OB, найближчий свінг-мінімум біля нього) − k·ATR;
  • `new` / `evaluate` — ТІНЬ для КОЖНОЇ угоди бота, закритої стопом:
      m1 — повторний вхід: за ≤ RECLAIM_BARS закритих 15m від свічки стопу
           закриття повернулось за рівень стопу → вхід за цим закриттям, стоп
           під мінімумом виносу − 0.1·ATR, ціль — початкова ціль угоди (або 2R);
      m2 — стоп за закриттям 15m з запасом ATR_K·ATR: чи пережила б угода винос;
  • `reclaim_event` — свіжий повторний вхід (для E4 «Spring власної угоди»);
  • `memory_case` — завершений запис → випадок пам'яті ШІ (kind 'sweep').
"""
from typing import Dict, List, Optional

TF_SEC = 900
RECLAIM_BARS = 3          # повернення за рівень — у свічці стопу або двох наступних
ATR_K = 0.3               # m2: запас стопу за закриттям, × ATR 15m
LIQ_K = 0.3               # варіант 3: запас за ліквідністю, × ATR 15m
LIQ_LOOK = 48             # свічок 15m для пошуку свінгів (12 год)
REENTRY_BUF = 0.1         # стоп повторного входу під мінімумом виносу, × ATR
HOLD_SEC = 24 * 3600
FEE_PCT = 0.11            # раунд-трип комісія, % ціни
FRESH_SEC = 20 * 60       # повторний вхід «свіжий» ≤ 20 хв після закриття свічки
# Історія бірж 30.12 (8 534 стопи, 136 монет, рік): повторний вхід, коли свічка стопу
# ЗАКРИЛАСЬ за рівнем, а повернула ціну наступна → +0.25 % (n 1579, усі 4 квартали в
# плюсі); повернення ґнотом у тій самій свічці → −0.09 % (усі 4 квартали в мінусі).
E4_NEED_CLOSE = True
JOURNAL_MAX = 800
STOP_REASONS = ('manual_sl', 'stop_loss', 'xex_stop')


def _f(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _bt(b) -> float:
    t = _f(b.get('t') if isinstance(b, dict) else None) or 0.0
    return t / 1000.0 if t > 1e11 else t


def _hlc(b):
    return _f(b.get('h')), _f(b.get('l')), _f(b.get('p') if b.get('p') is not None else b.get('c'))


def atr(bars: List[Dict], n: int = 14) -> Optional[float]:
    tr, prev = [], None
    for b in bars:
        h, lo, c = _hlc(b)
        if h is None or lo is None or c is None:
            continue
        tr.append(max(h - lo, abs(h - prev), abs(lo - prev)) if prev is not None else h - lo)
        prev = c
    tr = tr[-n:]
    return sum(tr) / len(tr) if tr else None


def is_stop_close(closed: Dict) -> bool:
    """Угоду закрив саме стоп (а не беззбиток / трейл / фіксація)."""
    if str(closed.get('reason') or '') not in STOP_REASONS:
        return False
    return str(closed.get('sl_kind') or '') not in ('be', 'trail')


# ── ВАРІАНТ 3: стоп за ліквідністю ────────────────────────────────────────
def swing_points(bars: List[Dict], side: str, n: int = 2) -> List[float]:
    """Свінг-мінімуми (LONG) / максимуми (SHORT) — фрактал n свічок з кожного боку."""
    out = []
    for i in range(n, len(bars) - n):
        h, lo, _ = _hlc(bars[i])
        if h is None or lo is None:
            continue
        win = bars[i - n:i] + bars[i + 1:i + 1 + n]
        if side == 'LONG' and all((_f(b.get('l')) or 0) > lo for b in win):
            out.append(lo)
        if side == 'SHORT' and all((_f(b.get('h')) or 0) < h for b in win):
            out.append(h)
    return out


def liq_stop(side: str, level, price, bars: List[Dict], k: float = LIQ_K) -> Dict:
    """→ {level, base, swing, atr, moved_pct}. Рівень OB зсувається ЗА найближчий
    свінг (де стоять чужі стопи), що лежить не далі 1·ATR за рівнем, і ще на k·ATR.
    Немає свічок / ATR → рівень без змін (moved_pct 0)."""
    sd = str(side or '').upper()
    lv, px = _f(level), _f(price)
    out = {'level': lv, 'base': lv, 'swing': None, 'atr': None, 'moved_pct': 0.0}
    if lv is None or not px or sd not in ('LONG', 'SHORT') or not bars:
        return out
    rows = bars[-LIQ_LOOK:]
    a = atr(rows)
    if not a or k <= 0:
        return out
    out['atr'] = a
    base = lv
    sw = [s for s in swing_points(rows, sd)
          if (sd == 'LONG' and s < px and s >= lv - a) or (sd == 'SHORT' and s > px and s <= lv + a)]
    if sw:
        near = max(sw) if sd == 'LONG' else min(sw)       # найближчий до ціни
        far = min(near, lv) if sd == 'LONG' else max(near, lv)
        out['swing'] = near
        base = far
    new = base - k * a if sd == 'LONG' else base + k * a
    out['base'] = base
    out['level'] = new
    out['moved_pct'] = round(abs(new - lv) / px * 100.0, 4)
    return out


# ── ТІНЬ ──────────────────────────────────────────────────────────────────
def new(symbol: str, side: str, entry, stop, exit_px, t_exit, target=None, meta=None) -> Optional[Dict]:
    sd = str(side or '').upper()
    e, s, x, t = _f(entry), _f(stop), _f(exit_px), _f(t_exit)
    if sd not in ('LONG', 'SHORT') or not e or not s or not t:
        return None
    if (sd == 'LONG' and s >= e) or (sd == 'SHORT' and s <= e):
        return None
    tg = _f(target)
    if tg is not None and ((sd == 'LONG' and tg <= e) or (sd == 'SHORT' and tg >= e)):
        tg = None
    if tg is None:
        tg = e + 2 * (e - s) if sd == 'LONG' else e - 2 * (s - e)
    return {'symbol': str(symbol).upper(), 'side': sd, 'entry': e, 'stop': s,
            'exit': x or s, 't0': t, 'target': tg, 'meta': dict(meta or {}),
            'm1': {'state': 'wait'}, 'm2': {'state': 'open'}, 'done': False,
            'post': {'mfe': 0.0, 'mae': 0.0}, 'checked': 0}


def _pct(sd, a, b):
    return (b / a - 1.0) * 100.0 * (1 if sd == 'LONG' else -1)


def evaluate(rec: Dict, bars: List[Dict], now: float) -> Dict:
    """Проганяє закриті 15m-свічки від свічки стопу. Ідемпотентно (рахує заново)."""
    sd, e, s, t0 = rec['side'], rec['entry'], rec['stop'], rec['t0']
    sg = 1 if sd == 'LONG' else -1
    closed = [b for b in bars if _bt(b) + TF_SEC <= now]
    pre = [b for b in closed if _bt(b) + TF_SEC <= t0]
    aft = [b for b in closed if _bt(b) + TF_SEC > t0 and _bt(b) <= t0 + HOLD_SEC]
    a = atr(pre[-30:]) or atr(closed[-30:])
    if not a:
        return rec
    rec['atr'] = a
    rec['atr_pct'] = round(a / e * 100.0, 4)
    m1 = {'state': 'wait'}
    m2 = {'state': 'open'}
    lvl2 = s - sg * ATR_K * a
    sweep = None
    mfe = mae = 0.0
    for i, b in enumerate(aft):
        h, lo, c = _hlc(b)
        if h is None or lo is None or c is None:
            continue
        fav, adv = (h, lo) if sd == 'LONG' else (lo, h)
        mfe = max(mfe, _pct(sd, e, fav))
        mae = min(mae, _pct(sd, e, adv))
        ext = adv
        sweep = ext if sweep is None else (min(sweep, ext) if sd == 'LONG' else max(sweep, ext))
        # m2 — стоп за закриттям із запасом
        if m2['state'] == 'open':
            if (sd == 'LONG' and c < lvl2) or (sd == 'SHORT' and c > lvl2):
                m2 = {'state': 'stopped', 'pnl': round(_pct(sd, e, c) - FEE_PCT, 4), 't': _bt(b) + TF_SEC}
            elif (sd == 'LONG' and h >= rec['target']) or (sd == 'SHORT' and lo <= rec['target']):
                m2 = {'state': 'target', 'pnl': round(_pct(sd, e, rec['target']) - FEE_PCT, 4),
                      't': _bt(b) + TF_SEC}
        # m1 — повторний вхід
        if m1['state'] == 'wait':
            if i < RECLAIM_BARS and ((sd == 'LONG' and c > s) or (sd == 'SHORT' and c < s)):
                e1 = c
                st1 = sweep - sg * REENTRY_BUF * a
                tg1 = rec['target']
                if (sd == 'LONG' and tg1 <= e1) or (sd == 'SHORT' and tg1 >= e1):
                    tg1 = e1 + sg * 2 * abs(e1 - st1)
                m1 = {'state': 'open', 'entry': e1, 'stop': st1, 'target': tg1,
                      't': _bt(b) + TF_SEC, 'sweep': sweep, 'idx': i, 'closed_beyond': i >= 1,
                      'depth_atr': round(abs(sweep - s) / a, 3),
                      'risk_pct': round(abs(e1 - st1) / e1 * 100.0, 4)}
                continue
            if i >= RECLAIM_BARS - 1:
                m1 = {'state': 'none', 'sweep': sweep}
        elif m1['state'] == 'open':
            if (sd == 'LONG' and lo <= m1['stop']) or (sd == 'SHORT' and h >= m1['stop']):
                m1.update(state='loss', pnl=round(_pct(sd, m1['entry'], m1['stop']) - FEE_PCT, 4),
                          t_end=_bt(b) + TF_SEC)
            elif (sd == 'LONG' and h >= m1['target']) or (sd == 'SHORT' and lo <= m1['target']):
                m1.update(state='win', pnl=round(_pct(sd, m1['entry'], m1['target']) - FEE_PCT, 4),
                          t_end=_bt(b) + TF_SEC)
    end = now >= t0 + HOLD_SEC
    last_c = _hlc(aft[-1])[2] if aft else None
    if end and last_c is not None:
        if m2['state'] == 'open':
            m2 = {'state': 'time', 'pnl': round(_pct(sd, e, last_c) - FEE_PCT, 4), 't': t0 + HOLD_SEC}
        if m1['state'] == 'open':
            m1.update(state='time', pnl=round(_pct(sd, m1['entry'], last_c) - FEE_PCT, 4), t_end=t0 + HOLD_SEC)
        if m1['state'] == 'wait':
            m1 = {'state': 'none', 'sweep': sweep}
    rec['m1'], rec['m2'] = m1, m2
    rec['post'] = {'mfe': round(mfe, 4), 'mae': round(mae, 4)}
    rec['checked'] = now
    rec['done'] = (m1['state'] in ('none', 'win', 'loss', 'time')
                   and m2['state'] in ('stopped', 'target', 'time')) or end
    rec['verdict'] = verdict(rec)
    return rec


def verdict(rec: Dict) -> str:
    """'sweep' — винос (ціна повернулась і дійшла до цілі), 'break' — справжній
    злам (повернення немає або повторний вхід теж вибило), 'open' — ще невідомо."""
    m1, m2 = rec.get('m1') or {}, rec.get('m2') or {}
    if m1.get('state') == 'win' or m2.get('state') == 'target':
        return 'sweep'
    if m1.get('state') in ('none', 'loss') and m2.get('state') in ('stopped', 'time'):
        return 'break'
    if rec.get('done'):
        return 'flat'
    return 'open'


def reclaim_event(rec: Dict, now: float) -> Optional[Dict]:
    """Свіжий повторний вхід → план для E4 (раз на запис, позначка `e4`)."""
    m1 = rec.get('m1') or {}
    if rec.get('e4') or m1.get('state') != 'open':
        return None
    if now - float(m1.get('t') or 0) > FRESH_SEC:
        return None
    if E4_NEED_CLOSE and not m1.get('closed_beyond'):
        return None
    return {'symbol': rec['symbol'], 'side': rec['side'], 'entry': m1['entry'],
            'stop': m1['stop'], 'target': m1['target'], 'sweep': m1.get('sweep'),
            'risk_pct': m1.get('risk_pct'), 'depth_atr': m1.get('depth_atr'),
            'closed_beyond': bool(m1.get('closed_beyond'))}


def stats(journal: List[Dict]) -> Dict:
    done = [r for r in journal if r.get('done')]

    def agg(xs):
        p = [x for x in xs if x is not None]
        return {'n': len(p), 'avg': round(sum(p) / len(p), 3) if p else None,
                'win': round(100.0 * sum(1 for x in p if x > 0) / len(p), 1) if p else None}
    fact = [_f((r.get('meta') or {}).get('fact')) for r in done]
    m1 = [_f((r.get('m1') or {}).get('pnl')) for r in done if (r.get('m1') or {}).get('state') in ('win', 'loss', 'time')]
    m2 = [_f((r.get('m2') or {}).get('pnl')) for r in done]
    v = {}
    for r in done:
        v[r.get('verdict') or 'flat'] = v.get(r.get('verdict') or 'flat', 0) + 1
    return {'n': len(done), 'open': len(journal) - len(done), 'fact': agg(fact),
            'reentry': agg(m1), 'reentry_n': len(m1),
            'no_reclaim': sum(1 for r in done if (r.get('m1') or {}).get('state') == 'none'),
            'close_stop': agg(m2),
            'survived': sum(1 for r in done if (r.get('m2') or {}).get('state') in ('target', 'time')),
            'verdicts': v,
            'e4': sum(1 for r in journal if r.get('e4'))}


def memory_case(rec: Dict) -> Optional[Dict]:
    if not rec.get('done'):
        return None
    m1, m2 = rec.get('m1') or {}, rec.get('m2') or {}
    meta = rec.get('meta') or {}
    r = _f(m1.get('pnl')) if m1.get('state') in ('win', 'loss', 'time') else _f(m2.get('pnl'))
    v = rec.get('verdict') or verdict(rec)
    res = 'win' if v == 'sweep' else ('loss' if v == 'break' else 'flat')
    risk = abs(rec['entry'] - rec['stop']) / rec['entry'] * 100.0
    feat = {'x_sw_risk': min(1.0, risk / 5.0),
            'x_sw_atr': min(1.0, (_f(rec.get('atr_pct')) or 0) / 3.0),
            'x_sw_depth': min(1.0, (_f(m1.get('depth_atr')) or 0) / 3.0),
            'x_sw_rec': 1.0 if m1.get('state') not in ('none', 'wait') else 0.0,
            'x_sw_cb': 1.0 if m1.get('closed_beyond') else 0.0}
    return {'key': f"w|{rec['symbol']}|{meta.get('book')}|{int(rec['t0'])}"[:120], 'kind': 'sweep',
            'symbol': rec['symbol'], 'side': rec['side'], 'scen': str(meta.get('src') or '')[:24],
            'verdict': v, 'src': 'sweep', 't': rec['t0'], 'done': True, 'res': res, 'r': r,
            'mfe': (rec.get('post') or {}).get('mfe'), 'mae': (rec.get('post') or {}).get('mae'),
            'conf': None, 'block': '', 'block_cls': '', 'feat': feat,
            'ctx': {'m1': m1, 'm2': m2, 'risk_pct': round(risk, 4), 'atr_pct': rec.get('atr_pct'),
                    'meta': meta, 'post': rec.get('post'), 'e4': rec.get('e4')},
            'path': None}


def export_rows(journal: List[Dict]) -> List[Dict]:
    out = []
    for r in journal:
        m1, m2, meta = r.get('m1') or {}, r.get('m2') or {}, r.get('meta') or {}
        out.append({'symbol': r.get('symbol'), 'side': r.get('side'), 'book': meta.get('book'),
                    'src': meta.get('src'), 't_stop': r.get('t0'), 'entry': r.get('entry'),
                    'stop': r.get('stop'), 'target': r.get('target'), 'fact': meta.get('fact'),
                    'atr_pct': r.get('atr_pct'), 'verdict': r.get('verdict'),
                    'reentry': m1.get('state'), 'reentry_px': m1.get('entry'),
                    'reentry_stop': m1.get('stop'), 'reentry_pnl': m1.get('pnl'),
                    'sweep_depth_atr': m1.get('depth_atr'), 'closed_beyond': m1.get('closed_beyond'),
                    'close_stop': m2.get('state'), 'close_stop_pnl': m2.get('pnl'),
                    'mfe_after': (r.get('post') or {}).get('mfe'),
                    'mae_after': (r.get('post') or {}).get('mae'), 'e4': bool(r.get('e4'))})
    return out
