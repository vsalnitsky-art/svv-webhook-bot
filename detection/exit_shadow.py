"""🧪 Тінь виходів «беззбиток → частина на TP1 → трейл під 15m» (29.12).

ЛИШЕ ТІНЬ: угод не відкриває і не закриває — паралельно з реальним виходом бота
рахує, що дали б два варіанти виходу на ТИХ САМИХ угодах:

  `R` — одиниця = ризик угоди (відстань до стопу на вході):
        +1R → стоп у беззбиток + комісії · +1.5R → закрити 50 % · решта — трейл
        під мінімумами (LONG) / над максимумами (SHORT) 6 останніх закритих 15m;
  `P` — те саме, але одиниця = 1 % ціни (беззбиток на +1 %, 50 % на +1.5 %).

Історія (435 угод 28.11–28.12, стоп за OB 15m): факт бота +0.006 % на угоду,
`P` +0.13 % (ШІ +0.14 %), `R` ≈ +0.08 %. Перевага невелика і нестабільна за
половинами — тому тінь, а не правило.

Плюс тінь ВХОДУ: чи був у момент відкриття OB 15m у бік угоди і яка ширина
стопу за OB 15m відносно ATR 15m — щоб порівняти результат угод за цими
ознаками (історія: угоди без OB 15m −1.1 % на угоду, n 10).

15m-свічки тінь будує сама з цін монітора (екстремуми тіку), без мережі.
Після закриття угоди ботом тінь іде далі за ціною (до `HOLD_SEC`), тож
порівнюється повний шлях. ЧИСТІ функції — рішення; I/O — у TradeManager."""

from typing import Dict, List, Optional

FEE_PCT = 0.11            # комісія round-trip, % ціни (як у тінях ШІ)
HOLD_SEC = 24 * 3600      # найдовше ведемо тінь від входу
BAR_SEC = 900             # 15m
TRAIL_N = 6               # трейл — за 6 закритими 15m
BUCKETS_KEEP = 12
STOP_WAIT_SEC = 120       # стоп ставить двигун після відкриття — чекаємо
STOP_FALLBACK_PCT = 2.0   # стопу так і немає → умовний 2 % (позначка 'fallback')
JOURNAL_MAX = 800

VARIANTS = {
    'R': {'unit': 'R', 'be': 1.0, 'tp1': 1.5, 'part': 0.5, 'trail': TRAIL_N,
          'name': 'БЗ +1R · 50 % на +1.5R · трейл 6×15m'},
    'P': {'unit': 'pct', 'be': 1.0, 'tp1': 1.5, 'part': 0.5, 'trail': TRAIL_N,
          'name': 'БЗ +1 % · 50 % на +1.5 % · трейл 6×15m'},
}
ATR_BUCKETS = ((1.0, '<1 ATR'), (2.0, '1–2 ATR'), (3.0, '2–3 ATR'), (1e9, '≥3 ATR'))


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def new(side: str, entry, stop, t0, stop_src: str = 'sl',
        atr_pct=None) -> Optional[Dict]:
    """Стан тіні для щойно відкритої угоди. Стоп з неправильного боку → None."""
    e, st = _f(entry), _f(stop)
    sd = str(side or '').upper()
    if not e or e <= 0 or sd not in ('LONG', 'SHORT'):
        return None
    d = 1 if sd == 'LONG' else -1
    if not st or (e - st) * d <= 0:
        st = e * (1 - d * STOP_FALLBACK_PCT / 100.0)
        stop_src = 'fallback'
    risk = (e - st) * d
    v = {}
    for k, cfg in VARIANTS.items():
        u = risk if cfg['unit'] == 'R' else e * 0.01
        v[k] = {'stop': st, 'u': u, 'part': 0.0, 'got': 0.0, 'be': False,
                'done': False, 'why': '', 't': None}
    return {'side': sd, 'e': e, 'stop0': st, 'risk_pct': round(risk / e * 100, 4),
            'stop_src': stop_src, 't0': float(t0), 'atr_pct': _f(atr_pct),
            'mfe': 0.0, 'bk': None, 'bars': [], 'v': v, 'px': e}


def _bars_step(st: Dict, t: float, lo: float, hi: float) -> None:
    b = int(t // BAR_SEC) * BAR_SEC
    cur = st.get('bk')
    if cur and cur[0] != b:
        st['bars'] = (st.get('bars') or []) + [[cur[1], cur[2]]]
        st['bars'] = st['bars'][-BUCKETS_KEEP:]
        cur = None
    if not cur:
        cur = [b, lo, hi]
    else:
        cur = [b, min(cur[1], lo), max(cur[2], hi)]
    st['bk'] = cur


def step(st: Dict, t, lo, hi, px) -> Dict:
    """Один тік: `lo`/`hi` — екстремуми ціни з попереднього тіку, `px` — ціна."""
    if not st:
        return st
    t, lo, hi, px = _f(t), _f(lo), _f(hi), _f(px)
    if t is None or px is None:
        return st
    lo = min(lo if lo is not None else px, px)
    hi = max(hi if hi is not None else px, px)
    e, d = st['e'], (1 if st['side'] == 'LONG' else -1)
    adverse, fav = (lo, hi) if d == 1 else (hi, lo)
    bars = list(st.get('bars') or [])
    atr = (st.get('atr_pct') or 0) / 100.0 * e
    fee = e * FEE_PCT / 100.0
    for k, v in st['v'].items():
        if v['done']:
            continue
        cfg = VARIANTS[k]
        if (adverse - v['stop']) * d <= 0:              # стоп попереднього стану
            v['why'] = 'trail' if v.get('trailed') else ('be' if v['be'] else 'stop')
            v['got'] += (1 - v['part']) * (v['stop'] - e) * d / e * 100
            v['part'] = 1.0
            v['done'] = True
            v['t'] = t
            continue
        mfe = (fav - e) * d
        if not v['be'] and mfe >= cfg['be'] * v['u']:
            be = e + d * fee
            if (be - v['stop']) * d > 0:
                v['stop'] = be
            v['be'] = True
        if v['part'] == 0 and mfe >= cfg['tp1'] * v['u']:
            v['got'] += cfg['part'] * cfg['tp1'] * v['u'] / e * 100
            v['part'] = cfg['part']
            be = e + d * fee
            if (be - v['stop']) * d > 0:
                v['stop'] = be
            v['be'] = True
        if v['part'] > 0 and len(bars) >= cfg['trail']:
            w = bars[-cfg['trail']:]
            tr = (min(x[0] for x in w) - 0.1 * atr) if d == 1 else (max(x[1] for x in w) + 0.1 * atr)
            if (tr - v['stop']) * d > 0:
                v['stop'] = tr
                v['trailed'] = True
        if t - st['t0'] >= HOLD_SEC:
            v['got'] += (1 - v['part']) * (px - e) * d / e * 100
            v['part'] = 1.0
            v['done'] = True
            v['t'] = t
            v['why'] = 'time'
    st['mfe'] = max(st.get('mfe') or 0.0, (fav - e) * d / e * 100)
    st['px'] = px
    _bars_step(st, t, lo, hi)
    return st


def finished(st: Dict) -> bool:
    return bool(st) and all(v['done'] for v in st['v'].values())


def force_end(st: Dict, t, px) -> Dict:
    """Ціни немає / вік вийшов — закриваємо незавершені варіанти за ціною."""
    px = _f(px) or st.get('px') or st['e']
    e, d = st['e'], (1 if st['side'] == 'LONG' else -1)
    for v in st['v'].values():
        if not v['done']:
            v['got'] += (1 - v['part']) * (px - e) * d / e * 100
            v['part'] = 1.0
            v['done'] = True
            v['t'] = _f(t)
            v['why'] = 'time'
    return st


def result(st: Dict) -> Dict:
    out = {}
    for k, v in st['v'].items():
        res = round(v['got'] - FEE_PCT, 4)
        rp = st.get('risk_pct') or 0
        out[k] = {'res': res, 'r': round(res / rp, 3) if rp else None,
                  'why': v['why'], 't': v['t']}
    return out


def atr_bucket(x) -> Optional[str]:
    x = _f(x)
    if x is None:
        return None
    for lim, name in ATR_BUCKETS:
        if x < lim:
            return name
    return None


def record(st: Dict, meta: Dict) -> Dict:
    """Рядок журналу: угода + результат бота + результат кожного варіанта."""
    rec = dict(meta or {})
    rec.update({'side': st['side'], 'entry': st['e'], 'stop': st['stop0'],
                'risk_pct': st['risk_pct'], 'stop_src': st['stop_src'],
                't0': st['t0'], 'mfe': round(st.get('mfe') or 0, 4),
                'atr_pct': st.get('atr_pct'), 'v': result(st)})
    return rec


def _avg(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def stats(journal: List[Dict]) -> Dict:
    """Зведення: кожен варіант проти факту бота на ТИХ САМИХ угодах (+ дві
    половини за часом), тінь входу: OB 15m у бік / немає, ширина стопу ×ATR."""
    rows = [r for r in (journal or []) if r.get('fact') is not None and r.get('v')]
    rows.sort(key=lambda r: r.get('t0') or 0)
    out = {'n': len(rows), 'variants': {}, 'ob15': {}, 'atr': {}, 'src': {}}
    if not rows:
        return out
    h = len(rows) // 2
    fact = [r['fact'] for r in rows]
    out['fact'] = _avg(fact)
    out['fact_halves'] = [_avg(fact[:h]), _avg(fact[h:])]
    for k, cfg in VARIANTS.items():
        vs = [(r['v'].get(k) or {}).get('res') for r in rows]
        pr = [(r, x) for r, x in zip(rows, vs) if x is not None]
        out['variants'][k] = {
            'name': cfg['name'], 'n': len(pr), 'avg': _avg([x for _, x in pr]),
            'fact': _avg([r['fact'] for r, _ in pr]),
            'halves': [_avg(vs[:h]), _avg(vs[h:])],
            'better': round(sum(1 for r, x in pr if x > r['fact']) / len(pr) * 100, 1) if pr else None,
            'avg_r': _avg([(r['v'].get(k) or {}).get('r') for r, _ in pr]),
        }
    for name, key in (('ob15', 'ob15'),):
        g = {}
        for r in rows:
            o = (r.get('entry_in') or {}).get(key)
            lab = 'yes' if o is True else ('no' if o is False else 'unknown')
            g.setdefault(lab, []).append(r)
        out[name] = {lab: {'n': len(v), 'fact': _avg([r['fact'] for r in v]),
                           'P': _avg([(r['v'].get('P') or {}).get('res') for r in v])}
                     for lab, v in g.items()}
    g = {}
    for r in rows:
        b = atr_bucket((r.get('entry_in') or {}).get('stop_atr'))
        if b:
            g.setdefault(b, []).append(r)
    out['atr'] = {b: {'n': len(v), 'fact': _avg([r['fact'] for r in v]),
                      'P': _avg([(r['v'].get('P') or {}).get('res') for r in v]),
                      'risk': _avg([r.get('risk_pct') for r in v])}
                  for b, v in g.items()}
    g = {}
    for r in rows:
        g.setdefault(r.get('src') or 'other', []).append(r)
    out['src'] = {s: {'n': len(v), 'fact': _avg([r['fact'] for r in v]),
                      'R': _avg([(r['v'].get('R') or {}).get('res') for r in v]),
                      'P': _avg([(r['v'].get('P') or {}).get('res') for r in v])}
                  for s, v in g.items()}
    return out


def export_rows(journal: List[Dict]) -> List[Dict]:
    rows = []
    for r in journal or []:
        d = {k: r.get(k) for k in ('symbol', 'side', 'src', 'book', 'opened_by', 't0',
                                   't_close', 'entry', 'stop', 'risk_pct', 'stop_src',
                                   'fact', 'mfe', 'atr_pct', 'reason')}
        ei = r.get('entry_in') or {}
        d.update({'ob15': ei.get('ob15'), 'ob15_pct': ei.get('ob15_pct'),
                  'stop_atr': ei.get('stop_atr')})
        for k in VARIANTS:
            v = (r.get('v') or {}).get(k) or {}
            d.update({f'{k}_res': v.get('res'), f'{k}_r': v.get('r'), f'{k}_why': v.get('why')})
        rows.append(d)
    return rows
