"""🔱 Quasimodo (QM) — патерн розвороту Smart Money (вимога 07.12).

Алгоритм — за документом користувача «Quasimodo Smart Money Scanner»:
основний сигнал = **Sweep ліквідності + MSS (закриття за структурою) +
повернення до QML + підтвердження реакції** (консервативний вхід, варіант B).

Етапи, які бачить користувач (зародження → реалізація):
  1 · potential — сформовано плече H1 і проміжний L1, ціна підходить до H1
      (над H1 лежить BSL — можливий Sweep);
  2 · sweep     — ціна вийшла за H1 (зняла ліквідність), голова формується,
      чекаємо MSS;
  3 · mss       — закриття свічки за L1 → QM підтверджено, чекаємо ретест QML;
  4 · retest    — ціна повернулась у зону QML, чекаємо підтвердження;
  5 · signal    — закрита свічка пробила мінімум свічки дотику (локальний
      злам на ретесті) → СИГНАЛ.
Термінальні: broken (ціна пройшла голову) · expired (ретесту не було —
не наздоганяємо) · exhausted (четвертий і далі ретест — зона виснажена).

Bearish QM (SHORT): H1 → L1 → вихід вище H1 (BSL) → закриття нижче L1 →
ретест H1 (QML) → SHORT, стоп за головою. Bullish (LONG) — дзеркально;
реалізовано ДЗЕРКАЛОМ цін (`_mirror`), тож логіка одна на обидва боки.

QM Quality Score (0-100, як у документі): Sweep 20 (рівні вершини → повний
бал) · MSS 20 · Displacement 15 · HTF-напрямок 15 · FVG у зоні 10 ·
Premium/Discount 10 · LTF-підтвердження 10. Бали — кількість підтверджень,
а не ймовірність успіху: справжню частоту показує тіньова статистика.

ЧИСТІ функції, без I/O. Рушій (мережа, тінь, пам'ять, сигнали) — `QmEngine`.
"""
from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

# ── параметри детектора ──────────────────────────────────────────────────
PIVOT_N = 3                 # свінг = екстремум серед N свічок з кожного боку
ATR_N = 14
APPROACH_ATR = 1.0          # «potential»: ціна ближче за 1 ATR до H1
POTENTIAL_MAX_BARS = 30     # плече старіше — вже не «зародження»
SWEEP_MAX_BARS = 30         # після Sweep MSS має статись за N свічок
RETEST_MAX_BARS = 24        # ретест QML — за N свічок основного TF після MSS
ZONE_ATR = 0.25             # зона QML = рівень ± 0.25·ATR
MAX_TOUCHES = 3             # 4-й ретест → зона виснажена
EQUAL_ATR = 0.2             # «рівні вершини» — ближче 0.2·ATR
DISP_FULL_ATR = 2.0         # повний бал імпульсу — рух голова → MSS ≥ 2·ATR
SL_BUF_ATR = 0.1            # стоп = голова + 0.1·ATR
TARGET_R = 2.0              # тінь: ціль +2R (мін. R:R із документа)
LOOK_HIGHS = 6              # перебираємо останні N плечей

STAGES = ('potential', 'sweep', 'mss', 'retest', 'signal')
TERMINAL = ('signal', 'broken', 'expired', 'exhausted')
STAGE_UA = {'potential': 'зародження', 'sweep': 'зняття ліквідності', 'mss': 'MSS · чекаємо ретест',
            'retest': 'ретест QML', 'signal': 'сигнал', 'broken': 'зламано (пройдено голову)',
            'expired': 'без ретесту (не наздоганяємо)', 'exhausted': 'зона виснажена'}
W = {'sweep': 20, 'mss': 20, 'disp': 15, 'htf': 15, 'fvg': 10, 'pd': 10, 'ltf': 10}
GRADES = ((80, 'A'), (65, 'B'), (50, 'C'), (0, 'D'))


def grade_of(score) -> str:
    try:
        sc = float(score)
    except (TypeError, ValueError):
        return 'D'
    for lim, g in GRADES:
        if sc >= lim:
            return g
    return 'D'


def norm_bars(bars) -> List[Dict]:
    """Бари біржі (`fetch_klines`: p/h/l/o/t мс) → {t сек, o, h, l, c}. ЧИСТА."""
    out = []
    for b in bars or []:
        try:
            t = int(b.get('t', b.get('time')))
            t = t // 1000 if t > 10 ** 11 else t
            c = float(b.get('p', b.get('c', b.get('close'))))
            out.append({'t': t, 'o': float(b.get('o', b.get('open'))),
                        'h': float(b.get('h', b.get('high'))),
                        'l': float(b.get('l', b.get('low'))), 'c': c})
        except (TypeError, ValueError, AttributeError):
            continue
    out.sort(key=lambda x: x['t'])
    return out


def _mirror(bars: List[Dict]) -> List[Dict]:
    return [{'t': b['t'], 'o': -b['o'], 'h': -b['l'], 'l': -b['h'], 'c': -b['c']} for b in bars]


def atr(bars: List[Dict], n: int = ATR_N) -> List[float]:
    out, prev, a = [], None, None
    for i, b in enumerate(bars):
        tr = b['h'] - b['l'] if prev is None else max(b['h'] - b['l'], abs(b['h'] - prev), abs(b['l'] - prev))
        a = tr if a is None else (a * (n - 1) + tr) / n
        out.append(a)
        prev = b['c']
    return out


def swings(bars: List[Dict], n: int = PIVOT_N) -> List[Dict]:
    """Підтверджені свінги, що ЧЕРГУЮТЬСЯ (high/low): [{i, t, p, kind 'H'|'L'}]. ЧИСТА."""
    raw = []
    for i in range(n, len(bars) - n):
        h, l = bars[i]['h'], bars[i]['l']
        if h > max(b['h'] for b in bars[i - n:i]) and h >= max(b['h'] for b in bars[i + 1:i + n + 1]):
            raw.append({'i': i, 't': bars[i]['t'], 'p': h, 'kind': 'H'})
        if l < min(b['l'] for b in bars[i - n:i]) and l <= min(b['l'] for b in bars[i + 1:i + n + 1]):
            raw.append({'i': i, 't': bars[i]['t'], 'p': l, 'kind': 'L'})
    out: List[Dict] = []
    for s in raw:
        if out and out[-1]['kind'] == s['kind']:
            better = s['p'] > out[-1]['p'] if s['kind'] == 'H' else s['p'] < out[-1]['p']
            if better:
                out[-1] = s
            continue
        out.append(s)
    return out


def _ema(vals: List[float], n: int) -> List[float]:
    k, out, e = 2.0 / (n + 1), [], None
    for v in vals:
        e = v if e is None else e + k * (v - e)
        out.append(e)
    return out


def htf_bias(bars: List[Dict]) -> int:
    """Старший напрямок без зайвого запиту: EMA(200) основного TF (на 1H ≈
    EMA50 4H) і її нахил за 20 свічок. +1 бичачий · −1 ведмежий · 0. ЧИСТА."""
    if len(bars) < 60:
        return 0
    e = _ema([b['c'] for b in bars], min(200, len(bars) // 2))
    c, now, back = bars[-1]['c'], e[-1], e[-21] if len(e) > 21 else e[0]
    if c > now and now > back:
        return 1
    if c < now and now < back:
        return -1
    return 0


def _fvg_short(bars: List[Dict], i0: int, i1: int) -> List[Tuple[float, float]]:
    """Ведмежі FVG у відрізку [i0..i1]: [(низ, верх)] — low[i-2] > high[i]."""
    out = []
    for i in range(max(i0, 2), min(i1, len(bars) - 1) + 1):
        if bars[i - 2]['l'] > bars[i]['h']:
            out.append((bars[i]['h'], bars[i - 2]['l']))
    return out


def _detect_short(bars: List[Dict], ltf: Optional[List[Dict]], tf_sec: int,
                  bias: int, a_i: int, sw: List[Dict], at: List[float]) -> Optional[Dict]:
    """Bearish QM на плечі sw[a_i] (H1) і наступному L1. Ціни вже «SHORT-орієнтовані»."""
    H1 = sw[a_i]
    if H1['kind'] != 'H' or a_i + 1 >= len(sw):
        return None
    L1 = sw[a_i + 1]
    if L1['kind'] != 'L' or L1['p'] >= H1['p']:
        return None
    n = len(bars)
    last = n - 1
    a_at = at[H1['i']] or 0
    if a_at <= 0:
        return None
    # попередній тренд угору: HH (H1 вище попереднього плеча) або HL
    prev_h = next((s for s in reversed(sw[:a_i]) if s['kind'] == 'H'), None)
    prev_l = next((s for s in reversed(sw[:a_i]) if s['kind'] == 'L'), None)
    if prev_h is not None and prev_l is not None and not (prev_h['p'] < H1['p'] or prev_l['p'] < L1['p']):
        return None
    equal = any(s['kind'] == 'H' and abs(s['p'] - H1['p']) <= EQUAL_ATR * a_at
                for s in sw[max(0, a_i - 8):a_i])
    base = {'h1': {'t': H1['t'], 'p': H1['p']}, 'l1': {'t': L1['t'], 'p': L1['p']},
            'qml': H1['p'], 'equal': equal, 'times': {'potential': L1['t']}}
    # Sweep: перша свічка після L1 з high > H1; до неї структура не зламана
    j = None
    for k in range(L1['i'] + 1, n):
        if bars[k]['c'] < L1['p']:
            return None                       # злам до Sweep — це інша історія
        if bars[k]['h'] > H1['p']:
            j = k
            break
    if j is None:
        if last - L1['i'] > POTENTIAL_MAX_BARS:
            return None
        if bars[last]['h'] < H1['p'] - APPROACH_ATR * (at[last] or a_at):
            return None
        return dict(base, stage='potential', head=None)
    base['times']['sweep'] = bars[j]['t']
    k_mss, head_i = None, j
    for k in range(j, n):
        if bars[k]['h'] > bars[head_i]['h']:
            head_i = k
        if k > j and bars[k]['c'] < L1['p']:
            k_mss = k
            break
        if k - j > SWEEP_MAX_BARS:
            return None
    head = {'t': bars[head_i]['t'], 'p': bars[head_i]['h']}
    if k_mss is None:
        if last - j > SWEEP_MAX_BARS:
            return None
        # після голови підтверджено свінг-мінімум ВИЩЕ L1 → висхідна структура
        # ціла (HL), це продовження тренду, а не QM
        if any(s['kind'] == 'L' and s['i'] > head_i and s['p'] > L1['p'] for s in sw):
            return None
        return dict(base, stage='sweep', head=head)
    a_m = at[k_mss] or a_at
    low = min(b['l'] for b in bars[head_i:k_mss + 1])
    disp = (head['p'] - low) / a_m if a_m > 0 else 0.0
    fvgs = _fvg_short(bars, head_i, min(n - 1, k_mss + 2))
    zone_lo, zone_hi = H1['p'] - ZONE_ATR * a_m, H1['p'] + ZONE_ATR * a_m * 0.5
    fvg_in = any(lo <= zone_hi and hi >= zone_lo for lo, hi in fvgs)
    rng = bars[max(0, n - 100):]
    r_hi, r_lo = max(b['h'] for b in rng), min(b['l'] for b in rng)
    pd_pct = (H1['p'] - r_lo) / (r_hi - r_lo) * 100 if r_hi > r_lo else 50.0
    base['times']['mss'] = bars[k_mss]['t'] + tf_sec
    out = dict(base, stage='mss', head=head, mss={'t': bars[k_mss]['t'], 'p': bars[k_mss]['c']},
               disp_atr=round(disp, 2), fvg=bool(fvgs), fvg_in=fvg_in, pd_pct=round(pd_pct, 1),
               zone=[zone_lo, zone_hi], atr=a_m, tp1=low)
    # ── ретест: свічки ПІСЛЯ закриття MSS (молодший TF, якщо є) ──
    t_after = bars[k_mss]['t'] + tf_sec
    seq = [b for b in (ltf or []) if b['t'] >= t_after] if ltf else bars[k_mss + 1:]
    used_ltf = bool(ltf)
    ltf_sec = (ltf[1]['t'] - ltf[0]['t']) if ltf and len(ltf) > 1 else tf_sec
    touches, touch_bar, prev_in = 0, None, False
    for b in seq:
        if b['h'] > head['p']:
            out.update(stage='broken')
            out['times']['broken'] = b['t']
            return out
        if b['l'] < low:
            low = b['l']
            out['tp1'] = low
        # підтвердження: закрита свічка ПІСЛЯ дотику закрилась нижче мінімуму
        # свічки дотику (локальний злам на ретесті) — варіант B документа
        if touch_bar is not None and b['c'] < touch_bar['l'] and b['c'] < H1['p']:
            out.update(stage='signal', touches=touches, ltf=used_ltf,
                       entry=b['c'], sig_t=b['t'] + (ltf_sec if used_ltf else tf_sec),
                       touch_t=touch_bar['t'])
            out['times']['signal'] = out['sig_t']
            return out
        inzone = b['h'] >= zone_lo
        if inzone and not prev_in:
            touches += 1
            out['times'].setdefault('retest', b['t'])
            if touches > MAX_TOUCHES:
                out.update(stage='exhausted')
                out['times']['exhausted'] = b['t']
                return out
        if inzone:
            touch_bar = b
        prev_in = inzone
    out['touches'] = touches
    if touches:
        out['stage'] = 'retest'
    bars_since = (n - 1) - k_mss
    if not touches and bars_since > RETEST_MAX_BARS:
        out['stage'] = 'expired'
        out['times']['expired'] = bars[min(n - 1, k_mss + RETEST_MAX_BARS)]['t']
    return out


def _score(d: Dict, side_bias: int) -> Dict:
    p = {'sweep': W['sweep'] if d.get('equal') else 14, 'mss': W['mss'] if d.get('mss') else 0,
         'disp': round(W['disp'] * min(1.0, (d.get('disp_atr') or 0) / DISP_FULL_ATR), 1),
         'htf': W['htf'] if side_bias > 0 else (7 if side_bias == 0 else 0),
         'fvg': W['fvg'] if d.get('fvg_in') else (5 if d.get('fvg') else 0),
         'pd': W['pd'] if (d.get('pd_pct') or 0) >= 50 else 0,
         'ltf': W['ltf'] if (d.get('stage') == 'signal' and d.get('ltf')) else
         (5 if d.get('stage') == 'signal' else 0)}
    if d.get('stage') in ('potential', 'sweep'):
        p.update(mss=0, disp=0, fvg=0, pd=0, ltf=0)
    return p


def _unmirror(d: Dict) -> Dict:
    """Ціни LONG-кандидата назад зі «SHORT-орієнтованих» (−p). pd_pct теж дзеркальний."""
    def neg(v):
        return -v if isinstance(v, (int, float)) else v
    out = dict(d)
    for k in ('h1', 'l1', 'head', 'mss'):
        if isinstance(out.get(k), dict):
            out[k] = dict(out[k], p=neg(out[k].get('p')))
    for k in ('qml', 'tp1', 'entry'):
        if k in out:
            out[k] = neg(out[k])
    if isinstance(out.get('zone'), list):
        out['zone'] = sorted(neg(v) for v in out['zone'])
    return out


def detect(bars, side: str, tf_sec: int = 3600, ltf=None) -> Optional[Dict]:
    """Найважливіший QM боку `side` на барах (закритих). → стан або None. ЧИСТА.

    Серед останніх LOOK_HIGHS плечей бере активний кандидат із НАЙВИЩИМ етапом
    (тайбрейк — новіший); активних немає — найсвіжіший термінальний."""
    side = (side or '').upper()
    b = norm_bars(bars)
    lt = norm_bars(ltf) if ltf else None
    if len(b) < 40 or side not in ('LONG', 'SHORT'):
        return None
    bias = htf_bias(b)
    if side == 'LONG':
        b, lt, bias = _mirror(b), (_mirror(lt) if lt else None), -bias
    at = atr(b)
    sw = swings(b)
    idx = [i for i, s in enumerate(sw) if s['kind'] == 'H'][-LOOK_HIGHS:]
    cands = []
    for i in idx:
        try:
            d = _detect_short(b, lt, tf_sec, bias, i, sw, at)
        except (ValueError, ZeroDivisionError):
            d = None
        if d:
            cands.append(d)
    if not cands:
        return None
    act = [c for c in cands if c['stage'] not in TERMINAL]
    if act:
        best = max(act, key=lambda c: (STAGES.index(c['stage']), c['h1']['t']))
    else:
        best = max(cands, key=lambda c: (max(c['times'].values()), c['h1']['t']))
    best = dict(best, side=side, htf=bias)
    parts = _score(best, bias)
    best['parts'] = parts
    best['score'] = round(sum(parts.values()), 1)
    best['grade'] = grade_of(best['score'])
    if best.get('stage') == 'signal' and best.get('head'):
        a = best.get('atr') or 0
        sl = best['head']['p'] + SL_BUF_ATR * a
        risk = sl - best['entry']
        if risk > 0:
            best['sl'] = sl
            best['risk'] = risk
            best['tgt'] = best['entry'] - TARGET_R * risk
            best['rr1'] = round((best['entry'] - best['tp1']) / risk, 2) if best.get('tp1') is not None else None
    if side == 'LONG':
        best = _unmirror(best)
        for k in ('sl', 'tgt'):
            if k in best:
                best[k] = -best[k]
        if best.get('pd_pct') is not None:
            best['pd_pct'] = round(100 - best['pd_pct'], 1)
    best['key'] = f"{side}|{best['h1']['t']}"
    if best.get('stage') == 'signal' and best.get('entry') and best.get('risk'):
        best['risk_pct'] = round(best['risk'] / abs(best['entry']) * 100, 3)
    return best


def detect_both(bars, tf_sec: int = 3600, ltf=None) -> Dict[str, Optional[Dict]]:
    return {s: detect(bars, s, tf_sec, ltf) for s in ('LONG', 'SHORT')}


# ── 🌑 ТІНЬ: результат сигналу ───────────────────────────────────────────
HORIZON_SEC = 48 * 3600


def shadow_new(d: Dict, S: str, src: str, now: float) -> Optional[Dict]:
    if not d or d.get('stage') != 'signal' or not d.get('risk'):
        return None
    return {'k': f"{S}|{d['key']}|{d.get('sig_t')}", 'S': S, 'side': d['side'], 'src': src,
            't': float(d.get('sig_t') or now), 'entry': d['entry'], 'sl': d['sl'], 'tgt': d['tgt'],
            'tp1': d.get('tp1'), 'risk_pct': d.get('risk_pct'), 'score': d.get('score'),
            'grade': d.get('grade'), 'parts': d.get('parts'), 'rr1': d.get('rr1'),
            'touches': d.get('touches'), 'ltf': d.get('ltf'), 'htf': d.get('htf'),
            'pd_pct': d.get('pd_pct'), 'disp_atr': d.get('disp_atr'), 'equal': d.get('equal'),
            'times': d.get('times'), 'acted': None, 'res': None, 'r': None,
            'mfe': 0.0, 'mae': 0.0, 'tp1_t': None, 'done': False, 'end_t': None}


def shadow_update(rec: Dict, bars, now: float) -> Dict:
    """Ціна після сигналу: +2R раніше −1R → win, навпаки → loss (обидва в одній
    свічці → loss), 48 год → flat (r = кінцевий рух / ризик). ЧИСТА."""
    if not rec or rec.get('done'):
        return rec
    risk = abs(rec['sl'] - rec['entry'])
    if risk <= 0:
        return dict(rec, done=True, res='flat', r=0.0)
    sgn = -1 if rec['side'] == 'SHORT' else 1
    out = dict(rec)
    last_c = None
    for b in norm_bars(bars):
        if b['t'] < rec['t']:       # t сигналу = закриття свічки підтвердження
            continue
        fav = (b['h'] - rec['entry']) * sgn if sgn > 0 else (rec['entry'] - b['l'])
        adv = (rec['entry'] - b['l']) if sgn > 0 else (b['h'] - rec['entry'])
        out['mfe'] = round(max(out['mfe'], fav / risk), 3)
        out['mae'] = round(max(out['mae'], adv / risk), 3)
        if out.get('tp1') is not None and out.get('tp1_t') is None:
            if (sgn > 0 and b['h'] >= out['tp1']) or (sgn < 0 and b['l'] <= out['tp1']):
                out['tp1_t'] = b['t']
        hit_sl = adv >= risk
        hit_tg = fav >= TARGET_R * risk
        if hit_sl:
            return dict(out, done=True, res='loss', r=-1.0, end_t=b['t'])
        if hit_tg:
            return dict(out, done=True, res='win', r=TARGET_R, end_t=b['t'])
        last_c = b['c']
    if now - rec['t'] >= HORIZON_SEC and last_c is not None:
        r = round((last_c - rec['entry']) * sgn / risk, 3)
        return dict(out, done=True, res='flat', r=r, end_t=now)
    return out


def _agg(recs: List[Dict]) -> Dict:
    n = len(recs)
    if not n:
        return {'n': 0}
    w = sum(1 for r in recs if r.get('res') == 'win')
    lo = sum(1 for r in recs if r.get('res') == 'loss')
    sr = sum(float(r.get('r') or 0) for r in recs)
    tp1 = sum(1 for r in recs if r.get('tp1_t'))
    return {'n': n, 'win': w, 'loss': lo, 'flat': n - w - lo,
            'wr': round(w / n * 100, 1), 'avg_r': round(sr / n, 3), 'sum_r': round(sr, 2),
            'tp1_pct': round(tp1 / n * 100, 1),
            # «коефіцієнт» = очікування в R, усушене до малої вибірки (n / (n + 10))
            'coef': round(sr / n * n / (n + 10), 3)}


SRC_UA = {'wl': '⭐ WATCHLIST', 'sprw': '🌀 Пружина WL', 'scan': '🔭 Пружина-скан'}


def stats(recs: List[Dict]) -> Dict:
    """Тіньова статистика сигналів QM: за джерелом, монетою, боком, класом. ЧИСТА."""
    done = [r for r in recs or [] if r.get('done')]
    by = lambda key: {k: _agg([r for r in done if r.get(key) == k])
                      for k in sorted({r.get(key) for r in done if r.get(key)})}
    coins = {}
    for r in done:
        coins.setdefault(r['S'], []).append(r)
    cs = [dict(_agg(v), symbol=S, src=v[-1].get('src')) for S, v in coins.items()]
    cs.sort(key=lambda x: (-x['coef'], -x['n']))
    return {'all': _agg(done), 'src': by('src'), 'side': by('side'), 'grade': by('grade'),
            'coins': cs[:40], 'open': sum(1 for r in recs or [] if not r.get('done'))}


def funnel(patterns: List[Dict]) -> Dict:
    """Скільки патернів дійшло до кожного етапу — за джерелом. ЧИСТА."""
    out: Dict = {}
    for p in patterns or []:
        src = p.get('src') or '?'
        f = out.setdefault(src, {s: 0 for s in STAGES + ('broken', 'expired', 'exhausted')})
        tm = p.get('times') or {}
        for s in STAGES:
            if s in tm:
                f[s] += 1
        if p.get('stage') in ('broken', 'expired', 'exhausted'):
            f[p['stage']] += 1
    return out


def learn_gate(st: Dict, src: str, side: str, min_n: int = 15) -> Tuple[bool, str]:
    """🎓 Чи пускати торговий сигнал групи (джерело + бік): ≥ min_n завершених і
    очікування < 0 → ні. Мало даних — так (вчимося). ЧИСТА."""
    try:
        grp = [r for r in st.get('_recs', []) if r.get('src') == src and r.get('side') == side]
    except Exception:
        grp = []
    a = _agg([r for r in grp if r.get('done')])
    if a.get('n', 0) < min_n:
        return True, f"🎓 вчимося ({a.get('n', 0)}/{min_n})"
    if a['avg_r'] < 0:
        return False, f"🎓 {SRC_UA.get(src, src)} {side}: {a['n']} сигналів, сер. {a['avg_r']:+.2f}R — від'ємне очікування"
    return True, f"🎓 {a['n']} сигналів · сер. {a['avg_r']:+.2f}R"


def memory_case(rec: Dict) -> Optional[Dict]:
    """Завершений тіньовий сигнал → випадок пам'яті супер мозку (kind `qm`). ЧИСТА."""
    if not rec or not rec.get('done'):
        return None
    pt = rec.get('parts') or {}
    feat = {f'qm_{k}': round(float(pt.get(k) or 0) / W[k], 3) for k in W}
    feat.update({'qm_score': round(float(rec.get('score') or 0) / 100, 3),
                 'qm_pd': round(float(rec.get('pd_pct') or 50) / 100, 3),
                 'qm_disp': round(min(1.0, float(rec.get('disp_atr') or 0) / 4), 3),
                 'qm_risk': round(min(1.0, float(rec.get('risk_pct') or 0) / 5), 3)})
    return {'key': 'q|' + str(rec['k'])[:110], 'kind': 'qm', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': 'QM', 'verdict': str(rec.get('grade') or '')[:24],
            'src': rec.get('src') or 'shadow', 't': rec.get('t'), 'done': True, 'res': rec.get('res'),
            'r': rec.get('r'), 'mfe': rec.get('mfe'), 'mae': rec.get('mae'), 'conf': rec.get('score'),
            'block': '', 'block_cls': '', 'feat': feat,
            'ctx': {k: rec.get(k) for k in ('entry', 'sl', 'tgt', 'tp1', 'tp1_t', 'risk_pct', 'rr1', 'touches',
                                            'ltf', 'htf', 'pd_pct', 'disp_atr', 'equal', 'times', 'acted',
                                            'end_t')},
            'path': None}


def signal_text(S: str, d: Dict, src: str) -> str:
    side = d.get('side')
    ic = '🟢' if side == 'LONG' else '🔴'
    fp = lambda v: f'{v:.6g}' if isinstance(v, (int, float)) else '—'
    return (f"🔱 <b>Quasimodo</b> · {ic} <b>{side}</b> · #{S}\n"
            f"💵 Вхід: <code>{fp(d.get('entry'))}</code> · QML <code>{fp(d.get('qml'))}</code>\n"
            f"🛑 SL: <code>{fp(d.get('sl'))}</code> · 🎯 TP1: <code>{fp(d.get('tp1'))}</code>"
            f" · 2R: <code>{fp(d.get('tgt'))}</code>\n"
            f"📊 Score {d.get('score')} ({d.get('grade')}) · {SRC_UA.get(src, src)}")


# ── рушій ─────────────────────────────────────────────────────────────────
DB_SETTINGS = 'qm_settings_v1'
DB_STATE = 'qm_state_v1'
DEFAULTS = {'enabled': True, 'tf': '1h', 'ltf': '15m', 'src_wl': True, 'src_sprw': True, 'src_scan': True,
            'min_score': 65, 'tg': True, 'trade': False, 'learn_gate': True, 'max_coins': 150,
            'paper': True, 'paper_min_score': 50}
# 🧪 Тестові (paper) угоди для аналізу (вимога 07.12): мітка угоди — код сигналу
# 🔱 `qm` + двигун `QMT` («🧪 QM»), щоб у таблицях було видно, звідки угода.
PAPER_OPENED_BY = 'qm → QMT'
TF_SEC = {'15m': 900, '30m': 1800, '1h': 3600, '4h': 14400}
MAIN_TFS = ('1h', '4h')
LTF_OF = {'1h': ('15m',), '4h': ('15m', '1h')}
FETCH_MAIN = 300
FETCH_LTF = 200
SETTLE_SEC = 4
RETRY_SEC = 20
WORKERS = 8
DONE_MAX = 400
SHADOW_MAX = 2000


def settings_norm(raw: Optional[Dict]) -> Dict:
    s = dict(DEFAULTS)
    for k, v in (raw or {}).items():
        if k in DEFAULTS:
            s[k] = v
    s['tf'] = s['tf'] if s['tf'] in MAIN_TFS else '1h'
    s['ltf'] = s['ltf'] if s['ltf'] in LTF_OF.get(s['tf'], ()) else LTF_OF[s['tf']][0]
    try:
        s['min_score'] = max(0, min(100, int(float(s['min_score']))))
    except (TypeError, ValueError):
        s['min_score'] = DEFAULTS['min_score']
    try:
        s['max_coins'] = max(10, min(400, int(s['max_coins'])))
    except (TypeError, ValueError):
        s['max_coins'] = DEFAULTS['max_coins']
    try:
        s['paper_min_score'] = max(0, min(100, int(float(s['paper_min_score']))))
    except (TypeError, ValueError):
        s['paper_min_score'] = DEFAULTS['paper_min_score']
    for k in ('enabled', 'src_wl', 'src_sprw', 'src_scan', 'tg', 'trade', 'learn_gate', 'paper'):
        s[k] = bool(s[k])
    return s


def history_of(d: Dict) -> List[Dict]:
    """Хронологія етапів патерну (зародження → реалізація): [{stage, t, ua}]. ЧИСТА."""
    tm = d.get('times') or {}
    out = [{'stage': s, 't': tm[s], 'ua': STAGE_UA.get(s, s)}
           for s in STAGES + ('broken', 'expired', 'exhausted') if s in tm]
    out.sort(key=lambda x: x['t'])
    return out


class QmEngine:
    def __init__(self, db=None, md=None, get_universe=None, notify=None, trade=None, log=None, paper=None):
        self.db = db
        self._md = md
        self._get_universe = get_universe
        self._notify = notify
        self._trade = trade
        self._paper = paper
        self._log = log
        self._lock = threading.Lock()
        self._settings = dict(DEFAULTS)
        self._track: Dict = {}        # SYM → {'src', 'LONG': d, 'SHORT': d, 'ts'}
        self._done: List[Dict] = []   # завершені патерни (для воронки)
        self._shadow: List[Dict] = []
        self._fired: Dict = {}        # ключ сигналу → час
        self._main_done = 0
        self._ltf_done = 0
        self._tried: Dict = {}
        self._mem_q: List[Dict] = []
        self._stat = {'last_at': 0, 'coins': 0, 'errors': 0, 'last_err': '', 'signals': 0, 'pass_s': 0}
        self._dirty = False
        self._stop = False
        self._thread = None
        try:
            raw = db.get_setting(DB_SETTINGS, None) if db else None
            if isinstance(raw, str):
                raw = json.loads(raw)
            self._settings = settings_norm(raw if isinstance(raw, dict) else {})
        except Exception:
            pass
        try:
            st = db.get_setting(DB_STATE, None) if db else None
            if isinstance(st, str):
                st = json.loads(st)
            if isinstance(st, dict):
                self._track = dict(st.get('track') or {})
                self._done = list(st.get('done') or [])[-DONE_MAX:]
                self._shadow = list(st.get('shadow') or [])[-SHADOW_MAX:]
                self._fired = dict(st.get('fired') or {})
        except Exception:
            pass

    # налаштування / стан
    def settings(self) -> Dict:
        return dict(self._settings)

    def update_settings(self, patch: Dict) -> Dict:
        s = dict(self._settings)
        s.update({k: v for k, v in (patch or {}).items() if k in DEFAULTS})
        self._settings = settings_norm(s)
        try:
            if self.db:
                self.db.set_setting(DB_SETTINGS, dict(self._settings))
        except Exception:
            pass
        return self.settings()

    def _persist(self):
        if not self.db:
            return
        try:
            with self._lock:
                blob = {'track': self._track, 'done': self._done[-DONE_MAX:],
                        'shadow': self._shadow[-SHADOW_MAX:],
                        'fired': dict(sorted(self._fired.items(), key=lambda kv: kv[1])[-800:])}
            self.db.set_setting(DB_STATE, blob)
            self._dirty = False
        except Exception as e:
            self._stat['last_err'] = f'збереження: {e}'[:200]

    def stats(self) -> Dict:
        with self._lock:
            recs = list(self._shadow)
            pats = list(self._done) + [dict(d, src=t.get('src')) for t in self._track.values()
                                       for d in (t.get('LONG'), t.get('SHORT')) if d]
        st = stats(recs)
        st['funnel'] = funnel(pats)
        return st

    def state(self) -> Dict:
        rows = []
        with self._lock:
            for S, t in self._track.items():
                for side in ('LONG', 'SHORT'):
                    d = t.get(side)
                    if not d:
                        continue
                    rows.append({'symbol': S, 'src': t.get('src'), 'side': side, 'stage': d.get('stage'),
                                 'stage_ua': STAGE_UA.get(d.get('stage')), 'score': d.get('score'),
                                 'grade': d.get('grade'), 'parts': d.get('parts'), 'qml': d.get('qml'),
                                 'zone': d.get('zone'), 'head': d.get('head'), 'h1': d.get('h1'),
                                 'l1': d.get('l1'), 'mss': d.get('mss'), 'tp1': d.get('tp1'),
                                 'sl': d.get('sl'), 'tgt': d.get('tgt'), 'entry': d.get('entry'),
                                 'touches': d.get('touches'), 'pd_pct': d.get('pd_pct'),
                                 'disp_atr': d.get('disp_atr'), 'htf': d.get('htf'),
                                 'atr': d.get('atr'), 'times': d.get('times'),
                                 'history': history_of(d), 'seen': d.get('seen'), 'key': d.get('key')})
            done = list(self._done[-60:])
        rows.sort(key=lambda r: (-(STAGES.index(r['stage']) if r['stage'] in STAGES else -1),
                                 -(r.get('score') or 0)))
        st = self.stats()
        return {'settings': self.settings(), 'stat': dict(self._stat), 'rows': rows,
                'recent': done[::-1], 'stats': st, 'stage_ua': STAGE_UA, 'src_ua': SRC_UA,
                'weights': W, 'server_now': time.time(),
                'next_main': self._next_close(self._settings['tf']),
                'next_ltf': self._next_close(self._settings['ltf'])}

    @staticmethod
    def _next_close(tf: str, now: Optional[float] = None) -> float:
        bs = TF_SEC.get(tf, 3600)
        now = time.time() if now is None else now
        return (int(now // bs) + 1) * bs

    def shadow_rows(self) -> List[Dict]:
        with self._lock:
            return [dict(r) for r in self._shadow]

    # джерела
    def _md_get(self):
        if self._md is None:
            from detection.market_data import get_market_data
            self._md = get_market_data()
        return self._md

    def universe(self) -> Dict[str, str]:
        """{SYM: src}: ⭐ WATCHLIST · 🌀 заряджені монети WATCHLIST · 🔭 рядки скану."""
        if self._get_universe:
            try:
                return dict(self._get_universe() or {})
            except Exception:
                return {}
        out: Dict = {}
        s = self._settings
        try:
            from detection.smc_scanner import get_smc_scanner
            from detection.vol_anomaly import is_charged
            sc = get_smc_scanner()
            if sc is not None:
                wl = [str(x).upper() for x in (sc.get_watchlist() or [])]
                spr = sc.spring_for(wl) or {} if hasattr(sc, 'spring_for') else {}
                for S in wl:
                    src = 'sprw' if is_charged(spr.get(S), 65.0) else 'wl'
                    if s.get('src_' + src):
                        out[S] = src
        except Exception:
            pass
        if s.get('src_scan'):
            try:
                import sys as _sys
                m = _sys.modules.get('detection.spring_scan')
                eng = m.get_spring_scan() if m and hasattr(m, 'get_spring_scan') else None
                for r in (eng.rows() if eng else []):
                    S = str(r.get('symbol') or '').upper()
                    if S and r.get('bybit') is not False:
                        out.setdefault(S, 'scan')
            except Exception:
                pass
        if len(out) > s['max_coins']:
            out = dict(list(out.items())[:s['max_coins']])
        return out

    def _fetch(self, S: str, tf: str, limit: int):
        return self._md_get().fetch_klines(S, limit=limit + 1, interval=tf) or []

    # такт
    def _closed(self, bars, tf: str, now: float):
        live = int(now // TF_SEC[tf]) * TF_SEC[tf]
        return [b for b in norm_bars(bars) if b['t'] < live]

    def process(self, S: str, src: str, now: float, need_ltf: bool) -> None:
        s = self._settings
        tf, ltf = s['tf'], s['ltf']
        mb = self._closed(self._fetch(S, tf, FETCH_MAIN), tf, now)
        lb = self._closed(self._fetch(S, ltf, FETCH_LTF), ltf, now) if need_ltf else None
        res = detect_both(mb, TF_SEC[tf], lb)
        self._apply(S, src, res, now, lb or mb, mb)

    def _apply(self, S: str, src: str, res: Dict, now: float, follow_bars, main_bars=None) -> None:
        events = []
        with self._lock:
            tr = self._track.setdefault(S, {})
            tr['src'], tr['ts'] = src, now
            for side in ('LONG', 'SHORT'):
                d = res.get(side)
                old = tr.get(side)
                if old and (not d or d.get('key') != old.get('key')):
                    if old.get('stage') in TERMINAL or STAGES.index(old.get('stage', 'potential')) >= 2:
                        self._done.append(dict(old, src=src, ended=now))
                        self._done = self._done[-DONE_MAX:]
                    tr.pop(side, None)
                if not d:
                    continue
                d = dict(d, seen=(old or {}).get('seen') if old and old.get('key') == d['key'] else now)
                if not old or old.get('stage') != d.get('stage') or old.get('key') != d.get('key'):
                    events.append((side, d, (old or {}).get('stage') if old and old.get('key') == d['key'] else None))
                    self._dirty = True
                tr[side] = d
            for r in self._shadow:
                if r.get('S') == S and not r.get('done'):
                    nr = shadow_update(r, follow_bars, now)
                    if nr.get('done'):
                        self._mem_q.append(memory_case(nr))
                        self._dirty = True
                    r.update(nr)
        for side, d, prev in events:
            self._on_stage(S, src, side, d, prev, now, main_bars or follow_bars)

    def _on_stage(self, S, src, side, d, prev, now, bars=None):
        if d.get('stage') != 'signal':
            return
        k = f"{S}|{d['key']}|{d.get('sig_t')}"
        if k in self._fired:
            return
        # сигнал старший за 2 свічки молодшого TF (рестарт / бот лежав) — тиха база
        age_lim = 2 * TF_SEC.get(self._settings['ltf'], 900) + TF_SEC.get(self._settings['tf'], 3600)
        self._fired[k] = now
        rec = shadow_new(d, S, src, now)
        if rec and bars:
            rec = shadow_update(rec, bars, now)          # старий сигнал (рестарт) — одразу за історією
            if rec.get('done'):
                self._mem_q.append(memory_case(rec))
        if rec:
            with self._lock:
                self._shadow.append(rec)
                self._shadow = self._shadow[-SHADOW_MAX:]
        if now - float(d.get('sig_t') or now) > age_lim:
            return
        self._stat['signals'] += 1
        self._signal(S, src, d, rec)

    def _signal(self, S, src, d, rec):
        s = self._settings
        side = d['side']
        strong = (d.get('score') or 0) >= s['min_score']
        text = signal_text(S, d, src)
        plain = text.replace('<b>', '').replace('</b>', '').replace('<code>', '').replace('</code>', '')
        self._log_act(S, 'signal', plain.replace('\n', ' · ') + ('' if strong else f" · нижче порогу {s['min_score']}"),
                      side, {'qm': {k: d.get(k) for k in ('score', 'grade', 'parts', 'entry', 'sl', 'tgt', 'tp1')},
                             'src': src})
        if not strong:
            self._paper_try(S, side, d, rec)
            return
        if s.get('tg'):
            try:
                if self._notify:
                    self._notify(text)
                else:
                    from web import tg_bot
                    tg_bot.notify_category('sbr', text)
            except Exception as e:
                self._stat['last_err'] = f'TG: {e}'[:200]
        if not s.get('trade'):
            self._paper_try(S, side, d, rec)
            return
        if s.get('learn_gate'):
            ok, why = learn_gate({'_recs': self.shadow_rows()}, src, side)
            if not ok:
                self._log_act(S, 'rejected', f'🔱 Quasimodo: {why}', side)
                if rec:
                    rec['acted'] = 'learn_gate'
                self._paper_try(S, side, d, rec)
                return
        acted = self._trade(S, side, d) if self._trade else self._trade_default(S, side, d)
        if rec:
            rec['acted'] = acted
        if acted in ('rejected', 'no_tm', 'error'):
            self._paper_try(S, side, d, rec)

    def _paper_try(self, S, side, d, rec):
        """🧪 Тестова (paper) угода по QM-сетапу — для аналізу (вимога 07.12).
        Відкривається, коли реальної угоди QM не відкрито (торгівля вимкнена /
        learn-gate / відмова TM), а Score ≥ `paper_min_score` (деф. 50 = клас C):
        аналізуються й слабші сетапи. Книга — ЗАВЖДИ paper (`book='paper'`),
        потрібен Test Mode; стоп — голова патерну, ціль — 2R. Мітка
        `qm → QMT` = «🔱 Quasimodo → 🧪 QM». Learn-gate тут НЕ діє:
        тест і є спосіб назбирати статистику."""
        s = self._settings
        if not s.get('paper') or (d.get('score') or 0) < s.get('paper_min_score', 50):
            return 'skip'
        try:
            r = self._paper(S, side, d) if self._paper else self._paper_default(S, side, d)
        except Exception as e:
            self._stat['last_err'] = f'paper {S}: {e}'[:200]
            r = 'error'
        self._stat['paper_' + r] = self._stat.get('paper_' + r, 0) + 1
        if rec is not None:
            rec['paper'] = r
        return r

    def _paper_default(self, S, side, d) -> str:
        from detection.trade_manager import get_trade_manager
        tm = get_trade_manager()
        if tm is None:
            return 'no_tm'
        r = tm.manual_open(S, side, bypass_gates=True, by_hand=True, book='paper',
                           opened_by=PAPER_OPENED_BY, manual_sl=d.get('sl'),
                           manual_tp=d.get('tgt')) or {}
        if not r.get('ok'):
            self._log_act(S, 'rejected', f"🧪 QM: paper-угоду не відкрито — {r.get('reason') or '?'}", side)
            return 'rejected'
        self._log_act(S, 'opened', f"🧪 QM: paper-угода {side} · Score {d.get('score')} ({d.get('grade')}) "
                                    f"· SL {d.get('sl')} · ціль 2R {d.get('tgt')}", side)
        return 'opened'

    def _trade_default(self, S, side, d) -> str:
        """🔱 САМОСТІЙНИЙ сетап (вимога 07.12): угода відкривається НАПРЯМУ, без
        спільних воріт сканера `_signal_allowed` — банери, Пружини, підтвердження
        розряду, VSV-ворота, черги FF на QM НЕ впливають. Лишаються лише технічні
        умови Trade Manager (книга real/paper за `route_book`, ліміт позицій,
        одна позиція на монету, кулдаун повторного входу) і 🚦 головні кнопки
        напрямку (майстер-вимикач бота). Стоп — власний стоп патерну (голова + буфер).
        Узгодження з напрямками відкриття — окремим рішенням користувача пізніше."""
        try:
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
            if tm is None:
                return 'no_tm'
            r = tm.manual_open(S, side, bypass_gates=True, opened_by='qm',
                               manual_sl=d.get('sl')) or {}
            if not r.get('ok'):
                self._log_act(S, 'rejected', f"🔱 Quasimodo: угоду не відкрито — {r.get('reason') or '?'}", side)
                return 'rejected'
            return 'opened'
        except Exception as e:
            self._stat['last_err'] = f'угода {S}: {e}'[:200]
            return 'error'

    def _log_act(self, S, event, detail, side=None, extra=None):
        try:
            if self._log:
                self._log(S, event, detail, side, extra)
                return
            from detection.activity_log import log_activity
            log_activity(S, event, detail, side=side, source='QM', extra=extra)
        except Exception:
            pass

    def _mem_flush(self):
        q = [c for c in self._mem_q if c]
        self._mem_q = []
        if not q or not self.db or not hasattr(self.db, 'ai_memory_write'):
            return
        try:
            self.db.ai_memory_write(q)
        except Exception as e:
            self._mem_q = q + self._mem_q
            self._stat['last_err'] = f"пам'ять: {e}"[:200]

    def tick(self, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        s = self._settings
        if not s.get('enabled'):
            return 0
        tf, ltf = s['tf'], s['ltf']
        main_live = int(now // TF_SEC[tf]) * TF_SEC[tf]
        ltf_live = int(now // TF_SEC[ltf]) * TF_SEC[ltf]
        do_main = self._main_done < main_live and now >= main_live + SETTLE_SEC
        do_ltf = self._ltf_done < ltf_live and now >= ltf_live + SETTLE_SEC
        if not (do_main or do_ltf):
            return 0
        uni = self.universe()
        with self._lock:
            hot = {S for S, t in self._track.items()
                   for d in (t.get('LONG'), t.get('SHORT')) if d and d.get('stage') in ('mss', 'retest')}
            hot |= {r['S'] for r in self._shadow if not r.get('done')}
            for S in list(self._track):
                if S not in uni and S not in hot:
                    self._track.pop(S, None)
        jobs = list(uni.items()) if do_main else [(S, uni.get(S) or self._track.get(S, {}).get('src') or 'wl')
                                                   for S in hot]
        t0 = time.time()

        def run(j):
            S, src = j
            try:
                self.process(S, src, now, need_ltf=(S in hot))
            except Exception as e:
                self._stat['errors'] += 1
                self._stat['last_err'] = f'{S}: {e}'[:200]

        if jobs:
            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                list(ex.map(run, jobs))
        if do_main:
            self._main_done = main_live
        if do_ltf:
            self._ltf_done = ltf_live
        self._stat.update(last_at=now, coins=len(uni), pass_s=round(time.time() - t0, 1),
                          last_kind='main' if do_main else 'ltf', jobs=len(jobs))
        self._mem_flush()
        if self._dirty:
            self._persist()
        return len(jobs)

    def _loop(self):
        time.sleep(40)
        while not self._stop:
            try:
                self.tick()
            except Exception as e:
                print(f'[QM] tick error: {e}')
            time.sleep(3)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name='quasimodo', daemon=True)
        self._thread.start()


_instance: Optional[QmEngine] = None


def init_qm_engine(db=None, start_loop: bool = True, **kw) -> QmEngine:
    global _instance
    if _instance is None:
        _instance = QmEngine(db=db, **kw)
        if start_loop:
            _instance.start()
    return _instance


def get_qm_engine() -> Optional[QmEngine]:
    return _instance
