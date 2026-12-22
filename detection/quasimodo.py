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
# ── професійні пороги (08.12, за аналітикою MQL5 / FXNX / Quantum Algo / Pineify /
# AGPro / Malibu): пороги стартові — калібруються ЖУРНАЛОМ ПРИЧИН ЗНЯТТЯ і тінню.
HEAD_MAX_ATR = 3.0          # голова вища за плече > 3·ATR → це імпульс тренду, не sweep
HEAD_GOOD_ATR = (0.1, 1.5)  # «рішучий, але не надмірний» винос голови (повний бал)
BOS_MIN_ATR = 0.05          # MSS = закриття ТІЛОМ за точкою 2 мінімум на 0.05·ATR
BOS_FULL_ATR = 0.5          # повний бал сили зламу
VOL_SMA = 20                # обсяг сплеску — проти SMA20
VOL_SPIKE = 1.2             # > SMA20 × 1.2 (скрипт TV / PhenLabs)
SL_MIN_ATR = 1.0            # підлога стопу: не ближче 1×ATR(14) від входу (MQL5)
EXT_K = 0.618               # ціль 3: розширення 0.618 ноги «голова → точка 4»
RR_MIN_PLAN = 1.0           # R:R від QML до точки 4 < 1 → кандидата знімаємо
HEAD_CONTEXT_BARS = 48      # 15.12: голова = найвища точка контексту (48 свічок до H1), інакше це не вершина
RETEST_NEAR_ATR = 0.25      # 20.12: «на ретесті» = свічки 5m торкаються зони QML ± 0.25·ATR
RETEST_BARS = 3             # 20.12: скільки останніх свічок 5m (з живою) — «момент ретесту»
ENTRY_LATE_SHARE = 0.5      # 15.12: ціна пройшла > ½ шляху QML → точка 4 — вхід «запізно», чекаємо повернення
RUNAWAY_LEG = 1.0           # до ретесту ціна пройшла за точку 4 ще 1× ногу імпульсу → рух відбувся
CONFIRM_MAX_BARS = 12       # ретест є, підтвердження немає N свічок TF → знімаємо
NEAR_ZONE_ATR = 2.0         # 15m тягнемо лише коли ціна ближче 2·ATR до зони QML
BE_FEE_PCT = 0.12           # беззбиток = вхід ± запас на комісії (%)
TRAIL_PIVOT = 2             # трейл після точки 4 — за свінгами молодшого TF (N свічок)

STAGES = ('potential', 'sweep', 'mss', 'retest', 'signal')
TERMINAL = ('signal', 'broken', 'expired', 'exhausted', 'runaway', 'low_rr')
DEAD = ('broken', 'expired', 'exhausted', 'runaway', 'low_rr')
STAGE_UA = {'potential': 'зародження', 'sweep': 'зняття ліквідності', 'mss': 'MSS · чекаємо ретест',
            'retest': 'ретест QML', 'signal': 'сигнал', 'broken': 'зламано (пройдено голову)',
            'expired': 'без ретесту (не наздоганяємо)', 'exhausted': 'зона виснажена',
            'runaway': 'рух відпрацьовано без ретесту', 'low_rr': 'R:R до точки 4 < 1'}
# Журнал причин зняття — заміна відсутнього бектесту для калібрування порогів.
REASON_UA = {'head': 'ціна пройшла голову (тінню)', 'head_close': 'закриття за головою',
             'shoulder': 'імпульсне закриття тілом за лівим плечем — QML втрачено',
             'no_retest': 'немає повернення до QML за {n} свічок',
             'no_confirm': 'ретест без підтвердження за {n} свічок',
             'touches': '4-й дотик — зона виснажена',
             'runaway': 'ціна пішла далеко за точку 4 без ретесту — рух відбувся',
             'low_rr': 'R:R від QML до точки 4 < 1 — не варто',
             'gone': 'структура змінилась (нова голова / продовження тренду / вікно)',
             'illiquid': 'монета неліквідна (обіг 24 год нижче порогу)',
             'tp1_passed': 'ціна пройшла точку 4 (TP1) до входу — рух відпрацьовано без нас'}
W = {'sweep': 15, 'mss': 15, 'disp': 10, 'htf': 15, 'fvg': 10, 'pd': 10, 'ltf': 5,
     'vol': 10, 'trend': 5, 'fresh': 5}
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
            v = b.get('v', b.get('volume'))
            try:
                v = float(v) if v is not None else None
            except (TypeError, ValueError):
                v = None
            out.append({'t': t, 'o': float(b.get('o', b.get('open'))),
                        'h': float(b.get('h', b.get('high'))),
                        'l': float(b.get('l', b.get('low'))), 'c': c, 'v': v})
        except (TypeError, ValueError, AttributeError):
            continue
    out.sort(key=lambda x: x['t'])
    return out


def _mirror(bars: List[Dict]) -> List[Dict]:
    return [{'t': b['t'], 'o': -b['o'], 'h': -b['l'], 'l': -b['h'], 'c': -b['c'], 'v': b.get('v')}
            for b in bars]


def vol_ratio(bars: List[Dict], i: int, n: int = VOL_SMA) -> Optional[float]:
    """Обсяг свічки i проти SMA(n) попередніх. Немає обсягу → None. ЧИСТА."""
    if i < 1 or i >= len(bars) or bars[i].get('v') is None:
        return None
    prev = [b.get('v') for b in bars[max(0, i - n):i] if b.get('v') is not None]
    if len(prev) < 5:
        return None
    m = sum(prev) / len(prev)
    return round(bars[i]['v'] / m, 2) if m > 0 else None


def turnover_24h(bars: List[Dict], tf_sec: int = 3600) -> Optional[float]:
    """Обіг за 24 год ($) з поля `v` барів (fetch_klines: quote turnover). ЧИСТА."""
    k = max(1, int(86400 // max(1, tf_sec)))
    vs = [b.get('v') for b in bars[-k:] if b.get('v') is not None]
    return float(sum(vs)) if vs else None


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


def _dead(out: Dict, stage: str, reason: str, t, n=None) -> Dict:
    out.update(stage=stage, why=reason,
               why_ua=REASON_UA.get(reason, reason).format(n=n if n is not None else ''))
    out['times'][stage] = t
    return out


def _detect_short(bars: List[Dict], ltf: Optional[List[Dict]], tf_sec: int,
                  bias: int, a_i: int, sw: List[Dict], at: List[float]) -> Optional[Dict]:
    """Bearish QM на плечі sw[a_i] (H1) і наступному L1. Ціни вже «SHORT-орієнтовані».

    Етапи інвалідації (за аналітикою 08.12): None = не QM (немає тренду / злам до
    Sweep / продовження HL / голова-імпульс > HEAD_MAX_ATR / таймаути potential і
    sweep); термінальні стани несуть `why` (журнал причин зняття)."""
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
    # Етап 0 · попередній тренд угору: півоти «сходинкою» (HH і HL = 2 кроки)
    prev_h = next((s for s in reversed(sw[:a_i]) if s['kind'] == 'H'), None)
    prev_l = next((s for s in reversed(sw[:a_i]) if s['kind'] == 'L'), None)
    steps = int(prev_h is not None and prev_h['p'] < H1['p']) + int(prev_l is not None and prev_l['p'] < L1['p'])
    if prev_h is not None and prev_l is not None and not steps:
        return None
    equal = any(s['kind'] == 'H' and abs(s['p'] - H1['p']) <= EQUAL_ATR * a_at
                for s in sw[max(0, a_i - 8):a_i])
    base = {'h1': {'t': H1['t'], 'p': H1['p']}, 'l1': {'t': L1['t'], 'p': L1['p']},
            'qml': H1['p'], 'mpl': L1['p'], 'equal': equal, 'trend_steps': steps,
            'times': {'potential': L1['t']}}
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
        # Етап 1: нова вершина до BOS — голова переноситься (кандидат перебудовується)
        if bars[k]['h'] > bars[head_i]['h']:
            head_i = k
        if k > j and bars[k]['c'] < L1['p'] - BOS_MIN_ATR * (at[k] or a_at):
            k_mss = k
            break
        if k - j > SWEEP_MAX_BARS:
            return None
    head = {'t': bars[head_i]['t'], 'p': bars[head_i]['h']}
    # 15.12 (кейс ZROUSDT): голова мусить бути ВЕРШИНОЮ контексту — найвищою за
    # HEAD_CONTEXT_BARS свічок до плеча. Вище неї вже є максимум → це нижчий максимум
    # усередині низхідного руху (продовження), а не зняття ліквідності на вершині.
    c0 = max(0, H1['i'] - HEAD_CONTEXT_BARS)
    if c0 < H1['i'] and max(b['h'] for b in bars[c0:H1['i']]) > head['p']:
        return None
    head_atr = (head['p'] - H1['p']) / a_at
    if head_atr > HEAD_MAX_ATR:
        return None                           # імпульс тренду, а не зняття ліквідності
    base.update(head_atr=round(head_atr, 2), vol_sweep=vol_ratio(bars, j))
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
    bos_atr = (L1['p'] - bars[k_mss]['c']) / a_m if a_m > 0 else 0.0
    fvgs = _fvg_short(bars, head_i, min(n - 1, k_mss + 2))
    zone_lo, zone_hi = H1['p'] - ZONE_ATR * a_m, H1['p'] + ZONE_ATR * a_m * 0.5
    fvg_in = any(lo <= zone_hi and hi >= zone_lo for lo, hi in fvgs)
    rng = bars[max(0, n - 100):]
    r_hi, r_lo = max(b['h'] for b in rng), min(b['l'] for b in rng)
    pd_pct = (H1['p'] - r_lo) / (r_hi - r_lo) * 100 if r_hi > r_lo else 50.0
    base['times']['mss'] = bars[k_mss]['t'] + tf_sec
    sl_plan = max(head['p'] + SL_BUF_ATR * a_m, H1['p'] + SL_MIN_ATR * a_m)
    risk_plan = sl_plan - H1['p']
    out = dict(base, stage='mss', head=head, mss={'t': bars[k_mss]['t'], 'p': bars[k_mss]['c']},
               disp_atr=round(disp, 2), bos_atr=round(bos_atr, 2), vol_mss=vol_ratio(bars, k_mss),
               fvg=bool(fvgs), fvg_in=fvg_in, pd_pct=round(pd_pct, 1),
               zone=[zone_lo, zone_hi], atr=a_m, tp1=low, sl_plan=sl_plan)
    # ── ретест: свічки ПІСЛЯ закриття MSS (ретест до BOS не рахується) ──
    t_after = bars[k_mss]['t'] + tf_sec
    seq = [b for b in (ltf or []) if b['t'] >= t_after] if ltf else bars[k_mss + 1:]
    used_ltf = bool(ltf)
    ltf_sec = (ltf[1]['t'] - ltf[0]['t']) if ltf and len(ltf) > 1 else tf_sec
    touches, touch_bar, prev_in, first_touch = 0, None, False, None
    low0, leg0 = low, head['p'] - low
    for b in seq:
        if b['c'] > head['p']:
            return _dead(out, 'broken', 'head_close', b['t'])
        if b['h'] > head['p']:
            return _dead(out, 'broken', 'head', b['t'])
        # пробій лівого плеча ІМПУЛЬСОМ: закриття тілом над зоною сильною свічкою
        if b['c'] > zone_hi and b['c'] - b['o'] >= 0.5 * a_m:
            return _dead(out, 'broken', 'shoulder', b['t'])
        if b['l'] < low:
            low = b['l']
            out['tp1'] = low
        # рух відбувся без нас: до першого дотику ціна пішла ДАЛЕКО за точку 4 —
        # ще на одну ногу «голова → точка 4» (тренд продовжився, ретесту не буде)
        if not touches and low0 - b['l'] >= RUNAWAY_LEG * leg0:
            return _dead(out, 'runaway', 'runaway', b['t'])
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
            first_touch = first_touch or b['t']
            if touches > MAX_TOUCHES:
                return _dead(out, 'exhausted', 'touches', b['t'])
        if inzone:
            touch_bar = b
        if first_touch and b['t'] - first_touch > CONFIRM_MAX_BARS * tf_sec:
            return _dead(out, 'expired', 'no_confirm', b['t'], CONFIRM_MAX_BARS)
        prev_in = inzone
    out['touches'] = touches
    out['rr_plan'] = round((H1['p'] - low) / risk_plan, 2) if risk_plan > 0 else None
    out['dist_atr'] = round((zone_lo - bars[last]['c']) / a_m, 2) if a_m > 0 else None
    if touches:
        out['stage'] = 'retest'
    elif out['rr_plan'] is not None and out['rr_plan'] < RR_MIN_PLAN and (n - 1) - k_mss >= 3:
        # точка 4 сформована (3 свічки після MSS), а до неї від QML менше 1R
        return _dead(out, 'low_rr', 'low_rr', bars[last]['t'])
    bars_since = (n - 1) - k_mss
    if not touches and bars_since > RETEST_MAX_BARS:
        _dead(out, 'expired', 'no_retest', bars[min(n - 1, k_mss + RETEST_MAX_BARS)]['t'], RETEST_MAX_BARS)
    return out


def _score(d: Dict, side_bias: int) -> Dict:
    ha = d.get('head_atr')
    sweep = W['sweep'] if d.get('equal') else 10
    if ha is not None and not (HEAD_GOOD_ATR[0] <= ha <= HEAD_GOOD_ATR[1]):
        sweep = max(0, sweep - 5)              # ледь-ледь або задалеко
    vs, vm = d.get('vol_sweep'), d.get('vol_mss')
    if vs is None and vm is None:
        vol = W['vol'] / 2                     # обсягу немає — нейтрально
    else:
        vol = (W['vol'] / 2) * ((vs or 0) >= VOL_SPIKE) + (W['vol'] / 2) * ((vm or 0) >= VOL_SPIKE)
    tch = d.get('touches') or 0
    p = {'sweep': sweep,
         'mss': round(W['mss'] * min(1.0, max(0.0, (d.get('bos_atr') or 0) / BOS_FULL_ATR)), 1) if d.get('mss') else 0,
         'disp': round(W['disp'] * min(1.0, (d.get('disp_atr') or 0) / DISP_FULL_ATR), 1),
         'htf': W['htf'] if side_bias > 0 else (7 if side_bias == 0 else 0),
         'fvg': W['fvg'] if d.get('fvg_in') else (5 if d.get('fvg') else 0),
         'pd': W['pd'] if (d.get('pd_pct') or 0) >= 50 else 0,
         'ltf': W['ltf'] if (d.get('stage') == 'signal' and d.get('ltf')) else
         (2 if d.get('stage') == 'signal' else 0),
         'vol': vol,
         'trend': round(W['trend'] * min(2, d.get('trend_steps') or 0) / 2, 1),
         'fresh': (W['fresh'] if tch == 1 else (2 if tch == 2 else 0)) if d.get('stage') == 'signal' else 0}
    if d.get('stage') in ('potential', 'sweep'):
        p.update(mss=0, disp=0, fvg=0, pd=0, ltf=0, fresh=0)
    return p


def _unmirror(d: Dict) -> Dict:
    """Ціни LONG-кандидата назад зі «SHORT-орієнтованих» (−p). pd_pct теж дзеркальний."""
    def neg(v):
        return -v if isinstance(v, (int, float)) else v
    out = dict(d)
    for k in ('h1', 'l1', 'head', 'mss'):
        if isinstance(out.get(k), dict):
            out[k] = dict(out[k], p=neg(out[k].get('p')))
    for k in ('qml', 'tp1', 'entry', 'mpl', 'sl_plan', 'sl', 'tgt', 'tgt_ext'):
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
        # стоп за головою + буфер, але НЕ ближче SL_MIN_ATR·ATR від входу (підлога)
        sl = max(best['head']['p'] + SL_BUF_ATR * a, best['entry'] + SL_MIN_ATR * a)
        risk = sl - best['entry']
        if risk > 0:
            best['sl'] = sl
            best['risk'] = risk
            best['tgt'] = best['entry'] - TARGET_R * risk
            low = best.get('tp1')
            if low is not None:
                best['rr1'] = round((best['entry'] - low) / risk, 2)
                # ціль 3: розширення 0.618 ноги «голова → точка 4»
                best['tgt_ext'] = low - EXT_K * (best['head']['p'] - low)
                best['rr_ext'] = round((best['entry'] - best['tgt_ext']) / risk, 2)
            mpl = best.get('mpl')
            best['rr_mpl'] = round((best['entry'] - mpl) / risk, 2) if mpl is not None and mpl < best['entry'] else None
    if side == 'LONG':
        best = _unmirror(best)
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
            'mfe': 0.0, 'mae': 0.0, 'tp1_t': None, 'done': False, 'end_t': None,
            # 08.12: професійні ознаки — для калібрування і супер мозку
            'mpl': d.get('mpl'), 'tgt_ext': d.get('tgt_ext'), 'rr_mpl': d.get('rr_mpl'),
            'rr_ext': d.get('rr_ext'), 'head_atr': d.get('head_atr'), 'bos_atr': d.get('bos_atr'),
            'vol_sweep': d.get('vol_sweep'), 'vol_mss': d.get('vol_mss'),
            'trend_steps': d.get('trend_steps'), 'btc': d.get('btc'), 'gate': d.get('gate'),
            'mpl_t': None, 'ext_t': None}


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
        for lv, kt in (('tp1', 'tp1_t'), ('mpl', 'mpl_t'), ('tgt_ext', 'ext_t')):
            v = out.get(lv)
            if v is not None and out.get(kt) is None and (v - rec['entry']) * sgn > 0:
                if (sgn > 0 and b['h'] >= v) or (sgn < 0 and b['l'] <= v):
                    out[kt] = b['t']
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
            'q15': by('q15'), 'vob_mode': by('vob_mode'),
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
                 'qm_risk': round(min(1.0, float(rec.get('risk_pct') or 0) / 5), 3),
                 'qm_head': round(min(1.0, float(rec.get('head_atr') or 0) / HEAD_MAX_ATR), 3),
                 'qm_bos': round(min(1.0, float(rec.get('bos_atr') or 0) / 1.0), 3),
                 'qm_vs': round(min(1.0, float(rec.get('vol_sweep') or 0) / 3), 3),
                 'qm_vm': round(min(1.0, float(rec.get('vol_mss') or 0) / 3), 3),
                 'qm_trend': round(float(rec.get('trend_steps') or 0) / 2, 3),
                 'qm_rr1': round(min(1.0, float(rec.get('rr1') or 0) / 5), 3),
                 'qm_btc': round((float(rec.get('btc') or 0) + 1) / 2, 3),
                 'qm_touch': round(min(1.0, float(rec.get('touches') or 0) / MAX_TOUCHES), 3)})
    return {'key': 'q|' + str(rec['k'])[:110], 'kind': 'qm', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': 'QM', 'verdict': str(rec.get('grade') or '')[:24],
            'src': rec.get('src') or 'shadow', 't': rec.get('t'), 'done': True, 'res': rec.get('res'),
            'r': rec.get('r'), 'mfe': rec.get('mfe'), 'mae': rec.get('mae'), 'conf': rec.get('score'),
            'block': '', 'block_cls': '', 'feat': feat,
            'ctx': {k: rec.get(k) for k in ('entry', 'sl', 'tgt', 'tp1', 'tp1_t', 'risk_pct', 'rr1', 'touches',
                                            'ltf', 'htf', 'pd_pct', 'disp_atr', 'equal', 'times', 'acted',
                                            'end_t', 'mpl', 'mpl_t', 'tgt_ext', 'ext_t', 'rr_mpl', 'rr_ext',
                                            'head_atr', 'bos_atr', 'vol_sweep', 'vol_mss', 'trend_steps',
                                            'btc', 'gate', 'paper')},
            'path': None}


def removal_case(p: Dict) -> Optional[Dict]:
    """Знятий кандидат, що дійшов до MSS → випадок пам'яті супер мозку (kind `qm_x`):
    ЧОМУ і на ЯКОМУ етапі патерн помер. Це журнал причин зняття — заміна бектесту
    для калібрування порогів. ЧИСТА."""
    if not p or not p.get('why') or 'mss' not in (p.get('times') or {}):
        return None
    pt = p.get('parts') or {}
    feat = {f'qm_{k}': round(float(pt.get(k) or 0) / W[k], 3) for k in W}
    feat.update({'qm_head': round(min(1.0, float(p.get('head_atr') or 0) / HEAD_MAX_ATR), 3),
                 'qm_bos': round(min(1.0, float(p.get('bos_atr') or 0) / 1.0), 3),
                 'qm_rr': round(min(1.0, float(p.get('rr_plan') or 0) / 5), 3)})
    reached = [s for s in STAGES if s in (p.get('times') or {})]
    return {'key': 'qx|' + f"{p.get('S') or p.get('symbol')}|{p.get('key')}"[:110], 'kind': 'qm_x',
            'symbol': p.get('S') or p.get('symbol'), 'side': p.get('side'), 'scen': 'QM',
            'verdict': str(p.get('why'))[:24], 'src': p.get('src') or 'qm', 't': p.get('ended'),
            'done': True, 'res': p.get('why'), 'r': None, 'mfe': None, 'mae': None,
            'conf': p.get('score'), 'block': '', 'block_cls': '', 'feat': feat,
            'ctx': {'stage': p.get('stage'), 'reached': reached, 'why_ua': p.get('why_ua'),
                    'times': p.get('times'), 'touches': p.get('touches'), 'rr_plan': p.get('rr_plan'),
                    'disp_atr': p.get('disp_atr'), 'pd_pct': p.get('pd_pct'), 'htf': p.get('htf')},
            'path': None}


def removal_stats(done: List[Dict]) -> Dict:
    """Журнал причин зняття: {причина: {n, ua, stages: {етап досягнутий: n}}}. ЧИСТА."""
    out: Dict = {}
    for p in done or []:
        why = p.get('why')
        if not why:
            continue
        r = out.setdefault(why, {'n': 0, 'ua': REASON_UA.get(why, why).replace(' за {n} свічок', ''),
                                 'long': 0, 'short': 0})
        r['n'] += 1
        r['long' if p.get('side') == 'LONG' else 'short'] += 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]['n']))


def gate_stats(recs: List[Dict]) -> Dict:
    """Тінь: що дали сигнали, які ворота угоди ПРОПУСТИЛИ, і ті, що ВІДСІКЛИ
    (за причиною). Видно, чи ворота рятують, чи ріжуть хороші сетапи. ЧИСТА."""
    done = [r for r in recs or [] if r.get('done')]
    out = {'pass': _agg([r for r in done if r.get('gate') == 'ok'])}
    cut: Dict = {}
    for r in done:
        g = r.get('gate')
        if g and g != 'ok':
            cut.setdefault(str(g).split(' = ')[0].split(' — ')[0][:40], []).append(r)
    out['cut'] = {k: _agg(v) for k, v in cut.items()}
    return out


def trend_block(side, trend_dir, s) -> Tuple[bool, str]:
    """16.12: угода QM лише ЗА трендом банера 🧮 VSV-Trend. → (заблоковано?, причина).
    `counter_trend` (деф. False) вимкнено → проти тренду і без напрямку банера
    (⚖ / немає даних) угоди немає. Увімкнено → усе як раніше. ЧИСТА."""
    if (s or {}).get('counter_trend'):
        return False, ''
    t = trend_vs(side, trend_dir)
    if t == 'with':
        return False, ''
    if t == 'against':
        return True, f'проти тренду 🧮 VSV-Trend ({trend_dir}) — QM лише за трендом'
    return True, '🧮 VSV-Trend без напрямку — QM лише за трендом'


def trade_gate(d: Dict, s: Dict, btc_bias: Optional[int] = None) -> Tuple[bool, str]:
    """Професійні ворота угоди QM (реальної і тестової — тест має повторювати
    реальну стратегію): R:R до точки 4 ≥ `min_rr` (Quantum Algo 1.5R) · BTC на
    старшому TF не проти (`btc_gate`) · старший TF самої монети не проти
    (`htf_gate`). Тінь записує ВСЕ — щоб бачити, що ворота відсікли. ЧИСТА."""
    side = d.get('side')
    mn = float(s.get('min_rr') or 0)
    if s.get('rr_basis') == 'none':
        pass                     # 09.12: вхід за VOB — R:R не вирішує, лише рахується
    elif s.get('rr_basis') == 'plan':
        # 09.12: R:R ВСЬОГО плану (50% на TP-1 + решта на TP-2) — для 🧪 тесту
        rp = d.get('rr_plan')
        if mn > 0 and (rp is None or rp < mn):
            return False, f'R:R плану (½ TP1 + ½ TP2) = {rp if rp is not None else "—"} < {mn:g}'
    else:
        rr1 = d.get('rr1')
        if mn > 0 and (rr1 is None or rr1 < mn):
            return False, f'R:R до точки 4 = {rr1 if rr1 is not None else "—"} < {mn:g}'
    if s.get('btc_gate') and btc_bias and side in ('LONG', 'SHORT'):
        if (btc_bias > 0 and side == 'SHORT') or (btc_bias < 0 and side == 'LONG'):
            return False, f"₿ BTC на старшому TF {'бичачий' if btc_bias > 0 else 'ведмежий'} — проти {side}"
    if s.get('htf_gate') and (d.get('htf') or 0) < 0:
        return False, 'старший TF монети проти угоди'
    if 'trend_dir' in d or 'trend' in d:
        tb, tw = trend_block(side, d.get('trend_dir'), s)
        if tb:
            return False, tw
    return True, ''


# 13.12: TP-2 у QM вимкнено — після TP-1 решту веде ШІ (беззбиток + трейлінг).
USE_TP2 = False


def pick_targets(side: str, entry, risk, tp1, ext) -> Dict:
    """ЄДИНЕ правило цілей угоди QM (08.12). TP-1 (частковий, `pilot_tp1_close_pct`
    = 50%) = точка 4; TP-2 (повний вихід решти) = розширення 0.618 ноги «голова →
    точка 4», якщо воно дає ≥ 2R, інакше 2R. TP-2 ЗАВЖДИ далі за TP-1: точка 4
    сама вже за 2R → TP-2 = розширення; TP-1 не попереду входу → лише TP-2. ЧИСТА."""
    try:
        entry, risk = float(entry), float(risk)
    except (TypeError, ValueError):
        return {}
    if risk <= 0:
        return {}
    sg = 1 if side == 'LONG' else -1
    rr = lambda p: None if p is None else round((float(p) - entry) * sg / risk, 2)
    tgt = entry + sg * TARGET_R * risk
    t1 = float(tp1) if tp1 is not None and (float(tp1) - entry) * sg > 0 else None
    ex = float(ext) if ext is not None and (float(ext) - entry) * sg > 0 else None
    if ex is not None and rr(ex) >= TARGET_R:
        tp2, kind = ex, 'ext'
    else:
        tp2, kind = tgt, '2r'
    if t1 is not None and (tp2 - t1) * sg <= 0:
        if ex is not None and (ex - t1) * sg > 0:
            tp2, kind = ex, 'ext'
        else:
            tp2, kind, t1 = t1, 'p4', None
    if not USE_TP2:
        # 13.12: TP-2 НЕ використовуємо (вимога). Ціль одна — TP-1 (50%), решту після
        # TP-1 веде ШІ (беззбиток + трейл). Точка 4 позаду входу → TP-1 = 2R.
        if t1 is None:
            t1 = tp2 if kind == 'p4' else tgt
        return {'tp1': t1, 'tp2': None, 'tp2_kind': None, 'tgt': tgt,
                'rr1': rr(t1), 'rr2': None}
    return {'tp1': t1, 'tp2': tp2, 'tp2_kind': kind, 'tgt': tgt,
            'rr1': rr(t1), 'rr2': rr(tp2)}


def plan_levels(d: Dict) -> Optional[Dict]:
    """План угоди сетапу — ЄДИНЕ джерело для таблиць бота й сайту, графіка, воріт і
    угоди. Сигнал → рівні детектора; MSS / ретест → ПЛАНОВІ: вхід = QML, SL =
    голова ± 0.1·ATR (не ближче 1·ATR). До MSS плану немає. ЧИСТА."""
    if not d or d.get('stage') not in ('mss', 'retest', 'signal'):
        return None
    side = d.get('side')
    sg = 1 if side == 'LONG' else -1
    head = d.get('head')
    head = head.get('p') if isinstance(head, dict) else head
    a = float(d.get('atr') or 0)
    planned = False
    if d.get('stage') == 'signal' and d.get('entry') and d.get('sl'):
        entry, sl = float(d['entry']), float(d['sl'])
    else:
        if not (d.get('qml') and head):
            return None
        entry = float(d['qml'])
        sl = float(d.get('sl_plan') or (float(head) - sg * SL_BUF_ATR * a))
        if (entry - sl) * sg < SL_MIN_ATR * a:
            sl = entry - sg * SL_MIN_ATR * a
        planned = True
    risk = (entry - sl) * sg
    if risk <= 0:
        return None
    tp1 = d.get('tp1')
    ext = d.get('tgt_ext')
    if ext is None and tp1 is not None and head is not None:
        ext = float(tp1) + sg * EXT_K * abs(float(tp1) - float(head))
    tg = pick_targets(side, entry, risk, tp1, ext)
    return dict(tg, entry=entry, sl=sl, risk=risk, planned=planned,
                risk_pct=round(risk / abs(entry) * 100, 2))


def trade_targets(d: Dict) -> Dict:
    """Цілі угоди (Quantum Algo) — через `pick_targets` (одне правило). ЧИСТА."""
    lv = plan_levels(d) or {}
    return {'tp1': lv.get('tp1'), 'tp2': lv.get('tp2'),
            'tp2_kind': (lv.get('tp2_kind') or '2r') if lv.get('tp2') is not None else None}


def last_swing(bars: List[Dict], side: str, after: float, n: int = TRAIL_PIVOT) -> Optional[float]:
    """Останній підтверджений свінг молодшого TF ПІСЛЯ `after` для трейлу:
    LONG — мінімум (стоп під ним), SHORT — максимум. ЧИСТА."""
    b = norm_bars(bars)
    want = 'L' if side == 'LONG' else 'H'
    pts = []
    for i in range(n, len(b) - n):
        if b[i]['t'] < after:
            continue
        if want == 'L' and b[i]['l'] <= min(x['l'] for x in b[i - n:i + n + 1]):
            pts.append(b[i]['l'])
        if want == 'H' and b[i]['h'] >= max(x['h'] for x in b[i - n:i + n + 1]):
            pts.append(b[i]['h'])
    return pts[-1] if pts else None


def manage_step(side: str, plan: Dict, price: float, cur_sl: Optional[float],
                swing: Optional[float] = None, atr_v: float = 0.0,
                fee_pct: float = BE_FEE_PCT) -> Dict:
    """Супровід угоди QM (Quantum Algo / FXNX). ЧИСТА.
    1) ціна дійшла до MPL (точка 2) → стоп у беззбиток + комісії;
    2) ціна пройшла точку 4 → трейл за свінгами молодшого TF;
    стоп НІКОЛИ не розширюється (лише в бік прибутку) і лишається з безпечного
    боку від ціни. → {sl, stage, why} (sl None = не змінювати)."""
    sg = 1 if side == 'LONG' else -1
    entry = float(plan.get('entry') or 0)
    stage = plan.get('m') or 'open'
    out = {'sl': None, 'stage': stage, 'why': ''}
    if not entry or not price:
        return out

    def better(c):
        return c is not None and (cur_sl is None or (c - cur_sl) * sg > 1e-12) and (price - c) * sg > 0

    mpl, p4 = plan.get('mpl'), plan.get('p4')
    cand, why = None, ''
    if mpl is not None and (mpl - entry) * sg > 0 and (price - mpl) * sg >= 0 and stage == 'open':
        be = entry * (1 + sg * fee_pct / 100)
        stage = 'be'
        if better(be):
            cand, why = be, 'MPL (точка 2) досягнуто → стоп у беззбиток + комісії'
    if p4 is not None and (price - p4) * sg >= 0 and stage in ('open', 'be', 'trail'):
        stage = 'trail'
        if swing is not None:
            c = swing - sg * SL_BUF_ATR * (atr_v or 0)
            if better(c) and (cand is None or (c - cand) * sg > 0):
                cand, why = c, 'точку 4 пройдено → трейл за свінгом молодшого TF'
    out.update(sl=cand, stage=stage, why=why)
    return out


def time_stop_due(plan: Dict, now: float, price: float, max_hold_sec: float, min_r: float = 0.5) -> bool:
    """Час утримання вичерпано, а угода не дала ≥ min_r R → вихід за часом. ЧИСТА."""
    if not max_hold_sec or not plan.get('opened_at') or now - plan['opened_at'] < max_hold_sec:
        return False
    sg = 1 if plan.get('side') == 'LONG' else -1
    risk = abs(float(plan.get('entry') or 0) - float(plan.get('sl0') or 0))
    if risk <= 0:
        return False
    return (price - plan['entry']) * sg / risk < min_r


TREND_UA = {'with': '✅ за трендом', 'against': '⚠ ПРОТИ тренду', 'none': '⚖ тренд без напрямку'}


def trend_vs(side, trend) -> str:
    """16.12 (ЧИСТА): угода відносно банера 🧮 VSV-Trend → with / against / none.
    Те саме правило, що в `trend_adjust` (⚖ / немає даних / OFF — 'none')."""
    sd, td = str(side or '').upper(), str(trend or '').upper()
    if td not in ('LONG', 'SHORT'):
        return 'none'
    return 'with' if td == sd else 'against'


def trend_label(t, td) -> str:
    """16.12 (ЧИСТА): людський підпис стану тренду для логу / Telegram."""
    td = str(td or '').upper()
    head = ('🧮 VSV-Trend ' + ('🟢 LONG' if td == 'LONG' else '🔴 SHORT' if td == 'SHORT'
                              else '⚖ рівновага' if td == 'FLAT' else '— немає даних'))
    if t == 'against':
        return head + ' · ⚠ угода ПРОТИ тренду — TP-1 на ½ шляху QML → точка 4'
    if t == 'with':
        return head + ' · ✅ угода за трендом'
    return head


def trade_trend_view(pos, live) -> Optional[Dict]:
    """16.12 (ЧИСТА): угода QM ↔ 🧮 VSV-Trend для таблиць угод (бот + інфосайт):
    стан на ВХОДІ (`pos['qm']['trend']`) і ЗАРАЗ (живий банер). Не-QM угода → None."""
    q = (pos or {}).get('qm')
    if not isinstance(q, dict):
        return None
    side = (pos or {}).get('side')
    return {'open': q.get('trend') or trend_vs(side, q.get('trend_dir')), 'open_dir': q.get('trend_dir'),
            'now': trend_vs(side, live), 'now_dir': live if live in ('LONG', 'SHORT', 'FLAT') else None,
            'tp1_kind': q.get('tp1_kind')}


def signal_text(S: str, d: Dict, src: str) -> str:
    side = d.get('side')
    ic = '🟢' if side == 'LONG' else '🔴'
    fp = lambda v: f'{v:.6g}' if isinstance(v, (int, float)) else '—'
    return (f"🔱 <b>Quasimodo</b> · {ic} <b>{side}</b> · #{S}\n"
            f"💵 Вхід: <code>{fp(d.get('entry'))}</code> · QML <code>{fp(d.get('qml'))}</code>\n"
            f"🛑 SL: <code>{fp(d.get('sl'))}</code> · 🎯 TP1: <code>{fp(d.get('tp1'))}</code>"
            + (f" · TP2: <code>{fp(trade_targets(d).get('tp2'))}</code>" if trade_targets(d).get('tp2') is not None else '')
            + (f" · R:R {d.get('rr1')}" if d.get('rr1') is not None else '') + "\n"
            f"📊 Score {d.get('score')} ({d.get('grade')}) · {SRC_UA.get(src, src)}"
            + (f"\n{trend_label(d.get('trend'), d.get('trend_dir'))}" if d.get('trend') else ''))


# ── 📦 ВХІД ЗА VOB 5m (09.12) ───────────────────────────────────────────
ENTRY_MODES = ('retest', 'vob5', 'signal')
VOB_MODES = ('retest', 'vob5')         # входи за VOB (R:R вхід не вирішує)
VOB_TF, VOB_TF_SEC, VOB_FETCH = '5m', 300, 300
VOB_PARAMS = {'swing_length': 10, 'ob_end_method': 'Wick', 'max_atr_mult': 3.5,
              'zone_count': 'Low', 'combine_obs': True}
ENTRY_STAGES = ('signal',)    # 09.12 (уточнення): усі правила патерну відпрацьовані
# 13.12: режим «retest» — вхід уже на етапі РЕТЕСТУ зони QML (патерн валідний)
RETEST_STAGES = ('retest', 'signal')
VALID_ENTRY_STAGES = ('retest', 'signal')


def entry_stages(mode: str) -> tuple:
    return RETEST_STAGES if mode == 'retest' else ENTRY_STAGES


def entry_valid(en) -> bool:
    """10.12: вхід за VOB 5m зроблено за ПОВНІСТЮ сформованим патерном (етап 'signal':
    Sweep → MSS → ретест → закриття-підтвердження). Записи 09.12 без етапу або з MSS /
    ретестом — вхід попередньої версії, не рахуємо."""
    return isinstance(en, dict) and en.get('stage') in VALID_ENTRY_STAGES


def retest_entry_decide(side: str, obs15: Optional[Dict], obs5: Optional[Dict]) -> Dict:
    """13.12 — вхід QM на РЕТЕСТІ зони QML (ЧИСТА). Головний пріоритет — ОСТАННІ
    на графіку VOB 15m і VOB 5m (РІВНО `latest_ob` детектора, не breaker):
      • 15m у бік І 5m у бік → `ok` (відкриваємо одразу);
      • 15m у бік, 5m проти / немає / зламаний → `wait5` (чекаємо, поки останнім
        на графіку стане VOB 5m у бік; патерн мусить лишатись валідним);
      • 15m проти / немає / зламаний → `no15` — вхід не розглядаємо (решту
        варіантів QM не беремо).
    → {'state', 'q15', 's5', 'vob', 'vob15', 'why'}."""
    sd = str(side or '').upper()
    out = {'state': 'no15', 'q15': 'none', 's5': None, 'vob': None, 'vob15': None, 'why': ''}
    if sd not in ('LONG', 'SHORT'):
        out['why'] = 'немає боку'
        return out
    s15, lo15, ft15 = _latest_side(obs15)
    s5, lo5, ft5 = _latest_side(obs5)
    if lo15 is not None:
        out['vob15'] = {'side': s15, 't': int(ft15), 'breaker': bool(lo15.get('breaker'))}
    if lo5 is not None:
        try:
            top, bot = float(lo5['top']), float(lo5['bottom'])
        except (KeyError, TypeError, ValueError):
            top = bot = None
        out['vob'] = {'side': s5, 't': int(ft5), 'top': top, 'bottom': bot,
                      'breaker': bool(lo5.get('breaker'))}
    out['q15'] = 'with' if s15 == sd else ('against' if s15 else 'none')
    out['s5'] = s5
    if s15 != sd:
        out['why'] = ('останній VOB 15m ' + ('проти' if s15 else ('зламаний' if lo15 is not None else 'відсутній'))
                      + ' — вхід не розглядаємо')
        return out
    if s5 == sd:
        out['state'] = 'ok'
        out['why'] = f'📦 останні VOB 15m і VOB 5m — {sd}'
    else:
        out['state'] = 'wait5'
        out['why'] = ('VOB 15m у бік, останній VOB 5m ' + ('проти' if s5 else 'відсутній / зламаний')
                      + f' — чекаємо VOB 5m {sd}')
    return out


def trend_adjust(side: str, lv: Optional[Dict], qml, trend) -> Optional[Dict]:
    """13.12 — банер 🧮 VSV-Trend (ЧИСТА). Угода ЗА трендом — рівні без змін;
    ПРОТИ тренду — TP-1 на ½ шляху між рівнем QML і точкою 4 (раніше фіксуємо
    частину й вмикаємо трейл ШІ). Тренд ⚖ / немає даних — як за трендом
    (не карається). → копія lv + `trend` (with / against / none), `trend_dir`,
    `tp1_kind` (p4 / mid), `tp1_p4` (точка 4)."""
    if not lv:
        return lv
    sd = str(side or '').upper()
    td = str(trend or '').upper()
    t = 'with' if td == sd else ('against' if td in ('LONG', 'SHORT') else 'none')
    out = dict(lv, trend=t, trend_dir=td or None, tp1_kind='p4', tp1_p4=lv.get('tp1'))
    if t != 'against' or lv.get('tp1') is None or qml is None:
        return out
    sg = 1 if sd == 'LONG' else -1
    try:
        entry, risk = float(lv['entry']), float(lv['risk'])
        mid = (float(qml) + float(lv['tp1'])) / 2.0
    except (KeyError, TypeError, ValueError):
        return out
    if (mid - entry) * sg <= 0 or risk <= 0:
        return out                     # ціна вже за серединою — лишаємо точку 4
    out.update(tp1=mid, tp1_kind='mid', rr1=round((mid - entry) * sg / risk, 2))
    return out


def trade_context(S: str, d: Dict, src: str = '', tf: str = '1h', ltf: str = '15m') -> Dict:
    """13.12: УСЕ про патерн QM для «Хронології угоди» і карти на графіку (ЧИСТА).
    Кладеться на позицію (`pos['qm']`), їде в закритий запис і архів досліджень."""
    d = d or {}
    pt = lambda x: ({'t': x.get('t'), 'p': x.get('p')} if isinstance(x, dict) else None)
    tg = trade_targets(d) if d.get('entry') else {}
    return {'v': 1, 'S': S, 'side': d.get('side'), 'key': d.get('key'), 'src': src, 'tf': tf, 'ltf': ltf,
            'mode': d.get('entry_mode') or d.get('entry_by'), 'score': d.get('score'),
            'grade': d.get('grade'), 'parts': d.get('parts'),
            'h1': pt(d.get('h1')), 'l1': pt(d.get('l1')), 'head': pt(d.get('head')), 'mss': pt(d.get('mss')),
            'qml': d.get('qml'), 'zone': d.get('zone'), 'atr': d.get('atr'),
            'times': {k: v for k, v in (d.get('times') or {}).items() if isinstance(v, (int, float))},
            'entry': d.get('entry'), 'sl': d.get('sl'), 'tp1': d.get('tp1'),
            'tp1_p4': d.get('tp1_p4', d.get('tp1')), 'tp1_kind': d.get('tp1_kind') or 'p4',
            'tp2': d.get('tp2') or tg.get('tp2'), 'tp2_kind': tg.get('tp2_kind'),
            'rr1': d.get('rr1'), 'rr2': d.get('rr2'), 'risk_pct': d.get('risk_pct'),
            'trend': d.get('trend'), 'trend_dir': d.get('trend_dir'),
            'q15': d.get('q15'), 'vob': d.get('vob'), 'vob15': d.get('vob15'),
            'touches': d.get('touches'), 'pd_pct': d.get('pd_pct'), 'disp_atr': d.get('disp_atr'),
            'pattern_stage': d.get('pattern_stage') or d.get('stage'), 'sig_t': d.get('sig_t')}


def qm_journey(qm: Optional[Dict]) -> List[Dict]:
    """13.12: події патерну QM для «Шляху монети» в хронології угоди (ЧИСТА)."""
    if not isinstance(qm, dict):
        return []
    fp = lambda v: ('—' if v is None else f'{float(v):.6g}')
    out = []
    pts = {'potential': qm.get('h1'), 'sweep': qm.get('head'), 'mss': qm.get('mss')}
    for st in STAGES:
        t = (qm.get('times') or {}).get(st)
        if not t:
            continue
        p = (pts.get(st) or {}).get('p') if isinstance(pts.get(st), dict) else None
        txt = f"🔱 QM {qm.get('side') or ''} · {STAGE_UA.get(st, st)}"
        if st == 'potential' and qm.get('l1'):
            txt += f" · H1 {fp((qm.get('h1') or {}).get('p'))} · L1 {fp((qm.get('l1') or {}).get('p'))}"
        elif st == 'retest':
            txt += f" · QML {fp(qm.get('qml'))}"
        elif p is not None:
            txt += f' · {fp(p)}'
        out.append({'t': float(t), 'event': 'qm', 'source': 'QM', 'side': qm.get('side'),
                    'detail': txt, 'x': {'stage': st}})
    et = (qm.get('times') or {}).get('entry') or qm.get('sig_t')
    if et:
        tr = {'with': 'за трендом VSV-Trend', 'against': 'ПРОТИ тренду VSV-Trend — TP-1 на ½ (QML → точка 4)',
              'none': 'тренд VSV-Trend без напрямку'}.get(qm.get('trend') or '', '')
        v15 = (qm.get('vob15') or {}).get('side')
        v5 = (qm.get('vob') or {}).get('side')
        txt = (f"🔱 QM вхід {qm.get('side') or ''} @ {fp(qm.get('entry'))} · Score {qm.get('score')} ({qm.get('grade')})"
               f" · VOB 15m {v15 or '—'} · VOB 5m {v5 or '—'} · SL {fp(qm.get('sl'))}"
               f" · TP-1 {fp(qm.get('tp1'))}" + (f" · TP-2 {fp(qm.get('tp2'))}" if qm.get('tp2') is not None else
                                                 ' · після TP-1 → беззбиток + трейл ШІ') + (f' · {tr}' if tr else ''))
        out.append({'t': float(et), 'event': 'qm', 'source': 'QM', 'side': qm.get('side'),
                    'detail': txt, 'x': {'stage': 'entry'}})
    return out


def vob_entry_check(side: str, obs: Optional[Dict], after_t, swing_length: int = 10,
                    tf_sec: int = VOB_TF_SEC) -> Dict:
    """Підтвердження входу сформованого QM: РІВНО `latest_ob` детектора Volumized
    OB над 5m-свічками з живою (той самий бокс, що на графіку бота), що став
    ВИДИМИМ (formation_time + swing·5m) ПІСЛЯ MSS патерну. ЧИСТА.
    → {'state': ok | against | wait, 'vob', 'why'}:
      • ok — блок у бік угоди, не breaker → відкриваємо;
      • against — блок проти: це звичайний відкат до зони QML, патерн живий →
        чекаємо наступного блоку (не відкидаємо);
      • wait — нового блоку після MSS ще немає / він зламаний."""
    sd = str(side or '').upper()
    out = {'state': 'wait', 'vob': None, 'why': 'чекаємо VOB 5m після MSS'}
    lo = (obs or {}).get('latest_ob') if obs else None
    try:
        at = float(after_t or 0)
    except (TypeError, ValueError):
        at = 0.0
    if not lo or sd not in ('LONG', 'SHORT') or at <= 0:
        return out
    try:
        ft = float(lo.get('formation_time') or lo.get('start_time') or 0)
    except (TypeError, ValueError):
        ft = 0.0
    if ft > 1e11:
        ft /= 1000.0
    seen = ft + max(1, int(swing_length or 1)) * tf_sec if ft else 0.0
    if not seen or seen < at or lo.get('breaker'):
        return out
    vside = 'LONG' if lo.get('type') == 'Bull' else 'SHORT'
    try:
        top, bot = float(lo['top']), float(lo['bottom'])
    except (KeyError, TypeError, ValueError):
        top = bot = None
    out['vob'] = {'side': vside, 't': int(ft), 'seen_t': int(seen), 'top': top, 'bottom': bot}
    if vside == sd:
        out.update(state='ok', why=f'📦 VOB 5m {vside} у бік угоди')
    else:
        out.update(state='against', why=f'📦 VOB 5m {vside} проти — відкат, чекаємо наступний блок')
    return out


def _latest_side(obs: Optional[Dict]) -> Tuple[Optional[str], Optional[Dict], float]:
    """`latest_ob` детектора → (бік | None для breaker / немає, блок, момент видимості)."""
    lo = (obs or {}).get('latest_ob') if obs else None
    if not lo:
        return None, None, 0.0
    try:
        ft = float(lo.get('formation_time') or lo.get('start_time') or 0)
    except (TypeError, ValueError):
        ft = 0.0
    if ft > 1e11:
        ft /= 1000.0
    if lo.get('breaker'):
        return None, lo, ft
    return ('LONG' if lo.get('type') == 'Bull' else 'SHORT'), lo, ft


def vob_entry_decide(side: str, obs5: Optional[Dict], obs15: Optional[Dict], wait_from=None,
                     swing_length: int = 10) -> Dict:
    """10.12 — правило входу сформованого QM (ЧИСТА):
      • перший погляд (`wait_from` = None): ОСТАННІЙ VOB 5m на графіку в бік угоди
        (не breaker) → `ok` одразу. 15m — лише уточнення якості: останній VOB 15m теж у
        бік → `q15='with'` (повне підтвердження), інакше `against` / `none` (гірший
        варіант, але НЕ блокує);
      • останнього VOB 5m у бік немає → `wait`: далі чекаємо НОВИЙ VOB 5m у бік, тобто
        блок, що став видимим (ft + swing·5m) ПІСЛЯ `wait_from`; новий блок проти →
        `against` (відкат, чекаємо далі).
    → {'state', 'mode': last | new, 'q15', 'vob', 'vob15', 'why'}."""
    sd = str(side or '').upper()
    out = {'state': 'wait', 'mode': 'last' if wait_from is None else 'new', 'q15': 'none',
           'vob': None, 'vob15': None, 'why': ''}
    if sd not in ('LONG', 'SHORT'):
        out['why'] = 'немає боку'
        return out
    s5, lo5, ft5 = _latest_side(obs5)
    seen5 = ft5 + max(1, int(swing_length or 1)) * VOB_TF_SEC if ft5 else 0.0
    if lo5 is not None:
        try:
            top, bot = float(lo5['top']), float(lo5['bottom'])
        except (KeyError, TypeError, ValueError):
            top = bot = None
        out['vob'] = {'side': s5, 't': int(ft5), 'seen_t': int(seen5), 'top': top, 'bottom': bot,
                      'breaker': bool(lo5.get('breaker'))}
    if wait_from is None:
        if s5 == sd:
            out['state'] = 'ok'
            out['why'] = f'📦 останній VOB 5m {sd} на графіку'
        else:
            out['why'] = ('останній VOB 5m проти' if s5 else
                          'останнього VOB 5m у бік немає') + ' — чекаємо НОВИЙ VOB 5m у бік'
    else:
        try:
            wf = float(wait_from)
        except (TypeError, ValueError):
            wf = 0.0
        if not s5 or seen5 <= wf:
            out['why'] = 'чекаємо НОВИЙ VOB 5m у бік угоди'
        elif s5 == sd:
            out['state'] = 'ok'
            out['why'] = f'📦 новий VOB 5m {sd} у бік угоди'
        else:
            out['state'] = 'against'
            out['why'] = f'📦 новий VOB 5m {s5} проти — відкат, чекаємо наступний'
    s15, lo15, ft15 = _latest_side(obs15)
    if lo15 is not None:
        out['vob15'] = {'side': s15, 't': int(ft15), 'breaker': bool(lo15.get('breaker'))}
    out['q15'] = 'with' if s15 == sd else ('against' if s15 else 'none')
    if out['state'] == 'ok':
        out['why'] += (' · ✅ 15m теж у бік (повне підтвердження)' if out['q15'] == 'with' else
                       ' · ⚠ 15m ' + ('проти' if out['q15'] == 'against' else 'немає') +
                       ' (гірший варіант, не блокує)')
    return out


def entry_levels(d: Dict, price) -> Optional[Dict]:
    """Рівні угоди на ВХОДІ за VOB (ЧИСТА): вхід = поточна ціна, SL = стоп патерну
    (голова ± 0.1·ATR, не ближче 1·ATR від входу), цілі — те саме правило
    `pick_targets` (TP-1 точка 4, TP-2 0.618 / 2R). R:R лише рахується."""
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    side = (d or {}).get('side')
    if price <= 0 or side not in ('LONG', 'SHORT'):
        return None
    sg = 1 if side == 'LONG' else -1
    head = d.get('head')
    head = head.get('p') if isinstance(head, dict) else head
    a = float(d.get('atr') or 0)
    sl = d.get('sl_plan')
    if sl is None:
        if head is None:
            return None
        sl = float(head) - sg * SL_BUF_ATR * a
    sl = float(sl)
    if head is not None and (price - float(head)) * sg <= 0:
        return None                     # ціна за головою — патерн зламано
    if (price - sl) * sg < SL_MIN_ATR * a:
        sl = price - sg * SL_MIN_ATR * a
    risk = (price - sl) * sg
    if risk <= 0:
        return None
    tp1 = d.get('tp1')
    ext = d.get('tgt_ext')
    if ext is None and tp1 is not None and head is not None:
        ext = float(tp1) + sg * EXT_K * abs(float(tp1) - float(head))
    tg = pick_targets(side, price, risk, tp1, ext)
    return dict(tg, entry=price, sl=sl, risk=risk, planned=False,
                risk_pct=round(risk / price * 100, 2))


def retest_at_zone(d: Dict, lo, hi) -> Optional[bool]:
    """20.12 — ЧИСТА: чи ціна ЗАРАЗ на ретесті зони QML (вимога: «угода валідна
    саме при наявності останніх VOB 15m і VOB 5m у потрібну сторону НА МОМЕНТ
    РЕТЕСТУ зони»). `lo`/`hi` — діапазон останніх RETEST_BARS свічок 5m (з
    живою). Зона розширюється на RETEST_NEAR_ATR·ATR. Немає даних → None."""
    z = d.get('zone')
    try:
        zlo, zhi = sorted(float(v) for v in z)
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    try:
        a = float(d.get('atr') or 0)
    except (TypeError, ValueError):
        a = 0.0
    near = max(0.0, a) * RETEST_NEAR_ATR
    return bool(lo <= zhi + near and hi >= zlo - near)


def entry_window(d: Dict, price) -> Tuple[str, str]:
    """15.12: чи ціна ще в «вікні входу» патерну (ЧИСТА). `done` — ціна вже пройшла
    точку 4 (TP1): рух відпрацьовано без нас, патерн знімаємо; `late` — пройдено більше
    ENTRY_LATE_SHARE шляху QML → точка 4: входити звідси невигідно (стоп за головою далеко,
    ціль близько), чекаємо повернення до зони; `ok` — вхід дозволено. Немає даних → ok."""
    try:
        price = float(price)
        qml, tp1 = float(d.get('qml')), float(d.get('tp1'))
    except (TypeError, ValueError):
        return 'ok', ''
    sg = 1 if d.get('side') == 'LONG' else -1
    leg = (tp1 - qml) * sg
    if leg <= 0:
        return 'ok', ''
    done = (price - qml) * sg
    if done >= leg:
        return 'done', REASON_UA['tp1_passed']
    if done > ENTRY_LATE_SHARE * leg:
        return 'late', (f'⏳ запізно: ціна пройшла {done / leg * 100:.0f}% шляху QML → точка 4 — '
                        'чекаємо повернення до зони')
    return 'ok', ''


# ── рушій ─────────────────────────────────────────────────────────────────
DB_SETTINGS = 'qm_settings_v1'
DB_STATE = 'qm_state_v1'
DB_ARCHIVE = 'qm_archive_v1'     # 21.12: архів патернів по монеті (графік кабінету)
ARCH_PER = 30                    # патернів на монету
ARCH_SYMS = 400                  # монет в архіві
ARCH_DAYS = 30                   # старше — геть
ARCH_KEYS = ('side', 'key', 'stage', 'h1', 'l1', 'head', 'mss', 'zone', 'qml', 'score', 'grade',
             'tp1', 'mpl', 'atr', 'why', 'why_ua', 'trend', 'trend_dir')


def arch_record(d: Dict, now: float, prev: Optional[Dict] = None, ended=None,
                entry: Optional[Dict] = None) -> Optional[Dict]:
    """ЧИСТА (21.12): патерн → запис архіву (лише геометрія для графіка + результат).
    Архівуємо патерн від MSS (зародження / sweep — ще не QM). Поля попереднього
    запису того самого патерну зберігаються (етап не відкочується, вхід лишається)."""
    if not isinstance(d, dict) or d.get('side') not in ('LONG', 'SHORT') or not d.get('key'):
        return None
    tm = {k: v for k, v in (d.get('times') or {}).items() if isinstance(v, (int, float))}
    if 'mss' not in tm and not (prev or {}).get('times', {}).get('mss'):
        return None
    out = dict(prev or {})
    for k in ARCH_KEYS:
        v = d.get(k)
        if v is not None:
            out[k] = v
    pt = dict(out.get('times') or {})
    pt.update(tm)
    out['times'] = pt
    st_old, st_new = (prev or {}).get('stage'), d.get('stage')
    if st_old in STAGES and st_new in STAGES and STAGES.index(st_new) < STAGES.index(st_old):
        out['stage'] = st_old                     # етап архіву не відкочується
    if entry:
        out['entry'] = entry
        out['stage'] = 'signal'
    if ended:
        out['ended'] = float(ended)
    out['upd'] = float(now)
    out.setdefault('first', float(now))
    return out


def arch_prune(arch: Dict, now: float) -> Dict:
    """ЧИСТА: стеля архіву — ≤ARCH_PER на монету, ≤ARCH_SYMS монет, ≤ARCH_DAYS днів."""
    out = {}
    for S, rows in (arch or {}).items():
        rs = [r for r in (rows or []) if isinstance(r, dict)
              and now - float(r.get('upd') or 0) < ARCH_DAYS * 86400]
        rs.sort(key=lambda r: float(r.get('first') or 0))
        if rs:
            out[S] = rs[-ARCH_PER:]
    if len(out) > ARCH_SYMS:
        keep = sorted(out, key=lambda S: max(float(r.get('upd') or 0) for r in out[S]))[-ARCH_SYMS:]
        out = {S: out[S] for S in keep}
    return out
DEFAULTS = {'enabled': True, 'tf': '1h', 'ltf': '15m', 'src_wl': True, 'src_sprw': True, 'src_scan': True,
            'min_score': 65, 'tg': True, 'trade': False, 'learn_gate': True, 'max_coins': 150,
            'paper': True, 'paper_min_score': 50, 'paper_min_rr': 1.0,
            # 09.12: вхід = повністю визначений патерн (етап «сигнал»: ретест + закриття —
            # це правила САМОГО патерну) + VOB 5m у бік угоди;
            # R:R до входу НЕ вирішує (рахується вже на вході, для плану й статистики).
            # 'signal' — стара тактика (ретест + закриття LTF + ворота R:R).
            # 13.12: «retest» — вхід на РЕТЕСТІ QML за останніми VOB 15m + VOB 5m у бік,
            # супровід: до TP-1 лише SL / TP-1, після TP-1 — трейл ШІ; проти банера
            # 🧮 VSV-Trend TP-1 = ½ шляху QML → точка 4.
            'entry_mode': 'retest',
            # 16.12: угоди QM ЛИШЕ ЗА ТРЕНДОМ банера 🧮 VSV-Trend (проти тренду і без
            # напрямку — не відкриваємо). True = дозволити й проти тренду (TP-1 на ½).
            'counter_trend': False,
            # 08.12 професійні ворота і супровід
            'min_rr': 1.5,            # R:R від входу до точки 4 (Quantum Algo)
            'btc_gate': True,         # ₿ BTC на старшому TF не проти угоди
            'htf_gate': False,        # старший TF самої монети не проти
            'min_vol_usd': 5_000_000,  # фільтр ліквідності: обіг 24 год ($), 0 = вимк
            'manage': True,           # супровід: БЗ на MPL → трейл після точки 4 → час
            'max_hold_bars': 48}      # вихід за часом: N свічок TF без ≥0.5R (0 = вимк)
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
GONE_MAX = 3000
GONE_TTL = 7 * 86400
SIG_KEEP_SEC = 4 * 3600       # сигнал лишається в таблиці 4 год, далі — у журнал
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
    for k, lo, hi in (('min_rr', 0.0, 10.0), ('paper_min_rr', 0.0, 10.0), ('min_vol_usd', 0.0, 1e10), ('max_hold_bars', 0, 500)):
        try:
            s[k] = max(lo, min(hi, float(s[k])))
        except (TypeError, ValueError):
            s[k] = DEFAULTS[k]
    s['max_hold_bars'] = int(s['max_hold_bars'])
    if s.get('entry_mode') not in ENTRY_MODES:
        s['entry_mode'] = DEFAULTS['entry_mode']
    for k in ('enabled', 'src_wl', 'src_sprw', 'src_scan', 'tg', 'trade', 'learn_gate', 'paper',
              'btc_gate', 'htf_gate', 'manage', 'counter_trend'):
        s[k] = bool(s[k])
    return s


def is_hot(d: Dict) -> bool:
    """Чи потрібен молодший TF кандидату (економія запитів). ЧИСТА."""
    st = (d or {}).get('stage')
    if st == 'retest':
        return True
    if st != 'mss':
        return False
    da = d.get('dist_atr')
    return da is None or da <= NEAR_ZONE_ATR


def history_of(d: Dict) -> List[Dict]:
    """Хронологія етапів патерну (зародження → реалізація): [{stage, t, ua}]. ЧИСТА."""
    tm = d.get('times') or {}
    out = [{'stage': s, 't': tm[s], 'ua': STAGE_UA.get(s, s)}
           for s in STAGES + ('broken', 'expired', 'exhausted') if s in tm]
    out.sort(key=lambda x: x['t'])
    return out


class QmEngine:
    def __init__(self, db=None, md=None, get_universe=None, notify=None, trade=None, log=None, paper=None,
                 trend=None):
        self.db = db
        self._trend_fn = trend         # 13.12: напрямок банера 🧮 VSV-Trend (тестовий хук)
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
        self._trades: Dict = {}       # 'SYM|R|S' → план супроводу угоди QM
        self._btc_bias = 0            # напрямок BTC на старшому TF (htf_bias), оновлюється раз на TF
        self._illiq: Dict = {}        # SYM → обіг 24 год (монети нижче порогу ліквідності)
        self._sup_at = 0.0
        self._gone: Dict = {}         # 'SYM|key' → час: патерн відпрацьовано / знято — більше НЕ ведемо
        self._sup_ltf = 0
        self._entered: Dict = {}      # 'SYM|key' → час входу за VOB (один вхід на патерн)
        self._arch: Dict = {}         # 21.12: SYM → [патерни] (архів для графіка)
        self._arch_dirty = False
        self._v5: Dict = {}           # 'SYM|key' → останній стан перевірки VOB 5m (показ)
        self._rng5: Dict = {}         # 20.12: SYM → (low, high) останніх свічок 5m (момент ретесту)
        self._vwait: Dict = {}        # 10.12: 'SYM|key' → з якого моменту чекаємо НОВИЙ VOB 5m
        self._v5_done = 0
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
                self._trades = dict(st.get('trades') or {})
                self._gone = dict(st.get('gone') or {})
                # 10.12: входи попередньої версії (09.12, вхід уже на MSS / ретесті без
                # підтвердження) — не вважаємо входом за повністю сформованим патерном
                ent = dict(st.get('entered') or {})
                self._entered = {k: v for k, v in ent.items() if entry_valid(v)}
                self._stat['legacy_entries'] = len(ent) - len(self._entered)
                self._btc_bias = int(st.get('btc') or 0)
                self._vwait = {k: float(v) for k, v in (st.get('vwait') or {}).items()
                               if k not in self._entered and k not in self._gone}
        except Exception:
            pass

        try:
            ar = db.get_setting(DB_ARCHIVE, None) if db else None
            if isinstance(ar, str):
                ar = json.loads(ar)
            if isinstance(ar, dict):
                self._arch = arch_prune(ar, time.time())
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
                        'fired': dict(sorted(self._fired.items(), key=lambda kv: kv[1])[-800:]),
                        'trades': self._trades, 'btc': self._btc_bias,
                        'entered': dict(sorted(self._entered.items(),
                                               key=lambda kv: (kv[1] or {}).get('t', 0)
                                               if isinstance(kv[1], dict) else kv[1])[-GONE_MAX:]),
                        'gone': dict(sorted(self._gone.items(), key=lambda kv: kv[1])[-GONE_MAX:]),
                        'vwait': dict(sorted(self._vwait.items(), key=lambda kv: kv[1])[-GONE_MAX:])}
            self.db.set_setting(DB_STATE, blob)
            self._dirty = False
            if self._arch_dirty:
                with self._lock:
                    self._arch = arch_prune(self._arch, time.time())
                    ab = {S: list(v) for S, v in self._arch.items()}
                self.db.set_setting(DB_ARCHIVE, ab)
                self._arch_dirty = False
        except Exception as e:
            self._stat['last_err'] = f'збереження: {e}'[:200]

    def stats(self) -> Dict:
        with self._lock:
            recs = list(self._shadow)
            pats = list(self._done) + [dict(d, src=t.get('src')) for t in self._track.values()
                                       for d in (t.get('LONG'), t.get('SHORT')) if d]
            done = list(self._done)
        st = stats(recs)
        st['funnel'] = funnel(pats)
        st['removed'] = removal_stats(done)
        st['gates'] = gate_stats(recs)
        return st

    def state(self) -> Dict:
        rows = []
        tdir = self._trend_dir()          # 16.12: живий тренд — ДО локу (банер бере лок FF)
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
                                 'mpl': d.get('mpl'), 'tgt_ext': d.get('tgt_ext'), 'rr1': d.get('rr1'),
                                 'rr_plan': d.get('rr_plan'), 'rr_ext': d.get('rr_ext'),
                                 'head_atr': d.get('head_atr'), 'bos_atr': d.get('bos_atr'),
                                 'vol_sweep': d.get('vol_sweep'), 'vol_mss': d.get('vol_mss'),
                                 'trend_steps': d.get('trend_steps'), 'btc': d.get('btc'),
                                 'gate': d.get('gate'), 'why': d.get('why'), 'why_ua': d.get('why_ua'),
                                 'sl_plan': d.get('sl_plan'), 'dist_atr': d.get('dist_atr'),
                                 'history': history_of(d), 'seen': d.get('seen'), 'key': d.get('key')})
                    gk = f"{S}|{d.get('key')}"
                    rows[-1]['v5'] = self._v5.get(gk)
                    rows[-1]['entered'] = self._entered.get(gk)
                    en = self._entered.get(gk)
                    # 16.12: тренд — зараз і на момент входу (попередження «проти тренду»)
                    rows[-1]['trend_dir_now'] = tdir
                    rows[-1]['trend_block'] = trend_block(side, tdir, self._settings)[0]   # 16.12
                    rows[-1]['trend_now'] = trend_vs(side, tdir)
                    if isinstance(en, dict) and en.get('trend'):
                        rows[-1]['trend'] = en.get('trend')
                        rows[-1]['trend_dir'] = en.get('trend_dir')
                    ok_en = entry_valid(en)
                    rows[-1]['entry_ok'] = (ok_en if self._settings.get('entry_mode') in VOB_MODES
                                            else d.get('stage') == 'signal')
                    lv = plan_levels(d)
                    if ok_en:
                        # 10.12: угоду відкрито за ПОВНІСТЮ сформованим патерном — етапи й час
                        # беремо з моменту входу (пізніший перерахунок без 15m може «відкотити»
                        # етап на MSS, а ретест на графіку вже був)
                        rows[-1]['stage'] = 'signal'
                        rows[-1]['stage_ua'] = STAGE_UA.get('signal')
                        rows[-1]['times'] = dict(d.get('times') or {}, **(en.get('times') or {}))
                        rows[-1]['history'] = history_of(dict(d, times=rows[-1]['times']))
                    if ok_en and en.get('lv'):
                        lv = en['lv']          # угоду відкрито — рівні ВХОДУ (для графіка — план патерну)
                        rows[-1]['entry'] = en.get('price')
                    rows[-1]['lv'] = lv
                    if lv and self._settings.get('entry_mode') in VOB_MODES:
                        g_ok, g_why = trade_gate(d, dict(self._settings, rr_basis='none'),
                                                 self._btc_bias if S != 'BTCUSDT' else 0)
                        rows[-1]['gate'] = 'ok' if g_ok else g_why
                    elif lv:          # 08.12: ворота угоди — і для планових рівнів (одне правило з угодою)
                        g_ok, g_why = trade_gate(dict(d, rr1=lv.get('rr1')), self._settings,
                                                 self._btc_bias if S != 'BTCUSDT' else 0)
                        rows[-1]['gate'] = 'ok' if g_ok else g_why
            done = list(self._done[-60:])
        rows.sort(key=lambda r: (-(STAGES.index(r['stage']) if r['stage'] in STAGES else -1),
                                 -(r.get('score') or 0)))
        st = self.stats()
        with self._lock:
            trades = [dict(v, key=k) for k, v in self._trades.items()]
            illiq = len(self._illiq)
        return {'settings': self.settings(), 'stat': dict(self._stat, illiquid=illiq), 'rows': rows,
                'recent': done[::-1], 'stats': st, 'stage_ua': STAGE_UA, 'src_ua': SRC_UA,
                'reason_ua': REASON_UA, 'trades': trades, 'btc': self._btc_bias, 'trend_dir': tdir,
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
        # Етап 0 · фільтр ліквідності ДО пошуку патернів: неліквідну монету не
        # ведемо зовсім (найбільша економія і захист від «шпильок»). Відкриті
        # тіні по ній доводимо до кінця.
        mv = float(s.get('min_vol_usd') or 0)
        to = turnover_24h(mb, TF_SEC[tf]) if mv > 0 else None
        if to is not None and to < mv:
            with self._lock:
                self._illiq[S] = round(to)
                old = self._track.pop(S, None) or {}
                for side in ('LONG', 'SHORT'):
                    o = old.get(side)
                    if o and 'mss' in (o.get('times') or {}) and o.get('stage') not in DEAD:
                        self._end(dict(o, S=S, src=src, why='illiquid',
                                       why_ua=REASON_UA['illiquid']), now)
            self._apply(S, src, {'LONG': None, 'SHORT': None}, now, mb, mb, keep=False)
            return
        with self._lock:
            self._illiq.pop(S, None)
        lb = self._closed(self._fetch(S, ltf, FETCH_LTF), ltf, now) if need_ltf else None
        res = detect_both(mb, TF_SEC[tf], lb)
        for side, d in res.items():
            if d:
                d['btc'] = (self._btc_bias if side == 'LONG' else -self._btc_bias) if S != 'BTCUSDT' else 0
        self._apply(S, src, res, now, lb or mb, mb)

    def _arch_put(self, S: str, d: Dict, now: float, ended=None, entry=None) -> None:
        """Під локом: оновити запис патерну в архіві монети (21.12)."""
        rows = self._arch.setdefault(S, [])
        k = (d or {}).get('key')
        side = (d or {}).get('side')
        idx = next((i for i, r in enumerate(rows) if r.get('key') == k and r.get('side') == side), None)
        rec = arch_record(d, now, rows[idx] if idx is not None else None, ended=ended, entry=entry)
        if not rec:
            return
        if idx is None:
            rows.append(rec)
            if len(rows) > ARCH_PER * 2:
                del rows[:-ARCH_PER]
        elif rec == rows[idx]:
            return
        else:
            rows[idx] = rec
        self._arch_dirty = True
        self._dirty = True

    def archive(self, S: str) -> List[Dict]:
        """🔱 Архів патернів монети (21.12) — для кнопки QM на графіку. Лише читання."""
        S = str(S or '').upper()
        with self._lock:
            rows = [dict(r) for r in self._arch.get(S) or []]
        return sorted(rows, key=lambda r: float(r.get('first') or 0))

    def _end(self, p: Dict, now: float) -> None:
        """Патерн завершено (під локом): у журнал причин зняття + пам'ять мозку."""
        rec = dict(p, ended=now)
        self._done.append(rec)
        if p.get('S'):
            self._arch_put(p['S'], p, now, ended=now)
        self._done = self._done[-DONE_MAX:]
        self._mem_q.append(removal_case(rec))
        self._dirty = True

    def _apply(self, S: str, src: str, res: Dict, now: float, follow_bars, main_bars=None,
               keep: bool = True) -> None:
        events = []
        with self._lock:
            tr = self._track.setdefault(S, {}) if keep else {}
            tr['src'], tr['ts'] = src, now
            for side in ('LONG', 'SHORT'):
                d = res.get(side)
                old = tr.get(side)
                if old and (not d or d.get('key') != old.get('key')):
                    if old.get('logged'):
                        pass
                    elif old.get('stage') in TERMINAL or STAGES.index(old.get('stage', 'potential')) >= 2:
                        why = old.get('why') or ('gone' if old.get('stage') not in TERMINAL else None)
                        self._end(dict(old, S=S, src=src, why=why,
                                       why_ua=old.get('why_ua') or REASON_UA.get(why or '', '')), now)
                    tr.pop(side, None)
                if not d:
                    continue
                gk = f"{S}|{d['key']}"
                if gk in self._gone:
                    # 08.12: патерн уже знято / відпрацьовано — НЕ ведемо і не показуємо
                    # (економія сервера; причина вже в журналі)
                    if old and old.get('key') == d['key']:
                        tr.pop(side, None)
                    continue
                same = bool(old and old.get('key') == d['key'])
                d = dict(d, seen=(old or {}).get('seen') if same else now,
                         logged=bool(same and old.get('logged')))
                # патерн ПОМЕР — одразу в журнал причин зняття (один раз)
                if d.get('stage') in DEAD:
                    if 'mss' in (d.get('times') or {}) and not d['logged']:
                        self._end(dict(d, S=S, src=src), now)
                    self._gone[gk] = now
                    tr.pop(side, None)
                    self._dirty = True
                    continue
                if d.get('stage') == 'signal' and now - float(d.get('sig_t') or now) > SIG_KEEP_SEC:
                    if not same:
                        events.append((side, d, None))   # тінь записати (рестарт), показувати — ні
                    self._end(dict(d, S=S, src=src), now)
                    self._gone[gk] = now
                    tr.pop(side, None)
                    continue
                if not old or old.get('stage') != d.get('stage') or old.get('key') != d.get('key'):
                    events.append((side, d, (old or {}).get('stage') if old and old.get('key') == d['key'] else None))
                    self._dirty = True
                tr[side] = d
                self._arch_put(S, dict(d, side=side), now)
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
        if self._settings.get('entry_mode') in VOB_MODES:
            return       # 09.12: вхід — лише за VOB 5m (`entry_scan`), тінь пишеться там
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
        vob = s.get('entry_mode') in VOB_MODES
        if not d.get('trend'):            # 16.12: тренд — у КОЖНОМУ сигналі (лог, TG, тінь, ворота)
            td = self._trend_dir()
            d = dict(d, trend=trend_vs(side, td), trend_dir=td)
        g_ok, g_why = trade_gate(d, dict(s, rr_basis='none') if vob else s,
                                 self._btc_bias if S != 'BTCUSDT' else 0)
        d = dict(d, gate='ok' if g_ok else g_why)
        if rec is not None:
            rec['gate'] = d['gate']
            rec.setdefault('trend', d.get('trend'))
        tb, _tw = trend_block(side, d.get('trend_dir'), s)
        if tb:
            # 22.12: сетап НЕ за трендом — не використовуємо і НЕ інформуємо: ні 🧾 Лог,
            # ні Telegram, ні тест; лише тінь (статистика «що дало б проти тренду»).
            if rec is not None:
                rec['acted'] = 'trend'
            self._stat['trend_silent'] = self._stat.get('trend_silent', 0) + 1
            return
        text = signal_text(S, d, src) + ('' if g_ok else f"\n⛔ Угоди не буде: {g_why}")
        plain = text.replace('<b>', '').replace('</b>', '').replace('<code>', '').replace('</code>', '')
        self._log_act(S, 'signal', plain.replace('\n', ' · ') + ('' if strong else f" · нижче порогу {s['min_score']}"),
                      side, {'qm': {k: d.get(k) for k in ('score', 'grade', 'parts', 'entry', 'sl', 'tgt', 'tp1',
                                                           'trend', 'trend_dir', 'tp1_kind')},
                             'src': src})
        if not strong:
            self._paper_try(S, side, d, rec)
            return
        if s.get('tg') and g_ok:
            try:
                if self._notify:
                    self._notify(text)
                else:
                    from web import tg_bot
                    tg_bot.notify_category('sbr', text)
            except Exception as e:
                self._stat['last_err'] = f'TG: {e}'[:200]
        if not g_ok:
            self._log_act(S, 'rejected', f'🔱 Quasimodo: угоди не буде — {g_why}', side)
            if rec is not None:
                rec['acted'] = 'gate'
            self._paper_try(S, side, d, rec)       # 08.12: тест має свій (нижчий) поріг R:R
            return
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
        if not s.get('paper'):
            return 'skip'
        if s.get('entry_mode') in VOB_MODES:
            # 09.12: «знайшли патерн → відкрили угоду → статистика»: тест відкривається
            # на КОЖНОМУ підтвердженому VOB патерні, без Score / R:R / BTC-воріт —
            # результат воріт лише пишеться в тінь для аналізу.
            g_ok, g_why = trade_gate(d, dict(s, rr_basis='none'), self._btc_bias if S != 'BTCUSDT' else 0)
            if rec is not None:
                rec['gate_paper'] = 'ok' if g_ok else g_why
            tb, tw = trend_block(side, d.get('trend_dir'), s)
            if tb:                  # 16.12: проти тренду — не відкриваємо і тест (22.12: без рядка в лозі)
                if rec is not None:
                    rec['paper'] = 'trend'
                self._stat['paper_trend'] = self._stat.get('paper_trend', 0) + 1
                return 'trend'
            try:
                r = self._paper(S, side, d) if self._paper else self._paper_default(S, side, d)
            except Exception as e:
                self._stat['last_err'] = f'paper {S}: {e}'[:200]
                r = 'error'
            self._stat['paper_' + r] = self._stat.get('paper_' + r, 0) + 1
            if rec is not None:
                rec['paper'] = r
            return r
        if (d.get('score') or 0) < s.get('paper_min_score', 50):
            return 'skip'
        # 08.12: тест — ті самі ворота, але СВІЙ поріг R:R (`paper_min_rr`, деф. 1.0 < 1.5
        # реальних): тест збирає статистику і з тих сетапів, які реальна угода відсікає.
        # 09.12: тест судить R:R ВСЬОГО плану (½ на TP-1 = точка 4, решта на TP-2):
        # точка 4 у QM лежить близько (на проді 0.54 / 0.57 / 0.81R), і ворота «до
        # точки 4» не пропускали в тест ЖОДНОГО сетапу — статистики не було.
        try:
            lv = plan_levels(d) or {}
        except Exception:
            lv = {}
        rp = None
        if lv.get('rr2') is None and lv.get('rr1') is not None:
            # 13.12: TP-2 немає — решту веде трейл ШІ; для оцінки тесту беремо 2R
            # тіні як очікування залишку (так само, як колишній TP-2 = 2R).
            rp = round(0.5 * lv['rr1'] + 0.5 * TARGET_R, 2)
        elif lv.get('rr2') is not None:
            rp = round(0.5 * lv['rr1'] + 0.5 * lv['rr2'], 2) if lv.get('rr1') is not None else lv['rr2']
        g_ok, g_why = trade_gate(dict(d, rr_plan=rp),
                                 dict(s, min_rr=s.get('paper_min_rr', 1.0), rr_basis='plan'),
                                 self._btc_bias if S != 'BTCUSDT' else 0)
        d = dict(d, gate='ok' if g_ok else g_why)
        if d.get('gate') not in (None, 'ok'):
            self._log_act(S, 'rejected', f"🧪 QM: тестову угоду не відкрито — ворота: {d.get('gate')}", side)
            if rec is not None:
                rec['paper'] = 'gate'
            self._stat['paper_gate'] = self._stat.get('paper_gate', 0) + 1
            return 'gate'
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
        tg = trade_targets(d)
        r = tm.manual_open(S, side, bypass_gates=True, by_hand=True, book='paper',
                           opened_by=PAPER_OPENED_BY, manual_sl=d.get('sl'),
                           manual_tp=tg.get('tp2')) or {}
        if not r.get('ok'):
            self._log_act(S, 'rejected', f"🧪 QM: paper-угоду не відкрито — {r.get('reason') or '?'}", side)
            return 'rejected'
        self._register(tm, S, side, d, True)
        self._log_act(S, 'opened', f"🧪 QM: paper-угода {side} · Score {d.get('score')} ({d.get('grade')}) "
                                    f"· SL {d.get('sl')} · TP1 {d.get('tp1')} · TP2 {tg.get('tp2')}", side)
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
                               manual_sl=d.get('sl'), manual_tp=trade_targets(d).get('tp2')) or {}
            if not r.get('ok'):
                self._log_act(S, 'rejected', f"🔱 Quasimodo: угоду не відкрито — {r.get('reason') or '?'}", side)
                return 'rejected'
            self._register(tm, S, side, d, (r.get('book') or r.get('mode')) in ('paper', 'test'))
            return 'opened'
        except Exception as e:
            self._stat['last_err'] = f'угода {S}: {e}'[:200]
            return 'error'

    # ── 📦 ВХІД ЗА VOB 5m (09.12) ───────────────────────────────────────
    def _vob_params(self) -> Dict:
        """Параметри детектора = блок «📦 Volumized OB Trend» сканера (одне джерело)."""
        p = dict(VOB_PARAMS)
        try:
            from detection.smc_scanner import get_smc_scanner
            st = (get_smc_scanner().get_settings() or {})
            p['swing_length'] = max(3, min(50, int(st.get('volumized_swing_length') or p['swing_length'])))
            if st.get('volumized_ob_end_method') in ('Wick', 'Close'):
                p['ob_end_method'] = st['volumized_ob_end_method']
            p['max_atr_mult'] = float(st.get('volumized_max_atr_mult') or p['max_atr_mult'])
            if st.get('volumized_zone_count') in ('Low', 'Medium', 'High', 'One'):
                p['zone_count'] = st['volumized_zone_count']
            if 'volumized_combine_obs' in st:
                p['combine_obs'] = bool(st['volumized_combine_obs'])
        except Exception:
            pass
        return p

    def _vob_obs(self, S: str, p: Dict):
        return self._vob_obs_tf(S, p, VOB_TF)

    def _vob_obs15(self, S: str, p: Dict):
        """10.12: останній VOB 15m — лише уточнення якості входу."""
        obs, _px = self._vob_obs_tf(S, p, '15m')
        return obs

    def _vob_obs_tf(self, S: str, p: Dict, tf: str):
        bars = norm_bars(self._fetch(S, tf, VOB_FETCH))     # з ЖИВОЮ — як бокс на графіку
        if tf == VOB_TF and bars:
            tail = bars[-RETEST_BARS:]
            try:      # 20.12: діапазон останніх свічок 5m — «момент ретесту» зони QML
                self._rng5[S] = (min(b['l'] for b in tail), max(b['h'] for b in tail))
            except Exception:
                pass
        if len(bars) < int(p['swing_length']) + 5:
            return None, None
        try:
            from detection.volumized_ob import detect_volumized_obs
        except Exception:
            return None, bars[-1]['c']
        rows = [{'t': b['t'] * 1000, 'o': b['o'], 'h': b['h'], 'l': b['l'], 'p': b['c'],
                 'c': b['c'], 'v': b.get('v') or 0} for b in bars]
        obs = detect_volumized_obs(rows, swing_length=int(p['swing_length']),
                                   ob_end_method=str(p['ob_end_method']),
                                   max_atr_mult=float(p['max_atr_mult']),
                                   zone_count=str(p['zone_count']), combine_obs=bool(p['combine_obs']))
        return obs, bars[-1]['c']

    def entry_candidates(self) -> List[Tuple[str, str, str, Dict]]:
        """Повністю визначені патерни (Sweep → MSS → ретест → закриття-підтвердження,
        не зламані), по яких входу ще не було."""
        out = []
        stg = entry_stages(self._settings.get('entry_mode'))
        with self._lock:
            for S, t in self._track.items():
                for side in ('LONG', 'SHORT'):
                    d = t.get(side)
                    if (d and d.get('stage') in stg and 'mss' in (d.get('times') or {})
                            and f"{S}|{d.get('key')}" not in self._entered):
                        out.append((S, t.get('src') or 'wl', side, dict(d)))
        return out

    def entry_scan(self, now: Optional[float] = None) -> int:
        """На кожному закритті 5m: повністю визначений патерн + VOB 5m у його бік →
        угода (реальна за налаштуваннями, 🧪 тест — завжди). → к-сть входів."""
        s = self._settings
        if not s.get('enabled') or s.get('entry_mode') not in VOB_MODES:
            return 0
        retest = s.get('entry_mode') == 'retest'
        now = time.time() if now is None else now
        cands = self.entry_candidates()
        if not cands:
            return 0
        p = self._vob_params()
        tdir = self._trend_dir()          # 16.12: банер 🧮 VSV-Trend — лише читання
        syms = sorted({c[0] for c in cands})
        got: Dict = {}

        o15: Dict = {}

        def run(S):
            try:
                got[S] = self._vob_obs(S, p)
            except Exception as e:
                self._stat['last_err'] = f'VOB 5m {S}: {e}'[:200]
            if retest:        # 13.12: останній VOB 15m — головний пріоритет, потрібен завжди
                try:
                    o15[S] = self._vob_obs15(S, p)
                except Exception as e:
                    o15[S] = None
                    self._stat['last_err'] = f'VOB 15m {S}: {e}'[:200]

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(run, syms))
        n = 0
        for S, src, side, d in cands:
            obs, px = got.get(S) or (None, None)
            gk = f"{S}|{d.get('key')}"
            # 10.12: патерн ще валідний? ціна за головою → більше до нього не повертаємось
            if px is not None and entry_levels(d, px) is None:
                with self._lock:
                    self._gone[gk] = now
                    self._vwait.pop(gk, None)
                    self._v5[gk] = {'state': 'dead', 'why': 'ціна пройшла голову — патерн невалідний', 't': now}
                    tr = self._track.get(S) or {}
                    if (tr.get(side) or {}).get('key') == d.get('key'):
                        tr.pop(side, None)
                        self._end(dict(d, S=S, src=src, stage='broken', why='head',
                                       why_ua=REASON_UA.get('head', 'ціна пройшла голову')), now)
                    self._dirty = True
                continue
            ew, ew_why = entry_window(d, px) if px is not None else ('ok', '')
            if ew == 'done':
                with self._lock:
                    self._gone[gk] = now
                    self._vwait.pop(gk, None)
                    self._v5[gk] = {'state': 'dead', 'why': ew_why, 't': now}
                    tr = self._track.get(S) or {}
                    if (tr.get(side) or {}).get('key') == d.get('key'):
                        tr.pop(side, None)
                        self._end(dict(d, S=S, src=src, stage='runaway', why='tp1_passed',
                                       why_ua=ew_why), now)
                    self._dirty = True
                continue
            if ew == 'late':
                with self._lock:
                    self._v5[gk] = {'state': 'late', 'why': ew_why, 't': now}
                continue
            tb, tw = trend_block(side, tdir, s)
            if tb:
                # 16.12: проти тренду / без напрямку — не входимо; патерн НЕ знімаємо
                # (тренд може розвернутись у бік угоди, поки патерн валідний)
                with self._lock:
                    self._v5[gk] = {'state': 'trend', 'why': tw, 't': now}
                continue
            if retest:
                rng = self._rng5.get(S) or (None, None)
                if retest_at_zone(d, rng[0], rng[1]) is False:
                    # 20.12: VOB 15m / 5m рахуються лише В МОМЕНТ РЕТЕСТУ зони QML —
                    # ціна поза зоною → вхід не розглядаємо, чекаємо дотику зони
                    with self._lock:
                        self._v5[gk] = {'state': 'away', 'mode': 'retest', 't': now,
                                        'why': 'ціна поза зоною QML — VOB 15m / 5m перевіряються лише на ретесті зони'}
                    continue
                chk = retest_entry_decide(side, o15.get(S), obs)
                chk['mode'] = 'retest'
                with self._lock:
                    self._v5[gk] = {'state': chk['state'], 'why': chk['why'], 'vob': chk['vob'],
                                    'vob15': chk['vob15'], 'q15': chk['q15'], 'mode': 'retest', 't': now}
                if chk['state'] == 'ok' and px is not None and self._vob_enter(S, src, side, d, chk, px, now):
                    n += 1
                continue
            with self._lock:
                wf = self._vwait.get(gk)
            chk = vob_entry_decide(side, obs, None, wf, p['swing_length'])
            if chk['state'] == 'ok':
                if S not in o15:
                    try:
                        o15[S] = self._vob_obs15(S, p)
                    except Exception as e:
                        o15[S] = None
                        self._stat['last_err'] = f'VOB 15m {S}: {e}'[:200]
                chk = vob_entry_decide(side, obs, o15.get(S), wf, p['swing_length'])
            with self._lock:
                if wf is None and chk['state'] != 'ok':
                    self._vwait[gk] = now          # останнього VOB у бік немає → чекаємо НОВИЙ
                    self._dirty = True
                self._v5[gk] = {'state': chk['state'], 'why': chk['why'], 'vob': chk['vob'],
                                'mode': chk['mode'], 'q15': chk['q15'], 'wait_from': self._vwait.get(gk),
                                't': now}
            if chk['state'] != 'ok' or px is None:
                continue
            if self._vob_enter(S, src, side, d, chk, px, now):
                n += 1
        if n:
            self._persist()
        return n

    def _trend_dir(self) -> Optional[str]:
        """13.12: напрямок банера 🧮 VSV-Trend (книга `new` Fuel Filter) — лише читання."""
        try:
            if self._trend_fn is not None:
                return self._trend_fn()
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            v = (ff.banners_now() or {}).get('new') if ff and hasattr(ff, 'banners_now') else None
            return v if v in ('LONG', 'SHORT', 'FLAT') else None
        except Exception:
            return None

    def _vob_enter(self, S, src, side, d, chk, px, now) -> bool:
        mode = self._settings.get('entry_mode')
        lv = entry_levels(d, px)
        gk = f"{S}|{d.get('key')}"
        if not lv:
            return False
        if mode == 'retest':
            lv = trend_adjust(side, lv, d.get('qml'), self._trend_dir())
        with self._lock:
            if gk in self._entered:
                return False
            if d.get('stage') not in entry_stages(mode):
                return False          # 10.12: лише повністю сформований патерн
            self._entered[gk] = {'t': now, 'side': side, 'price': lv['entry'], 'lv': lv,
                                 'vob': chk.get('vob'), 'stage': d.get('stage'),
                                 'mode': chk.get('mode'), 'q15': chk.get('q15'), 'vob15': chk.get('vob15'),
                                 'trend': lv.get('trend'), 'trend_dir': lv.get('trend_dir'),
                                 'times': dict(d.get('times') or {}, entry=now)}
            self._vwait.pop(gk, None)
            self._dirty = True
            self._arch_put(S, dict(d, side=side), now,
                           entry={'t': now, 'entry': lv['entry'], 'sl': lv['sl'], 'tp1': lv.get('tp1'),
                                  'tp1_kind': lv.get('tp1_kind'), 'rr1': lv.get('rr1'),
                                  'risk_pct': lv.get('risk_pct'), 'trend': lv.get('trend')})
        de = dict(d, stage='signal', entry=lv['entry'], sl=lv['sl'], risk=lv['risk'],
                  risk_pct=lv['risk_pct'], tgt=lv.get('tgt'), rr1=lv.get('rr1'), rr2=lv.get('rr2'),
                  tp2=lv.get('tp2'), sig_t=now, entry_by=mode, vob=chk.get('vob'),
                  vob15=chk.get('vob15'), q15=chk.get('q15'), pattern_stage=d.get('stage'),
                  tp1=lv.get('tp1'), tp1_p4=lv.get('tp1_p4', d.get('tp1')), tp1_kind=lv.get('tp1_kind'),
                  trend=lv.get('trend'), trend_dir=lv.get('trend_dir'), entry_mode=mode, src=src)
        de.setdefault('times', {})
        de['times'] = dict(de['times'], signal=now)
        rec = shadow_new(de, S, src, now)
        if rec:
            rec.update(entry_by=mode, pattern_stage=d.get('stage'), rr2=lv.get('rr2'),
                       vob=chk.get('vob'), vob_mode=chk.get('mode'), q15=chk.get('q15'),
                       trend=lv.get('trend'), tp1_kind=lv.get('tp1_kind'), tp1_p4=lv.get('tp1_p4'))
            with self._lock:
                self._shadow.append(rec)
                self._shadow = self._shadow[-SHADOW_MAX:]
        self._fired[f"{S}|{d['key']}|{now}"] = now
        self._stat['signals'] += 1
        self._stat['vob_entries'] = self._stat.get('vob_entries', 0) + 1
        self._signal(S, src, de, rec)
        return True

    # ── 🧭 СУПРОВІД УГОД QM (08.12) ─────────────────────────────────────
    @staticmethod
    def _tm_pos(tm, S, shadow):
        try:
            book = getattr(tm, '_shadow_positions' if shadow else '_positions', {}) or {}
            p = book.get(S)
            return dict(p) if p else None
        except Exception:
            return None

    def _register(self, tm, S, side, d, shadow_hint=False):
        """Угоду QM відкрито → план супроводу + TP-1 на точці 4 (частковий)."""
        shadow = bool(shadow_hint)
        pos = self._tm_pos(tm, S, shadow) or self._tm_pos(tm, S, not shadow)
        if pos is not None and self._tm_pos(tm, S, shadow) is None:
            shadow = not shadow
        entry = float((pos or {}).get('entry_price') or d.get('entry') or 0)
        tg = trade_targets(d)
        plan = {'S': S, 'side': side, 'book': 'paper' if shadow else 'real', 'entry': entry,
                'sl0': d.get('sl'), 'mpl': d.get('mpl'), 'p4': d.get('tp1'), 'tp2': tg.get('tp2'),
                'tp2_kind': tg.get('tp2_kind'), 'head': (d.get('head') or {}).get('p'),
                'atr': d.get('atr'), 'opened_at': float((pos or {}).get('opened_at') or time.time()),
                'score': d.get('score'), 'grade': d.get('grade'), 'm': 'open', 'log': []}
        plan['mode'] = self._settings.get('entry_mode')
        with self._lock:
            self._trades[f"{S}|{'S' if shadow else 'R'}"] = plan
            self._dirty = True
        # 13.12: усе про патерн — на позицію (хронологія угоди, карта на графіку)
        try:
            if hasattr(tm, 'set_qm_context'):
                tm.set_qm_context(S, shadow, trade_context(S, d, plan.get('src') or d.get('src') or '',
                                                           self._settings.get('tf'), self._settings.get('ltf')))
        except Exception as e:
            self._stat['last_err'] = f'QM контекст {S}: {e}'[:200]
        # 08.12: усі три рівні угоди — у полях таблиці відкритих угод, з позначкою 🤖 бота:
        # Manual SL = стоп патерну · Manual TP-1 = точка 4 (закриває `pilot_tp1_close_pct`
        # = 50%) · Manual TP-2 = TP2 (закриває ВСЕ, що лишилось).
        lv = {}
        if d.get('sl') is not None:
            lv['manual_sl'] = d['sl']
        if tg.get('tp2') is not None:
            lv['manual_tp'] = tg['tp2']
        tp1 = tg.get('tp1')
        if tp1 is not None and tp1 != tg.get('tp2'):
            lv['manual_tp1'] = tp1
        if lv:
            try:
                tm.update_manual_sl_tp(S, is_shadow=shadow, origin='auto',
                                       origin_label='🔱 QM · ' + ('TP-1 ½ проти тренду' if d.get('tp1_kind') == 'mid'
                                                                 else 'TP2 0.618' if tg.get('tp2_kind') == 'ext' else 'TP-1 → БЗ + трейл ШІ'),
                                       quiet=True, origin_tf=self._settings.get('tf'), **lv)
            except Exception as e:
                self._stat['last_err'] = f'рівні {S}: {e}'[:200]

    def supervise(self, now: Optional[float] = None, ltf_close: bool = False, tm=None) -> int:
        """Супровід відкритих угод QM: БЗ на MPL → трейл після точки 4 (на закритті
        15m) → вихід за часом. Стоп ніколи не розширюється. → к-сть змін."""
        s = self._settings
        if not s.get('manage'):
            return 0
        now = time.time() if now is None else now
        # 13.12: режим «retest» — до TP-1 угоду НЕ супроводжуємо (лише SL / TP-1),
        # після TP-1 трейл веде ШІ в Trade Manager. Тут — лише прибирання планів.
        hands_off = s.get('entry_mode') == 'retest'
        if tm is None:
            try:
                from detection.trade_manager import get_trade_manager
                tm = get_trade_manager()
            except Exception:
                tm = None
        if tm is None:
            return 0
        with self._lock:
            plans = dict(self._trades)
        changed = 0
        for key, plan in plans.items():
            S, side, shadow = plan['S'], plan['side'], plan.get('book') == 'paper'
            pos = self._tm_pos(tm, S, shadow)
            if not pos or pos.get('side') != side or 'qm' not in str(pos.get('opened_by') or ''):
                with self._lock:
                    self._trades.pop(key, None)        # угоду закрито — план більше не потрібен
                    self._dirty = True
                continue
            try:
                price = tm._get_current_price(S) or 0
            except Exception:
                price = 0
            if not price:
                continue
            if pos.get('manual_mode') or hands_off or plan.get('mode') == 'retest':
                continue                                # 📌 Manual / 13.12 retest — не супроводжуємо
            mh = int(s.get('max_hold_bars') or 0) * TF_SEC.get(s['tf'], 3600)
            if time_stop_due(plan, now, price, mh):
                try:
                    (tm.manual_close_shadow if shadow else tm.manual_close)(S, reason='qm_time')
                    self._log_act(S, 'closed', f"🔱 QM: вихід за часом — {s.get('max_hold_bars')} свічок "
                                                f"{s['tf'].upper()} без ≥0.5R", side)
                except Exception as e:
                    self._stat['last_err'] = f'час {S}: {e}'[:200]
                continue
            swing = None
            if ltf_close and (plan.get('m') in ('be', 'trail') or
                              (plan.get('p4') is not None and (price - plan['p4']) * (1 if side == 'LONG' else -1) >= 0)):
                try:
                    lb = self._closed(self._fetch(S, s['ltf'], 60), s['ltf'], now)
                    swing = last_swing(lb, side, plan['opened_at'])
                except Exception:
                    swing = None
            st = manage_step(side, plan, price, pos.get('manual_sl'), swing, plan.get('atr') or 0)
            if st['stage'] != plan.get('m'):
                with self._lock:
                    if key in self._trades:
                        self._trades[key]['m'] = st['stage']
                        self._dirty = True
            if st['sl'] is None:
                continue
            try:
                r = tm.update_manual_sl_tp(S, manual_sl=st['sl'], is_shadow=shadow, origin='auto',
                                           origin_label='🔱 QM · ' + ('беззбиток' if st['stage'] == 'be' else 'трейл'),
                                           quiet=True) or {}
            except Exception as e:
                r = {'ok': False, 'reason': str(e)}
            if r.get('ok'):
                changed += 1
                self._log_act(S, 'sltp', f"🔱 QM: Manual SL → {st['sl']:.6g} · {st['why']}", side)
                with self._lock:
                    if key in self._trades:
                        self._trades[key]['log'] = (self._trades[key].get('log') or [])[-9:] + [
                            {'t': now, 'sl': st['sl'], 'm': st['stage']}]
                        self._dirty = True
        return changed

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
        if do_main:
            try:   # один запит на прохід: напрямок BTC на старшому TF для всіх монет
                self._btc_bias = htf_bias(self._closed(self._fetch('BTCUSDT', tf, FETCH_MAIN), tf, now))
            except Exception as e:
                self._stat['last_err'] = f'BTC: {e}'[:200]
        with self._lock:
            # «гарячі» (тягнемо 15m): ретест АБО MSS, коли ціна ближче NEAR_ZONE_ATR·ATR
            # до зони QML — далекі кандидати чекають без зайвих запитів
            hot = {S for S, t in self._track.items()
                   for d in (t.get('LONG'), t.get('SHORT')) if d and is_hot(d)}
            hot |= {r['S'] for r in self._shadow if not r.get('done')}
            for S in list(self._track):
                if S not in uni and S not in hot:
                    self._track.pop(S, None)
            if do_main:
                self._gone = {k: v for k, v in self._gone.items() if now - v < GONE_TTL}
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
            try:
                now = time.time()
                v5 = int(now // VOB_TF_SEC) * VOB_TF_SEC
                if self._v5_done < v5 and now >= v5 + SETTLE_SEC:
                    self._v5_done = v5
                    self.entry_scan(now)
            except Exception as e:
                print(f'[QM] entry error: {e}')
            try:
                now = time.time()
                lt = int(now // TF_SEC[self._settings['ltf']]) * TF_SEC[self._settings['ltf']]
                ltf_close = self._sup_ltf < lt and now >= lt + SETTLE_SEC
                if self._trades and (ltf_close or now - self._sup_at >= 30):
                    self._sup_at = now
                    if ltf_close:
                        self._sup_ltf = lt
                    self.supervise(now, ltf_close)
                    if self._dirty:
                        self._persist()
            except Exception as e:
                print(f'[QM] supervise error: {e}')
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
