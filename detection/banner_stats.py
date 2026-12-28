"""🧭 Банери на момент ВІДКРИТТЯ угоди → статистика результатів (вимога 13.12).

Дослівно: «Додай в статистику все де відкриваються угоди, контроль за банерами
на момент відкриття угоди. Тобто розуміння при якому банері або групі банерів
найкращі показники по успішним угодам.»

- Знімок (`banners_open` на позиції → у закритому записі) робить TradeManager на
  КОЖНОМУ відкритті (real і paper, будь-яке джерело: черги, ШІ, QM, ✋ ручне,
  кабінет) — лише читання готових знімків банерів, без мережі.
- Значення банера: 'LONG' | 'SHORT' | 'FLAT' (рівновага) | 'OFF' (блок вимкнено)
  | None (даних немає).
- Тут — ЧИСТІ функції: вирівнювання відносно угоди, статистика по кожному
  банеру, за кількістю банерів «за», і найкращі ГРУПИ (пари / трійки банерів,
  що всі були за угодою).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, List, Optional

# (ключ, іконка, назва) — порядок показу.
BANNERS = (
    ('old', '🧮', 'VSV-монітор'),
    ('new', '🧮', 'VSV-Trend'),
    ('ctr', '⚡', 'VSV-CTR'),
    ('fc', '🔮', 'VSV-Local'),
    ('pull', '🧭', 'VSV-Pull'),
    ('dec', '🧠', 'VSV-Decision'),
    ('rdy', '🧩', 'VSV-Готовність'),
    ('sbr', '🔔', 'VSV-SBR'),
    ('smc', '⚖', 'VSV Forecast (спільний)'),
    ('smc_scan', '🔭', 'Forecast · скан біржі'),
    ('smc_wl', '🌀', 'Forecast · WATCHLIST'),
    # 20.12: Decision Center і прогноз 1H / 4H на момент відкриття (те, що
    # «Require Forecast 1H / 4H match» і банер Decision показують у ту мить).
    ('dcc', '🤪', 'Decision Center'),
    ('f1h', '🔮', 'Forecast 1H'),
    ('f4h', '🔮', 'Forecast 4H'),
)
EXTRA = ('dcc', 'f1h', 'f4h')
BANNER_NAMES = {k: f'{i} {n}' for k, i, n in BANNERS}
ALIGN_UA = {'with': '✅ за угодою', 'against': '⛔ проти', 'flat': '⚖ рівновага',
            'off': '🔌 вимкнено', 'unknown': '— немає даних'}
MIN_N = 5          # менше угод у групі — число не показуємо як висновок
TOP = 12           # скільки найкращих груп віддавати
SIDES = ('LONG', 'SHORT')


def norm_dir(v) -> Optional[str]:
    """ЧИСТА: значення банера → LONG / SHORT / FLAT / OFF / None."""
    s = str(v or '').upper()
    if s in SIDES or s in ('FLAT', 'OFF'):
        return s
    return None


def dec_dir(dec) -> Optional[str]:
    """ЧИСТА: вердикт Decision Center → LONG / SHORT / FLAT (NEUTRAL) / None."""
    if not isinstance(dec, dict):
        return None
    r = str(dec.get('recommended') or '').upper()
    if r in SIDES:
        return r
    if r in ('NEUTRAL', 'FLAT', 'WAIT'):
        return 'FLAT'
    return None


def fc_dir(v) -> Optional[str]:
    """ЧИСТА: бік прогнозу (1 / −1 / 0) → LONG / SHORT / FLAT / None."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return 'LONG' if x > 0 else ('SHORT' if x < 0 else 'FLAT')


def with_count(side, snap: Optional[Dict]) -> Dict:
    """ЧИСТА: скільки банерів знімка за / проти угоди (з напрямком)."""
    snap = snap if isinstance(snap, dict) else {}
    al = [align(side, snap.get(k)) for k, _, _ in BANNERS]
    return {'with': al.count('with'), 'against': al.count('against'),
            'known': al.count('with') + al.count('against')}


def gate_reason(n_min, side, snap) -> str:
    """ЧИСТА: ворота «щонайменше N банерів за угодою» → причина відмови або ''."""
    try:
        n = int(n_min or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        return ''
    c = with_count(side, snap)
    if c['with'] >= n:
        return ''
    return (f"🧭 за угодою {str(side).upper()} лише {c['with']} банерів (потрібно ≥ {n}, "
            f"проти {c['against']}) — не відкриваємо")


def align(side, d) -> str:
    """ЧИСТА: банер відносно угоди → with / against / flat / off / unknown."""
    d = norm_dir(d)
    if d is None:
        return 'unknown'
    if d == 'OFF':
        return 'off'
    if d == 'FLAT':
        return 'flat'
    return 'with' if d == str(side or '').upper() else 'against'


def trade_result(t: Dict):
    """ЧИСТА: (рух %, $ | None) закритої угоди — `pnl_usd` (real: факт біржі),
    інакше `paper_result.net_usd` (paper) — те саме, що `_trade_usd` у TM."""
    try:
        pct = float(t.get('pnl_pct'))
    except (TypeError, ValueError):
        return None, None
    usd = t.get('pnl_usd')                      # те саме правило, що картки P&L
    if usd is None:
        usd = (t.get('paper_result') or {}).get('net_usd') if isinstance(t.get('paper_result'), dict) else None
    try:
        usd = float(usd) if usd is not None else None
    except (TypeError, ValueError):
        usd = None
    return pct, usd


def _acc(g: Dict, pct: float, usd) -> None:
    g['n'] += 1
    g['win'] += 1 if (usd if usd is not None else pct) > 0 else 0
    g['sum'] += pct
    if usd is not None:
        g['usd'] += usd
        g['usd_n'] += 1


def _new() -> Dict:
    return {'n': 0, 'win': 0, 'sum': 0.0, 'usd': 0.0, 'usd_n': 0}


def _fin(g: Dict) -> Dict:
    n = g['n']
    out = {'n': n, 'win': g['win'],
           'win_pct': round(100.0 * g['win'] / n, 1) if n else None,
           'avg': round(g['sum'] / n, 3) if n else None,
           'sum': round(g['sum'], 3),
           'usd': round(g['usd'], 2) if g['usd_n'] else None,
           'ok': n >= MIN_N}
    return out


# ⚡ 29.12: кошики READINESS банера на відкритті (те саме правило — у
# `ai_selflearn.RDNS_BUCKET`, тест звіряє). Відновлена історія 17.11–28.12:
# 20–40 — найкращі угоди ШІ, ≥ 60 — найгірші.
RDNS_KEYS = ('lt20', '20_40', '40_50', '50_60', 'ge60')
RDNS_UA = {'lt20': '< 20', '20_40': '20–40', '40_50': '40–50', '50_60': '50–60', 'ge60': '≥ 60'}


def rdns_bucket(x) -> Optional[str]:
    """ЧИСТА: READINESS 0-100 → кошик; немає числа → None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v < 20:
        return 'lt20'
    if v < 40:
        return '20_40'
    if v < 50:
        return '40_50'
    if v < 60:
        return '50_60'
    return 'ge60'


def rdns_of(bo) -> Optional[float]:
    """READINESS спільного банера зі знімка `banners_open` (або None)."""
    r = (bo or {}).get('rdns') if isinstance(bo, dict) else None
    if not isinstance(r, dict):
        return None
    try:
        return float(r.get('all'))
    except (TypeError, ValueError):
        return None


def _rows(trades: Iterable[Dict]) -> List[Dict]:
    out = []
    for t in trades or []:
        if not isinstance(t, dict) or not isinstance(t.get('banners_open'), dict):
            continue
        pct, usd = trade_result(t)
        if pct is None:
            continue
        side = str(t.get('side') or '').upper()
        if side not in SIDES:
            continue
        bo = dict(t['banners_open'])
        if bo.get('dcc') is None:          # старі угоди: вердикт Decision на вході — entry_score
            bo['dcc'] = dec_dir(t.get('entry_score'))
        al = {k: align(side, bo.get(k)) for k, _, _ in BANNERS}
        cl = align(side, dec_dir(t.get('exit_decision')))
        out.append({'pct': pct, 'usd': usd, 'al': al, 't': t, 'bo': bo, 'close': cl})
    return out


def stats(trades: Iterable[Dict], min_n: int = MIN_N, top: int = TOP) -> Dict:
    """ЧИСТА: закриті угоди з `banners_open` →
    - `per`: {банер: {with/against/flat/off/unknown: {n, win_pct, avg, sum, usd}}}
      + `edge` = сер. рух «за» − сер. рух «проти» (наскільки банер розрізняє);
    - `agree`: за кількістю банерів «за» серед банерів із напрямком
      (усі за / більшість за / порівну / більшість проти / усі проти);
    - `best`: найкращі групи (1-3 банери, усі «за») з n ≥ min_n, за сер. рухом;
    - `worst`: найгірші такі групи (чого уникати);
    - `all`: усі угоди разом (база для порівняння)."""
    rows = _rows(trades)
    base = _new()
    per = {k: {a: _new() for a in ALIGN_UA} for k, _, _ in BANNERS}
    agree = {x: _new() for x in ('all_with', 'most_with', 'mixed', 'most_against', 'all_against', 'none')}
    combo: Dict[tuple, Dict] = {}
    by_n: Dict[int, Dict] = {}
    close = {a: _new() for a in ALIGN_UA}
    rdns = {k: _new() for k in RDNS_KEYS}
    for r in rows:
        bk = rdns_bucket(rdns_of(r['bo']))
        if bk:
            _acc(rdns[bk], r['pct'], r['usd'])
        _acc(base, r['pct'], r['usd'])
        _acc(close[r['close']], r['pct'], r['usd'])
        _acc(by_n.setdefault(sum(1 for a in r['al'].values() if a == 'with'), _new()), r['pct'], r['usd'])
        for k, a in r['al'].items():
            _acc(per[k][a], r['pct'], r['usd'])
        w = [k for k, a in r['al'].items() if a == 'with']
        ag = [k for k, a in r['al'].items() if a == 'against']
        tot = len(w) + len(ag)
        if not tot:
            b = 'none'
        elif not ag:
            b = 'all_with'
        elif not w:
            b = 'all_against'
        elif len(w) > len(ag):
            b = 'most_with'
        elif len(ag) > len(w):
            b = 'most_against'
        else:
            b = 'mixed'
        _acc(agree[b], r['pct'], r['usd'])
        for size in (1, 2, 3):
            for c in combinations(sorted(w), size):
                _acc(combo.setdefault(c, _new()), r['pct'], r['usd'])
    per_out = {}
    for k, groups in per.items():
        g = {a: _fin(v) for a, v in groups.items() if v['n']}
        edge = None
        if g.get('with', {}).get('ok') and g.get('against', {}).get('ok'):
            edge = round(g['with']['avg'] - g['against']['avg'], 3)
        per_out[k] = {'groups': g, 'edge': edge}
    groups = []
    for c, v in combo.items():
        f = _fin(v)
        if f['n'] >= min_n:
            f['keys'] = list(c)
            f['name'] = ' + '.join(BANNER_NAMES.get(k, k) for k in c)
            groups.append(f)
    groups.sort(key=lambda x: (x['avg'], x['win_pct'], x['n'], len(x['keys'])), reverse=True)   # нічия → ширша група
    worst = sorted(groups, key=lambda x: (x['avg'], x['win_pct']))[:top]
    return {'n': len(rows), 'all': _fin(base), 'per': per_out,
            'agree': {k: _fin(v) for k, v in agree.items() if v['n']},
            'best': groups[:top], 'worst': worst, 'min_n': min_n,
            'by_n': {str(k): _fin(v) for k, v in sorted(by_n.items())},
            'close': {k: _fin(v) for k, v in close.items() if v['n']},
            'rdns': {k: _fin(v) for k, v in rdns.items() if v['n']}, 'rdns_ua': RDNS_UA,
            'names': BANNER_NAMES, 'align_ua': ALIGN_UA,
            'order': [k for k, _, _ in BANNERS]}


def export_rows(trades: Iterable[Dict]) -> List[Dict]:
    """ЧИСТА: рядок на угоду для CSV — результат і стан кожного банера на вході."""
    out = []
    for r in _rows(trades):
        t = r['t']
        row = {'symbol': t.get('symbol'), 'side': t.get('side'), 'book': t.get('book'),
               'opened_by': t.get('opened_by'), 'opened_at': t.get('opened_at'),
               'closed_at': t.get('closed_at'), 'reason': t.get('reason'),
               'pnl_pct': r['pct'], 'net_usd': r['usd']}
        for k, _, _ in BANNERS:
            row[k] = norm_dir(r['bo'].get(k)) or ''
            row[k + '_al'] = r['al'][k]
        rd = r['bo'].get('rdns') if isinstance(r['bo'].get('rdns'), dict) else {}
        for k in ('all', 'scan', 'wl'):
            row['rdns_' + k] = rd.get(k) if rd.get(k) is not None else ''
        row['dcc_close'] = dec_dir(t.get('exit_decision')) or ''
        row['dcc_close_al'] = r['close']
        row['with_n'] = sum(1 for a in r['al'].values() if a == 'with')
        row['against_n'] = sum(1 for a in r['al'].values() if a == 'against')
        out.append(row)
    return out
