"""🧭 Журнал точності напрямку «Пружини» (вимога 09.12).

Питання: чи справджується напрямок, який Пружина показує для накрученої монети,
і в який бік вона реально вистрілює. Ризик: Пружина каже LONG, а ціна йде в
інший бік.

Два види записів (ЧИСТІ функції над рядками `spring_coil.analyze`; ціна —
закриття останнього закритого 1h-бару, тобто точність до години):

• **епізод заряду** (`charge`): монета стала «🌀 заряджена» з напрямком X
  (`dir`). Він закривається, коли монета вистрілила (`fired`), втратила заряд
  або минуло `EP_MAX_SEC`. Результат — рух ціни від старту у бік X, MFE/MAE і
  чи збігся бік вистрілу з X.
• **вистріл** (`fire`): що ціна робила `FIRE_FOLLOW_SEC` після вистрілу у бік
  вистрілу. Так видно, чи сам бік вистрілу був правдою.

Журнал лише показує цифри: угод не відкриває і нічого не блокує.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional

EP_MAX_SEC = 24 * 3600         # епізод заряду живе не довше доби
FIRE_FOLLOW_SEC = 24 * 3600    # стежимо за ціною після вистрілу
FIRE_MARK_SEC = 4 * 3600       # проміжна точка «через 4 год»
JOURNAL_MAX = 3000
DB_KEY = 'spring_dirstat_v1'
PROB_BUCKETS = ((0, 10, 'слабкий перекіс <10 п.п.'),
                (10, 20, 'помірний 10–20 п.п.'),
                (20, 101, 'сильний ≥20 п.п.'))


def _num(v) -> Optional[float]:
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _mv(side: str, p0: float, p: float) -> float:
    """Рух у % від p0 до p у бік `side` (+ = у бік, − = проти)."""
    if not p0:
        return 0.0
    r = (p - p0) / p0 * 100.0
    return round(r if side == 'LONG' else -r, 3)


def _fire_t(rec: Dict) -> Optional[int]:
    f = rec.get('fired') or {}
    bt = rec.get('bar_t')
    if not f or bt is None:
        return None
    try:
        return int(bt) - int(f.get('bars_ago') or 0) * 3600
    except (TypeError, ValueError):
        return None


def new_state() -> Dict:
    return {'ep': {}, 'pend_fire': {}, 'done': []}


def observe(st: Dict, sym: str, rec: Dict, now: float, src: str = '') -> bool:
    """Один спостережений рядок Пружини → оновлення журналу. ЧИСТА над `st`.
    Повертає True, коли журнал змінився."""
    if not isinstance(rec, dict) or not rec.get('ok'):
        return False
    S = str(sym or '').upper()
    px = _num(rec.get('price'))
    if not S or not px:
        return False
    ch = False
    state = rec.get('state')
    eps = st.setdefault('ep', {})
    pend = st.setdefault('pend_fire', {})
    done = st.setdefault('done', [])

    # ── відкритий епізод заряду ────────────────────────────────────────────
    ep = eps.get(S)
    if ep:
        side = ep['dir']
        m = _mv(side, ep['px'], px)
        if m != ep.get('last'):
            ep['last'] = m
            ep['mfe'] = max(ep.get('mfe', 0.0), m)
            ep['mae'] = min(ep.get('mae', 0.0), m)
            ch = True
        end = None
        if state == 'fired':
            fs = (rec.get('fired') or {}).get('side')
            ep['fire_side'] = fs
            ep['fire_match'] = (fs == side) if fs else None
            end = 'fired'
        elif state not in ('charged', 'building'):
            end = 'lost'
        elif now - ep['t'] >= EP_MAX_SEC:
            end = 'timeout'
        if end:
            ep.update(end=end, end_t=now, kind='charge', ok=ep['last'] > 0)
            done.append(eps.pop(S))
            ch = True

    # ── новий епізод заряду ────────────────────────────────────────────────
    if S not in eps and state == 'charged' and rec.get('dir') in ('LONG', 'SHORT'):
        pl = _num(rec.get('prob_long'))
        eps[S] = {'sym': S, 'src': src, 'dir': rec['dir'], 'lean': rec.get('lean'),
                  'prob_long': pl, 'skew': abs(pl - 50.0) * 2 if pl is not None else None,
                  'charge': rec.get('charge'), 't': now, 'px': px,
                  'last': 0.0, 'mfe': 0.0, 'mae': 0.0}
        ch = True

    # ── вистріл ────────────────────────────────────────────────────────────
    if state == 'fired':
        ft = _fire_t(rec)
        fs = (rec.get('fired') or {}).get('side')
        key = f"{S}|{ft}"
        if ft and fs in ('LONG', 'SHORT') and key not in pend \
                and not any(d.get('key') == key for d in done[-400:]):
            lvl = _num((rec.get('fired') or {}).get('level')) or px
            pend[key] = {'key': key, 'sym': S, 'src': src, 'kind': 'fire',
                         'side': fs, 'fire_t': ft, 'px': px, 'level': lvl,
                         't': now, 'last': 0.0, 'mfe': 0.0, 'mae': 0.0}
            ch = True
    for key in [k for k, f in pend.items() if f['sym'] == S]:
        f = pend[key]
        m = _mv(f['side'], f['px'], px)
        if m != f.get('last'):
            f['last'] = m
            f['mfe'] = max(f['mfe'], m)
            f['mae'] = min(f['mae'], m)
            ch = True
        if f.get('m4') is None and now - f['t'] >= FIRE_MARK_SEC:
            f['m4'] = m
            ch = True
        if now - f['t'] >= FIRE_FOLLOW_SEC:
            f.update(end_t=now, ok=m > 0)
            done.append(pend.pop(key))
            ch = True
    if len(done) > JOURNAL_MAX:
        del done[:len(done) - JOURNAL_MAX]
    return ch


def _pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def _avg(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def stats(st: Dict) -> Dict:
    """Зведення журналу. ЧИСТА."""
    done = (st or {}).get('done') or []
    ch = [d for d in done if d.get('kind') == 'charge']
    fr = [d for d in done if d.get('kind') == 'fire']
    fired = [d for d in ch if d.get('end') == 'fired' and d.get('fire_match') is not None]

    def charge_block(rs):
        return {'n': len(rs), 'dir_ok': _pct(sum(1 for d in rs if d.get('last', 0) > 0), len(rs)),
                'avg_last': _avg([d.get('last') for d in rs]),
                'avg_mfe': _avg([d.get('mfe') for d in rs]),
                'avg_mae': _avg([d.get('mae') for d in rs])}

    out = {'charge': charge_block(ch),
           'fired_n': len(fired),
           'fire_match': _pct(sum(1 for d in fired if d['fire_match']), len(fired)),
           'by_end': {e: sum(1 for d in ch if d.get('end') == e)
                      for e in ('fired', 'lost', 'timeout')},
           'by_skew': [], 'by_side': {}, 'by_src': {},
           'fire': {'n': len(fr),
                    'cont': _pct(sum(1 for d in fr if d.get('last', 0) > 0), len(fr)),
                    'cont4': _pct(sum(1 for d in fr if (d.get('m4') or 0) > 0),
                                  sum(1 for d in fr if d.get('m4') is not None)),
                    'avg_last': _avg([d.get('last') for d in fr]),
                    'avg_mfe': _avg([d.get('mfe') for d in fr]),
                    'avg_mae': _avg([d.get('mae') for d in fr])},
           'open': {'charge': len((st or {}).get('ep') or {}),
                    'fire': len((st or {}).get('pend_fire') or {})}}
    for lo, hi, lbl in PROB_BUCKETS:
        rs = [d for d in ch if d.get('skew') is not None and lo <= d['skew'] < hi]
        b = charge_block(rs)
        fm = [d for d in rs if d.get('end') == 'fired' and d.get('fire_match') is not None]
        b.update(label=lbl, fire_match=_pct(sum(1 for d in fm if d['fire_match']), len(fm)),
                 fired_n=len(fm))
        out['by_skew'].append(b)
    for side in ('LONG', 'SHORT'):
        rs = [d for d in ch if d.get('dir') == side]
        b = charge_block(rs)
        fm = [d for d in rs if d.get('end') == 'fired' and d.get('fire_match') is not None]
        b.update(fire_match=_pct(sum(1 for d in fm if d['fire_match']), len(fm)), fired_n=len(fm))
        out['by_side'][side] = b
    for src in sorted({d.get('src') or '' for d in ch}):
        out['by_src'][src or '—'] = charge_block([d for d in ch if (d.get('src') or '') == src])
    return out


# ── спільний екземпляр процесу (сканер і 🔭 скан пишуть в ОДИН журнал) ──────
_LOCK = threading.Lock()
_ST: Dict = new_state()
_DIRTY = [False]
_LOADED = [False]


def load(db) -> None:
    if _LOADED[0] or db is None:
        return
    _LOADED[0] = True
    try:
        d = db.get_setting(DB_KEY, None)
    except Exception:
        d = None
    if isinstance(d, dict):
        with _LOCK:
            _ST['ep'] = dict(d.get('ep') or {})
            _ST['pend_fire'] = dict(d.get('pend_fire') or {})
            _ST['done'] = list(d.get('done') or [])[-JOURNAL_MAX:]


def note(sym: str, rec: Dict, src: str = '', now: Optional[float] = None) -> None:
    try:
        with _LOCK:
            if observe(_ST, sym, rec, now or time.time(), src):
                _DIRTY[0] = True
    except Exception:
        pass


def flush(db) -> None:
    if db is None or not _DIRTY[0]:
        return
    with _LOCK:
        snap = {'ep': dict(_ST['ep']), 'pend_fire': dict(_ST['pend_fire']),
                'done': list(_ST['done'])}
        _DIRTY[0] = False
    try:
        db.set_setting(DB_KEY, snap)
    except Exception as e:
        _DIRTY[0] = True
        print(f"[SPRING-DIR] persist error: {e}")


def summary() -> Dict:
    with _LOCK:
        return stats(_ST)


def rows() -> List[Dict]:
    with _LOCK:
        return [dict(d) for d in _ST['done']]
