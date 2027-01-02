"""📈 Трейлінг-стоп прибутку для угод ШІ + тінь «коли саме його вмикати» (07.12).

Вимога користувача: «коли угода показує хороший результат, щоб не втратити
високі показники — запуск саме в такі моменти трейлінг-стопу… Додай також
статистику… Щоб було розуміння для супер мозку, коли і в який саме момент
вмикати такий алгоритм.»

Модель (ЧИСТІ функції, жодного I/O):
- одиниця — R = ризик плану угоди ШІ (`ai_plan.risk_pct`, % від входу);
- ВАРІАНТ трейлу = (активація, відстань): трейл озброюється, коли пік угоди
  досяг `act` R; стоп = пік − `dist` R, але НЕ гірший за беззбиток із
  комісіями (`BE_LOCK_PCT`) — тобто трейл ніколи не перетворює прибуткову
  угоду на збиткову;
- ТІНЬ: на КОЖНІЙ угоді ШІ одночасно ведуться всі варіанти (`VARIANTS`);
  на закритті — що дав би кожен (вихід за стопом трейлу або, якщо стоп не
  зачепило, фактичний вихід угоди — решта правил виходу ж діяла б так само);
  `gain` = R варіанта − фактичний R;
- СТАТИСТИКА (`stats`) — по варіанту загалом і окремо по сценарію / боку:
  скільки разів озброювався, спрацьовував, середній виграш у R, частка угод,
  де допоміг / нашкодив, середній час від входу до активації;
- 🧠 ВИБІР (`pick`): мозок вмикає трейл лише варіантом, що в тіні дав
  стабільний плюс (≥ `MIN_N` угод, сер. виграш ≥ `MIN_GAIN_R`); спершу
  статистика сценарію+боку, потім загальна. Немає переваги → у режимі
  «learn» трейл ще не діє (лише тінь), у режимі «on» — варіант з налаштувань.
"""
from typing import Dict, List, Optional, Tuple

ACTS = (0.5, 1.0, 1.5, 2.0)        # активація: пік угоди ≥ N R
DISTS = (0.3, 0.5, 0.75, 1.0)      # відстань стопу від піку, R
BE_LOCK_PCT = 0.12                 # стоп не гірший за вхід + комісії (раунд-трип)
MIN_N = 15                         # угод у тіні, щоб мозок довіряв варіанту
MIN_GAIN_R = 0.05                  # сер. виграш варіанта проти факту, R
RISK_MIN, RISK_MAX = 0.2, 10.0     # ризик плану поза межами — фолбек
RISK_FALLBACK = 1.0
MODES = ('learn', 'on', 'off')


def vkey(act, dist) -> str:
    return f'{float(act):g}/{float(dist):g}'


def parse_key(key: str) -> Optional[Tuple[float, float]]:
    try:
        a, d = str(key).split('/')
        return float(a), float(d)
    except (ValueError, AttributeError):
        return None


VARIANTS = [vkey(a, d) for a in ACTS for d in DISTS]


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def risk_of(pos: Dict) -> float:
    """Ризик угоди у % від входу: план ШІ → фолбек 1%."""
    r = _f(((pos or {}).get('ai_plan') or {}).get('risk_pct'))
    if r is None or not (RISK_MIN <= abs(r) <= RISK_MAX):
        return RISK_FALLBACK
    return abs(r)


def r_of(side: str, entry, price, risk_pct) -> Optional[float]:
    """R угоди за ціною. ЧИСТА."""
    en, px, rk = _f(entry), _f(price), _f(risk_pct)
    if not en or not px or not rk or en <= 0 or rk <= 0:
        return None
    mv = (px / en - 1.0) * 100.0 * (1 if str(side).upper() == 'LONG' else -1)
    return mv / rk


def track(st: Optional[Dict], side: str, entry, risk_pct, price, lo=None, hi=None,
          now: float = 0.0, opened_at=None) -> Dict:
    """Тік угоди: оновлює тінь УСІХ варіантів. ЧИСТА (повертає новий стан).

    Спершу перевіряємо стоп кожного озброєного варіанта несприятливим
    екстремумом тіку (стоп від ПОПЕРЕДНЬОГО піку — ґніт в обидва боки не
    закриває сам себе), потім піднімаємо пік і озброюємо / підтягуємо."""
    sd = str(side).upper()
    st = dict(st or {})
    rk = _f(st.get('risk')) or _f(risk_pct) or RISK_FALLBACK
    st['risk'] = rk
    r_now = r_of(sd, entry, price, rk)
    if r_now is None:
        return st
    fav_px = (hi if sd == 'LONG' else lo) or price
    adv_px = (lo if sd == 'LONG' else hi) or price
    r_fav = r_of(sd, entry, fav_px, rk)
    r_adv = r_of(sd, entry, adv_px, rk)
    r_fav = max(r_now, r_fav) if r_fav is not None else r_now
    r_adv = min(r_now, r_adv) if r_adv is not None else r_now
    be_r = BE_LOCK_PCT / rk
    vs = dict(st.get('v') or {})
    for key in VARIANTS:
        v = dict(vs.get(key) or {})
        if v.get('hit_t'):
            vs[key] = v
            continue
        stop = _f(v.get('stop_r'))
        if stop is not None and r_adv <= stop:
            v['hit_t'] = int(now)
            v['hit_r'] = round(stop if r_now >= stop else r_now, 3)
        vs[key] = v
    peak = max(_f(st.get('peak_r')) or 0.0, r_fav)
    if peak > (_f(st.get('peak_r')) or 0.0):
        st['peak_t'] = int(now)
    st['peak_r'] = round(peak, 3)
    for key in VARIANTS:
        v = vs[key]
        if v.get('hit_t'):
            continue
        act, dist = parse_key(key)
        if not v.get('on_t') and peak >= act:
            v['on_t'] = int(now)
            v['on_r'] = round(peak, 3)
            if opened_at:
                try:
                    v['on_min'] = round(max(0.0, now - float(opened_at)) / 60.0, 1)
                except (TypeError, ValueError):
                    pass
        if v.get('on_t'):
            v['stop_r'] = round(max(peak - dist, be_r), 3)
    st['v'] = vs
    st['r_now'] = round(r_now, 3)
    return st


def live_hit(st: Optional[Dict], key: str) -> Optional[Dict]:
    """Застосований варіант зачепило? → {'stop_r', 'hit_r', 'peak_r'} або None."""
    v = ((st or {}).get('v') or {}).get(key) or {}
    if not v.get('hit_t'):
        return None
    return {'stop_r': v.get('stop_r'), 'hit_r': v.get('hit_r'),
            'peak_r': (st or {}).get('peak_r'), 'key': key}


def close_result(st: Optional[Dict], final_r) -> Dict:
    """Закриття угоди: що дав би кожен варіант. ЧИСТА.
    → {key: {'on', 'hit', 'exit_r', 'gain', 'on_min', 'on_r'}}."""
    fr = _f(final_r)
    out = {}
    if fr is None:
        return out
    for key in VARIANTS:
        v = ((st or {}).get('v') or {}).get(key) or {}
        hit = bool(v.get('hit_t'))
        ex = _f(v.get('hit_r')) if hit else fr
        if ex is None:
            ex = fr
        out[key] = {'on': bool(v.get('on_t')), 'hit': hit, 'exit_r': round(ex, 3),
                    'gain': round(ex - fr, 3), 'on_min': v.get('on_min'), 'on_r': v.get('on_r')}
    return out


def record(closed: Dict) -> Optional[Dict]:
    """Закрита угода ШІ → запис тіні трейлу. ЧИСТА."""
    st = (closed or {}).get('ai_trail')
    if not isinstance(st, dict) or not st.get('v'):
        return None
    rk = _f(st.get('risk')) or risk_of(closed)
    pnl = _f(closed.get('pnl_pct'))
    if pnl is None:
        pnl = _f(closed.get('pnl_move_pct'))
    if pnl is None or not rk:
        return None
    final_r = pnl / rk
    res = close_result(st, final_r)
    if not res:
        return None
    S = str(closed.get('symbol') or '').upper()
    k = f"{S}|{int(_f(closed.get('opened_at')) or 0)}|{'S' if (closed.get('is_shadow') or closed.get('is_paper')) else 'R'}"
    best = max(res.items(), key=lambda kv: kv[1]['gain'])
    return {'k': k, 'S': S, 'side': str(closed.get('side') or '').upper(),
            'scen': str(closed.get('ai_scenario') or ''), 't': _f(closed.get('closed_at')),
            'risk': round(rk, 3), 'final_r': round(final_r, 3), 'peak_r': st.get('peak_r'),
            'applied': st.get('applied') or '', 'res': res,
            'cut': (st.get('applied') or '') if closed.get('reason') == 'ai_trail_exit' else '',
            'best': best[0] if best[1]['gain'] > 0 else '', 'reason': closed.get('reason') or ''}


def _agg(recs: List[Dict]) -> Dict:
    out = {}
    for key in VARIANTS:
        n = on = hit = better = worse = 0
        gsum = 0.0
        mins = []
        for r in recs:
            x = (r.get('res') or {}).get(key)
            if not x:
                continue
            # угоду закрив ЗАСТОСОВАНИЙ трейл → результат ширших варіантів, які
            # не зачепило, невідомий (угода могла йти далі) — не рахуємо їх
            if r.get('cut') and not x.get('hit') and key != r.get('cut'):
                continue
            n += 1
            on += 1 if x.get('on') else 0
            hit += 1 if x.get('hit') else 0
            g = _f(x.get('gain')) or 0.0
            gsum += g
            better += 1 if g > 0.02 else 0
            worse += 1 if g < -0.02 else 0
            if x.get('on_min') is not None:
                mins.append(float(x['on_min']))
        if not n:
            continue
        out[key] = {'n': n, 'on': on, 'hit': hit, 'avg': round(gsum / n, 3), 'sum': round(gsum, 2),
                    'better_pct': round(100.0 * better / n, 1), 'worse_pct': round(100.0 * worse / n, 1),
                    'on_min': round(sorted(mins)[len(mins) // 2], 1) if mins else None}
    return out


def _best(agg: Dict) -> Optional[str]:
    ok = [(k, v) for k, v in (agg or {}).items() if v['n'] >= MIN_N and v['avg'] >= MIN_GAIN_R]
    if not ok:
        return None
    return max(ok, key=lambda kv: (kv[1]['avg'], kv[1]['better_pct']))[0]


def stats(recs: List[Dict]) -> Dict:
    """📊 Статистика тіні трейлу. ЧИСТА.
    → {'n', 'all' {key: …}, 'best', 'by' {E2|LONG: {'n', 'best', 'top'}}, 'peak'}."""
    recs = [r for r in recs or [] if isinstance(r, dict) and r.get('res')]
    al = _agg(recs)
    by = {}
    grp: Dict[str, List[Dict]] = {}
    for r in recs:
        if r.get('scen'):
            grp.setdefault(f"{r['scen']}|{r.get('side')}", []).append(r)
    for g, rs in grp.items():
        a = _agg(rs)
        b = _best(a)
        top = b or (max(a.items(), key=lambda kv: kv[1]['avg'])[0] if a else None)
        by[g] = {'n': len(rs), 'best': b, 'top': top, 'top_avg': (a.get(top) or {}).get('avg') if top else None}
    pk = [_f(r.get('peak_r')) for r in recs if _f(r.get('peak_r')) is not None]
    return {'n': len(recs), 'all': al, 'best': _best(al), 'by': by,
            'peak': {'ge1': sum(1 for p in pk if p >= 1.0), 'ge2': sum(1 for p in pk if p >= 2.0),
                     'avg': round(sum(pk) / len(pk), 2) if pk else None},
            'min_n': MIN_N, 'min_gain': MIN_GAIN_R}


def pick(learned: Optional[Dict], scen: str = '', side: str = '', mode: str = 'learn',
         fixed: Optional[str] = None) -> Tuple[Optional[str], str]:
    """🧠 Який варіант трейлу застосувати до угоди. ЧИСТА.
    → (key | None, пояснення)."""
    if mode == 'off':
        return None, 'трейл вимкнено'
    L = learned or {}
    g = (L.get('by') or {}).get(f'{scen}|{str(side).upper()}') or {}
    if g.get('best'):
        return g['best'], f"🧠 найкращий у тіні для {scen} {str(side).upper()} ({g['n']} угод)"
    if L.get('best'):
        a = (L.get('all') or {}).get(L['best']) or {}
        return L['best'], f"🧠 найкращий у тіні загалом (+{a.get('avg')}R на угоду, {a.get('n')} угод)"
    if mode == 'on':
        k = fixed if parse_key(fixed or '') else vkey(1.0, 0.5)
        return k, 'з налаштувань (тінь ще не має переваги)'
    n = L.get('n') or 0
    return None, f"🎓 тінь ще вчиться ({n}/{MIN_N} угод) — трейл не діє"


def from_memory(cases: List[Dict]) -> List[Dict]:
    """Випадки пам'яті `trail` (feat = {'g|key': gain, 'h|key': 1/0, 'o|key': 1/0,
    'm|key': хв}) → записи для `stats`. ЧИСТА."""
    out = []
    for c in cases or []:
        if c.get('kind') != 'trail' or not c.get('done'):
            continue
        f = c.get('feat') or {}
        res = {}
        for key in VARIANTS:
            g = _f(f.get('g|' + key))
            if g is None:
                continue
            res[key] = {'gain': g, 'hit': bool(f.get('h|' + key)), 'on': bool(f.get('o|' + key)),
                        'on_min': _f(f.get('m|' + key))}
        if res:
            out.append({'res': res, 'cut': f.get('cut') or '', 'scen': c.get('scen') or '', 'side': c.get('side'),
                        'peak_r': _f(c.get('r'))})
    return out


def memory_case(rec: Dict) -> Optional[Dict]:
    """Запис тіні трейлу → випадок пам'яті `trail` (ключ `t|…`). ЧИСТА."""
    if not isinstance(rec, dict) or not rec.get('k') or not rec.get('res'):
        return None
    feat = {}
    for key, x in rec['res'].items():
        feat['g|' + key] = x.get('gain')
        if x.get('hit'):
            feat['h|' + key] = 1
        if x.get('on'):
            feat['o|' + key] = 1
        if x.get('on_min') is not None:
            feat['m|' + key] = x.get('on_min')
    if rec.get('cut'):
        feat['cut'] = rec['cut']
    return {'key': 't|' + str(rec['k'])[:110], 'kind': 'trail', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': rec.get('scen') or '', 'verdict': (rec.get('best') or '')[:24],
            'src': 'shadow', 't': rec.get('t'), 'done': True, 'res': 'better' if rec.get('best') else 'none',
            'r': rec.get('peak_r'), 'mfe': rec.get('peak_r'), 'mae': None, 'conf': None,
            'block': '', 'block_cls': '', 'feat': feat,
            'ctx': {'final_r': rec.get('final_r'), 'cut': rec.get('cut'), 'risk': rec.get('risk'), 'applied': rec.get('applied'),
                    'reason': rec.get('reason')}, 'path': None}
