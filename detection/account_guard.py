"""🛡 «Охорона рахунку» + автоматичний відбір стратегій — ЛИШЕ ТІНЬ (29.12).

Вимога користувача: «Охорону рахунку і автоматичний відбір стратегій за
результатом тестових угод — залиш в тіні, потім проаналізуємо результати».

Модуль НІЧОГО не блокує і не відкриває (тест-замок). Він переграє закриті угоди
книги в порядку відкриття і для кожної відповідає: чи пропустила б її охорона,
маючи лише те, що було відомо В МОМЕНТ відкриття. Далі — порівняння «усі угоди»
проти «лише пропущені» ($, макс. просідання).

Правила (усі ЧИСТІ, параметри — `DEFAULTS`):
1. ⛔ денний ліміт збитку — реалізований збиток пропущених угод за день (UTC) ≥
   `daily_loss_x` × ризик угоди (деф. 2 × 3% = 6% депозиту) → до кінця дня нових
   угод немає;
2. 🔁 серія збитків — `streak_n` (4) збиткових пропущених угод поспіль → пауза
   `streak_pause_h` (6) год від закриття останньої;
3. ↕ експозиція — не більше `max_open_side` (3) одночасно відкритих угод одного
   боку і `max_side_1h` (2) нових угод одного боку за годину;
4. 🎓 відбір стратегій — вид угоди (`cat_of`) з ≥ `strat_min_n` (30) закритими
   угодами вимикається, коли сума останніх `strat_window` (40) ≤ 0 або хоч одна
   половина вікна ≤ 0; оцінка — за ВСІМА угодами виду (тестова книга торгує
   все, саме вона й вирішує, що пускати в реальну).
Заблокована угода не рахується ні у відкритих, ні в денному збитку, ні в серії
(вона «не відбулась»), але рахується в оцінці стратегії.
"""
import importlib.util
import os
import sys

DEFAULTS = {
    'risk_pct': 3.0,
    'daily_loss_x': 2.0,
    'streak_n': 4,
    'streak_pause_h': 6.0,
    'max_open_side': 3,
    'max_side_1h': 2,
    'strat_min_n': 30,
    'strat_window': 40,
}

REASONS = {
    'daily': '⛔ денний ліміт збитку',
    'streak': '🔁 серія збитків — пауза',
    'open_side': '↕ забагато відкритих угод в один бік',
    'side_1h': '↕ забагато нових угод в один бік за годину',
    'strategy': '🎓 стратегія вимкнена — від’ємний результат',
}


def _sl():
    m = sys.modules.get('detection.signal_labels')
    if m is not None:
        return m
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'signal_labels.py')
        sp = importlib.util.spec_from_file_location('detection.signal_labels', p)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        sys.modules['detection.signal_labels'] = m
        return m
    except Exception:
        return None


def cat_of(c) -> str:
    """ЧИСТА: вид угоди — двигун із перекриттям картинки, інакше код сигналу;
    угоди ШІ — ще й за Пружиною (`ai_src`: wl / scan)."""
    ob = str((c or {}).get('opened_by') or '')
    m = _sl()
    if m is None:
        code = ob.split(' → ', 1)[0].split(' · ', 1)[0].strip()
        eng = ''
    else:
        code = m.signal_code_of(ob) or ''
        eng = m.engine_code_of(ob) or ''
        if eng and eng in getattr(m, 'ENGINE_ICON_OVERRIDE', {}):
            return eng
    if code.startswith('manual'):
        code = 'manual'
    if code == 'ai' and (c or {}).get('ai_src') in ('wl', 'scan'):
        return 'ai_' + c['ai_src']
    return code or 'other'


def usd_of(c) -> float:
    v = (c or {}).get('pnl_usd')
    if v is None:
        v = ((c or {}).get('paper_result') or {}).get('net_usd')
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def _num(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def strategy_gate(results, s=None):
    """ЧИСТА: `results` — $ закритих угод виду в порядку закриття.
    → (ok, why, info). Менше `strat_min_n` — вчиться (пропускаємо)."""
    s = dict(DEFAULTS, **(s or {}))
    n = len(results)
    if n < int(s['strat_min_n']):
        return True, '', {'n': n, 'state': 'learning'}
    w = list(results[-int(s['strat_window']):])
    h = len(w) // 2
    tot, a, b = sum(w), sum(w[:h]), sum(w[h:])
    info = {'n': n, 'sum': round(tot, 2), 'h1': round(a, 2), 'h2': round(b, 2)}
    if tot <= 0 or a <= 0 or b <= 0:
        return False, REASONS['strategy'], dict(info, state='off')
    return True, '', dict(info, state='on')


def replay(trades, deposit, s=None):
    """ЧИСТА: переграти закриті угоди. → (rows, stats).
    rows — по угоді: {symbol, side, cat, t, closed_at, usd, pass, why, rule}."""
    s = dict(DEFAULTS, **(s or {}))
    dep = max(1.0, _num(deposit, 1000.0))
    lim = dep * _num(s['risk_pct'], 3.0) / 100.0 * _num(s['daily_loss_x'], 2.0)
    tr = []
    for c in trades or []:
        t, ce = _num(c.get('opened_at')), _num(c.get('closed_at'))
        side = str(c.get('side') or c.get('direction') or '').upper()
        if t <= 0 or ce <= 0 or side not in ('LONG', 'SHORT'):
            continue
        tr.append({'symbol': c.get('symbol'), 'side': side, 'cat': cat_of(c),
                   't': t, 'closed_at': ce, 'usd': usd_of(c)})
    tr.sort(key=lambda x: x['t'])
    passed = []
    rows = []
    for x in tr:
        t = x['t']
        why, rule = '', ''
        day = int(t // 86400)
        done = [p for p in passed if p['closed_at'] <= t]
        dloss = sum(p['usd'] for p in done if int(p['closed_at'] // 86400) == day)
        if dloss <= -lim:
            why, rule = REASONS['daily'], 'daily'
        if not why:
            st = sorted(done, key=lambda p: p['closed_at'])
            k = 0
            for p in reversed(st):
                if p['usd'] < 0:
                    k += 1
                else:
                    break
            if k >= int(s['streak_n']) and t - st[-1]['closed_at'] < _num(s['streak_pause_h']) * 3600:
                why, rule = REASONS['streak'], 'streak'
        if not why:
            opn = [p for p in passed if p['side'] == x['side'] and p['t'] <= t < p['closed_at']]
            if len(opn) >= int(s['max_open_side']):
                why, rule = REASONS['open_side'], 'open_side'
        if not why:
            n1 = [p for p in passed if p['side'] == x['side'] and t - 3600 <= p['t'] <= t]
            if len(n1) >= int(s['max_side_1h']):
                why, rule = REASONS['side_1h'], 'side_1h'
        if not why:
            hist = [y['usd'] for y in sorted(tr, key=lambda y: y['closed_at'])
                    if y['cat'] == x['cat'] and y['closed_at'] <= t]
            ok, w, _i = strategy_gate(hist, s)
            if not ok:
                why, rule = w, 'strategy'
        r = dict(x, **{'pass': not why, 'why': why, 'rule': rule})
        rows.append(r)
        if not why:
            passed.append(x)
    return rows, stats(rows, tr, s)


def _dd(seq):
    eq = pk = dd = 0.0
    for v in seq:
        eq += v
        pk = max(pk, eq)
        dd = min(dd, eq - pk)
    return round(dd, 2)


def stats(rows, all_trades=None, s=None):
    """ЧИСТА: зведення «усі угоди» проти «лише пропущені охороною»."""
    rows = rows or []
    allc = sorted(rows, key=lambda r: r['closed_at'])
    pas = [r for r in allc if r['pass']]
    blk = [r for r in allc if not r['pass']]

    def agg(xs):
        n = len(xs)
        tot = sum(r['usd'] for r in xs)
        return {'n': n, 'usd': round(tot, 2), 'win': (round(sum(1 for r in xs if r['usd'] > 0) / n * 100, 1) if n else None),
                'avg': (round(tot / n, 2) if n else None)}

    by = {}
    for r in blk:
        g = by.setdefault(r['rule'], {'name': REASONS.get(r['rule'], r['rule']), 'rows': []})
        g['rows'].append(r)
    blocked = {k: dict(agg(v['rows']), name=v['name']) for k, v in by.items()}
    cats = {}
    for r in allc:
        cats.setdefault(r['cat'], []).append(r)
    strat = {}
    for k, xs in cats.items():
        ok, _w, info = strategy_gate([r['usd'] for r in xs], s)
        strat[k] = dict(agg(xs), state=info.get('state'), h1=info.get('h1'), h2=info.get('h2'),
                        passed=agg([r for r in xs if r['pass']]))
    return {'all': dict(agg(allc), dd=_dd([r['usd'] for r in allc])),
            'passed': dict(agg(pas), dd=_dd([r['usd'] for r in pas])),
            'blocked': blocked, 'blocked_all': agg(blk),
            'gain': round(sum(r['usd'] for r in pas) - sum(r['usd'] for r in allc), 2),
            'strategies': strat, 'rules': dict(DEFAULTS, **(s or {})), 'names': REASONS}
