"""28.12: 🧪 тінь Funding «TP-1 0.7R → беззбиток → трейл → підлога TP-2» (лише порівняння)."""
import os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


fw = _mod('detection.funding_watch', os.path.join(os.path.dirname(__file__), 'detection', 'funding_watch.py'))
PLAN = {'entry': 100.0, 'sl': 99.0}       # 1R = 1 пункт (LONG)


def _run(prices, side='LONG', plan=PLAN, step=60):
    st = fw.t2_new(0)
    for i, p in enumerate(prices):
        st = fw.t2_step(st, side, plan, p, p, p, (i + 1) * step)
    return st


def test_stop_before_tp1_is_minus_one():
    st = _run([100.3, 99.5, 98.9])
    assert st['done'] and st['res'] == 'sl' and st['r'] == -1.0


def test_tp1_then_trail():
    st = _run([100.8, 100.2])               # TP-1 на +0.7R → стоп пік − 0.5R = +0.3R
    assert st['tp1'] and st['res'] == 'trail'
    assert st['r'] == 0.5                   # 50 % × 0.7R + 50 % × 0.3R
    st = fw.t2_step(fw.t2_new(0), 'LONG', PLAN, 100.7, 100.7, 100.7, 60)
    assert st['tp1'] and st['stop'] >= 0.0  # ніколи нижче беззбитку після TP-1


def test_floor_at_tp2_and_trail_onward():
    st = _run([100.8, 102.1, 101.95])       # пік 2.1R → підлога 2R, відкат за неї
    assert st['floor'] and st['res'] == 'floor'
    assert st['r'] == round(0.35 + 0.5 * 2.0, 2)
    st = _run([100.8, 102.1, 103.5, 102.95])  # рух далі: трейл пік − 0.5R = 3.0R
    assert st['res'] == 'trail' or st['res'] == 'floor'
    assert st['r'] == round(0.35 + 0.5 * 3.0, 2)


def test_short_mirror_and_adverse_checked_first():
    plan = {'entry': 100.0, 'sl': 101.0}
    st = fw.t2_new(0)
    st = fw.t2_step(st, 'SHORT', plan, 99.5, 98.0, 101.2, 60)   # в одному такті і стоп, і +2R
    assert st['done'] and st['r'] == -1.0                        # песимістично: стоп першим


def test_time_limits():
    st = _run([100.3], step=fw.SHADOW_SEC)
    assert st['res'] == 'time' and st['r'] == 0.3
    st = fw.t2_new(0)
    st = fw.t2_step(st, 'LONG', PLAN, 102.2, 102.2, 102.2, 60)
    st = fw.t2_step(st, 'LONG', PLAN, 102.3, 102.3, 102.3, fw.SHADOW_SEC + 60)
    assert not st['done']                                        # з підлогою — далі
    st = fw.t2_step(st, 'LONG', PLAN, 102.3, 102.3, 102.3, fw.T2_MAX_SEC + 60)
    assert st['done'] and st['res'] == 'time'


def test_stats_compare_same_entries():
    rows = [{'res': 'tp', 'r': 2.0, 't2': {'done': True, 'r': 2.35, 'tp1': True, 'floor': True}},
            {'res': 'sl', 'r': -1.0, 't2': {'done': True, 'r': 0.35, 'tp1': True}},
            {'res': 'sl', 'r': -1.0, 't2': {'done': False}}]
    t = fw.t2_stats(rows)
    assert t['n'] == 2 and t['avg_r'] == 1.35 and t['old_r'] == 0.5
    assert t['better'] == 2 and t['worse'] == 0 and t['floor'] == 1
    assert fw.shadow_stats(rows)['t2']['n'] == 2


def test_engine_tracks_after_old_shadow_done_and_never_trades():
    src = open(os.path.join(os.path.dirname(__file__), 'detection', 'funding_watch.py'), encoding='utf-8').read()
    body = src.split('def _t2_tick', 1)[1].split('\n    def ', 1)[0]
    assert 'manual_open' not in body and 'on_signal' not in body
    assert 'not t2_live(c)' in src                    # монету не прибираємо, поки тінь відкрита
    w = fw.FundingWatch.__new__(fw.FundingWatch)
    w._shadow, w._dirty = [{'symbol': 'X', 't': 10, 'res': 'tp', 'r': 2.0}], False
    w._err = lambda e: (_ for _ in ()).throw(e)
    c = {'side': 'LONG', 'trade': {'t': 10, 'entry': 100.0, 'sl': 99.0, 'res': 'tp',
                                     't2': fw.t2_new(10)}, 'px_lo': 98.5, 'px_hi': 100.0}
    w._t2_tick('X', c, 99.0, 100)
    assert c['trade']['t2']['done'] and w._shadow[0]['t2']['r'] == -1.0


def test_ui_line():
    html = open(os.path.join(os.path.dirname(__file__), 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'function _fwT2Line' in html and '${_fwT2Line(sh.t2)}' in html


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v(); n += 1
    print('OK', n)
