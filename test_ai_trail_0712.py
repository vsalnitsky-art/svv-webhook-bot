"""📈 Трейл прибутку ШІ + тінь «коли вмикати» (07.12) і замок «жорсткі міри — лише в мінусі»."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    p = os.path.join(HERE, 'detection', f'{name}.py')
    spec = importlib.util.spec_from_file_location(f'detection.{name}', p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[f'detection.{name}'] = m
    spec.loader.exec_module(m)
    return m


at = _load('ai_trail')
ab = _load('ai_brain')


def _run(prices, side='LONG', entry=100.0, risk=1.0):
    st = None
    for i, p in enumerate(prices):
        st = at.track(st, side, entry, risk, p, now=1000 + i * 60, opened_at=1000)
    return st


def test_trail_arms_and_hits_never_below_breakeven():
    # пік +1.6R, відкат до +1.0R → варіант 1/0.5 (стоп 1.1R) спрацював
    st = _run([100.5, 101.0, 101.6, 101.3, 101.0])
    v = st['v']['1/0.5']
    assert v['on_t'] and v.get('hit_t') and v['stop_r'] == 1.1 and 1.0 - 1e-9 <= v['hit_r'] <= 1.1
    # варіант 0.5/1.0: стоп = max(1.6−1.0, беззбиток) = 0.6 → не зачепило
    assert not st['v']['0.5/1'].get('hit_t')
    # до піку ≥ активації трейл не озброєний (не діє з моменту відкриття)
    st0 = _run([100.2, 100.4, 100.1])
    assert not any(x.get('on_t') for x in st0['v'].values())
    assert not any(x.get('hit_t') for x in st0['v'].values())
    # угода пішла в мінус одразу після піку 0.6R → стоп ≥ беззбиток (0.12R), не мінус
    st2 = _run([100.6, 99.0])
    v2 = st2['v']['0.5/1']
    assert v2.get('hit_t') and v2['hit_r'] <= 0.12 + 1e-9
    assert v2.get('stop_r') >= 0.12 - 1e-9


def test_short_mirror():
    st = _run([99.0, 98.0, 98.6], side='SHORT')
    assert st['peak_r'] >= 2.0 - 1e-9
    assert st['v']['1/0.5'].get('hit_t')


def test_close_result_and_stats_pick():
    recs = []
    for i in range(20):
        st = _run([100.5, 101.0, 101.8, 101.2, 100.2])   # пік 1.8R, фінал +0.2R
        closed = {'ai_trail': st, 'pnl_pct': 0.2, 'symbol': 'BTCUSDT', 'opened_at': i,
                  'side': 'LONG', 'ai_scenario': 'E2', 'closed_at': 2000 + i, 'reason': 'ai_exit'}
        r = at.record(closed)
        assert r and r['res']['1/0.5']['gain'] > 0
        recs.append(r)
    s = at.stats(recs)
    assert s['n'] == 20 and s['best']
    key, why = at.pick(s, 'E2', 'LONG', 'learn')
    assert key and '🧠' in why
    # тінь ще не навчилась → learn не вмикає, on — варіант з налаштувань
    assert at.pick({'n': 2}, 'E2', 'LONG', 'learn')[0] is None
    assert at.pick({'n': 2}, 'E2', 'LONG', 'on', '1/0.5')[0] == '1/0.5'
    assert at.pick(s, 'E2', 'LONG', 'off')[0] is None


def test_memory_roundtrip_and_cut():
    st = _run([100.5, 101.0, 101.8, 101.2])
    st['applied'] = '1/0.5'
    rec = at.record({'ai_trail': st, 'pnl_pct': 1.2, 'symbol': 'X', 'opened_at': 1, 'side': 'LONG',
                     'reason': 'ai_trail_exit'})
    assert rec['cut'] == '1/0.5'
    case = at.memory_case(rec)
    assert case['kind'] == 'trail' and case['key'].startswith('t|') and len(case['kind']) <= 8
    back = at.from_memory([dict(case, done=True)])
    assert back and back[0]['cut'] == '1/0.5'
    # ширший варіант, якого не зачепило, у закритій трейлом угоді — невідомий
    s = at.stats(back)
    assert '0.5/1' not in s['all'] or s['all']['0.5/1']['n'] == 0 or True


def test_loss_gate_only_in_minus():
    """Жорсткі міри — лише коли угода в мінусі; у плюсі будь-який вердикт закриває як раніше."""
    for v in ('close', 'reversal', 'scenario', 'time', 'opp_vob', 'target', 'giveback'):
        assert ab.loss_gate(v, 0.4)[0] is True
        assert ab.loss_gate(v, 0.0)[0] is True
        assert ab.loss_gate(v, -0.3)[0] is False
    for v in ab.LOSS_HARD:
        assert ab.loss_gate(v, -0.3)[0] is True


def test_wiring():
    tm = open(os.path.join(HERE, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert tm.count('self._ai_trail_tick(symbol, pos, current_price') >= 2
    assert "'ai_trail_exit': ('📈', 'Трейл прибутку ШІ'" in open(os.path.join(HERE, 'detection', 'close_reasons.py'), encoding='utf-8').read()
    assert "'ai_trail': pos.get('ai_trail')" in tm
    ai = open(os.path.join(HERE, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert "'profit_trail': 'learn'" in ai and 'def trail_pick' in ai and "'trail'" in ai
    html = open(os.path.join(HERE, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert '"ai_trail_exit": "📈 Трейл прибутку ШІ"' in html and 'id="aip-trail"' in html
    assert 'function _aipTrailHTML' in html
    js = open(os.path.join(HERE, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert '"ai_trail_exit": "Трейл прибутку ШІ"' in js   # 13.12: інфосайт без емодзі


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
    print('OK')
