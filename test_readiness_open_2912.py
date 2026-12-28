"""⚡ 29.12: READINESS банера на відкритті угоди + тінь «≥ 60 → ШІ не входить»."""
import importlib.util, os, sys
H = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location('t_' + name, os.path.join(H, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _src(p):
    return open(os.path.join(H, p), encoding='utf-8').read()


def test_readiness_from_weighted():
    sb = _load('spring_banner')
    out = [{'key': 'scan', 'ok': True, 'tension': 60.0, 'total': 100},
           {'key': 'wl', 'ok': True, 'tension': 30.0, 'total': 50},
           {'key': 'all', 'ok': True}]
    r = sb.readiness_from(out)
    assert r['scan'] == 60.0 and r['wl'] == 30.0 and r['all'] == 50.0
    r = sb.readiness_from([{'key': 'scan', 'ok': False}, {'key': 'wl', 'ok': True, 'tension': 22}])
    assert r == {'all': 22.0, 'scan': None, 'wl': 22.0}
    assert sb.readiness_from([])['all'] is None


def test_buckets_agree():
    bs, sl = _load('banner_stats'), _load('ai_selflearn')
    for x in (None, 'x', 0, 19.9, 20, 39.9, 40, 49.9, 50, 59.9, 60, 95):
        assert bs.rdns_bucket(x) == sl.RDNS_BUCKET(x), x
    assert bs.rdns_bucket(65) == 'ge60' and bs.rdns_bucket(25) == '20_40'


def test_banner_stats_and_export():
    bs = _load('banner_stats')
    tr = []
    for i, (rd, pct) in enumerate(((25, 1.0), (30, 0.5), (65, -1.0), (70, -0.4), (None, 0.2))):
        bo = {'smc': 'LONG'}
        if rd is not None:
            bo['rdns'] = {'all': rd, 'scan': rd, 'wl': None}
        tr.append({'side': 'LONG', 'pnl_pct': pct, 'banners_open': bo, 'symbol': 'X%d' % i})
    st = bs.stats(tr)
    assert st['rdns']['20_40']['n'] == 2 and st['rdns']['ge60']['n'] == 2
    rows = bs.export_rows(tr)
    assert rows[0]['rdns_all'] == 25 and rows[0]['rdns_wl'] == '' and rows[4]['rdns_all'] == ''


def test_selflearn_shadow_gate():
    sl = _load('ai_selflearn')
    E = []
    for rd, res, r in ((30, 'win', 1.5), (35, 'win', 1.5), (65, 'loss', -1.0), (70, 'loss', -1.0), (None, 'win', 1.5)):
        E.append({'S': 'A', 'side': 'LONG', 'scen': 'E2', 'done': True, 'res': res, 'r': r, 'rdns': rd})
    L = sl.learn(E, [], {})
    assert L['rdns']['20_40']['n'] == 2 and L['rdns']['ge60']['n'] == 2
    assert L['rdns_gate']['block']['exp_r'] == -1.0 and L['rdns_gate']['pass']['wr'] == 100.0
    assert L['rdns_shadow'] == 60.0
    assert L['rdns_window'] == [20.0, 40.0]
    assert L['rdns_gate']['window']['n'] == 2 and L['rdns_gate']['above']['n'] == 2
    assert sl.RDNS_ZONE(10) == 'below' and sl.RDNS_ZONE(20) == 'window' and sl.RDNS_ZONE(40) == 'above'
    assert sl.RDNS_ZONE(None) is None


def test_wiring_only_shadow():
    tm = _src('detection/trade_manager.py')
    assert "snap['rdns'] = sb.readiness_now()" in tm
    ai = _src('detection/ai_signals.py')
    assert "r['rdns'] = self.readiness_banner()" in ai
    # правило лише тінь: у воротах входу ШІ його немає
    blk = ai.split('def ai_entry_block', 1)[1].split('\ndef ', 1)[0]
    assert 'rdns' not in blk and 'readiness_banner' not in blk
    html = _src('templates/smart_money.html')
    assert '_aipRdnsHTML(L.rdns, L.rdns_gate, L.rdns_shadow, L.rdns_window)' in html and 'st.rdns' in html


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
