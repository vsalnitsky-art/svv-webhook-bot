"""📥 29.12: історичний збір Binance / Bybit для навчання ШІ."""
import ast, importlib.util, json, os, re, subprocess, tempfile, time, zipfile, gzip, csv
R = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('hist_collect', os.path.join(R, 'detection', 'hist_collect.py'))
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)


class Resp:
    def __init__(self, js, code=200, hdr=None):
        self._js, self.status_code, self.headers = js, code, hdr or {}
    def json(self): return self._js
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(self.status_code)


class FakeSess:
    """Емулює потрібні ендпоінти обох бірж (свічки щогодини, від now назад)."""
    def __init__(self, block=False):
        self.block, self.calls = block, []
    def get(self, url, params=None, timeout=None, headers=None):
        p = params or {}; self.calls.append(url)
        if self.block and 'bybit' in url: return Resp({}, 429)
        if url.endswith('/fapi/v1/klines'):
            step = H.TF_SEC[p['interval']] * 1000
            t = (p['startTime'] // step + 1) * step
            rows = []
            while t < p['endTime'] and len(rows) < p['limit']:
                rows.append([t, '1', '2', '0.5', '1.5', '10', t + step - 1, '15', 3, '6', '9']); t += step
            return Resp(rows, hdr={'X-MBX-USED-WEIGHT-1M': '10'})
        if url.endswith('/v5/market/kline'):
            step = {'5': 300, '15': 900, '60': 3600}[p['interval']] * 1000
            e = p['end'] // step * step; rows = []
            while e >= p['start'] and len(rows) < p['limit']:
                rows.append([str(e), '1', '2', '0.5', '1.5', '10', '15']); e -= step
            return Resp({'retCode': 0, 'result': {'list': rows}})
        if url.endswith('/funding/history'):
            return Resp({'retCode': 0, 'result': {'list': [
                {'fundingRateTimestamp': str(p['endTime'] - i * 8 * 3600000), 'fundingRate': '0.0001'} for i in range(5)]}})
        if url.endswith('/open-interest'):
            return Resp({'retCode': 0, 'result': {'list': [
                {'timestamp': str(p['endTime'] - i * 3600000), 'openInterest': '100'} for i in range(3)], 'nextPageCursor': ''}})
        if url.endswith('/account-ratio'):
            return Resp({'retCode': 0, 'result': {'list': [
                {'timestamp': str(p['endTime'] - i * 3600000), 'buyRatio': '0.6', 'sellRatio': '0.4'} for i in range(3)], 'nextPageCursor': ''}})
        raise AssertionError(url)


def _src(sess):
    return {'watchlist': ['BTCUSDT', 'XYZUSDT'], 'scan': ['ONLYBYUSDT'], 'mcap': ['PEPE', 'USDC', 'ETH'],
            'binance': {'BTCUSDT', 'ETHUSDT', '1000PEPEUSDT', 'USDCUSDT'}, 'bybit': {'BTCUSDT', 'ONLYBYUSDT', 'ETHUSDT'},
            'exclude': ('USDC',)}


def test_pick_coins_priority_and_variants():
    s = _src(None)
    c = H.pick_coins(s['watchlist'], s['scan'], s['mcap'], s['binance'], s['bybit'], 10, s['exclude'])
    assert c == ['BTCUSDT', 'ONLYBYUSDT', '1000PEPEUSDT', 'ETHUSDT'], c   # XYZ — ні на одній біржі, USDC — стейбл
    assert H.pick_coins(s['watchlist'], s['scan'], s['mcap'], s['binance'], s['bybit'], 2, s['exclude']) == ['BTCUSDT', 'ONLYBYUSDT']


def test_plan_jobs_sources():
    j = H.plan_jobs(['BTCUSDT', 'ONLYBYUSDT', '1000PEPEUSDT'], {'BTCUSDT', '1000PEPEUSDT'}, {'BTCUSDT', 'ONLYBYUSDT'},
                    {'1h': 10, '15m': 5, '5m': 0})
    kl = [(x['ex'], x['sym'], x['tf']) for x in j if x['kind'] == 'kl']
    assert ('binance', 'BTCUSDT', '1h') in kl and ('bybit', 'ONLYBYUSDT', '15m') in kl
    assert not any(t == '5m' for _e, _s, t in kl)                       # 0 днів — не беремо
    extra = {(x['kind'], x['sym']) for x in j if x['kind'] != 'kl'}
    assert ('fund', 'BTCUSDT') in extra and ('oi', 'ONLYBYUSDT') in extra
    assert not any(s == '1000PEPEUSDT' for _k, s in extra)              # немає на Bybit
    assert all(x['ex'] == 'bybit' for x in j if x['kind'] != 'kl')


def test_closed_only_drops_live_bar_and_dups():
    now = 100000.0; step = 3600000
    rows = [{'t': int(now * 1000) - step // 2}, {'t': int(now * 1000) - 2 * step}, {'t': int(now * 1000) - 2 * step}]
    out = H.closed_only(rows, '1h', now)
    assert [r['t'] for r in out] == [int(now * 1000) - 2 * step]


def test_engine_collects_resumes_and_packs():
    with tempfile.TemporaryDirectory() as d:
        sess = FakeSess()
        eng = H.HistCollector(base=d, sources=_src, session_factory=lambda: sess, rps={'binance': 500, 'bybit': 500}, pause=0)
        r = eng.start(10, {'1h': 3, '15m': 1, '5m': 1})
        assert r['ok'] and r['coins'] == 4, r
        for t in eng._threads: t.join(30)
        st = eng.state()
        assert st['done'] == st['total'] and not st['running'], st
        assert st['live']['binance']['req'] > 0 and st['bytes'] > 0
        p = os.path.join(d, 'binance', 'kl', 'BTCUSDT_1h.csv.gz')
        with gzip.open(p, 'rt') as fh:
            rows = list(csv.DictReader(fh))
        assert rows and set(rows[0]) == set(H.KL_COLS_BN) and len(rows) >= 70
        n0 = len(sess.calls)
        eng2 = H.HistCollector(base=d, sources=_src, session_factory=lambda: sess, rps={'binance': 500, 'bybit': 500}, pause=0)
        eng2.start(10, {'1h': 3, '15m': 1, '5m': 1})
        for t in eng2._threads: t.join(30)
        assert len(sess.calls) == n0 + 0, 'готові файли не перезавантажуються'
        assert eng2.pack_start(5)['ok']; eng2._pack_t.join(30)
        st = eng2.state()
        assert st['pack']['phase'] == 'done' and st['parts']
        z = zipfile.ZipFile(eng2.part_path(1))
        man = json.loads(z.read('manifest.json'))
        assert len(man['files']) == st['total'] and 'binance/kl/BTCUSDT_1h.csv.gz' in z.namelist()
        assert eng2.clear()['ok'] and not os.path.exists(p) and eng2.state()['total'] == 0


def test_blocked_exchange_pauses_not_errors():
    with tempfile.TemporaryDirectory() as d:
        H.MAX_PAUSES, old = 1, H.MAX_PAUSES
        try:
            eng = H.HistCollector(base=d, sources=_src, session_factory=lambda: FakeSess(block=True),
                                  rps={'binance': 500, 'bybit': 500}, pause=0)
            eng.start(10, {'1h': 2, '15m': 0, '5m': 0})
            for t in eng._threads: t.join(30)
            st = eng.state()
            assert st['ex']['bybit'].get('stopped') and '429' in st['ex']['bybit']['why']
            assert st['counts']['bybit']['err'] == 0 and st['counts']['binance']['done'] == st['counts']['binance']['total']
        finally:
            H.MAX_PAUSES = old


def test_collector_never_trades():
    src = open(os.path.join(R, 'detection', 'hist_collect.py'), encoding='utf-8').read()
    names = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
    for bad in ('on_signal', 'manual_open', 'ai_open', '_open_position', 'place_order', 'notify_category'):
        assert bad not in names, bad
    assert 'scan_queue' not in src.split('"""', 2)[2]


def test_routes_and_ui():
    fa = open(os.path.join(R, 'web', 'flask_app.py'), encoding='utf-8').read()
    for r in ('/api/hist/state', '/api/hist/start', '/api/hist/stop', '/api/hist/pack', '/api/hist/part/<int:n>'):
        assert f"'{r}'" in fa, r
    assert 'init_hist_collector()' in fa
    h = open(os.path.join(R, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert "'/api/hist/clear'" in fa
    for i in ('hist-clear', 'hist-box', 'hist-pulse', 'hist-viz', 'hist-start', 'hist-stop', 'hist-pack', 'function _histPaint', 'histPulse'):
        assert i in h, i
    for m in re.finditer(r'<script>(.*?)</script>', h, re.S):
        with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
            f.write(m.group(1))
        assert subprocess.run(['node', '--check', f.name], capture_output=True).returncode == 0
        os.unlink(f.name)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)


def test_part_size_selector_2912():
    """Чат не приймає 94 МБ → вибір розміру частин, дефолт 20 МБ."""
    h = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'id="hist-part-mb"' in h and '<option value="20" selected>' in h
    assert "getElementById('hist-part-mb')" in h
    f = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'flask_app.py'), encoding='utf-8').read()
    assert "pack_start(d.get('part_mb') or 20)" in f


if __name__ == '__main__':
    test_part_size_selector_2912()
    print('part size OK')
