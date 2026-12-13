"""13.12: 🧭 банери на ВІДКРИТТІ угоди → статистика (за / проти, групи банерів)."""
import importlib.util, json, os, re, shutil, subprocess, types
ROOT = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location('bs', os.path.join(ROOT, 'detection', 'banner_stats.py'))
BS = importlib.util.module_from_spec(_s); _s.loader.exec_module(BS)


def _t(side, pct, ban, usd=None):
    t = {'side': side, 'pnl_pct': pct, 'banners_open': ban, 'symbol': 'X'}
    if usd is not None:
        t['pnl_usd'] = usd
    return t


def test_align():
    assert BS.align('LONG', 'LONG') == 'with' and BS.align('SHORT', 'LONG') == 'against'
    assert BS.align('LONG', 'FLAT') == 'flat' and BS.align('LONG', 'OFF') == 'off'
    assert BS.align('LONG', None) == 'unknown' and BS.align('LONG', 'xx') == 'unknown'


def test_per_banner_and_edge():
    tr = []
    for _ in range(6):
        tr.append(_t('LONG', 2.0, {'dec': 'LONG', 'rdy': 'SHORT'}))     # dec за, rdy проти → плюс
        tr.append(_t('SHORT', -1.0, {'dec': 'LONG', 'rdy': 'SHORT'}))   # dec проти, rdy за → мінус
    st = BS.stats(tr)
    d = st['per']['dec']
    assert d['groups']['with']['avg'] == 2.0 and d['groups']['against']['avg'] == -1.0
    assert d['edge'] == 3.0 and st['per']['rdy']['edge'] == -3.0
    assert st['n'] == 12 and st['all']['win_pct'] == 50.0


def test_groups_and_agree():
    tr = [_t('LONG', 3.0, {'dec': 'LONG', 'new': 'LONG', 'rdy': 'FLAT'}) for _ in range(5)]
    tr += [_t('LONG', -2.0, {'ctr': 'LONG', 'dec': 'SHORT'}) for _ in range(5)]
    st = BS.stats(tr)
    best = st['best'][0]
    assert set(best['keys']) == {'dec', 'new'} and best['avg'] == 3.0 and best['n'] == 5
    assert st['agree']['all_with']['n'] == 5 and st['agree']['mixed']['n'] == 5
    assert st['worst'][0]['keys'] == ['ctr'] and st['worst'][0]['avg'] == -2.0


def test_usd_decides_win_and_trades_without_snapshot_ignored():
    tr = [_t('LONG', 0.5, {'dec': 'LONG'}, usd=-1.0), {'side': 'LONG', 'pnl_pct': 1}]
    st = BS.stats(tr)
    assert st['n'] == 1 and st['all']['win'] == 0       # нетто $ у мінусі → не плюс
    rows = BS.export_rows(tr)
    assert rows[0]['dec'] == 'LONG' and rows[0]['dec_al'] == 'with' and rows[0]['with_n'] == 1


def test_tm_marks_every_open_and_keeps_it_on_close():
    src = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert src.count('self._banners_open_mark(symbol,') == 2           # real + paper
    assert src.count("'banners_open': pos.get('banners_open')") == 4    # 3 закриті записи + архів
    ff = open(os.path.join(ROOT, 'detection', 'fuel_filter.py'), encoding='utf-8').read()
    assert 'def banners_now' in ff
    fa = open(os.path.join(ROOT, 'web', 'flask_app.py'), encoding='utf-8').read()
    assert "/api/tm/banner-stats" in fa and "/api/tm/banner-export" in fa


def test_mark_reads_ff_and_forecast():
    import sys
    sb = types.ModuleType('detection.spring_banner')
    sb.lean_for = lambda k: {'all': 'LONG', 'scan': 'FLAT', 'wl': None}[k]
    sys.modules['detection.spring_banner'] = sb
    from detection import trade_manager as TM
    from detection import fuel_filter as FF
    old = FF.get_fuel_filter
    FF.get_fuel_filter = lambda: types.SimpleNamespace(banners_now=lambda: {'dec': 'SHORT', 'rdy': 'OFF'})
    try:
        pos = {}
        TM.TradeManager._banners_open_mark(None, 'BTCUSDT', pos)
        b = pos['banners_open']
        assert b['dec'] == 'SHORT' and b['rdy'] == 'OFF' and b['smc'] == 'LONG' and b['smc_scan'] == 'FLAT'
        TM.TradeManager._banners_open_mark(None, 'BTCUSDT', {'banners_open': {'x': 1}})   # не перезаписує
    finally:
        FF.get_fuel_filter = old
        sys.modules.pop('detection.spring_banner', None)


def test_panel_renders_js():
    node = shutil.which('node')
    if not node:
        return
    h = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    a = h.index('let _bnstAt = 0;'); z = h.index('async function bnstLoad')
    st = BS.stats([_t('LONG', 2.0, {'dec': 'LONG', 'new': 'LONG'}) for _ in range(6)])
    st['total_closed'] = 9
    js = ("var el={innerHTML:''},sm={textContent:''};var document={getElementById:function(i){return i==='bnst-sum'?sm:el}};"
          + h[a:z] + 'bnstRender(' + json.dumps(st) + ');console.log(JSON.stringify([el.innerHTML,sm.textContent]));')
    out = json.loads(subprocess.run([node, '-e', js], capture_output=True, text=True, check=True).stdout)
    assert 'VSV-Decision' in out[0] and '+2.00%' in out[0] and 'Найкращі групи' in out[0]
    assert 'угод зі знімком 6 з 9' in out[1]
    assert "id=\"bnst-body\"" in h and "'bnst'" in h and '/api/tm/banner-export' in h


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('✓', n)
