"""16.12 (друга правка): QM лише за трендом VSV-Trend · «Дані зон» лише текст ·
POC разовий · карта QM з таблиці угод — спершу свіжа з сервера."""
import os
import sys
import importlib.util

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location('qm16b', os.path.join(ROOT, 'detection', 'quasimodo.py'))
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
IP = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()


def test_trend_block_rule():
    s = qm.settings_norm({})
    assert s['counter_trend'] is False
    assert qm.trend_block('LONG', 'LONG', s) == (False, '')
    assert qm.trend_block('LONG', 'SHORT', s)[0] is True
    assert qm.trend_block('SHORT', 'FLAT', s)[0] is True       # без напрямку — теж ні
    assert qm.trend_block('SHORT', None, s)[0] is True
    on = qm.settings_norm({'counter_trend': True})
    assert qm.trend_block('LONG', 'SHORT', on) == (False, '')


def test_trade_gate_blocks_against_trend():
    s = qm.settings_norm({})
    d = {'side': 'LONG', 'trend': 'against', 'trend_dir': 'SHORT', 'rr1': 3}
    ok, why = qm.trade_gate(d, dict(s, rr_basis='none'))
    assert not ok and 'тренд' in why
    ok, _ = qm.trade_gate(dict(d, trend='with', trend_dir='LONG'), dict(s, rr_basis='none'))
    assert ok
    ok, _ = qm.trade_gate({'side': 'LONG', 'rr1': 3}, dict(s, rr_basis='none'))   # без поля тренду — як раніше
    assert ok


def test_engine_waits_for_trend_and_keeps_pattern():
    import test_qm_retest_1312 as rt
    papers = []
    eng = rt._engine(papers, trend='LONG')                     # тренд проти SHORT
    eng.update_settings({'counter_trend': False})
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': rt._d(stage='retest')}}
    eng._vob_obs15 = lambda S, p: rt._obs('Bear', 1)
    eng._vob_obs = lambda S, p: (rt._obs('Bear', 1), 104.0)
    assert eng.entry_scan(20_000) == 0 and not papers
    assert eng._v5['XUSDT|SHORT|100']['state'] == 'trend'
    assert 'XUSDT' in eng._track                               # патерн не знято
    assert eng.state()['rows'][0]['trend_block'] is True
    eng._trend_fn = lambda: 'SHORT'                            # тренд розвернувся за угодою
    assert eng.entry_scan(20_300) == 1 and len(papers) == 1


def test_site_hides_trend_blocked():
    assert "'trend_block'" in IP and "('late', 'dead', 'trend') or r.get('trend_block')" in IP


def test_poc_ephemeral_and_off_by_default():
    assert '"show_poc"]' in APP and 'show_poc: false, show_struct: true, cleanBoot' in APP
    assert 'if (typeof d.show_poc === "boolean")' not in APP


def test_qm_map_server_first():
    i = APP.index('function qmOpenCached(')
    body = APP[i:i + 400]
    assert 'qmOpenServer(sym, side, true)' in body and 'qmOpenLocal' in body
    assert 'function qmPickMap(maps, side, strict)' in APP
    assert 'x.src === "trade" && x.open' in APP


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1; print('OK', k)
    print(n, 'tests OK')
