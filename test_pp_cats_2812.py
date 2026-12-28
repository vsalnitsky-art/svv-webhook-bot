"""🏷 28.12: фільтр P&L за видами угод (інфосайт)."""
import importlib.util, os, re, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)


def _ip():
    spec = importlib.util.spec_from_file_location('ip_cats', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_category_is_the_icon_rule():
    ip = _ip()
    assert ip.trade_cat('qm → QMT') == 'qm'
    assert ip.trade_cat('ai') == 'ai'
    assert ip.trade_cat('manual → MMM') == 'MMM'        # двигун-картинка перекриває
    assert ip.trade_cat('vob_alert → Q4') == 'vob_alert'
    assert ip.trade_cat('manual_ui_overflow') == 'manual'
    assert ip.trade_cat('') == 'other'
    assert ip.trade_cat('fund → FND · x') == 'fund'
    assert ip.xcat_norm('ai, qm,,') == {'ai', 'qm'}


def test_cats_list_and_keep():
    ip = _ip()
    closed = [{'opened_by': 'ai'}, {'opened_by': 'ai'}, {'opened_by': 'qm → QMT'}]
    pos = [{'opened_by': 'fund → FND'}]
    cats = ip.trade_cats(closed, pos)
    assert [c['key'] for c in cats] == ['ai', 'qm', 'fund']
    assert cats[0]['n'] == 2 and cats[2]['open'] == 1 and cats[2]['n'] == 0
    keep = ip.cat_keep({'ai'})
    assert [c['opened_by'] for c in closed if keep(c)] == ['qm → QMT']


def test_stats_keep_and_wiring():
    src = open(os.path.join(ROOT, 'detection', 'trade_manager.py')).read()
    assert 'def stats_for_period(self, t_from=None, t_to=None, shadow: bool = False, keep=None)' in src
    assert 'all_src, all_parts = src, parts' in src
    w = open(os.path.join(ROOT, 'web', 'info_portal.py')).read()
    assert "xcat_norm(a.get('xcat'))" in w and "d['cats'] = trade_cats(" in w
    assert 'shadow=True, keep=_keep' in w and 'shadow=False, keep=_keep' in w
    j = open(os.path.join(ROOT, 'infosite', 'js', 'app.js')).read()
    assert 'function ppCatsPaint' in j and '"xcat="' in j and 'data-ppcat' in j
    h = open(os.path.join(ROOT, 'infosite', 'index.html')).read()
    assert h.index('id="pp-period"') < h.index('id="pp-cats"') < h.index('id="pp-open-slot"')


def test_full_history_and_open_unfiltered_2812b():
    """Друга правка 28.12: види угод і закриті — з ПОВНОЇ історії (не з
    останніх 50 знімка стану), відкриті угоди фільтр не чіпає."""
    src = open(os.path.join(ROOT, 'web', 'info_portal.py'), encoding='utf-8').read()
    assert 'tm.closed_all(shadow=' in src
    assert "d['positions'] = [p for p in (d.get('positions') or []) if _keep(p)]" not in src
    tms = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert 'def closed_all(self, shadow' in tms



def test_cats_not_saved_all_on_at_start_2812c():
    """28.12: види угод на старті — усі увімкнені, вибір не зберігається."""
    js = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert 'localStorage.setItem(PP_XCAT_KEY' not in js
    assert 'var PP_XCAT = {};' in js
    assert 'localStorage.removeItem("vsv_pp_xcat")' in js

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
