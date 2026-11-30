"""01.12: переклад без «застиглої» мови · ⭐ іконка VSV SIGNALS → WATCHLIST ·
✏️ малюнки графіка на сервері (окремо для користувача, лише монети WATCHLIST) ·
🎨 колір об'єкта · ✛ пунктирні напрямні · зняття виділення."""
import importlib.util, os, re

ROOT = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
TOOLS = open(os.path.join(ROOT, 'infosite/js/chart-tools.js'), encoding='utf-8').read()
PORTAL = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
AUTH = open(os.path.join(ROOT, 'web/auth.py'), encoding='utf-8').read()


def _ud():
    spec = importlib.util.spec_from_file_location('ud', os.path.join(ROOT, 'web/user_drawings.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_rec_text_is_not_pretranslated():
    # готовий переклад у DOM ставав «джерелом» → після зміни мови лишалась стара мова
    m = re.search(r'function recT\(s\) \{([^}]*)\}', APP)
    assert m and m.group(1).strip() == 'return s;'


def test_coin_icon_adds_to_watchlist():
    assert 'data-wladd=' in APP and 'function recAddToWl' in APP
    body = APP[APP.index('function recAddToWl'):APP.index('function recAddToWl') + 900]
    assert 'saveMine({ add: sym })' in body
    # подвійний клік по іконці не відкриває графік
    assert 'closest("[data-wladd]")) return' in APP


def test_norm_drops_garbage_and_keeps_color():
    ud = _ud()
    items = [
        {'id': 'a1', 'type': 'trend', 't1': 1, 'p1': 2, 't2': 3, 'p2': 4, 'color': '#FF1744', 'x1': 5},
        {'id': 'a1', 'type': 'trend', 't1': 1, 'p1': 2, 't2': 3, 'p2': 4},      # дубль id
        {'id': 'bad id!', 'type': 'trend', 't1': 1, 'p1': 2, 't2': 3, 'p2': 4},
        {'id': 'b', 'type': 'script', 't1': 1, 'p1': 2},
        {'id': 'c', 'type': 'hline', 't1': 1, 'p1': float('nan')},
        {'id': 'd', 'type': 'hline', 't1': 1, 'p1': 5, 'color': 'red;x'},
        {'id': 'e', 'type': 'pencil', 'points': [{'l': i, 'p': i} for i in range(2000)]},
    ]
    out = ud.norm_items(items, 'BTCUSDT')
    assert [d['id'] for d in out] == ['a1', 'd', 'e']
    assert out[0]['color'] == '#ff1744' and 'x1' not in out[0]
    assert 'color' not in out[1]
    assert len(out[2]['points']) == ud.MAX_POINTS
    assert all(d['symbol'] == 'BTCUSDT' for d in out)


def test_only_watchlist_coins_and_prune(monkeypatch=None):
    ud = _ud()
    mem = {}
    ud.load = lambda uid: dict(mem.get(uid, {}))
    ud.save = lambda uid, st: mem.__setitem__(uid, dict(st)) or True
    item = [{'id': 'z', 'type': 'hline', 't1': 1, 'p1': 2}]
    ok, err, _ = ud.set_coin(7, 'ETHUSDT', item, ['BTCUSDT'])
    assert not ok and 'WATCHLIST' in err and 7 not in mem
    assert ud.set_coin(7, 'BTCUSDT', item, ['BTCUSDT', 'ETHUSDT'])[0]
    assert ud.set_coin(7, 'ETHUSDT', item, ['BTCUSDT', 'ETHUSDT'])[0]
    assert ud.set_coin(8, 'BTCUSDT', item, ['BTCUSDT'])[0]
    ud.sync_watchlist(7, ['ETHUSDT'])            # BTC прибрано з WATCHLIST
    assert list(mem[7]) == ['ETHUSDT']
    assert list(mem[8]) == ['BTCUSDT']           # інший користувач не зачеплений
    assert ud.set_coin(7, 'ETHUSDT', [], ['ETHUSDT'])[0] and mem[7] == {}


def test_routes_and_purge_wiring():
    assert "@app.route('/api/me/drawings'" in PORTAL
    i = PORTAL.index("def api_me_drawings")
    body = PORTAL[i:i + 1200]
    assert "sec_terminal" in body and 'u.id' in body
    i = PORTAL.index('def api_me_watchlist')
    assert 'user_drawings.sync_watchlist(u.id' in PORTAL[i:i + 2500]
    assert 'user_drawings.purge(uid)' in AUTH
    # малюнки НЕ в prefs (там JSON обрізається до 20 000 символів)
    assert "prefs['draw']" not in PORTAL and 'user_draw_v1_' in open(os.path.join(ROOT, 'web/user_drawings.py')).read()


def test_tools_deselect_guides_and_colors():
    assert 'syncWl:syncWl' in TOOLS and 'drawSave' in TOOLS and 'drawLoad' in TOOLS
    assert 'select(null);' in TOOLS and 'closest(".drawing")' in TOOLS
    assert 'tv-guides' in TOOLS and 'stroke-dasharray' not in TOOLS.split('function guideMove')[1][:50]
    assert 'g-ln' in TOOLS and 'measuring' in TOOLS
    assert '--dc:' in TOOLS and 'function setColor' in TOOLS
    css = open(os.path.join(ROOT, 'infosite/css/style.css'), encoding='utf-8').read()
    assert '.tv-guides .g-ln' in css and 'stroke-dasharray:5 4' in css
    assert '.drawing.colored .draw-line' in css and '.draw-colors' in css


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); n += 1
    print('OK', n)
