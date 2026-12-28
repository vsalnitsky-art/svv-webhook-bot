"""28.12: угоди ШІ розділено за Пружиною (WL / скан) у фільтрі видів P&L;
заголовок P&L без горизонтальної прокрутки."""
import os, sys, importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _ip():
    spec = importlib.util.spec_from_file_location('ip_ai_src', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_ai_trades_split_by_spring():
    ip = _ip()
    wl = {'BTCUSDT'}
    assert ip.trade_cat_of({'opened_by': 'ai', 'ai_src': 'scan', 'symbol': 'BTCUSDT'}, wl) == 'ai_scan'
    assert ip.trade_cat_of({'opened_by': 'ai', 'symbol': 'BTCUSDT'}, wl) == 'ai_wl'     # старі — за WATCHLIST
    assert ip.trade_cat_of({'opened_by': 'ai', 'symbol': 'XYZUSDT'}, wl) == 'ai_scan'
    assert ip.trade_cat_of({'opened_by': 'ai', 'symbol': 'XYZUSDT'}, None) == 'ai'
    assert ip.trade_cat_of({'opened_by': 'qm', 'symbol': 'BTCUSDT'}, wl) == 'qm'
    cats = ip.trade_cats([{'opened_by': 'ai', 'ai_src': 'wl'}, {'opened_by': 'ai', 'ai_src': 'scan'},
                          {'opened_by': 'ai', 'ai_src': 'scan'}], (), (), wl)
    d = {c['key']: c for c in cats}
    assert d['ai_scan']['n'] == 2 and d['ai_wl']['n'] == 1
    assert 'скан' in d['ai_scan']['label'] and 'WATCHLIST' in d['ai_wl']['label']
    keep = ip.cat_keep({'ai_scan'}, wl)
    assert keep({'opened_by': 'ai', 'ai_src': 'wl'}) and not keep({'opened_by': 'ai', 'ai_src': 'scan'})
    assert 'ai_src' in ip._PAPER_POS_KEYS and 'ai_src' in ip._PAPER_CLOSED_KEYS


def test_src_recorded_on_trade():
    tm = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert "pos['ai_src'] = entry.get('src')" in tm
    assert tm.count("'ai_src': pos.get('ai_src')") == 4
    ai = open(os.path.join(ROOT, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert "'src': ('scan' if (src or (ep or {}).get('src')) == 'scan' else 'wl')" in ai


def test_ui_tags_and_no_scroll():
    js = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert 'function ppAiSrcTag(' in js and 'ppAiSrcTag(p.ai_src)' in js
    assert 'c.key === "ai_wl" || c.key === "ai_scan"' in js
    css = open(os.path.join(ROOT, 'infosite', 'css', 'style.css'), encoding='utf-8').read()
    assert '#pp-card .pp-head{flex-wrap:wrap;overflow:visible' in css


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
