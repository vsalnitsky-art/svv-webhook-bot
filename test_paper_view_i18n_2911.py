"""29.11: таблиці угод без тиску теми · W/L/БЗ з одного числа · кольори
VSV·СИНХРОН = відсотки · мова інфосайту → профіль (мова повідомлень бота)."""
import importlib.util
import os
import re
import sys
import types

ROOT = os.path.dirname(os.path.abspath(__file__))


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _tm_closed_stats():
    src = _rd('detection/trade_manager.py')
    start = src.index('def _trade_usd(')
    end = src.index('def paper_margin_pct_of(')
    ns = {'Dict': dict}
    exec(src[start:end], ns)
    return ns


def test_theme_does_not_touch_trade_tables_and_inputs():
    css = _rd('static/css/vsv-theme.css').replace(' ', '')
    assert 'table:not(.tm-table):not(.poc-tbl)' in css
    assert 'th:not(:is(.tm-table,.poc-tbl)th)' in css
    assert 'td:not(:is(.tm-table,.poc-tbl)td)' in css
    assert ':not(tableinput)' in css and 'select:not(tableselect)' in css
    js = _rd('static/js/vsv-theme.js')
    assert "closest('.tm-table,.poc-tbl')" in js


def test_closed_stats_wl_from_net_and_breakeven():
    if '_has_usd' not in _rd('detection/trade_manager.py'):
        raise AssertionError('_has_usd missing')
    ns = _tm_closed_stats()
    st = ns['closed_stats']([
        {'pnl_pct': 0.02, 'pnl_usd': -0.05},   # рух +, нетто − → L
        {'pnl_pct': 0.0, 'pnl_usd': 0.0},      # БЗ
        {'pnl_pct': 1.0, 'pnl_usd': 2.0},      # W
        {'pnl_pct': -0.5},                     # без $ → рух → L
    ])
    assert (st['wins'], st['losses'], st['breakeven']) == (1, 2, 1)
    assert st['wins'] + st['losses'] + st['breakeven'] == st['total_closed']


def test_mm4_chip_colour_equals_percent():
    js = _rd('infosite/js/app.js')
    assert 'var split = 100 - pct;' in js
    css = _rd('infosite/css/style.css').replace(' ', '')
    assert '#252a32var(--split)' in css or 'var(--split)' in css


def test_i18n_site_language_reaches_profile():
    js = _rd('infosite/js/i18n.js')
    assert 'function syncProfile(' in js and 'PENDING_KEY' in js
    # токен береться й з адреси після входу (i18n.js стартує раніше app.js)
    assert 'it=' in js and 'function authToken(' in js
    # порожній профіль → мову сайту в профіль, а не дефолт на сайт
    assert 'd.set !== false' in js
    assert 'syncProfile: function' in js
    app = _rd('infosite/js/app.js')
    assert 'VSV_I18N.syncProfile()' in app
    py = _rd('web/info_portal.py')
    assert "'set': explicit" in py


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
