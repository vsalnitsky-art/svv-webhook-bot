"""30.11: панель P&L реальної книги = факт Bybit (+звірка з ботом) ·
підтвердження розряду ШІ останнім VOB 15m (замість 1H) · заголовок paper-
таблиці без float (таблиця не стискається)."""
import ast
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _fn(src, name):
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return ast.get_source_segment(src, n)
    raise AssertionError(name)


def _eps():
    src = _rd('detection/trade_manager.py')
    ns = {'Dict': dict}
    exec(_fn(src, 'exchange_period_stats'), ns)
    return ns['exchange_period_stats']


def _rec(sym, side, t, pnl, ev=100.0, xv=101.0, of=0.05, cf=0.05, oid='x'):
    return {'symbol': sym, 'side': side, 'closed_pnl': pnl, 'updated_time': int(t * 1000),
            'cum_entry_value': ev, 'cum_exit_value': xv, 'open_fee': of, 'close_fee': cf,
            'order_id': oid, 'qty': 1, 'avg_exit_price': 1}


def test_partial_closes_group_into_one_trade_and_outside_counts():
    eps = _eps()
    bot = [{'symbol': 'BTCUSDT', 'side': 'LONG', 'opened_at': 1000, 'closed_at': 5000}]
    recs = [_rec('BTCUSDT', 'Sell', 2000, 3.0, oid='a'),      # TP-1
            _rec('BTCUSDT', 'Sell', 5010, 2.0, oid='b'),      # фінальне закриття
            _rec('ETHUSDT', 'Buy', 6000, -1.5, oid='c')]      # закрито поза ботом
    st = eps(recs, bot)
    assert st['records'] == 3 and st['total_closed'] == 2
    assert st['outside'] == 1 and st['matched_bot'] == 1
    assert st['total_pnl_usd'] == 3.5 and (st['wins'], st['losses']) == (1, 1)
    assert st['source'] == 'exchange' and abs(st['total_fees_usd'] - 0.3) < 1e-9


def test_tm_and_route_and_connector_wired():
    tm = _rd('detection/trade_manager.py')
    assert 'def exchange_stats_for_period(' in tm and 'get_closed_pnl_range' in tm
    con = _rd('core/bybit_connector.py')
    assert 'def get_closed_pnl_range(' in con and 'nextPageCursor' in con
    assert '7 * 86400' in con, 'вікно Bybit ≤ 7 діб'
    assert "/api/tm/exchange-stats" in _rd('web/flask_app.py')
    html = _rd('templates/smart_money.html')
    assert 'id="tm-stats-recon"' in html and 'function _tmReconHTML(' in html
    assert "st.source === 'exchange'" in html


def test_discharge_confirm_uses_last_vob_15m():
    src = _rd('detection/ai_signals.py')
    assert "DISCHARGE_TFS = ('1h', '15m', '5m', 'v15')" in src
    body = src[src.index('def _vob15_obs('):]
    body = body[:body.index('\n    def ', 10)]
    assert ".get('15m')" in body and ".get('1h')" not in body
    assert "if r.get('discharge_tf') == 'v1h'" in src, 'старий вибір нормалізується'
    assert "'v1h'" not in _rd('templates/smart_money.html')


def test_paper_header_has_no_floats():
    html = _rd('templates/smart_money.html')
    i = html.index('Open Paper Positions')
    head = html[html.rfind('<h3', 0, i):html.index('</h3>', i)]
    assert 'float:right' not in head and 'display:flex' in head


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
