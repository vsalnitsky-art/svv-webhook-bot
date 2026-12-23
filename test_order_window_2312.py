"""📈 23.12 Вікно «Заявка»: підпис об'єкта, кошти рахунку (paper — налаштування,
real — біржа), плече, маржа в % від доступних коштів, «SL на біржі»."""
import json
import os
import subprocess
import sys
import threading
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import test_autosl_chain  # noqa: E402,F401  (стаби pybit)
from detection import trade_manager as TMM  # noqa: E402
from detection import term_orders as TO  # noqa: E402


def src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_leverage_override_thread_local():
    assert TMM.lev_norm(None) is None and TMM.lev_norm('x') is None and TMM.lev_norm(0) is None
    assert TMM.lev_norm(7.4) == 7 and TMM.lev_norm(500) == TMM.LEV_MAX
    assert TMM.size_override_lev() is None
    with TMM.size_override(50, 15):
        assert TMM.size_override_margin() == 50.0 and TMM.size_override_lev() == 15
        seen = []
        t = threading.Thread(target=lambda: seen.append(TMM.size_override_lev())); t.start(); t.join()
        assert seen == [None]                       # інші потоки плеча не бачать
    assert TMM.size_override_lev() is None


def test_real_open_rejects_unaccepted_leverage():
    t = src('detection/trade_manager.py')
    assert "_lev_ov = size_override_lev()" in t and "біржа не прийняла плече" in t
    assert "position['leverage'] = size_override_lev()" in t
    assert "_st = dict(_st, paper_leverage=size_override_lev())" in t   # paper — те саме плече


class _Bybit:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def set_trading_stop(self, **k):
        self.calls.append(k); return self.ok


def _tm(ok=True):
    tm = TMM.TradeManager.__new__(TMM.TradeManager)
    tm._lock = threading.RLock()
    tm._positions = {'BTCUSDT': {'side': 'LONG', 'entry_price': 100.0, 'manual_sl': 95.0}}
    tm.bybit = _Bybit(ok)
    tm._persist_positions = lambda: None
    return tm


def test_exchange_sl_toggle_and_sync():
    tm = _tm()
    r = tm.set_exchange_sl('BTCUSDT', True)
    p = tm._positions['BTCUSDT']
    assert r['ok'] and p['exchange_sl_on'] and p['exchange_sl'] == 95.0
    assert tm.bybit.calls[-1] == {'symbol': 'BTCUSDT', 'stop_loss': 95.0}
    p['manual_sl'] = 0
    tm._exchange_sl_sync('BTCUSDT', p)
    assert tm.bybit.calls[-1]['stop_loss'] == 0 and p['exchange_sl'] is None
    p['manual_sl'] = 96.0; tm._exchange_sl_sync('BTCUSDT', p)
    assert tm.set_exchange_sl('BTCUSDT', False)['ok'] and tm.bybit.calls[-1]['stop_loss'] == 0
    bad = _tm(ok=False)
    assert not bad.set_exchange_sl('BTCUSDT', True)['ok']
    assert bad._positions['BTCUSDT']['exchange_sl_err']
    assert not tm.set_exchange_sl('ETHUSDT', True)['ok']
    t = src('detection/trade_manager.py')
    assert "and updated.get('exchange_sl_on')):" in t                  # кожна зміна SL → біржа


def test_account_view_paper_and_real():
    tm = types.SimpleNamespace(_settings={'paper_leverage': 20, 'leverage': 5}, _lock=threading.RLock(),
                               _shadow_positions={'A': {}}, _positions={'B': {}, 'C': {}})
    tm._paper_ledger_now = lambda: {'available': 900.0, 'equity': 1010.0, 'wallet': 1000.0,
                                    'margin_used': 100.0, 'deposit': 1000.0}
    seen = {}
    tm.wallet_info = lambda max_age=None: seen.update(age=max_age) or {
        'ok': True, 'available': 1.0, 'avail_margin': 420.0, 'equity': 700.0, 'im_used': 250.0}
    a = TO.account_view(tm, 'paper')
    assert a['available'] == 900.0 and a['margin_used'] == 100.0 and a['open_n'] == 1 and a['lev'] == 20
    r = TO.account_view(tm, 'real')
    assert r['available'] == 420.0 and r['margin_used'] == 250.0 and r['open_n'] == 2 and r['src'] == 'exchange'
    assert seen['age'] == TO.WALLET_PANEL_AGE                           # свіжий знімок біржі
    c = src('core/bybit_connector.py')
    assert "acc.get('totalAvailableBalance')" in c


def test_order_carries_leverage_and_exchange_sl():
    o = TO.norm_order({'symbol': 'btcusdt', 'kind': 'limit', 'side': 'LONG', 'book': 'real',
                       'price': 99, 'leverage': 12, 'sl_exchange': True})
    assert o['leverage'] == 12 and o['sl_exchange'] is True
    o2 = TO.norm_order({'symbol': 'btcusdt', 'kind': 'limit', 'side': 'LONG', 'book': 'paper',
                        'price': 99, 'sl_exchange': True})
    assert o2['sl_exchange'] is False                                   # paper біржі не має
    assert "leverage=o.get('leverage')" in src('detection/term_orders.py')
    u = src('web/user_trading.py')
    assert "leverage=d.get('leverage')" in u and "'/api/me/terminal/exchange-sl'" in u


def test_frontend_window():
    js = src('infosite/js/trade-panel.js')
    for k in ('data-tpin="labels"', 'posLabelsSet', 'data-tplevq', 'data-tpunit="pct"',
              'data-tpin="slEx"', 'accHTML()', 'leverage: levOf()', 'sl_exchange'):
        assert k in js, k
    assert 'posId: pos.tag ? null : pos.id' in src('infosite/js/chart-pro.js')
    run = ("global.window=global;window.VSV_HOOK={};require(%r);var V=window.VSV_TRADE;"
           "process.stdout.write(JSON.stringify([V.marginOf('pct','25',400),V.marginOf('usd','30',400),"
           "V.marginOf('pct','150',400),V.marginOf('pct','10',0),"
           "V.validate({book:'paper',margin_usd:500,leverage:5,kind:'market',side:'LONG'},100,400)]))") % os.path.join(ROOT, 'infosite/js/trade-panel.js')
    out = json.loads(subprocess.run(['node', '-e', run], capture_output=True, text=True).stdout)
    assert out[0] == 100 and out[1] == 30 and out[2] == 400 and out[3] is None and 'доступні' in out[4]


def test_texts_translated():
    js = ("global.window=global;require(%r);"
          "process.stdout.write(JSON.stringify(Object.keys(window.VSV_I18N_DICTIONARIES.de)))"
          % os.path.join(ROOT, 'infosite/js/i18n-ui.js'))
    keys = set(json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout))
    for k in ('Плече', 'SL на біржі', 'Доступно', 'У відкритих угодах', 'Показувати підпис на об’єкті',
              'Маржа більша за доступні кошти рахунку', 'Рахунок Bybit', 'Тестовий рахунок'):
        assert k in keys, k


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
