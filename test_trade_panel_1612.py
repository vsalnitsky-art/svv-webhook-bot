"""📈 16.12 Торгова панель графіка (як у TradingView): Ринок / Ліміт / Стоп,
маржа з панелі, лінії, часткове закриття, власник заявок."""
import json
import os
import subprocess
import sys
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from detection import term_orders as TO  # noqa: E402


def src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_order_check_like_exchange():
    assert TO.order_check('limit', 'LONG', 99, 100) == ''
    assert 'НИЖЧЕ' in TO.order_check('limit', 'LONG', 101, 100)
    assert TO.order_check('limit', 'SHORT', 101, 100) == ''
    assert 'ВИЩЕ' in TO.order_check('limit', 'SHORT', 99, 100)
    assert TO.order_check('stop', 'LONG', 101, 100) == ''
    assert TO.order_check('stop', 'SHORT', 99, 100) == ''
    assert TO.order_check('stop', 'SHORT', 101, 100)
    assert TO.order_check('market', 'LONG', 1, 1)            # ринок — не відкладена
    assert TO.order_check('limit', 'LONG', 99, None)          # без ціни — не приймаємо


def test_order_hit_and_levels():
    assert TO.order_hit('limit', 'LONG', 99, 98.5, 100)
    assert not TO.order_hit('limit', 'LONG', 99, 99.5, 100)
    assert TO.order_hit('limit', 'SHORT', 101, 100, 101.2)
    assert TO.order_hit('stop', 'LONG', 101, 100, 101)
    assert TO.order_hit('stop', 'SHORT', 99, 98, 100)
    assert TO.levels_check('LONG', 100, sl=99, tp=103) == ''
    assert TO.levels_check('LONG', 100, sl=101)
    assert TO.levels_check('SHORT', 100, tp=101)
    assert TO.close_pct(10, 5) == 50.0 and TO.close_pct(10, 10) == 100.0 and TO.close_pct(10, 0) is None


class _DB:
    def __init__(self):
        self.d = {}

    def get_setting(self, k, dflt=None):
        return self.d.get(k, dflt)

    def set_setting(self, k, v):
        self.d[k] = json.loads(json.dumps(v))


class _TM:
    def __init__(self, px):
        self.px = px
        self.logs = []
        import threading
        self._lock = threading.RLock()
        self._positions, self._shadow_positions = {}, {}

    def _get_current_price(self, s, cache_only=False):
        return self.px

    def log(self, s, ev, txt, side=None):
        self.logs.append((ev, txt))


def test_engine_place_fill_cancel_persist():
    db, tm = _DB(), _TM(100.0)
    calls = []
    import detection.user_tm as UT
    orig = UT.terminal_open
    UT.terminal_open = lambda *a, **k: calls.append((a, k)) or {'ok': True}
    try:
        eng = TO.TermOrders(db, resolve=lambda owner: (tm, None) if owner == 'u7' else (None, None))
        r = eng.place('u7', {'symbol': 'btcusdt', 'kind': 'limit', 'side': 'LONG', 'book': 'paper',
                             'price': 99, 'margin_usd': 50, 'sl': 97, 'tp': 104})
        assert r['ok'], r
        bad = eng.place('u7', {'symbol': 'BTCUSDT', 'kind': 'limit', 'side': 'LONG', 'book': 'paper', 'price': 101})
        assert not bad['ok'] and 'НИЖЧЕ' in bad['reason']
        assert db.d[TO.DB_KEY]['u7'][0]['symbol'] == 'BTCUSDT'          # персист
        assert eng.list('u8') == []                                      # чужий власник не бачить
        eng.tick()                                                       # база ціни
        assert not calls
        tm.px = 98.8
        assert eng.tick() == 1
        a, k = calls[0]
        assert a[1:4] == ('BTCUSDT', 'LONG', 'paper') and k['margin_usd'] == 50.0
        assert eng.list('u7') == [] and eng.events_for('u7')[0]['ok']
        r2 = eng.place('u7', {'symbol': 'BTCUSDT', 'kind': 'stop', 'side': 'LONG', 'book': 'real', 'price': 105})
        assert eng.cancel('u7', r2['order']['id'])['ok'] and eng.list('u7') == []
        eng2 = TO.TermOrders(db, resolve=None)                           # після рестарту
        assert eng2.list('u7') == []
    finally:
        UT.terminal_open = orig


def test_modify_rechecks():
    db, tm = _DB(), _TM(100.0)
    eng = TO.TermOrders(db, resolve=lambda o: (tm, None))
    o = eng.place('bot', {'symbol': 'ETHUSDT', 'kind': 'limit', 'side': 'SHORT', 'book': 'paper', 'price': 102})['order']
    assert eng.modify('bot', o['id'], price=103)['ok']
    assert not eng.modify('bot', o['id'], price=99)['ok']                # стала б одразу виконаною
    assert not eng.modify('bot', o['id'], sl=101)['ok']                  # SL з боку прибутку


def test_size_override_thread_local():
    from detection.trade_manager import size_override, size_override_margin
    assert size_override_margin() is None
    with size_override(25):
        assert size_override_margin() == 25.0
        with size_override(None):
            assert size_override_margin() is None
        assert size_override_margin() == 25.0
    assert size_override_margin() is None
    t = src('detection/trade_manager.py')
    assert "qty = _ov * float(size_override_lev() or max(1.0, float(s.get('leverage', 10) or 10))) / entry_price" in t   # real: маржа × плече
    assert "paper_sizing_mode='fixed', paper_margin_usd=_ov" in t                    # paper: як fixed
    u = src('detection/user_tm.py')
    assert 'with size_override(margin_usd, leverage):' in u


def test_owner_isolation_in_routes():
    t = src('web/user_trading.py')
    assert "return 'bot' if getattr(u, 'is_admin', False) else 'u%d' % int(u.id)" in t
    assert "t = user_tm.ensure(int(owner[1:]))" in t                     # ЛИШЕ свій TM користувача
    for r in ('/api/me/terminal/state', '/api/me/terminal/order', '/api/me/terminal/order/cancel',
              '/api/me/terminal/order/modify', '/api/me/terminal/levels', '/api/me/terminal/close'):
        assert "'%s'" % r in t, r
    assert t.count('_term_ctx(') >= 6                                    # права терміналу на кожному маршруті


def test_frontend_panel():
    js = src('infosite/js/trade-panel.js')
    for k in ('tickers.', 'data-tpq="SHORT"', 'data-tpq="LONG"', 'kindTab("limit"',
              '/api/me/terminal/order', '/api/me/terminal/levels', '/api/me/terminal/close',
              '/api/me/terminal/order/modify', 'data-dpart', 'data-dp="50"'):
        assert k in js, k
    assert 'kindTab("stop"' not in js      # 21.12: вкладку «Стоп» прибрано
    h = src('infosite/index.html')
    assert h.index('js/trade-panel.js') > h.index('js/chart-pro.js')
    run = ("global.window=global;window.VSV_HOOK={};require(%r);var v=window.VSV_TRADE.validate;"
           "process.stdout.write(JSON.stringify(["
           "v({book:'paper',margin_usd:10,kind:'limit',side:'LONG',price:101},100),"
           "v({book:'paper',margin_usd:10,kind:'limit',side:'LONG',price:99,sl:98,tp:103},100),"
           "v({book:'paper',margin_usd:10,kind:'market',side:'SHORT',sl:99},100),"
           "v({book:'paper',kind:'market',side:'SHORT'},100)]))") % os.path.join(ROOT, 'infosite/js/trade-panel.js')
    out = json.loads(subprocess.run(['node', '-e', run], capture_output=True, text=True).stdout)
    assert 'нижче' in out[0] and out[1] == '' and 'збитку' in out[2] and 'маржу' in out[3]


def test_texts_translated():
    js = ("global.window=global;require(%r);"
          "process.stdout.write(JSON.stringify(Object.keys(window.VSV_I18N_DICTIONARIES.en)))"
          % os.path.join(ROOT, 'infosite/js/i18n-ui.js'))
    keys = set(json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout))
    for k in ('Заявка', 'Ринок', 'Ліміт', 'Маржа USD', 'Часткове закриття', 'Ринкову заявку виконано',
              'Лімітна заявка на купівлю має бути нижче поточної ціни', 'Закрити позицію'):
        assert k in keys, k


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
