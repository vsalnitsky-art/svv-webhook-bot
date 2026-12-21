"""📈 21.12 Фондові активи в кабінеті (графіки + тестові угоди) і 🧪 тумблер
«закриття тестової угоди → Telegram» (окремо для кожного користувача)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from detection import stock_market as SM  # noqa: E402


def _load(name, rel):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _ip():
    return _load('info_portal_t2112', 'web/info_portal.py')


def src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _chart_js():
    ts = [1797604200, 1797607800, 1797611400, 1797615000, 1797627600]
    return {'chart': {'result': [{
        'meta': {'regularMarketPrice': 101.0, 'chartPreviousClose': 100.0, 'shortName': 'Test Inc',
                 'currentTradingPeriod': {'regular': {'start': 1797604200, 'end': 1797627600}}},
        'timestamp': ts,
        'indicators': {'quote': [{'open': [100, 101, None, 102, 101],
                                  'high': [101.5, 102, None, 103, 101],
                                  'low': [99.5, 100.5, None, 101, 101],
                                  'close': [101, 101.5, None, 102.5, 101],
                                  'volume': [1000, 2000, None, 1500, 0]}]}}]}}


def test_symbols_never_become_crypto():
    assert SM.stock_norm('aapl') == 'AAPL.US'
    assert SM.stock_norm('BRK-B') == 'BRK.B.US' and SM.yahoo_ticker('BRK.B.US') == 'BRK-B'
    assert SM.stock_norm('toolongname') == '' and SM.stock_norm('1INCH') == ''
    assert SM.is_stock('AAPL.US') and not SM.is_stock('BTCUSDT')
    norm_symbol, valid_symbol = _ip().norm_symbol, _ip().valid_symbol
    assert norm_symbol('AAPL.US') == 'AAPL.US'          # USDT НЕ дописується
    assert not valid_symbol('AAPL.US')                  # на біржу крипти не піде


def test_parse_chart_same_format_as_crypto():
    bars, meta = SM.parse_chart(_chart_js())
    assert len(bars) == 3                              # пуста свічка і «тік закриття» — геть
    b = bars[0]
    assert set(b) >= {'t', 'o', 'h', 'l', 'p', 'v', 'q', 'b', 's'}
    assert b['t'] == 1797604200 * 1000 and b['p'] == 101 and b['q'] == 1000
    g = SM.group_hours(bars, 4)
    assert g[0]['h'] == max(x['h'] for x in bars if x['t'] // 14400000 == g[0]['t'] // 14400000)
    assert SM.session_state(meta, 1797610000)['state'] == 'open'
    assert SM.session_state(meta, 1797630000)['state'] == 'closed'


def test_market_data_routes_stocks_to_yahoo_module():
    from detection import market_data as md
    calls = []
    orig = SM.fetch_klines
    SM.fetch_klines = lambda sym, limit=0, interval='': calls.append((sym, interval)) or [{'t': 1}]
    try:
        m = md.MarketData.__new__(md.MarketData)
        m._sources = {}
        m._fetch_bybit = lambda *a, **k: (_ for _ in ()).throw(AssertionError('bybit!'))
        assert m.fetch_klines('AAPL.US', limit=10, interval='1h') == [{'t': 1}]
        assert calls == [('AAPL.US', '1h')]
    finally:
        SM.fetch_klines = orig


def test_watchlist_has_separate_stock_list():
    ip = _ip()
    ui = ip.user_info({}, [])
    assert ui['swl'][:3] == ['NVDA.US', 'AAPL.US', 'MSFT.US'] and len(ui['swl']) == 10
    assert ui['wl'] == ['BTCUSDT', 'ETHUSDT']
    out, err = ip.apply_change(ui, {'add': 'pltr', 'market': 'stock'}, [])
    assert not err and out['swl'][-1] == 'PLTR.US' and out['sel'] == 'PLTR.US'
    assert out['wl'] == ['BTCUSDT', 'ETHUSDT']          # крипто-список не чіпали
    out, _ = ip.apply_change(out, {'remove': 'PLTR.US'}, [])
    assert 'PLTR.US' not in out['swl']
    out, _ = ip.apply_change(out, {'sel': 'NVDA.US'}, [])
    assert out['sel'] == 'NVDA.US'
    full = dict(out, swl=['A%d.US' % i for i in range(1)] + [t + '.US' for t in 'ABCDEFGHIJKLMNOPQRS'])
    _o, err = ip.apply_change(dict(out, swl=ip.swl_norm([chr(65 + i) * 2 + '.US' for i in range(20)])),
                              {'add': 'ZZZ', 'market': 'stock'}, [])
    assert err and 'максимум' in err


def test_stock_trades_paper_only_and_market_hours():
    from detection import trade_manager as T
    assert 'реальної біржі немає' in T.stock_guard('AAPL.US', 'real')
    orig = SM.quote
    try:
        SM.quote = lambda s: {'price': 100, 'state': 'closed'}
        assert 'закрита' in T.stock_guard('AAPL.US', 'paper')
        SM.quote = lambda s: {'price': 100, 'state': 'open'}
        assert T.stock_guard('AAPL.US', 'paper') == ''
    finally:
        SM.quote = orig
    assert T.stock_guard('BTCUSDT', 'real') == ''
    s = src('detection/trade_manager.py')
    assert 'stock_guard(symbol' in s and 'stock_guard(S, bk)' in s
    assert 'return STOCK_LOT' in s and "_sm.last_price(symbol)" in s


def test_drawings_and_frontend():
    UD = _load('user_drawings_t2112', 'web/user_drawings.py')
    assert UD.norm_symbol('AAPL.US') == 'AAPL.US' and UD.norm_symbol('BRK.B.US') == 'BRK.B.US'
    a = src('infosite/js/app.js')
    assert 'function isStock(' in a and 'WL_MKT' in a and 'market: "stock"' in a
    assert 'c && !isStock(c.symbol) ? c.symbol : null' in a       # акцій у потоці Bybit немає
    h = src('infosite/index.html')
    assert 'id="iw-mkt"' in h and 'data-mkt="stock"' in h
    node = subprocess.run(['node', '-e', "new Function(require('fs').readFileSync('infosite/js/app.js','utf8'))"],
                          cwd=ROOT, capture_output=True, text=True)
    assert node.returncode == 0, node.stderr


def test_weekends_and_pc_clock():
    from datetime import datetime, timezone
    sat = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp()      # субота
    meta = {'currentTradingPeriod': {'regular': {
        'start': datetime(2026, 12, 18, 14, 30, tzinfo=timezone.utc).timestamp(),
        'end': datetime(2026, 12, 18, 21, 0, tzinfo=timezone.utc).timestamp()}}}
    r = SM.session_state(meta, sat)
    assert r['state'] == 'closed' and r['weekend']
    assert datetime.fromtimestamp(r['next_open'], timezone.utc) == datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc)
    a = src('infosite/js/app.js')
    i = a.index('function nyWeekday('); j = a.index('setInterval(function () {', i)
    js = a[i:j] + '''
      var day = Date.UTC(2026,11,21,14,30)/1000, end = Date.UTC(2026,11,21,21,0)/1000;
      var real = Date.now; Date.now = function(){ return Date.UTC(2026,11,21,15,0); };
      var o = stkState({open_at: day, close_at: end});
      Date.now = function(){ return Date.UTC(2026,11,19,15,0); };
      var w = stkState({open_at: day - 3*86400, close_at: end - 3*86400, next_open: day});
      console.log(JSON.stringify([o.open, w.open, w.weekend, Math.round(w.until/3600)]));'''
    out = subprocess.run(['node', '-e', js], capture_output=True, text=True)
    assert out.stdout.strip() == '[true,false,true,48]', out.stdout + out.stderr


def test_paper_close_telegram_toggle_per_user():
    from detection.user_tm import paper_close_tg_of
    assert paper_close_tg_of(None) is True and paper_close_tg_of('{}') is True
    assert paper_close_tg_of('{"notify_paper_close": false}') is False
    assert paper_close_tg_of({'notify_paper_close': True}) is True
    t = src('detection/trade_manager.py')
    assert 'if self._paper_close_tg_on():' in t
    assert "'notify_paper_close'" in src('web/auth.py')
    render_cabinet = _load('admin_pages_t2112', 'web/admin_pages.py').render_cabinet
    html = render_cabinet({'email': 'u@x', 'trade': True, 'ntf_paper': False}, '/info/')
    assert 'id="npc"' in html and 'savepc()' in html
    assert 'id="npc" checked' not in html
    assert 'id="npc" checked' in render_cabinet({'email': 'u@x', 'trade': True}, '/info/')


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
