"""💱 21.12 Forex і метали в кабінеті (графіки + тестові угоди; акції прибрано) і 🧪 тумблер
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
    assert SM.stock_norm('eurusd') == 'EURUSD.FX' and SM.stock_norm('EUR/USD') == 'EURUSD.FX'
    assert SM.stock_norm('OANDA:XAUUSD') == 'XAUUSD.FX' and SM.stock_norm('gold') == 'XAUUSD.FX'
    assert SM.stock_norm('silver') == 'XAGUSD.FX'
    assert SM.yahoo_ticker('EURUSD.FX') == 'EURUSD=X'
    assert SM.yahoo_ticker('XAUUSD.FX') == 'GC=F' and SM.yahoo_ticker('XAGUSD.FX') == 'SI=F'
    assert SM.stock_norm('AAPL') == '' and SM.stock_norm('XAUEUR') == '' and SM.stock_norm('BTCUSDT') == ''
    assert SM.is_stock('EURUSD.FX') and not SM.is_stock('BTCUSDT') and not SM.is_stock('AAPL.US')
    assert SM.kind_of('XAUUSD.FX') == 'metal' and SM.kind_of('EURUSD.FX') == 'fx'
    assert SM.usd_quoted('EURUSD.FX') and not SM.usd_quoted('USDJPY.FX')
    norm_symbol, valid_symbol = _ip().norm_symbol, _ip().valid_symbol
    assert norm_symbol('EURUSD.FX') == 'EURUSD.FX'      # USDT НЕ дописується
    assert not valid_symbol('EURUSD.FX')                # на біржу крипти не піде


def test_parse_chart_same_format_as_crypto():
    bars, _meta = SM.parse_chart(_chart_js())
    assert len(bars) == 3                              # пуста свічка і службова свічка — геть
    b = bars[0]
    assert set(b) >= {'t', 'o', 'h', 'l', 'p', 'v', 'q', 'b', 's'}
    assert b['t'] == 1797604200 * 1000 and b['p'] == 101 and b['q'] == 1000
    assert len(SM.parse_chart(_chart_js(), keep_flat=True)[0]) == 4   # Forex: обсягу немає ніколи
    g = SM.group_hours(bars, 4)
    assert g[0]['h'] == max(x['h'] for x in bars if x['t'] // 14400000 == g[0]['t'] // 14400000)
    al = SM.align_bars([{'t': 3600000, 'o': 1, 'h': 2, 'l': 1, 'p': 1.5, 'q': 0, 'v': 0, 'b': 0, 's': 0},
                        {'t': 3600000 + 1234567, 'o': 1.5, 'h': 3, 'l': 1.4, 'p': 2.5, 'q': 0, 'v': 0, 'b': 0, 's': 0}], 3600)
    assert len(al) == 1 and al[0]['h'] == 3 and al[0]['p'] == 2.5   # жива точка Yahoo — у свою свічку


def test_market_data_routes_fx_to_yahoo_module():
    from detection import market_data as md
    calls = []
    orig = SM.fetch_klines
    SM.fetch_klines = lambda sym, limit=0, interval='': calls.append((sym, interval)) or [{'t': 1}]
    try:
        m = md.MarketData.__new__(md.MarketData)
        m._sources = {}
        m._fetch_bybit = lambda *a, **k: (_ for _ in ()).throw(AssertionError('bybit!'))
        assert m.fetch_klines('XAUUSD.FX', limit=10, interval='1h') == [{'t': 1}]
        assert calls == [('XAUUSD.FX', '1h')]
    finally:
        SM.fetch_klines = orig


def test_watchlist_has_separate_fx_list_gold_silver_no_stocks():
    ip = _ip()
    ui = ip.user_info({}, [])
    assert ui['swl'][:2] == ['XAUUSD.FX', 'XAGUSD.FX'] and 'EURUSD.FX' in ui['swl']
    assert not any(x.endswith('.US') for x in ui['swl'])
    # старий список акцій (до 21.12) → стартовий набір Forex
    assert ip.user_info({'info': {'swl': ['NVDA.US', 'AAPL.US']}}, [])['swl'][0] == 'XAUUSD.FX'
    assert ui['wl'] == ['BTCUSDT', 'ETHUSDT']
    out, err = ip.apply_change(ui, {'add': 'usdjpy', 'market': 'stock'}, [])
    assert not err and out['swl'][-1] == 'USDJPY.FX' and out['sel'] == 'USDJPY.FX'
    assert out['wl'] == ['BTCUSDT', 'ETHUSDT']          # крипто-список не чіпали
    out, _ = ip.apply_change(out, {'remove': 'USDJPY.FX'}, [])
    assert 'USDJPY.FX' not in out['swl']
    out, _ = ip.apply_change(out, {'sel': 'XAGUSD.FX'}, [])
    assert out['sel'] == 'XAGUSD.FX'
    _o, err = ip.apply_change(out, {'add': 'AAPL', 'market': 'stock'}, [])
    assert err and 'EURUSD' in err
    many = [a + b + '.FX' for a in ('EUR', 'GBP', 'AUD', 'NZD', 'CAD') for b in ('USD', 'JPY', 'CHF', 'SEK')]
    _o, err = ip.apply_change(dict(out, swl=ip.swl_norm(many)), {'add': 'USDPLN', 'market': 'stock'}, [])
    assert err and 'максимум' in err


def test_fx_trades_paper_only_usd_quote_and_sessions():
    from detection import trade_manager as T
    from datetime import datetime, timezone
    assert 'реальної біржі немає' in T.stock_guard('EURUSD.FX', 'real')
    assert T.stock_guard('USDJPY.FX', 'paper', need_open=False) == ''   # 21.12: P&L $ = нотіонал × Δ/ціна
    oq, ost = SM.quote, SM.session_state
    try:
        SM.quote = lambda s: {'price': 1.07}
        sat = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp()
        SM.session_state = lambda s, now=None: ost(s, sat)
        assert 'вихідні' in T.stock_guard('EURUSD.FX', 'paper')
        brk = datetime(2026, 12, 22, 22, 30, tzinfo=timezone.utc).timestamp()   # вт 17:30 Нью-Йорк
        SM.session_state = lambda s, now=None: ost(s, brk)
        assert 'перерва' in T.stock_guard('XAUUSD.FX', 'paper')
        assert T.stock_guard('EURUSD.FX', 'paper') == ''               # Forex перерви не має
    finally:
        SM.quote, SM.session_state = oq, ost
    assert T.stock_guard('BTCUSDT', 'real') == ''
    s = src('detection/trade_manager.py')
    assert 'stock_guard(symbol' in s and 'stock_guard(S, bk)' in s
    assert 'return STOCK_LOT' in s and "_sm.last_price(symbol)" in s


def test_drawings_and_frontend():
    UD = _load('user_drawings_t2112', 'web/user_drawings.py')
    assert UD.norm_symbol('XAUUSD.FX') == 'XAUUSD.FX' and UD.norm_symbol('AAPL.US') == ''
    a = src('infosite/js/app.js')
    assert 'function isStock(' in a and 'WL_MKT' in a and 'market: "stock"' in a
    assert 'c && !isStock(c.symbol) ? c.symbol : null' in a       # Forex у потоці Bybit немає
    assert '"OANDA:" + tk' in a and 'AAPL' not in a
    h = src('infosite/index.html')
    assert 'id="iw-mkt"' in h and 'data-mkt="stock"' in h and '>Forex <' in h and 'Фондові' not in h
    node = subprocess.run(['node', '-e', "new Function(require('fs').readFileSync('infosite/js/app.js','utf8'))"],
                          cwd=ROOT, capture_output=True, text=True)
    assert node.returncode == 0, node.stderr


JS_PROBE = """
  var oa = Date.UTC(2026,11,20,22,0)/1000, ca = Date.UTC(2026,11,24,22,0)/1000;
  Date.now = function(){ return Date.UTC(2026,11,21,15,0); };
  var o = stkState({open_at: oa, close_at: ca, kind: "fx"});
  Date.now = function(){ return Date.UTC(2026,11,19,15,0); };
  var w = stkState({open_at: oa, close_at: ca, kind: "fx"});
  Date.now = function(){ return Date.UTC(2026,11,22,22,30); };
  var b = stkState({open_at: Date.UTC(2026,11,22,23,0)/1000, close_at: Date.UTC(2026,11,23,22,0)/1000, kind: "metal"});
  console.log(JSON.stringify([o.open, w.open, w.weekend, Math.round(w.until/3600), b.open, b.brk, b.weekend]));
"""


def test_sessions_weekend_break_holiday_and_pc_clock():
    from datetime import datetime, timezone
    U = lambda *a: datetime(*a, tzinfo=timezone.utc).timestamp()
    D = lambda t: datetime.fromtimestamp(t, timezone.utc)
    r = SM.session_state('EURUSD.FX', U(2026, 12, 19, 15, 0))                 # субота
    assert r['state'] == 'closed' and r['weekend']
    assert D(r['open_at']) == datetime(2026, 12, 20, 22, 0, tzinfo=timezone.utc)   # нд 17:00 Нью-Йорк
    assert SM.session_state('EURUSD.FX', U(2026, 12, 20, 22, 10))['state'] == 'open'
    assert SM.session_state('XAUUSD.FX', U(2026, 12, 20, 22, 10))['state'] == 'closed'   # метали — з 18:00
    m = SM.session_state('XAUUSD.FX', U(2026, 12, 22, 22, 30))                 # щоденна перерва
    assert m['state'] == 'closed' and not m['weekend'] and D(m['open_at']).hour == 23
    x = SM.session_state('EURUSD.FX', U(2026, 12, 25, 12, 0))                  # Різдво
    assert x['state'] == 'closed' and x['holiday']
    a = src('infosite/js/app.js')
    i = a.index('function nyWeekday('); j = a.index('setInterval(function () {', i)
    out = subprocess.run(['node', '-e', a[i:j] + JS_PROBE], capture_output=True, text=True)
    assert out.stdout.strip() == '[true,false,true,31,false,true,false]', out.stdout + out.stderr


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
