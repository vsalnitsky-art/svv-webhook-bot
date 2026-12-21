"""📊 21.12 (третя правка): індекси у вкладці Forex (NAS100, GER40/DE40/DAX, US30…),
🖼 картинки Forex / металів / індексів і 🔔 особисті SBR-підписки на ці активи."""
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


def src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_index_search_by_any_alias():
    for x in ('DAX', 'de40', 'GER40', 'OANDA:DE30EUR', '^GDAXI', 'dax40'):
        assert SM.stock_norm(x) == 'GER40.FX', x
    for x in ('NAS100', 'nasdaq', 'US100', 'OANDA:NAS100USD', 'NDX'):
        assert SM.stock_norm(x) == 'NAS100.FX', x
    assert SM.stock_norm('us500') == 'SPX500.FX' and SM.stock_norm('dow') == 'US30.FX'
    assert SM.stock_norm('EURUSD') == 'EURUSD.FX' and SM.stock_norm('xyz') == ''
    assert SM.is_stock('NAS100.FX') and SM.is_index('GER40.FX') and not SM.is_index('EURUSD.FX')
    names = {c['ticker'] for c in SM.catalog()}
    assert {'NAS100', 'GER40', 'US30', 'SPX500', 'XAUUSD'} <= names


def test_index_source_currency_and_trading():
    assert SM.yahoo_ticker('NAS100.FX') == 'NQ=F' and SM.yahoo_ticker('GER40.FX') == '^GDAXI'
    assert SM.kind_of('NAS100.FX') == 'cme' and SM.kind_of('GER40.FX') == 'xetra'
    assert SM.usd_quoted('NAS100.FX') and not SM.usd_quoted('GER40.FX')
    assert SM.tv_symbol('GER40.FX') == 'OANDA:DE30EUR'
    tm = _load('trade_manager', 'detection/trade_manager.py') if 'trade_manager' not in sys.modules else sys.modules['trade_manager']
    assert 'індекси' in tm.stock_guard('NAS100.FX', 'real')
    assert tm.stock_guard('GER40.FX', 'paper', need_open=False) == ''    # 21.12: EUR-індекс теж paper


def test_index_sessions():
    from datetime import datetime, timezone
    U = lambda *a: datetime(*a, tzinfo=timezone.utc).timestamp()
    # DAX: пн 22.12.2025-подібний робочий день, 10:00 UTC = 11:00 Берлін → відкрито
    assert SM.session_state('GER40.FX', U(2026, 12, 22, 10, 0))['state'] == 'open'
    c = SM.session_state('GER40.FX', U(2026, 12, 22, 18, 0))       # 19:00 Берлін — після 17:30
    assert c['state'] == 'closed' and not c['weekend']
    w = SM.session_state('GER40.FX', U(2026, 12, 19, 12, 0))       # субота
    assert w['state'] == 'closed' and w['weekend']
    h = SM.session_state('GER40.FX', U(2026, 12, 24, 10, 0))       # 24.12 — Xetra зачинена
    assert h['state'] == 'closed' and h['holiday']
    # NAS100 (CME): як метали — нд 18:00 Нью-Йорк
    assert SM.session_state('NAS100.FX', U(2026, 12, 20, 22, 30))['state'] == 'closed'
    assert SM.session_state('NAS100.FX', U(2026, 12, 20, 23, 30))['state'] == 'open'


def test_sbr_subscriptions_for_fx_and_indices():
    ip = _load('info_portal_tidx', 'web/info_portal.py')
    assert ip.sbr_norm({'NAS100.FX': ['1h', '4h'], 'EURUSD.FX': ['15m']}, ['NAS100.FX', 'EURUSD.FX']) == \
        {'NAS100.FX': ['1h', '4h'], 'EURUSD.FX': ['15m']}
    cur = ip.user_info({'info': {'wl': ['BTCUSDT'], 'swl': ['NAS100.FX']}}, set())
    out, err = ip.apply_change(cur, {'sbr': {'symbol': 'NAS100.FX', 'tfs': ['1h']}}, set())
    assert not err
    assert out['sbr'].get('NAS100.FX') == ['1h'], out['sbr']
    rc = ip.sbr_recipients([('42', {'NAS100.FX': ['1h']})], 'NAS100.FX', [('1h', {'score': 70})])
    assert '42' in rc
    sb = _load('sbr_signals_tidx', 'detection/sbr_signals.py')
    assert sb.tg_label('NAS100.FX') == 'NAS100' and sb.tg_label('BTCUSDT') == 'BTCUSDT'
    from datetime import datetime, timezone
    sat = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).timestamp()
    assert sb._fx_closed('EURUSD.FX', sat) and not sb._fx_closed('BTCUSDT', sat)


def test_drawings_and_frontend_icons():
    ud = _load('user_drawings_tidx', 'web/user_drawings.py')
    assert ud._SYM.match('NAS100.FX') and ud._SYM.match('GER40.FX') and ud._SYM.match('EURUSD.FX')
    a = src('infosite/js/app.js')
    i = a.index('function isStock('); j = a.index('/* 🕒 21.12', i)
    k = a.index('var FX_CC'); l = a.index('window.vsvFxIconNext', k)
    probe = ("console.log(JSON.stringify([isStock('NAS100.FX'), isIdx('GER40.FX'), isIdx('EURUSD.FX'),"
             " symLabel('NAS100.FX'), fxIconSrcs('GER40.FX')[0][0], fxIconSrcs('EURUSD.FX')[1][0], fxIconSrcs('XAUUSD.FX')[0][0]]))")
    out = subprocess.run(['node', '-e', a[i:j] + a[k:l] + probe], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    r = __import__('json').loads(out.stdout)
    assert r[:4] == [True, True, False, 'NAS100']
    assert r[4].endswith('indices/dax.svg') and r[5].endswith('country/US.svg') and r[6].endswith('metal/gold.svg')
    assert 'bell = bellHTML(sym)' in a                      # дзвоник SBR і для Forex / індексів
    assert 'onerror="vsvFxIconNext(this)"' in a


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v(); n += 1
    print('OK', n)
