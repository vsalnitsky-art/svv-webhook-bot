"""24.12: Funding — контроль ДО моніторингу · тестові угоди за сигналом входу
(супровід ШІ) · карта моніторингу на графіку · «Стан» і «Ціль» угоди."""
import importlib.util
import os
import subprocess
import threading

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


fw = _load('_t_fw24', 'detection', 'funding_watch.py')
ft = _load('_t_ft24', 'detection', 'funding_trade.py')
T = _load('_t_fwt', 'test_funding_watch_2212.py')
_APP = open(os.path.join(_ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
_IP = open(os.path.join(_ROOT, 'web', 'info_portal.py'), encoding='utf-8').read()


def test_early_event_promotes_before_threshold():
    mk = T._Mkt()
    mk.rate = -0.6                       # нижче порогу таблиці 1%
    e = mk.eng()
    e._fetch_ls = lambda S: (_ for _ in ()).throw(AssertionError('L/S до моніторингу не тягнемо'))
    # подія «накопичення» до порогу → у моніторинг негайно (етапи — правило рушія)
    e_mod = T.fw
    orig = e_mod.stage_step
    e_mod.stage_step = lambda prev, *a, **k: ('accum', 'дисбаланс наростає') if prev == 'watch' else (prev, '')
    try:
        T._run(e, mk, 3)
    finally:
        e_mod.stage_step = orig
    c = e._coins['ABCUSDT']
    assert c['promoted'] and c.get('early') and c['stage'] == 'accum', (c.get('promoted'), c['stage'])
    assert T.fw.row_ok(c, 1.0)                     # рання подія — у таблиці, хоча |фандінг| < 1%
    assert any('рання подія' in (x.get('why') or '') for x in c['events'])
    st = e.state(mk.now)
    assert st['rows'] and st['rows'][0]['early'] and st['early'] is True
    e.update_settings({'early': False})
    assert e.early_on() is False
    print('✓ корисна подія до порогу — у моніторинг одразу')


def test_entry_opens_paper_trade_via_hook():
    mk = T._Mkt()
    calls = []
    e = mk.eng()
    e._trade = lambda S, side, tr, kind: calls.append((S, side, tr, kind)) or {'status': 'opened'}
    T._squeeze(mk, e)
    c = e._coins['ABCUSDT']
    assert c['stage'] == 'entry'
    assert len(calls) == 1 and calls[0][0] == 'ABCUSDT' and calls[0][1] == 'LONG' and calls[0][3] == 'main'
    tr = calls[0][2]
    assert tr['sl'] < tr['entry'] < tr['tp'] and tr.get('snap') is None
    assert c['trade']['paper'] == 'opened'
    assert any('тестову угоду' in x and 'відкрито' in x for x in mk.logs)
    # вимкнено → не відкриваємо
    mk2 = T._Mkt()
    e2 = mk2.eng()
    e2.update_settings({'paper': False})
    calls2 = []
    e2._trade = lambda *a: calls2.append(a) or {'status': 'opened'}
    T._squeeze(mk2, e2)
    assert e2._coins['ABCUSDT']['stage'] == 'entry' and not calls2
    print('✓ ⚡ вхід → paper-угода (тумблер)')


class _TM:
    def __init__(self, ok=True):
        self._lock = threading.RLock()
        self._shadow_positions = {}
        self.ok, self.calls, self.esc = ok, [], []

    def manual_open(self, S, side, **kw):
        self.calls.append((S, side, kw))
        if not self.ok:
            return {'ok': False, 'reason': 'Test Mode вимкнено'}
        self._shadow_positions[S] = {'symbol': S, 'side': side}
        return {'ok': True, 'price': 10.0}

    def set_ai_escort(self, S, on, is_shadow=False):
        self.esc.append((S, on, is_shadow))
        self._shadow_positions[S]['ai_escort'] = on
        return True

    def _persist_shadow_positions(self):
        pass


def test_open_paper_is_paper_only_and_ai_escorted():
    tm = _TM()
    tr = {'entry': 10.0, 'sl': 9.5, 'tp': 11.0, 't': 123}
    r = ft.open_paper('ABCUSDT', 'LONG', tr, 'main', tm=tm)
    assert r['status'] == 'opened'
    S, side, kw = tm.calls[0]
    assert kw['book'] == 'paper' and kw['by_hand'] and kw['bypass_gates']
    assert kw['opened_by'] == 'fund → FND' and kw['manual_sl'] == 9.5 and kw['manual_tp'] == 11.0
    pos = tm._shadow_positions['ABCUSDT']
    assert pos['ai_escort'] and pos['ai_plan']['stop'] == 9.5 and pos['ai_plan']['target'] == 11.0
    assert abs(pos['ai_plan']['risk_pct'] - 5.0) < 1e-9 and pos['fund_signal']['kind'] == 'main'
    r2 = ft.open_paper('ABCUSDT', 'LONG', tr, tm=_TM(ok=False))
    assert r2['status'] == 'rejected' and 'Test Mode' in r2['reason']
    src = open(os.path.join(_ROOT, 'detection', 'funding_trade.py'), encoding='utf-8').read()
    assert "book='paper'" in src and "book='real'" not in src
    print('✓ лише paper, супровід ШІ, план стоп / ціль')


def test_fund_map_for_chart():
    mk = T._Mkt()
    e = mk.eng()
    e._trade = lambda *a: {'status': 'opened'}
    T._squeeze(mk, e)
    m = e.fund_map('abcusdt')
    assert m and m['stage'] == 'entry' and m['trade'] and m['trade'].get('snap') is None
    assert len(m['curve']) > 50 and all(len(x) == 2 for x in m['curve'])
    assert any(x['stage'] == 'entry' for x in m['events'])
    assert e.fund_map('NOPEUSDT') is None
    assert "/api/info/fund-map" in _IP and 'fund_map(' in _IP
    print('✓ карта моніторингу: крива, етапи, вхід')


def test_trade_state_never_empty():
    ip = _load('_t_ip24', 'web', 'info_portal.py') if False else None
    src = _IP
    i = src.index('def _tsf(')
    j = src.index('def paper_pos_view(')
    ns = {}
    exec(src[i:j], ns)
    tsv = ns['trade_state_view']
    a = tsv({'side': 'LONG', 'entry_price': 100, 'current_price': 101, 'manual_sl': 98, 'manual_tp': 105})
    assert a and a[-1]['k'] == 'dist' and 'SL' in a[-1]['text'] and 'TP' in a[-1]['text']
    b = tsv({'side': 'SHORT', 'entry_price': 100, 'current_price': 99,
             'ai_lock': {'armed': True, 'stop_pct': 0.4}, 'manual_mode': True})
    assert b[0]['k'] == 'lock' and any(x['k'] == 'manual' for x in b)
    c = tsv({'side': 'LONG'})
    assert c and c[0]['text']
    d = tsv({'side': 'LONG', 'entry_price': 100, 'current_price': 99, 'ai_escort': True,
             'ai_exit': {'verdict_ua': 'тримаємо', 'ready': False}})
    assert any(x['k'] == 'ai' and 'тримаємо' in x['text'] for x in d)
    print('✓ «Стан» завжди щось показує')


def test_target_uses_the_same_price_as_pnl():
    tm_src = open(os.path.join(_ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert 'def trade_exh_for(self, pos: Dict, view: Optional[Dict] = None,\n                      price=None)' in tm_src
    assert "tm.trade_exh_for(p, sf, p.get('current_price'))" in _IP
    fl = open(os.path.join(_ROOT, 'web', 'flask_app.py'), encoding='utf-8').read()
    assert "tm.trade_exh_for(pos, _sf, pos.get('current_price'))" in fl
    print('✓ «Ціль» і PnL — одна ціна')


def test_js_chart_map_and_state():
    js = r"""
    var src = require('fs').readFileSync(process.argv[1], 'utf8');
    function cut(name){ var i = src.indexOf('function ' + name + '('); var j = src.indexOf('\n  }', i); return src.slice(i, j + 4); }
    eval(cut('snapSec')); eval(cut('fmCurve'));
    var ohlc = [{time: 1000}, {time: 1900}, {time: 2800}];
    var pts = fmCurve([[500, -1], [1000, -1.1], [1500, -1.2], [2000, -1.3], [2900, -1.4]], ohlc);
    if (JSON.stringify(pts) !== JSON.stringify([{time:1000,value:-1.2},{time:1900,value:-1.3},{time:2800,value:-1.4}])) throw new Error(JSON.stringify(pts));
    var esc = function(x){return String(x);};
    eval(cut('ppStateChips'));
    var h = ppStateChips({state: [{text: '🔒 фіксація', cls: 'up', tip: 't'}]});
    if (h.indexOf('pp-st up') < 0) throw new Error(h);
    console.log('ok');
    """
    out = subprocess.run(['node', '-e', js, os.path.join(_ROOT, 'infosite', 'js', 'app.js')],
                         capture_output=True, text=True)
    assert out.returncode == 0 and 'ok' in out.stdout, out.stderr
    assert 'fmOpen(S)' in _APP and 'addLineSeries({ priceScaleId: "fund"' in _APP
    subprocess.run(['node', '--check', os.path.join(_ROOT, 'infosite', 'js', 'app.js')], check=True)
    print('✓ JS: крива на свічках, чипи стану')


if __name__ == '__main__':
    fns = [v for k, v in list(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
    print(f'OK {len(fns)}')
