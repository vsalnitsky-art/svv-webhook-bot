"""🛑 30.12: стоп × вихід — ШІ обирає мінімум стопу і ранній беззбиток за досвідом."""
import importlib.util, os, sys
R = os.path.dirname(os.path.abspath(__file__))
def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, os.path.join(R, p)); m = importlib.util.module_from_spec(sp)
    sys.modules[n] = m; sp.loader.exec_module(m); return m
M = _load('detection.ai_memory', 'detection/ai_memory.py')
A = _load('detection.ai_signals', 'detection/ai_signals.py')

def _case(rk, dep):
    return {'kind': 'stopx', 'done': True, 'src': 'live', 'ctx': {'rk': rk, 'dep': dep}}

def test_pick_learns_per_bucket_and_falls_back():
    cases = [_case(1.0, {'ob|lock': -0.4, 'ob_min4|be02': 0.05, 'ob_min6|be03': 0.01})] * 250 \
          + [_case(5.0, {'ob|lock': 0.08, 'ob_min6|be02': 0.0, 'ob|be02': 0.03})] * 250
    L = {'stopx': M.stopx_learn(cases)}
    p = M.stopx_pick(L, 1.2)
    assert p['name'] == 'ob_min4|be02' and p['min_pct'] == 4.0 and p['be_at'] == 0.2 and p['bucket'] == 's0'
    p = M.stopx_pick(L, 4.5)
    assert p['name'] == 'ob|lock' and p['min_pct'] == 0.0 and p['be_at'] is None
    # замало випадків групи → «усі»; порожня пам'ять → правило за замовчуванням
    assert M.stopx_pick(L, 2.0)['bucket'] == 'all'
    d = M.stopx_pick({}, 1.0)
    assert d['src'] == 'default' and d['min_pct'] == 4.0 and d['be_at'] == 0.2

def test_unknown_policies_ignored():
    L = {'stopx': M.stopx_learn([_case(1.0, {'atr1h3|be02': 9.0, 'ob|p05x25_be': 9.0, 'ob|lock': -0.1})] * 300)}
    assert M.stopx_pick(L, 1.0)['name'] == 'ob|lock'

def test_early_breakeven_in_lock_step():
    st, hit = A.profit_lock_step('LONG', 100.0, None, 100.25, 100.0, 100.25, 1.0, 0.5, be_at=0.2)
    assert st.get('armed') and abs(st['stop_pct'] - A.LOCK_FEE_PCT) < 1e-9 and hit is None
    st, hit = A.profit_lock_step('LONG', 100.0, st, 100.05, 100.05, 100.2, 1.0, 0.5, be_at=0.2)
    assert hit and abs(hit['stop_pct'] - A.LOCK_FEE_PCT) < 1e-9
    st, _ = A.profit_lock_step('LONG', 100.0, None, 100.25, 100.0, 100.25, 1.0, 0.5)
    assert not st.get('armed')                       # без be_at — як було
    st, _ = A.profit_lock_step('SHORT', 100.0, None, 98.0, 98.0, 100.0, 1.0, 0.5, be_at=0.2)
    assert abs(st['stop_pct'] - 1.0) < 1e-9          # після озброєння — пік × keep

def test_ob15_plan_minimum_and_wiring():
    p, why = A.ob15_plan('LONG', 100.0, {}, 99.0, {'stopx_min': 4.0})
    assert p and abs(p['risk_pct'] - 4.0) < 1e-6 and 'OB 15m' in p['stop_label']
    p, _ = A.ob15_plan('LONG', 100.0, {}, 99.0, {})
    assert abs(p['risk_pct'] - 1.0) < 1e-6
    assert A.AI_DEFAULTS.get('stop_learn') is True
    tm = open(os.path.join(R, 'detection/trade_manager.py'), encoding='utf-8').read()
    assert "be_at=((pos.get('ai_plan')" in tm
    sg = open(os.path.join(R, 'detection/ai_signals.py'), encoding='utf-8').read()
    assert 'stopx_pick(' in sg and "plan0['be_at']" in sg
    html = open(os.path.join(R, 'templates/smart_money.html'), encoding='utf-8').read()
    assert 'aip-stop-learn' in html and '_aipStopxHTML' in html

def test_watchlist_seed():
    sc = open(os.path.join(R, 'detection/smc_scanner.py'), encoding='utf-8').read()
    for s in ('BTWUSDT', 'USELESSUSDT', 'MONUSDT', 'GRASSUSDT', 'BATUSDT', 'CAPUSDT', 'XTZUSDT', 'UBUSDT', 'FFUSDT'):
        assert "'" + s + "'" in sc
    assert 'WL_SEED_KEY' in sc and "self.add_symbol(sym, source='manual')" in sc

if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
