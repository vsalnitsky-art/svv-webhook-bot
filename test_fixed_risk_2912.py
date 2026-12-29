"""🎯 29.12: однаковий збиток на кожну угоду — на стопі (з комісіями) = 3%
депозиту; розмір і плече від відстані до стопу (real + paper).
🛡 «Охорона рахунку» + відбір стратегій — ЛИШЕ тінь (переграш закритих угод)."""
import sys, importlib.util
sys.path.insert(0, '.')
import test_manual_open as M

T = M.tm_mod
R = lambda p: open(p, encoding='utf-8').read()


def _ag():
    sp = importlib.util.spec_from_file_location('acc_guard_t', 'detection/account_guard.py')
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def test_pure_size_loss_is_3pct_with_fees():
    for stop in (99.0, 98.0, 96.0, 101.5, 104.0):
        z = T.fixed_risk_size(1000.0, 3.0, 100.0, stop, 20, 0.055)
        assert z['ok']
        d = abs(100 - stop)
        loss = z['notional'] * (d + 0.11) / 100.0
        assert abs(loss - 30.0) < 0.05, (stop, loss)
        assert d <= 0.8 * T.liq_dist_pct(z['lev']) + 1e-9
    wide = T.fixed_risk_size(1000.0, 3.0, 100.0, 96.0, 20, 0.055)
    tight = T.fixed_risk_size(1000.0, 3.0, 100.0, 99.0, 20, 0.055)
    assert tight['notional'] > wide['notional']           # ширший стоп → менша угода
    z = T.fixed_risk_size(1000.0, 3.0, 100.0, 99.9, 20, 0.055, room=50.0)
    assert z['capped'] and z['margin'] <= 50.0 and z['risk_usd'] < 30.0
    assert not T.fixed_risk_size(1000.0, 3.0, 100.0, 100.0, 20)['ok']
    assert not T.fixed_risk_size(1000.0, 3.0, 100.0, 190.0, 20)['ok']


def test_real_open_sized_from_manual_sl():
    tm, by = M._make_tm(enabled=True)
    tm._settings.update(fixed_risk_on=True, fixed_risk_pct=3.0, leverage=20)
    r = tm.manual_open('BTCUSDT', 'LONG', manual_sl=98.0)
    assert r['ok'], r
    qty = float(by.orders_placed[-1]['qty'])
    # баланс 1000 × 3% = $30 / (2% + 0.11%) = $1421.8 → 14.2 монети
    assert abs(qty - 14.2) < 0.15, qty
    p = tm._positions['BTCUSDT']
    assert p['fixed_risk']['risk_pct'] == 3.0 and p.get('leverage') == by.leverage_set[-1][1]


def test_off_keeps_old_size():
    tm, by = M._make_tm(enabled=True)
    tm._settings.update(fixed_risk_on=False)
    assert tm.manual_open('BTCUSDT', 'LONG', manual_sl=98.0)['ok']
    assert abs(float(by.orders_placed[-1]['qty']) - 1.0) < 1e-6


def test_paper_open_sized_from_stop():
    tm, by = M._make_tm(enabled=False)
    tm._settings.update(test_mode=True, fixed_risk_on=True, fixed_risk_pct=3.0,
                        paper_deposit=1000.0, paper_leverage=20, paper_fee_pct=0.055,
                        use_sl=False, use_tp=False)
    r = tm._open_shadow('ETHUSDT', 'SHORT', 100.0, 'manual', manual_sl=103.0, by_hand=True)
    assert r.get('ok', True) is not False, r
    sp = tm._shadow_positions['ETHUSDT']; sz = sp['sz']
    loss = float(sz['notional']) * (3.0 + 0.11) / 100.0
    assert abs(loss - 30.0) < 0.5, (sz, loss)
    assert sp['fixed_risk']['ok'] and sz['lev'] <= 20


def test_settings_defaults_and_ui():
    d = T.DEFAULT_SETTINGS
    assert d['fixed_risk_on'] is True and d['fixed_risk_pct'] == 3.0
    ui = R('templates/smart_money.html')
    for k in ('tm-fixed-risk-on', 'tm-fixed-risk-pct'):
        assert ui.count(k) >= 3, k


def test_guard_rules_and_shadow_only():
    ag = _ag()
    day = 1_800_000_000 // 86400 * 86400 + 3600
    tr = [{'symbol': f'C{i}', 'side': 'SHORT', 'opened_by': 'ai', 'opened_at': day + i * 7200,
           'closed_at': day + i * 7200 + 600, 'pnl_usd': -30.0} for i in range(3)]
    tr.append({'symbol': 'X', 'side': 'LONG', 'opened_by': 'ai', 'opened_at': day + 6 * 7200,
               'closed_at': day + 6 * 7200 + 600, 'pnl_usd': 50.0})
    rows, st = ag.replay(tr, 1000.0)
    assert [r['pass'] for r in rows] == [True, True, False, False]
    assert rows[2]['rule'] == 'daily'
    assert st['all']['usd'] == -40.0 and st['passed']['usd'] == -60.0
    # експозиція: 3 одночасні LONG → третій ні (2 за годину)
    tr2 = [{'symbol': f'L{i}', 'side': 'LONG', 'opened_by': 'qm', 'opened_at': day + i * 60,
            'closed_at': day + 9000, 'pnl_usd': 1.0} for i in range(3)]
    rows, _ = ag.replay(tr2, 1000.0)
    assert rows[2]['rule'] == 'side_1h'
    ok, _w, inf = ag.strategy_gate([1.0] * 20 + [-2.0] * 20)
    assert not ok and inf['state'] == 'off'
    assert ag.strategy_gate([1.0] * 10)[0] and ag.strategy_gate([1.0] * 40)[2]['state'] == 'on'
    assert ag.cat_of({'opened_by': 'ai', 'ai_src': 'wl'}) == 'ai_wl'
    src = R('detection/account_guard.py')
    for bad in ('manual_open', 'on_signal', '_close_position', 'update_manual_sl_tp'):
        assert bad not in src, bad


def test_guard_route_and_ui():
    fa = R('web/flask_app.py'); ui = R('templates/smart_money.html')
    assert "/api/tm/guard-shadow" in fa and 'account_guard' in fa
    assert ui.count('guard-tbody') >= 2 and "togglePanel('guard')" in ui


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
