"""🧪 29.12: тінь виходів «БЗ → 50 % на TP1 → трейл під 15m» + тінь входу (OB 15m, стоп ×ATR)."""
import importlib.util, os, sys
sys.path.insert(0, '.')
ROOT = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('exit_shadow_t', os.path.join(ROOT, 'detection/exit_shadow.py'))
XS = importlib.util.module_from_spec(sp); sp.loader.exec_module(XS)
R = lambda p: open(os.path.join(ROOT, p), encoding='utf-8').read()


def _walk(st, prices, t0=0, dt=60):
    for i, p in enumerate(prices):
        XS.step(st, t0 + (i + 1) * dt, p, p, p)
    return st


def test_stop_and_breakeven():
    st = XS.new('LONG', 100.0, 98.0, 0)                # ризик 2 %
    _walk(st, [99, 97.5])
    r = XS.result(st)
    assert st['v']['R']['why'] == 'stop' and abs(r['R']['res'] - (-2.0 - XS.FEE_PCT)) < 1e-9
    assert abs(r['R']['r'] - (-2.11 / 2)) < 1e-6
    # P: беззбиток на +1 % → потім повернення до входу = ≈ 0 мінус комісія
    st = XS.new('LONG', 100.0, 98.0, 0)
    _walk(st, [101.1, 100.0])
    assert st['v']['P']['be'] and st['v']['P']['why'] == 'be'
    assert abs(XS.result(st)['P']['res'] - (XS.FEE_PCT - XS.FEE_PCT)) < 1e-6
    assert not st['v']['R']['done']                    # R ще не дійшов до +1R


def test_tp1_half_and_trail_short():
    st = XS.new('SHORT', 100.0, 102.0, 0)
    # +1.5 % (P) → закрито 50 % на 98.5; далі 15m-свічки вниз і відскок угору
    t = 0
    for p in [99.5, 98.4] + [97.0 - i * 0.05 for i in range(33)]:
        t += 300; XS.step(st, t, p, p, p)
    v = st['v']['P']
    assert v['part'] == 0.5 and v['be'] and v.get('trailed')
    stop = v['stop']
    XS.step(st, t + 300, stop + 0.5, stop + 0.5, stop + 0.5)
    assert v['done'] and v['why'] == 'trail'
    res = XS.result(st)['P']['res']
    assert abs(res - (0.5 * 1.5 + 0.5 * (100 - stop) - XS.FEE_PCT)) < 1e-6


def test_time_exit_and_fallback_stop():
    st = XS.new('LONG', 100.0, None, 0)
    assert st['stop_src'] == 'fallback' and abs(st['risk_pct'] - XS.STOP_FALLBACK_PCT) < 1e-9
    XS.step(st, XS.HOLD_SEC + 1, 100.5, 100.5, 100.5)
    assert XS.finished(st) and st['v']['R']['why'] == 'time'
    assert XS.new('LONG', 100.0, 101.0, 0)['stop_src'] == 'fallback'   # стоп з неправильного боку


def test_stats_groups():
    J = []
    for i in range(6):
        st = XS.new('LONG', 100.0, 98.0, i)
        _walk(st, [97.0])
        J.append(XS.record(st, {'fact': 0.5, 'src': 'ai', 'entry_in': {'ob15': i % 2 == 0, 'stop_atr': 0.5 + i}}))
    s = XS.stats(J)
    assert s['n'] == 6 and s['fact'] == 0.5 and s['variants']['P']['better'] == 0.0
    assert s['ob15']['yes']['n'] == 3 and s['ob15']['no']['n'] == 3
    assert s['atr']['<1 ATR']['n'] == 1 and s['atr']['≥3 ATR']['n'] == 3
    rows = XS.export_rows(J)
    assert {'P_res', 'R_res', 'ob15', 'stop_atr', 'fact'} <= set(rows[0])


def test_tm_wiring():
    src = R('detection/trade_manager.py')
    assert src.count('TradeManager._xsh_tick(self, symbol, pos, current_price') == 3   # обидві книги + тест-вихід
    assert 'TradeManager._xsh_close(self, closed, pos, is_paper)' in src
    assert 'TradeManager._xsh_orph_tick(self)' in src
    assert "'professional_entry', 'xsh', 'xex')}" in src                                      # не в /api/tm/state
    body = src[src.index('    def _xsh_tick'):src.index('    def _xsh_close')]
    for bad in ('_close_position', '_close_shadow', 'manual_close', 'update_manual_sl_tp'):
        assert bad not in body                                                          # лише тінь
    fl = R('web/flask_app.py')
    assert "/api/tm/exit-shadow'" in fl and '/api/tm/exit-shadow-export' in fl
    pg = R('templates/smart_money.html')
    assert "togglePanel('xsh')" in pg and '/api/tm/exit-shadow-export' in pg and "'bnst', 'xsh'," in pg


def test_tm_tick_and_close():
    import test_manual_open as M
    T = M.tm_mod
    tm, _ = M._make_tm(enabled=True)
    pos = {'symbol': 'ETHUSDT', 'side': 'LONG', 'entry_price': 100.0, 'manual_sl': 98.0,
           'opened_at': 0, 'opened_by': 'ai', 'xsh_in': {'ob15': True, 'ob15_px': 98.0, 'atr_pct': 0.5,
                                                         'stop_atr': 4.0}}
    T.TradeManager._xsh_tick(tm, 'ETHUSDT', pos, 101.6, False, 101.6, 101.6)
    assert pos['xsh']['v']['P']['part'] == 0.5
    T.TradeManager._xsh_close(tm, {'symbol': 'ETHUSDT', 'pnl_pct': 0.3, 'opened_by': 'ai'}, pos, True)
    st = T.TradeManager._xsh_store(tm)
    assert len(st['orph']) == 1 and not st['journal']                  # ведемо далі після закриття
    pos2 = dict(pos, twin_real=True, xsh=None)
    pos2.pop('xsh')
    T.TradeManager._xsh_tick(tm, 'ETHUSDT', pos2, 101.0, True, 101.0, 101.0)
    assert 'xsh' not in pos2                                           # близнюк реальної не дублює



# ── 🧪 тест-виходи paper в дії ──
def _xtm(mode='R'):
    import test_manual_open as M
    T = M.tm_mod
    tm, _ = M._make_tm(enabled=True)
    tm._settings['paper_xexit'] = mode
    calls = {'close': [], 'part': [], 'sl': []}
    tm._close_shadow = lambda s, px, reason='': calls['close'].append((s, round(px, 4), reason))
    tm._partial_close_shadow = lambda s, pct, px, reason: calls['part'].append((s, pct, round(px, 4), reason))
    tm.update_manual_sl_tp = lambda s, manual_sl=None, **k: calls['sl'].append(round(manual_sl, 4))
    return T, tm, calls


def test_paper_xexit_in_action():
    T, tm, c = _xtm('R')
    pos = {'symbol': 'ETHUSDT', 'side': 'LONG', 'entry_price': 100.0, 'manual_sl': 98.0, 'opened_at': 0}
    tm._shadow_positions['ETHUSDT'] = pos
    assert T.TradeManager._xex_owned(tm, pos)
    TX = T.TradeManager._xex_tick
    assert not TX(tm, 'ETHUSDT', pos, 102.1, 102.1, 102.1)       # +1R → беззбиток
    assert c['sl'] and c['sl'][-1] > 100.0
    assert not TX(tm, 'ETHUSDT', pos, 103.1, 103.1, 103.1)       # +1.5R → 50 %
    assert c['part'] == [('ETHUSDT', 50.0, 103.0, 'xex_tp1')]
    assert TX(tm, 'ETHUSDT', pos, 99.0, 99.0, 99.0)               # назад до входу → беззбиток
    assert c['close'][-1][2] == 'xex_be'
    # реальна книга / близнюк / 📌 / вимкнено — правило не діє
    assert not T.TradeManager._xex_owned(tm, {'symbol': 'BTCUSDT', 'side': 'LONG'})
    assert not T.TradeManager._xex_owned(tm, dict(pos, twin_real=True))
    assert not T.TradeManager._xex_owned(tm, dict(pos, manual_mode=True))
    tm._settings['paper_xexit'] = 'off'
    assert not T.TradeManager._xex_owned(tm, pos)


def test_paper_xexit_stop_and_wiring():
    T, tm, c = _xtm('P')
    pos = {'symbol': 'SOLUSDT', 'side': 'SHORT', 'entry_price': 100.0, 'manual_sl': 103.0, 'opened_at': 0}
    tm._shadow_positions['SOLUSDT'] = pos
    assert T.TradeManager._xex_tick(tm, 'SOLUSDT', pos, 103.2, 103.2, 103.2)
    assert c['close'][-1] == ('SOLUSDT', 103.2, 'xex_stop')       # геп за стоп — за ціною
    src = R('detection/trade_manager.py')
    m = src[src.index('    def _monitor_shadow_position'):src.index('        _ai = (not _manual) and self._ai_owned(pos)     # 🤖 угода ШІ — лише ШІ\n        _qm = (not _manual) and (not _ai) and self._qm_owned(pos)\n        _sbk = (not _manual) and (not _ai) and (not _qm) and self._sbk_owned(pos)   # 🌀 29.12   # 🔱 QM retest\n        if _ai:\n            if self._ai_exit_tick(symbol, pos, current_price, True)')]
    assert '_xex_owned' in m and '_xex_tick' in m                    # стоїть ДО решти автоматики
    assert "'paper_xexit': 'R'" in src and "TradeManager._xex_owned(self, pos))" in src
    pg = R('templates/smart_money.html')
    assert 'id="tm-paper-xexit"' in pg and "paper_xexit:" in pg


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
