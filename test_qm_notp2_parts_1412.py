"""14.12: 🔱 QM без TP-2 (TP-1 50% → беззбиток +0.2% → трейл ШІ) · ✂️ часткові
виходи в таблицях закритих угод і в P&L · 💸 фандинг paper без подвійного списання ·
анти-флуд відмов ШІ за суттю причини · шапка графіка у два рядки · вибір лого на боті."""
import os

import test_quasimodo_0712 as base

qm = base.qm
_HERE = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    return open(os.path.join(_HERE, p), encoding='utf-8').read()


def _tm():
    import test_autosl_chain as ac
    return ac


def test_no_tp2_single_target():
    assert qm.USE_TP2 is False
    t = qm.pick_targets('SHORT', 100.0, 2.0, 98.0, 95.0)
    assert t['tp1'] == 98.0 and t['tp2'] is None and t['rr2'] is None and t['tgt'] == 96.0
    # точка 4 позаду входу → TP-1 = 2R (ціль не губиться)
    t = qm.pick_targets('SHORT', 100.0, 2.0, 101.0, None)
    assert t['tp1'] == 96.0 and t['tp2'] is None
    tg = qm.trade_targets({'side': 'SHORT', 'stage': 'signal', 'entry': 100.0, 'sl': 102.0,
                           'tp1': 98.0, 'atr': 0.5, 'head': {'p': 101.9}})
    assert tg['tp1'] == 98.0 and tg['tp2'] is None and tg['tp2_kind'] is None


def test_register_sets_sl_and_tp1_only():
    calls = []

    class TMX:
        def update_manual_sl_tp(self, S, **kw):
            calls.append(kw)
            return {'ok': True}

        def set_qm_context(self, *a):
            pass

    eng = qm.QmEngine(db=None, md=None, get_universe=lambda: {}, notify=lambda t: None, log=lambda *a: None)
    d = {'side': 'SHORT', 'stage': 'signal', 'entry': 100.0, 'sl': 102.0, 'tp1': 98.0,
         'atr': 0.5, 'head': {'p': 101.9}, 'key': 'SHORT|1'}
    eng._tm_pos = lambda tm, S, sh: {'entry_price': 100.0, 'opened_at': 1}
    eng._register(TMX(), 'XUSDT', 'SHORT', d, True)
    kw = calls[-1]
    assert kw.get('manual_sl') == 102.0 and kw.get('manual_tp1') == 98.0 and 'manual_tp' not in kw


def test_qm_breakeven_forced_with_buffer():
    ac = _tm()
    TM = ac.TM
    assert ac.TM.__module__ and TM is not None
    import importlib
    tmm = importlib.import_module(TM.__module__)
    assert tmm.QM_BE_BUF_PCT >= 0.2
    be = tmm.breakeven_with_fees('SHORT', 100.0, tmm.QM_BE_BUF_PCT)
    assert be < 100.0 and abs(be - 99.8) < 1e-9          # SHORT: БЗ трохи НИЖЧЕ входу
    src = _src('detection/trade_manager.py')
    fn = src[src.index('def _tp1_move_to_breakeven'):src.index('def _check_manual_sl_tp')]
    assert "if not s.get('tp1_move_to_be') and not qm:" in fn and 'QM_BE_BUF_PCT' in fn


def test_real_parts_and_merge():
    import importlib
    tmm = importlib.import_module(_tm().TM.__module__)
    p = tmm.real_part_row('LONG', 100.0, 5.0, 102.0, 50, fee_pct=0.055, reason='manual_tp1', t=10)
    assert p['gross_usd'] == 10.0 and abs(p['fee_usd'] - 5 * 102 * 0.00055) < 1e-6
    assert p['net_usd'] < 10.0 and p['move_pct'] == 2.0
    closed = {'side': 'LONG', 'entry_price': 100.0, 'exit_price': 100.0, 'qty': 10.0,
              'remaining_qty_at_close': 5.0, 'pnl_pct': 0.0, 'pnl_usd': 0.0}
    m = tmm.merge_real_parts(closed, [p])
    assert m['pnl_usd'] == 10.0 and m['pnl_pct'] == 1.0 and m['parts_n'] == 1 and m['exit_pnl_pct'] == 0.0
    assert tmm.merge_real_parts(closed, []) is closed


def test_open_parts_rows_and_stats_no_double_count():
    import importlib
    tmm = importlib.import_module(_tm().TM.__module__)
    p = tmm.real_part_row('LONG', 100.0, 5.0, 102.0, 50, fee_pct=0.0, t=10)
    rows = tmm.part_rows_of({'XUSDT': {'side': 'LONG', 'entry_price': 100.0, 'opened_at': 1,
                                       'real_parts': [p]}}, False)
    assert len(rows) == 1 and rows[0]['partial'] and rows[0]['pnl_usd'] == 10.0
    sp = {'net_usd': 3.0, 'fee_usd': 0.1, 'gross_usd': 3.1, 'pct': 50, 'px': 101, 't': 5}
    srows = tmm.part_rows_of({'YUSDT': {'side': 'LONG', 'entry_price': 100.0, 'paper_parts': [sp]}}, True)
    assert srows[0]['paper_result']['net_usd'] == 3.0
    closed = [{'pnl_usd': -4.0, 'pnl_pct': -1.0}]
    st = tmm.closed_stats(closed, rows)
    # частина: $ у P&L, але НЕ угода (N / W / L не рахує)
    assert st['total_closed'] == 1 and st['wins'] == 0 and st['losses'] == 1
    assert st['total_pnl_usd'] == 6.0 and st['partial_n'] == 1 and st['partial_usd'] == 10.0
    assert st['profit_factor'] == 2.5
    assert tmm.closed_stats(closed)['total_pnl_usd'] == -4.0


def test_paper_funding_not_twice():
    import importlib
    tmm = importlib.import_module(_tm().TM.__module__)
    f = tmm.paper_funding_step
    st = {'next_t': 1000.0, 'rate': 0.0001}
    s1, at, st = f(st, 0.0002, 1000.0, 1004.0, 1.0)      # тікер ще віддає СТАРИЙ час
    assert s1 == 0.0001 and at == 1000.0
    s2, _, st = f(st, 0.0002, 1000.0, 1016.0, 1.0)       # кейс LTCUSDT 00:00:04 / 00:00:16
    assert s2 is None
    s3, _, st = f(st, 0.0003, 29800.0, 1030.0, 1.0)      # новий момент — без розрахунку
    assert s3 is None and st['next_t'] == 29800.0
    s4, at4, st = f(st, 0.0003, 29800.0, 29801.0, 1.0)
    assert s4 == 0.0003 and at4 == 29800.0


def test_ai_block_antiflood_by_essence():
    import test_ai_signals as ta
    A = ta.A
    assert A.block_sig('R 0.61 < 1.3') == A.block_sig('R 0.6 < 1.3')
    assert A.block_sig('чекаємо новий VOB 5m (3 / 90 хв)') == A.block_sig('чекаємо новий VOB 5m (4 / 90 хв)')
    assert A.block_sig('R 0.6 < 1.3') != A.block_sig('впевненість 24 < 40')


def test_ui_header_two_rows_parts_and_logo():
    css = _src('infosite/css/style.css')
    assert '.iw-head .iw-dec{order:2;flex:1 1 100%' in css and '.iw-head .tv-ohlc{order:1}' in css
    app = _src('infosite/js/app.js')
    assert 'function decParts' in app and 'iw-dec-why' in app
    rm = app[app.index('function qmRoadmap'):app.index('var QM_TF_SEC')]
    assert 'TP2 · ' not in rm
    sm = _src('templates/smart_money.html')
    assert 'function tmPartRowsHTML' in sm and "tmPartRowsHTML(closedParts, false)" in sm
    assert "tmPartRowsHTML(d.shadow_closed_parts, true)" in sm and 'st.partial_n' in sm
    assert '<th>TP2</th>' not in sm[sm.index('qm-tbody') - 900:sm.index('qm-tbody')]
    js = _src('static/js/vsv-logo.js')
    assert 'vsv_logo_variant' in js and '/info/img/logo-' in js
    for p in ('templates/base.html', 'web/admin_pages.py', 'web/auth.py'):
        assert 'vsv-logo.js' in _src(p), p
    assert 'vsv-logo-pop' in _src('static/css/vsv-theme.css')


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK', k)
            except Exception:
                fails += 1
                import traceback; traceback.print_exc(); print('FAIL', k)
    raise SystemExit(1 if fails else 0)
