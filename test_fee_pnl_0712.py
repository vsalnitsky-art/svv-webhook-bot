"""💸 07.12 — кейс BZUSDT: LONG 91.74 → 92.58 (+0.92%) ×20 показувався як
−$1.74 / ROI −5.8%. Причина — комісія paper_fee_pct 0.6% / сторону (у 11×
більша за Bybit taker 0.055%). Комісія ВІДНІМАЄТЬСЯ (нетто = брутто − вхід − вихід)."""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def _tm():
    sys.path.insert(0, HERE)
    import detection.trade_manager as tm  # noqa
    return tm


def _src(p):
    return open(os.path.join(HERE, p), encoding='utf-8').read()


def test_bz_case_numbers():
    tm = _tm()
    margin = 30.0
    qty = margin * 20 / 91.74
    bad = tm.paper_position_now('LONG', 91.74, 92.58, {'qty': qty, 'lev': 20, 'fee_pct': 0.6})
    good = tm.paper_position_now('LONG', 91.74, 92.58, {'qty': qty, 'lev': 20, 'fee_pct': 0.055})
    # 0.6 «санітується» до тарифу Bybit — старі відкриті угоди теж рахуються вірно
    assert abs(bad['roi_pct'] - good['roi_pct']) < 1e-9
    assert good['net_usd'] > 0 and good['roi_pct'] > 0, good
    # комісія віднімається
    assert abs(good['net_usd'] - (good['gross_usd'] - good['fees_usd'])) < 1e-3
    assert 15 < good['roi_pct'] < 17, good['roi_pct']   # 18.3% брутто − 2.2% комісій


def test_sane_fee():
    tm = _tm()
    assert tm.fee_pct_sane(0.6) == 0.055
    assert tm.fee_pct_sane(0.06) == 0.06
    assert tm.fee_pct_sane('x') == 0.055 and tm.fee_pct_sane(-1) == 0.055
    assert tm.DEFAULT_SETTINGS['paper_fee_pct'] == 0.055
    r = tm.real_pnl_net('LONG', 100, 101, 1, 10, 0.6)
    assert r['fee_pct'] == 0.055


def test_migration_and_ui():
    s = _src('detection/trade_manager.py')
    body = s.split('def _load_settings')[1].split('\n    def ')[0]
    assert "fee_pct_migrated_v1" in body and 'FEE_PCT_BYBIT' in body
    assert "cfg['fee_pct_migrated_v1'] = True" in s
    h = _src('templates/smart_money.html')
    fn = h.split('function paperPnlCellHTML(p) {')[1].split('\n}\n')[0]
    assert '<b>${roi}</b>' in fn and 'рух ${pct}' in fn       # зверху нетто ROI, рух підписано
    assert 'id="tm-paper-fee" min="0" max="0.2"' in h
    a = _src('infosite/js/app.js')
    fn = a.split('function ppPnlCell(p) {')[1].split('\n  }\n')[0]
    assert "<b>' + roi + \"</b>" in fn and '<span>рух</span>' in fn


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('✓', k)
