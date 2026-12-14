"""🔱 QM професійний (08.12): інвалідація з причинами, фільтри якості, ворота угоди,
цілі MPL → точка 4 → 0.618, супровід угод, ліквідність, пам'ять мозку, чиста таблиця."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qm', os.path.join(ROOT, 'detection', 'quasimodo.py'))
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)
qm.USE_TP2 = True   # 13.12: TP-2 у QM вимкнено; тут перевіряється старе правило цілей
spec2 = importlib.util.spec_from_file_location('tq', os.path.join(ROOT, 'test_quasimodo_0712.py'))
tq = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(tq)

_bars, _path, QM_SHORT, T0 = tq._bars, tq._path, tq.QM_SHORT, tq.T0


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_signal_levels_floor_and_targets():
    d = qm.detect(_bars(QM_SHORT), 'SHORT')
    assert d['stage'] == 'signal'
    a = d['atr']
    assert d['sl'] - d['entry'] >= qm.SL_MIN_ATR * a - 1e-9          # підлога стопу 1·ATR
    assert d['sl'] >= d['head']['p'] + qm.SL_BUF_ATR * a - 1e-9
    assert d['mpl'] < d['qml'] and d['tp1'] < d['mpl']                 # MPL (точка 2) вище точки 4
    assert abs(d['tgt_ext'] - (d['tp1'] - qm.EXT_K * (d['head']['p'] - d['tp1']))) < 1e-9
    tg = qm.trade_targets(d)
    assert tg['tp1'] == d['tp1'] and tg['tp2'] in (d['tgt_ext'], d['tgt'])
    for k in ('head_atr', 'bos_atr', 'trend_steps'):
        assert d.get(k) is not None, k
    assert set(d['parts']) == set(qm.W) and sum(qm.W.values()) == 100


def test_head_close_is_a_reasoned_break():
    cs = QM_SHORT[:-4] + _path([(109.9, 118, 4)])
    d = qm.detect(_bars(cs), 'SHORT')
    assert d is None or d['stage'] != 'signal'
    if d and d['stage'] == 'broken':
        assert d['why'] in ('head', 'head_close') and d['why_ua']


def test_runaway_and_reasons_text():
    # після MSS ціна пішла ще на цілу ногу вниз без ретесту → рух відбувся
    cs = _path([(80, 95, 30), (95, 90, 6), (90, 110, 10), (110, 100, 8), (100, 113, 6),
                (113, 96, 7), (96, 70, 10)])
    d = qm.detect(_bars(cs), 'SHORT')
    assert d is not None and d['stage'] in ('runaway', 'low_rr', 'expired')
    assert d['stage'] in qm.DEAD and d['why'] in qm.REASON_UA
    assert '{n}' not in d['why_ua']


def test_trade_gate_rr_btc_htf():
    d = {'side': 'SHORT', 'rr1': 1.2, 'htf': 1}
    s = dict(qm.DEFAULTS)
    ok, why = qm.trade_gate(d, s, 0)
    assert not ok and 'R:R' in why
    d['rr1'] = 2.0
    ok, why = qm.trade_gate(d, s, 1)
    assert not ok and 'BTC' in why                                        # BTC бичачий — SHORT ні
    ok, _ = qm.trade_gate(d, s, -1)
    assert ok
    ok, why = qm.trade_gate(dict(d, htf=-1), dict(s, htf_gate=True), -1)
    assert not ok and 'старший TF' in why


def test_manage_step_be_then_trail_never_widens():
    plan = {'entry': 100.0, 'mpl': 104.0, 'p4': 108.0, 'm': 'open'}
    st = qm.manage_step('LONG', plan, 104.5, 97.0)
    assert st['stage'] == 'be' and abs(st['sl'] - 100.0 * (1 + qm.BE_FEE_PCT / 100)) < 1e-9
    plan['m'] = 'be'
    st = qm.manage_step('LONG', plan, 109.0, 100.12, swing=106.0, atr_v=1.0)
    assert st['stage'] == 'trail' and abs(st['sl'] - 105.9) < 1e-9
    st = qm.manage_step('LONG', dict(plan, m='trail'), 109.0, 105.9, swing=103.0, atr_v=1.0)
    assert st['sl'] is None                                               # нижчий свінг — не розширюємо
    st = qm.manage_step('SHORT', {'entry': 100.0, 'mpl': 96.0, 'p4': 92.0, 'm': 'open'}, 95.0, 103.0)
    assert st['stage'] == 'be' and st['sl'] < 103.0


def test_time_stop_and_last_swing():
    plan = {'side': 'LONG', 'entry': 100.0, 'sl0': 98.0, 'opened_at': 1}
    assert qm.time_stop_due(plan, 48 * 3600 + 1, 100.5, 48 * 3600)            # 0.25R < 0.5R
    assert not qm.time_stop_due(plan, 48 * 3600 + 1, 101.5, 48 * 3600)        # 0.75R
    assert not qm.time_stop_due(plan, 3600, 100.5, 48 * 3600)
    cs = [10, 9, 8, 9, 10, 11, 10, 9.5, 10.5, 11]
    b = [{'t': T0 + i * 900, 'o': c, 'p': c, 'h': c + 0.1, 'l': c - 0.1} for i, c in enumerate(cs)]
    assert abs(qm.last_swing(b, 'LONG', 0) - 9.4) < 1e-9          # ОСТАННІЙ (вищий) мінімум


def test_liquidity_filter_drops_coin():
    b = [dict(x, v=1000) for x in _bars(QM_SHORT)]
    now = b[-1]['t'] / 1000 + 3600 + 5
    eng = tq.SigEngine(db=None, md=tq._MD(b), get_universe=lambda: {'X': 'wl'}, notify=lambda *a: None,
                      trade=lambda *a: 'sent', log=lambda *a: None)
    eng.process('X', 'wl', now, need_ltf=False)
    assert 'X' not in eng._track and eng._illiq.get('X') is not None
    eng.update_settings({'min_vol_usd': 0})
    eng.process('X', 'wl', now, need_ltf=False)
    assert 'X' in eng._track


def test_dead_pattern_logged_once_and_not_tracked():
    cs = _path([(80, 95, 30), (95, 90, 6), (90, 110, 10), (110, 100, 8), (100, 113, 6),
                (113, 96, 7), (96, 70, 10)])
    b = _bars(cs)
    now = b[-1]['t'] / 1000 + 3600 + 5
    eng = tq.SigEngine(db=None, md=tq._MD(b), get_universe=lambda: {'X': 'wl'}, notify=lambda *a: None,
                      trade=lambda *a: 'sent', log=lambda *a: None)
    eng.update_settings({'min_vol_usd': 0})
    for _ in range(3):
        eng.process('X', 'wl', now, need_ltf=False)
    dead = [p for p in eng._done if p.get('why')]
    assert len(dead) == 1 and dead[0]['why'] in qm.REASON_UA
    assert not (eng._track.get('X') or {}).get('SHORT')                  # відпрацьоване не висить
    assert any(c and c['kind'] == 'qm_x' for c in eng._mem_q)
    st = eng.stats()
    assert dead[0]['why'] in st['removed']


def test_gate_blocks_trade_and_shadow_records_it():
    b = tq._first_signal_bars()
    now = b[-1]['t'] / 1000 + 3600 + 5
    trades = []
    eng = tq.SigEngine(db=None, md=tq._MD(b), get_universe=lambda: {'BTCUSDT': 'wl'}, notify=lambda *a: None,
                      trade=lambda S, side, d: trades.append(S) or 'sent', log=lambda *a: None)
    eng.update_settings({'trade': True, 'min_score': 0, 'min_rr': 9.0, 'min_vol_usd': 0, 'paper': False})
    eng.process('BTCUSDT', 'wl', now, need_ltf=False)
    assert trades == []
    r = eng.shadow_rows()[0]
    assert r['gate'] != 'ok' and 'R:R' in r['gate'] and r['acted'] == 'gate'
    gs = qm.gate_stats([dict(r, done=True, res='win', r=2.0)])
    assert gs['cut'] and not gs['pass'].get('n')


def test_memory_has_pro_features():
    d = qm.detect(_bars(QM_SHORT), 'SHORT')
    rec = dict(qm.shadow_new(d, 'X', 'wl', T0), done=True, res='win', r=2.0)
    c = qm.memory_case(rec)
    for k in ('qm_head', 'qm_bos', 'qm_trend', 'qm_rr1', 'qm_btc', 'qm_vol'):
        assert k in c['feat'], k
    assert all(0 <= v <= 1 for v in c['feat'].values())


def test_hot_only_near_zone():
    assert qm.is_hot({'stage': 'retest'})
    assert qm.is_hot({'stage': 'mss', 'dist_atr': 1.0})
    assert not qm.is_hot({'stage': 'mss', 'dist_atr': 5.0})
    assert not qm.is_hot({'stage': 'sweep'})


def test_ui_hides_worked_out_and_wires_settings():
    sm = _src('templates/smart_money.html')
    assert "_QM_DONE = ['tp1', 'tgt', 'stop']" in sm and "let _qmDir = 'ok'" in sm
    for k in ('id="qm-removed"', 'id="qm-trades"', 'id="qm-min-rr"', 'id="qm-btc"', 'id="qm-minvol"',
              'id="qm-manage"', 'id="qm-hold"'):
        assert k in sm, k
    assert "'qm_time'" in sm and "'qm_time'" in _src('detection/trade_manager.py')
    assert 'qm_time:' in _src('infosite/js/app.js')
    ip = _src('web/info_portal.py')
    assert "QM_SL_MIN_ATR = 1.0" in ip and qm.SL_MIN_ATR == 1.0
    assert "('mss', 'retest', 'signal'):\n        return None" in ip


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('ok')
