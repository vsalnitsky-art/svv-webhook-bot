"""🔱 QM 13.12: вхід на РЕТЕСТІ QML за останніми VOB 15m + VOB 5m · тренд VSV-Trend
(проти → TP-1 ½ QML→точка 4) · до TP-1 угоду не супроводжуємо, після — трейл ШІ ·
контекст патерну в хронологію · SBR: TF по монеті і діапазон Score 1H."""
import ast
import os

import test_quasimodo_0712 as base
import test_qm_vob_entry_0912 as v

qm = base.qm
_HERE = os.path.dirname(os.path.abspath(__file__))
_d, _obs = v._d, v._obs


def _engine(papers, trend='SHORT'):
    eng = qm.QmEngine(db=None, md=None, get_universe=lambda: {}, notify=lambda t: None,
                      paper=lambda S, side, d: papers.append((S, side, d)) or 'opened',
                      log=lambda *a: None, trend=lambda: trend)
    eng.update_settings({'trade': False, 'paper': True, 'btc_gate': True, 'counter_trend': True})
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    return eng


def test_default_mode_is_retest():
    assert qm.settings_norm({})['entry_mode'] == 'retest'
    assert qm.entry_stages('retest') == ('retest', 'signal')
    assert qm.entry_stages('vob5') == ('signal',)


def test_decide_15m_is_priority():
    dc = qm.retest_entry_decide
    assert dc('SHORT', _obs('Bear', 1), _obs('Bear', 1))['state'] == 'ok'
    r = dc('SHORT', _obs('Bear', 1), _obs('Bull', 1))
    assert r['state'] == 'wait5' and r['q15'] == 'with'
    assert dc('SHORT', _obs('Bear', 1), None)['state'] == 'wait5'
    assert dc('SHORT', _obs('Bear', 1), _obs('Bear', 1, True))['state'] == 'wait5'   # 5m зламаний
    for o15 in (_obs('Bull', 1), None, _obs('Bear', 1, True)):
        assert dc('SHORT', o15, _obs('Bear', 1))['state'] == 'no15'
    assert dc('LONG', _obs('Bull', 1), _obs('Bull', 1))['state'] == 'ok'


def test_trend_adjust():
    lv = qm.entry_levels(_d(), 104.0)                     # SHORT: QML 105, точка 4 = 95
    w = qm.trend_adjust('SHORT', lv, 105.0, 'SHORT')
    assert w['trend'] == 'with' and w['tp1'] == 95.0 and w['tp1_kind'] == 'p4'
    a = qm.trend_adjust('SHORT', lv, 105.0, 'LONG')
    assert a['trend'] == 'against' and a['tp1'] == 100.0 and a['tp1_kind'] == 'mid'
    assert a['tp1_p4'] == 95.0 and a['rr1'] == round(4 / 7, 2)
    n = qm.trend_adjust('SHORT', lv, 105.0, 'FLAT')
    assert n['trend'] == 'none' and n['tp1'] == 95.0
    # ціна вже за серединою → лишаємо точку 4
    lv2 = qm.entry_levels(_d(), 99.0)
    assert qm.trend_adjust('SHORT', lv2, 105.0, 'LONG')['tp1'] == 95.0


def test_engine_enters_on_retest_only_with_both_vobs():
    papers = []
    eng = _engine(papers)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d(stage='retest')},
                  'YUSDT': {'src': 'wl', 'SHORT': dict(_d(stage='mss'), key='SHORT|200')}}
    eng._vob_obs15 = lambda S, p: _obs('Bear', 1)
    eng._vob_obs = lambda S, p: (_obs('Bull', 1), 104.0)      # 5m проти → чекаємо
    assert eng.entry_scan(20_000) == 0 and papers == []
    assert eng._v5['XUSDT|SHORT|100']['state'] == 'wait5'
    assert 'YUSDT|SHORT|200' not in eng._v5                    # MSS без ретесту — не кандидат
    eng._vob_obs = lambda S, p: (_obs('Bear', 1), 104.0)       # останній 5m став у бік
    assert eng.entry_scan(20_300) == 1 and len(papers) == 1
    d = papers[0][2]
    assert d['entry_by'] == 'retest' and d['trend'] == 'with' and d['tp1'] == 95.0
    assert eng.entry_scan(20_600) == 0 and len(papers) == 1    # один вхід на патерн
    en = eng._entered['XUSDT|SHORT|100']
    assert en['stage'] == 'retest' and en['mode'] == 'retest' and qm.entry_valid(en)


def test_engine_no15_does_not_enter_and_against_trend_moves_tp1():
    papers = []
    eng = _engine(papers, trend='LONG')
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d(stage='retest')}}
    eng._vob_obs15 = lambda S, p: _obs('Bull', 1)
    eng._vob_obs = lambda S, p: (_obs('Bear', 1), 104.0)
    assert eng.entry_scan(20_000) == 0 and eng._v5['XUSDT|SHORT|100']['state'] == 'no15'
    eng._vob_obs15 = lambda S, p: _obs('Bear', 1)
    assert eng.entry_scan(20_300) == 1
    d = papers[0][2]
    assert d['trend'] == 'against' and d['tp1'] == 100.0 and d['tp1_kind'] == 'mid'
    ctx = qm.trade_context('XUSDT', d, 'wl')
    assert ctx['mode'] == 'retest' and ctx['tp1'] == 100.0 and ctx['tp1_p4'] == 95.0
    assert ctx['trend'] == 'against' and ctx['q15'] == 'with'
    ev = qm.qm_journey(dict(ctx, times=dict(ctx['times'], retest=15_000, entry=20_300)))
    txt = ' '.join(e['detail'] for e in ev)
    assert 'ретест' in txt and 'ПРОТИ тренду' in txt and all(e['event'] == 'qm' for e in ev)


def test_tm_wiring():
    src = open(os.path.join(_HERE, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert src.count('_qm = (not _manual) and (not _ai) and self._qm_owned(pos)') == 2
    assert src.count('if _qm and self._qm_trail_tick(') == 2
    assert src.count('if pos.get(\'manual_mode\') or _ai or _qm or _sbk:') == 2   # 29.12: + 🚀 пробій
    assert "elif not _manual and not _qm and not _sbk:" in src
    assert src.count("'qm': pos.get('qm')") >= 3
    tree = ast.parse(src)
    fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_auto_locked'][0]
    assert '_qm_owned' in ast.unparse(fn)


def test_tm_qm_owned_and_trail_unit():
    import test_autosl_chain as ac
    TM = ac.TM
    assert TM._qm_owned({'qm': {'mode': 'retest'}})
    assert not TM._qm_owned({'qm': {'mode': 'vob5'}})
    assert not TM._qm_owned({'qm': {'mode': 'retest'}, 'manual_mode': True})
    assert TM.qm_trail_risk({'entry_price': 100.0, 'manual_tp1': 98.0}) == 2.0
    assert TM.qm_trail_risk({'entry_price': 100.0, 'manual_tp1': 99.95}) == 0.21


def test_sbr_score_range_and_per_coin_tfs():
    import test_sbr_signals as ts
    sb = ts.S
    s = {'score_1h_min': 90, 'score_1h_max': 100}
    assert sb.score_ok('1h', 95, s) and not sb.score_ok('1h', 80, s)
    # 21.12: 4H має власний діапазон (деф. 70…100), 15m — без діапазону
    assert not sb.score_ok('4h', 50, s) and sb.score_ok('4h', 75, s) and sb.score_ok('15m', 50, s)
    assert sb.score_range_of({'score_1h_min': 100, 'score_1h_max': 90}) == (90.0, 100.0)
    assert sb.score_range_of({}) == (0.0, 100.0)
    g = {'tg_tfs': ['1h', '4h'], 'tg_sym_tfs': {'BTCUSDT': ['4h']}}
    assert sb.tg_tfs_for(g, 'BTCUSDT') == ('4h',)
    assert sb.tg_tfs_for(g, 'ETHUSDT') == ('1h', '4h')


def test_site_decision_and_map():
    import test_qm_tg_shot_0712 as t
    ip = t.ip
    assert ip.qm_decision({'entry_ok': True, 'entered': {'trend': 'against'}})['state'] == 'exec'
    assert ip.qm_decision({'v5': {'state': 'wait5', 'why': 'x'}})['state'] == 'trigger'
    assert ip.qm_decision({'v5': {'state': 'no15'}})['state'] == 'notrade'
    assert ip.qm_decision({'stage': 'mss'})['state'] == 'retest'
    rows = [dict(_d(stage='retest'), symbol='XUSDT', entry_ok=False, history=[],
                 v5={'state': 'no15', 'why': 'x'}, gate='ok')]
    assert ip.qm_near_rows(rows, 20_000, prices={'XUSDT': 104.0}) == []     # no trade — не радимо
    rows[0]['v5'] = {'state': 'wait5', 'why': 'x'}
    out = ip.qm_near_rows(rows, 20_000, prices={'XUSDT': 104.0})
    assert out and out[0]['dec']['label'] == 'Очікуємо тригер VOB 5m'
    ctx = qm.trade_context('XUSDT', dict(_d(), entry=104.0, sl=111.0, tp2=90.0, entry_mode='retest'), 'wl')
    mp = ip.qm_map_from_ctx(ctx)
    assert mp['symbol'] == 'XUSDT' and mp['plan']['entry'] == 104.0 and mp['zone'] is None or mp['plan']
    app = open(os.path.join(_HERE, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    html = open(os.path.join(_HERE, 'infosite', 'index.html'), encoding='utf-8').read()
    assert '/api/info/qm-map' in app and '/api/info/decision' in app and 'data-layer="show_qm"' in app
    assert 'Рішення по входу' in html and 'можна входити' not in app
    assert ip.decision_view({'headline': 'LONG 83%', 'recommended': 'LONG', 'verdict': 'good',
                             'rationale': 'HTF LONG → підтверджують LONG'})['verdict_ua'] == 'СИЛЬНИЙ'


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK', k)
            except Exception as e:
                fails += 1
                import traceback; traceback.print_exc(); print('FAIL', k)
    raise SystemExit(1 if fails else 0)
