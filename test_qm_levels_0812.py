"""🔱 QM 08.12 (друга правка): єдині рівні SL · TP1 · TP2, ворота в рядку, тест зі своїм
порогом R:R, рівні в угоді, TP2 у таблицях і на графіку, Score як у VSV SIGNALS.
Кейс WLFIUSDT: SHORT 0.007340 · SL 0.007598 · TP1 0.007080 → R:R до точки 4 ≈ 1.0 < 1.5."""
import os

import test_quasimodo_0712 as base
import test_qm_paper_labels_0712 as pl

qm = base.qm
qm.USE_TP2 = True   # 13.12: TP-2 у QM вимкнено; тут перевіряється старе правило цілей
ROOT = base.ROOT


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_tp2_always_beyond_tp1():
    # SHORT: вхід 100, ризик 2 → 2R = 96
    t = qm.pick_targets('SHORT', 100, 2, 98, 97)             # ext 1.5R < 2R → TP2 = 2R
    assert t['tp1'] == 98 and t['tp2'] == 96 and t['tp2_kind'] == '2r' and t['rr1'] == 1.0
    t = qm.pick_targets('SHORT', 100, 2, 97, 94)             # ext 3R → TP2 = 0.618
    assert t['tp2'] == 94 and t['tp2_kind'] == 'ext'
    t = qm.pick_targets('SHORT', 100, 2, 95, 92)             # точка 4 вже за 2R → TP2 = ext
    assert t['tp1'] == 95 and t['tp2'] == 92
    t = qm.pick_targets('LONG', 100, 2, 105, 108)            # дзеркало
    assert t['tp1'] == 105 and t['tp2'] == 108 and (t['tp2'] - t['tp1']) > 0
    t = qm.pick_targets('SHORT', 100, 2, 101, None)          # TP1 позаду входу → лише TP2
    assert t['tp1'] is None and t['tp2'] == 96


def test_plan_levels_signal_and_planned():
    d = qm.detect(base._first_signal_bars() if hasattr(base, '_first_signal_bars') else [], 'SHORT')
    if d and d.get('stage') == 'signal':
        lv = qm.plan_levels(d)
        assert lv['entry'] == d['entry'] and lv['sl'] == d['sl'] and not lv['planned']
        assert lv['tp2'] < lv['entry'] and (lv['tp1'] is None or lv['tp2'] < lv['tp1'])
    pr = {'stage': 'retest', 'side': 'SHORT', 'qml': 100.0, 'head': {'p': 103.0}, 'atr': 1.0, 'tp1': 98.0}
    lv = qm.plan_levels(pr)
    assert lv['planned'] and abs(lv['sl'] - 103.1) < 1e-9 and lv['tp1'] == 98.0
    assert qm.plan_levels(dict(pr, stage='sweep')) is None


def test_wlfi_gate_real_blocks_but_test_threshold_lets_it_open():
    d = {'side': 'SHORT', 'rr1': 1.01}
    assert not qm.trade_gate(d, qm.settings_norm({}))[0]                     # реальна: 1.5
    s = qm.settings_norm({})
    assert s['paper_min_rr'] == 1.0
    assert qm.trade_gate(d, dict(s, min_rr=s['paper_min_rr']))[0]           # тест: 1.0


def test_paper_uses_own_rr_threshold_and_logs_refusal():
    logs = []
    eng, now, papers = pl._eng()
    eng._log = lambda S, ev, det, side=None, extra=None: logs.append((ev, det))
    eng.update_settings({'trade': False, 'min_score': 0, 'min_rr': 9, 'paper_min_rr': 0})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    assert len(papers) == 1                      # реальну ворота відсікли, тест відкрито
    eng2, now2, papers2 = pl._eng()
    eng2._log = lambda S, ev, det, side=None, extra=None: logs.append((ev, det))
    eng2.update_settings({'trade': False, 'min_score': 0, 'min_rr': 9, 'paper_min_rr': 9})
    eng2.process('BTCUSDT', 'sprw', now2, need_ltf=False)
    assert papers2 == [] and any('тестову угоду не відкрито — ворота' in x[1] for x in logs)


def test_state_row_carries_levels_and_gate():
    eng, now, _ = pl._eng()
    eng.update_settings({'trade': False, 'min_score': 0, 'min_rr': 9})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    rows = [r for r in eng.state()['rows'] if r.get('lv')]
    assert rows and rows[0]['gate'] != 'ok' and 'R:R' in rows[0]['gate']


def test_register_sets_all_three_levels():
    calls = []

    class TM:
        _shadow_positions = {'BTCUSDT': {'side': 'SHORT', 'entry_price': 100.0, 'opened_at': 1.0, 'opened_by': 'qm → QMT'}}
        _positions = {}

        def update_manual_sl_tp(self, S, **kw):
            calls.append(kw)
            return {'ok': True}

    eng, now, _ = pl._eng()
    d = {'stage': 'signal', 'side': 'SHORT', 'entry': 100.0, 'sl': 102.0, 'tp1': 98.0, 'tgt_ext': 97.0,
         'head': {'p': 101.8}, 'atr': 1.0}
    eng._register(TM(), 'BTCUSDT', 'SHORT', d, True)
    kw = calls[0]
    assert kw['manual_sl'] == 102.0 and kw['manual_tp1'] == 98.0 and kw['manual_tp'] == 96.0
    assert kw['origin'] == 'auto' and kw['is_shadow'] is True


def test_site_skips_gated_rows_and_shows_tp2():
    from test_infosite_qm_0712 import _ip
    ip = _ip()
    r = {'symbol': 'WLFIUSDT', 'side': 'SHORT', 'stage': 'signal', 'gate': 'R:R до точки 4 = 1.01 < 1.5',
         'history': [{'stage': 'signal', 't': 1000.0}],
         'lv': {'entry': 0.00734, 'sl': 0.007598, 'tp1': 0.00708, 'tp2': 0.006824, 'tgt': 0.006824,
                'risk': 0.000258, 'risk_pct': 3.51, 'planned': False, 'rr1': 1.01}}
    assert ip.qm_near_rows([r], 1100.0, prices={'WLFIUSDT': 0.00736}) == []
    ok = dict(r, gate='ok')
    out = ip.qm_near_rows([ok], 1100.0, prices={'WLFIUSDT': 0.00736})
    assert out and out[0]['plan']['tp2'] == 0.006824 and out[0]['plan']['tp1'] == 0.00708
    app = _src('infosite/js/app.js')
    assert 'function qmScoreCell' in app and 'rec-score-ring' in app[app.index('function qmScoreCell'):]
    rm = app[app.index('function qmRoadmap'):app.index('var QM_TF_SEC')]
    # 13.12: TP2 у QM не використовується — ні лінії на карті, ні колонки
    assert 'TP2 · ' not in rm and 'tp2 = p.tp1' in rm
    html = _src('infosite/index.html')
    assert '<th>TP1</th><th>TP2</th>' not in html and '<th>TP1</th><th>Рішення по входу</th>' in html
    bot = _src('templates/smart_money.html')
    assert 'qm-paper-rr' in bot and 'paper_min_rr' in bot


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k)
