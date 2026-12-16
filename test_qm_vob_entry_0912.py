"""🔱 QM 09.12: вхід = сформований патерн (MSS) + новий VOB 5m у бік угоди.
R:R до входу НЕ вирішує (рахується на вході), тест відкривається на кожному вході."""
import test_quasimodo_0712 as base

qm = base.qm
qm.USE_TP2 = True   # 13.12: TP-2 у QM вимкнено; тут перевіряється старе правило цілей


def _d(side='SHORT', stage='signal'):
    return {'side': side, 'stage': stage, 'key': 'SHORT|100', 'head': {'t': 1, 'p': 110.0},
            'qml': 105.0, 'sl_plan': 111.0, 'atr': 1.0, 'tp1': 95.0, 'tgt_ext': 85.0,
            'times': {'potential': 1, 'sweep': 2, 'mss': 10_000}, 'score': 30, 'grade': 'C'}


def _obs(typ, ft, breaker=False):
    return {'latest_ob': {'type': typ, 'formation_time': ft, 'top': 104.0, 'bottom': 103.0,
                          'breaker': breaker}}


def test_vob_entry_check_states():
    c = qm.vob_entry_check
    assert c('SHORT', _obs('Bear', 10_000), 10_000, 8)['state'] == 'ok'
    assert c('SHORT', _obs('Bull', 10_000), 10_000, 8)['state'] == 'against'
    # блок, що з'явився ДО MSS, — не підтвердження
    assert c('SHORT', _obs('Bear', 5_000), 10_000, 8)['state'] == 'wait'
    assert c('SHORT', _obs('Bear', 10_000, True), 10_000, 8)['state'] == 'wait'
    assert c('SHORT', None, 10_000, 8)['state'] == 'wait'
    # час у мс (як у детекторі) теж розуміється
    assert c('SHORT', {'latest_ob': {'type': 'Bear', 'formation_time': 1_700_000_000_000}},
             1_700_000_000, 8)['state'] == 'ok'


def test_entry_levels_from_current_price():
    lv = qm.entry_levels(_d(), 104.0)
    assert lv['entry'] == 104.0 and lv['sl'] == 111.0 and lv['risk'] == 7.0
    assert lv['tp1'] == 95.0 and lv['tp2'] is not None and lv['rr1'] is not None
    assert qm.entry_levels(_d(), 112.0) is None          # ціна за головою — патерн зламано


def test_rr_does_not_decide():
    ok, why = qm.trade_gate({'side': 'SHORT', 'rr1': 0.2}, dict(qm.DEFAULTS, rr_basis='none', btc_gate=False))
    assert ok, why
    ok, _ = qm.trade_gate({'side': 'SHORT', 'rr1': 0.2}, dict(qm.DEFAULTS, btc_gate=False))
    assert not ok


def test_default_mode_and_norm():
    assert qm.settings_norm({})['entry_mode'] == 'retest'   # 13.12: деф. — ретест + VOB 15m/5m
    assert qm.settings_norm({'entry_mode': 'xx'})['entry_mode'] == 'retest'
    assert qm.settings_norm({'entry_mode': 'signal'})['entry_mode'] == 'signal'


def _engine(papers):
    eng = qm.QmEngine(db=None, md=None, get_universe=lambda: {}, notify=lambda t: None,
                      paper=lambda S, side, d: papers.append((S, side, d)) or 'opened',
                      log=lambda *a: None)
    eng.update_settings({'trade': False, 'paper': True, 'btc_gate': True, 'entry_mode': 'vob5', 'counter_trend': True})
    return eng


def test_engine_enters_on_vob_and_only_once():
    papers = []
    eng = _engine(papers)
    eng._btc_bias = 1                        # BTC проти SHORT — тест однаково відкривається
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d()}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs = lambda S, p: (_obs('Bear', 10_000), 104.0)
    assert eng.entry_scan(20_000) == 1
    assert len(papers) == 1 and papers[0][:2] == ('XUSDT', 'SHORT')
    d = papers[0][2]
    assert d['entry'] == 104.0 and d['sl'] == 111.0 and d['entry_by'] == 'vob5'
    assert eng.entry_scan(20_300) == 0 and len(papers) == 1        # один вхід на патерн
    rec = eng.shadow_rows()[-1]
    assert rec['entry_by'] == 'vob5' and rec['entry'] == 104.0 and rec['paper'] == 'opened'
    assert rec['gate_paper'] != 'ok'                                 # ворота лише записані
    row = eng.state()['rows'][0]
    assert row['entry_ok'] is True and row['lv']['entry'] == 104.0


def test_engine_waits_on_against_vob_and_ignores_detector_signal():
    papers = []
    eng = _engine(papers)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d()}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs = lambda S, p: (_obs('Bull', 10_000), 104.0)
    assert eng.entry_scan(20_000) == 0 and papers == []
    assert eng.state()['rows'][0]['v5']['state'] == 'wait'           # 10.12: останній проти → чекаємо НОВИЙ
    assert eng.state()['rows'][0]['entry_ok'] is False
    # детекторний «сигнал» (ретест + закриття) у режимі VOB 5m угод не відкриває
    eng._on_stage('XUSDT', 'wl', 'SHORT', dict(_d(), stage='signal', sig_t=20_000, entry=104.0,
                                               sl=111.0, risk=7.0, tgt=90.0), None, 20_000)
    assert papers == []


def test_only_a_fully_defined_pattern_waits_for_vob():
    papers = []
    eng = _engine(papers)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d(stage='retest')},
                  'YUSDT': {'src': 'wl', 'SHORT': _d(stage='mss')}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs = lambda S, p: (_obs('Bear', 10_000), 104.0)
    assert eng.entry_candidates() == [] and eng.entry_scan(20_000) == 0 and papers == []


def test_site_shows_only_real_entry_as_signal():
    import test_qm_tg_shot_0712 as t
    ip = t.ip
    rows = [dict(_d(), symbol='XUSDT', stage='signal', entry_ok=False, history=[]),
            dict(_d(), symbol='YUSDT', stage='retest', entry_ok=True,
                 entered={'t': 20_000}, lv={'entry': 104.0, 'sl': 111.0, 'risk': 7.0, 'tgt': 90.0,
                                              'tp1': 95.0, 'tp2': 90.0, 'tp2_kind': '2r',
                                              'risk_pct': 6.7}, history=[])]
    out = ip.qm_near_rows(rows, 20_100, prices={'XUSDT': 104.2, 'YUSDT': 104.2})
    st = {r['symbol']: r['stage'] for r in out}
    assert st.get('YUSDT') == 'signal' and st.get('XUSDT') != 'signal'
    new, _ = ip.qm_tg_new(out, {'init': True}, 20_100)
    assert [r['symbol'] for r in new] == ['YUSDT']


def test_legacy_mss_entry_is_not_an_entry_1012():
    """10.12 (кейс BTC LONG): вхід 09.12 зроблено вже на MSS — не «можна входити»,
    а новий вхід дозволено, коли патерн стане повністю сформованим."""
    assert qm.entry_valid({'t': 1, 'stage': 'signal'})
    assert not qm.entry_valid({'t': 1, 'lv': {}}) and not qm.entry_valid({'t': 1, 'stage': 'mss'})
    papers = []
    eng = _engine(papers)
    d = _d(stage='mss')
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': d}}
    eng._entered = {'XUSDT|SHORT|100': {'t': 15_000, 'price': 100.0, 'lv': {'entry': 100.0}}}
    row = eng.state()['rows'][0]
    assert row['entry_ok'] is False and row['stage'] == 'mss' and row['lv'].get('entry') != 100.0
    # _vob_enter без повного патерну не входить
    assert eng._vob_enter('XUSDT', 'wl', 'SHORT', d, {'vob': None}, 104.0, 20_000) is False


def test_entered_row_keeps_retest_in_history_1012():
    papers = []
    eng = _engine(papers)
    d = _d()
    d['times'] = dict(d['times'], retest=12_000, signal=13_000)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': d}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs = lambda S, p: (_obs('Bear', 10_000), 104.0)
    assert eng.entry_scan(20_000) == 1
    # наступний прохід без 15m «відкотив» етап на MSS — рядок лишається сигналом з ретестом
    eng._track['XUSDT']['SHORT'] = dict(_d(stage='mss'))
    row = eng.state()['rows'][0]
    assert row['entry_ok'] is True and row['stage'] == 'signal'
    assert 'retest' in [h['stage'] for h in row['history']]


# ── 10.12 (уточнення): останній VOB 5m на графіку + 15m як якість, інакше НОВИЙ VOB 5m ──
def test_decide_last_vob_and_15m_quality_1012():
    dc = qm.vob_entry_decide
    # останній VOB 5m у бік — вхід одразу, навіть якщо з'явився ДО MSS
    r = dc('SHORT', _obs('Bear', 1_000), _obs('Bear', 1_000), None, 8)
    assert r['state'] == 'ok' and r['mode'] == 'last' and r['q15'] == 'with'
    r = dc('SHORT', _obs('Bear', 1_000), _obs('Bull', 1_000), None, 8)
    assert r['state'] == 'ok' and r['q15'] == 'against'          # 15m не блокує
    r = dc('SHORT', _obs('Bear', 1_000), None, None, 8)
    assert r['state'] == 'ok' and r['q15'] == 'none'
    # останній 5m проти / зламаний / немає → чекаємо
    assert dc('SHORT', _obs('Bull', 1_000), _obs('Bear', 1_000), None, 8)['state'] == 'wait'
    assert dc('SHORT', _obs('Bear', 1_000, True), None, None, 8)['state'] == 'wait'
    assert dc('SHORT', None, None, None, 8)['state'] == 'wait'
    # очікування: лише НОВИЙ блок (видимий після wait_from)
    assert dc('SHORT', _obs('Bear', 1_000), None, 10_000, 8)['state'] == 'wait'
    assert dc('SHORT', _obs('Bull', 10_000), None, 10_000, 8)['state'] == 'against'
    r = dc('SHORT', _obs('Bear', 10_000), None, 10_000, 8)
    assert r['state'] == 'ok' and r['mode'] == 'new'


def test_engine_waits_for_new_vob_then_revalidates_1012():
    papers = []
    eng = _engine(papers)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d()}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs15 = lambda S, p: _obs('Bear', 1_000)
    # останній 5m проти → чекаємо
    eng._vob_obs = lambda S, p: (_obs('Bull', 1_000), 104.0)
    assert eng.entry_scan(20_000) == 0 and eng._vwait['XUSDT|SHORT|100'] == 20_000
    # старий блок у бік (той самий, що був) — не новий
    eng._vob_obs = lambda S, p: (_obs('Bear', 1_000), 104.0)
    assert eng.entry_scan(20_300) == 0
    # новий VOB 5m у бік → вхід
    eng._vob_obs = lambda S, p: (_obs('Bear', 20_000), 104.0)
    assert eng.entry_scan(23_000) == 1 and len(papers) == 1
    en = eng._entered['XUSDT|SHORT|100']
    assert en['mode'] == 'new' and en['q15'] == 'with' and 'XUSDT|SHORT|100' not in eng._vwait


def test_engine_drops_invalid_pattern_while_waiting_1012():
    papers = []
    eng = _engine(papers)
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': _d()}}
    eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
    eng._vob_obs15 = lambda S, p: None
    eng._vob_obs = lambda S, p: (_obs('Bull', 1_000), 104.0)
    eng.entry_scan(20_000)
    # ціна пройшла голову → патерн знято назавжди, новий VOB уже не відкриває
    eng._vob_obs = lambda S, p: (_obs('Bear', 20_000), 112.0)
    assert eng.entry_scan(23_000) == 0 and papers == []
    assert 'XUSDT|SHORT|100' in eng._gone and eng.entry_candidates() == []


if __name__ == '__main__':
    import sys
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK', k)
            except Exception as e:
                fails += 1; import traceback; traceback.print_exc(); print('FAIL', k)
    sys.exit(1 if fails else 0)

