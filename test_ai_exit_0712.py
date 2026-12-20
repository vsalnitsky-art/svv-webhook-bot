"""🧱 Вихід ШІ 07.12 (аналіз «Smart Money Exit» + угоди MU / NBIS / SNXX):
X6 Structural Failure · 💸 прибуток ≥1R повністю віддано · заряд і навчання не
блокують підтверджений вихід · X3 від ATR · 📊 Historical Probability."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


B = _load('ai_brain')
S = _load('anomaly_scenarios')
SL = _load('ai_selflearn')
M = _load('ai_memory')
_HTML = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()

TF = 900
T0 = 1_800_000_000


def _bars(closes, lows=None, highs=None):
    out = []
    for i, c in enumerate(closes):
        lo = (lows or {}).get(i, c - 0.3)
        hi = (highs or {}).get(i, c + 0.3)
        out.append({'t': T0 + i * TF, 'o': c, 'h': hi, 'l': lo, 'c': c})
    return out


def _uptrend_then_break(reclaim=False):
    # 30 свічок угору з відкатом-свінгом на 20 (мінімум 105), далі пробій
    cl = [100 + i * 0.5 for i in range(20)]           # 100 … 109.5
    cl += [107, 106, 105.5, 106.5, 108, 109, 110, 111]  # свінг-мінімум ~105.5 (індекс 22)
    lows = {22: 105.0}
    cl += [111.5, 111, 110.5]                          # вхід тут
    cl += [104.0]                                      # пробій закриттям нижче 105
    cl += [106.0 if reclaim else 103.5]                # наступна свічка: повернула / ні
    return _bars(cl, lows=lows)


def test_x6_long_break_and_hold():
    b = _uptrend_then_break()
    opened = T0 + 29 * TF
    r = B.structure_failure('LONG', b, opened)
    assert r and abs(r['level'] - 105.0) < 1e-9 and r['close'] == 104.0, r


def test_x6_reclaim_is_not_failure():
    b = _uptrend_then_break(reclaim=True)
    assert B.structure_failure('LONG', b, T0 + 29 * TF) is None


def test_x6_break_before_entry_is_not_an_exit_event():
    b = _uptrend_then_break()
    assert B.structure_failure('LONG', b, T0 + 40 * TF) is None


def test_x6_short_mirror():
    b = _uptrend_then_break()
    mir = [{'t': x['t'], 'o': 300 - x['o'], 'h': 300 - x['l'], 'l': 300 - x['h'], 'c': 300 - x['c']} for x in b]
    r = B.structure_failure('SHORT', mir, T0 + 29 * TF)
    assert r and abs(r['level'] - 195.0) < 1e-9, r


def test_structure_is_protective_and_not_held_by_charge():
    m = B.exit_merge('LONG', {}, {}, 'all', None, 100.0,
                     charge={'pot': 90, 'min': 40}, structure={'level': 105, 'close': 104, 'confirm_close': 103.5})
    assert m['verdict'] == 'structure' and m['close'], m


def test_lost_profit_closes_case_nbis():
    pro = {'r_multiple': -1.166, 'peak_r': 1.235}
    m = B.exit_merge('LONG', {}, pro, 'confirmed', None, 100.0, charge={'pot': 90, 'min': 40})
    assert m['verdict'] == 'lost' and m['close'], m
    m2 = B.exit_merge('LONG', {}, {'r_multiple': 0.4, 'peak_r': 1.2}, 'confirmed', None, 100.0)
    assert m2['verdict'] != 'lost', m2


def test_charge_holds_only_soft_verdicts():
    assert B.CHARGE_HOLDABLE == ('close', 'time')
    m = B.exit_merge('LONG', {'ready': True, 'verdict': 'scenario'}, {}, 'confirmed', None, 100.0,
                     charge={'pot': 80, 'min': 40})
    assert m['verdict'] == 'scenario' and m['close'], m
    rev = {'close': True, 'reason': 'professional_reversal'}
    m = B.exit_merge('LONG', {}, rev, 'confirmed', None, 100.0, charge={'pot': 80, 'min': 40})
    assert m['verdict'] == 'reversal' and m['close'], m


def test_learning_never_holds_reversal_or_protective():
    assert 'reversal' not in SL.ADJUSTABLE and 'reversal' not in M.EXIT_ADJUSTABLE
    for v in ('structure', 'lost'):
        assert v in SL.PROTECTIVE and v not in M.EXIT_ADJUSTABLE


def test_x3_threshold_scales_with_atr():
    H = 3600
    now = T0 + 20 * H

    def it(ago, o4, d='up', role='continuation', conf=None):
        return {'t': now - ago, 'dir': d, 'role': role, 'kind': 'side', 'tf': '1h', 'o4': o4,
                'conf': conf, 'price': 100.0}
    items = [it(6 * H, 0.3), it(5 * H, 0.3), it(2 * H, None, d='dn', role='shift', conf=True)]
    # ATR 4% → поріг 1% → рух 0.3% — «без результату»
    r = next(x for x in S.match_exit(items, 'LONG', {'atr_pct': 4.0}, None, now) if x['key'] == 'X3')
    assert r['complete'], r
    # ATR 0.8% → поріг 0.2% → рух 0.3% уже результат
    r = next(x for x in S.match_exit(items, 'LONG', {'atr_pct': 0.8}, None, now) if x['key'] == 'X3')
    assert not r['complete'], r


def test_late_exit_and_why():
    # пік +1.55%, вихід −1.46% при ризику 1.25% (кейс NBIS) → запізно
    held = {'t': 1, 'r': 0.9, 'verdict': 'charged', 'why': '🌀 заряд Пружини 62 ≥ 40', 'n': 3}
    r = SL.exit_new('NBISUSDT', 'LONG', 'close', 100.0, T0, 1.25, 'ai_exit', -1.46, peak=1.55, held=held)
    assert r['late'] and r['late']['gave_pct'] > 50 and 'заряд' in r['late']['why'], r
    # після виходу ціна пішла проти → результат «запізно», а не «вчасно»
    bars = [{'t': T0 + 3600, 'o': 99, 'h': 99.5, 'l': 98.0, 'c': 98.2}]
    SL.exit_update(r, bars, T0 + 2 * 3600)
    assert r['done'] and r['res'] == 'late', r
    st = SL.learn([], [r])['exit']['close']
    assert st['late'] == 1 and st['late_why'] == {'charged': 1} and st['right'] == 0, st
    # пік < 1R — не «запізно»
    assert SL.exit_new('X', 'LONG', 'close', 100.0, T0, 2.0, '', 0.2, peak=1.0)['late'] is None
    # без свідчень — пояснення «свідчень не було»
    r2 = SL.exit_new('X', 'LONG', 'close', 100.0, T0, 1.0, '', -0.2, peak=1.5)
    assert 'не було' in r2['late']['why'], r2


def test_held_reason_only_in_profit():
    TM = None
    try:
        import types
        tm_src = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
        assert 'def ai_held_reason' in tm_src and 'in_profit' in tm_src and "'ai_exit_held': pos.get('ai_exit_held')" in tm_src
    finally:
        TM = None


def test_ui_icons_rules_and_hist_probability():
    assert "structure: '🧱'" in _HTML and "lost: '💸'" in _HTML
    assert 'function _aiHistP' in _HTML and '📊 історично' in _HTML
    assert 'function _aiLateWhy' in _HTML and '⏰ запізно' in _HTML
    assert any(x['key'] == 'X6' for x in S.CATALOG['exit'])
    assert any('X6' in r for r in B.RULES['exit'])


# ── 📦 ПРОТИЛЕЖНИЙ VOB 5m У ВІДКРИТІЙ УГОДІ (07.12, друга правка) ──
def _obs(typ='Bear', ft=T0 + 3600, breaker=False):
    return {'latest_ob': {'type': typ, 'formation_time': ft * 1000, 'top': 101.0, 'bottom': 100.5,
                          'breaker': breaker, 'ob_volume': 100, 'ob_high_volume': 70,
                          'ob_low_volume': 30}}


def test_opposite_vob_only_latest_counter_unbroken_after_entry():
    oa = T0
    r = B.opposite_vob('LONG', _obs('Bear'), oa, swing_length=5)
    assert r and r['side'] == 'SHORT' and r['level'] == 100.5 and r['vol_pct'] == 70.0, r
    assert B.opposite_vob('LONG', _obs('Bull'), oa) is None            # у бік угоди
    assert B.opposite_vob('LONG', _obs('Bear', breaker=True), oa) is None
    # блок, що висів на графіку ДО входу (видимість = ft + swing·5m ≤ входу) — не подія
    assert B.opposite_vob('LONG', _obs('Bear', ft=T0 - 3600), oa, swing_length=5) is None
    assert B.opposite_vob('SHORT', _obs('Bull'), oa)['side'] == 'LONG'
    assert B.opposite_vob('LONG', {'latest_ob': None}, oa) is None


def test_opposite_vob_closes_in_profit_and_is_evidence_otherwise():
    """20.12: протилежний VOB 5m більше НЕ свідчення для виходу (86 моментів: мав
    рацію 9 разів, помилився 24) — лише інформація в журналі / тіні."""
    assert B.OPP_VOB_AS_EVIDENCE is False
    ov = B.opposite_vob('LONG', _obs('Bear'), T0)
    m = B.exit_merge('LONG', {}, {'r_multiple': 0.6, 'peak_r': 0.8}, 'confirmed', None, 100.0, opp_vob=ov)
    assert m['verdict'] != 'opp_vob' and not m['close'] and not m['groups']['price'], m
    assert any('лише інформація' in n for n in m['notes'])
    m = B.exit_merge('LONG', {}, {'r_multiple': -0.2}, 'confirmed', None, 100.0, opp_vob=ov)
    assert m['verdict'] == 'none' and not m['groups']['price'], m
    # аномалії самі по собі (без ціни / прибутку) — лише «👁», а не вихід
    m = B.exit_merge('LONG', {'groups': {'anom': True}}, {'r_multiple': -0.2}, 'confirmed', None, 100.0,
                     opp_vob=ov)
    assert m['verdict'] == 'watch' and not m['close'], m
    # повернути як свідчення — одна константа
    B.OPP_VOB_AS_EVIDENCE = True
    try:
        m = B.exit_merge('LONG', {}, {'r_multiple': 0.6, 'peak_r': 0.8}, 'confirmed', None, 100.0, opp_vob=ov)
        assert m['verdict'] == 'opp_vob' and m['close']
    finally:
        B.OPP_VOB_AS_EVIDENCE = False
    assert 'opp_vob' in SL.ADJUSTABLE and 'opp_vob' in M.EXIT_ADJUSTABLE


def test_opposite_vob_moment_shadow_and_stats():
    risk = 1.0
    rec = SL.ovob_new('XUSDT', 'LONG', T0 + 600, 100.0, risk, 0.6, 0.6, {'bottom': 100.5, 'top': 101},
                      opened_at=T0)
    assert rec and rec['k'] == f'XUSDT|{T0 + 600}'
    bars = [{'t': (T0 + 3600) * 1000, 'o': 100, 'h': 100.3, 'l': 98.8, 'p': 99}]  # −1.2% проти
    assert SL.ovob_update(rec, bars, T0 + 7200) and rec['res'] == 'right'
    rec2 = SL.ovob_new('YUSDT', 'LONG', T0 + 600, 100.0, risk, 0.1, 0.1, {}, opened_at=T0)
    SL.ovob_update(rec2, [{'t': (T0 + 3600) * 1000, 'o': 100, 'h': 101.5, 'l': 99.8, 'p': 101}], T0 + 7200)
    assert rec2['res'] == 'false'
    rows = [rec, rec2]
    assert SL.ovob_close(rows, 'XUSDT', T0, -0.9, 'lost') == 1 and rec['trade_pnl'] == -0.9
    st = SL.ovob_stats(rows)
    assert st['n'] == 2 and st['right'] == 1 and st['false'] == 1 and st['right_pct'] == 50.0
    assert st['gain'] == 1.5 and st['n_profit'] == 1 and st['right_pct_profit'] == 100.0
    L = SL.learn([], [], None, ovob=rows)
    assert L['ovob']['right'] == 1


def test_opposite_vob_wired_into_tm_engine_and_ui():
    tm = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    ai = open(os.path.join(ROOT, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert 'opp_vob_check(symbol' in tm and 'opp_vob=ov' in tm and '_ai_note_opp_vob' in tm
    assert "'ai_opp_vob': pos.get('ai_opp_vob')" in tm
    assert 'def opp_vob_check(' in ai and 'def ovob_note(' in ai and "self._pro_fetch_bars(S, '5m', now)" in ai
    assert "'ovob': list(getattr(self, '_sl_ovob'" in ai
    assert "opp_vob: '📦'" in _HTML and 'function _aipOvobHTML(' in _HTML


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f()
                print('✓', k)
            except Exception as e:
                fails += 1
                print('✗', k, repr(e))
    print('OK' if not fails else f'FAIL {fails}')
    sys.exit(1 if fails else 0)
