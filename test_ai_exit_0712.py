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


def test_ui_icons_rules_and_hist_probability():
    assert "structure: '🧱'" in _HTML and "lost: '💸'" in _HTML
    assert 'function _aiHistP' in _HTML and '📊 історично' in _HTML
    assert any(x['key'] == 'X6' for x in S.CATALOG['exit'])
    assert any('X6' in r for r in B.RULES['exit'])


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
