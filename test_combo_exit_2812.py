"""28.12: кейс BNBUSDT SHORT — вихід «🔥→🧽» на −0.21% без підтвердження самого 🧽.
На 1178 випадках з експорту аномалій: підтвердження, взяте від 🔥, — далі розворот
лише в 28.8% (ціна йшла в бік угоди), 🧽 старшого TF поверх 🔥 — 17.2%,
підтверджений власною свічкою 🧽 — 54.2% (монетка)."""
import importlib.util, os, sys, types
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.modules.setdefault('detection', types.ModuleType('detection'))


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


A = _mod('detection.ai_signals', 'detection/ai_signals.py')
B = _mod('detection.ai_brain', 'detection/ai_brain.py')
T0 = 1798416000.0          # 28.12 00:00 UTC


def _bnb(absorb_o1=None):
    """Реальні рядки експорту BNB: 15m 🔥 00:00 (pre −1.0%, o1 +0.194) і 1h 🧽 00:00 (hint up)."""
    return [{'kind': 'climax', 'tf': '15m', 'bar_t': T0, 'ts': T0 + 902, 'bar_dir': 'dn',
             'pre_chg': -1.017, 'o1': 0.194, 'price': 463.48},
            {'kind': 'absorb', 'tf': '1h', 'bar_t': T0, 'ts': T0 + 3602, 'hint': 'up',
             'bar_dir': 'up', 'o1': absorb_o1, 'price': 464.55}]


def test_bnb_case_is_no_longer_a_confirmed_reversal():
    r = A.read_anomalies(_bnb(), T0 + 3660, None)
    assert not r['up']['combo_conf'], r['up']
    assert not [x for x in r['items'] if x['kind'] == 'combo'], 'старший 🧽 поверх 🔥 — та сама подія'


def test_absorb_after_climax_needs_its_own_confirmation():
    clx = {'kind': 'climax', 'tf': '15m', 'bar_t': T0, 'ts': T0 + 902, 'bar_dir': 'dn',
           'pre_chg': -1.017, 'o1': 0.194, 'price': 463.48}
    ab = {'kind': 'absorb', 'tf': '15m', 'bar_t': T0 + 900, 'ts': T0 + 1802, 'hint': 'up',
          'bar_dir': 'up', 'price': 464.0}
    r = A.read_anomalies([clx, dict(ab, o1=None)], T0 + 1900, None)
    assert [x for x in r['items'] if x['kind'] == 'combo'] and not r['up']['combo_conf']
    r2 = A.read_anomalies([clx, dict(ab, o1=0.2)], T0 + 2800, None)
    assert r2['up']['combo_conf']


def test_combo_does_not_close_a_losing_trade():
    assert 'combo' not in B.LOSS_HARD
    assert B.loss_gate('combo', -0.2)[0] is False and B.loss_gate('combo', 0.3)[0] is True
    assert 'combo' in B.PROTECTIVE      # у плюсі — як і раніше


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
