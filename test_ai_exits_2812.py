"""28.12: вихід ШІ за 5m-шляхами угод — structure / all у мінусі не закривають,
фіксація озброюється з 1%, «close» у плюсі лише після озброєння фіксації."""
import os, sys, importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))
def _load(n):
    sp = importlib.util.spec_from_file_location('t_' + n, os.path.join(ROOT, 'detection', n + '.py'))
    m = importlib.util.module_from_spec(sp); sys.modules['t_' + n] = m; sp.loader.exec_module(m); return m
B = _load('ai_brain')

def test_structure_and_all_do_not_close_in_minus():
    for v in ('structure', 'all', 'combo'):
        assert v not in B.LOSS_HARD
        assert B.loss_gate(v, -0.5)[0] is False
        assert B.loss_gate(v, 0.4)[0] is True
    for v in ('invalid', 'false_start', 'lost'):
        assert B.loss_gate(v, -0.5)[0] is True

def test_close_waits_for_profit_lock():
    assert B.early_close_gate('close', 0.4, 0.7, 1.0)[0] is False
    assert B.early_close_gate('close', 0.6, 1.2, 1.0)[0] is True
    assert B.early_close_gate('scenario', 0.4, 0.7, 1.0)[0] is True   # інші вердикти — як були
    assert B.early_close_gate('close', 0.4, 0.7, 1.0, on=False)[0] is True
    assert B.early_close_gate('close', -0.2, 0.3, 1.0)[0] is True     # мінус — справа loss_gate

def test_lock_arm_default_and_migration():
    src = open(os.path.join(ROOT, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert "'lock_arm_pct': 1.0" in src and 'lock_arm_v2' in src
    tm = open(os.path.join(ROOT, 'detection', 'trade_manager.py'), encoding='utf-8').read()
    assert 'early_close_gate' in tm and "lock_arm_pct', 0.8)" not in tm
    pg = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert "n('aip-lock-arm', 1.0)" in pg

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
