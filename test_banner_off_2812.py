"""28.12: ворота «за банером» — вимкнені за замовчуванням і діють лише на угоди двох Пружин."""
import os, ast
ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    return open(os.path.join(ROOT, *p.split('/')), encoding='utf-8').read()


def _fn(src, name):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            n.decorator_list = []
            g = {}
            exec(compile(ast.Module([n], []), 'x', 'exec'), g)
            return g[name]


def test_spring_trade_scope():
    f = _fn(_src('detection/trade_manager.py'), 'spring_trade')
    assert f('ai') and f('ai · 🤪 SHORT 88%') and f('manual → XSPR') and f('manual → SPR')
    assert not f('qm → QMT') and not f('vob_alert → Q4') and not f('fund → FND') and not f('')


def test_defaults_off_with_migration():
    tm = _src('detection/trade_manager.py')
    assert "'banner_flat_block': False," in tm and "if not self.spring_trade(opened_by):" in tm
    assert "merged['banner_flat_block'] = False" in tm and "cfg['banner_flat_off_v1'] = True" in tm
    ai = _src('detection/ai_signals.py')
    assert "'banner_filter': 'off'," in ai and "s['banner_off_v1'] = True" in ai
    sc = _src('detection/smc_scanner.py')
    assert "def _spring_coin(self, S" in sc
    assert "if s.get('spbx_gate_enabled') and _sp_coin:" in sc
    assert "if s.get('spbw_gate_enabled') and _sp_coin and" in sc
    h = _src('templates/smart_money.html')
    assert '<option value="off">не враховувати</option><option value="smc_rdy">' in h
    assert "_bf.checked = s.banner_flat_block === true" in h


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
