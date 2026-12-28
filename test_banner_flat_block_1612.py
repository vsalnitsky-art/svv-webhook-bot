"""⚖ Головний банер без напрямку → угоди не відкриваємо (вимога 16.12)."""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _tm_cls():
    from detection.trade_manager import TradeManager
    return TradeManager


def test_pure_reason():
    TM = _tm_cls()
    assert TM.banner_flat_reason(True, 'FLAT', False)
    assert TM.banner_flat_reason(False, 'FLAT', False) == ''
    assert TM.banner_flat_reason(True, 'FLAT', True) == ''
    assert TM.banner_flat_reason(True, 'LONG', False) == ''
    assert TM.banner_flat_reason(True, None, False) == ''


def test_default_off_and_whitelisted():
    s = _src('detection/trade_manager.py')
    assert "'banner_flat_block': False" in s   # 28.12: дефолт ВИМК
    assert "'paper_always', 'banner_flat_block'" in s


def test_gate_in_both_open_nodes():
    s = _src('detection/trade_manager.py')
    tree = ast.parse(s)
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in ('_open_position', '_open_shadow'):
            if '_banner_flat_block' in ast.unparse(n):
                found.add(n.name)
    assert found == {'_open_position', '_open_shadow'}


def test_human_vs_auto():
    TM = _tm_cls()
    tm = TM.__new__(TM)
    tm._settings = {'banner_flat_block': True}
    import detection.spring_banner as sb
    orig = sb.lean_for
    sb.lean_for = lambda k: 'FLAT'
    try:
        assert tm._banner_flat_block('manual → TERM', True) == ''
        assert tm._banner_flat_block('ai', True)
        assert tm._banner_flat_block('qm → QMT', True) == ''          # 28.12: лише Пружини
        assert tm._banner_flat_block('vob_alert → Q4', False) == ''
        assert tm._banner_flat_block('manual → XSPR', False)
        tm._settings = {'banner_flat_block': False}
        assert tm._banner_flat_block('ai', True) == ''
        tm._settings = {'banner_flat_block': True}
        sb.lean_for = lambda k: 'SHORT'
        assert tm._banner_flat_block('ai', True) == ''
    finally:
        sb.lean_for = orig


def test_ui_toggle():
    h = _src('templates/smart_money.html')
    assert 'id="tm-banner-flat-block"' in h
    assert 'banner_flat_block: (document.getElementById' in h
    assert '_bf.checked = s.banner_flat_block === true' in h


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
            print('ok', k)
