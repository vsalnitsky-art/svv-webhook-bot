"""29.12: банер без даних = вигляд живої сторони · мітка WL/SCAN після назви монети."""
import os, re, importlib.util
R = os.path.dirname(os.path.abspath(__file__))
JS = open(os.path.join(R, 'infosite/js/app.js'), encoding='utf-8').read()
CSS = open(os.path.join(R, 'infosite/css/style.css'), encoding='utf-8').read()


def _fn(name):
    i = JS.index('function ' + name + '(')
    return JS[i:JS.index('\n  }', i)]


def test_stub_has_live_structure():
    f = _fn('spbStub')
    for k in ('spb-ready', 'spb-st', 'spb-bar', 'spb-grp'):
        assert k in f, k
    assert 'spb-skel' not in _fn('spbSkel')
    assert 'spbStub(' in _fn('spbSide')
    assert 'spb-empty' not in _fn('spbSide')


def test_src_tag_after_name():
    f = _fn('ppCoinCell')
    sig = f[f.index('pp-coin-sig'):f.index('pp-coin-name')]
    assert 'ppAiSrcTag' not in sig
    assert f.index('ppAiSrcTag') > f.index('pp-coin-name')
    assert 'justify-content:start' in CSS


def test_scan_side_always_present():
    spec = importlib.util.spec_from_file_location('sb', os.path.join(R, 'detection/spring_banner.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    src = m.sources(None, None)
    assert src and src[0][0] == 'scan' and src[0][2] is None
    v = m.view('scan', 'Binance', None, None)
    assert v['ok'] is False


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('OK')
