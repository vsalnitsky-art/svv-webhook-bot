"""29.12: «за N днів» і «Сховати суми» — у шапці Trade Manager за вкладками."""
import os
R = os.path.dirname(os.path.abspath(__file__))
def _r(p): return open(os.path.join(R, p), encoding='utf-8').read()

def test_slot_sits_right_after_tabs():
    h = _r('infosite/index.html')
    i = h.index('id="ut-tabs"'); j = h.index('id="ut-head-extra"'); k = h.index('acc-caret', i)
    assert i < j < k

def test_nodes_move_not_copied():
    s = _r('infosite/js/app.js')
    a = s.index('function ppHeadExtraDock(')
    body = s[a:s.index('\n  }\n', a)]
    assert '#pp-note' in body and '#pp-amt' in body and 'appendChild' in body
    assert 'ppHeadExtraDock(!!host)' in s
    # клік по ним не згортає Trade Manager
    assert 'e.target.closest("#ut-head-extra")) return;' in s
    # на вкладці «Налаштування» прихований
    assert 'cur !== "set"' in s

def test_assets_bumped():
    assert 'app.js?v=416' in _r('infosite/index.html')
    assert 'style.css?v=408' in _r('templates/base.html')

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f()
    print('OK')
