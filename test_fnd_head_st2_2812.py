"""28.12: заголовок Funding у загальному стилі · чипи «Стан» не обрізаються знизу."""
import os, re
R = os.path.dirname(os.path.abspath(__file__))
def _r(p): return open(os.path.join(R, p), encoding='utf-8').read()

def test_funding_head_like_other_cards():
    h = _r('infosite/index.html')
    head = h[h.index('id="fnd-head"'):h.index('id="fnd-acc-body"')]
    assert 'fnd-badge' not in head and 'h-ic' in head and 'fnd-t' in head

def test_state_chips_fit_two_rows():
    c = _r('infosite/css/style.css').replace(' ', '')
    m = re.search(r'#pp-open\.pp-st2\{[^}]*max-height:(\d+)px[^}]*padding:(\d+)px0', c)
    assert m
    chip = re.search(r'#pp-open\.pp-st2\.pp-st,#pp-open\.pp-st2\.pp-al\{[^}]*height:(\d+)px[^}]*margin:0!important', c)
    assert chip
    mh, pad, ch = int(m.group(1)), int(m.group(2)), int(chip.group(1))
    assert mh >= 2 * ch + 4 + 2 * pad

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f()
    print('OK')
