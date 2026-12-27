"""Особистий поріг фандінгу таблиці Funding на інфосайті: зі знаком, деф. −1 %, тумблер (27.12)."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def _ip():
    return (ROOT / 'web' / 'info_portal.py').read_text(encoding='utf-8')


def _fns():
    src = _ip()
    ns = {}
    g = {'FUND_MIN_MAX': 10.0, 'FUND_THR_DFL': -1.0}
    for name in ('fund_thr_norm', 'fund_thr_filter'):
        m = re.search(r'^def %s\(.*?(?=^def |\Z)' % name, src, re.S | re.M)
        assert m, name
        exec(m.group(0), g, ns)
    for k in ns:
        ns[k].__globals__.update(ns)
    return ns


def test_norm_keeps_sign():
    n = _fns()['fund_thr_norm']
    assert n(-1) == -1.0 and n('-1,5') == -1.5 and n('−2') == -2.0
    assert n('abc') == -1.0 and n(None) == -1.0 and n(99) == 10.0 and n(-99) == -10.0


def test_filter_negative_threshold():
    f = _fns()['fund_thr_filter']
    rows = [{'symbol': 'A', 'rate': -0.2, 'fmax': -1.1}, {'symbol': 'B', 'rate': -0.9, 'fmax': -0.9},
            {'symbol': 'C', 'rate': -0.1, 'fmax': -1.0}, {'symbol': 'D', 'rate': 0.4, 'fmax': 1.2},
            {'symbol': 'E', 'rate': -1.3},                     # без максимуму → поточна
            {'symbol': 'F'}]
    assert [r['symbol'] for r in f(rows, -1)] == ['A', 'C', 'E']
    assert [r['symbol'] for r in f(rows, 1)] == ['D']
    assert len(f(rows, 0)) == len(rows)
    assert len(f(rows, -1, on=False)) == len(rows)


def test_screenshot_case_2712():
    """Скрін 27.12: поріг −1 → зникає лише DYM (макс −0.804), навіть з тіньовою угодою."""
    f = _fns()['fund_thr_filter']
    rows = [{'symbol': 'DYMUSDT', 'rate': -0.020, 'fmax': -0.804, 'trade': {'entry': 1.0}},
            {'symbol': 'SAHARAUSDT', 'rate': -0.983, 'fmax': -2.5, 'trade': {'entry': 1.0}},
            {'symbol': 'BIGTIMEUSDT', 'rate': -0.290, 'fmax': -2.0},
            {'symbol': 'IDUSDT', 'rate': -0.070, 'fmax': -0.99996}]   # показано «−1.000%»
    assert [r['symbol'] for r in f(rows, -1)] == ['SAHARAUSDT', 'BIGTIMEUSDT', 'IDUSDT']


def test_wired_defaults():
    src = _ip()
    assert "'fund_thr': fund_thr_norm(info.get('fund_thr', FUND_THR_DFL))" in src
    assert "'fund_thr_on': bool(info.get('fund_thr_on', True))" in src
    assert 'fund_thr_filter(rows, thr, thr_on)' in src
    html = (ROOT / 'infosite' / 'index.html').read_text(encoding='utf-8')
    assert 'id="fnd-min" value="-1"' in html and 'id="fnd-thr-on"' in html
    js = (ROOT / 'infosite' / 'js' / 'app.js').read_text(encoding='utf-8')
    assert 'fndThrToggle' in js and 'fund_thr_on' in js and 'min: -1, thrOn: true' in js
    # мінус більше не зникає: нормалізація без Math.abs
    css = (ROOT / 'infosite' / 'css' / 'style.css').read_text(encoding='utf-8')
    assert '.fnd-min.off{display:none}' in css      # тумблер вимкнено → лише тумблер
    m = re.search(r'function fndMinNorm\(v\) \{.*?\n  \}', js, re.S)
    assert m and 'Math.abs' not in m.group(0)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
