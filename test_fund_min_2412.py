"""Особистий поріг фандінгу для таблиці Funding на інфосайті (24.12)."""
import re, sys, types, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def _ip():
    src = (ROOT / 'web' / 'info_portal.py').read_text(encoding='utf-8')
    return src


def _fns():
    src = _ip()
    ns = {}
    for name in ('fund_min_norm', 'fund_min_filter'):
        m = re.search(r'^def %s\(.*?(?=^def |\Z)' % name, src, re.S | re.M)
        assert m, name
        exec(m.group(0), {'FUND_MIN_MAX': 10.0, 'math': __import__('math')}, ns)
    g = {'FUND_MIN_MAX': 10.0, 'math': __import__('math')}
    g.update(ns)
    for k in ns:
        ns[k].__globals__.update(g)
    return ns


def test_norm():
    n = _fns()['fund_min_norm']
    assert n(-1) == 1.0 and n('1,5') == 1.5 and n('abc') == 0
    assert n(None) == 0 and n(99) == 10.0 and n(float('nan')) == 0


def test_filter_threshold():
    f = _fns()['fund_min_filter']
    rows = [{'symbol': 'A', 'rate': -1.1}, {'symbol': 'B', 'rate': -0.9},
            {'symbol': 'C', 'rate': -1.0}, {'symbol': 'D', 'rate': 1.2},
            {'symbol': 'E', 'rate': -0.2, 'trade': {'entry': 1.0}},
            {'symbol': 'F'}]
    got = [r['symbol'] for r in f(rows, 1.0)]
    assert got == ['A', 'C', 'D', 'E'], got
    assert len(f(rows, 0)) == len(rows)


def test_wired():
    src = _ip()
    assert "'fund_min'" in src and "('fund_min', 'sec_signals')" in src.replace('"', "'") \
        or "('fund_min','sec_signals')" in src
    assert 'fund_min_filter(rows, fmin)' in src
    html = (ROOT / 'infosite' / 'index.html').read_text(encoding='utf-8')
    assert 'id="fnd-min"' in html
    js = (ROOT / 'infosite' / 'js' / 'app.js').read_text(encoding='utf-8')
    assert 'fndMinSave' in js and 'fund_min' in js


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
