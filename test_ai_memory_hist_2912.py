"""📥 29.12: історичні випадки пам'яті ШІ (прогін свічок бірж)."""
import ast
import gzip
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m = _load('ai_memory_t', 'detection/ai_memory.py')
REC = {'S': 'solusdt', 'side': 'LONG', 't': 1783469700, 'px': 80.6, 'scen': 'E2',
       'feat': {'charge': 0.3, 'pot': 0.1, 'prob': 0.5, 'lean': 0.0, 'break': 1.0, 'bad': None},
       'sh_res': 'win', 'sh_r': 1.5, 'sh_mfe': 2.0, 'sh_mae': -0.4, 'ob_risk': 1.1, 'charge': 29}


def test_hist_case_shape():
    c = m.hist_case(REC)
    assert c['kind'] == 'entry' and c['src'] == 'hist' and c['symbol'] == 'SOLUSDT'
    assert c['res'] == 'win' and c['r'] == 1.5 and c['done'] is True
    assert 'bad' not in c['feat'] and c['key'].startswith('hh|SOLUSDT|LONG|E2|')
    assert m.case_w(c) == m.HIST_W < m.ENTRY_W
    assert m.hist_case(dict(REC, sh_res=None)) is None
    assert m.hist_case(dict(REC, feat={})) is None
    assert m.hist_case(dict(REC, side='X')) is None
    print('hist_case OK')


def test_live_point_beats_hist():
    h = m.hist_case(REC)
    live = dict(h, key='e|x', src='ai')
    out = m.dedup_entries([h, live])
    assert len(out) == 1 and out[0]['src'] == 'ai'
    out = m.dedup_entries([live, h])
    assert len(out) == 1 and out[0]['src'] == 'ai'
    print('dedup OK')


def test_builder_roundtrip():
    tb = _load('bh', 'tools/build_ai_memory_hist.py')
    d = tempfile.mkdtemp()
    with open(os.path.join(d, 'SOLUSDT.json'), 'w') as f:
        json.dump([REC, REC, dict(REC, sh_res=None)], f)
    out = os.path.join(d, 'h.json.gz')
    tb.main(out, d)
    cases = m.load_seed(out)
    assert len(cases) == 1 and cases[0]['src'] == 'hist'
    print('builder OK')


def test_engine_loads_once_and_skips_live_points():
    src = open(os.path.join(ROOT, 'detection/ai_signals.py'), encoding='utf-8').read()
    assert "MEM_HIST_PATH" in src and "'ai_memory_hist_v1'" in src
    tree = ast.parse(src)
    fns = {n.name: ast.get_source_segment(src, n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    k = fns['_mem_hist_kick']
    assert "have.get('ver') == ver" in k and "_mem_bf.get('state')" in k
    r = fns['_mem_hist_run']
    assert 'point_key' in r and 'self._sl_entries' in r and 'ai_memory_write' in r
    assert 'self._mem_hist_kick()' in src
    html = open(os.path.join(ROOT, 'templates/smart_money.html'), encoding='utf-8').read()
    assert 'histTxt' in html and 'історія бірж' in html
    print('engine OK')


if __name__ == '__main__':
    test_hist_case_shape()
    test_live_point_beats_hist()
    test_builder_roundtrip()
    test_engine_loads_once_and_skips_live_points()
