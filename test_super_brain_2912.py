"""🧠 29.12: супермозок — головне рішення входу; база еталонів лише накопичує."""
import ast, importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location('detection.' + name, os.path.join(HERE, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(spec); sys.modules['detection.' + name] = m
    spec.loader.exec_module(m); return m


def _feat(x):
    return {'a': x, 'b': x, 'c': x, 'd': x, 'e': x}


def test_brain_verdict():
    m = _load('ai_memory')
    assert m.brain_verdict({'ok': False, 'n': 10})['verdict'] == 'learning'
    assert m.brain_verdict({'ok': True, 'n': 100, 'p_win': 0.5, 'exp_r': 0.3})['verdict'] == 'take'
    assert m.brain_verdict({'ok': True, 'n': 100, 'p_win': 0.5, 'exp_r': -0.2})['verdict'] == 'skip'
    assert m.brain_verdict({'ok': True, 'n': 100, 'p_win': 0.2, 'exp_r': 0.3})['verdict'] == 'skip'
    assert m.block_class('🧠 супермозок: схожі ...') == 'memory' and 'memory' in m.NEVER


def test_weights_and_merge():
    m = _load('ai_memory')
    ents = [{'kind': 'entry', 'symbol': f'S{i}', 'side': 'LONG', 't': i, 'done': True, 'res': 'loss',
             'r': -1.0, 'feat': _feat(0.6)} for i in range(70)]
    trade = {'kind': 'trade', 'symbol': 'BTC', 'side': 'LONG', 't': 1000, 'res': 'win', 'r': 2.0, 'feat': _feat(0.5)}
    et = m.etalon_cases([{'sym': 'BTC', 'side': 'LONG', 't': 1000, 'r': 2.0, 'feat': _feat(0.5)}], [])
    pool = m.pool_merge(ents, [trade], et)
    assert len(pool) == 71 and pool[-1]['kind'] == 'etalon'      # угода → один раз, як еталон
    assert m.case_w(pool[-1]) == m.ETALON_W > m.TRADE_W > m.ENTRY_W
    kn = m.knn(_feat(0.5), 'LONG', pool, k=30)
    assert kn['ok'] and kn['n_real'] == 1
    ix = m.knn_index(pool)
    if ix:
        kf = m.knn_fast(_feat(0.5), 'LONG', ix, k=30)
        assert abs(kf['p_win'] - kn['p_win']) < 1e-6 and kf['n_real'] == 1


def test_etalon_has_no_veto():
    src = open(os.path.join(HERE, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ai_entry_block')
    body = ast.get_source_segment(src, fn)
    assert '🏆🧠 мозок еталонів:' not in body and "'🧠 супермозок: '" in body
    assert "mem_gate" in src and 'pool_merge' in src and "r['mem_v']" in src
    html = open(os.path.join(HERE, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'aip-mem-gate' in html and '_aipMemVHTML(L.mem)' in html and '_aiMemCell(c.mem)' in html


def test_learn_mem_buckets():
    sl = _load('ai_selflearn')
    rows = [{'done': True, 'res': 'win', 'r': 1.5, 'scen': 'E1', 'side': 'LONG', 'mem_v': 'take'},
            {'done': True, 'res': 'loss', 'r': -1.0, 'scen': 'E1', 'side': 'LONG', 'mem_v': 'skip'}]
    L = sl.learn(rows, [], {})
    assert 'ALL|take' in L['mem'] and 'E1|skip' in L['mem']


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
