"""🧭 27.12: контекст до сигналу — ворота входу ШІ за ситуацією ДО сигналу."""
import importlib.util, os, sys
H = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    sp = importlib.util.spec_from_file_location('detection.' + name, os.path.join(H, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(sp)
    sys.modules['detection.' + name] = m
    sp.loader.exec_module(m)
    return m


A = _load('ai_signals')
M = _load('ai_memory')
L = _load('ai_selflearn')
T0 = 1_797_000_000 // 14400 * 14400


def _bars(n, start, step):
    return [{'t': T0 + i * 3600, 'o': start + step * i, 'h': start + step * i + 0.5,
             'l': start + step * i - 0.5, 'p': start + step * i, 'v': 1} for i in range(n)]


def test_pre_context_downtrend_long_is_all_against():
    coin = _bars(260, 500, -1)           # монета падає
    btc = _bars(20, 100, -1)             # BTC падає
    c = A.pre_context('LONG', coin, btc)
    assert c['n'] == 3 and c['known'] == 3, c
    assert all(c['parts'].values())
    s = A.pre_context('SHORT', coin, btc)
    assert s['n'] == 0                   # SHORT за рухом


def test_pre_context_too_few_bars_is_none():
    assert A.pre_context('LONG', _bars(50, 100, 1), None) is None


def test_ctx_block_rules():
    s = dict(A.AI_DEFAULTS)
    hot = {'n': 3, 'known': 3, 'text': 'x'}
    calm = {'n': 0, 'known': 3, 'text': 'x'}
    assert A.ctx_block('E1', hot, s) == ''
    assert A.ctx_block('E1', calm, s).startswith('🧭 контекст')
    assert A.ctx_block('E2', calm, s) == ''
    assert A.ctx_block('E2', hot, s).startswith('🧭 контекст')
    assert A.ctx_block('E1', None, s) == ''                    # немає даних — не блокує
    assert A.ctx_block('E1', calm, dict(s, ctx_gate=False)) == ''
    assert M.block_class(A.ctx_block('E1', calm, s)) == 'context'
    assert 'context' in M.OVERRIDABLE


def test_entry_block_uses_context():
    s = dict(A.AI_DEFAULTS, banner_filter='off', min_conf=0, chase_btc_pct=0,
             loss_cooldown_min=0, btc_climax_h=0, burst_max=0, etalon_enabled=False)
    br = {'ok': True, 'confidence': 50}
    calm = {'n': 0, 'known': 3, 'text': 'x'}
    why = A.ai_entry_block({}, 'LONG', s, br, None, 0, [], None, 1e9, scen_key='E1', ctx=calm)
    assert why.startswith('🧭 контекст'), why
    why2 = A.ai_entry_block({}, 'LONG', s, br, None, 0, [], None, 1e9, scen_key='E1',
                            ctx={'n': 2, 'known': 3, 'text': 'x'})
    assert why2 == '', why2


def test_defaults_and_migration():
    d = A.ai_settings_norm({})
    assert d['ctx_gate'] is True and d['thesis_mode'] == 'off' and 'E1' in d['scenarios']
    old = A.ai_settings_norm({'scenarios': ['E2'], 'thesis_mode': 'auto', 'enabled': True})
    assert old['scenarios'] == ['E1', 'E2', 'E3'] and old['thesis_mode'] == 'off'
    kept = A.ai_settings_norm({'scenarios': ['E2'], 'thesis_mode': 'on', 'ctx_mig_2712': True, 'lead_mig_3012': True})
    assert kept['scenarios'] == ['E2'] and kept['thesis_mode'] == 'on'


def test_selflearn_ctx_bucket():
    rows = [{'done': True, 'res': 'win', 'r': 1.5, 'scen': 'E1', 'side': 'LONG', 'ctx_n': 3},
            {'done': True, 'res': 'loss', 'r': -1, 'scen': 'E2', 'side': 'LONG', 'ctx_n': 0}]
    out = L.learn(rows, [], {})
    assert out['ctx']['rev3']['n'] == 1 and out['ctx']['brk0']['n'] == 1


def test_ui_wiring():
    p = open(os.path.join(H, 'templates', 'smart_money.html'), encoding='utf-8').read()
    for k in ('id="aip-ctx"', 'id="aip-ctx-rev"', 'id="aip-ctx-brk"', 'function _aipCtxHTML',
              'ctx_gate: !!', '_aipCtxHTML(L.ctx)'):
        assert k in p, k
    src = open(os.path.join(H, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert 'ctx=cx' in src and "'context': self.pre_context(S, side, now)" in src


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v(); print('ok', k)
