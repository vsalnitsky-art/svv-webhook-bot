"""🧠 30.12: ШІ веде вхід — повна картина, усі тіні, банери."""
import os, ast, importlib.util, sys
R = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    sp = importlib.util.spec_from_file_location('detection.' + name, os.path.join(R, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(sp)
    sys.modules['detection.' + name] = m
    sp.loader.exec_module(m)
    return m


M = _load('ai_memory')


def test_ctx_feat_values():
    f = M.ctx_feat('LONG', 'E3', dec_side='LONG', dec_p=80, ctx_n=3,
                   ctx_parts={'trend4h': True, 'ema200': False}, btc4=2.0, rdns=40,
                   vob_side='SHORT', flip=True)
    assert abs(f['x_dec'] - 0.8) < 1e-9
    assert f['x_ctx'] == 1.0 and f['x_t4'] == 1.0 and f['x_e200'] == 0.0
    assert abs(f['x_btc4'] - 1.0) < 1e-9 and abs(f['x_rdns'] - 0.4) < 1e-9
    assert f['x_vob'] == 0.0 and f['x_flip'] == 1.0 and f['x_e3'] == 1.0 and f['x_e1'] == 0.0
    s = M.ctx_feat('SHORT', dec_side='LONG', dec_p=80)
    assert abs(s['x_dec'] - 0.2) < 1e-9
    assert M.ctx_feat('X') == {}


def test_banners_feat():
    b = M.banners_feat('LONG', {'new': 'LONG', 'dec': 'SHORT', 'rdy': 'FLAT', 'ctr': 'OFF'})
    assert b['x_b_new'] == 1.0 and b['x_b_dec'] == 0.0
    assert all(k in M.CTX_SET for k in b)


def test_missing_ctx_penalty_same_in_both_knn():
    pool = []
    for i in range(80):
        f = {'a': 0.5, 'b': 0.5, 'c': 0.5, 'd': 0.5}
        if i % 2:
            f['x_dec'] = 0.9
        pool.append({'side': 'LONG', 'feat': f, 'r': 1.0 if i % 2 else -1.0,
                     'res': 'win' if i % 2 else 'loss', 'kind': 'entry', 'done': True})
    q = {'a': 0.5, 'b': 0.5, 'c': 0.5, 'd': 0.5, 'x_dec': 0.9}
    a = M.knn(q, 'LONG', pool)
    try:
        import numpy  # noqa
    except Exception:
        return
    b = M.knn_fast(q, 'LONG', M.knn_index(pool))
    assert b and abs((a.get('exp_r') or 0) - (b.get('exp_r') or 0)) < 1e-6
    assert (a.get('exp_r') or 0) > 0          # випадки з тим самим контекстом ближчі


def _case(t, v, r):
    return {'kind': 'entry', 'done': True, 't': t, 'verdict': v, 'r': r}


def test_lead_stats_proven():
    cases = []
    for i in range(100):
        cases.append(_case(i, 'b|o', 1.0))      # відкрив би лише ШІ — плюс
        cases.append(_case(i + 0.5, 'o|b', -1.0))   # лише правила — мінус
    st = M.lead_stats(cases)
    assert st['dis_n'] == 200 and st['gain_r'] > 0 and st['proven']
    assert M.lead_active('auto', {'lead': st}) and not M.lead_active('shadow', {'lead': st})
    assert M.lead_active('on', {}) and not M.lead_active('auto', {})
    few = M.lead_stats(cases[:20])
    assert not few['proven']


def test_shadow_case_kinds():
    assert M.shadow_case('thesis', {'done': True, 'k': 'X|1', 'S': 'BTCUSDT', 'side': 'LONG',
                                    't': 1, 'conf': {'res': 'win', 'r': 1.5}})['key'].startswith('h|')
    assert M.shadow_case('xsh', {'symbol': 'ETHUSDT', 'side': 'SHORT', 't0': 5, 'fact': 0.4,
                                 'book': 'paper'})['key'].startswith('z|')
    assert M.shadow_case('fund', {'symbol': 'A', 'side': 'LONG', 't': 1, 'res': 'win'})['key'].startswith('f|')
    assert M.shadow_case('pump', {'symbol': 'A', 'stage': 'exhaust', 't': 1, 'res': 'loss'})['side'] == 'SHORT'
    assert M.shadow_case('sdir', {'sym': 'A', 'dir': 'LONG', 't': 1, 'end': 'fire', 'last': 1.2})['key'].startswith('g|')
    assert M.shadow_case('fund', {'symbol': 'A'}) is None
    assert M.shadow_case('nope', {}) is None


def test_lead_block_lifts_advisory_keeps_protective():
    S = _load('ai_signals')
    sys.modules['detection.ai_memory'] = M
    s = dict(S.AI_DEFAULTS); s['enabled'] = True
    brain = {'ok': True}
    dec = {'recommended': 'SHORT', 'prob_short': 90, 'prob_long': 10}
    rule = S.ai_entry_block({}, 'LONG', s, brain, None, 0, [], None, 1e9, dec=dec,
                            mem={'verdict': 'take'})
    assert rule and 'Decision' in rule
    why, lifted = S.ai_entry_block_lead({}, 'LONG', s, brain, None, 0, [], None, 1e9,
                                        mem={'verdict': 'take'}, dec=dec)
    assert why == '' and lifted and lifted[0][0] == 'decision'
    why2, _ = S.ai_entry_block_lead({}, 'LONG', s, brain, None, 0, [], None, 1e9,
                                    mem={'verdict': 'skip', 'reason': 'x'})
    assert why2.startswith('🧠 ШІ')
    why3, _ = S.ai_entry_block_lead({}, 'LONG', s, {'ok': False}, None, 0, [], None, 1e9,
                                    mem={'verdict': 'take'})
    assert why3                                 # захисне (мозок графіка) не знімається


def test_defaults_and_migration_text():
    src = open(os.path.join(R, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    S = _load('ai_signals')
    d = S.AI_DEFAULTS
    assert d['brain_lead'] == 'auto' and d['flip_dec_guard'] is True
    assert d['dec_against_min'] == 65 and 'E3' in d['scenarios']
    assert 'lead_mig_3012' in src
    t = open(os.path.join(R, 'templates', 'smart_money.html'), encoding='utf-8').read()
    for x in ('id="aip-lead"', 'id="aip-flip-guard"', 'function _aipLeadHTML', 'brain_lead:', 'flip_note'):
        assert x in t, x


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); n += 1
    print('ok', n)
