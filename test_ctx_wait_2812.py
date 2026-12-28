"""⏳ 28.12: точка входу, відкладена воротами контексту, чекає сприятливих умов."""
import importlib.util, os, sys, ast
H = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    sp = importlib.util.spec_from_file_location('detection.' + name, os.path.join(H, 'detection', name + '.py'))
    m = importlib.util.module_from_spec(sp)
    sys.modules['detection.' + name] = m
    sp.loader.exec_module(m)
    return m


A = _load('ai_signals')
S0 = dict(A.AI_DEFAULTS)
SC = {'side': 'LONG', 'score': 80, 'scenario': {'key': 'E1', 'name': 'Розворот', 'last_t': 1000,
                                                'ready': True}}


def test_defaults_and_norm():
    assert S0['ctx_wait'] is True and S0['ctx_wait_min'] == 240 and S0['ctx_wait_run_r'] == 1.0
    n = A.ai_settings_norm({'ctx_wait': False, 'ctx_wait_min': 5, 'ctx_wait_run_r': 99})
    assert n['ctx_wait'] is False and n['ctx_wait_min'] == 10 and n['ctx_wait_run_r'] == 5.0


def test_wait_new_and_steps():
    w = A.ctx_wait_new('XUSDT', SC, 100.0, 98.0, 0.0, '🧭 контекст: …')
    assert w['side'] == 'LONG' and w['risk'] == 2.0 and w['best']['ready'] is True
    assert A.ctx_wait_step(w, 99.5, 600, S0) == ''                   # живе
    assert 'стоп' in A.ctx_wait_step(w, 97.9, 600, S0)               # стоп зачеплено
    assert 'не женемось' in A.ctx_wait_step(w, 102.1, 600, S0)       # втекла на 1R
    assert 'хв' in A.ctx_wait_step(w, 100.0, 241 * 60, S0)           # час вийшов
    br = {'scenario': {'key': 'E1', 'broken': 'зустрічна реакція'}}
    assert 'зламано' in A.ctx_wait_step(w, 100.0, 60, S0, br)
    other = {'scenario': {'key': 'E2', 'broken': 'x'}}
    assert A.ctx_wait_step(w, 100.0, 60, S0, other) == ''            # інший сценарій
    # стоп з неправильного боку не береться → ризик 1% ціни
    w2 = A.ctx_wait_new('XUSDT', SC, 100.0, 101.0, 0.0, 'x')
    assert w2['stop'] is None and w2['risk'] == 1.0


def _eng():
    e = A.AiEngine.__new__(A.AiEngine)
    e._stat = {}
    e.logs = []
    e._ai_log = lambda S, ev, txt, side=None: e.logs.append((ev, txt))
    return e


def test_engine_register_resume_drop():
    e = _eng()
    s = dict(S0, enabled=True)
    brain = {'plan': {'stop': 98.0}}
    e._ctxw_register('XUSDT', SC, brain, {'price': 100.0}, None, '🧭 контекст: x', 0.0, s)
    assert 'XUSDT' in e._ctxw and e.logs[-1][0] == 'signal'
    e._ctxw_register('XUSDT', SC, brain, {'price': 100.0}, None, '🧭 контекст: x', 30.0, s)
    assert len(e.logs) == 1                                         # без повторного рядка
    w = e._ctxw_resume('XUSDT', None, None, {'price': 99.8}, None, 60.0, s)
    assert w is not None and w['best']['scenario']['key'] == 'E1'
    assert e._ctxw_resume('XUSDT', None, None, {'price': 97.0}, None, 90.0, s) is None
    assert 'XUSDT' not in e._ctxw and e.logs[-1][0] == 'rejected'
    # знята точка не реєструється вдруге
    e._ctxw_register('XUSDT', SC, brain, {'price': 100.0}, None, '🧭 контекст: x', 120.0, s)
    assert 'XUSDT' not in e._ctxw


def test_shadow_both_sides_and_after_wait():
    e = _eng()
    e._dis_shadow = []
    e._dirty = False
    s = dict(S0, enabled=True)
    e._ctxw_register('XUSDT', SC, {'plan': {'stop': 98.0}}, {'price': 100.0}, None,
                     '🧭 контекст: x', 0.0, s)
    tf = {r['tf']: r for r in e._dis_shadow}
    assert tf['cwo']['side'] == 'LONG' and tf['cwf']['side'] == 'SHORT'
    assert tf['cwo']['px'] == tf['cwf']['px'] == 100.0 and tf['cwf']['scen'] == 'E1'
    e._cw_shadow_open('XUSDT', e._ctxw['XUSDT'], 99.5, 1800.0)
    d = [r for r in e._dis_shadow if r['tf'] == 'cwd'][0]
    assert d['side'] == 'LONG' and d['wait_min'] == 30
    for r in e._dis_shadow:
        A.dis_shadow_update(r, 101.0, [], 100000.0)
    st = A.vdir_stats(e._dis_shadow)
    assert st['cwo']['n'] == 1 and st['cwo']['avg_last'] > 0
    assert st['cwf']['avg_last'] < 0 and st['cwf_e1']['n'] == 1 and st['cwd']['n'] == 1


def test_wired():
    src = open(os.path.join(H, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert 'self._ctxw_register(S, sc_res, brain, rec, vw, why, now, s)' in src
    assert 'self._ctxw_resume(S, el, es, rec, vw, now, s)' in src
    assert "self._ctxw_drop(S, 'відкрито', now, log=False)" in src
    assert A.ctx_block('E1', {'n': 0, 'known': 3, 'text': 't'}, S0).startswith(A.CTX_WAIT_PREFIX)
    assert A.ctx_block('E2', {'n': 3, 'known': 3, 'text': 't'}, S0).startswith(A.CTX_WAIT_PREFIX)
    html = open(os.path.join(H, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'aip-ctx-wait' in html and 'ctx_wait_min' in html and 'v.cwf_e2' in html


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
    print('OK')
