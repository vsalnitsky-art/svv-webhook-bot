"""09.12: 📦 вхід ШІ лише після нового VOB 5m у бік угоди · TF Manual SL угод ШІ ·
QM у TG лише сигнал входу."""
import ast, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ai_signals import A  # модуль ai_signals без пакета

H = os.path.dirname(os.path.abspath(__file__))


def _obs(typ, ft, breaker=False):
    return {'latest_ob': {'type': typ, 'formation_time': ft, 'top': 10.2, 'bottom': 10.0,
                          'breaker': breaker}}


def test_gate_states():
    g = A.vob5_gate
    # 14.12: останній блок, видимий ДО готовності, уже в бік угоди → вхід одразу
    r0 = g('LONG', _obs('Bull', 1000), 5000, 5100, 8)
    assert r0['state'] == 'ok' and r0['vob']['last'] and 'останній' in r0['why']
    # останній старий блок ПРОТИ → чекаємо новий у бік угоди (не відкидаємо)
    assert g('SHORT', _obs('Bull', 1000), 5000, 5100, 8)['state'] == 'wait'
    # старий у бік, але зламаний → чекаємо
    assert g('LONG', _obs('Bull', 1000, True), 5000, 5100, 8)['state'] == 'wait'
    # новий у бік
    assert g('LONG', _obs('Bull', 3000), 5000, 5600, 8)['state'] == 'ok'     # 3000+2400 ≥ 5000
    # новий проти → хибний пробій
    r = g('SHORT', _obs('Bull', 3000), 5000, 5600, 8)
    assert r['state'] == 'against' and 'хибний' in r['why']
    # зламаний блок — не підтвердження
    assert g('LONG', _obs('Bull', 3000, True), 5000, 5600, 8)['state'] == 'wait'
    # мілісекунди (як віддає детектор)
    T = 1796800000
    ms = {'latest_ob': {'type': 'Bear', 'formation_time': (T - 600) * 1000, 'top': 1, 'bottom': 0.9}}
    assert g('SHORT', ms, T - 100, T + 2000, 8)['state'] == 'ok'
    # без блоку довше вікна → згасла
    assert g('LONG', None, 5000, 5000 + 5401, 8, 5400)['state'] == 'expired'


def test_defaults_and_norm():
    s = A.ai_settings_norm({})
    assert s['vob5_confirm'] is True and s['vob5_wait_min'] == 30
    # 14.12: збережений старий дефолт 90 → разово 30; свідомий вибір після правки — поважаємо
    assert A.ai_settings_norm({'vob5_wait_min': 90})['vob5_wait_min'] == 30
    assert A.ai_settings_norm({'vob5_wait_min': 90, 'vob5_wait_v2': True})['vob5_wait_min'] == 90
    s = A.ai_settings_norm({'vob5_confirm': False, 'vob5_wait_min': 5})
    assert s['vob5_confirm'] is False and s['vob5_wait_min'] == 10


def test_gate_sits_before_the_open_and_selflearn_counts_it():
    src = open(os.path.join(H, 'detection/ai_signals.py'), encoding='utf-8').read()
    i = src.index('def _try_signal(')
    body = src[i:src.index('\n    # ── 🏆 ЕТАЛОН', i)]
    assert body.index('_vob5_check') < body.index('tm.ai_open(')
    sl = open(os.path.join(H, 'detection/ai_selflearn.py'), encoding='utf-8').read()
    assert "'vob5': v5" in sl
    page = open(os.path.join(H, 'templates/smart_money.html'), encoding='utf-8').read()
    assert 'id="aip-vob5"' in page and '_aipVob5HTML' in page


def test_ai_trade_keeps_sl_timeframe():
    tm = open(os.path.join(H, 'detection/trade_manager.py'), encoding='utf-8').read()
    assert "pos['manual_sl_tf'] = sl_tf_tag(slbl)" in tm
    assert "pos['manual_sl_tf'] = ''" not in tm
    sys.path.insert(0, H)
    import importlib.util
    sp = importlib.util.spec_from_file_location('_tm_tag', os.path.join(H, 'detection/trade_manager.py'))
    # саме правило — чиста функція; перевіряємо підписи ШІ на тексті
    tree = ast.parse(tm)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'sl_tf_tag'][0]
    ns = {}
    exec(compile(ast.Module(body=[ast.parse('_SL_TF_RE = None').body[0], fn], type_ignores=[]), 'x', 'exec'), ns)
    f = ns['sl_tf_tag']
    assert f('ШІ · VOB 15m зона + буфер') == '15M'
    assert f('ШІ · 1H OB (1h)') == '1H'
    assert f('ШІ · 2.0% від входу') == '%'


def test_qm_tg_only_entry_signal():
    from test_infosite_qm_0712 import _ip
    ip = _ip()
    r = {'symbol': 'XUSDT', 'key': 'SHORT|1', 'side': 'SHORT', 'stage': 'retest'}
    _, st = ip.qm_tg_new([], {}, 1)
    new, st = ip.qm_tg_new([r], st, 2)
    assert new == []
    new, st = ip.qm_tg_new([dict(r, stage='signal')], st, 3)
    assert len(new) == 1


def test_qm_paper_gate_uses_whole_plan():
    import importlib.util
    sp = importlib.util.spec_from_file_location('_qm09', os.path.join(H, 'detection/quasimodo.py'))
    qm = importlib.util.module_from_spec(sp); sp.loader.exec_module(qm)
    s = dict(qm.DEFAULTS)
    # XRP 08.12: R:R до точки 4 = 0.54 → реальна ні; план ½·0.54 + ½·2.0 = 1.27 → тест так
    d = {'side': 'SHORT', 'rr1': 0.54, 'rr_plan': 1.27}
    assert not qm.trade_gate(d, s)[0]
    assert qm.trade_gate(d, dict(s, min_rr=s['paper_min_rr'], rr_basis='plan'))[0]
    ok, why = qm.trade_gate(dict(d, rr_plan=0.8), dict(s, min_rr=1.0, rr_basis='plan'))
    assert not ok and 'плану' in why
    src = open(os.path.join(H, 'detection/quasimodo.py'), encoding='utf-8').read()
    i = src.index('def _paper_try'); assert "rr_basis='plan'" in src[i:i + 4000]


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('✓', k)
            except Exception as e:
                fails += 1; print('✗', k, repr(e))
    print('FAIL', fails) if fails else print('OK')
    sys.exit(1 if fails else 0)
