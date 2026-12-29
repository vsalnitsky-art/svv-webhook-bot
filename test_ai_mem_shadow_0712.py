"""🧠 Супер мозок 07.12: тіньові журнали (📊 розряд · 📦 VOB 5m · 🛑 стопи)
автоматично в пам'яті · мʼякий вихід у мінусі за досвідом пам'яті · база до
1 ГБ · k-NN за індексом (numpy) дає той самий результат.

Вимога: «Всі дані тіні, які є корисними для самовдосконалення і навчання супер
мозку ШІ також доповнюй автоматично в базу супер мозку» + «Розширь базу супер
мозку до 1 гігабайта. І відповідно обробку даних».

Запуск: python3 test_ai_mem_shadow_0712.py
"""
import importlib.util
import os
import random
import sys
import types

_ROOT = os.path.dirname(os.path.abspath(__file__))
if 'detection' not in sys.modules:
    _p = types.ModuleType('detection'); _p.__path__ = [os.path.join(_ROOT, 'detection')]
    sys.modules['detection'] = _p


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, rel))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m


M = _load('detection.ai_memory', 'detection/ai_memory.py')


def test_capacity_1gb():
    assert M.MEM_TARGET_MB == 4096 and M.MEM_MAX_MB == 4096   # 29.12: 1 ГБ → 4 ГБ
    assert M.LEARN_LIMIT >= 600000 and M.KNN_POOL >= 150000


def test_shadow_cases():
    d = M.case_from_dis({'key': 'A|LONG|v15|1', 'S': 'A', 'side': 'LONG', 'tf': 'v15', 't': 10,
                         'px': 1.0, 'last': 1.5, 'mfe': 2, 'mae': -1, 'done': True})
    assert d['kind'] == 'dis' and d['verdict'] == 'v15' and d['res'] == 'up' and d['r'] == 1.5
    assert M.case_from_dis({'key': 'x', 'done': False}) is None
    f = M.case_from_dis({'key': 'B', 'S': 'B', 'side': 'SHORT', 'tf': '1h', 't': 1, 'last': 2,
                         'false_t': 5, 'done': True})
    assert f['res'] == 'false'
    o = M.case_from_ovob({'k': 'A|1', 'S': 'A', 'side': 'LONG', 't': 1, 'res': 'right', 'done': True})
    assert o['kind'] == 'ovob' and o['res'] == 'right'
    s = M.case_from_sls({'k': 'A|1', 'S': 'A', 'side': 'LONG', 't': 1, 'done': True, 'stopped': False,
                         'pnl': 1.0})
    assert s['kind'] == 'stop' and s['res'] == 'kept'
    for c in (d, o, s):                  # колонка kind у БД — до 8 символів
        assert len(c['kind']) <= 8 and c['key'][1] == '|'
    L = M.learn([d, f, d])
    assert L['dis']['v15']['n'] == 2 and L['dis']['1h']['false_pct'] == 100.0


def test_loss_close_ok():
    ex = [{'kind': 'exit', 'done': True, 'verdict': 'scenario', 'r': -0.4,
           'res': 'right' if i < 10 else 'early'} for i in range(13)]
    L = M.learn(ex)
    ok, why = M.loss_close_ok(L, 'scenario')
    assert ok and 'вчасно' in why
    assert M.loss_close_ok(M.learn(ex[:8]), 'scenario')[0] is False      # мало досвіду
    bad = [dict(c, res='early') for c in ex]
    assert M.loss_close_ok(M.learn(bad), 'scenario')[0] is False


def test_knn_fast_matches_knn():
    try:
        import numpy  # noqa: F401
    except Exception:
        return
    rnd = random.Random(7)
    pool = []
    for i in range(400):
        f = {k: round(rnd.random(), 3) for k in ('charge', 'pot', 'prob', 'break', 'impulse', 'flow')}
        if i % 7 == 0:
            f.pop('flow')
        pool.append({'side': 'LONG' if i % 3 else 'SHORT', 'feat': f,
                     'res': rnd.choice(['win', 'loss', 'flat']), 'r': round(rnd.uniform(-1, 2), 2)})
    ix = M.knn_index(pool)
    for _ in range(20):
        q = {k: round(rnd.random(), 3) for k in ('charge', 'pot', 'prob', 'break', 'impulse', 'flow')}
        for sd in ('LONG', 'SHORT'):
            a, b = M.knn(q, sd, pool), M.knn_fast(q, sd, ix)
            assert a['ok'] == b['ok'] and abs((a['p_win'] or 0) - (b['p_win'] or 0)) < 1e-6, (a, b)
            assert abs((a['exp_r'] or 0) - (b['exp_r'] or 0)) < 1e-6


def test_wiring():
    sig = open(os.path.join(_ROOT, 'detection/ai_signals.py'), encoding='utf-8').read()
    assert 'case_from_dis(r)' in sig and 'case_from_ovob(r)' in sig and 'case_from_sls(r' in sig
    assert 'def _mem_shadow_sync' in sig and "name='ai-mem-learn'" in sig and 'knn_fast' in sig
    assert 'DIS_SHADOW_MAX = 2000' in sig
    tm = open(os.path.join(_ROOT, 'detection/trade_manager.py'), encoding='utf-8').read()
    assert "loss_close_ok(m['verdict'])" in tm
    pg = open(os.path.join(_ROOT, 'templates/smart_money.html'), encoding='utf-8').read()
    assert '_aipMemExtraHTML' in pg


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
