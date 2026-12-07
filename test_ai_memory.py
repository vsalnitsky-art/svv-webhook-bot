"""🧠 Супер мозок ШІ — пам'ять випадків (06.12).

Запуск: python3 test_ai_memory.py
"""
import importlib.util
import os
import sys
import tempfile
import types

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
_DBF = os.path.join(tempfile.mkdtemp(), 'mem.db')
os.environ['DATABASE_URL'] = 'sqlite:///' + _DBF
for n in ('pybit', 'pybit.unified_trading'):
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules['pybit.unified_trading'].HTTP = object
if 'detection' not in sys.modules:
    _pkg = types.ModuleType('detection'); _pkg.__path__ = [os.path.join(_ROOT, 'detection')]
    sys.modules['detection'] = _pkg


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, rel))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod); return mod


_lg = types.ModuleType('detection.activity_log'); _lg.log_activity = lambda *a, **k: None
sys.modules['detection.activity_log'] = _lg
M = _load('detection.ai_memory', 'detection/ai_memory.py')
A = _load('detection.ai_signals', 'detection/ai_signals.py')
NOW = 1_800_000_000.0


def _check(c, m):
    if not c:
        raise AssertionError(m)


def _e(cls, res, side='LONG', i=0, src='ai', scen=''):
    r = {'win': 1.5, 'loss': -1.0, 'flat': 0.1}[res]
    return {'kind': 'entry', 'symbol': f'C{i}USDT', 'side': side, 't': NOW + i * 7200, 'done': True,
            'res': res, 'r': r, 'block_cls': cls, 'src': src, 'scen': scen}


def _pool(cls, wins, losses, side='LONG', off=0, scen=''):
    return ([_e(cls, 'win', side, off + i, scen=scen) for i in range(wins)]
            + [_e(cls, 'loss', side, off + wins + i, scen=scen) for i in range(losses)])


def test_block_classes():
    _check(M.block_class('🏆🧠 мозок еталонів: схожі входи') == 'etalon', 'etalon')
    _check(M.block_class('🧩 банер VSV-Готовність без напрямку (⚖), а вхід SHORT') == 'rdy_flat', 'rdy_flat')
    _check(M.block_class('🧩 банер VSV-Готовність LONG, а вхід SHORT') == 'rdy_against', 'rdy_against')
    _check(M.block_class('відкрито угод ШІ 5 — ліміт 5') == 'limit', 'limit')
    _check(M.block_class('🎯 впевненість 30 < 40') == 'conf', 'conf')
    _check(M.block_class('') == '', 'empty')
    _check(not set(M.OVERRIDABLE) & set(M.NEVER), 'override ∩ protective = ∅')


def test_gate_override_only_when_blocked_points_were_better():
    base = _pool('', 12, 18, off=0)                # пройдені: 40% ✅
    bad = _pool('etalon', 30, 10, off=100)          # зарізані: 75% ✅ → ворота шкодять
    good = _pool('conf', 3, 37, off=300)            # зарізані: 7% → ворота рятують
    L = M.learn(base + bad + good)
    _check(L['gates']['etalon']['verdict'] == 'override', L['gates']['etalon'])
    _check(L['gates']['conf']['verdict'] == 'keep', L['gates']['conf'])
    ok, why = M.gate_override(L, 'etalon', 'LONG')
    _check(ok and "пам'ять" in why, why)
    _check(not M.gate_override(L, 'conf', 'LONG')[0], 'conf лишається')
    # захисні — ніколи, навіть із «кращим» результатом
    L2 = M.learn(base + _pool('limit', 35, 5, off=500))
    _check(L2['gates']['limit']['verdict'] == 'protective', 'limit protective')
    _check(not M.gate_override(L2, 'limit', 'LONG')[0], 'limit never')
    # мала вибірка → learning
    L3 = M.learn(base + _pool('retry', 10, 2, off=700))
    _check(L3['gates']['retry']['verdict'] == 'learning', 'learning')


def test_learned_entry_block_skips_harmful_gate_but_keeps_limits():
    L = M.learn(_pool('', 12, 18) + _pool('etalon', 30, 10, off=100))
    s = A.ai_settings_norm({'enabled': True, 'rdy_filter': 'off', 'min_conf': 0, 'max_open': 5})
    brain = {'ok': True, 'confidence': 60}
    eb = {'mature': True, 'verdict': 'skip', 'reason': 'ні'}
    plain = A.ai_entry_block({}, 'LONG', s, brain, eb, 0, [], None, NOW)
    _check('🏆🧠' in plain, plain)
    why, notes = A.ai_entry_block_learned({}, 'LONG', s, brain, eb, 0, [], None, NOW, learned=L)
    _check(why == '' and notes and notes[0][0] == 'etalon', (why, notes))
    why2, _ = A.ai_entry_block_learned({}, 'LONG', s, brain, eb, 5, [], None, NOW, learned=L)
    _check('ліміт' in why2, why2)
    # k-NN «за» перекриває мозок еталонів і без статистики воріт
    why3, notes3 = A.ai_entry_block_learned({}, 'LONG', s, brain, eb, 0, [], None, NOW,
                                            learned={}, knn_ok=True)
    _check(why3 == '' and 'k-NN' in notes3[0][1], notes3)


def test_scenario_edge_enables_disabled_scenario():
    L = M.learn(_pool('', 25, 10, scen='E3'))
    ok, why = M.scen_edge(L, 'E3', 'LONG')
    _check(ok and 'E3' in why, why)
    _check(not M.scen_edge(L, 'E3', 'SHORT')[0], 'інший бік — без переваги')
    L2 = M.learn(_pool('', 8, 30, scen='E1'))
    _check(not M.scen_edge(L2, 'E1', 'LONG')[0], 'збитковий сценарій не вмикається')


def test_exit_hold_by_bucket_and_never_protective():
    ex = ([{'kind': 'exit', 'verdict': 'close', 'done': True, 'res': 'early', 'r': -0.3}] * 18
          + [{'kind': 'exit', 'verdict': 'close', 'done': True, 'res': 'right', 'r': -0.3}] * 6
          + [{'kind': 'exit', 'verdict': 'close', 'done': True, 'res': 'right', 'r': 1.2}] * 24)
    L = M.learn(ex)
    _check(M.exit_hold(L, 'close', -0.3)[0], 'у мінусі close частіше зарано → тримаємо')
    _check(not M.exit_hold(L, 'close', 1.2)[0], 'у плюсі — вчасно → закриваємо')
    _check(not M.exit_hold(L, 'invalid', -0.3)[0], 'захисний — ніколи')


def test_no_duplicates():
    a = {'key': 'b|X|LONG|etalon|1', 'kind': 'entry', 'symbol': 'XUSDT', 'side': 'LONG', 't': NOW,
         'block_cls': 'etalon', 'src': 'backfill'}
    live = dict(a, key='e|XUSDT|LONG|E2|1', src='ai', t=NOW + 600)
    u = M.unique_cases([live, a, dict(a)])
    _check(len(u) == 1 and u[0]['src'] == 'ai', u)
    d = M.dedup_entries([dict(a, done=True, res='win', r=1.5), dict(live, done=True, res='loss', r=-1)])
    _check(len(d) == 1 and d[0]['src'] == 'ai', d)
    # той самий епізод → той самий ключ незалежно від порядку джерел
    ep = {'symbol': 'XUSDT', 'started_at': NOW, 'events': [
        {'t': NOW + 60, 'k': 'ai_block', 'side': 'LONG', 'reason': '🏆🧠 ні'},
        {'t': NOW + 120, 'k': 'ai_block', 'side': 'LONG', 'reason': '🏆🧠 ні'}]}
    pr = {'XUSDT': [(NOW + i * 600, 100 + i * 0.3) for i in range(40)]}
    c1 = M.backfill_cases([ep], pr)
    c2 = M.backfill_cases([ep, ep], pr)
    _check(len(c1) == 1 and [c['key'] for c in c1] == [c['key'] for c in c2], (c1, c2))
    _check(c1[0]['res'] == 'win', c1)
    _check(M.backfill_cases([ep], pr, skip_points={M.point_key('XUSDT', 'LONG', NOW + 60)}) == [],
           'точку вже записала тінь — епізод не дублює')


def test_db_roundtrip_and_upsert():
    from storage.db_models import Base, engine, AiMemoryCase
    Base.metadata.create_all(bind=engine, tables=[AiMemoryCase.__table__])
    from storage.db_operations import DBOperations
    db = DBOperations.__new__(DBOperations)        # без init_db (там міграції Postgres)
    c = M.case_from_entry({'k': 'XUSDT|LONG|E2|1', 'S': 'XUSDT', 'side': 'LONG', 'scen': 'E2', 't': NOW,
                           'px': 1.0, 'risk': 1.0, 'feat': {'charge': 0.7}, 'block': '🏆🧠 ні'},
                          {'score': 70, 'anoms': [{'kind': 'climax'}]})
    _check(db.ai_memory_write([c]) == 1, 'insert')
    _check(db.ai_memory_write([c]) == 1 and db.ai_memory_size()['rows'] == 1, 'повтор — без дубля')
    db.ai_memory_write([{'key': c['key'], 'update_only': True, 'done': True, 'res': 'win', 'r': 1.5,
                         'path': [[1, 1, 1, 1, 1]]}])
    db.ai_memory_write([{'key': 'e|NOPE', 'update_only': True, 'done': True, 'res': 'win'}])
    _check(db.ai_memory_size()['rows'] == 1, 'оновлення без випадку не створює обрубок')
    sl = db.ai_memory_slim()
    _check(sl[0]['res'] == 'win' and sl[0]['block_cls'] == 'etalon' and sl[0]['feat'] == {'charge': 0.7}, sl)
    _check(db.ai_memory_size()['bytes'] > 0, 'обсяг рахується')


def test_seed_file_is_valid_and_unique():
    path = os.path.join(_ROOT, 'storage', 'ai_memory_seed.json.gz')
    cases = M.load_seed(path)
    _check(len(cases) > 1000, len(cases))
    keys = [c['key'] for c in cases]
    _check(len(keys) == len(set(keys)), 'ключі унікальні')
    _check(len(M.unique_cases(cases)) == len(cases), 'точки не дублюються')
    L = M.learn(cases)
    _check(L['done'] > 500 and L['gates'], 'посівний файл навчає')


def test_prune_plan_keeps_trades_last():
    rows = [{'id': 1, 't': 1, 'done': True, 'res': 'flat', 'kind': 'entry', 'size': 100},
            {'id': 2, 't': 2, 'done': True, 'res': 'win', 'kind': 'entry', 'size': 100},
            {'id': 3, 't': 0, 'done': True, 'res': 'win', 'kind': 'trade', 'size': 100}]
    _check(M.prune_plan(rows, 300, 1000) == [], 'під стелею нічого')
    _check(M.prune_plan(rows, 300, 200)[0] == 1, 'спершу flat')


def test_knn_votes():
    pool = ([dict(_e('', 'win', 'LONG', i), feat={'a': 0.9, 'b': 0.9, 'c': 0.9, 'd': 0.9}) for i in range(40)]
            + [dict(_e('', 'loss', 'LONG', 50 + i), feat={'a': 0.1, 'b': 0.1, 'c': 0.1, 'd': 0.1}) for i in range(40)])
    k = M.knn({'a': 0.88, 'b': 0.9, 'c': 0.92, 'd': 0.9}, 'LONG', pool)
    _check(k['ok'] and k['p_win'] > 0.8 and M.knn_good(k), k)
    _check(not M.knn_good(M.knn({'a': 0.1, 'b': 0.1, 'c': 0.1, 'd': 0.1}, 'LONG', pool)), 'погані — ні')


def test_panel_renders_memory():
    """Панель ШІ малює блок пам'яті (реальний JS сторінки під node)."""
    import json, re, shutil, subprocess
    if not shutil.which('node'):
        return
    html = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    fn = html[html.index('const _AIM_VERD'):html.index('function _aipSelfLearnHTML(')]
    nm = re.search(r'const _AI_SCEN_NM = [^;]+;', html).group(0) + re.search(r'const _AI_EXV_NM = [^;]+;', html).group(0)
    L = M.learn(_pool('', 12, 18) + _pool('etalon', 30, 10, off=100))
    mv = M.memory_view(L, 5 * 1048576, 120)
    mv.update(enabled=True, overrides={'etalon': 2}, backfill={'state': 'done', 'cases': 120})
    out = subprocess.run(['node', '-e', nm + fn + 'process.stdout.write(_aipMemoryHTML(' + json.dumps(mv) + '))'],
                         capture_output=True, text=True, timeout=30)
    _check(out.returncode == 0, out.stderr)
    t = out.stdout
    _check('🧠 Супер мозок' in t and '5 МБ / 1024 МБ' in t and 'знято пам' in t and 'etalon ×2' in t, t[:400])
    for k in ('brain_mode', 'brain_all_scenarios'):
        _check(k in html and k in A.AI_DEFAULTS, k)


def test_scenario_edge_by_expectancy_not_breakeven_wr_0712():
    """07.12: сценарій із WR 36% і додатним R (є «flat») мозок вмикає;
    з тим самим WR, але від'ємним R — ні."""
    def mk(key, side, res_r):
        out = []
        for i, (res, r) in enumerate(res_r):
            out.append({'kind': 'entry', 'done': True, 'key': f'{key}{side}{i}', 'symbol': f'C{i}USDT',
                        'side': side, 'scen': key, 'res': res, 'r': r, 't': 1000 + i * 3600, 'src': 'live'})
        return out
    good = [('win', 1.5)] * 36 + [('flat', 0.3)] * 40 + [('loss', -1.0)] * 24
    bad = [('win', 1.5)] * 36 + [('loss', -1.0)] * 64
    L = M.learn(mk('E3', 'LONG', good) + mk('E3', 'SHORT', bad))
    _check(L['scen']['E3|LONG']['edge'] is True, L['scen']['E3|LONG'])
    _check(L['scen']['E3|SHORT']['edge'] is False, L['scen']['E3|SHORT'])
    _check(M.SCEN_MIN_WR <= 35, M.SCEN_MIN_WR)


if __name__ == '__main__':
    fs = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for f in fs:
        f()
        print('✓', f.__name__)
    print('OK', len(fs))
