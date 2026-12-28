"""🤖 Правила ШІ 07.12: етапи по черзі · E2 = закритий 1h-пробій · свіжість від
підтвердження · конфлікт напрямків · 🧭 ворота за банерами · аналітика.

Вимога: «Змінюй всі пункти» + «якщо SMC Forecast в LONG — угоди [SHORT] точно
не варті таких відкриттів (і навпаки), а якщо в рівновазі або не визначені —
орієнтуватись на 🧩 VSV-Готовність» + «Додай це в аналітику для вивчення».

Запуск: python3 test_ai_rules_0712.py
"""
import importlib.util
import os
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


S = _load('detection.anomaly_scenarios', 'detection/anomaly_scenarios.py')
_lg = types.ModuleType('detection.activity_log'); _lg.log_activity = lambda *a, **k: None
sys.modules['detection.activity_log'] = _lg
A = _load('detection.ai_signals', 'detection/ai_signals.py')
SL = _load('detection.ai_selflearn', 'detection/ai_selflearn.py')
M = _load('detection.ai_memory', 'detection/ai_memory.py')
_HTML = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()

NOW = 1_800_000_000.0
H = 3600


def _check(c, m):
    if not c:
        raise AssertionError(m)


def _e2(res):
    return [x for x in res if x['key'] == 'E2'][0]


def _dis(state, t=None, conf_t=None):
    return {'state': state, 't': t, 'conf_t': conf_t, 'edge': 100.0, 'note': ''}


def test_stages_are_strictly_sequential():
    st = [S._st('a', 'a', t=None), S._st('b', 'b', t=NOW - 10), S._st('c', 'c', t=NOW - 5)]
    r = S._finish('E1', S.ENTRY_NAMES, 'LONG', st, NOW, '', fresh_bars=2)
    _check(r['done'] == 0 and not st[1]['done'] and not st[2]['done'], r)
    st = [S._st('a', 'a', t=NOW - 10), S._st('b', 'b', t=NOW - 50)]
    r = S._finish('E1', S.ENTRY_NAMES, 'LONG', st, NOW, '', fresh_bars=2)
    _check(r['done'] == 1, 'етап, що стався раніше за попередній, не зараховується')


def test_e2_needs_a_closed_1h_breakout_not_a_spike():
    spike = [{'t': NOW - 600, 'kind': 'spike', 'role': 'start', 'dir': 'up', 'tf': '15m', 'conf': True}]
    ctx = {'charged': True, 'beyond': 'LONG', 'dis': {'LONG': _dis('none'), 'SHORT': _dis('none')}}
    e = _e2(S.match_entry(spike, 'LONG', ctx, None, NOW))
    _check(not e['ready'] and e['done'] == 1, 'сплеск без закритого пробою — не імпульс')


def test_e2_ready_from_confirmation_even_when_impulse_is_old():
    # пробій 3 год тому, підтвердження 30 хв тому → свіжо (раніше було «запізно»)
    ctx = {'charged': False, 'charged_since': NOW - 10 * H,
           'dis': {'LONG': _dis('confirmed', NOW - 3 * H, NOW - 1800), 'SHORT': _dis('none')}}
    e = _e2(S.match_entry([], 'LONG', ctx, None, NOW))
    _check(e['ready'], e)
    # заряд упав після вистрілу, але епізод заряду почався ДО імпульсу → етап є
    _check(e['stages'][0]['done'], e['stages'][0])
    # підтвердження 3 год тому → уже запізно
    ctx['dis']['LONG'].update(t=NOW - 4 * H, conf_t=NOW - 2 * H - 60)
    _check(_e2(S.match_entry([], 'LONG', ctx, None, NOW))['stale'], 'запізно')


def test_e2_false_start_breaks_and_both_sides_cannot_be_ready():
    ctx = {'charged': True, 'dis': {'LONG': _dis('false', NOW - 3 * H), 'SHORT': _dis('none')}}
    e = _e2(S.match_entry([], 'LONG', ctx, None, NOW))
    _check(e['broken'], e)
    ctx = {'charged': True, 'dis': {'LONG': _dis('confirmed', NOW - 2 * H, NOW - 600),
                                    'SHORT': _dis('none')}}
    _check(_e2(S.match_entry([], 'LONG', ctx, None, NOW))['ready'], 'LONG готовий')
    _check(not _e2(S.match_entry([], 'SHORT', ctx, None, NOW))['ready'], 'SHORT — ні')


def test_discharge_walk_reports_confirmation_time():
    bars = [{'t': int((NOW - (40 - i) * H) * 1000), 'o': 95, 'h': 96, 'l': 94, 'p': 95} for i in range(30)]
    bars[-2].update(p=101, h=102)
    bars[-1].update(p=102, h=103)
    d = A.discharge_state(bars, 'LONG', live_price=103, need=1)
    _check(d['state'] == 'confirmed' and d['conf_t'] == A._bar_sec(bars[-1]) + 3600, d)


def test_conflict_when_both_sides_ready():
    r = {'veto': '', 'scenario': {'ready': True, 'broken': ''}}
    _check(A.conflict_sides(r, r), 'обидва готові → конфлікт')
    _check(not A.conflict_sides(r, {'veto': '', 'scenario': {'ready': False}}), 'один — ні')


def test_banner_gate():
    b = {'mode': 'smc_rdy', 'smc': 'LONG', 'rdy': 'SHORT'}
    _check(A.banner_block('SHORT', b) and not A.banner_block('LONG', b), 'SMC LONG ріже SHORT')
    b = {'mode': 'smc_rdy', 'smc': 'FLAT', 'rdy': 'SHORT'}
    _check(A.banner_block('LONG', b) and not A.banner_block('SHORT', b), 'SMC ⚖ → Готовність')
    b = {'mode': 'smc_rdy', 'smc': None, 'rdy': None}
    _check(not A.banner_block('LONG', b), 'обидва без напрямку — не блокуємо')
    _check(not A.banner_block('SHORT', {'mode': 'off', 'smc': 'LONG'}), 'вимкнено')
    why = A.banner_block('SHORT', {'mode': 'smc_rdy', 'smc': 'LONG'})
    _check(M.block_class(why) == 'banner' and 'banner' in M.OVERRIDABLE, 'пам’ять знімає за фактами (27.12)')
    why = A.banner_block('LONG', {'mode': 'smc_rdy', 'smc': 'FLAT', 'rdy': 'SHORT'})
    _check(M.block_class(why) == 'banner', why)
    blk = A.ai_entry_block({}, 'SHORT', {'rdy_filter': 'off'}, {'ok': True}, None, 0, [], None, NOW,
                           banner={'mode': 'smc_rdy', 'smc': 'LONG'})
    _check(blk.startswith('🧭'), blk)
    _check(A.ai_settings_norm({})['banner_filter'] == 'off', 'дефолт — вимкнено (28.12)')
    _check(A.ai_settings_norm({'banner_filter': 'smc_rdy'})['banner_filter'] == 'off', 'разова міграція')
    _check(A.ai_settings_norm({'banner_filter': 'smc_rdy', 'banner_off_v1': True})['banner_filter'] == 'smc_rdy',
           'після міграції вибір людини')


def test_banner_analytics_in_shadow():
    rows = []
    for i, (bn, res, r) in enumerate([({'mode': 'smc_rdy', 'smc': 'LONG'}, 'win', 1.5),
                                      ({'mode': 'smc_rdy', 'smc': 'SHORT'}, 'loss', -1.0)]):
        e = SL.entry_new('XUSDT', 'LONG', 'E2', NOW + i, 100.0, 1.0, banner=bn, conflict=bool(i))
        e.update(done=True, res=res, r=r)
        rows.append(e)
    _check(rows[0]['bn'] == 'smc_with' and rows[1]['bn'] == 'smc_against', rows)
    L = SL.learn(rows, [])
    _check(L['banner']['smc_with']['wr'] == 100.0 and L['banner']['smc_against']['wr'] == 0.0, L['banner'])
    _check(L['conflict']['yes']['n'] == 1 and L['conflict']['no']['n'] == 1, L['conflict'])


def test_ui_wired():
    for k in ('aip-banner', 'banner_filter', '⚖ конфлікт', 'перекрито пам', '🧭 банери:',
              'конфлікт напрямків', '_aiEtalonWhy'):
        _check(k in _HTML, k)


if __name__ == '__main__':
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            try:
                f(); print('✓', n)
            except Exception as e:
                fails += 1; print('✗', n, '—', repr(e))
    print('OK' if not fails else f'FAIL {fails}')
    sys.exit(1 if fails else 0)
