"""15.12: 🏃 анти-погоня (BTC за 4 год у бік угоди) · ⏸ пауза після збитку по монеті.
Аналіз 616 угод: вхід, коли BTC за 4 год уже пройшов ≥2% у бік угоди, — −0.42% / 38%
у плюсі; повторний вхід ≤60 хв після збитку — −0.55% / 39%."""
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
SL = _load('ai_selflearn')


def test_btc_move_pct():
    bars = [{'t': i * 3600, 'p': 100.0 + i} for i in range(10)]
    assert A.btc_move_pct(bars) == round((109 - 105) / 105 * 100, 3)
    assert A.btc_move_pct(bars[:3]) is None


def test_chase_block():
    assert A.chase_block('SHORT', -2.5, 2.0).startswith('🏃 погоня')
    assert A.chase_block('SHORT', -1.5, 2.0) == ''
    assert A.chase_block('LONG', -2.5, 2.0) == ''          # проти угоди — не погоня
    assert A.chase_block('LONG', 3.0, 2.0)
    assert A.chase_block('LONG', 3.0, 0) == ''             # 0 = вимкнено
    assert A.chase_block('LONG', None, 2.0) == ''          # немає даних — не блокує


def test_loss_cooldown_block():
    assert A.loss_cooldown_block(1000, 1000 + 30 * 60, 60).startswith('⏸ пауза після збитку')
    assert A.loss_cooldown_block(1000, 1000 + 61 * 60, 60) == ''
    assert A.loss_cooldown_block(None, 5000, 60) == ''
    assert A.loss_cooldown_block(1000, 1100, 0) == ''


def test_defaults_and_norm():
    s = A.ai_settings_norm({})
    assert s['chase_btc_pct'] == 2.0 and s['loss_cooldown_min'] == 60
    s = A.ai_settings_norm({'chase_btc_pct': 99, 'loss_cooldown_min': -5})
    assert s['chase_btc_pct'] == 20.0 and s['loss_cooldown_min'] == 0


def test_entry_block_uses_both_and_memory_classes():
    brain = {'ok': True, 'confidence': 80}
    s = dict(A.AI_DEFAULTS, min_conf=40)
    why = A.ai_entry_block({}, 'SHORT', s, brain, None, 0, [], None, 10000.0, btc_move=-3.0)
    assert why.startswith('🏃 погоня') and M.block_class(why) == 'chase'
    why = A.ai_entry_block({}, 'SHORT', s, brain, None, 0, [], None, 10000.0, loss_t=9000.0)
    assert why.startswith('⏸') and M.block_class(why) == 'cooldown'
    assert A.ai_entry_block({}, 'SHORT', s, brain, None, 0, [], None, 10000.0, btc_move=-0.5) == ''
    # пам'ять може зняти ці ворота (якщо факти покажуть, що вони ріжуть хороші входи)
    assert 'chase' in M.OVERRIDABLE and 'cooldown' in M.OVERRIDABLE


def test_selflearn_chase_stats():
    rows = []
    for i in range(6):
        rows.append({'done': True, 'res': 'loss', 'r': -1, 'side': 'SHORT', 'btc4': -3.0, 'scen': 'E2'})
        rows.append({'done': True, 'res': 'win', 'r': 1.5, 'side': 'SHORT', 'btc4': 0.2, 'scen': 'E2'})
    L = SL.learn(rows, [])
    assert L['chase']['with_2']['n'] == 6 and L['chase']['flat']['n'] == 6
    assert L['chase']['with_2']['exp_r'] < 0 < L['chase']['flat']['exp_r']


def test_page_has_controls():
    h = open(os.path.join(H, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'id="aip-chase"' in h and 'id="aip-loss-cd"' in h
    assert "chase_btc_pct: n('aip-chase', 2)" in h and 'function _aipChaseHTML' in h


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('ok', k)
            except Exception as e:
                fails += 1; print('FAIL', k, repr(e))
    sys.exit(1 if fails else 0)
