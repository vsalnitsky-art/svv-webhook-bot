"""🧲 / 🌋 23.12: ворота ШІ — пачка однобічних входів і кульмінація BTC у бік угоди
(кейс 22.12 07:00: 11 SHORT за 1 хв після кульмінації продажів BTC — усі в SL)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
_R = os.path.dirname(os.path.abspath(__file__))
def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, os.path.join(_R, *p)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
ai = _load('detection.ai_signals', ('detection', 'ai_signals.py'))
mem = _load('_t_mem23', ('detection', 'ai_memory.py'))
NOW = 1_800_000_000.0


def test_burst_block():
    os_ = [[NOW - 60 * i, 'SHORT'] for i in range(3)] + [[NOW - 30, 'LONG']]
    assert ai.burst_block('SHORT', os_, NOW, 3, 10).startswith('🧲 пачка')
    assert ai.burst_block('LONG', os_, NOW, 3, 10) == ''
    assert ai.burst_block('SHORT', os_, NOW, 0, 10) == ''               # вимкнено
    assert ai.burst_block('SHORT', [[NOW - 900, 'SHORT']] * 5, NOW, 3, 10) == ''   # поза вікном
    assert mem.block_class(ai.burst_block('SHORT', os_, NOW, 3, 10)) == 'burst'
    assert 'burst' in mem.NEVER


def _bars(n, sec, vol_last, up_last, end):
    out = []
    for i in range(n):
        t = end - (n - i) * sec
        last = i == n - 1
        o, c = (100.0, 101.0) if (up_last if last else i % 2) else (101.0, 100.0)
        out.append({'t': t * 1000, 'o': o, 'p': c, 'h': 102.0, 'l': 99.0, 'q': vol_last if last else 10.0})
    return out


def test_btc_climax_direction():
    b15 = _bars(30, 900, 60.0, False, NOW - 60)          # остання 15m: обсяг ×6, червона
    cl = ai.btc_climaxes(b15, [], NOW, 3)
    assert cl and cl[-1]['dir'] == 'dn' and cl[-1]['tf'] == '15m'
    assert ai.btc_climax_block('SHORT', cl, 3).startswith('🌋 BTC')       # продали кульмінацією — шорт на дні
    assert ai.btc_climax_block('LONG', cl, 3) == ''
    assert ai.btc_climax_block('SHORT', cl, 0) == ''
    assert ai.btc_climaxes(b15, [], NOW + 4 * 3600, 3) == []              # поза вікном
    assert mem.block_class(ai.btc_climax_block('SHORT', cl, 3)) == 'btc_climax'


def test_entry_block_wires_both():
    brain = {'ok': True, 'confidence': 80}
    s = dict(ai.AI_DEFAULTS); s['discharge_confirm'] = False
    os_ = [[NOW - 30, 'SHORT']] * 3
    why = ai.ai_entry_block({}, 'SHORT', s, brain, None, 0, [], None, NOW, open_sides=os_)
    assert why.startswith('🧲'), why
    cl = [{'t': NOW - 600, 'tf': '15m', 'dir': 'dn', 'rv': 4.2}]
    why = ai.ai_entry_block({}, 'SHORT', s, brain, None, 0, [], None, NOW, btc_cl=cl)
    assert why.startswith('🌋'), why
    assert ai.ai_entry_block({}, 'LONG', s, brain, None, 0, [], None, NOW, btc_cl=cl, open_sides=os_) == ''
    ss = ai.ai_settings_norm({'burst_max': 99, 'burst_min': 0, 'btc_climax_h': -1})
    assert ss['burst_max'] == 50 and ss['burst_min'] == 1 and ss['btc_climax_h'] == 0


def test_ui_fields():
    h = open(os.path.join(_R, 'templates', 'smart_money.html'), encoding='utf-8').read()
    for k in ('aip-burst', 'aip-burst-min', 'aip-btc-cl', 'burst_max:', 'btc_climax_h:'):
        assert k in h, k


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
