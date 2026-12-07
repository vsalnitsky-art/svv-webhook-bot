"""🔕 07.12: 🔔 «СЕТАП → Telegram» вимикається сам, коли монета вийшла з таблиці."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    '_t_ip_autooff', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'info_portal.py'))
ip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ip)


def test_gone_after_grace_only():
    subs = [('1', ['AAAUSDT', 'BBBUSDT']), ('2', ['CCCUSDT'])]
    rows = [{'symbol': 'AAAUSDT'}]
    gone, seen = ip.vsv_setup_gone(rows, subs, {}, 1000, since=1000)
    assert gone == set()                       # спостереження щойно почалось
    gone, seen = ip.vsv_setup_gone(rows, subs, seen, 1000 + ip.VSV_SETUP_GONE_SEC, since=1000)
    assert gone == {'BBBUSDT', 'CCCUSDT'}       # AAA у таблиці — лишається


def test_blink_and_empty_table_do_not_switch_off():
    subs = [('1', ['AAAUSDT'])]
    gone, seen = ip.vsv_setup_gone([{'symbol': 'AAAUSDT'}], subs, {}, 1000, since=0)
    gone, seen = ip.vsv_setup_gone([{'symbol': 'XUSDT'}], subs, seen, 1300, since=0)
    assert gone == set()                       # блимнув 5 хв — не вихід
    gone, _ = ip.vsv_setup_gone([], subs, seen, 9999, since=0)
    assert gone == set()                       # порожня таблиця = немає даних


def test_autooff_calls_prune_and_logs():
    ip._vsv_setup.clear()
    ip._vsubs['at'], ip._vsubs['data'] = 1e18, [('9', ['ZZZUSDT'])]
    got = []
    res = ip.vsv_setup_autooff([{'symbol': 'AAAUSDT'}], 5000.0,
                               prune=lambda g: got.append(set(g)) or [(9, '9', sorted(g))])
    assert res == [] and got == []             # перший прохід — відлік почався
    res = ip.vsv_setup_autooff([{'symbol': 'AAAUSDT'}], 5000.0 + ip.VSV_SETUP_GONE_SEC,
                               prune=lambda g: got.append(set(g)) or [(9, '9', sorted(g))])
    assert got == [{'ZZZUSDT'}] and res == [(9, ['ZZZUSDT'])]
    ip._vsubs['at'] = 0.0


def test_wiring():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'info_portal.py'), encoding='utf-8').read()
    tick = src[src.index('def vsv_setup_tick'):src.index('def _vsv_tg_loop')]
    assert 'vsv_setup_autooff(rows, now)' in tick
    a = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'auth.py'), encoding='utf-8').read()
    assert 'def info_vsv_setup_prune' in a
    js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert 'recSetupSync(REC.rows)' in js


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
