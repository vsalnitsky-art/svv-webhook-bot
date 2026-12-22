"""👥 23.12: інфосайт у багатокористувацькому режимі — один розрахунок на всіх.

Стережемо: (1) одночасні запити того самого знімка → ОДИН розрахунок
(single-flight); (2) відповідь «рахується» спільна на COIN_WAIT_TTL;
(3) живий 1h-бар угоди — спільний кеш усіх Trade Manager (бот + користувачі);
(4) користувач для запиту інфосайту — з короткого кешу, будь-який commit його
скидає; (5) особисті повідомлення йдуть через спільну чергу з лімітом Telegram
і повтором після 429. Розрахунки при цьому — ті самі функції.
"""
import ast
import os
import sys
import threading
import time
import types
import importlib.util

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)


def _check(c, m):
    if not c:
        raise AssertionError(m)


def _src(rel):
    return open(os.path.join(_ROOT, rel), encoding='utf-8').read()


def _ip():
    pkg = types.ModuleType('detection'); pkg.__path__ = [os.path.join(_ROOT, 'detection')]
    sys.modules.setdefault('detection', pkg)
    spec = importlib.util.spec_from_file_location('info_portal_mu', os.path.join(_ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_single_flight_one_compute():
    ip = _ip()
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        ip._dec_cache['BTCUSDT'] = (time.time(), {'ok': True, 'n': len(calls)})
        return ip._dec_cache['BTCUSDT'][1]

    def build(sym, now=None):
        c = ip._dec_cache.get('BTCUSDT')
        if c and time.time() - c[0] < ip.DEC_TTL:
            return c[1]
        return slow()
    ip._decision_payload_build = build
    out = []
    th = [threading.Thread(target=lambda: out.append(ip.decision_payload('btcusdt'))) for _ in range(12)]
    [t.start() for t in th]; [t.join() for t in th]
    _check(len(calls) == 1, f'12 одночасних запитів мали дати 1 розрахунок, а дали {len(calls)}')
    _check(len(out) == 12 and all(o.get('ok') for o in out), out)


def test_wrappers_keep_the_same_builders():
    s = _src('web/info_portal.py')
    for nm in ('recommended_payload', 'qm_payload', 'rdy_payload', 'pump_payload', 'fund_payload',
               'decision_payload', 'coin_payload', 'qm_map_payload'):
        _check(f'def _{nm}_build(' in s and f'\ndef {nm}(' in s, nm)
        _check(s.count(f'\ndef {nm}(') == 1, f'{nm} — одна обгортка')
    _check('def _paper_snapshot_build(' in s and "_once(('paper', id(tm), book)" in s, 'paper')


def test_waiting_coin_payload_is_shared_briefly():
    s = _src('web/info_portal.py')
    _check('COIN_WAIT_TTL = 1.0' in s and '_coin_wait[ck] = (now, payload)' in s, 'кеш «рахується»')
    i = s.index('def _coin_payload_build(')
    body = s[i:s.index('\ndef ', i + 10)]
    _check(body.index('_coin_wait.get(ck)') < body.index("bars, err = part(sc, 'bars', sym, tf)"),
           'спершу спільна відповідь «рахується», потім розрахунок')


def _tm_cls():
    for n in ('pybit', 'pybit.unified_trading'):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules['pybit.unified_trading'].HTTP = object
    pkg = types.ModuleType('detection'); pkg.__path__ = [os.path.join(_ROOT, 'detection')]
    sys.modules['detection'] = pkg

    def _load(name, rel):
        spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, rel))
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
        spec.loader.exec_module(mod); return mod
    _load('detection.signal_labels', 'detection/signal_labels.py')
    _load('detection.setup_grader', 'detection/setup_grader.py')
    lg = types.ModuleType('detection.activity_log'); lg.log_activity = lambda *a, **k: None
    sys.modules['detection.activity_log'] = lg
    db = types.ModuleType('storage.db_operations'); db.get_db = lambda: None
    st = types.ModuleType('storage'); st.__path__ = [os.path.join(_ROOT, 'storage')]
    sys.modules.setdefault('storage', st); sys.modules['storage.db_operations'] = db
    ffm = types.ModuleType('detection.fuel_filter'); ffm.get_fuel_filter = lambda: None
    sys.modules['detection.fuel_filter'] = ffm
    return _load('detection.trade_manager', 'detection/trade_manager.py').TradeManager


def test_spring_fire_cache_is_shared_between_trade_managers():
    TM = _tm_cls()
    TM._spring_fire_cache.clear()
    n = []
    md = types.ModuleType('detection.market_data')

    class _MD:
        def fetch_klines(self, S, limit=300, interval='1h'):
            n.append(S); time.sleep(0.1)
            return None
    md.get_market_data = lambda: _MD()
    sys.modules['detection.market_data'] = md
    sc = types.ModuleType('detection.spring_coil'); sys.modules['detection.spring_coil'] = sc
    a, b = TM.__new__(TM), TM.__new__(TM)          # бот і TM користувача
    for t in (a, b):
        t._spring_rec = lambda S: None
    th = [threading.Thread(target=lambda t=t: t._spring_fire_view('BTCUSDT')) for t in (a, b, a, b)]
    [x.start() for x in th]; [x.join() for x in th]
    _check(n == ['BTCUSDT'], f'4 запити двох TM → 1 похід на біржу, а було {n}')
    _check('BTCUSDT' in TM._spring_fire_cache, 'кеш спільний (на класі)')


def test_user_cache_dropped_on_any_commit():
    s = _src('web/auth.py')
    _check('def _user_cached(uid)' in s and 'u = _user_cached(v[0])' in s, 'токен-шлях — кеш')
    _check(s.count('s.commit()') == s.count('_ucache_drop()') - 1, 'кожен commit скидає кеш')
    i = s.index('def current_user():')
    body = s[i:s.index('\ndef ', i + 10)]
    _check("get_user_by_id(session['uid'])" in body, 'сесія бота — без кешу (перевірка «одна сесія»)')


def test_outbox_delivers_and_retries_429():
    spec = importlib.util.spec_from_file_location('tg_outbox_t', os.path.join(_ROOT, 'web', 'tg_outbox.py'))
    ob = importlib.util.module_from_spec(spec); spec.loader.exec_module(ob)
    ob.RATE_PER_SEC = 1000.0; ob.CHAT_GAP_SEC = 0.0
    got, tries = [], {}
    err = {'v': ''}

    def fake(chat, text, buttons=None):
        tries[chat] = tries.get(chat, 0) + 1
        if chat == 'busy' and tries[chat] == 1:
            err['v'] = 'Too Many Requests: retry after 0'
            return False
        got.append((chat, text)); return True
    ob._sender = lambda: fake
    tgb = types.ModuleType('web.tg_bot'); tgb.last_send_error = lambda: err['v']
    sys.modules['web.tg_bot'] = tgb
    for c in ('a', 'b', 'busy'):
        _check(ob.send(c, 'hi ' + c), c)
    t0 = time.time()
    while len(got) < 3 and time.time() - t0 < 3:
        time.sleep(0.02)
    _check(sorted(x[0] for x in got) == ['a', 'b', 'busy'], got)
    _check(ob.stats()['retried'] == 1 and ob.stats()['sent'] == 3, ob.stats())


def test_personal_fanouts_use_the_outbox():
    ip = _src('web/info_portal.py')
    for fn in ('def sbr_personal_send', 'def anom_personal_send'):
        i = ip.index(fn); body = ip[i:ip.index('\ndef ', i + 10)]
        _check('tg_outbox' in body, fn)
    _check('from web.tg_bot import tg_send as send' not in ip, 'СЕТАП / QM — через чергу')
    pp = _src('detection/pump_phase.py')
    i = pp.index('def _default_send'); body = pp[i:pp.index('\ndef ', i + 10)]
    _check('tg_outbox.send' in body and 'tg_send' not in body, 'Пампометр — через чергу')
    ast.parse(_src('web/tg_outbox.py'))


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK ({n})')
