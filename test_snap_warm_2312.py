"""🔥 23.12 (етап 2.6): бот сам тримає свіжими знімки, які переглядають."""
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ['REDIS_URL'] = 'redis://:x@127.0.0.1:6379/0'

import fakeredis  # noqa: E402
import redis  # noqa: E402

_FAKE = fakeredis.FakeRedis()
redis.Redis.from_url = classmethod(lambda cls, *a, **k: _FAKE)

from storage import snapshot_store as ss  # noqa: E402
from web import info_portal as ip  # noqa: E402

SRC = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()


def _reset():
    _FAKE.flushall()
    ss._reset_for_tests()
    ip._warm.clear()
    ip._snap_pub_t.clear()
    ip._snap_last.clear()
    ip._touch_t.clear()
    ip._warm_stats.update(refreshed=0, errors=0, dropped=0, last_err='')
    ip.FRONT_MODE = False


class Warm(unittest.TestCase):
    def setUp(self):
        _reset()

    def test_plan_is_pure_and_correct(self):
        now = 1000.0
        warm = {('coin', 'A'): {'seen': now - 5, 'busy': False, 'try': now - 10},
                ('coin', 'B'): {'seen': now - 120, 'busy': False, 'try': 0},   # ніхто не дивиться
                ('rec',): {'seen': now, 'busy': True, 'try': 0},                # уже рахується
                ('dec', 'X'): {'seen': now, 'busy': False, 'try': 0},
                ('qm',): {'seen': now, 'busy': False, 'try': now - 0.2}}        # щойно пробували
        pub = {('coin', 'A'): now - 10, ('dec', 'X'): now - 10}
        drop, due = ip.warm_plan(warm, pub, now)
        self.assertEqual(drop, [('coin', 'B')])
        self.assertIn(('coin', 'A'), due)          # 10 с > 4 с
        self.assertNotIn(('dec', 'X'), due)        # 10 с < 30 с
        self.assertNotIn(('rec',), due)
        self.assertNotIn(('qm',), due)

    def test_every_is_not_shorter_than_bot_cache(self):
        ttl = {'rec': ip.REC_TTL, 'ban': ip.BAN_TTL, 'qm': ip.QM_TTL, 'rdy': ip.RDY_TTL, 'pump': ip.PUMP_TTL,
               'fund': ip.FUND_TTL, 'dec': ip.DEC_TTL, 'coin': ip.COIN_TTL, 'qmmap': ip.QM_MAP_TTL}
        self.assertEqual(set(ttl), set(ip.WARM_EVERY))
        self.assertEqual(set(ip.WARM_EVERY), set(ip.SNAP_TTL))
        for k, v in ttl.items():
            self.assertGreaterEqual(ip.WARM_EVERY[k], v, k)
            self.assertEqual(ip._snap_max_age(k), max(v, ip.WARM_EVERY[k]) + ip.WARM_SLACK)
        self.assertIsNone(ip._snap_max_age('paper'))

    def test_request_registers_and_refresh_republishes(self):
        calls = []

        def fn():
            calls.append(1)
            return {'n': len(calls)}
        key = ('rec',)
        r = ip._once(key, fn)
        self.assertEqual(r, {'n': 1})
        self.assertIn(key, ip._warm)
        ss.flush()
        t1, v1 = ss.get(key)
        self.assertEqual(v1, {'n': 1})
        # фонове оновлення — та сама функція, новий знімок
        ip._warm[key]['busy'] = True
        ip._warm_run(key)
        self.assertFalse(ip._warm[key]['busy'])
        ss.flush()
        self.assertEqual(ss.get(key)[1], {'n': 2})
        self.assertEqual(ip.warm_status()['refreshed'], 1)

    def test_personal_keys_are_never_warmed(self):
        ip._once(('paper', 1, 'paper'), lambda: {'x': 1})
        self.assertEqual(ip._warm, {})

    def test_refresh_does_not_extend_viewing_itself(self):
        key = ('qm',)
        ip._once(key, lambda: {'a': time.time()})
        ip._warm[key]['seen'] = 1.0
        ip._warm_run(key)
        self.assertEqual(ip._warm[key]['seen'], 1.0)   # оновлення ≠ перегляд

    def test_front_touch_extends_viewing(self):
        key = ('coin', 'BTCUSDT', '1h')
        ip._once(key, lambda: {'c': 1})
        ip._warm[key]['seen'] = time.time() - 50
        # веб-сервер віддав знімок сам
        ip.FRONT_MODE = True
        ss.flush()
        self.assertEqual(ip._snap_take(key), {'c': 1})
        self.assertFalse(ip._warm_touch(key))          # друга позначка — не частіше N с
        ss._flush_warm(dict(ss._warm)); ss._warm.clear()
        ip.FRONT_MODE = False
        ip._warm_seen_from_front(time.time())
        self.assertGreater(ip._warm[key]['seen'], time.time() - 5)

    def test_idle_keys_are_dropped_and_cap(self):
        old = ip.WARM_MAX
        try:
            ip.WARM_MAX = 2
            for i in range(3):
                ip._warm_note(('coin', str(i)), lambda: 1, now=100.0 + i)
            self.assertEqual(set(ip._warm), {('coin', '1'), ('coin', '2')})
        finally:
            ip.WARM_MAX = old

    def test_front_never_starts_warm_and_qmmap_time_is_fresh(self):
        ip.FRONT_MODE = True
        self.assertFalse(ip.warm_start())
        ip.FRONT_MODE = False
        i = SRC.index('def qm_map_payload')
        body = SRC[i:SRC.index('return _once', i)]
        self.assertIn('def _run():\n        t = time.time() if now is None else now', body)

    def test_status_route_is_public_counters_only(self):
        a = open(os.path.join(ROOT, 'web/auth.py'), encoding='utf-8').read()
        self.assertIn("'/api/front/warm'", a)
        self.assertIn("@app.route('/api/front/warm')", SRC)
        self.assertIn('warm_start()', SRC)


if __name__ == '__main__':
    unittest.main()
