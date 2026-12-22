"""
🗄 Етап 2 (23.12): окремий веб-сервер інфосайту (web/web_front.py).

Частина тестів — ЧИСТІ (без Flask). Наскрізні запускаються, лише коли є flask,
sqlalchemy і fakeredis: справжній гейт входу (web.auth) над тимчасовою SQLite,
імітація Redis і фіктивний «бот» (HTTP-сервер у потоці) — перевіряємо, що
веб-сервер віддає знімок сам, а промах і все інше пересилає боту як є.
"""
import os
import sys
import json
import time
import tempfile
import threading
import unittest
import importlib
import http.server

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _src(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return f.read()


class StaticChecks(unittest.TestCase):
    def test_web_package_is_lazy(self):
        init = _src('web/__init__.py')
        self.assertNotIn('from .flask_app import', init.split('def __getattr__')[0])
        self.assertIn('def __getattr__(name):', init)

    def test_bot_and_front_share_one_route_code(self):
        ip = _src('web/info_portal.py')
        self.assertIn('def register_shared_routes(app, _me, _perms, _no)', ip)
        # бот реєструє ті самі маршрути, що веб-сервер
        self.assertIn('register_shared_routes(app, _me, _perms, _no)', ip.split('def register_shared_routes')[0])
        wf = _src('web/web_front.py')
        self.assertIn('info_portal.register_shared_routes(app, _me, _perms, _no)', wf)
        self.assertIn('info_portal.FRONT_MODE = True', wf)
        # особиста книга НІКОЛИ не обслуговується веб-сервером
        shared = ip[ip.index('SHARED_PATHS = ('):ip.index('def register_shared_routes')]
        self.assertNotIn('/api/info/paper', shared)
        self.assertNotIn('/api/me', shared)

    def test_front_never_computes(self):
        ip = _src('web/info_portal.py')
        once = ip[ip.index('def _once(key, fn):'):ip.index('# 🗄 23.12 (етап 1)')]
        # у FRONT_MODE — читання знімка ДО будь-якого розрахунку
        self.assertLess(once.index('if FRONT_MODE:'), once.index('res = fn()'))
        self.assertIn('return _snap_take(key)', once)
        # веб-сервер не стартує рушіїв і не кличе init_auth (той запускає TG-бота)
        wf = _src('web/web_front.py')
        for bad in ('init_auth(', 'register_info_portal(', 'start_tg_bot', 'get_trade_manager',
                    'init_db('):
            self.assertNotIn(bad, wf)

    def test_cors_one_source(self):
        fa = _src('web/flask_app.py')
        self.assertIn('apply_cors_headers(resp, request.path, request.method)', fa)
        self.assertIn('apply_cors_headers(resp, request.path, request.method)', _src('web/web_front.py'))

    def test_pure_helpers(self):
        os.environ['WEB_FRONT_NO_APP'] = '1'
        try:
            import web.web_front as wf
        except ImportError:
            self.skipTest('flask немає')
        self.assertTrue(wf.is_local('/api/info/qm', 'GET'))
        self.assertFalse(wf.is_local('/api/info/qm', 'POST'))
        self.assertFalse(wf.is_local('/api/info/paper', 'GET'))
        self.assertFalse(wf.is_local('/api/me/tm', 'GET'))
        h = wf.upstream_headers([('Host', 'x'), ('Connection', 'keep-alive'), ('Cookie', 'a=1'),
                                 ('X-Info-Token', 't'), ('Content-Length', '9')], 'bot.example')
        self.assertEqual(h, {'Cookie': 'a=1', 'X-Info-Token': 't', 'Host': 'bot.example'})
        r = wf.response_headers([('Set-Cookie', 'a=1'), ('Set-Cookie', 'b=2'),
                                 ('Transfer-Encoding', 'chunked'), ('Content-Type', 'x')])
        self.assertEqual(r, [('Set-Cookie', 'a=1'), ('Set-Cookie', 'b=2'), ('Content-Type', 'x')])

    def test_snapshot_freshness_equals_bot_cache(self):
        ip = _src('web/info_portal.py')
        fn = ip[ip.index('def _snap_max_age(kind):'):ip.index('def _snap_take(key):')]
        for k, ttl in (("'rec'", 'REC_TTL'), ("'coin'", 'COIN_TTL'), ("'dec'", 'DEC_TTL'),
                       ("'qmmap'", 'QM_MAP_TTL'), ("'fund'", 'FUND_TTL')):
            self.assertIn(f'{k}: {ttl}', fn)


def _deps():
    try:
        import flask  # noqa
        import sqlalchemy  # noqa
        import fakeredis  # noqa
        return True
    except Exception:
        return False


class _FakeBot(http.server.BaseHTTPRequestHandler):
    log = []

    def log_message(self, *a):
        pass

    def _reply(self):
        n = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(n) if n else b''
        _FakeBot.log.append((self.command, self.path, self.headers.get('X-Info-Token'),
                             self.headers.get('Host'), body))
        data = json.dumps({'from': 'bot', 'path': self.path, 'body': body.decode()}).encode()
        self.send_response(207)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Set-Cookie', 'a=1; Path=/')
        self.send_header('Set-Cookie', 'b=2; Path=/')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = _reply
    do_POST = _reply


@unittest.skipUnless(_deps(), 'потрібні flask, sqlalchemy, fakeredis')
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fakeredis
        import redis
        cls.tmp = tempfile.mkdtemp()
        os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(cls.tmp, 'db.sqlite')
        os.environ['REDIS_URL'] = 'redis://:x@127.0.0.1:6379/0'
        os.environ['AUTH_SECRET_KEY'] = 'test-secret-' + 'x' * 32
        os.environ.pop('WEB_FRONT_NO_APP', None)
        cls.fake = fakeredis.FakeRedis()
        redis.Redis.from_url = classmethod(lambda c, *a, **k: cls.fake)
        cls.srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _FakeBot)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ['BOT_UPSTREAM'] = '127.0.0.1:%d' % cls.srv.server_address[1]
        from storage.db_models import Base, engine
        Base.metadata.create_all(bind=engine)
        from web import auth
        auth.create_user('user@example.com', 'pw-123456', email_confirmed=True, approved=True)
        u = auth.get_user_by_email('user@example.com') if hasattr(auth, 'get_user_by_email') else None
        if u is None:
            from storage.db_models import get_session, User
            s = get_session()
            u = s.query(User).filter(User.email == 'user@example.com').first()
            s.close()
        cls.tok = auth._make_info_token(u.id)
        cls.uid = u.id
        sys.modules.pop('web.web_front', None)
        cls.wf = importlib.import_module('web.web_front')
        cls.c = cls.wf.app.test_client()
        from web import info_portal
        cls.ip = info_portal
        cls.ss = info_portal._snapshot_store()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def _h(self):
        return {'X-Info-Token': self.tok}

    def test_0_front_does_not_build_the_bot(self):
        # окремий веб-сервер НЕ створює застосунок бота (там TG-бот, рушії, БД-міграції)
        self.assertNotIn('web.flask_app', sys.modules)
        names = {t.name for t in threading.enumerate()}
        self.assertFalse([n for n in names if 'tg' in n.lower() or 'bootstrap' in n.lower()], names)

    def test_1_health_public(self):
        r = self.c.get('/api/front/health')
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d['role'], 'web_front')
        self.assertNotIn('user@example.com', r.get_data(as_text=True))

    def test_2_auth_required(self):
        r = self.c.get('/api/info/qm')
        self.assertEqual(r.status_code, 401)

    def test_3_miss_goes_to_bot(self):
        self.fake.flushall()
        _FakeBot.log.clear()
        r = self.c.get('/api/info/qm', headers=self._h())
        self.assertEqual(r.status_code, 207)                  # відповідь бота як є
        self.assertEqual(r.get_json()['from'], 'bot')
        self.assertEqual(_FakeBot.log[-1][2], self.tok)       # токен дійшов до бота
        self.assertEqual(r.headers.getlist('Set-Cookie'), ['a=1; Path=/', 'b=2; Path=/'])

    def test_4_fresh_snapshot_served_locally(self):
        self.fake.flushall()
        _FakeBot.log.clear()
        self.ss.put(('qm',), {'ok': True, 'rows': [{'symbol': 'BTCUSDT'}], 'x': 1}, ttl=60)
        self.ss.flush()
        r = self.c.get('/api/info/qm', headers=self._h())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['rows'][0]['symbol'], 'BTCUSDT')
        self.assertEqual(_FakeBot.log, [])                    # бот НЕ питали
        self.assertEqual(r.headers.get('Access-Control-Allow-Origin'), '*')
        self.assertIn('no-store', r.headers.get('Cache-Control'))

    def test_5_stale_snapshot_goes_to_bot(self):
        self.fake.flushall()
        _FakeBot.log.clear()
        self.ss.put(('qm',), {'ok': True, 'rows': []}, ttl=60, t=time.time() - 3600)
        self.ss.flush()
        r = self.c.get('/api/info/qm', headers=self._h())
        self.assertEqual(r.get_json()['from'], 'bot')

    def test_6_personal_and_writes_always_bot(self):
        _FakeBot.log.clear()
        r = self.c.get('/api/info/paper?own=1&book=paper', headers=self._h())
        self.assertEqual(r.get_json()['path'], '/api/info/paper?own=1&book=paper')
        r = self.c.post('/api/me/watchlist', data=json.dumps({'add': 'ETHUSDT'}),
                        headers={**self._h(), 'Content-Type': 'application/json'})
        self.assertEqual(json.loads(r.get_json()['body']), {'add': 'ETHUSDT'})
        self.assertEqual(r.headers.getlist('Set-Cookie'), ['a=1; Path=/', 'b=2; Path=/'])

    def test_7_usage_goes_to_bot_not_db(self):
        from web import user_stats
        self.fake.flushall()
        self.ss.put(('rec',), {'ok': True, 'rows': []}, ttl=60)
        self.ss.flush()
        self.assertEqual(self.c.get('/api/info/recommended', headers=self._h()).status_code, 200)
        self.ss.flush()
        for _ in range(50):                                   # потік запису
            if self.fake.llen('vsv:usage'):
                break
            time.sleep(0.05)
        items = self.ss.usage_pop(10)
        self.assertTrue(items)
        self.assertEqual(items[-1]['uid'], self.uid)
        self.assertEqual(items[-1]['path'], '/api/info/recommended')
        # бот застосовує ті самі події
        fwd = user_stats._forwarder
        user_stats.set_forwarder(None)
        try:
            self.assertEqual(user_stats.apply_remote(items), len(items))
            self.assertIn('signals', json.dumps(user_stats.load(self.uid)))
        finally:
            user_stats.set_forwarder(fwd)

    def test_8_coin_permissions_and_key(self):
        """Графік: той самий ключ, що в бота; знімок проходить strip_coin."""
        self.fake.flushall()
        key = ('coin', 'BTCUSDT', '1h', None, None, None, None, None, False, None, None,
               False, None, None)
        self.ss.put(key, {'ok': True, 'sig': 's1', 'ohlc': [], 'sym': 'BTCUSDT'}, ttl=60)
        self.ss.flush()
        _FakeBot.log.clear()
        r = self.c.get('/api/info/coin?symbol=BTCUSDT&tf=1h', headers=self._h())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(_FakeBot.log, [])
        self.assertTrue(r.get_json()['sig'].startswith('s1|'))


if __name__ == '__main__':
    unittest.main(verbosity=1)
