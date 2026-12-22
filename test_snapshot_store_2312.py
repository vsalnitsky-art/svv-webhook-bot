"""🗄 23.12: етап 1 — знімки спільних відповідей інфосайту в Redis."""
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


ss = _load('storage.snapshot_store', 'storage/snapshot_store.py')


class FakeRedis:
    def __init__(self):
        self.d, self.ex, self.fail = {}, {}, False

    def ping(self):
        if self.fail:
            raise ConnectionError('down')
        return True

    def get(self, k):
        if self.fail:
            raise ConnectionError('down')
        return self.d.get(k)

    def pipeline(self, transaction=False):
        r = self

        class P:
            ops = []

            def set(self, k, v, ex=None):
                self.ops.append((k, v, ex))

            def execute(self):
                if r.fail:
                    raise ConnectionError('down')
                for k, v, ex in self.ops:
                    r.d[k] = v.encode() if isinstance(v, str) else v
                    r.ex[k] = ex
                self.ops = []
        return P()


def _env(on=True):
    if on:
        os.environ['REDIS_URL'] = 'redis://:x@127.0.0.1:6379/0'
    else:
        os.environ.pop('REDIS_URL', None)


def test_without_redis_url_nothing_happens():
    _env(False)
    ss._reset_for_tests()
    assert ss.put(('rec',), {'a': 1}) is False
    assert ss.get(('rec',)) is None
    assert ss.status()['configured'] is False


def test_put_flush_get_roundtrip_and_freshness():
    _env(True)
    fr = FakeRedis()
    ss._reset_for_tests(fr)
    t = time.time() - 5
    ss._pending[ss.key_str(('coin', 'BTCUSDT', '1h'))] = (t, {'ohlc': [1, 2]}, 60)
    assert ss.flush() == 1
    k = ss.PREFIX + ss.key_str(('coin', 'BTCUSDT', '1h'))
    assert fr.ex[k] == 60
    got = ss.get(('coin', 'BTCUSDT', '1h'))
    assert got and got[1] == {'ohlc': [1, 2]} and abs(got[0] - t) < 1e-6
    assert ss.get(('coin', 'BTCUSDT', '1h'), max_age=2) is None   # старіший за 2 с
    assert ss.get(('coin', 'BTCUSDT', '1h'), max_age=10) is not None


def test_redis_failure_never_raises_and_backs_off():
    _env(True)
    fr = FakeRedis()
    ss._reset_for_tests(fr)
    fr.fail = True
    ss._pending['x'] = (time.time(), {'v': 1}, 10)
    assert ss.flush() == 0
    st = ss.status()
    assert st['errors'] == 1 and st['paused'] is True and 'down' in st['last_err']
    assert ss.get('x') is None                        # пауза — навіть не питаємо


def test_queue_coalesces_same_key():
    _env(True)
    ss._reset_for_tests(FakeRedis())
    ss._thread = type('T', (), {'is_alive': lambda self: True})()   # без потоку
    ss.put(('rec',), {'n': 1})
    ss.put(('rec',), {'n': 2})
    assert len(ss._pending) == 1
    assert list(ss._pending.values())[0][1] == {'n': 2}
    ss._thread = None


def test_info_portal_publishes_shared_not_personal():
    src = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    i = src.index('def _once(key, fn):')
    body = src[i:src.index('def recommended_payload', i)]
    assert '_snap_publish(key, res)' in body
    j = src.index('SNAP_TTL = {')
    tbl = src[j:src.index('}', j)]
    for k in ('rec', 'qm', 'rdy', 'pump', 'fund', 'dec', 'coin', 'qmmap'):
        assert f"'{k}'" in tbl
    assert "'paper'" not in tbl                       # особисті книги — ні


def test_publish_only_new_objects():
    import types
    sent = []
    fake = types.SimpleNamespace(configured=lambda: True,
                                 put=lambda k, o, ttl=60: sent.append((k, o, ttl)))
    src = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    i = src.index('SNAP_TTL = {')
    code = src[i:src.index('\n\ndef recommended_payload', i)]
    ns = {'sys': sys, 'os': os, 'time': time, '_snap_pub_t': {}}
    exec(code, ns)
    ns['_snap_mod'] = fake
    obj = {'rows': []}
    ns['_snap_publish'](('rec',), obj)
    ns['_snap_publish'](('rec',), obj)                # той самий об'єкт — не пишемо
    ns['_snap_publish'](('rec',), {'rows': [1]})      # новий — пишемо
    ns['_snap_publish'](('paper', 1, 'paper'), obj)   # особисте — ніколи
    assert [s[0] for s in sent] == [('rec',), ('rec',)]
    assert sent[0][2] == 60


def test_requirements_has_redis():
    req = open(os.path.join(ROOT, 'requirements.txt'), encoding='utf-8').read()
    assert 'redis>=' in req


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
