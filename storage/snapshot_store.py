"""
🗄 Сховище знімків даних у Redis (етап 1 переходу на окремий веб-сервер, 23.12).

Бот записує сюди ГОТОВІ відповіді інфосайту (ті самі об'єкти, що вже
порахували його функції), щоб окремий веб-сервер (етап 2) віддавав їх
браузерам, не рахуючи нічого сам.

Правила:
  • немає пакета `redis`, немає REDIS_URL або Redis не відповідає → усі функції
    мовчки нічого не роблять, бот працює як і без Redis;
  • запис НІКОЛИ не гальмує запит: `put` лише кладе знімок у чергу, пише окремий
    потік; черга зливає повтори того самого ключа (лишається найсвіжіший);
  • збій з'єднання → пауза BACKOFF_SEC, далі нова спроба (без флуду помилками);
  • у знімок кладеться час (`t`) — читач сам вирішує, чи він ще свіжий.
"""

import os
import json
import time
import threading

PREFIX = 'vsv:snap:'
BACKOFF_SEC = 30.0
TIMEOUT_SEC = 0.5
QUEUE_MAX = 2000

_lock = threading.Lock()
_cv = threading.Condition(_lock)
_pending = {}            # key_str → (t, obj, ttl)
_usage = []              # 📊 події статистики від веб-сервера → бот (етап 2)
USAGE_KEY = 'vsv:usage'
USAGE_MAX = 20000        # стеля списку в Redis (бот лежить довго → старі геть)
_warm = {}               # 🔥 key_str → час перегляду (веб-сервер віддав знімок сам)
WARM_KEY = 'vsv:warm'
WARM_KEEP_SEC = 600      # позначки перегляду старші — геть із Redis
_client = None
_off_until = 0.0
_thread = None
_stats = {'written': 0, 'dropped': 0, 'errors': 0, 'last_err': '', 'last_err_t': 0.0,
          'last_ok_t': 0.0}


def url():
    return (os.getenv('REDIS_URL') or '').strip()


def configured():
    return bool(url())


def key_str(key):
    """Детермінований рядок ключа (кортеж простих значень → JSON)."""
    if isinstance(key, str):
        return key
    return json.dumps(list(key) if isinstance(key, (tuple, list)) else key,
                      default=str, separators=(',', ':'), ensure_ascii=False)


def _note_err(e):
    global _client, _off_until
    _stats['errors'] += 1
    _stats['last_err'] = f'{type(e).__name__}: {e}'[:200]
    _stats['last_err_t'] = time.time()
    _client = None
    _off_until = time.time() + BACKOFF_SEC


def _get_client():
    """Клієнт Redis або None (немає налаштувань / пакета / пауза після збою)."""
    global _client
    if _client is not None:
        return _client
    u = url()
    if not u or time.time() < _off_until:
        return None
    try:
        import redis  # noqa: WPS433 — необов'язкова залежність
        c = redis.Redis.from_url(u, socket_timeout=TIMEOUT_SEC,
                                 socket_connect_timeout=TIMEOUT_SEC)
        c.ping()
        _client = c
        return c
    except Exception as e:
        _note_err(e)
        return None


def _encode(t, obj):
    return json.dumps({'t': t, 'v': obj}, default=str, separators=(',', ':'),
                      ensure_ascii=False)


def put(key, obj, ttl=60, t=None):
    """Покласти знімок у чергу запису. Нічого не чекає і не кидає помилок."""
    if not configured():
        return False
    ks = key_str(key)
    with _cv:
        if ks not in _pending and len(_pending) >= QUEUE_MAX:
            _stats['dropped'] += 1
            return False
        _pending[ks] = (time.time() if t is None else t, obj, max(1, int(ttl)))
        _cv.notify()
    _ensure_thread()
    return True


def _ensure_thread():
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _thread = threading.Thread(target=_writer, name='snapshot-store', daemon=True)
        _thread.start()


def _writer():
    while True:
        with _cv:
            while not _pending and not _usage and not _warm:
                _cv.wait(5.0)
            batch = dict(_pending)
            _pending.clear()
            ub = list(_usage)
            _usage.clear()
            wb = dict(_warm)
            _warm.clear()
        if batch:
            flush(batch)
        if ub:
            _flush_usage(ub)
        if wb:
            _flush_warm(wb)


def flush(batch=None):
    """Записати пачку знімків (окремий потік; у тестах — напряму)."""
    if batch is None:
        with _cv:
            batch = dict(_pending)
            _pending.clear()
    if not batch:
        return 0
    c = _get_client()
    if c is None:
        _stats['dropped'] += len(batch)
        return 0
    n = 0
    try:
        p = c.pipeline(transaction=False)
        for ks, (t, obj, ttl) in batch.items():
            try:
                p.set(PREFIX + ks, _encode(t, obj), ex=ttl)
                n += 1
            except Exception:
                _stats['dropped'] += 1
        p.execute()
        _stats['written'] += n
        _stats['last_ok_t'] = time.time()
    except Exception as e:
        _note_err(e)
        _stats['dropped'] += len(batch)
        return 0
    return n


def get(key, max_age=None, now=None):
    """(t, значення) свіжого знімка або None."""
    c = _get_client()
    if c is None:
        return None
    try:
        raw = c.get(PREFIX + key_str(key))
    except Exception as e:
        _note_err(e)
        return None
    if not raw:
        return None
    try:
        d = json.loads(raw)
        t = float(d.get('t') or 0)
    except Exception:
        return None
    if max_age is not None and (time.time() if now is None else now) - t > max_age:
        return None
    return t, d.get('v')


def usage_push(item):
    """📊 Подія статистики користувача (веб-сервер) → черга запису в Redis.
    Нічого не чекає і не кидає; без Redis — False (подія губиться, як і раніше
    губилась би статистика окремого процесу)."""
    if not configured():
        return False
    with _cv:
        if len(_usage) >= QUEUE_MAX:
            _stats['dropped'] += 1
            return False
        _usage.append(item)
        _cv.notify()
    _ensure_thread()
    return True


def _flush_usage(items):
    c = _get_client()
    if c is None:
        _stats['dropped'] += len(items)
        return 0
    try:
        p = c.pipeline(transaction=False)
        p.rpush(USAGE_KEY, *[json.dumps(x, default=str, separators=(',', ':'),
                                        ensure_ascii=False) for x in items])
        p.ltrim(USAGE_KEY, -USAGE_MAX, -1)
        p.execute()
        return len(items)
    except Exception as e:
        _note_err(e)
        _stats['dropped'] += len(items)
        return 0


def usage_pop(n=500):
    """📊 Бот забирає до n подій статистики (атомарно: прочитати + обрізати)."""
    c = _get_client()
    if c is None:
        return []
    try:
        p = c.pipeline(transaction=True)
        p.lrange(USAGE_KEY, 0, max(0, int(n) - 1))
        p.ltrim(USAGE_KEY, int(n), -1)
        raw, _ = p.execute()
    except Exception as e:
        _note_err(e)
        return []
    out = []
    for r in raw or []:
        try:
            out.append(json.loads(r))
        except Exception:
            pass
    return out


def warm_touch(key, t=None):
    """🔥 Веб-сервер: знімок цього ключа віддано браузеру → бот має тримати його
    свіжим. Нічого не чекає і не кидає; без Redis — False."""
    if not configured():
        return False
    ks = key_str(key)
    with _cv:
        if ks not in _warm and len(_warm) >= QUEUE_MAX:
            return False
        _warm[ks] = time.time() if t is None else t
        _cv.notify()
    _ensure_thread()
    return True


def _flush_warm(items, now=None):
    c = _get_client()
    if c is None:
        return 0
    now = time.time() if now is None else now
    try:
        p = c.pipeline(transaction=False)
        p.zadd(WARM_KEY, {k: float(v) for k, v in items.items()})
        p.zremrangebyscore(WARM_KEY, '-inf', now - WARM_KEEP_SEC)
        p.execute()
        return len(items)
    except Exception as e:
        _note_err(e)
        return 0


def warm_recent(since):
    """🔥 Бот: {key_str: час перегляду} — ключі, які веб-сервер віддавав після since."""
    c = _get_client()
    if c is None:
        return {}
    try:
        raw = c.zrangebyscore(WARM_KEY, float(since), '+inf', withscores=True)
    except Exception as e:
        _note_err(e)
        return {}
    out = {}
    for m, sc in raw or []:
        try:
            out[m.decode() if isinstance(m, bytes) else str(m)] = float(sc)
        except Exception:
            pass
    return out


def status():
    with _lock:
        q = len(_pending)
    return {'configured': configured(), 'connected': _client is not None,
            'paused': time.time() < _off_until, 'queue': q, **_stats}


def _reset_for_tests(client=None):
    global _client, _off_until
    with _cv:
        _pending.clear()
        _usage.clear()
        _warm.clear()
    _client = client
    _off_until = 0.0
    for k in ('written', 'dropped', 'errors'):
        _stats[k] = 0
