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
            while not _pending:
                _cv.wait(5.0)
            batch = dict(_pending)
            _pending.clear()
        flush(batch)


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


def status():
    with _lock:
        q = len(_pending)
    return {'configured': configured(), 'connected': _client is not None,
            'paused': time.time() < _off_until, 'queue': q, **_stats}


def _reset_for_tests(client=None):
    global _client, _off_until
    with _cv:
        _pending.clear()
    _client = client
    _off_until = 0.0
    for k in ('written', 'dropped', 'errors'):
        _stats[k] = 0
