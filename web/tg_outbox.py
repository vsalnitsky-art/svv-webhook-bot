"""👥 23.12: СПІЛЬНА ЧЕРГА ОСОБИСТИХ ПОВІДОМЛЕНЬ TELEGRAM.

Раніше кожен рушій (SBR, ⚠ аномалії, СЕТАП, QM, 🎢 Фаза імпульсу) розсилав
особисті повідомлення ПРЯМО у своєму потоці, по одному на підписника. Кожна
відправка — HTTP-запит до Telegram (~0.2–1 с), тож при сотнях підписників рушій
сигналів стояв хвилинами, а Telegram відповідав 429 (ліміт ~30 повідомлень/с на
бота і ~1/с на чат).

Тепер рушій лише кладе повідомлення в чергу (миттєво). Один фоновий потік
доставляє їх із дотриманням лімітів Telegram і повторює після 429
(`retry after N`). Текст, переклад і отримувачі — ТІ САМІ (відправляє той самий
`tg_bot.tg_send`); змінився лише момент відправки.
"""
import re
import threading
import time
from collections import deque

RATE_PER_SEC = 25.0          # < 30/с — глобальний ліміт Bot API
CHAT_GAP_SEC = 1.05          # ~1 повідомлення на секунду в один чат
MAX_QUEUE = 50000            # стеля черги (найстаріші не губимо — нові відкидаємо)
MAX_TRIES = 4

_q = deque()
_cv = threading.Condition()
_thread = None
_stats = {'queued': 0, 'sent': 0, 'failed': 0, 'retried': 0, 'dropped': 0, 'last_err': ''}
_chat_at = {}


def _sender():
    from web.tg_bot import tg_send
    return tg_send


def _retry_after(err):
    m = re.search(r'retry after (\d+)', str(err or ''), re.I)
    return float(m.group(1)) if m else None


def send(chat_id, text, buttons=None) -> bool:
    """Поставити повідомлення в чергу. True — прийнято (доставка — фоном)."""
    if not chat_id or not text:
        return False
    with _cv:
        if len(_q) >= MAX_QUEUE:
            _stats['dropped'] += 1
            return False
        _q.append({'chat': chat_id, 'text': text, 'buttons': buttons, 'tries': 0, 'not_before': 0.0})
        _stats['queued'] += 1
        _cv.notify()
    _ensure()
    return True


def depth() -> int:
    with _cv:
        return len(_q)


def stats() -> dict:
    with _cv:
        return dict(_stats, depth=len(_q))


def _ensure():
    global _thread
    if _thread is not None and _thread.is_alive():
        return
    with _cv:
        if _thread is not None and _thread.is_alive():
            return
        _thread = threading.Thread(target=_loop, daemon=True, name='tg-outbox')
        _thread.start()


def _loop():
    gap = 1.0 / RATE_PER_SEC
    while True:
        with _cv:
            while not _q:
                _cv.wait(30)
            job = _q.popleft()
        now = time.time()
        wait = max(job['not_before'] - now,
                   CHAT_GAP_SEC - (now - _chat_at.get(job['chat'], 0.0)))
        if wait > 0:
            # цей чат ще «гарячий» — пропускаємо вперед інших, не блокуючи чергу
            with _cv:
                requeue = bool(_q)
                if requeue:
                    _q.append(job)
            if requeue:
                time.sleep(0.01)       # не крутимо порожній цикл
                continue
            time.sleep(min(wait, 2.0))
        ok, err = False, ''
        try:
            ok = bool(_sender()(job['chat'], job['text'], job.get('buttons')))
            if not ok:
                from web.tg_bot import last_send_error
                err = last_send_error() or ''
        except Exception as e:
            err = str(e)[:160]
        _chat_at[job['chat']] = time.time()
        if len(_chat_at) > 50000:
            _chat_at.clear()
        with _cv:
            if ok:
                _stats['sent'] += 1
            else:
                ra = _retry_after(err)
                job['tries'] += 1
                if ra is not None and job['tries'] < MAX_TRIES:
                    job['not_before'] = time.time() + ra
                    _q.append(job)
                    _stats['retried'] += 1
                else:
                    _stats['failed'] += 1
                    _stats['last_err'] = err
        time.sleep(gap)
