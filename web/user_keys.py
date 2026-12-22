"""🔐 КЛЮЧІ БІРЖІ КОРИСТУВАЧА — окремі від ключів бота (вимога 24.11).

Дослівно: «Ключі адміністратора бота — то для роботи і торгівлі бота, а ключі
користувачів — це зовсім окремі ключі і призначені чітко для конкретного
користувача і працюють лише на цього і для цього користувача (тобто власника
ключів). Це дуже важливе правило.»

• Ключі БОТА — лише `web.exchange_keys` (адміністратор; БД
  `bybit_api_*_encrypted`, їх читає резолвер бота).
• Ключі КОРИСТУВАЧА — лише тут: окремий запис БД на кожного
  (`user_exkeys_v1_<uid>`), поза `prefs` (ні клієнт, ні список користувачів
  адмінки їх не бачать), Fernet (`ENCRYPTION_KEY`). Запис несе `uid` власника і
  читається лише для нього (`load` звіряє). Використовує їх ЛИШЕ особистий
  Trade Manager власника (`detection/user_tm.py`) — бот їх не читає ніколи.
• Ключі бота як ключі користувача зареєструвати НЕ можна (відмова) — два
  власники одного рахунку ламають розділення.
• Відкритий текст не повертається клієнту й не пишеться в лог.
"""
import os
import threading
import time

KEY_FMT = 'user_exkeys_v1_{uid}'

# 🔐 22.12: захист підключення ключів (вимога «продумай всі ризики… щоб ніяких
# взломів»): ключ перевіряється НА БІРЖІ до запису, ключ із правом ВИВОДУ коштів
# або лише для читання не приймається, спроби обмежені, зміна підтверджується
# паролем акаунта (маршрут) і повідомляється власнику в Telegram.
SAVE_MAX = 5                    # не більше N спроб підключення
SAVE_WINDOW_SEC = 600           # … за 10 хвилин на акаунт
_save_hist = {}
_save_lock = threading.Lock()


def _db():
    from storage.db_operations import get_db
    return get_db()


def _enc_key() -> str:
    return os.environ.get('ENCRYPTION_KEY', '').strip()


def db_key(uid) -> str:
    return KEY_FMT.format(uid=int(uid))


def mask(v: str) -> str:
    from web.exchange_keys import mask as _m
    return _m(v)


def _record(uid):
    try:
        rec = _db().get_setting(db_key(uid), None)
    except Exception:
        return None
    if not isinstance(rec, dict) or not rec.get('k') or not rec.get('s'):
        return None
    try:
        if int(rec.get('uid')) != int(uid):          # запис мусить належати власнику
            return None
    except (TypeError, ValueError):
        return None
    return rec


def load(uid):
    """(key, secret) ЛИШЕ для власника `uid` або (None, None). Внутрішнє —
    ніколи не віддавати клієнту."""
    rec = _record(uid)
    ek = _enc_key()
    if rec is None or not ek:
        return None, None
    from config.bot_settings import _decrypt_fernet
    k = _decrypt_fernet(rec['k'], ek)
    s = _decrypt_fernet(rec['s'], ek)
    return (k, s) if (k and s) else (None, None)


def is_bot_key(api_key: str) -> bool:
    """ЧИСТА над резолвером бота: цей ключ — ключ БОТА?"""
    try:
        from config.bot_settings import get_bybit_keys
        bk, _ = get_bybit_keys()
    except Exception:
        return False
    return bool(bk) and (api_key or '').strip() == bk


def key_perm_check(info) -> dict:
    """🔐 ЧИСТА (22.12): права ключа з відповіді Bybit `/v5/user/query-api`.
    → {ok, reason, summary}. Відмова: ключ лише для читання · немає права на
    ф'ючерси (ордери + позиції) · ключ МАЄ право ВИВОДУ коштів (для торгівлі
    воно не потрібне — такий ключ, потрапивши не туди, дозволив би вивести
    гроші). IP-прив'язка не обов'язкова, але показується."""
    d = info if isinstance(info, dict) else {}
    perms = d.get('permissions') if isinstance(d.get('permissions'), dict) else {}

    def _lst(k):
        v = perms.get(k)
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else []
    ct, der, wal = _lst('ContractTrade'), _lst('Derivatives'), _lst('Wallet')
    ro = str(d.get('readOnly', '0')) in ('1', 'true', 'True')
    ips = [str(x) for x in (d.get('ips') or []) if str(x).strip() and str(x) != '*']
    summary = {'read_only': ro, 'contract': ct, 'derivatives': der, 'wallet': wal,
               'ip_bound': bool(ips), 'uta': d.get('uta'),
               'expires': d.get('expiredAt') or d.get('deadlineDay')}
    if not d:
        return {'ok': False, 'summary': summary,
                'reason': 'Біржа не віддала права ключа — перевірити ключ неможливо'}
    if any('withdraw' in x.lower() for x in wal):
        return {'ok': False, 'summary': summary,
                'reason': 'Ключ має право ВИВОДУ коштів (Withdraw). Для торгівлі воно не '
                          'потрібне і небезпечне — створіть ключ без права виводу'}
    if ro:
        return {'ok': False, 'summary': summary,
                'reason': 'Ключ лише для читання — бот не зможе відкривати угоди. '
                          'Увімкніть «Read-Write» і право Contract → Orders + Positions'}
    have = set(x.lower() for x in ct)
    if not ({'order', 'position'} <= have):
        return {'ok': False, 'summary': summary,
                'reason': 'Немає права на ф\'ючерси: увімкніть Contract → Orders і Positions'}
    return {'ok': True, 'summary': summary, 'reason': ''}


def save_allowed(uid, now=None) -> bool:
    """🔐 Ліміт спроб підключення ключів: ≤ SAVE_MAX за SAVE_WINDOW_SEC."""
    now = time.time() if now is None else now
    with _save_lock:
        h = [t for t in _save_hist.get(int(uid), []) if now - t < SAVE_WINDOW_SEC]
        if len(h) >= SAVE_MAX:
            _save_hist[int(uid)] = h
            return False
        h.append(now)
        _save_hist[int(uid)] = h
        return True


def verify_on_exchange(api_key: str, api_secret: str) -> dict:
    """🔐 Перевірка ключа НА БІРЖІ до запису: авторизація (баланс UNIFIED) +
    права (`key_perm_check`). → {ok, reason, summary, wallet}."""
    try:
        from core.bybit_connector import BybitConnector
        c = BybitConnector.for_keys(api_key.strip(), api_secret.strip())
        r = c.session.get_wallet_balance(accountType='UNIFIED')
    except Exception as e:
        return {'ok': False, 'reason': f'Біржа недоступна: {str(e)[:160]}'}
    code = (r or {}).get('retCode', -1)
    if code != 0:
        from web.exchange_keys import FRIENDLY
        return {'ok': False, 'ret_code': code,
                'reason': FRIENDLY.get(code, (r or {}).get('retMsg') or 'біржа відхилила ключ')}
    fn = getattr(c.session, 'get_api_key_information', None)
    if not callable(fn):
        return {'ok': False, 'reason': 'Неможливо перевірити права ключа (бібліотека біржі застаріла)'}
    try:
        q = fn() or {}
    except Exception as e:
        return {'ok': False, 'reason': f'Права ключа не отримано: {str(e)[:160]}'}
    if q.get('retCode', 0) != 0:
        return {'ok': False, 'reason': q.get('retMsg') or 'права ключа не отримано'}
    chk = key_perm_check(q.get('result') or {})
    return chk


def _notify_owner(uid, text: str) -> None:
    """🔔 Зміна ключів → особисто власнику в Telegram (і в його журнал)."""
    try:
        from web.auth import get_user_by_id
        u = get_user_by_id(uid)
        cid = getattr(u, 'telegram_chat_id', None) if u else None
        if cid:
            from web.tg_bot import tg_send
            tg_send(cid, '🔐 <b>Ключі API</b>\n' + text)
    except Exception as e:
        print(f'[UKEYS] tg u{uid}: {e}')
    try:
        from detection import user_tm
        t = user_tm.get(uid)
        if t is not None:
            t.log('', 'keys', '🔐 ' + text.replace('<b>', '').replace('</b>', ''))
    except Exception:
        pass


def open_real_count(uid) -> int:
    """Скільки РЕАЛЬНИХ позицій зараз веде TM власника."""
    try:
        from detection import user_tm
        t = user_tm.get(uid)
        return len(getattr(t, '_positions', None) or {}) if t is not None else 0
    except Exception:
        return 0


def status(uid) -> dict:
    rec = _record(uid)
    k, s = load(uid) if rec else (None, None)
    return {'ok': True, 'owner': 'user', 'exchange': 'bybit',
            'has_keys': bool(k and s), 'stored': rec is not None,
            'key_preview': mask(k or ''), 'secret_preview': mask(s or ''),
            'saved_at': (rec or {}).get('at'),
            'perm': (rec or {}).get('perm') or {},
            'encryption_key_set': bool(_enc_key())}


def _changed(uid):
    try:
        from detection import user_tm
        user_tm.on_keys_changed(uid)
    except Exception as e:
        print(f'[UKEYS] user TM reload u{uid}: {e}')


def save(uid, api_key: str, api_secret: str, verify=None) -> dict:
    from web.exchange_keys import validate
    from config.bot_settings import _encrypt_fernet
    ek = _enc_key()
    if not ek:
        return {'ok': False, 'code': 400,
                'error': 'На сервері не задано ENCRYPTION_KEY — ключі не зашифрувати.'}
    err = validate(api_key, api_secret)
    if err:
        return {'ok': False, 'code': 400, 'error': err}
    if is_bot_key(api_key):
        return {'ok': False, 'code': 400,
                'error': 'Це ключі БОТА. Ваш Trade Manager працює лише з ВАШИМИ '
                         'власними ключами — створіть окремі ключі на своєму акаунті Bybit.'}
    if not save_allowed(uid):
        return {'ok': False, 'code': 429,
                'error': f'Забагато спроб — спробуйте через {SAVE_WINDOW_SEC // 60} хв'}
    chk = (verify(api_key, api_secret) if verify is not None
           else verify_on_exchange(api_key, api_secret))
    if not chk.get('ok'):
        return {'ok': False, 'code': 400, 'error': chk.get('reason') or 'ключ не пройшов перевірку',
                'perm': chk.get('summary') or {}}
    k_enc = _encrypt_fernet(api_key.strip(), ek)
    s_enc = _encrypt_fernet(api_secret.strip(), ek)
    if not (k_enc and s_enc):
        return {'ok': False, 'code': 500, 'error': 'Шифрування не вдалось (формат ENCRYPTION_KEY)'}
    try:
        _db().set_setting(db_key(uid), {'k': k_enc, 's': s_enc, 'at': time.time(),
                                        'uid': int(uid), 'perm': chk.get('summary') or {}})
    except Exception as e:
        return {'ok': False, 'code': 500, 'error': f'Запис у БД не вдався: {e}'}
    _changed(uid)
    _notify_owner(uid, 'Підключено ключ <b>' + mask(api_key.strip()) + '</b> · реальна торгівля '
                       'увімкнена. Якщо це були не ви — негайно видаліть ключ на Bybit.')
    return {'ok': True, 'owner': 'user', 'key_preview': mask(api_key.strip()),
            'perm': chk.get('summary') or {},
            'message': 'Ключ перевірено на біржі, зашифровано і збережено. Реальну торгівлю '
                       'увімкнено — ним торгує ЛИШЕ ваш Trade Manager.'}


def clear(uid, force=False) -> dict:
    n = open_real_count(uid)
    if n and not force:
        return {'ok': False, 'code': 409, 'open_real': n,
                'error': f'Відкрито реальних угод: {n}. Без ключів бот не зможе їх '
                         'супроводжувати й закрити — спершу закрийте угоди '
                         '(або підтвердьте видалення ще раз).'}
    try:
        _db().set_setting(db_key(uid), {})
    except Exception as e:
        return {'ok': False, 'code': 500, 'error': f'Запис у БД не вдався: {e}'}
    _changed(uid)
    _notify_owner(uid, 'Ключі API видалено · реальну торгівлю вимкнено.')
    return {'ok': True, 'owner': 'user', 'message': 'Ваші ключі видалено. Реальну торгівлю вимкнено.'}


def purge(uid) -> None:
    """Видалення користувача → його ключі теж."""
    try:
        _db().set_setting(db_key(uid), {})
    except Exception:
        pass
    _changed(uid)


def test(uid) -> dict:
    k, s = load(uid)
    if not (k and s):
        return {'ok': False, 'code': 400, 'error': 'Ваші ключі не задано'}
    try:
        from core.bybit_connector import BybitConnector
        c = BybitConnector.for_keys(k, s)
        r = c.session.get_wallet_balance(accountType='UNIFIED')
    except Exception as e:
        return {'ok': False, 'auth_works': False, 'error': str(e)[:300]}
    from web.exchange_keys import FRIENDLY
    code = r.get('retCode', -1)
    if code == 0:
        return {'ok': True, 'auth_works': True, 'owner': 'user', 'key_preview': mask(k),
                'message': 'Авторизація успішна — ваші ключі робочі'}
    return {'ok': False, 'auth_works': False, 'ret_code': code,
            'friendly': FRIENDLY.get(code, r.get('retMsg') or 'невідома відповідь біржі')}
