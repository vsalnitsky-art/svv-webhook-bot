"""📊 Статистика роботи користувача — ЛИШЕ для адміністратора бота (вимога 07.12).

Дослівно: «статистику по сесіям роботи кожного користувача в боті: коли, з
якого по який день і час, які монети він моніторить, якими можливостями
(сигналами, індикаторами тощо) інфосайту користується, як часто їх вмикає. При
видаленні користувача також учитуй цю статистику, щоб вона не лишалась».

- Запис — ``user_stats_v1_<uid>`` у ``bot_settings`` (не в ``prefs``: prefs
  ріжуться до 20 000 символів, а користувач їх бачить через ``/api/me``).
- Сесія = безперервна робота без пауз довше ``SESSION_GAP`` (30 хв): початок,
  кінець, кількість запитів, джерело (🛰 інфосайт / 📊 бот), IP.
- Монети: перегляди на графіку кабінету (рахуємо ПЕРЕХІД на монету, а не кожен
  полл), додавання / прибирання з WATCHLIST. Поточний WATCHLIST береться з
  ``prefs`` під час показу.
- Можливості: що вмикав і скільки разів (шари графіка, TF OB / VOB / HL / SBR,
  підписки 🔔 SBR / ⚠ аномалій / 🛰 сетапів, ліквідність, аналіз VSV, сигнали,
  paper, малюнки, торгівля) + клієнтські інструменти графіка (індикатори,
  інструменти малювання) через ``POST /api/me/usage``.
- Пишемо в БД не частіше ``FLUSH_SEC`` (статистика в памʼяті між записами).
- ``purge(uid)`` — видалення користувача (адміном або самостійне) стирає ВСЕ.
- ЧИСТІ ``classify`` / ``apply_hit`` / ``summary`` — тести без БД.
"""
from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone

SESSION_GAP = 30 * 60
FLUSH_SEC = 60
KEEP_SESSIONS = 300
KEEP_DAYS = 120
MAX_COINS = 300
MAX_FEATURES = 200
UI_MAX_PER_CALL = 30

_SYM = re.compile(r'^[A-Z0-9]{2,30}$')
_UI = re.compile(r'^[a-z0-9_.:-]{1,40}$')

# Назви можливостей (ключ → підпис для адміна). Невідомий `ui:*` показується як є.
FEATURES = {
    'coin_view': '📈 Графік монети',
    'wl_add': '⭐ Додав монету в WATCHLIST',
    'wl_remove': '✕ Прибрав монету з WATCHLIST',
    'tf': '⏱ TF графіка',
    'ob': '🧱 OB на графіку',
    'vob': '📦 VOB на графіку',
    'hl': '📈 HH / HL / LH / LL',
    'shl': '🏁 Swing High / Low',
    'imb': '📐 IMB (FVG)',
    'sbr_layer': '🔔 SBR на графіку',
    'anom_layer': '⚠ Сигнали аномалій на графіку',
    'poc': '⚪ POC',
    'liq': '💧 Профіль ліквідності',
    'vol': '📊 Обсяг покупці / продавці',
    'sbr_sub': '🔔 Підписка SBR у Telegram',
    'anom_sub': '⚠ Підписка «Аномалії обсягу»',
    'anom_fmt': '⚠ Формат повідомлення аномалій',
    'vsv_setup_sub': '🛰 Підписка на сетап VSV SIGNALS',
    'signals': '🛰 VSV SIGNALS (перегляд)',
    'vsv_analysis': '🧠 Аналіз монети VSV SIGNALS',
    'paper': '🧪 Paper P&L',
    'drawings': '✏️ Малюнки на графіку',
    'trade': '🤖 Торгівля (налаштування / угоди)',
    'keys': '🔐 API-ключі',
    'tg_link': '🔗 Привʼязка Telegram',
    'group_join': '👥 Вступ у Telegram-групу',
}


def db_key(uid) -> str:
    return f'user_stats_v1_{int(uid)}'


def _sym(v):
    s = str(v or '').strip().upper()
    if s and not s.endswith('USDT') and _SYM.match(s + 'USDT'):
        s += 'USDT'
    return s if _SYM.match(s) else ''


def classify(path: str, method: str, args=None, body=None):
    """ЧИСТА: запит → [(kind, key, value)], kind ∈ coin | feature | wl.
    Поллінг (той самий графік кожні кілька секунд) тут дає лише 'coin' — перехід
    на НОВУ монету рахує ``apply_hit`` (порівнює з останньою в сесії)."""
    path = str(path or '')
    method = str(method or 'GET').upper()
    args = args or {}
    body = body if isinstance(body, dict) else {}
    ev = []
    if path == '/api/info/coin':
        s = _sym(args.get('symbol'))
        if s:
            ev.append(('coin', s, None))
        if str(args.get('vol') or '') in ('1', 'true'):
            ev.append(('feature', 'vol', None))
        if str(args.get('anom') or '') in ('1', 'true'):
            ev.append(('feature', 'anom_layer', None))
    elif path in ('/api/info/liq', '/api/me/liq-calc'):
        ev.append(('feature', 'liq', None))
    elif path == '/api/info/vsv-analysis':
        ev.append(('feature', 'vsv_analysis', _sym(args.get('symbol')) or None))
    elif path == '/api/info/recommended':
        ev.append(('feature', 'signals', None))
    elif path in ('/api/info/paper', '/api/info/paper/days'):
        ev.append(('feature', 'paper', None))
    elif path == '/api/me/drawings' and method == 'POST':
        ev.append(('feature', 'drawings', _sym(body.get('symbol')) or None))
    elif path.startswith('/api/me/keys') and method == 'POST':
        ev.append(('feature', 'keys', None))
    elif (path == '/api/me/trading' or path.startswith('/api/me/tm')) and method == 'POST':
        ev.append(('feature', 'trade', path.rsplit('/', 1)[-1]))
    elif path == '/api/me/tg-link' and method == 'POST':
        ev.append(('feature', 'tg_link', None))
    elif path == '/api/me/group-join' and method == 'POST':
        ev.append(('feature', 'group_join', None))
    elif path == '/api/me/watchlist' and method == 'POST':
        if body.get('add'):
            s = _sym(body.get('add'))
            if s:
                ev.append(('wl', 'add', s))
                ev.append(('feature', 'wl_add', s))
        if body.get('remove'):
            s = _sym(body.get('remove'))
            if s:
                ev.append(('wl', 'remove', s))
                ev.append(('feature', 'wl_remove', s))
        if body.get('tf'):
            ev.append(('feature', 'tf', str(body['tf'])[:6]))
        for k, f in (('ob_tf', 'ob'), ('vob_tf', 'vob'), ('hl_tf', 'hl'), ('shl_tf', 'shl'),
                     ('sbr_tf', 'sbr_layer')):
            if k in body:
                v = str(body.get(k) or '')[:6]
                ev.append(('feature', f, 'off' if v in ('', 'off') else v))
        for k, f in (('show_imb', 'imb'), ('show_sbr', 'sbr_layer'), ('show_shl', 'shl'),
                     ('show_anom', 'anom_layer')):
            if k in body:
                ev.append(('feature', f, 'on' if body.get(k) else 'off'))
        if 'poc_days' in body or 'poc_tf' in body:
            ev.append(('feature', 'poc', f"{body.get('poc_days', '')}/{body.get('poc_tf', '')}"))
        for k, f in (('sbr', 'sbr_sub'), ('anom', 'anom_sub'), ('vsv_setup', 'vsv_setup_sub')):
            d = body.get(k)
            if isinstance(d, dict):
                on = bool(d.get('tfs') if k == 'sbr' else d.get('on'))
                ev.append(('feature', f, ('on:' if on else 'off:') + (_sym(d.get('symbol')) or '?')))
        if 'anom_fmt' in body:
            ev.append(('feature', 'anom_fmt', str(body.get('anom_fmt'))[:8]))
    return ev


def ui_events(names):
    """ЧИСТА: клієнтські можливості (`POST /api/me/usage {f:[...]}`) → події.
    Дані з браузера недовірені: лише короткі імена з безпечних символів."""
    out = []
    for n in list(names or [])[:UI_MAX_PER_CALL]:
        n = str(n or '').strip().lower()
        if _UI.match(n):
            out.append(('feature', 'ui:' + n, None))
    return out


def _day(ts) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime('%Y-%m-%d')


def empty() -> dict:
    return {'v': 1, 'first': None, 'last': None, 'hits': 0, 'sessions': [],
            'coins': {}, 'features': {}, 'days': {}, 'wl_log': []}


def apply_hit(data: dict, now: float, src: str = 'info', ip: str = '', events=None,
              count_hit: bool = True) -> dict:
    """ЧИСТА: врахувати один запит. Нова сесія — якщо від кінця попередньої
    минуло ≥ SESSION_GAP. Монета зараховується, лише коли вона ІНША, ніж
    останній графік цієї сесії (полли тієї самої монети не накручують)."""
    d = data if isinstance(data, dict) and data.get('v') == 1 else empty()
    now = float(now)
    ss = d.setdefault('sessions', [])
    cur = ss[-1] if ss else None
    if cur is None or now - float(cur.get('e') or 0) >= SESSION_GAP:
        cur = {'s': int(now), 'e': int(now), 'n': 0, 'src': {}, 'ip': (ip or '')[:45],
               'coins': [], 'f': {}}
        ss.append(cur)
        if len(ss) > KEEP_SESSIONS:
            del ss[:-KEEP_SESSIONS]
    prev_e = float(cur.get('e') or now)
    cur['e'] = int(now)
    if count_hit:
        cur['n'] = int(cur.get('n') or 0) + 1
        sr = cur.setdefault('src', {})
        sr[src] = int(sr.get(src) or 0) + 1
        d['hits'] = int(d.get('hits') or 0) + 1
    if ip and not cur.get('ip'):
        cur['ip'] = ip[:45]
    d['first'] = d.get('first') or int(now)
    d['last'] = int(now)
    day = d.setdefault('days', {}).setdefault(_day(now), {'hits': 0, 'sec': 0})
    if count_hit:
        day['hits'] = int(day.get('hits') or 0) + 1
    if 0 < now - prev_e < SESSION_GAP:
        day['sec'] = int(day.get('sec') or 0) + int(now - prev_e)
    if len(d['days']) > KEEP_DAYS:
        for k in sorted(d['days'])[:-KEEP_DAYS]:
            d['days'].pop(k, None)
    for kind, key, val in events or []:
        if kind == 'coin':
            if cur.get('last_coin') == key:
                continue
            cur['last_coin'] = key
            c = d.setdefault('coins', {}).setdefault(key, {'n': 0, 'first': int(now), 'last': 0})
            c['n'] = int(c.get('n') or 0) + 1
            c['last'] = int(now)
            if key not in cur['coins']:
                cur['coins'] = (cur['coins'] + [key])[-40:]
            _bump(d, cur, 'coin_view', key, now)
        elif kind == 'wl':
            lg = d.setdefault('wl_log', [])
            lg.append({'t': int(now), 'a': key, 's': val})
            del lg[:-200]
        elif kind == 'feature':
            _bump(d, cur, key, val, now)
    if len(d.get('coins') or {}) > MAX_COINS:
        for k, _v in sorted(d['coins'].items(), key=lambda kv: kv[1].get('last') or 0)[:-MAX_COINS]:
            d['coins'].pop(k, None)
    return d


def _bump(d, cur, key, val, now):
    f = d.setdefault('features', {})
    if key not in f and len(f) >= MAX_FEATURES:
        return
    x = f.setdefault(key, {'n': 0, 'on': 0, 'off': 0, 'first': int(now), 'last': 0, 'vals': {}})
    x['n'] = int(x.get('n') or 0) + 1
    x['last'] = int(now)
    sv = str(val) if val is not None else ''
    if sv == 'off' or sv.startswith('off:'):
        x['off'] = int(x.get('off') or 0) + 1
    else:
        x['on'] = int(x.get('on') or 0) + 1
    if sv and sv not in ('on', 'off'):
        vk = sv[:30]
        vs = x.setdefault('vals', {})
        if vk in vs or len(vs) < 30:
            vs[vk] = int(vs.get(vk) or 0) + 1
    cf = cur.setdefault('f', {})
    cf[key] = int(cf.get(key) or 0) + 1


def summary(data: dict, watchlist=None, now: float = None) -> dict:
    """ЧИСТА: що показати адміну."""
    d = data if isinstance(data, dict) and data.get('v') == 1 else empty()
    now = float(now if now is not None else time.time())
    ss = list(d.get('sessions') or [])
    tot = sum(max(0, int(s.get('e') or 0) - int(s.get('s') or 0)) for s in ss)
    feats = []
    for k, x in (d.get('features') or {}).items():
        lbl = FEATURES.get(k)
        if lbl is None and k.startswith('ui:'):
            lbl = '🖱 ' + k[3:]
        feats.append({'key': k, 'label': lbl or k, 'n': x.get('n', 0), 'on': x.get('on', 0),
                      'off': x.get('off', 0), 'first': x.get('first'), 'last': x.get('last'),
                      'vals': dict(sorted((x.get('vals') or {}).items(), key=lambda kv: -kv[1])[:8])})
    feats.sort(key=lambda f: (-int(f['n'] or 0), f['key']))
    coins = [{'symbol': k, 'n': v.get('n', 0), 'first': v.get('first'), 'last': v.get('last')}
             for k, v in (d.get('coins') or {}).items()]
    coins.sort(key=lambda c: (-int(c['n'] or 0), c['symbol']))
    days = [{'day': k, 'hits': v.get('hits', 0), 'sec': v.get('sec', 0)}
            for k, v in sorted((d.get('days') or {}).items())][-30:]
    online = bool(ss and now - int(ss[-1].get('e') or 0) < SESSION_GAP)
    return {'first': d.get('first'), 'last': d.get('last'), 'hits': d.get('hits', 0),
            'sessions_n': len(ss), 'total_sec': tot, 'online': online,
            'sessions': [{k: s.get(k) for k in ('s', 'e', 'n', 'src', 'ip', 'coins', 'f')}
                         for s in ss[-50:]][::-1],
            'coins': coins[:60], 'watchlist': list(watchlist or []), 'features': feats,
            'days': days, 'wl_log': list(d.get('wl_log') or [])[-40:][::-1]}


def brief(data: dict, now: float = None) -> dict:
    """ЧИСТА (07.12): короткий стан для таблиці користувачів — чи є статистика,
    останній візит (epoch; «сьогодні» визначає сторінка годинником ПК), онлайн,
    і що за останню добу (UTC-день візиту)."""
    d = data if isinstance(data, dict) and data.get('v') == 1 else empty()
    now = float(now if now is not None else time.time())
    ss = list(d.get('sessions') or [])
    last = d.get('last')
    if not last or not ss:
        return {'has': False, 'last': None, 'online': False, 'sessions_n': 0,
                'day_hits': 0, 'day_sec': 0, 'day_coins': 0}
    dk = _day(last)
    day = (d.get('days') or {}).get(dk) or {}
    coins = set()
    for s in ss:
        if _day(s.get('e') or s.get('s') or 0) == dk:
            coins.update(s.get('coins') or [])
    return {'has': True, 'last': int(last), 'first': d.get('first'),
            'online': bool(now - int(ss[-1].get('e') or 0) < SESSION_GAP),
            'sessions_n': len(ss), 'hits': int(d.get('hits') or 0),
            'day_hits': int(day.get('hits') or 0), 'day_sec': int(day.get('sec') or 0),
            'day_coins': len(coins)}


def briefs(uids, now=None) -> dict:
    """{uid: brief} для списку користувачів (памʼять, інакше БД)."""
    out = {}
    for u in uids or []:
        try:
            out[int(u)] = brief(load(u), now)
        except Exception:
            pass
    return out


# ── сховище (памʼять + запис у БД не частіше FLUSH_SEC) ──────────────────
_lock = threading.Lock()
_mem: dict = {}            # uid → data
_dirty: set = set()
_flush_at = [0.0]


def _db():
    from storage.db_operations import get_db
    return get_db()


def load(uid) -> dict:
    uid = int(uid)
    with _lock:
        if uid in _mem:
            return _mem[uid]
    try:
        d = _db().get_setting(db_key(uid), None)
    except Exception:
        d = None
    d = d if isinstance(d, dict) and d.get('v') == 1 else empty()
    with _lock:
        _mem.setdefault(uid, d)
        return _mem[uid]


_forwarder = None          # 🗄 етап 2: окремий веб-сервер шле події боту (Redis)


def set_forwarder(fn) -> None:
    """Веб-сервер (web_front) НЕ пише статистику в БД сам — два процеси
    перезаписували б той самий запис. Події йдуть через fn у бот."""
    global _forwarder
    _forwarder = fn


def track_request(uid, path, method, args=None, body=None, via_token=False, ip='',
                  status=200, now=None) -> None:
    """Хук після кожного запиту авторизованого користувача (auth.after_request).
    Статика / помилки не рахуються. Нічого не кидає."""
    if _forwarder is not None:
        try:
            _forwarder({'uid': uid, 'path': str(path or ''), 'method': str(method or 'GET'),
                        'args': dict(args or {}), 'body': body if isinstance(body, dict) else None,
                        'via_token': bool(via_token), 'ip': str(ip or ''),
                        'status': int(status or 200), 't': time.time() if now is None else now})
        except Exception:
            pass
        return
    try:
        path = str(path or '')
        if status >= 400 or path.startswith(('/static/', '/info/', '/favicon')) or path == '/info':
            return
        if path in ('/api/me/usage',):
            return                       # клієнтський маяк пише сам (без зайвого «запиту»)
        src = 'info' if (via_token or path.startswith(('/api/info/', '/api/me', '/cabinet'))) else 'bot'
        record(uid, classify(path, method, args, body), src, ip, now)
    except Exception:
        pass


def record(uid, events, src='info', ip='', now=None, count_hit=True) -> None:
    if uid is None:
        return
    now = time.time() if now is None else now
    d = load(uid)
    with _lock:
        _mem[int(uid)] = apply_hit(d, now, src, ip, events, count_hit)
        _dirty.add(int(uid))
    if now - _flush_at[0] >= FLUSH_SEC:
        _flush_at[0] = now               # запис у БД — у фоні, запит не чекає
        threading.Thread(target=flush, args=(now,), daemon=True, name='user-stats-flush').start()


def flush(now=None) -> int:
    _flush_at[0] = time.time() if now is None else now
    with _lock:
        todo = [(u, _mem.get(u)) for u in list(_dirty)]
        _dirty.clear()
    n = 0
    for uid, d in todo:
        if d is None:
            continue
        try:
            _db().set_setting(db_key(uid), d)
            n += 1
        except Exception:
            with _lock:
                _dirty.add(uid)
    return n


def apply_remote(items) -> int:
    """📊 Бот: події від окремого веб-сервера → та сама статистика."""
    n = 0
    for it in items or []:
        try:
            track_request(it.get('uid'), it.get('path'), it.get('method'), it.get('args'),
                          it.get('body'), it.get('via_token'), it.get('ip'),
                          int(it.get('status') or 200), it.get('t'))
            n += 1
        except Exception:
            pass
    return n


_drain_started = [False]


def start_remote_drain(pop, every=5.0) -> bool:
    """Бот: потік, що раз на `every` с забирає події веб-сервера (pop(n) → [..])."""
    if _drain_started[0] or _forwarder is not None:
        return False
    _drain_started[0] = True

    def _loop():
        while True:
            try:
                while True:
                    items = pop(500)
                    if not items:
                        break
                    apply_remote(items)
                    if len(items) < 500:
                        break
            except Exception as e:
                print(f"[USAGE] drain: {e}")
            time.sleep(every)
    threading.Thread(target=_loop, name='usage-drain', daemon=True).start()
    return True


def get(uid, watchlist=None) -> dict:
    return summary(load(uid), watchlist)


def purge(uid) -> None:
    """Видалення користувача → уся його статистика теж (памʼять і БД)."""
    uid = int(uid)
    with _lock:
        _mem.pop(uid, None)
        _dirty.discard(uid)
    try:
        db = _db()
        if hasattr(db, 'delete_setting'):
            db.delete_setting(db_key(uid))
        else:
            db.set_setting(db_key(uid), {})
    except Exception:
        pass
