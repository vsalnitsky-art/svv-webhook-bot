"""
🗄 Окремий веб-сервер інфосайту (етап 2 переходу, 23.12).

Що робить:
  • GET-запити до СПІЛЬНИХ розділів інфосайту (info_portal.SHARED_PATHS: графік
    монети, сигнали, QM, READY, Funding, Decision, карта QM) віддає з готових
    знімків у Redis, які записав бот (етап 1). Перевірка входу й прав — той самий
    `web.auth` і та сама БД, що в боті; обробка відповіді — той самий код
    (`info_portal.register_shared_routes`).
  • Знімка немає / він старіший за власний кеш бота → запит ПРОКСІЮЄТЬСЯ боту
    (127.0.0.1:10000), бот рахує, публікує знімок, наступні запити — з Redis.
  • Усе інше (особисті книги, кабінет, торгівля, сторінки бота) — завжди боту.

Чого НЕ робить: не запускає жодного рушія, не торгує, не пише статистику в БД
(події йдуть боту через Redis — `user_stats.set_forwarder`).

Запуск (окрема служба):
    gunicorn --workers 2 --threads 8 --bind 127.0.0.1:8001 "web.web_front:app"
"""

import os
import json
import time
import threading
import http.client

from flask import Flask, Response, request, jsonify

UPSTREAM = os.getenv('BOT_UPSTREAM', '127.0.0.1:10000')
PROXY_TIMEOUT = float(os.getenv('FRONT_PROXY_TIMEOUT', '300'))
CHUNK = 64 * 1024
# hop-by-hop заголовки не пересилаються (RFC 7230 §6.1)
HOP = frozenset(('connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
                 'te', 'trailer', 'trailers', 'transfer-encoding', 'upgrade'))

_stats_lock = threading.Lock()
_stats = {'local': 0, 'miss': 0, 'proxied': 0, 'proxy_err': 0, 'since': time.time(),
          'last_proxy_err': ''}


def _bump(k, err=''):
    with _stats_lock:
        _stats[k] = _stats.get(k, 0) + 1
        if err:
            _stats['last_proxy_err'] = err[:200]


def is_local(path, method):
    """ЧИСТА: чи обслуговує запит сам веб-сервер (інакше — бот)."""
    from web.info_portal import SHARED_PATHS
    return (method or 'GET').upper() in ('GET', 'HEAD') and (path or '') in SHARED_PATHS


def upstream_headers(headers, host):
    """ЧИСТА: заголовки запиту → для бота (без hop-by-hop, Host — як у клієнта)."""
    out = {}
    for k, v in headers:
        lk = k.lower()
        if lk in HOP or lk in ('host', 'content-length'):
            continue
        out[k] = v
    out['Host'] = host
    return out


def response_headers(pairs):
    """ЧИСТА: заголовки відповіді бота → клієнту (Set-Cookie може бути кілька)."""
    return [(k, v) for k, v in pairs if k.lower() not in HOP]


def proxy_to_bot():
    """Переслати поточний запит боту і віддати його відповідь як є (потоком)."""
    host, _, port = UPSTREAM.partition(':')
    qs = request.query_string.decode('latin-1') if request.query_string else ''
    target = request.path + ('?' + qs if qs else '')
    body = request.get_data(cache=False) or None
    hdrs = upstream_headers(request.headers.items(), request.host)
    try:
        conn = http.client.HTTPConnection(host, int(port or 80), timeout=PROXY_TIMEOUT)
        conn.request(request.method, target, body=body, headers=hdrs)
        r = conn.getresponse()
    except Exception as e:
        _bump('proxy_err', f'{type(e).__name__}: {e}')
        return jsonify({'ok': False, 'error': 'bot_unavailable',
                        'reason': 'Бот тимчасово недоступний'}), 502
    _bump('proxied')

    def _gen():
        try:
            while True:
                chunk = r.read(CHUNK)
                if not chunk:
                    break
                yield chunk
        finally:
            conn.close()
    # потокова відповідь: після-обробники auth (вставка «чипа» в HTML) її не
    # чіпають — сторінки бота вже готові
    return Response(_gen(), status=r.status, headers=response_headers(r.getheaders()),
                    direct_passthrough=True)


def _usage_forward(item):
    from web.info_portal import _snapshot_store
    ss = _snapshot_store()
    if ss:
        ss.usage_push(item)


def health():
    from web import info_portal
    ss = info_portal._snapshot_store()
    with _stats_lock:
        st = dict(_stats)
    return {'ok': True, 'role': 'web_front', 'pid': os.getpid(), 'upstream': UPSTREAM,
            'uptime_sec': int(time.time() - st.pop('since', time.time())),
            'redis': (ss.status() if ss else {'configured': False}), **st}


def create_app():
    from web import info_portal, user_stats
    from web.auth import install_auth_gate, current_user, _perms_mod

    info_portal.FRONT_MODE = True
    user_stats.set_forwarder(_usage_forward)

    app = Flask(__name__, static_folder=None)
    app.secret_key = os.getenv('FLASK_SECRET_KEY', 'sleeper-ob-bot-secret-key-change-me')

    @app.before_request
    def _front_dispatch():
        # ПЕРШИМ: не наш запит → одразу боту (його гейт вирішує сам)
        p = request.path or '/'
        if p == '/api/front/health':
            # без даних користувачів: лише лічильники і стан Redis
            return jsonify(health())
        if request.method == 'OPTIONS' and p.startswith('/api/'):
            return ('', 204)
        if not is_local(p, request.method):
            return proxy_to_bot()
        return None

    # той самий гейт входу / прав / заголовків безпеки, що в боті
    install_auth_gate(app)

    @app.after_request
    def _cors(resp):
        try:
            from web.http_common import apply_cors_headers
            apply_cors_headers(resp, request.path, request.method)
        except Exception:
            pass
        return resp

    def _me():
        return current_user()

    def _perms(u=None):
        return _perms_mod().of_user(_me() if u is None else u)

    def _no(key):
        return jsonify({'ok': False, 'error': 'no_perm', 'perm': key,
                        'reason': 'Адміністратор не надав доступ до цього розділу'}), 403

    info_portal.register_shared_routes(app, _me, _perms, _no)

    @app.errorhandler(info_portal.SnapMiss)
    def _miss(_e):
        _bump('miss')
        return proxy_to_bot()

    @app.after_request
    def _count(resp):
        if (getattr(resp, 'direct_passthrough', False) is False
                and is_local(request.path, request.method) and resp.status_code < 400):
            _bump('local')
        return resp

    # кінцеві точки, на які гейт будує url_for (редиректи HTML-сторінок);
    # до них запит не доходить — _front_dispatch уже переслав його боту
    for rule, ep in (('/login', 'auth_login'), ('/pending', 'auth_pending')):
        app.add_url_rule(rule, ep, proxy_to_bot)
    return app


app = create_app() if os.getenv('WEB_FRONT_NO_APP') != '1' else None
