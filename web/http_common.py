"""
🌐 Спільні HTTP-заголовки бота і окремого веб-сервера (етап 2, 23.12).

ОДНЕ правило CORS / кешу для інфосайту: бот (web/flask_app.py) і веб-сервер
(web/web_front.py) кличуть ту саму функцію — відповіді обох процесів
однакові за заголовками.
"""


def apply_cors_headers(resp, path, method):
    """Живі дані інфосайту не кешуємо; крос-доменне читання для інфосайту."""
    path = path or '/'
    method = (method or 'GET').upper()
    # Живі дані інфосайту не кешуємо ні в браузері, ні в проміжному
    # проксі: підписи/версії кеша всередині бота лишаються чинними.
    if path.startswith(('/api/info/', '/api/me')) and method in ('GET', 'HEAD'):
        resp.headers['Cache-Control'] = 'no-store, no-cache, max-age=0, must-revalidate'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
    # 👤 /api/me/* — власні дані користувача (особистий watchlist інфосайту):
    # тут дозволено ще й POST. Безпечно: крос-доменна авторизація йде
    # заголовком X-Info-Token (без cookie), а cookie SameSite=Lax не
    # їде з чужого сайту — підробити запис від імені людини не можна.
    _own = path.startswith('/api/me')
    # 🛡 адмін-API крос-доменно НЕ відкриваємо (24.11)
    if path.startswith('/api/') and not path.startswith('/api/admin') and (
            method in ('GET', 'HEAD', 'OPTIONS') or (_own and method == 'POST')):
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Methods'] = (
            'GET, POST, HEAD, OPTIONS' if _own else 'GET, HEAD, OPTIONS')
        # X-API-Key (public read) and X-Info-Token (per-user login) let
        # the separately-hosted info-site authenticate cross-origin.
        resp.headers['Access-Control-Allow-Headers'] = 'Accept, Content-Type, X-API-Key, X-Info-Token'
        resp.headers['Access-Control-Max-Age'] = '86400'
    return resp
