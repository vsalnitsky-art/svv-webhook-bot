"""
Web module - Flask application

🗄 23.12 (етап 2): ЛІНИВИЙ пакет. Раніше `import web.<будь-що>` створював увесь
застосунок бота (create_app → БД, маршрути, TG-бот) — окремий веб-сервер
(web.web_front) імпортував би бота цілком і запускав другого TG-бота.
Тепер застосунок бота створюється лише при явному `web.flask_app` / `web.app`.
"""

__all__ = [
    'create_app',
    'get_app',
    'app'
]


def __getattr__(name):
    if name in __all__:
        from . import flask_app
        return getattr(flask_app, name)
    raise AttributeError(name)
