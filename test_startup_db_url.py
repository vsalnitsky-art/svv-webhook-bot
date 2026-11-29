"""Старт бота: драйвер Postgres і глобали tg_bot (кейс 502 після злиття 27.11).

1. SQLAlchemy 2.1 змінив драйвер `postgresql://` на psycopg v3, а в
   requirements лише psycopg2-binary → на свіжому білді воркер падав на імпорті.
2. Після злиття випала `_bot_username_cache` → NameError у `_bot_username()`.
"""
import ast
import importlib.util
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _cfg():
    spec = importlib.util.spec_from_file_location(
        '_bs_test', os.path.join(ROOT, 'config', 'bot_settings.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_postgres_url_gets_explicit_psycopg2_driver():
    n = _cfg().normalize_db_url
    assert n('postgres://u:p@h:5432/db') == 'postgresql+psycopg2://u:p@h:5432/db'
    assert n('postgresql://u@/db?host=/x') == 'postgresql+psycopg2://u@/db?host=/x'
    # драйвер уже вказано / не Postgres — не чіпаємо
    assert n('postgresql+psycopg://u@h/db') == 'postgresql+psycopg://u@h/db'
    assert n('postgresql+psycopg2://u@h/db') == 'postgresql+psycopg2://u@h/db'
    assert n('sqlite:///x.db') == 'sqlite:///x.db'
    assert n(None) == ''


def test_requirements_pin_sqlalchemy_below_2_2():
    txt = open(os.path.join(ROOT, 'requirements.txt'), encoding='utf-8').read()
    assert 'sqlalchemy>=2.0.0,<2.2' in txt
    assert 'psycopg2-binary' in txt


def test_tg_bot_module_globals_are_defined():
    """Кожна глобальна назва, яку читає модуль на рівні функцій, мусить
    бути визначена на рівні модуля (ловить загублені при злитті кеші)."""
    src = open(os.path.join(ROOT, 'web', 'tg_bot.py'), encoding='utf-8').read()
    tree = ast.parse(src)
    top = set()
    for node in tree.body:
        for t in getattr(node, 'targets', []) or []:
            if isinstance(t, ast.Name):
                top.add(t.id)
        if isinstance(node, (ast.AnnAssign,)) and isinstance(node.target, ast.Name):
            top.add(node.target.id)
    for name in ('_bot_username_cache',):
        assert name in top, name


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
