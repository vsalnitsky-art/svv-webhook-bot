"""01.12: повідомлення будильника — особисто в головний бот, ніколи в групу."""
import ast
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _fn(path, name):
    src = open(os.path.join(ROOT, path), encoding='utf-8').read()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n, ast.get_source_segment(src, n)
    raise AssertionError(name)


def _pure(path, name):
    node, _ = _fn(path, name)
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
    return ns[name]


def test_group_id_is_never_a_personal_chat():
    f = _pure('web/tg_bot.py', 'personal_chat_of')
    assert f('123', []) == ['123']
    assert f('-1001234', ['555']) == ['555']          # група → чат адміна
    assert f('-1001234', ['-99', '']) == []            # лише групи → нікуди
    assert f('', ['555', '555', '777']) == ['555', '777']


def test_alarm_goes_only_through_personal_chats():
    _, src = _fn('detection/sbr_signals.py', '_default_admin_notify')
    assert 'admin_personal_chats' in src and 'tg_send' in src
    assert 'notify_category' not in src and '_admin_chat()' not in src
    _, fire = _fn('detection/sbr_signals.py', '_alarm_fire')
    assert '_admin_notify or _default_admin_notify' in fire
    assert 'notify_category' not in fire


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
