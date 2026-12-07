"""📊 07.12: позначка в таблиці користувачів — чи є статистика і чи був сьогодні."""
import os
import subprocess
import sys

import types  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_web = types.ModuleType('web')   # пакет web без __init__ (той піднімає flask_app)
_web.__path__ = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')]
sys.modules.setdefault('web', _web)
from web import user_stats as us  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NOW = 1_780_000_000.0


def test_brief_without_stats():
    b = us.brief(us.empty(), NOW)
    assert b['has'] is False and b['last'] is None and b['online'] is False


def test_brief_with_visit():
    d = us.apply_hit(us.empty(), NOW - 3600, 'info', events=[('coin', 'BTCUSDT', None)])
    d = us.apply_hit(d, NOW - 3500, 'info', events=[('coin', 'ETHUSDT', None)])
    b = us.brief(d, NOW)
    assert b['has'] is True and b['last'] == int(NOW - 3500)
    assert b['online'] is False and b['day_coins'] == 2 and b['day_hits'] == 2
    assert us.brief(d, NOW - 3400)['online'] is True


def test_list_api_and_page():
    a = open(os.path.join(HERE, 'web', 'auth.py'), encoding='utf-8').read()
    assert "_u['usage'] = _bf.get(int(_u['id']))" in a
    p = open(os.path.join(HERE, 'web', 'admin_pages.py'), encoding='utf-8').read()
    assert '<th>Активність</th>' in p and 'usageBadge(u)' in p and "['today','Сьогодні'" in p
    i18n = open(os.path.join(HERE, 'infosite', 'js', 'i18n-ui.js'), encoding='utf-8').read()
    for k in ('"Активність"', '"● сьогодні"', '"немає статистики"'):
        assert k in i18n


def test_js_badge():
    p = open(os.path.join(HERE, 'web', 'admin_pages.py'), encoding='utf-8').read()
    i = p.index('function usageToday'); j = p.index('function renderSmtp')
    js = ("function esc(s){return String(s)};" + p[i:j]
          + "const n=Date.now()/1000;"
          "console.log(usageBadge({}).includes('немає статистики'));"
          "console.log(usageBadge({usage:{has:true,last:n-60,online:false}}).includes('сьогодні'));"
          "console.log(usageBadge({usage:{has:true,last:n-60,online:true}}).includes('онлайн'));"
          "console.log(usageBadge({usage:{has:true,last:n-5*86400}}).includes('був'));")
    out = subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout.split()
    assert out == ['true'] * 4, out


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('OK')
