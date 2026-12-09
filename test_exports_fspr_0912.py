"""09.12: ⬇ одна гармошка «Вивантаження даних» з усіма експортами +
💰 тумблер «Funding — Пружина» запамʼятовується (і показується вірно при
згорнутій гармошці)."""
import os
import re

import test_funding_spring as tf

_ROOT = os.path.dirname(os.path.abspath(__file__))
_HTML = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
_APP = open(os.path.join(_ROOT, 'web', 'flask_app.py'), encoding='utf-8').read()


def _check(c, m):
    if not c:
        raise AssertionError(m)


def test_every_export_route_is_in_the_panel():
    routes = set(re.findall(r"@app\.route\('(/api/[^']*export[^']*)'", _APP))
    _check(len(routes) >= 8, f'знайдено маршрутів: {routes}')
    i = _HTML.index('const _EXPORTS = [')
    block = _HTML[i:_HTML.index('];', i)]
    for r in routes:
        _check(r in block, f'маршрут {r} відсутній у гармошці «Вивантаження»')
    for k in ('dis', 'entries', 'exits', 'sls', 'trail', 'ovob'):
        _check(f'kind={k}' in block, f'тінь ШІ {k} відсутня')
    _check(block.count(" d: '") >= len(routes), 'кожен пункт має пояснення')
    print('✓ усі маршрути експорту — в одній гармошці з поясненням')


def test_panel_wired():
    _check('id="exports-body"' in _HTML and 'id="exports-caret"' in _HTML, 'розмітка гармошки')
    _check("_PANEL_IDS = ['exports'" in _HTML, 'гармошка в _PANEL_IDS')
    print('✓ гармошка підключена')


def test_fspr_toggle_not_checked_in_markup_and_read_when_collapsed():
    _check('id="fspr-enabled" checked' not in _HTML, 'тумблер не має стояти checked у розмітці')
    _check('fsprLoadEnabled' in _HTML and "state?light=1" in _HTML, 'стан тумблера читається завжди')
    _check("request.args.get('light')" in _APP, 'легкий стан на сервері')
    print('✓ тумблер показує стан сервера і при згорнутій гармошці')


def test_fspr_disabled_survives_restart_and_failed_write_is_reported():
    db = tf._DB()
    e = tf._eng(['AAAUSDT'], tf._Net(tf.NOW0), db=db)
    r = e.update_settings({'enabled': False})
    _check(r.get('saved') is True and 'saved' not in db.d[tf.fs.DB_SETTINGS], 'запис і чистий блоб')
    e2 = tf._eng(['AAAUSDT'], tf._Net(tf.NOW0), db=db)
    _check(e2.is_enabled() is False, 'після рестарту лишається вимкненим')

    class Bad(tf._DB):
        def set_setting(self, k, v):
            return False
    e3 = tf._eng(['AAAUSDT'], tf._Net(tf.NOW0), db=Bad())
    _check(e3.update_settings({'enabled': False}).get('saved') is False, 'збій БД видно')
    print('✓ вимкнений тумблер переживає рестарт; збій запису видно')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            f()
    print('OK')
