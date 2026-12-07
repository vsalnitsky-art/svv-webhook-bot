"""📊 Статистика роботи користувача (лише адміну) · 🗑 самостійне видалення акаунта ·
👥 вступ нових користувачів у Telegram-групу лише за кнопкою (вимога 07.12).

Справжній Flask + тимчасова SQLite (python3 test_user_stats_delete_0712.py)."""
import importlib
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
_TMP = tempfile.mkdtemp()
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 't.db')
os.environ.pop('TELEGRAM_BOT_TOKEN', None)
sys.path.insert(0, ROOT)
import types  # noqa: E402
# пакет web без __init__ (той піднімає весь flask_app і Postgres-міграції)
_web = types.ModuleType('web')
_web.__path__ = [os.path.join(ROOT, 'web')]
sys.modules.setdefault('web', _web)

from web import user_stats as us  # noqa: E402


class _FakeDB:                   # get_db() на SQLite не піднімається (Postgres-міграції)
    def __init__(self):
        self.d = {}

    def get_setting(self, k, default=None):
        return json.loads(json.dumps(self.d[k])) if k in self.d else default

    def set_setting(self, k, v):
        self.d[k] = json.loads(json.dumps(v))

    def delete_setting(self, k):
        self.d.pop(k, None)


FAKE = _FakeDB()
us._db = lambda: FAKE

T0 = 1_800_000_000


def _src(rel):
    return open(os.path.join(ROOT, rel), encoding='utf-8').read()


# ── 1. ЧИСТА статистика ────────────────────────────────────────────────────
def test_sessions_coins_and_features():
    d = us.empty()
    for i in range(10):                         # полл тієї самої монети щокілька секунд
        d = us.apply_hit(d, T0 + i * 5, 'info', '1.2.3.4',
                         us.classify('/api/info/coin', 'GET', {'symbol': 'BTCUSDT'}))
    assert d['coins']['BTCUSDT']['n'] == 1 and len(d['sessions']) == 1
    d = us.apply_hit(d, T0 + 60, 'info', '', us.classify('/api/info/coin', 'GET', {'symbol': 'ETH'}))
    d = us.apply_hit(d, T0 + 70, 'info', '', us.classify('/api/info/coin', 'GET', {'symbol': 'BTCUSDT'}))
    assert d['coins']['BTCUSDT']['n'] == 2 and d['coins']['ETHUSDT']['n'] == 1
    # нова сесія після паузи ≥ 30 хв
    d = us.apply_hit(d, T0 + 70 + us.SESSION_GAP + 1, 'bot', '', [])
    assert len(d['sessions']) == 2 and d['sessions'][0]['e'] == T0 + 70
    ev = us.classify('/api/me/watchlist', 'POST', {}, {'add': 'sol', 'show_imb': True, 'vob_tf': 'off',
                                                       'anom': {'symbol': 'SOL', 'on': True}})
    d = us.apply_hit(d, T0 + 2000, 'info', '', ev)
    f = d['features']
    assert f['wl_add']['n'] == 1 and f['imb']['on'] == 1 and f['vob']['off'] == 1
    assert f['anom_sub']['vals'] == {'on:SOLUSDT': 1}
    assert d['wl_log'][-1] == {'t': T0 + 2000, 'a': 'add', 's': 'SOLUSDT'}
    s = us.summary(d, ['BTCUSDT'], now=T0 + 2010)
    assert s['online'] and s['sessions_n'] == 2 and s['coins'][0]['symbol'] == 'BTCUSDT'
    assert s['watchlist'] == ['BTCUSDT'] and s['total_sec'] == 70 + (2000 - 1871), s['total_sec']


def test_client_events_are_sanitized():
    ev = us.ui_events(['ind:volume', 'draw:arc', '<script>', 'x' * 60] + ['a'] * 50)
    assert ('feature', 'ui:ind:volume', None) in ev and ('feature', 'ui:draw:arc', None) in ev
    assert all(e[1] != 'ui:<script>' for e in ev) and len(ev) <= us.UI_MAX_PER_CALL


def test_static_and_errors_are_not_counted():
    us.purge(999)
    us.track_request(999, '/info/js/app.js', 'GET', status=200)
    us.track_request(999, '/api/info/coin', 'GET', {'symbol': 'BTC'}, status=500)
    assert us.load(999).get('hits') == 0
    us.track_request(999, '/api/info/coin', 'GET', {'symbol': 'BTC'}, via_token=True, status=200)
    assert us.load(999)['hits'] == 1 and us.load(999)['sessions'][-1]['src'] == {'info': 1}
    us.purge(999)


# ── 2-3. Flask: самовидалення, група за кнопкою, статистика лише адміну ──
def _app():
    from flask import Flask
    from storage.db_models import Base, engine
    Base.metadata.create_all(engine)
    auth = importlib.import_module('web.auth')
    app = Flask(__name__)
    app.secret_key = 'test'
    auth.install_auth_gate(app)
    auth.register_auth_routes(app)
    return app, auth


def _login(app, auth, uid):
    c = app.test_client()
    tok = 'tok%d' % uid
    auth._update_user(uid, session_token=tok)
    with c.session_transaction() as s:
        s['uid'] = uid
        s['stok'] = tok
    return c


def test_flow_group_delete_and_admin_stats():
    from werkzeug.security import generate_password_hash  # noqa: F401
    app, auth = _app()
    admin = auth.create_user('admin@example.test', 'adminpass1', is_admin=True,
                             email_confirmed=True, approved=True)
    uid = auth.create_user('trader@example.test', 'secretpass1', email_confirmed=True,
                           approved=True, telegram_chat_id='555')
    u = auth.get_user_by_id(uid)
    # 👥 новий — вступає в групу сам; старий (без позначки) — як і раніше
    assert auth._load_prefs(u).get('grp_optin') is True
    assert not auth.group_invite_allowed(auth._load_prefs(u)) and auth.group_invite_allowed({})
    assert auth.group_invite_allowed({'grp_optin': True, 'grp_joined': True})
    assert auth.group_invite_allowed_chat('555') is False
    sent = []
    import web.tg_bot as tgb
    tgb.invite_user_to_group = lambda chat, back=False: (sent.append(chat), True)[1]
    tgb.notify_category = lambda *a, **k: True
    tgb.forget_bot_user = lambda chat: sent.append('forget:' + str(chat))
    c = _login(app, auth, uid)
    st = c.get('/api/me/group').get_json()
    assert st['optin'] and not st['joined'] and st['can']
    assert c.post('/api/me/group-join', json={}).get_json()['ok'] is False      # без підтвердження
    r = c.post('/api/me/group-join', json={'confirm': True}).get_json()
    assert r['ok'] and sent == ['555'] and auth.group_invite_allowed_chat('555') is True
    # 📊 робота користувача пишеться, бачить її лише адмін
    c.get('/api/me/group')
    c.post('/api/me/usage', json={'f': ['ind:volume']})
    assert c.get('/api/admin/users/%d/stats' % uid).status_code == 403
    ca = _login(app, auth, admin)
    d = ca.get('/api/admin/users/%d/stats' % uid).get_json()
    assert d['ok'] and d['stats']['hits'] >= 2
    keys = {f['key'] for f in d['stats']['features']}
    assert 'group_join' in keys and 'ui:ind:volume' in keys
    us.flush()
    get_db = lambda: FAKE  # noqa: E731
    assert get_db().get_setting(us.db_key(uid), None)
    # 🗑 самостійне видалення: невірний пароль / без слова — відмова
    assert c.post('/api/me/delete', json={'password': 'x', 'confirm': 'ВИДАЛИТИ'}).get_json()['ok'] is False
    assert c.post('/api/me/delete', json={'password': 'secretpass1', 'confirm': 'так'}).get_json()['ok'] is False
    from web import user_drawings
    user_drawings._db = lambda: FAKE
    user_drawings.save(uid, {'BTCUSDT': [{'id': 'a'}]})
    r = c.post('/api/me/delete', json={'password': 'secretpass1', 'confirm': 'видалити'}).get_json()
    assert r['ok'], r
    u = auth.get_user_by_id(uid)
    assert u is not None, 'запис лишається'
    p = auth._load_prefs(u)
    assert p['deleted'] and p['deleted_by'] == 'self' and p['deleted_email'] == 'tr***@example.test'
    assert u.disabled and not u.approved and not u.telegram_chat_id and u.email.startswith('deleted-')
    assert auth.get_user_by_email('trader@example.test') is None          # адресу можна зареєструвати знову
    assert 'forget:555' in sent and user_drawings.load(uid) == {}
    assert not get_db().get_setting(us.db_key(uid), None)                  # статистику стерто
    assert c.get('/api/me/group').status_code in (302, 401, 403)           # сесії більше немає
    lst = {x['id']: x for x in auth.list_users()}
    assert lst[uid]['deleted'] and lst[uid]['deleted_by'] == 'self'
    # адміністратор сам себе так не видаляє
    assert ca.post('/api/me/delete', json={'password': 'adminpass1', 'confirm': 'ВИДАЛИТИ'}).get_json()['ok'] is False


def test_admin_hard_delete_purges_stats_and_tg_gates():
    a = _src('web/auth.py')
    i = a.index('def _delete_user(')
    assert 'user_stats.purge(uid)' in a[i:a.index('def _load_prefs', i)]
    t = _src('web/tg_bot.py')
    assert t.count('_grp_allowed(') >= 4       # привʼязка, повернення, заявка, визначення
    assert 'group_invite_allowed(_pf)' in a     # схвалення адміном — без запрошення новому


def test_ui_pieces():
    ap = _src('web/admin_pages.py')
    assert 'function grpJoin(' in ap and 'function delAcc(' in ap and "/api/me/group-join" in ap
    assert 'function statsLoad(' in ap and '🗑 видалено' in ap
    js = _src('infosite/js/app.js')
    assert '"/api/me/usage"' in js and 'function usageNote(' in js
    ui = _src('infosite/js/i18n-ui.js')
    assert '"🗑 Видалити мій акаунт"' in ui and '"👥 Приєднатися до групи"' in ui


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f()
                print('✓', k)
            except Exception as e:
                import traceback
                traceback.print_exc()
                fails += 1
                print('✗', k, repr(e))
    print('OK' if not fails else f'FAIL {fails}')
    sys.exit(1 if fails else 0)
