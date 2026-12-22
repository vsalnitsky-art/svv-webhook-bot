"""22.12: 🏦 реальна торгівля на інфосайті — той самий блок, що тестовий рахунок,
дані реальної книги (факт Bybit); 🔐 захист ключів (перевірка прав на біржі,
пароль, ліміт спроб, повідомлення власнику); 🛡 заголовки захисту; привітання."""
import ast
import importlib.util
import os
import subprocess
import sys
import types

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
_SRC = lambda *p: open(os.path.join(_ROOT, *p), encoding='utf-8').read()


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


if 'web' not in sys.modules:                       # пакет web тягне flask — без нього
    _w = types.ModuleType('web')
    _w.__path__ = [os.path.join(_ROOT, 'web')]
    sys.modules['web'] = _w
sys.modules.setdefault('web.exchange_keys', _load('web.exchange_keys', ('web', 'exchange_keys.py')))
ip = _load('_t_ip2212', ('web', 'info_portal.py'))
uk = _load('_t_uk2212', ('web', 'user_keys.py'))


def _fn(path, name):
    """Окрема функція модуля, що тягне flask (auth.py), — з AST, без імпорту."""
    tree = ast.parse(_SRC(*path))
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', '').startswith('SEC_') for t in n.targets):
            exec(compile(ast.Module([n], []), 'x', 'exec'), out)
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            exec(compile(ast.Module([n], []), 'x', 'exec'), out)
            return out[name]
    raise AssertionError(name)


# ── 🏦 джерело реальної книги ───────────────────────────────────────────────
def test_real_source_needs_admin_permission():
    assert ip.real_source({}, True) == 'bot'
    assert ip.real_source({'term_real': True}, False) == 'own'
    assert ip.real_source({'trade_real': True}, False) == 'own'
    assert ip.real_source({'term_paper': True, 'sec_paper': True}, False) == ''
    assert ip.real_source(None, False) == ''


def test_real_views_use_exchange_numbers():
    c = {'symbol': 'BTCUSDT', 'side': 'LONG', 'pnl_pct': 1.2, 'pnl_usd': 12.5, 'closed_at': 5,
         'reason': 'manual_tp', 'pnl_source': 'exchange',
         'exchange': {'roi_pct': 12.4, 'leverage': 10},
         'real_parts': [{'t': 1, 'px': 2, 'pct': 50, 'net_usd': 3.1, 'reason': 'tp1'}]}
    v = ip.real_closed_view(c)
    assert v['net_usd'] == 12.5 and v['roi_pct'] == 12.4 and v['leverage'] == 10
    assert v['pnl_source'] == 'exchange' and v['parts_n'] == 1
    a = ip.real_account_view({'ok': True, 'wallet': 1000.0, 'equity': 1010.0, 'available': 800.0},
                             {'leverage': 10, 'max_open_positions': 5, 'enabled': True}, 2)
    assert a['ok'] and a['equity'] == 1010.0 and a['closed_balance'] == 1000.0 and a['open_n'] == 2
    bad = ip.real_account_view({'ok': False, 'reason': 'немає ключа'}, {}, 0)
    assert bad['ok'] is False and bad['reason'] and bad['equity'] is None    # «не знаємо» ≠ «$0»


class _TM:
    owner_uid = 77

    def __init__(self):
        self.bybit = types.SimpleNamespace(api_key='k')
        self._positions = {'ETHUSDT': {'opened_at': 1}}
        self._closed_trades = [{'symbol': 'SOLUSDT', 'closed_at': 2}]
        self._shadow_positions = {}
        self._shadow_closed = []
        self.wallet_calls = 0

    def get_state(self):
        return {'enabled': True,
                'positions': [{'symbol': 'ETHUSDT', 'side': 'SHORT', 'entry_price': 100, 'current_price': 99,
                               'pnl_pct': 1.0, 'leverage': 10, 'liq_price': 120,
                               'pnl_net': {'net_usd': 9.4}, 'opened_at': 1}],
                'closed_trades': [{'symbol': 'SOLUSDT', 'side': 'LONG', 'pnl_pct': 2.0, 'pnl_usd': 24.7,
                                   'closed_at': 2, 'pnl_source': 'exchange'}],
                'closed_parts': [], 'stats': {'total_closed': 1},
                'shadow_positions': [{'symbol': 'XRPUSDT', 'side': 'LONG', 'opened_at': 3}],
                'shadow_closed': [], 'shadow_stats': {}, 'paper_account': {'equity': 1},
                'settings': {'leverage': 10, 'max_open_positions': 3}}

    def wallet_info(self):
        self.wallet_calls += 1
        return {'ok': True, 'wallet': 2480.0, 'equity': 2496.0, 'available': 2150.0}


def test_real_snapshot_is_separate_from_paper():
    tm = _TM()
    r = ip._paper_snapshot(tm, 'real')
    assert r['book'] == 'real' and r['has_key'] is True
    assert [p['symbol'] for p in r['positions']] == ['ETHUSDT']          # лише реальна книга
    assert r['positions'][0]['leverage'] == 10 and r['positions'][0]['liq_price'] == 120
    assert r['closed'][0]['net_usd'] == 24.7
    assert r['account']['equity'] == 2496.0 and r['account']['open_n'] == 1
    p = ip._paper_snapshot(tm, 'paper')
    assert p['book'] == 'paper' and [x['symbol'] for x in p['positions']] == ['XRPUSDT']
    assert ip.paper_cache_for(tm, 'real') is not ip.paper_cache_for(tm, 'paper')
    ip._paper_snapshot(tm, 'real')                                       # кеш: біржу не смикаємо щоразу
    assert tm.wallet_calls == 1
    assert ip.paper_book_sig(tm, 'real') != ip.paper_book_sig(tm, 'paper')


def test_real_route_uses_exchange_stats_and_own_tm():
    src = _SRC('web', 'info_portal.py')
    i = src.index('def api_info_paper()')
    body = src[i:src.index('@app.route', i)]
    assert 'exchange_stats_for_period' in body and "'recon'" in body
    j = src.index('def _paper_tm()')
    pt = src[j:src.index('@app.route', j)]
    assert 'real_source(' in pt and 'user_tm.get(u.id)' in pt and 'need_keys' in pt
    # користувачу — лише СВІЙ TM; TM бота — тільки адміністратору (src == 'bot')
    assert pt.index("if src == 'own'") < pt.index('get_trade_manager()')


# ── 🔐 ключі користувача ────────────────────────────────────────────────────
def test_key_permission_rules():
    ok = {'readOnly': 0, 'permissions': {'ContractTrade': ['Order', 'Position'], 'Wallet': ['AccountTransfer']},
          'ips': ['1.2.3.4']}
    r = uk.key_perm_check(ok)
    assert r['ok'] and r['summary']['ip_bound']
    wd = {'readOnly': 0, 'permissions': {'ContractTrade': ['Order', 'Position'], 'Wallet': ['Withdraw']}}
    assert not uk.key_perm_check(wd)['ok'] and 'ВИВОДУ' in uk.key_perm_check(wd)['reason']
    ro = {'readOnly': 1, 'permissions': {'ContractTrade': ['Order', 'Position']}}
    assert not uk.key_perm_check(ro)['ok']
    no = {'readOnly': 0, 'permissions': {'ContractTrade': ['Order']}}
    assert not uk.key_perm_check(no)['ok']
    assert not uk.key_perm_check({})['ok']                                # без відповіді — не приймаємо


class _DB:
    def __init__(self):
        self.d = {}

    def get_setting(self, k, default=None):
        return self.d.get(k, default)

    def set_setting(self, k, v):
        self.d[k] = v


def test_save_verifies_on_exchange_and_rate_limits():
    db = _DB()
    from cryptography.fernet import Fernet
    os.environ['ENCRYPTION_KEY'] = Fernet.generate_key().decode()
    uk._db = lambda: db
    uk._changed = lambda uid: None
    sent = []
    uk._notify_owner = lambda uid, t: sent.append(t)
    uk.is_bot_key = lambda k: False
    uk._save_hist.clear()
    k, s = 'A' * 18, 'B' * 36
    bad = uk.save(5, k, s, verify=lambda a, b: {'ok': False, 'reason': 'Ключ має право ВИВОДУ коштів'})
    assert not bad['ok'] and 'ВИВОДУ' in bad['error'] and uk.db_key(5) not in db.d   # не записано
    good = uk.save(5, k, s, verify=lambda a, b: {'ok': True, 'summary': {'read_only': False}})
    assert good['ok'] and db.d[uk.db_key(5)]['perm'] == {'read_only': False}
    assert 'k' not in good and s not in str(good)                          # секрет не повертається
    assert sent and 'Якщо це були не ви' in sent[-1]
    for _ in range(uk.SAVE_MAX):
        r = uk.save(5, k, s, verify=lambda a, b: {'ok': True})
    assert not r['ok'] and r['code'] == 429


def test_clear_refuses_with_open_real_trades():
    db = _DB()
    uk._db = lambda: db
    uk._changed = lambda uid: None
    uk._notify_owner = lambda uid, t: None
    uk.open_real_count = lambda uid: 2
    r = uk.clear(9)
    assert not r['ok'] and r['open_real'] == 2 and r['code'] == 409
    assert uk.clear(9, force=True)['ok']


def test_password_required_for_key_changes():
    src = _SRC('web', 'user_trading.py')
    i = src.index("def api_me_keys()")
    j = src.index("def api_me_keys_test()")
    body = src[i:j]
    assert body.count('_pw_ok(u, d)') == 2 and 'need_password' in body
    sys.modules.setdefault('werkzeug', types.ModuleType('werkzeug'))
    sec = types.ModuleType('werkzeug.security')
    sec.check_password_hash = lambda h, pw: h == 'H:' + pw
    sys.modules['werkzeug.security'] = sec
    ut = _load('_t_ut2212', ('web', 'user_trading.py'))
    u = types.SimpleNamespace(password_hash='H:secret')
    assert ut.password_ok(u, 'secret') and not ut.password_ok(u, 'x') and not ut.password_ok(u, '')
    assert not ut.password_ok(None, 'secret')


def test_real_guard_switches_trading_off():
    src = _SRC('detection', 'user_tm.py')
    assert 'def real_guard(self)' in src and 'self.real_guard()' in src
    i = src.index('def real_guard(self)')
    body = src[i:src.index('def _tick(self)', i)]
    assert "real_on_for_keys(self.bybit is not None, self.books())" in body
    assert "update_settings({'enabled': False})" in body


# ── 🛡 заголовки захисту ───────────────────────────────────────────────────
def test_security_headers():
    f = _fn(('web', 'auth.py'), 'security_headers_for')
    h = f('/info/', 'text/html; charset=utf-8', True)
    assert h['X-Frame-Options'] == 'DENY' and "frame-ancestors 'none'" in h['Content-Security-Policy']
    assert h['X-Content-Type-Options'] == 'nosniff' and 'Strict-Transport-Security' in h
    a = f('/api/me/keys', 'application/json', False)
    assert a['Cache-Control'].startswith('no-store') and 'X-Frame-Options' not in a
    assert 'Strict-Transport-Security' not in a
    assert 'Cache-Control' not in f('/api/info/coin', 'application/json', False)
    assert '_security_headers' in _SRC('web', 'auth.py')
    idx = _SRC('infosite', 'index.html')
    assert 'window.top !== window.self' in idx                   # статичний хостинг — без вбудовування


# ── 🖥 інфосайт: та сама картка, вкладка «Реальний рахунок» ───────────────────
def test_infosite_real_tab_reuses_paper_block():
    js = _SRC('infosite', 'js', 'app.js')
    assert 'TR.is_admin ? "Реальні угоди бота" : "Реальний рахунок"' in js
    assert 'function ppDockActive()' in js and 'ut-pp-real-host' in js
    assert 'qa.push("book=real")' in js and 'dq.push("book=real")' in js
    assert 'function ppRenderRecon(d)' in js and 'function ppInlineRealHTML(a)' in js
    assert '"Баланс на біржі"' in js and '"Закритих реальних угод немає"' in js
    i = js.index('function ppRenderOpen(d)')
    body = js[i:js.index('function ppRenderClosed', i)]
    assert 'utLvlInput(p, bk, "sl"' in body and 'data-utbook="\' + bk + \'"' in body
    for f in ('app.js', 'demo.js', 'i18n-ui.js'):
        subprocess.run(['node', '--check', os.path.join(_ROOT, 'infosite', 'js', f)], check=True)


def test_hero_text_and_translations():
    idx = _SRC('infosite', 'index.html')
    assert 'не реєструйтеся' not in idx and 'Рішення завжди за вами.' in idx
    ui = _SRC('infosite', 'js', 'i18n-ui.js')
    assert 'The decision is always yours.' in ui and 'Решение всегда за вами.' in ui
    for s in ('P&L · Мій реальний рахунок', 'Факт біржі Bybit:', 'Пароль від акаунта (підтвердження)',
              'Забагато спроб — спробуйте через {} хв'):
        assert s in ui, s


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print('OK', n)
