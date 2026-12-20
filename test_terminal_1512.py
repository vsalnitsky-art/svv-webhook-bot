"""📈 15.12: ТЕРМІНАЛ — власні тестові угоди користувача + угода з об'єкта Long / Short.

(харнес — як у test_user_tm.py)
👤 Особистий Trade Manager користувача + розділення ключів (вимога 24.11).

Дослівно: «Ключі адміністратора бота — то для роботи і торгівлі бота, а ключі
користувачів — це зовсім окремі ключі… працюють лише на цього і для цього
користувача» · «Trade Manager — має бути у кожного користувача свій… дзеркалом
бота, але виконувати торгівлю саме під конкретного користувача» · «Користувач
сам контролює відкриття та додавання угод. Можливість вмикати дублювання угод
бота (контроль доступу від адміністратора)» · «зʼявиться на інфосайті тільки
після підключення ключів апі» · «спочатку це має одобрити адміністратор».

python3 test_user_tm.py
"""
import ast
import importlib.util
import os
import sys
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


class _DB:
    def __init__(self):
        self.store = {}
        self.archived = []

    def get_setting(self, k, d=None):
        return self.store.get(k, d)

    def set_setting(self, k, v):
        self.store[k] = v

    def archive_trade(self, *a, **k):
        self.archived.append(a)


_BASE = _DB()
for name, path in (('storage', 'storage'), ('detection', 'detection'), ('web', 'web'),
                   ('core', 'core'), ('config', 'config')):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(ROOT, path)]
        sys.modules[name] = m
dbm = types.ModuleType('storage.db_operations')
dbm.get_db = lambda: _BASE
sys.modules['storage.db_operations'] = dbm
for n in ['detection.market_data', 'detection.smc_scanner', 'detection.smc_structure',
          'detection.position_evaluator', 'detection.ob_detector', 'core.telegram_notifier']:
    sys.modules.setdefault(n, types.ModuleType(n))


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


AL = _load('detection.activity_log', 'detection/activity_log.py')
TMM = _load('detection.trade_manager', 'detection/trade_manager.py')
UTM = _load('detection.user_tm', 'detection/user_tm.py')
UP = _load('web.user_perms', 'web/user_perms.py')


def _src(rel):
    return open(os.path.join(ROOT, rel), encoding='utf-8').read()


def _fn(rel, name):
    tree = ast.parse(_src(rel))
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return ast.get_source_segment(_src(rel), n)
    raise AssertionError(name)


class _Bybit:
    def __init__(self, key):
        self.api_key = key
        self.session = None
        self.orders = []

    def get_positions(self, symbol=None):
        return []

    def get_wallet_balance(self):
        return 1000

    def get_price(self, s):
        return None

    def set_leverage(self, *a):
        pass

    def place_order(self, **kw):
        self.orders.append(kw)
        return {'order_id': 'X'}


def _utm(uid=7, key='USERKEY'):
    sent = []
    t = UTM.UserTradeManager(uid, 'u@x', db=_BASE, scanner=None, bybit=_Bybit(key))
    t._send_personal = lambda m: sent.append(m)
    t._personal_notify = t._send_personal
    t._get_current_price = lambda s, cache_only=False: 100.0
    t._perms = lambda: {'books': ('paper', 'real'), 'mirror': True}
    t._settings.update({'enabled': True, 'test_mode': True, 'sizing_mode': 'fixed_usd',
                        'fixed_usd_amount': 50.0, 'leverage': 5})
    UTM._reg[int(uid)] = t
    return t, sent




def test_perms_terminal_default_off_and_books():
    e = UP.effective(False, None)
    assert e['term_paper'] is True and e['term_real'] is False     # 15.12: тестовий термінал деф. УВІМК
    keys = [x['key'] for x in UP.defs()['perms']]
    assert 'term_paper' in keys and 'term_real' in keys        # тумблери в редакторі прав
    assert UP.books({'term_paper': True}) == ('paper',)
    assert UP.books({'term_real': True, 'trade_real': False}) == ('real',)
    assert UP.terminal_books({'trade_real': True}) == ()          # торгівля сигналами ≠ термінал
    assert UP.terminal_books(UP.effective(False, {'term_paper': True})) == ('paper',)
    assert UP.terminal_books(UP.effective(False, {'sec_terminal': False, 'term_paper': True})) == ()
    assert UP.terminal_books(UP.effective(True, {})) == ('paper', 'real')


def test_terminal_levels():
    L = UTM.terminal_levels
    assert L('LONG', 100, 95, 110) == (95.0, 110.0, '')
    sl, tp, why = L('LONG', 100, 101, 99)
    assert sl is None and tp is None and why
    assert L('SHORT', 100, 105, 90)[:2] == (105.0, 90.0)
    assert L('SHORT', 100, 99, 101)[:2] == (None, None)


def test_terminal_open_own_paper_with_levels():
    t, _ = _utm(31)
    r = UTM.terminal_open(t, 'BTCUSDT', 'LONG', 'paper', sl=95, tp=110, log_sink=t._log_sink)
    assert r.get('ok'), r
    p = t._shadow_positions['BTCUSDT']
    assert p.get('opened_by') == UTM.TERM_OPENED_BY
    assert float(p.get('manual_sl')) == 95 and float(p.get('manual_tp')) == 110
    assert 'BTCUSDT' not in t._positions                        # лише тестова книга
    r2 = UTM.terminal_open(t, 'BTCUSDT', 'SHORT', 'paper', sl=105, tp=90)
    assert not r2.get('ok') and 'вже відкрита' in r2['reason']  # без несподіваного реверсу


def test_paper_without_keys_and_routes():
    en = _fn('detection/user_tm.py', 'ensure')
    assert 'paper_ok(uid)' in en
    g = _src('web/user_trading.py')
    assert "@app.route('/api/me/terminal/open', methods=['POST'])" in g
    assert 'if bk not in _term_books(u):' in g
    SL = _load('detection.signal_labels_t', 'detection/signal_labels.py')
    assert SL.ENGINE_BADGES['TERM'] == '📈 Термінал'
    assert "'TERM': '📈 Термінал'" in _src('templates/smart_money.html')
    js = _src('infosite/js/app.js')
    assert '"TERM": "Термінал"' in js and '"/api/me/terminal/open"' in js
    assert 'var PERM_EXPLICIT = ["sec_paper", "trade_paper", "term_paper", "term_real"]' in js
    cp = _src('infosite/js/chart-pro.js')
    assert 'data-posopen' in cp and 'H.termOpen(pos' in cp
    assert 'Bot test trades P&L' in _src('infosite/js/i18n-ui.js')
    assert 'Test terminal — own test trades' in _src('infosite/js/i18n-ui.js')


def test_own_paper_block_and_object_buttons():
    """15.12 (друга правка): блок PAPER — свій для кожного користувача (та сама
    розмітка, що в бота); кнопки на об'єкті Long / Short — на лінії входу."""
    src = _src('web/info_portal.py')
    i = src.index('def paper_source')
    ns = {}
    exec(compile(ast.Module(body=[ast.parse(src[i:src.index('\n\n\n', i)]).body[0]], type_ignores=[]),
                 'ps', 'exec'), ns)
    ps = ns['paper_source']
    assert ps({'sec_paper': True}, True, True) == 'bot'          # адмін — книга бота
    assert ps({'term_paper': True}, False, True) == 'own'
    assert ps({'term_paper': False, 'sec_paper': True}, False, True) is None
    assert ps({'sec_paper': True}, False, False) == 'bot'
    assert ps({}, False, False) is None
    assert 'def paper_cache_for' in src and "getattr(tm, 'owner_uid', None)" in src
    js = _src('infosite/js/app.js')
    assert 'function ppSources()' in js and '"own=1"' in js and 'data-ppsrc' in js
    html = _src('infosite/index.html')
    assert 'id="pp-src"' in html and 'class="card pp-card pm-pp"' in html
    cp = _src('infosite/js/chart-pro.js')
    # 20.12: Test / Real — на панелі ордера (дизайн інфосайту), той самий termOpen
    assert 'chart-order-ticket' in cp and 'H.termOpen(pos, b.getAttribute("data-posopen"))' in cp


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
