"""📌 30.12: керування угодами з інфосайту — адміністратор веде угоди бота
(✕ закрити, SL / TP-1 / TP-2 у таблиці й на графіку через торговий термінал)."""
import re, subprocess, types, importlib.util, os
R = os.path.dirname(os.path.abspath(__file__))
def _src(p): return open(os.path.join(R, p), encoding='utf-8').read()

def _fn(path, name):
    s = _src(path); i = s.index('def ' + name + '(')
    m = re.search(r'\n(?=\S)', s[i + 1:]); return s[i:i + 1 + m.start()] if m else s[i:]

def _ns():
    sp = importlib.util.spec_from_file_location('_up', os.path.join(R, 'web/user_perms.py'))
    up = importlib.util.module_from_spec(sp); sp.loader.exec_module(up)
    g = {}; exec(_fn('web/info_portal.py', 'trade_manageable'), g)
    return g['trade_manageable']

def test_manageable_rules():
    f = _ns()
    bot = types.SimpleNamespace()
    own = types.SimpleNamespace(owner_uid=7)
    both = {'term_paper': True, 'term_real': True}
    assert f(both, True, 'paper', bot) and f(both, True, 'real', bot)      # адмін → TM бота
    assert not f(both, True, 'paper', own)
    assert f({'term_paper': True}, False, 'paper', own)                    # користувач → свій TM
    assert not f({'term_paper': True}, False, 'paper', bot)                # перегляд книги бота — ні
    assert not f({}, False, 'paper', own)                                  # немає прав терміналу

def test_route_marks_open_trades():
    s = _src('web/info_portal.py')
    assert "r0['manage'] = mg" in s and 'trade_manageable(_perms(u)' in s

def test_js_actions_route_by_role():
    app = _src('infosite/js/app.js')
    i = app.index('  function utActReq('); j = app.index('  function ppRenderOpen(', i)
    prog = app[i:j] + (";console.log(JSON.stringify([utActReq('close',{symbol:'X',book:'paper'},true),"
                       "utActReq('levels',{symbol:'X',book:'paper',tp2:'105.5'},true),"
                       "utActReq('levels',{symbol:'X',book:'real',sl:''},true),"
                       "utActReq('levels',{symbol:'X',book:'paper',tp1:'1'},false)]))")
    out = subprocess.run(['node', '-e', prog], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    a = __import__('json').loads(out.stdout)
    assert a[0]['path'] == '/api/me/terminal/close'
    assert a[1] == {'path': '/api/me/terminal/levels', 'body': {'symbol': 'X', 'book': 'paper', 'tp': 105.5}}
    assert a[2]['body'] == {'symbol': 'X', 'book': 'real', 'sl': 0}           # '' → зняти
    assert a[3]['path'] == '/api/me/tm/levels'
    assert 'var adm = !!IW.isAdmin && ppAdmManage(bk);' in app
    assert 'if (!(r.open && r.manage)) VP.place(trmPos(r, c.ohlc));' in app   # панель торгівлі малює лінії

if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_'): v(); n += 1
    print('OK', n)
