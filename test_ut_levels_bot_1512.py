"""15.12: свої угоди на інфосайті — редагування Manual SL / TP-1 / TP-2, тумблер
«🤖 Бот контролює угоду» (деф. ВИМК = 📌 manual_mode), очищення журналу й
закритих угод, підказка іконки без «🤪 вердикту», повідомлення в шапці
закритих угод, переклад журналу."""
import os, re, subprocess, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))
from detection import user_tm as U


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


class _TM:
    def __init__(self):
        self.calls = []
        self._log_sink = None
        self.logged = []

    def update_manual_sl_tp(self, S, **kw):
        self.calls.append(('lv', S, kw)); return {'ok': True}

    def update_manual_mode(self, S, enabled, is_shadow=False):
        self.calls.append(('mm', S, enabled, is_shadow)); return {'ok': True}

    def log(self, *a, **k):
        self.logged.append(a)

    def clear_log(self):
        return 3

    def clear_shadow_closed(self):
        return {'ok': True, 'cleared': 2}

    def clear_closed(self):
        return {'ok': True, 'cleared': 1}

    def delete_shadow_closed_trade(self, match=None):
        self.calls.append(('del', match)); return {'ok': True}


def test_level_arg():
    assert U.level_arg(None) is None
    assert U.level_arg('') == 0.0 and U.level_arg(' ') == 0.0
    assert U.level_arg('45 051,5') == 45051.5
    for bad in ('abc', -1):
        try:
            U.level_arg(bad); assert False
        except (ValueError, TypeError):
            pass


def test_hand_actions_use_own_tm():
    t = _TM()
    old = U.ensure
    U.ensure = lambda uid, email='': t
    try:
        r = U.hand_levels(5, 'x', 'btcusdt', 'paper', sl='45000', tp1=None, tp2='')
        assert r['ok']
        _, S, kw = t.calls[-1]
        assert S == 'BTCUSDT' and kw['manual_sl'] == 45000.0 and kw['manual_tp'] == 0.0
        assert kw['manual_tp1'] is None and kw['is_shadow'] and kw['origin'] == 'user'
        assert not U.hand_levels(5, 'x', 'BTCUSDT', 'paper')['ok']        # нічого не змінено
        assert U.hand_bot_control(5, 'x', 'BTCUSDT', 'real', True)['bot']
        assert t.calls[-1] == ('mm', 'BTCUSDT', False, False)            # бот = НЕ manual
        U.hand_bot_control(5, 'x', 'BTCUSDT', 'paper', False)
        assert t.calls[-1] == ('mm', 'BTCUSDT', True, True)
        assert U.hand_clear(5, 'x', 'log')['cleared'] == 3
        assert U.hand_clear(5, 'x', 'closed', 'paper')['cleared'] == 2
        assert U.hand_clear(5, 'x', 'closed', 'real')['cleared'] == 1
        r = U.hand_clear(5, 'x', 'one', 'paper', symbol='btcusdt', closed_at='1765.5')
        assert r['ok'] and t.calls[-1] == ('del', {'symbol': 'BTCUSDT', 'closed_at': 1765.5})
    finally:
        U.ensure = old


def test_hand_opened_trade_defaults_to_user_levels():
    src = _src('detection/user_tm.py')
    assert '_hand_manual_default(t, symbol, book)' in src
    assert '_hand_manual_default(tm, S, bk)' in src            # 📈 термінал теж


def test_routes_and_ui():
    w = _src('web/user_trading.py')
    for r in ("/api/me/tm/levels", "/api/me/tm/bot", "/api/me/tm/clear"):
        assert r in w
    assert "'manual_mode', 'tp1_done'" in w
    a = _src('infosite/js/app.js')
    for k in ('data-utlvl', 'data-utbot', 'data-utclear', 'data-utdelc', 'utEditing(',
              'utLogParts(', '"#pp-msg"', 'utRealMsgHTML()'):
        assert k in a, k
    # 🤪 вердикт не в підказці іконки
    assert 'raw = String(raw).split(" · ")[0];' in a
    assert "prettyOpenedBy(String(raw).split(' · ')[0])" in _src('templates/smart_money.html')
    h = _src('infosite/index.html')
    for k in ('id="pp-open-bot"', 'id="pp-msg"', 'id="pp-closed-clear"', 'id="pp-closed-act"'):
        assert k in h, k


def test_journal_translates():
    js = r"""
const fs=require('fs');globalThis.window=globalThis;const noop=()=>{};
const el={addEventListener:noop,setAttribute:noop,getAttribute:()=>null,appendChild:noop,querySelectorAll:()=>[],querySelector:()=>null,classList:{add:noop,remove:noop,toggle:noop,contains:()=>false},style:{},dataset:{}};
globalThis.document={documentElement:el,body:el,readyState:'complete',dispatchEvent:noop,addEventListener:noop,querySelectorAll:()=>[],querySelector:()=>null,getElementById:()=>null,createElement:()=>el,createTreeWalker:()=>({nextNode:()=>null}),title:''};
globalThis.localStorage={getItem:()=>null,setItem:noop};globalThis.navigator={language:'uk'};globalThis.MutationObserver=function(){this.observe=noop;this.disconnect=noop;};
globalThis.addEventListener=noop;globalThis.Node={TEXT_NODE:3,ELEMENT_NODE:1};globalThis.NodeFilter={SHOW_ELEMENT:1,SHOW_TEXT:4};globalThis.location={search:'',href:'',origin:''};globalThis.fetch=()=>Promise.reject();globalThis.CustomEvent=function(){};globalThis.setTimeout=()=>0;
for(const f of ['i18n-dictionaries','i18n-patterns','i18n-market','i18n-ui','i18n'])eval(fs.readFileSync('infosite/js/'+f+'.js','utf8'));
const T=['Відкрито paper','✋ Ручний → 📈 Термінал','🤪 SHORT 70% (сильний)','🤖 Кабінет: відкрито SHORT (🧪 paper)','✋ вручну з кабінету','нетто -3.58$ (брутто -2.97$ − комісії 0.61$)','Відкат від вершини','🗑 Очистити журнал','✋ угода лише за вашими рівнями (Manual SL / TP)','🧪 Тестова угода'];
const L=['en','ru','pl','de','es'];let bad=[];
for(const l of L)for(const t of T){const o=window.VSV_I18N.translate(t,l);if(/[ЇїІіЄєҐґ]/.test(o)||(l!=='ru'&&/[А-Яа-я]/.test(o)))bad.push(l+':'+o);}
console.log(JSON.stringify(bad));
"""
    out = subprocess.run(['node', '-e', js], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]', out.stdout


def test_sl_kind_and_parts_on_infosite():
    from detection.trade_manager import sl_kind_of
    assert sl_kind_of({'manual_sl_src': 'user'}) == 'user'
    assert sl_kind_of({'manual_sl_src': 'auto', 'manual_sl_by': 'ШІ · OB 15m'}) == 'auto'
    assert sl_kind_of({'manual_sl_src': 'auto', 'manual_sl_by': 'Автопілот · структура'}) == 'trail'
    assert sl_kind_of({'manual_sl_src': 'auto', 'manual_sl_by': '🔱 QM · трейл'}) == 'trail'
    assert sl_kind_of({'manual_sl_src': 'auto', 'sl_breakeven': True}) == 'be'
    assert sl_kind_of({}) is None
    tm = _src('detection/trade_manager.py')
    assert tm.count("'sl_kind': sl_kind_of(pos)") == 3          # real · external · paper
    import importlib.util
    sp = importlib.util.spec_from_file_location('info_portal_t', os.path.join(ROOT, 'web', 'info_portal.py'))
    ip = importlib.util.module_from_spec(sp); sp.loader.exec_module(ip)
    v = ip.paper_closed_view({'symbol': 'BTCUSDT', 'reason': 'manual_sl', 'sl_kind': 'be',
                              'paper_parts': [{'t': 1, 'px': 2, 'pct': 50, 'net_usd': 1.5}]})
    assert v['sl_kind'] == 'be' and v['parts_n'] == 1 and v['parts'][0]['pct'] == 50
    assert "'closed_parts': [paper_closed_view(c)" in _src('web/info_portal.py')
    a = _src('infosite/js/app.js')
    assert 'PP_SL_KIND' in a and '(d.closed_parts || []).concat(d.closed || [])' in a
    assert 'const label = closeReasonLabel(c);' in _src('templates/smart_money.html')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            f(); print('ok', n)
