"""15.12: журнал угод — гармошка (деф. згорнуто, ≤10 рядків, далі прокрутка) ·
вимкнений назад «🤖 бот контролює» повертає Manual TP-1 / TP-2 · кольори SL/TP."""
import json, os, subprocess, sys, threading, types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _tm():
    from detection import trade_manager as tmm
    t = tmm.TradeManager.__new__(tmm.TradeManager)
    t._lock = threading.RLock()
    t._positions = {}
    t._shadow_positions = {}
    t._persist_positions = lambda: None
    t._persist_shadow_positions = lambda: None
    return t


def test_bot_toggle_back_restores_tps():
    t = _tm()
    t._shadow_positions['BTCUSDT'] = {'symbol': 'BTCUSDT', 'side': 'LONG', 'manual_tp1': 101.0,
                                     'manual_tp': 105.0, 'manual_tp_src': 'user', 'manual_sl': 95.0}
    assert t.clear_manual_tps('BTCUSDT', is_shadow=True) == ['TP-1', 'TP-2']
    p = t._shadow_positions['BTCUSDT']
    assert 'manual_tp1' not in p and 'manual_tp' not in p and p['manual_sl'] == 95.0
    assert t.restore_manual_tps('BTCUSDT', is_shadow=True) == ['TP-1', 'TP-2']
    assert p['manual_tp1'] == 101.0 and p['manual_tp'] == 105.0 and p['manual_tp_src'] == 'user'
    assert 'bot_tp_saved' not in p
    # повторно — копії вже немає
    assert t.restore_manual_tps('BTCUSDT', is_shadow=True) == []


def test_restore_does_not_overwrite_new_level_or_done_tp1():
    t = _tm()
    t._positions['ETHUSDT'] = {'symbol': 'ETHUSDT', 'side': 'SHORT', 'manual_tp1': 90.0, 'manual_tp': 80.0}
    t.clear_manual_tps('ETHUSDT')
    p = t._positions['ETHUSDT']
    p['manual_tp'] = 82.0          # бот уже поставив свій TP-2
    p['tp1_done'] = True           # TP-1 виконався
    assert t.restore_manual_tps('ETHUSDT') == []
    assert p['manual_tp'] == 82.0 and 'manual_tp1' not in p


def test_hand_bot_control_restores_on_off():
    u = _src('detection/user_tm.py')
    i = u.index('def hand_bot_control')
    body = u[i:i + 2500]
    assert 'restore_manual_tps' in body and "'restored'" in body
    js = _src('infosite/js/app.js')
    assert 'd.restored' in js


def test_log_accordion_and_colors():
    js = _src('infosite/js/app.js')
    assert 'UTLOG_KEY = "vsv_utlog_open"' in js and 'UTLOG_ROWS = 10' in js
    i = js.index('function utLogOpen')
    assert '=== "1"' in js[i:i + 200]          # деф. згорнуто
    assert 'ut-log-head' in js and 'ut-log-scroll' in js and 'utLogFitSoon()' in js
    assert 'ut-lvl-' in js and 'pp-tp1-price' in js
    css = _src('infosite/css/style.css')
    for k in ('.ut-log-scroll{overflow-y:auto}', '.ut-lvl-sl', '.ut-lvl-tp1', '.ut-lvl-tp2', 'pp-tp1-price'):
        assert k in css, k


def test_translations():
    T = ['🧾 Журнал', '↩ BTCUSDT: угода за вашими рівнями · повернуто TP-1, TP-2', '🗑 Очистити журнал']
    code = r"""
const fs=require('fs');globalThis.window=globalThis;const noop=()=>{};
const el={addEventListener:noop,setAttribute:noop,getAttribute:()=>null,appendChild:noop,querySelectorAll:()=>[],querySelector:()=>null,classList:{add:noop,remove:noop,toggle:noop,contains:()=>false},style:{},dataset:{}};
globalThis.document={documentElement:el,body:el,readyState:'complete',dispatchEvent:noop,addEventListener:noop,querySelectorAll:()=>[],querySelector:()=>null,getElementById:()=>null,createElement:()=>el,createTreeWalker:()=>({nextNode:()=>null}),title:''};
globalThis.localStorage={getItem:()=>null,setItem:noop};globalThis.navigator={language:'uk'};globalThis.MutationObserver=function(){this.observe=noop;this.disconnect=noop;};
globalThis.addEventListener=noop;globalThis.Node={TEXT_NODE:3,ELEMENT_NODE:1};globalThis.NodeFilter={SHOW_ELEMENT:1,SHOW_TEXT:4};globalThis.location={search:'',href:'',origin:''};globalThis.fetch=()=>Promise.reject();globalThis.CustomEvent=function(){};globalThis.setTimeout=()=>0;
for(const f of ['i18n-dictionaries','i18n-patterns','i18n-market','i18n-ui','i18n'])eval(fs.readFileSync('infosite/js/'+f+'.js','utf8'));
const T=JSON.parse(process.argv[1]);let bad=[];
for(const l of ['en','ru','pl','de','es'])for(const t of T){const o=window.VSV_I18N.translate(t,l);if(/[ЇїІіЄєҐґ]/.test(o)||(l!=='ru'&&/[А-Яа-я]/.test(o)))bad.push(l+':'+o);}
console.log(JSON.stringify(bad));
"""
    out = subprocess.run(['node', '-e', code, json.dumps(T)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]', out.stdout


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1; print('ok', k)
    print(n, 'ok')
