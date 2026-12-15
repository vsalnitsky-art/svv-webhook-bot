"""15.12 (четверта правка): дефолти прав · разова зміна для всіх · «бот
контролює» очищає Manual TP-1 / TP-2 · вікно підтвердження vsvAsk + переклад."""
import os, subprocess, sys, threading
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_perm_defaults_and_migration():
    import importlib.util
    sp = importlib.util.spec_from_file_location('user_perms_t2', os.path.join(ROOT, 'web', 'user_perms.py'))
    up = importlib.util.module_from_spec(sp); sp.loader.exec_module(up)
    e = up.effective(False, {})
    assert e['sec_paper'] is True and e['term_paper'] is True
    assert e['ntf_anom'] is False and e['ly_anom'] is False
    m = up.migrate_1512({'sec_paper': False, 'term_paper': False, 'ntf_anom': True, 'ly_anom': True, 'ly_ob': False})
    assert m['sec_paper'] and m['term_paper'] and not m['ntf_anom'] and not m['ly_anom']
    assert m['ly_ob'] is False                         # решту не чіпаємо
    a = _src('web/auth.py')
    assert 'def migrate_perms_1512' in a and 'MIGRATE_1512_KEY' in a
    assert a.rindex('migrate_perms_1512()') > a.index('def init_auth')


def test_bot_control_clears_tps():
    from detection.trade_manager import TradeManager
    tm = TradeManager.__new__(TradeManager)
    tm._lock = threading.RLock()
    tm._positions = {}
    tm._shadow_positions = {'XAUUSDT': {'manual_tp': 3833.2, 'manual_tp1': 3700.0, 'manual_tp_src': 'user',
                                        'pilot_tp_cleared': True, 'manual_sl': 3629.0}}
    tm._persist_shadow_positions = lambda: None
    assert tm.clear_manual_tps('XAUUSDT', is_shadow=True) == ['TP-1', 'TP-2']
    p = tm._shadow_positions['XAUUSDT']
    assert 'manual_tp' not in p and 'manual_tp1' not in p and 'pilot_tp_cleared' not in p
    assert p['manual_sl'] == 3629.0                    # стоп лишається
    assert tm.clear_manual_tps('XAUUSDT', is_shadow=True) == []
    u = _src('detection/user_tm.py')
    i = u.index('def hand_bot_control')
    assert 'clear_manual_tps' in u[i:i + 1500]


def test_dialogs_no_native_confirm_and_translated():
    js = _src('infosite/js/app.js')
    assert 'function vsvAsk(' in js
    assert 'window.confirm(' not in js.replace('сірого window.confirm', '')
    assert 'ANOM_LAYER_ON = false' in js
    css = _src('infosite/css/style.css')
    for k in ('.vsv-ask-box', '.vsv-ask-ok', 'k-long', 'k-short', 'k-danger', 'var(--mono)'):
        assert k in css, k
    T = ['Тестова угода LONG · XAUUSDT', 'Реальна угода SHORT · BTCUSDT', 'Стоп (Manual SL)', 'Ціль (Manual TP)',
         'Відкрити LONG', 'Відміна', 'Підтвердити', 'Увімкнути РЕАЛЬНУ торгівлю?', 'Дію не можна скасувати.',
         '✅ BTCUSDT LONG — тестову угоду відкрито', '✅ BTCUSDT: бот контролює угоду · очищено TP-1, TP-2',
         'WATCHLIST заповнено: максимум 20 монет — спершу приберіть одну', '⭐ BTCUSDT — додано до вашого WATCHLIST']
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
    import json
    out = subprocess.run(['node', '-e', code, json.dumps(T)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]', out.stdout


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1; print('ok', k)
    print(n, 'ok')
