"""15.12 (кейс ZROUSDT): голова QM = вершина контексту · вікно входу (запізно / TP1 пройдено) ·
FVG замість IMB · переклад порожнього стану paper."""
import importlib.util
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qm', os.path.join(ROOT, 'detection', 'quasimodo.py'))
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)
T0 = 1_700_000_000


def _path(pts):
    cs = []
    for a, b, n in pts:
        cs += [a + (b - a) * (i + 1) / n for i in range(n)]
    return cs


def _bars(cs, tf=3600):
    out, prev = [], cs[0]
    for i, c in enumerate(cs):
        out.append({'t': (T0 + i * tf) * 1000, 'o': prev, 'p': c, 'h': max(prev, c) + 0.2, 'l': min(prev, c) - 0.2})
        prev = c
    return out


QM_SHORT = _path([(80, 95, 30), (95, 90, 6), (90, 110, 10), (110, 100, 8), (100, 113, 6),
                  (113, 96, 7), (96, 109.9, 8), (109.9, 104, 4)])
# той самий малюнок, але ДО плеча вже була вища вершина (125) — це нижчий максимум
# усередині спаду, а не зняття ліквідності на вершині
LOWER_HIGH = _path([(80, 125, 20), (125, 92, 16), (92, 110, 10), (110, 100, 8), (100, 113, 6),
                    (113, 96, 7), (96, 109.9, 8), (109.9, 104, 4)])


def test_head_must_be_top_of_context():
    d = qm.detect(_bars(QM_SHORT), 'SHORT')
    assert d and d['stage'] == 'signal'
    d2 = qm.detect(_bars(LOWER_HIGH), 'SHORT')
    assert not d2 or d2['h1']['p'] < 105 or d2['stage'] in ('potential',), d2 and d2['stage']


def test_entry_window():
    d = {'side': 'SHORT', 'qml': 0.645, 'tp1': 0.625}
    assert qm.entry_window(d, 0.643)[0] == 'ok'
    assert qm.entry_window(d, 0.632)[0] == 'late'
    assert qm.entry_window(d, 0.6025)[0] == 'done'
    L = {'side': 'LONG', 'qml': 100, 'tp1': 110}
    assert qm.entry_window(L, 101)[0] == 'ok'
    assert qm.entry_window(L, 107)[0] == 'late'
    assert qm.entry_window(L, 111)[0] == 'done'
    assert qm.entry_window({'side': 'LONG'}, 5)[0] == 'ok'


def test_scan_uses_window_before_entry():
    src = open(os.path.join(ROOT, 'detection', 'quasimodo.py'), encoding='utf-8').read()
    i = src.index('def entry_scan')
    body = src[i:src.index('def _trend_dir', i)]
    assert body.index('entry_window(d, px)') < body.index('retest_entry_decide(')
    assert "why='tp1_passed'" in body


def test_fvg_button_and_empty_state():
    js = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert '">FVG</button>' in js and '">IMB</button>' not in js
    assert '<span>Закритих тестових угод немає</span>' in js


def test_translations():
    T = ['Закритих тестових угод немає', 'сьогодні', 'за 7 днів', 'за 30 днів', 'за весь час',
         'FVG — Fair Value Gap (імбаланс) з розкладом обсягу покупців / продавців']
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
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            print('ok', k)
