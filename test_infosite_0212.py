"""02.12: SBR без «· 100%», переклад і розкладка картки ⚠, глибокий графік у центрі,
«+» у пошуку Watchlist, колір «Дуги», межі Long/Short, дефолти TF 1H."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _ip():
    import importlib.util
    sp = importlib.util.spec_from_file_location('info_portal_0212', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_sbr_panel_has_no_100_label():
    js = _rd('infosite/js/app.js')
    assert '" · 100%"' not in js
    assert 'var SBR_CHART_TFS = ["15m", "1h", "4h"]' in js       # 15m лишився (лише Score 100% — бекенд)
    src = _rd('web/info_portal.py')
    assert "SBR_MIN_SCORE = {'15m': 100.0}" in src


def _scenario_texts():
    tree = ast.parse(_rd('detection/anomaly_scenarios.py'))
    skip = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(getattr(n.body[0], 'value', None), ast.Constant):
            skip.add(id(n.body[0].value))
        if isinstance(n, ast.Compare):
            skip.update(id(x) for x in [n.left] + n.comparators)
    out = set()
    for n in ast.walk(tree):
        if id(n) in skip or not (isinstance(n, ast.Constant) and isinstance(n.value, str)):
            continue
        if re.search('[А-Яа-яЇїІіЄєҐґ]', n.value):
            out.add(n.value.strip())
    return sorted(out | {'Сетап', 'Ціна сигналу', 'Order flow 6 год', 'Етапи', '⚠ Аномалії'})


NODE = r"""
global.window=global;global.localStorage={getItem:()=>null,setItem(){},removeItem(){}};
global.navigator={language:'uk'};global.location={origin:'x',hash:''};
global.document={getElementById:()=>null,documentElement:{},body:null,addEventListener(){},dispatchEvent(){}};
global.MutationObserver=class{observe(){}disconnect(){}};global.CustomEvent=class{};
global.fetch=()=>Promise.reject(new Error('x'));global.Node={TEXT_NODE:3,ELEMENT_NODE:1,DOCUMENT_NODE:9};
const R=process.argv[2];for(const f of ['i18n-dictionaries','i18n-patterns','i18n-market','i18n-ui','i18n'])require(R+f+'.js');
const items=JSON.parse(require('fs').readFileSync(process.argv[3],'utf8'));const out={};
for(const l of ['en','ru','pl','de','es']){out[l]=items.map(s=>VSV_I18N.translate(s,l));}
console.log(JSON.stringify(out));
"""


def test_anomaly_card_texts_translated_everywhere():
    if not shutil.which('node'):
        return
    items = _scenario_texts()
    with tempfile.TemporaryDirectory() as d:
        js, data = os.path.join(d, 'r.js'), os.path.join(d, 'i.json')
        open(js, 'w').write(NODE)
        json.dump(items, open(data, 'w'), ensure_ascii=False)
        res = json.loads(subprocess.check_output(['node', js, os.path.join(ROOT, 'infosite', 'js') + '/', data]))
    for lang, arr in res.items():
        for src, tr in zip(items, arr):
            if lang == 'ru':
                assert tr != src or src in ('Сетап',), (lang, src)
            else:
                assert not re.search('[А-Яа-яЇїІіЄєҐґ]', tr), (lang, src, tr)


def test_anomaly_card_layout():
    js = _rd('infosite/js/app.js')
    f = js[js.index('function anomCard('):js.index('function sigAnchor(')]
    for k in ('an-blk', 'an-grid', 'an-st', '<span>⚠ Аномалії</span>', '<li><i>✓</i><span>'):
        assert k in f, k
    assert '.join("<br>")' not in f            # етапи — список, не склеєний текст
    css = _rd('infosite/css/style.css')
    assert '.iw-sig.is-anom{width:340px' in css and '.iw-sig .an-grid{display:grid' in css


def test_chart_deep_history_and_centered_view():
    ip = _ip()
    assert ip.OHLC_BARS >= 2000 and ip.CHART_TAIL < ip.OHLC_BARS and ip.VOL_BARS == 400
    js = _rd('infosite/js/app.js')
    assert 'centerView(o.length)' in js and 'fitContent(); IW.chartKey' not in js
    assert 'function liqOffset(on) { return on; }' in js        # профіль не зсуває шкалу
    pan = js[js.index('function tvPanInit('):js.index('function tvPanInit(') + 2500]
    assert '.pos-wrap' in pan and 'if (dx > 5 || dy > 5) IW.centerY = false;' in pan


def test_watchlist_plus_stays_visible():
    css = _rd('infosite/css/style.css')
    assert '.iw-add button,.iw-add .input-icon{z-index:6}' in css
    assert '.iw-add input::-webkit-calendar-picker-indicator{display:none' in css


def test_arc_default_color_like_tradingview():
    js = _rd('infosite/js/chart-tools.js')
    assert 'var ARC_COLOR="#e91e63"' in js and 'if(T.tool==="arc"){d.ph=1;d.color=ARC_COLOR}' in js


def test_position_bounds():
    js = _rd('infosite/js/chart-pro.js')
    assert 'pos-resize-l' in js and 'posMinWidth(pos)' in js
    if not shutil.which('node'):
        return
    i = js.index('var POS_GAP_PX')
    code = js[i:js.index('function posMinWidth(')]
    run = code + r"""
const r=[posClampY('long','target',500,600),posClampY('long','target',500,300),posClampY('long','stop',500,400),
posClampY('short','target',500,400),posClampY('short','stop',500,700),posClampY('short','stop',500,300)];
console.log(JSON.stringify(r));"""
    out = json.loads(subprocess.check_output(['node', '-e', run]))
    assert out == [478, 300, 522, 522, 478, 300], out


def test_unsaved_chart_opens_on_1h():
    ip = _ip()
    cur = ip.user_info({}, ['BTCUSDT'], {'tf': '15m', 'ob_tf': '4h', 'vob_tf': '5m'})
    assert (cur['tf'], cur['ob_tf'], cur['vob_tf']) == ('1h', 'off', 'off')   # 14.12: чистий графік
    cur = ip.user_info({'info': {'tf': '4h', 'vob_tf': '15m'}}, ['BTCUSDT'])
    assert (cur['tf'], cur['vob_tf']) == ('4h', '15m')                # збережене — сильніше
    assert 'tf: "1h", ob_tf: "off", vob_tf: "off"' in _rd('infosite/js/app.js')   # 14.12


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
