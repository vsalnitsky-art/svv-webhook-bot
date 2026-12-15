"""30.11 (друга правка): 🧠 аналіз монети VSV SIGNALS (база сценаріїв,
оцінка LONG/SHORT, живе оновлення, поки монета в таблиці) + порядок у
перекладі інфосайту (ВЕРХНІЙ регістр, значки, повне покриття 5 мов)."""
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _va():
    spec = importlib.util.spec_from_file_location('detection.vsv_analysis',
                                                  os.path.join(ROOT, 'detection', 'vsv_analysis.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.vsv_analysis'] = m
    spec.loader.exec_module(m)
    return m


# Числа зі скріну користувача (SOL: заряд 81 +8, стиснення 41 год, ATR p1,
# обсяг ×0.40, амплітуда ±11.98%, перекіс SHORT 53%, order flow LONG 49%,
# контекст −1.43%, точність 43.5% на 85).
SCREEN = {'symbol': 'SOLUSDT', 'charge': 81, 'charge_in': 73, 'squeeze_bars': 41,
          'atr_rank': 1, 'vol_ratio': 0.40, 'amp_pct': 11.98, 'move24_pct': -1.43,
          'score': 86, 'grade': 'A',
          'hint': {'side': None, 'net': -0.08,
                   'parts': [{'k': 'spring', 's': -0.05}, {'k': 'flow', 's': 0.49, 'txt': 'ініціатива покупців'},
                             {'k': 'trend', 's': -0.29}],
                   'acc': {'acc': 43.5, 'n': 85}}}


def test_screenshot_case_gives_the_trader_style_answer():
    a = _va().analyze(SCREEN)
    keys = [s['key'] for s in a['scenarios']]
    for k in ('extreme', 'conflict', 'no_edge'):
        assert k in keys, keys
    pr = a['prob']
    assert pr['damped'] and pr['gap'] < 15 and pr['long'] + pr['short'] == 100
    assert 'неоднозначний' in a['summary']
    assert [m['k'] for m in a['metrics']][:8] == ['charge', 'sq', 'atr', 'vol', 'amp', 'spring', 'flow', 'm24']
    assert {s['side'] for s in a['sides']} == {'LONG', 'SHORT'}
    assert 'нижче 50%' in a['conclusion']['acc']


def test_aligned_evidence_tilts_the_forecast():
    va = _va()
    row = dict(SCREEN, move24_pct=-2.5,
               hint={'net': -0.45, 'parts': [{'k': 'spring', 's': -0.4}, {'k': 'flow', 's': -0.6, 'txt': 'ініціатива продавців'}],
                     'acc': {'acc': 62, 'n': 40}})
    a = va.analyze(row)
    assert a['prob']['lead'] == 'SHORT' and a['prob']['short'] >= 70
    assert 'aligned_down' in [s['key'] for s in a['scenarios']]
    assert len(va.SCENARIOS) >= 24


def test_changes_between_analyses():
    va = _va()
    ch = va.changes({'lead': 'SHORT', 'long': 45, 'regime': 'squeeze', 'charge': 80, 'sc': []},
                    {'lead': 'LONG', 'long': 62, 'regime': 'expansion', 'charge': 70, 'sc': ['impulse_up']})
    txt = ' | '.join(ch)
    assert 'LONG' in txt and 'імпульс' in txt and 'Заряд знизився' in txt and 'Новий сценарій' in txt


def _ip():
    spec = importlib.util.spec_from_file_location('ipx', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._vsv_db = lambda: None
    return m


def test_analysis_lives_while_coin_is_in_table():
    ip = _ip()
    st, ch = ip.vsv_analysis_step(None, SCREEN, 1000)
    assert ch and st['n'] == 1 and st['first'] == 1000
    st, ch = ip.vsv_analysis_step(st, SCREEN, 1000 + 60)
    assert not ch, 'раніше за VSV_AN_REFRESH не перераховуємо'
    st, ch = ip.vsv_analysis_step(st, SCREEN, 1000 + ip.VSV_AN_REFRESH + 1)
    assert ch and st['n'] == 2
    flip = dict(SCREEN, hint={'net': 0.5, 'parts': [{'k': 'spring', 's': 0.5}]})
    st, ch = ip.vsv_analysis_step(st, flip, st['t'] + 5)
    assert ch and st['h'] and any('LONG' in x for x in st['h'][-1]['ch']), 'розворот — одразу'


def test_wiring():
    src = _rd('web/info_portal.py')
    assert 'vsv_analysis_attach(rows, now)' in src and "/api/info/vsv-analysis" in src
    js = _rd('infosite/js/app.js')
    for name in ('function recAnBtn(', 'function recAnHTML(', 'function recAnRefresh(', 'recAnRefresh(); return d;',
                 'function recAnModal(', 'function recAnClose('):
        assert name in js, name
    css = _rd('infosite/css/style.css')
    assert '.rec-an-btn' in css and '.rec-an-ovl' in css
    # 🪟 01.12: аналіз — у вікні, а не рядком під монетою.
    assert 'recAnRow' not in js and 'Escape' in js[js.index('function recAnModal('):js.index('function recAnPaint(')]


def test_ui_dictionary_loaded_before_engine_everywhere():
    for p in ('infosite/index.html', 'templates/base.html'):
        s = _rd(p)
        assert s.index('i18n-ui.js') < s.index('i18n.js?'), p
    assert 'function looseLookup(' in _rd('infosite/js/i18n.js')


NODE_STUB = r"""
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


def _analysis_texts():
    """Усі тексти аналізу, які бачить користувач (шаблони з числом 7).
    Докстрінги і службові порівняння (`'конфлікт' in …`) не беремо."""
    tree = ast.parse(_rd('detection/vsv_analysis.py'))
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
        v = n.value
        if re.search('[А-Яа-яЇїІіЄєҐґ]', v) and not v.endswith(' '):
            out.add(v.replace('{}', '7'))
    return sorted(out)


def test_analysis_texts_are_translated_into_every_language():
    if not shutil.which('node'):
        return
    import tempfile
    items = _analysis_texts() + ['⚖ РІВНОВАГА', '⚖ НАКОПИЧЕННЯ']
    with tempfile.TemporaryDirectory() as d:
        js, data = os.path.join(d, 'r.js'), os.path.join(d, 'i.json')
        open(js, 'w').write(NODE_STUB)
        json.dump(items, open(data, 'w'), ensure_ascii=False)
        res = json.loads(subprocess.check_output(['node', js, os.path.join(ROOT, 'infosite', 'js') + '/', data]))
    bad = []
    for lang, outs in res.items():
        for src, t in zip(items, outs):
            if lang == 'ru' and re.search('[ЇїІіЄєҐґ]', t):
                bad.append((lang, src, t))
            if lang != 'ru' and re.search('[А-Яа-я]', t):
                bad.append((lang, src, t))
    assert not bad, bad[:10]


STRICT = r"""
global.window=global;global.localStorage={getItem:()=>null,setItem(){},removeItem(){}};
global.navigator={language:'uk'};global.location={origin:'x',hash:''};
global.document={getElementById:()=>null,documentElement:{},body:null,addEventListener(){},dispatchEvent(){}};
global.MutationObserver=class{observe(){}disconnect(){}};global.CustomEvent=class{};
global.fetch=()=>Promise.reject(new Error('x'));global.Node={TEXT_NODE:3,ELEMENT_NODE:1,DOCUMENT_NODE:9};
const R=process.argv[2];for(const f of ['i18n-dictionaries','i18n-patterns','i18n-market','i18n-ui','i18n'])require(R+f+'.js');
const T=s=>VSV_I18N.translate(s,'en');
console.log(JSON.stringify([
  T('Перекіс «Пружини»: якесь зовсім нове речення без перекладу'),
  T('Сильне стиснення волатильності, якась нова фраза'),
  T('Заряд'),
  T('Сильне стиснення волатильності, накопичення потенційної енергії, перекіс у SHORT — сигнал на напрямок поки неоднозначний.'),
  Object.keys(VSV_I18N.missing).length]));
"""


def test_engine_never_mixes_languages():
    """01.12: «речення збираються з різних мов». Невідомий складений текст
    лишається ЦІЛИМ, а не перекладається шматками; відомий — повністю."""
    if not shutil.which('node'):
        return
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        js = os.path.join(d, 's.js')
        open(js, 'w').write(STRICT)
        a, b, c, full, miss = json.loads(subprocess.check_output(['node', js, os.path.join(ROOT, 'infosite', 'js') + '/']))
    assert a == 'Перекіс «Пружини»: якесь зовсім нове речення без перекладу', a
    assert b == 'Сильне стиснення волатильності, якась нова фраза', b
    assert c and not re.search('[А-Яа-я]', c)
    assert not re.search('[А-Яа-я]', full), full
    assert miss >= 2


def test_summary_is_given_as_whole_phrases():
    a = _va().analyze(SCREEN)
    ps = a['summary_parts']
    assert ps[0][0].isupper() and ps[-1].endswith('.')
    assert a['summary'] == ', '.join(ps[:-1]) + ' — ' + ps[-1]


def test_decision_book_does_not_depend_on_decision_center_toggle():
    """01.12: «VSV-Decision — де всі монети?» (0 з 58). Тумблер блоку — сам
    по собі рішення людини; «Enable Decision Center» книгу не гасить, а будь-яка
    причина відмови видна в таблиці."""
    tm = _rd('detection/trade_manager.py')
    seg = tm[tm.index('    def compute_decision('):][:2500]
    assert 'force: bool = False' in seg and "if not force and not self._settings.get('entry_score_enabled'" in seg
    assert seg.count('self._decision_err') >= 3
    ff = _rd('detection/fuel_filter.py')
    assert 'tm.compute_decision(S, price, force=True)' in ff and "'dec_run':" in ff
    assert 'dec_run' in _rd('templates/smart_money.html')


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
