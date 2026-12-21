"""21.12: вердикт Decision фразами трейдера — без дублів CTR, з перекладом."""
import importlib.util as u, json, os, subprocess, re

H = os.path.dirname(os.path.abspath(__file__))


def _dc():
    sp = u.spec_from_file_location('dc_2112', os.path.join(H, 'detection', 'decision_center.py'))
    m = u.module_from_spec(sp); sp.loader.exec_module(m); return m


COMPS = [{'value': 15, 'label': 'HTF SHORT: +15'},
         {'value': 10, 'label': 'Обʼєм 4.2× сильний: +10'},
         {'value': -12, 'label': 'CTR максимальна перепроданість: -12'}]


def test_ctr_risk_is_said_once():
    m = _dc()
    p = m.rationale_parts('SHORT', [], COMPS, 'bear', None, {'stc': 0}, True)
    assert p['against'] is None, p          # той самий факт, що й ризик
    assert p['risk']['lead'] == 'SHORT на дні циклу CTR'
    assert p['risk']['zone'] == 'максимальна перепроданість'
    t = m.rationale_text(p)
    assert t.count('перепроданість') == 1 and 'попри' not in t and 'обмежено' not in t, t
    assert p['pros'] == [{'k': 'Старший TF', 'v': 'SHORT'}, {'k': 'Обсяг', 'v': '4.2× від середнього'}]


def test_other_caveat_stays_and_decision_carries_parts():
    m = _dc()
    comps = [{'value': 15, 'label': 'HTF LONG: +15'}, {'value': -10, 'label': 'Прогноз 4H SHORT 70%: -10'}]
    p = m.rationale_parts('LONG', comps, [], 'bull', None, {'stc': 50}, False)
    assert p['risk'] is None and p['against'] == {'k': 'Прогноз 4H', 'v': 'SHORT 70%'}
    d = m.build_decision({'score': 40, 'components': comps, 'verdict': 'good'}, {'score': 0, 'components': []})
    assert d['rationale_parts']['side'] == 'LONG' and d['rationale'] == m.rationale_text(d['rationale_parts'])
    src = open(os.path.join(H, 'web', 'info_portal.py'), encoding='utf-8').read()
    assert "'parts': dec.get('rationale_parts')" in src


def _js(code):
    return subprocess.run(['node', '-'], input=code, capture_output=True, text=True, timeout=30)


def test_every_phrase_is_translated():
    m = _dc()
    texts = set()
    cases = [m.rationale_parts('SHORT', [], COMPS, 'bear', None, {'stc': 0}, True),
             m.rationale_parts('LONG', [{'value': 9, 'label': 'CTR LONG (3б): +9'},
                                        {'value': 8, 'label': 'Прогноз 1H LONG 60%: +8'}],
                               [], None, None, {'stc': 99}, True),
             m.rationale_parts('NEUTRAL', [], [], 'bull', {'side': 0, 'confidence': 55},
                               {'last_dir': 'LONG', 'stc': 40}, False)]
    for p in cases:
        for ph in (p['pros'] + p['mixed'] + ([p['against']] if p['against'] else [])):
            if ph['k']: texts.add(ph['k'])
            texts.add(ph['v'])
        if p['risk']:
            texts |= {p['risk']['lead'], p['risk']['zone'], p['risk']['tail']}
    texts |= {'проти', 'ризик', 'Змішані сигнали', 'чіткої переваги немає'}
    texts = {t for t in texts if re.search('[а-яіїєґʼ]', t, re.I)}
    code = ("global.window=global;" + open(os.path.join(H, 'infosite/js/i18n-ui.js'), encoding='utf-8').read() +
            ";var T=" + json.dumps(sorted(texts), ensure_ascii=False) +
            ";var bad=[];['en','ru','pl','de','es'].forEach(function(l){var D=window.VSV_I18N_DICTIONARIES[l],P=window.VSV_I18N_PATTERNS[l];"
            "T.forEach(function(t){var k=t.replace(/\\d+(?:[.,]\\d+)?/g,'{}');if(!(D[t]||P[k]))bad.push(l+':'+t);});});console.log(JSON.stringify(bad));")
    r = _js(code)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip()) == [], r.stdout


def test_page_renders_parts():
    app = open(os.path.join(H, 'infosite/js/app.js'), encoding='utf-8').read()
    a = app.index('  function decSideCls(x)'); b = app.index('  function decHead(sym)')
    code = ("function esc(s){return String(s);}" + app[a:b] +
            ";console.log(decPartsHTML({side:'SHORT',pros:[{k:'Старший TF',v:'SHORT'}],against:null,"
            "risk:{lead:'SHORT на дні циклу CTR',zone:'максимальна перепроданість',tail:'ймовірний відскок угору — ймовірність знижено'},mixed:[],plain:''}))")
    r = _js(code)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert out.count('перепроданість') == 1 and 'iw-dec-lim' in out and 'Старший TF' in out


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
