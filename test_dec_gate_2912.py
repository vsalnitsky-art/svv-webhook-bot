"""🧠 29.12 (кейс ZEC): ворота «Decision проти» для угод ШІ + тінь «E1 за трендом»
+ порожній рядок у шапці P&L прибрано."""
import importlib.util, os, sys, types
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _mod():
    spec = importlib.util.spec_from_file_location('detection.ai_signals', os.path.join(ROOT, 'detection', 'ai_signals.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.ai_signals'] = m
    spec.loader.exec_module(m)
    return m


A = _mod()
ZEC = {'recommended': 'LONG', 'prob_long': 0.72, 'prob_short': 0.28, 'verdict': 'good'}


def test_strong_opposite_decision_blocks():
    s = A.ai_settings_norm({})
    assert s['dec_gate'] is True and s['dec_against_min'] == 70
    why = A.dec_block('SHORT', ZEC, s)
    assert why.startswith(A.DEC_GATE_PREFIX) and 'LONG 72%' in why
    assert A.dec_block('LONG', ZEC, s) == ''                       # за угодою
    weak = dict(ZEC, prob_long=0.62, prob_short=0.38)
    assert A.dec_block('SHORT', weak, s) == ''                     # не «сильний»
    assert A.dec_block('SHORT', {'recommended': 'NEUTRAL'}, s) == ''
    assert A.dec_block('SHORT', None, s) == ''                     # немає даних — не блокує
    assert A.dec_block('SHORT', ZEC, dict(s, dec_gate=False)) == ''


def test_gate_is_wired_into_entry_and_is_protective():
    src = open(os.path.join(ROOT, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    body = src[src.index('def ai_entry_block('):src.index('def ', src.index('def ai_entry_block(') + 20)]
    assert 'dec_block(sd, dec, s)' in body
    assert 'dec=dc' in src and 'def decision_for' in src and 'force=True' in src
    msrc = open(os.path.join(ROOT, 'detection', 'ai_memory.py'), encoding='utf-8').read()
    nev = msrc[msrc.index('NEVER = ('):msrc.index(')', msrc.index('NEVER = ('))]
    assert "'decision'" in nev and "('decision', ('🧠 Decision проти',))" in msrc


def test_shadow_e1_with_trend():
    rs = [{'tf': 'cwo', 'scen': 'E1', 'side': 'LONG', 'dec_side': 'LONG', 'dec_p': 72, 'done': True,
           'last': 1.2, 'mfe': 2, 'mae': -0.5},
          {'tf': 'cwo', 'scen': 'E1', 'side': 'LONG', 'dec_side': 'SHORT', 'dec_p': 80, 'done': True,
           'last': -0.4, 'mfe': 0.2, 'mae': -1},
          {'tf': 'cwo', 'scen': 'E2', 'side': 'SHORT', 'done': True, 'last': 0.1, 'mfe': 0.3, 'mae': -0.2}]
    st = A.vdir_stats(rs)
    assert st['cwo_e1']['n'] == 2 and st['cwo_e1_dec']['n'] == 1
    html = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'v.cwo_e1_dec' in html and 'id="aip-dec-gate"' in html and 'dec_against_min' in html


def test_pp_head_open_slot_takes_no_space_on_bot():
    js = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    f = js[js.index('function utPaperExtrasPaint'):js.index('function utPaperExtrasPaint') + 900]
    assert 'ob.style.display = own ? "" : "none"' in f and 'visibility = own ? "visible" : "hidden"' not in f


def _sl():
    spec = importlib.util.spec_from_file_location('detection.ai_selflearn', os.path.join(ROOT, 'detection', 'ai_selflearn.py'))
    m = importlib.util.module_from_spec(spec)
    sys.modules['detection.ai_selflearn'] = m
    spec.loader.exec_module(m)
    return m


def test_decision_in_every_shadow_entry():
    L = _sl()
    assert L.dec_align('LONG', 'LONG', 72) == 'with70' and L.dec_align('LONG', 'LONG', 60) == 'with'
    assert L.dec_align('SHORT', 'LONG', 72) == 'against70' and L.dec_align('SHORT', 'LONG', 55) == 'against'
    assert L.dec_align('LONG', 'NEUTRAL', None) == 'flat' and L.dec_align('LONG', None, None) is None
    done = [{'scen': 'E3', 'side': 'LONG', 'dec_al': 'with70', 'done': True, 'res': 'win', 'r': 1.5},
            {'scen': 'E3', 'side': 'LONG', 'dec_al': 'against', 'done': True, 'res': 'loss', 'r': -1.0}]
    lr = L.learn(done, [], {})
    assert lr['dec']['E3|with70']['n'] == 1 and lr['dec']['ALL|against']['n'] == 1
    src = open(os.path.join(ROOT, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    f = src[src.index('def _sl_entry'):src.index('def _sl_entry') + 2600]
    assert "r['dec_al']" in f and 'decision_for(S, now)' in f
    html = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert '_aipDecHTML(L.dec)' in html


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v(); n += 1
    print(f'{n} passed')
