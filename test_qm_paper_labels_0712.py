"""🔱 QM 07.12: 🧪 тестові paper-угоди з міткою «🧪 QM» + підписи дорожньої карти без накладань."""
import json
import os
import shutil
import subprocess

import test_quasimodo_0712 as base

qm = base.qm
ROOT = base.ROOT


def _eng(trade=None, paper_log=None):
    b = base._first_signal_bars()
    now = b[-1]['t'] / 1000 + 3600 + 5
    papers = [] if paper_log is None else paper_log
    eng = base.SigEngine(db=None, md=base._MD(b), get_universe=lambda: {'BTCUSDT': 'sprw'},
                      notify=lambda t: None, trade=trade,
                      paper=lambda S, side, d: papers.append((S, side, d.get('sl'), d.get('tgt'))) or 'opened',
                      log=lambda *a: None)
    return eng, now, papers


def test_settings_defaults():
    s = qm.settings_norm({})
    assert s['paper'] is True and s['paper_min_score'] == 50
    assert qm.settings_norm({'paper_min_score': 'x'})['paper_min_score'] == 50
    assert qm.settings_norm({'paper_min_score': 300})['paper_min_score'] == 100


def test_paper_when_trading_off():
    eng, now, papers = _eng()
    eng.update_settings({'trade': False, 'min_score': 50})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    assert len(papers) == 1 and papers[0][:2] == ('BTCUSDT', 'SHORT')
    assert papers[0][2] and papers[0][3]                 # стоп патерну і ціль 2R
    assert eng.shadow_rows()[0]['paper'] == 'opened'
    assert eng.state()['stat'].get('paper_opened') == 1


def test_weak_setup_also_tested_above_paper_threshold():
    eng, now, papers = _eng()
    eng.update_settings({'trade': False, 'min_score': 100, 'paper_min_score': 0})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    assert len(papers) == 1                              # нижче порогу сигналу, але тест — так


def test_threshold_and_switch():
    eng, now, papers = _eng()
    eng.update_settings({'paper_min_score': 100})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    eng2, now2, papers2 = _eng()
    eng2.update_settings({'paper': False})
    eng2.process('BTCUSDT', 'sprw', now2, need_ltf=False)
    assert papers == [] and papers2 == []


def test_no_paper_when_real_trade_opened_but_yes_on_reject():
    eng, now, papers = _eng(trade=lambda S, side, d: 'opened')
    eng.update_settings({'trade': True, 'learn_gate': False, 'min_score': 50})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    assert papers == []
    eng2, now2, papers2 = _eng(trade=lambda S, side, d: 'rejected')
    eng2.update_settings({'trade': True, 'learn_gate': False, 'min_score': 50})
    eng2.process('BTCUSDT', 'sprw', now2, need_ltf=False)
    assert len(papers2) == 1


def test_paper_default_uses_paper_book_and_label():
    src = open(os.path.join(ROOT, 'detection', 'quasimodo.py'), encoding='utf-8').read()
    body = src[src.index('def _paper_default'):src.index('def _trade_default')]
    assert "book='paper'" in body and 'by_hand=True' in body and 'PAPER_OPENED_BY' in body
    assert qm.PAPER_OPENED_BY == 'qm → QMT'


def test_label_everywhere():
    import importlib.util
    sp = importlib.util.spec_from_file_location('sl', os.path.join(ROOT, 'detection', 'signal_labels.py'))
    sl = importlib.util.module_from_spec(sp); sp.loader.exec_module(sl)
    assert sl.pretty_opened_by('qm → QMT') == '🔱 Quasimodo → 🧪 QM'
    assert sl.signal_code_of('qm → QMT') == 'qm'
    for f, lab in (('templates/smart_money.html', '🧪 QM'), ('infosite/js/app.js', 'QM')):   # 13.12: інфосайт без емодзі
        t = open(os.path.join(ROOT, f), encoding='utf-8').read().replace('"', "'")
        assert "'QMT': '%s'" % lab in t and 'QM-тест' not in t, f
    html = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'id="qm-paper"' in html and 'id="qm-paper-min"' in html and 'paper_min_score' in html


def test_roadmap_chips_and_no_signal_text():
    app = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    body = app[app.index('function qmRoadmap'):app.index('var QM_TF_SEC')]
    assert 'chip: 1' in body and '🔱 сигнал' not in body
    ct = open(os.path.join(ROOT, 'infosite', 'js', 'chart-tools.js'), encoding='utf-8').read()
    assert 'chipLayout' in ct and 'VSV_LIQ_W' in ct and '.pos-label' in ct


def test_chip_layout_never_overlaps_js():
    node = shutil.which('node')
    if not node:
        return
    ct = open(os.path.join(ROOT, 'infosite', 'js', 'chart-tools.js'), encoding='utf-8').read()
    a = ct.index('function chipW'); z = ct.index('function chipObstacles')
    chips = [{'x': 300 + i * 6, 'y': 200 + (i % 3) * 4, 'text': 'label number %d · 12:00' % i,
              'dir': 'above' if i % 2 else 'below', 'left': False} for i in range(8)]
    obst = [{'x': 280, 'y': 170, 'w': 120, 'h': 24}, {'x': 700, 'y': 0, 'w': 100, 'h': 600}]
    js = ct[a:z] + ';const r=chipLayout(%s,800,600,%s);console.log(JSON.stringify(r.map(o=>o.b)))' % (
        json.dumps(chips), json.dumps(obst))
    out = json.loads(subprocess.run([node, '-e', js], capture_output=True, text=True, check=True).stdout)
    boxes = out + obst
    ov = lambda p, q: p['x'] < q['x'] + q['w'] and p['x'] + p['w'] > q['x'] and p['y'] < q['y'] + q['h'] and p['y'] + p['h'] > q['y']
    assert len(out) >= 6
    for i in range(len(out)):
        for j in range(len(boxes)):
            if i != j:
                assert not ov(out[i], boxes[j]), (out[i], boxes[j])
        assert out[i]['x'] + out[i]['w'] <= 700


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('ok')
