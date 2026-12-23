"""24.12: тумблер «Легенда на графіку» на панелях QUASIMODO / FUNDING (деф. вимк)."""
import re, subprocess, os
R = os.path.dirname(os.path.abspath(__file__))
rd = lambda p: open(os.path.join(R, p), encoding='utf-8').read()

def test_toggles_on_both_panels():
    h = rd('infosite/index.html')
    assert h.count('data-lgtoggle="qm"') == 1 and h.count('data-lgtoggle="fund"') == 1
    qm = h[h.index('id="qm-card"'):h.index('id="qm-info"')]
    fnd = h[h.index('id="fnd-card"'):h.index('id="fnd-info"')]
    assert 'data-lgtoggle="qm"' in qm and 'data-lgtoggle="fund"' in fnd
    assert 'aria-pressed="false"' in qm  # деф. вимк

def test_maps_pass_legend_key_and_tools_gate_it():
    a = rd('infosite/js/app.js'); t = rd('infosite/js/chart-tools.js')
    assert a.count('lgKey: "qm"') == 2
    assert 'legendOn(T.ovMeta.lgKey)' in t.split('function chipsHTML')[1].split('function legendOn')[0]   # вимкнено → і мітки не малюємо
    assert 'T.ovMeta.lgKey&&!legendOn(T.ovMeta.lgKey)' in t
    assert 'localStorage.getItem("vsv_lg_"+k)==="1"' in t  # лише явне «1» = увімкнено
    assert 'legendRefresh' in t and 'VSV_TOOLS.legendRefresh' in a

def test_translations():
    out = subprocess.run(['node', '-e', "global.window=global;require('./infosite/js/i18n-ui.js');"
        "var D=window.VSV_I18N_DICTIONARIES;['en','ru','pl','de','es'].forEach(function(l){if(!D[l]['Легенда на графіку'])throw l})"],
        cwd=R, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('ok', k)
