"""02.12: позначка «VSV-бабло» біля BTC у Watchlist інфосайту — лише LONG/SHORT."""
import os, json, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__))
JS = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()


def _fn(name):
    a = JS.index('function ' + name + '(')
    b = JS.index('\n  }\n', a) + 4
    return JS[a:b]


def test_mark_only_for_long_short():
    src = ('var MM_SYMS=["BTCUSDT"];var IW={rows:{}};function esc(s){return String(s)}'
           + _fn('mmMarkInner') + 'var out={};'
           + 'for(const d of ["LONG","SHORT","FLAT",null]){IW.rows.BTCUSDT=d?{mm:{dir:d,str:50}}:{};out[d]=mmMarkInner("BTCUSDT");}'
           + 'IW.rows.ETHUSDT={mm:{dir:"LONG",str:50}};out.eth=mmMarkInner("ETHUSDT");'
           + 'console.log(JSON.stringify(out));')
    r = json.loads(subprocess.check_output(['node', '-e', src]).decode())
    assert 'long' in r['LONG'] and '▲' in r['LONG']
    assert 'short' in r['SHORT'] and '▼' in r['SHORT']
    assert r['FLAT'] == '' and r['null'] == '' and r['eth'] == ''


def test_row_and_live_update_use_the_mark():
    assert "mmMark(sym) + ext" in JS
    rq = JS[JS.index('function renderQuotes('):]
    rq = rq[:rq.index('\n  }\n')]
    assert '.iw-mm-slot' in rq and 'mmMarkInner(sym)' in rq
    css = open(os.path.join(ROOT, 'infosite', 'css', 'style.css'), encoding='utf-8').read()
    assert '.iw-mm-mark.long' in css and '.iw-mm-slot:empty{display:none}' in css


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); n += 1; print('OK', k)
    print(n, 'passed')
