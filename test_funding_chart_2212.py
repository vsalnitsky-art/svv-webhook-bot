"""22.12: графік фандінгу — вісь за силою дисбалансу (BMT: −2.235% → −0.133% мусить іти ВНИЗ)."""
import os, re, subprocess, json
H = os.path.dirname(os.path.abspath(__file__))
def _fn(src, name):
    i = src.index('function ' + name + '(')
    j = src.index('\n}', i)
    return src[i:j + 3]
def _run(js):
    return subprocess.run(['node', '-e', js], capture_output=True, text=True, check=True).stdout.strip()

def test_bot_negative_funding_weakening_goes_down():
    s = open(os.path.join(H, 'templates/smart_money.html')).read()
    code = ''.join(_fn(s, n) for n in ('_fwChart', 'fwFundFlip', 'fwFundEnds'))
    js = code + """
var _fwN=v=>v==null?null:Number(v), _pcHM=t=>'t';
var P=[[0,-2.235],[100,-1.2],[200,-0.133]].map(p=>[p[0],p[1]]);
var html=_fwChart(P,1,'#f','F',v=>v.toFixed(3)+'%',true);
var m=html.match(/points="([^"]+)"/)[1].split(' ').map(x=>+x.split(',')[1]);
console.log(JSON.stringify({ys:m, html:html}));"""
    r = json.loads(_run(js))
    ys = r['ys']
    assert ys[0] < ys[-1], ys      # SVG: менший y = вище → лінія йде ВНИЗ
    assert 'пік -2.235%' in r['html'] and 'найслабше -0.133%' in r['html']
    assert 'max 0.000%' not in r['html']

def test_bot_positive_funding_unchanged():
    s = open(os.path.join(H, 'templates/smart_money.html')).read()
    code = ''.join(_fn(s, n) for n in ('_fwChart', 'fwFundFlip', 'fwFundEnds'))
    js = code + """
var _fwN=v=>v==null?null:Number(v), _pcHM=t=>'t';
var html=_fwChart([[0,0.5],[1,1],[2,2]],1,'#f','F',v=>v.toFixed(3)+'%',true);
var m=html.match(/points="([^"]+)"/)[1].split(' ').map(x=>+x.split(',')[1]);
console.log(JSON.stringify(m));"""
    ys = json.loads(_run(js))
    assert ys[0] > ys[-1]          # ріст позитивного фандінгу — угору

def test_infosite_mirror():
    s = open(os.path.join(H, 'infosite/js/app.js')).read()
    assert 'function fndFundFlip(' in s and 'flip ? (y - lo) : (hi - y)' in s
    s2 = open(os.path.join(H, 'templates/smart_money.html')).read()
    assert 'flip ? (y - lo) : (hi - y)' in s2

if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'): v(); print('OK', k)
