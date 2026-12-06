"""02.12: склеювання свічок — сервер віддає лише хвіст від останньої закритої,
браузер доклеює його до історії (у т.ч. з IndexedDB)."""
import os, re, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from test_infosite_0212 import _ip, _rd


def _p(n=10):
    return {'ok': True, 'sig': 's', 'ohlc': [{'time': 100 * i, 'close': i} for i in range(1, n + 1)]}


def test_server_returns_tail_from_since():
    ip = _ip()
    p = _p()
    r = ip.ohlc_since(p, '800')
    assert [b['time'] for b in r['ohlc']] == [800, 900, 1000]
    assert r['ohlc_tail'] == 800 and r['ohlc_n'] == 10
    assert len(p['ohlc']) == 10                           # спільний кеш не чіпаємо


def test_server_full_when_since_unknown():
    ip = _ip()
    p = _p()
    for bad in (None, '', 'x', '0', '850', '50', '99999'):
        r = ip.ohlc_since(p, bad)
        assert 'ohlc_tail' not in r and len(r['ohlc']) == 10, bad
    assert ip.ohlc_since({'ok': False}, '100') == {'ok': False}


def test_route_uses_since():
    src = _rd('web/info_portal.py')
    assert "ohlc_since(p, a.get('since'))" in src


def test_js_merge_and_cache():
    app = _rd('infosite/js/app.js')
    for k in ('function ohlcMergeTail', 'function ohlcSince', 'indexedDB.open("vsv_hist"', '"&since="',
              'HIST.put(hk, c.ohlc)', 'function coinDue', 'COIN_LIVE_MS'):
        assert k in app, k
    node = shutil.which('node')
    if not node:
        return
    a = app.index('  var HIST_MAX'); b = app.index('  var HIST = (function')
    js = app[a:b] + r"""
var base=[1,2,3,4,5].map(function(t){return{time:t*10,close:t}});
var tail=[{time:40,close:44},{time:50,close:55},{time:60,close:6}];
var m=ohlcMergeTail(base,tail,40);
console.log(JSON.stringify([m.map(function(x){return x.time}),m[3].close,ohlcSince(base),
  ohlcMergeTail(base,[{time:45}],45),ohlcMergeTail(null,tail,40),ohlcMergeTail(base,tail,30)]));
"""
    out = subprocess.run([node, '-e', js], capture_output=True, text=True, timeout=30).stdout.strip()
    assert out == '[[10,20,30,40,50,60],44,40,null,null,null]', out


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
