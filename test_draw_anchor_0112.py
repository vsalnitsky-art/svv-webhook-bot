"""01.12: малюнки графіка привʼязані до (час, ціна), як у TradingView —
на будь-якому TF і масштабі точка стоїть там, куди її поставили."""
import json, os, subprocess, textwrap
ROOT = os.path.dirname(os.path.abspath(__file__))


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _time_mod():
    app = _rd('infosite/js/app.js')
    i = app.index('var VSV_TIME = (function () {')
    j = app.index('window.VSV_TIME = VSV_TIME;')
    return app[i:j]


def _node(js):
    r = subprocess.run(['node', '-e', js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_time_mapping_survives_timeframe_change():
    js = _time_mod() + textwrap.dedent('''
    function mk(step, n, t0) { var o = []; for (var i = 0; i < n; i++) o.push({ time: t0 + i * step });
      var sp = 7; return { coin: { ohlc: o }, chart: { timeScale: function () { return {
        logicalToCoordinate: function (l) { return l === Math.floor(l) ? 10 + l * sp : 0; },
        coordinateToLogical: function (x) { return Math.round((x - 10) / sp); },
        timeToCoordinate: function () { return null; } }; } } }; }
    var h1 = mk(3600, 100, 36000), m15 = mk(900, 400, 36000), h4 = mk(14400, 25, 36000);
    var t = VSV_TIME.at(h1, 10 + 40 * 7 + 3);               // клік між свічками 40 і 41
    var out = { t: t, back: VSV_TIME.x(h1, t),
      l15: VSV_TIME.t2l(m15, t), l4: VSV_TIME.t2l(h4, t), open: VSV_TIME.t2l(m15, 36000 + 40 * 3600),
      fut: VSV_TIME.t2l(h1, 36000 + 105 * 3600), past: VSV_TIME.t2l(h1, 36000 - 2 * 3600),
      rt: VSV_TIME.l2t(h1, VSV_TIME.t2l(h1, 36000 + 12345)) };
    console.log(JSON.stringify(out));''')
    r = _node(js)
    assert abs(r['back'] - (10 + 40 * 7 + 3)) < 1e-6        # точка лишається там, куди клікнули
    assert abs(r['t'] - (36000 + 40 * 3600 + 3 / 7 * 3600)) < 1e-6
    assert abs(r['l15'] - (40 * 4 + 4 * 3 / 7)) < 1e-6      # той самий момент на 15m
    assert abs(r['l4'] - (40 * 3600 + 3 / 7 * 3600) / 14400) < 1e-6
    assert r['open'] == 160                                 # відкриття 1H-свічки = 15m-свічка тієї ж хвилини
    assert abs(r['fut'] - 105) < 1e-9 and abs(r['past'] + 2) < 1e-9
    assert abs(r['rt'] - (36000 + 12345)) < 1e-6


def test_every_tool_renders_by_time_not_bar_number():
    ct = _rd('infosite/js/chart-tools.js')
    assert 'function xAt(iw,tm,lg)' in ct and 'window.VSV_TIME.x(iw,tm)' in ct
    assert 'var xOf=function(tm,lg){return xAt(iw,tm,lg)}' in ct
    assert 'var x=xAt(iw,p.t,p.l)' in ct and 'var tx0=xAt(iw,d.t1,d.l1)' in ct
    assert 'window.VSV_TIME.x2l(iw,x)' in ct                 # клік не округлюється до свічки
    assert 't:q.t!=null?q.t+dt:q.t' in ct                    # олівець рухається за часом
    cp = _rd('infosite/js/chart-pro.js')
    assert 'window.VSV_TIME.x(IW, t)' in cp and 'window.VSV_TIME.at(IW, clickX)' in cp   # 13.12: через posX
    assert 'window.VSV_TIME.at(IW, x)' in cp                 # лінійка


if __name__ == '__main__':
    test_time_mapping_survives_timeframe_change(); test_every_tool_renders_by_time_not_bar_number(); print('OK 2')
