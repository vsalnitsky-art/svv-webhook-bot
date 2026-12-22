"""🕒 22.12: індикатор «Sessions [SVV]» на інфосайті — порт Pine (розрахунок
бар за баром) + режим «Авто»: кожна сесія у своєму поясі з DST."""
import json, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.join(HERE, 'infosite', 'js', 'sessions.js')

RUN = r'''
const vm = require('vm'), fs = require('fs');
const ctx = { window: {}, console };
vm.createContext(ctx); vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);
const S = ctx.window.VSV_SESSIONS;
const H = 3600, out = {};
function bars(t0, n) { const a = []; for (let i = 0; i < n; i++) a.push({ time: t0 + i * H, open: 100 + i, high: 101 + i, low: 99 + i, close: 100 + i, volume: 10 }); return a; }
function inNy(cfg, t) { const r = S.compute([{time: t - H, open:1,high:1,low:1,close:1,volume:1}, {time: t, open:1,high:1,low:1,close:1,volume:1}], cfg, 'BTCUSDT'); return r.sess[0].is[1]; }
const auto = S.norm({}), utc = S.norm({ auto: false });
// 22.12.2026 — EST (UTC-5): 08:00 ET = 13:00 UTC; 01.07.2026 — EDT (UTC-4): 08:00 ET = 12:00 UTC
out.win_auto = [inNy(auto, Date.UTC(2026,11,22,12)/1000), inNy(auto, Date.UTC(2026,11,22,13)/1000)];
out.sum_auto = [inNy(auto, Date.UTC(2026,6,1,11)/1000), inNy(auto, Date.UTC(2026,6,1,12)/1000)];
out.sum_utc  = [inNy(utc, Date.UTC(2026,6,1,12)/1000), inNy(utc, Date.UTC(2026,6,1,13)/1000)];
const sh = S.norm({ auto: false, tz_incr: 2 });
out.shift = [inNy(sh, Date.UTC(2026,11,22,10)/1000), inNy(sh, Date.UTC(2026,11,22,11)/1000)];
out.syd = [S.inWindow(22*60, S.parseSes('2100-0600')), S.inWindow(5*60, S.parseSes('2100-0600')), S.inWindow(7*60, S.parseSes('2100-0600'))];
// Range + VWAP + Max/Min (UTC режим, New York 13-22)
const cfg = S.norm({ auto: false, sessions: [{ vwap: true, maxmin: true }] });
const b = bars(Date.UTC(2026,11,22,10)/1000, 16);   // 10:00 .. 01:00
const r = S.compute(b, cfg, 'BTCUSDT').sess[0];
out.box = r.boxes.map(x => [x.i0, x.i1, x.top, x.bot]);
out.vwap = [r.vwap[2], r.vwap[3], r.vwap[4], r.vwap[13]];
out.maxmin = [r.max[2], r.max[3], r.max[12], r.min[12]];
// перший бар уже в сесії — Pine не стартує (session[1] = na)
const first = S.compute(bars(Date.UTC(2026,11,22,14)/1000, 3), cfg, 'BTCUSDT').sess[0];
out.first = first.boxes.length;
// денний роздільник
out.days = S.compute(bars(Date.UTC(2026,11,22,0)/1000, 50), S.norm({ auto: false }), 'BTCUSDT').dayDiv.map(d => d.day);
console.log(JSON.stringify(out));
'''


def _run():
    r = subprocess.run(['node', '-e', RUN, JS], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_auto_follows_daylight_saving_time():
    o = _run()
    assert o['win_auto'] == [0, 1]           # зима: 08:00 ET = 13:00 UTC
    assert o['sum_auto'] == [0, 1]           # літо: 08:00 ET = 12:00 UTC
    assert o['sum_utc'] == [0, 1]            # оригінал: 13:00 UTC завжди
    assert o['shift'] == [0, 1]              # UTC+2: 13:00 → 11:00 UTC
    assert o['syd'] == [True, True, False]   # сесія через північ


def test_range_vwap_maxmin_like_pine():
    o = _run()
    # бари 10:00.. (i=3 — 13:00 початок, i=11 — 21:00 останній у сесії)
    assert o['box'] == [[3, 11, 112, 102]]
    assert o['vwap'][0] is None and o['vwap'][1] == 103 and o['vwap'][2] == 103.5 and o['vwap'][3] is None
    assert o['maxmin'][1] is None and o['maxmin'][2] == 112 and o['maxmin'][3] == 102
    assert o['maxmin'][0] == 101             # до першої сесії — high першого бару (var max = high)
    assert o['first'] == 0
    assert o['days'] == [3, 4]               # 23.12 середа, 24.12 четвер


def test_page_wiring():
    html = open(os.path.join(HERE, 'infosite', 'index.html'), encoding='utf-8').read()
    assert 'js/sessions.js?v=' in html and 'data-sessions-on' in html and 'data-sessions-cfg' in html
    src = open(JS, encoding='utf-8').read()
    for k in ('"1300-2200"', '"0700-1600"', '"0000-0900"', '"2100-0600"', '#ff5d00', '#2157f3', '#e91e63', '#ffeb3b',
              'bg_transp: 90', 'show_day_div: true', '"Innactive"', '"LuxAlgo"', 'tz_incr', 'use_exchange'):
        assert k in src, k
    assert 'makeDialogDraggable:makeDialogDraggable' in open(os.path.join(HERE, 'infosite', 'js', 'chart-tools.js'), encoding='utf-8').read()


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
