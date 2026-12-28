"""24.12 (друга правка): Funding — лише кандидати до моніторингу · крива фандінгу
на кожній свічці (з історією розрахунків) · мітки накладок + легенда ·
об'єкт Long / Short = панель SELL / BUY · джерело монети в шапці графіка."""
import importlib.util
import os
import subprocess

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


T = _load('_t_fwt_cm', 'test_funding_watch_2212.py')
fw = T.fw


def _rd(*p):
    return open(os.path.join(_ROOT, *p), encoding='utf-8').read()


def _node(js, *args):
    out = subprocess.run(['node', '-e', js] + list(args), capture_output=True, text=True)
    assert out.returncode == 0 and 'ok' in out.stdout, out.stderr + out.stdout


def test_candidate_rule_is_pure():
    ok, why = fw.early_candidate({'rate': -0.05})
    assert not ok, why
    assert fw.early_candidate({'rate': -0.6})[0]                                   # великий дисбаланс
    assert fw.early_candidate({'rate': -0.2, 'f_1h': -0.08})[0]                    # поглиблюється
    assert not fw.early_candidate({'rate': -0.2, 'f_1h': 0.08})[0]                 # слабшає — ні
    assert fw.early_candidate({'rate': 0.2, 'oi_1h': 3.0})[0]                      # OI росте
    assert fw.early_candidate({'rate': -0.2, 'p_1h': -2.5})[0]                     # рух почався
    assert fw.early_candidate({'rate': -0.01}, spring={'state': 'charged', 'charge': 80})[0]
    assert fw.early_candidate({'rate': -0.01}, spring={'state': 'fired'})[0]
    assert fw.early_candidate({'rate': -0.01}, pump={'stage': 'ignite'})[0]
    print('✓ правило кандидата — чиста функція')


def test_non_candidate_gets_no_bars_candidate_does():
    mk = T._Mkt()
    mk.rate = -0.15                                   # слабкий фандінг, нічого не росте
    calls = []
    e = mk.eng()
    e._fetch_bars = lambda S: calls.append(S) or list(mk.bars)
    T._run(e, mk, 3)
    c = e._coins['ABCUSDT']
    assert not c.get('promoted') and not calls, calls          # не кандидат — без 15m-свічок
    st = e.state(mk.now)
    assert st['pre'][0]['cand'] is False and st['early_filter'] is True
    assert e.symbols() == []                                    # Пампометр не веде не-кандидата
    # заряд Пружини → кандидат → свічки тягнуться
    e._spring = lambda syms: {'ABCUSDT': {'state': 'charged', 'charge': 78}}
    T._run(e, mk, 2)
    c = e._coins['ABCUSDT']
    assert calls and (c.get('cand_until') or 0) > mk.now, c.get('cand_why')
    assert 'Пружини' in c.get('cand_why', '') and e.symbols() == ['ABCUSDT']
    assert any(ev['stage'] == 'cand' for ev in c['events'])
    # фільтр вимкнено → як раніше (усі монети сканера)
    mk2 = T._Mkt(); mk2.rate = -0.15
    e2 = mk2.eng(); e2._settings['early_filter'] = False
    got = []
    e2._fetch_bars = lambda S: got.append(S) or list(mk2.bars)
    T._run(e2, mk2, 2)
    assert got
    print('✓ до моніторингу — лише кандидати (заряджені / розряджаються)')


def test_fhist_with_time_goes_to_map():
    mk = T._Mkt()
    e = mk.eng()
    t0 = mk.now - 3 * 8 * 3600
    e._fetch_fhist = lambda S: [[t0, -0.4], [t0 + 28800, -0.7], [t0 + 57600, -1.1]]
    T._run(e, mk, 3)
    c = e._coins['ABCUSDT']
    assert c['fhist'] == [-0.4, -0.7, -1.1] and c['fhist_pts'][0] == [int(t0), -0.4]
    m = e.fund_map('ABCUSDT')
    assert m['hist'] and m['hist'][-1][1] == -1.1 and m['curve']
    print('✓ історія фандінгу з часом → крива на графіку')


def test_js_curve_is_per_candle_with_history():
    js = r"""
    var src = require('fs').readFileSync(process.argv[1], 'utf8');
    function cut(name){ var i = src.indexOf('function ' + name + '('); var j = src.indexOf('\n  }', i); return src.slice(i, j + 4); }
    eval(cut('fmCurve'));
    var oh = []; for (var i = 0; i < 8; i++) oh.push({time: 3600 * i});
    // розрахунки о 4г (−0.4) і 8г (−0.7); семпли монітора з 6.5 год
    var pts = fmCurve([[23400, -0.9], [24000, -1.0], [27000, -1.2]], oh, [[14400, -0.4], [28800, -0.7]]);
    var v = {}; pts.forEach(function (p) { v[p.time / 3600] = p.value; });
    // свічки до першого розрахунку (0..3г): ставка, розрахована о 4г
    if (v[0] !== -0.4 || v[3] !== -0.4) throw new Error('hist ' + JSON.stringify(v));
    // 4..5г: наступний розрахунок (8г)
    if (v[4] !== -0.7 || v[5] !== -0.7) throw new Error('hist2 ' + JSON.stringify(v));
    // 6г: останній семпл усередині свічки; 7г — останнє відоме (без «дірки»)
    if (v[6] !== -1.0 || v[7] !== -1.2 || pts.length !== 8) throw new Error('live ' + JSON.stringify(v));
    console.log('ok');
    """
    _node(js, os.path.join(_ROOT, 'infosite', 'js', 'app.js'))
    app = _rd('infosite', 'js', 'app.js')
    assert 'addBaselineSeries' in app and 'fmCurve(m.curve, ohlc, m.hist)' in app
    assert 'fm-lbl' in app and 'cvT("старт")' not in app   # лише відсотки на кривій          # старт і поточне — на кривій
    assert "VT.setOverlay(FM.sym" not in app                         # фандінг — без накладки міток
    print('✓ крива фандінгу на кожній свічці, старт і поточне значення')


def test_overlay_markers_and_legend():
    ct = _rd('infosite', 'js', 'chart-tools.js')
    assert 'function markList(' in ct and 'function legendPaint(' in ct and 'tv-ov-legend' in ct
    assert 'class="ov-mark"' in ct and 'class="ov-chip"' not in ct     # довгих чипів на графіку більше немає
    assert 'function setOverlay(sym,items,meta)' in ct
    js = r"""
    var src = require('fs').readFileSync(process.argv[1], 'utf8');
    var i = src.indexOf('function markList('), j = src.indexOf('\n  }', i);
    var MARK_W = 17, MARK_H = 15; eval(src.slice(i, j + 4));
    var ch = [{text: 'a · 1'}, {text: 'b · 2'}, {text: 'a · 1'}, {text: 'c · 3'}];
    var l = markList(ch);
    if (l.length !== 3 || ch[2].n !== 1 || ch[3].n !== 3 || ch[0].w !== 17) throw new Error(JSON.stringify(ch));
    console.log('ok');
    """
    _node(js, os.path.join(_ROOT, 'infosite', 'js', 'chart-tools.js'))
    app = _rd('infosite', 'js', 'app.js')
    assert 'VP.place(r.pos)' in app                       # угода фандінгу — об'єкт Long/Short
    assert 'VT.setOverlay(r.symbol, m.items, { lgKey: "qm", title: "🔱 Quasimodo · "' in app
    css = _rd('infosite', 'css', 'style.css')
    assert '.tv-ov-legend{' in css and '.tv-drawings .ov-mark{' in css
    print('✓ мітки з номерами + легенда в куті (QM і Funding)')


def test_position_object_uses_trade_panel():
    cp = _rd('infosite', 'js', 'chart-pro.js')
    tp = _rd('infosite', 'js', 'trade-panel.js')
    i = cp.index('function selectPosition(pos)')
    body = cp[i:cp.index('function orderTicketPaint', i)]
    assert 'VT.open(pos.type === "short" ? "SHORT" : "LONG", { tp: pos.target, sl: pos.stop' in body
    assert body.index('VT.open(') < body.index('initOrderTicket()')        # панель SELL / BUY — першою
    assert "(!opt.restored && !opt.tag)) selectPosition(pos)" in cp        # об'єкт карти вікно сам не відкриває
    assert 'function openPanel(side, opts)' in tp and 'function busyBooks()' in tp
    assert 'вже відкрита — керуйте нею лініями на графіку' in tp
    assert 'hasPos: hasPos' in tp
    for f in ('chart-pro.js', 'trade-panel.js', 'chart-tools.js', 'app.js', 'i18n-ui.js'):
        subprocess.run(['node', '--check', os.path.join(_ROOT, 'infosite', 'js', f)], check=True)
    print('✓ об\'єкт Long / Short відкриває панель SELL / BUY; при відкритій угоді — без вікна')


def test_view_source_badge():
    app = _rd('infosite', 'js', 'app.js')
    assert 'function recOpenOnChart(sym, src)' in app and 'viewSrcLabel(IW.viewSrc)' in app
    assert '>🛰 VSV SIGNALS</span>' not in app
    for src in ('"rec"', '"qm"', '"rdy"', '"fund"'):
        assert 'recOpenOnChart(' in app and src in app
    assert 'recOpenOnChart(S, "fund")' in app and 'recOpenOnChart(r.symbol, "qm")' in app
    i18n = _rd('infosite', 'js', 'i18n-ui.js')
    for k in ('Позначки на графіку', 'Угода по {} вже відкрита — керуйте нею лініями на графіку',
              '👁 Перегляд', 'зараз {}'):
        assert k in i18n, k
    print('✓ бейдж називає таблицю, з якої відкрито монету')


def test_bot_page_candidate_toggle():
    sm = _rd('templates', 'smart_money.html')
    assert 'id="fw-early-filter"' in sm and "early_filter: g('fw-early-filter')" in sm
    assert 'fw-pre-chip${x.cand' in sm
    fl = _rd('web', 'flask_app.py')
    assert "'paper', 'early', 'early_filter', 'max_risk_pct')" in fl
    print('✓ бот: перемикач «лише кандидати»')


if __name__ == '__main__':
    fns = [v for k, v in list(globals().items()) if k.startswith('test_')]
    for f in fns:
        f()
    print('OK', len(fns))
