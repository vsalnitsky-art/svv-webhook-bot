"""📌 30.12: угоди монети на графіку (об'єкт LONG/SHORT з рівнями відкриття,
свічки угоди, позначки) · 💰 адміністратору таблиця Funding показується одразу."""
import os, re, subprocess, sys, importlib.util, types
R = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(R, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _src(rel):
    return open(os.path.join(R, rel), encoding='utf-8').read()


def _fn(src, name):
    i = src.index('\ndef ' + name + '(') + 1
    m = re.search(r'\n(?=[^\s#])', src[i + 1:])
    return src[i:i + 1 + m.start()] if m else src[i:]


def _ns(rel, names, extra=None):
    """виконати лише потрібні ЧИСТІ функції модуля (без важких імпортів)"""
    src = _src(rel)
    g = {'time': __import__('time')}
    g.update(extra or {})
    for n in names:
        exec(_fn(src, n), g)
    return g


def test_lv_open_keeps_first_levels():
    g = _ns('detection/trade_manager.py', ['lv_open_note'])
    pos = {'manual_sl': 98.0}
    assert g['lv_open_note'](pos, now=100) is True
    assert pos['lv_open']['sl'] == 98.0 and pos['lv_open']['sl_t'] == 100
    pos['manual_sl'] = 101.0; pos['manual_tp1'] = 104.0; pos['manual_tp'] = 110.0
    g['lv_open_note'](pos, now=200)
    lv = pos['lv_open']
    assert lv['sl'] == 98.0                       # трейл перший рівень не перезаписує
    assert lv['tp1'] == 104.0 and lv['tp2'] == 110.0
    assert g['lv_open_note'](pos, now=300) is False
    p2 = {'sl_price': 95.0, 'tp_price': 120.0}    # стратегічні рівні — коли Manual немає
    g['lv_open_note'](p2)
    assert p2['lv_open']['sl'] == 95.0 and p2['lv_open']['tp2'] == 120.0


def test_closed_records_carry_first_levels():
    s = _src('detection/trade_manager.py')
    assert s.count("'lv_open': pos.get('lv_open')") == 4
    for fn in ('    def _monitor_position(self', '    def _monitor_shadow_position(self'):
        i = s.index(fn)
        assert 'lv_open_note(pos)' in s[i:i + 900]


def test_trade_map_rows():
    g = _ns('web/info_portal.py', ['_tsf', '_tm_num', 'trade_map_row', 'trade_map_rows'],
            {'TRADE_MAP_LIMIT': 30})
    closed = [
        {'symbol': 'BTCUSDT', 'side': 'LONG', 'entry_price': 100, 'exit_price': 103, 'opened_at': 10,
         'closed_at': 20, 'pnl_pct': 3.0, 'reason': 'ai_lock_exit', 'manual_sl': 101, 'manual_tp': 108,
         'lv_open': {'sl': 97, 'tp1': 102, 'tp2': 106}, 'paper_parts': [{'t': 15}]},
        {'symbol': 'BTCUSDT', 'side': 'SHORT', 'entry_price': 100, 'exit_price': 99, 'opened_at': 30,
         'closed_at': 40, 'manual_sl': 102},
        {'symbol': 'ETHUSDT', 'side': 'LONG', 'entry_price': 1, 'exit_price': 1, 'opened_at': 1, 'closed_at': 2},
    ]
    pos = [{'symbol': 'BTCUSDT', 'side': 'SHORT', 'entry_price': 105, 'opened_at': 50, 'manual_sl': 107,
            'tp1_done': True}]
    rows = g['trade_map_rows'](closed, pos, 'btcusdt', 'paper', {'BTCUSDT': 104.0})
    assert [r['opened_at'] for r in rows] == [50, 30, 10]          # відкриті першими, далі найновіші
    o = rows[0]
    assert o['open'] and o['price'] == 104.0 and o['sl'] == 107 and o['tp1_done']
    first = rows[2]
    assert (first['sl'], first['tp1'], first['tp2']) == (97, 102, 106)   # рівні ВІДКРИТТЯ, не останні
    assert first['tp1_t'] == 15 and first['exit'] == 103 and first['lv_first']
    old = rows[1]
    assert old['sl'] == 102 and old['tp2'] is None and not old['lv_first']   # стара угода — останні рівні
    assert g['trade_map_row']({'symbol': 'X', 'side': 'LONG'}, 'paper') is None


def test_route_is_personal_and_permissioned():
    s = _src('web/info_portal.py')
    i = s.index("@app.route('/api/info/trade-map')")
    body = s[i:i + 2200]
    assert "_trade_books(u)" in body and "Cache-Control" in body and "401" in body
    tb = s[s.index('    def _trade_books(u):'):i]
    assert "user_tm.get(u.id)" in tb and "real_source(p, False) == 'own'" in tb
    assert "getattr(own, 'bybit', None) is not None" in tb          # реальна — лише свої ключі
    assert "'/api/info/trade-map'" not in s[s.index('SHARED_PATHS'):s.index('SHARED_PATHS') + 400]


def test_fund_show_default_for_admin():
    g = _ns('web/info_portal.py', ['fund_show_of'])
    f = g['fund_show_of']
    assert f({}, True) is True and f({}, False) is False
    assert f({'fund_show': None}, True) is True
    assert f({'fund_show': False}, True) is False and f({'fund_show': True}, False) is True
    s = _src('web/info_portal.py')
    assert "fund_show=fund_show_of(prefs.get('info'), bool(getattr(u, 'is_admin', False)))" in s


def test_js_tint_marks_and_position():
    app = _src('infosite/js/app.js')
    i = app.index('var TRM = {'); j = app.index('function trmClear()', i)
    js = app[i:j]
    prog = ("var IW={};var document={documentElement:{getAttribute:function(){return 'dark'}}};function curSym(){return 'BTCUSDT'}function snapSec(s){return s}\n" + js +
            "\nTRM.sym='BTCUSDT';TRM.rows=[{side:'LONG',entry:100,opened_at:3600,closed_at:3*3600,pnl_pct:2,tp1_t:7200,book:'paper',sl:98,tp1:102,tp2:105}];"
            "var o=[0,1,2,3,4].map(function(k){return {time:k*3600,open:100,high:101,low:99,close:[99,99,101,99,99][k]}});"
            "var t=trmTint(o);"
            "console.log(JSON.stringify([t[0].color||null,t[1].color,t[2].color,t[3].color,t[4].color||null]));"
            "console.log(JSON.stringify(trmMarks(TRM.rows,o).map(function(m){return [m.text,m.at,m.side]})));"
            "var p=trmPos(TRM.rows[0],o);console.log(JSON.stringify([p.type,p.stop,p.target,p.tp1,p.tag,p.time2]));")
    out = subprocess.run(['node', '-e', prog], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    l = out.stdout.strip().split('\n')
    assert l[0] == '[null,"#fb2c36","#00bb7f","#fb2c36",null]'   # біржові кольори
    # вхід — під свічкою, TP-1 і вихід — над свічкою; відсоток — кольором результату
    assert l[1] == '[["▲ LONG","below","up"],["TP-1","above",""],["+2.00%","above","up"]]'
    assert l[2] == '["long",98,105,102,"trade",14400]'   # коротка угода — мін. 3 свічки
    assert "IW.series.setMarkers(trmMarksMerge(st.marks, o))" in app
    assert "IW.series.update(trmTintBar(bar))" in app


def test_chart_pro_supports_trade_object():
    cp = _src('infosite/js/chart-pro.js')
    assert 'class="pos-line tp1"' in cp and 'pos.tp1' in cp
    assert 'не виставлено' not in cp                             # 30.12: рівня немає — нічого не пишемо
    assert 'pos.dom.lineStop.style.display = pos.noStop ? "none" : ""' in cp
    assert 'if (pos.tag === "trade") return;' in cp            # клік не відкриває вікно заявки
    assert 'hb.color = d.color' in cp and 'ha.color = bar.color' in cp    # Heikin-Ashi лишає колір
    css = _src('infosite/css/style.css')
    assert '.pos-line.tp1' in css and '.pos-trade .pos-del' in css
    idx = _src('infosite/index.html')
    assert 'js/app.js?v=422' in idx and 'js/chart-pro.js?v=234' in idx and 'css/style.css?v=410' in idx


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v(); n += 1
    print('OK', n)
