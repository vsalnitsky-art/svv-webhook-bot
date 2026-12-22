"""🛰 02.12: «СЕТАП» у VSV SIGNALS → особисто в Telegram (свій тумблер у
кожного користувача) + Watchlist праворуч від графіка (інфосайт і бот)."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _ip():
    spec = importlib.util.spec_from_file_location('_t_ip_setup', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


IP = _ip()


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _row(S, ready=True):
    return {'symbol': S, 'ai_ready': ready, 'price': 1.2345, 'score': 82, 'grade': 'A', 'charge': 77}


def test_one_signal_per_direction():
    amap = {'AAAUSDT': {'side': 'LONG', 'scenario_name': 'x'}}
    out, st = IP.vsv_setup_new([_row('AAAUSDT')], amap, {}, 1000)
    assert out == [] and st['init']                       # перший прохід — тиха база
    out, st = IP.vsv_setup_new([_row('AAAUSDT')], amap, st, 1060)
    assert out == []                                      # той самий сетап — тиша
    out, st = IP.vsv_setup_new([_row('BBBUSDT')], {'BBBUSDT': {'side': 'SHORT'}}, st, 1100)
    assert [(r['symbol'], s) for r, s, _ in out] == [('BBBUSDT', 'SHORT')]
    out, st = IP.vsv_setup_new([_row('BBBUSDT')], {'BBBUSDT': {'side': 'SHORT'}}, st, 1200)
    assert out == []
    # зник і знову той самий бік за кулдаун — без повтору
    out, st = IP.vsv_setup_new([_row('BBBUSDT', False)], {}, st, 1300)
    out, st = IP.vsv_setup_new([_row('BBBUSDT')], {'BBBUSDT': {'side': 'SHORT'}}, st, 1400)
    assert out == []
    # протилежний бік — новий сигнал
    out, st = IP.vsv_setup_new([_row('BBBUSDT')], {'BBBUSDT': {'side': 'LONG'}}, st, 1500)
    assert [(r['symbol'], s) for r, s, _ in out] == [('BBBUSDT', 'LONG')]
    # порожня таблиця — «немає даних», стан не чіпаємо
    out, st2 = IP.vsv_setup_new([], {}, st, 1600)
    assert out == [] and st2 == st
    # без боку ШІ — не сигнал
    out, _ = IP.vsv_setup_new([_row('CCCUSDT')], {'CCCUSDT': {}}, st, 1700)
    assert out == []


def test_after_cooldown_same_side_repeats():
    amap = {'AAAUSDT': {'side': 'LONG'}}
    _, st = IP.vsv_setup_new([_row('AAAUSDT', False)], {}, {}, 0)
    out, st = IP.vsv_setup_new([_row('AAAUSDT')], amap, st, 10)
    assert len(out) == 1
    _, st = IP.vsv_setup_new([_row('AAAUSDT', False)], {}, st, 20)
    out, _ = IP.vsv_setup_new([_row('AAAUSDT')], amap, st, 20 + IP.VSV_SETUP_COOLDOWN + 1)
    assert len(out) == 1


def test_text_is_short_and_has_the_essentials():
    t = IP.vsv_setup_text(_row('AAAUSDT'), 'LONG',
                          {'scenario_name': '💥 Пробій після стиснення (squeeze)', 'confidence': 64,
                           'plan': {'stop': 1.2, 'target': 1.4, 'rr': 2.1}})
    for k in ('СЕТАП', 'LONG', '#AAAUSDT', '1.2345', 'Пробій', '64%', 'SL', '1.4', 'R 2.1', 'VSV 82 A', 'заряд 77'):
        assert k in t, k
    assert len(t.split('\n')) <= 6


def test_toggle_is_per_coin():
    cur = IP.user_info({}, [])
    assert cur['vsv_setup'] == []
    out, err = IP.apply_change(cur, {'vsv_setup': {'symbol': 'btc', 'on': True}}, [])
    assert out['vsv_setup'] == ['BTCUSDT'] and not err
    out, _ = IP.apply_change(out, {'vsv_setup': {'symbol': 'ETHUSDT', 'on': True}}, [])
    out, _ = IP.apply_change(out, {'vsv_setup': {'symbol': 'BTCUSDT', 'on': False}}, [])
    assert out['vsv_setup'] == ['ETHUSDT']
    assert IP.vsv_setup_norm(True) == []                     # старе булеве → порожньо
    subs = [('1', ['ETHUSDT']), ('2', ['BTCUSDT', 'ETHUSDT']), ('3', [])]
    assert IP.vsv_setup_recipients(subs, 'ETHUSDT') == ['1', '2']
    assert IP.vsv_setup_recipients(subs, 'BTCUSDT') == ['2']
    src = _rd('web/info_portal.py')
    assert "('vsv_setup', 'sec_signals')" in src             # без права — не вмикається
    auth = _rd('web/auth.py')
    i = auth.index('def info_vsv_setup_subscribers')
    seg = auth[i:i + 1300]
    assert '_is_active' in seg and 'sec_signals' in seg and 'telegram_chat_id' in seg
    j = src.index('def vsv_setup_tick')
    tick = src[j:src.index('def _vsv_tg_loop')]
    # 👥 23.12: особисто, через спільну чергу Telegram (web/tg_outbox), не в групу
    assert 'tg_outbox' in tick and 'notify_category' not in tick and 'vsv_setup_recipients' in tick


def test_tick_sends_only_to_coin_subscribers():
    sent = []
    IP._vsv_tg['boot'] = 0
    IP._vsv_setup['st'] = {'init': True, 'm': {}}
    IP._rec_cache['p'] = (10 ** 12, {'rows': [_row('AAAUSDT'), _row('BBBUSDT')]})
    IP._rec_cache['amap'] = (10 ** 12, {'AAAUSDT': {'side': 'LONG'}, 'BBBUSDT': {'side': 'SHORT'}})
    IP._vsubs.update({'at': 10 ** 12, 'data': [('7', ['AAAUSDT'])]})
    IP._vsv_db = lambda: None
    done = IP.vsv_setup_tick(now=10 ** 12, send=lambda c, t: sent.append((c, t)) or True)
    assert ('AAAUSDT', 'LONG') in done and [c for c, _ in sent] == ['7']
    assert '#AAAUSDT' in sent[0][1]


def test_ui_toggle_in_row():
    idx, app = _rd('infosite/index.html'), _rd('infosite/js/app.js')
    assert 'rec-setup-tg' not in idx                         # загального тумблера більше немає
    assert 'recSetBtn(r)' in app and 'data-vsvset' in app
    assert 'saveMine({ vsv_setup: { symbol: S, on: on } })' in app


def test_sbr_15m_only_score_100_and_chart_5m():
    assert IP.SBR_CHART_TFS == ('15m', '1h', '4h') and IP.SBR_SUB_TFS == ('15m', '1h', '4h')
    assert IP.sbr_tf_norm('15m') == '15m' and IP.SBR_MIN_SCORE == {'15m': 100.0}
    assert '5m' in IP.CHART_TFS
    import sys, types
    fake = types.ModuleType('detection.sbr_signals')
    fake.closed_bars = lambda kl, b, now: kl
    fake.compute_signals = lambda cb, b: [{'side': 'LONG', 't': 1, 'score': 99.9}, {'side': 'SHORT', 't': 2, 'score': 100.0}]
    old = sys.modules.get('detection.sbr_signals')
    sys.modules['detection.sbr_signals'] = fake
    try:
        assert [x['side'] for x in IP.sbr_of([1], '15m', 0)] == ['SHORT']
        assert len(IP.sbr_of([1], '1h', 0)) == 2
    finally:
        if old is not None:
            sys.modules['detection.sbr_signals'] = old
        else:
            sys.modules.pop('detection.sbr_signals', None)
    app = _rd('infosite/js/app.js')
    assert 'var SBR_CHART_TFS = ["15m", "1h", "4h"]' in app and '"5m", "15m", "30m", "1h", "4h", "1d"' in app


def test_arc_tool():
    ud = _rd('web/user_drawings.py')
    assert "'arc'" in ud and "'t3', 'p3', 'l3'" in ud
    spec = importlib.util.spec_from_file_location('_t_ud', os.path.join(ROOT, 'web', 'user_drawings.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    it = m.norm_item({'id': 'a1', 'type': 'arc', 't1': 1, 'p1': 10, 't2': 3, 'p2': 12, 't3': 2, 'p3': 15}, 'BTCUSDT')
    assert it and it['p3'] == 15 and it['t3'] == 2
    it2 = m.norm_item({'id': 'a2', 'type': 'arc', 't1': 1, 'p1': 10, 't2': 3, 'p2': 12}, 'BTCUSDT')
    assert it2['p3'] == 11 and it2['t3'] == 2               # без третьої точки — без вигину
    ct, idx = _rd('infosite/js/chart-tools.js'), _rd('infosite/index.html')
    assert 'function arcGeom' in ct and 'd.type==="arc"' in ct and 'arc:1' in ct
    assert 'data-draw="arc"' in idx and 'id="i-arc"' in idx


def test_watchlist_on_the_right():
    css = _rd('infosite/css/style.css')
    assert '.iw-layout{grid-template-columns:minmax(0,1fr) 276px}.iw-layout>.iw-wl{order:2}' in css
    theme = _rd('static/css/vsv-theme.css')
    assert 'body.vsv-bot-body .sm-layout>.sm-watchlist{order:2}' in theme
    sm = _rd('templates/smart_money.html')
    assert 'grid-template-columns: 1fr 280px;' in sm and 'order: 2; /* 02.12' in sm


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            n += 1
    print(f'OK {n}')
