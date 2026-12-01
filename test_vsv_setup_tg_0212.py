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


def test_toggle_is_personal_pref():
    cur = IP.user_info({}, [])
    assert cur['vsv_setup'] is False
    out, err = IP.apply_change(cur, {'vsv_setup': True}, [])
    assert out['vsv_setup'] is True and not err
    src = _rd('web/info_portal.py')
    assert "('vsv_setup', 'sec_signals')" in src            # без права — не вмикається
    auth = _rd('web/auth.py')
    assert 'def info_vsv_setup_subscribers' in auth
    i = auth.index('def info_vsv_setup_subscribers')
    seg = auth[i:i + 1200]
    assert '_is_active' in seg and 'sec_signals' in seg and 'telegram_chat_id' in seg
    # особисто, не в групу
    j = src.index('def vsv_setup_tick')
    tick = src[j:src.index('def _vsv_tg_loop')]
    assert 'tg_send' in tick and 'notify_category' not in tick


def test_ui_toggle():
    idx, app = _rd('infosite/index.html'), _rd('infosite/js/app.js')
    assert 'id="rec-setup-tg-on"' in idx
    assert 'saveMine({ vsv_setup: on })' in app and 'recSetupTgPaint(d)' in app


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
