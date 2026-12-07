"""🔷 Фірмовий сигнал VSV (BTC · SBR 30m · Score 100%) + ✍️ текст / підписи на графіку (01.12)."""
import ast
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _ilu


def _load(name, rel):
    sp = _ilu.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), rel))
    m = _ilu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


vs = _load('_t_vsv', 'detection/vsv_signal.py')
ud = _load('_t_ud', 'web/user_drawings.py')
ROOT = os.path.dirname(os.path.abspath(__file__))


def _sig(score=100.0, side='LONG'):
    return {'side': side, 'score': score, 'trigger': 91234.5, 'sl': 90100.0, 'close_t': 1_700_000_000}


def test_pick_requires_exactly_100_btc_30m():
    s = {'vsv_on': True}
    assert vs.vsv_pick(s, 'BTCUSDT', [('30m', _sig())])[0] == '30m'
    assert vs.vsv_pick(s, 'BTCUSDT', [('30m', _sig(99.99))]) is None
    assert vs.vsv_pick(s, 'ETHUSDT', [('30m', _sig())]) is None
    assert vs.vsv_pick(s, 'BTCUSDT', [('1h', _sig())]) is None
    assert vs.vsv_pick({'vsv_on': False}, 'BTCUSDT', [('30m', _sig())]) is None


def test_caption_only_direction_trigger_sl():
    """02.12: напрямок + «зміни потребують уваги», БЕЗ рівнів Trigger / SL."""
    cap = vs.vsv_caption('SHORT', _sig(side='SHORT'))
    assert 'SHORT' in cap and 'потребують уваги' in cap
    assert 'Trigger' not in cap and 'SL' not in cap and '91234' not in cap
    assert 'score' not in cap.lower()
    assert len([l for l in cap.split('\n') if l.strip()]) == 2


def test_render_gif_when_pillow_available():
    try:
        import PIL  # noqa
        from PIL import Image  # noqa
    except Exception:
        return
    g = vs.render_gif('BTCUSDT', 'LONG', _sig(), '30m')
    assert g is None or g[:6] in (b'GIF89a', b'GIF87a')


def test_no_sbr_score_tag_and_seamless_wave():
    src = open(os.path.join(ROOT, 'detection/vsv_signal.py')).read()
    body = src[src.index('def _frames('):]      # 07.12: кадри малює _frames (GIF і MP4)
    assert 'SCORE 100%' not in body and "f'SBR" not in body
    for u in (0.0, 17.3, 250.0):
        assert abs(vs._wave_y(u, 480.0) - vs._wave_y(u + 480.0, 480.0)) < 1e-9
    assert vs.WAVE_COL['LONG'] != vs.WAVE_COL['SHORT']


def _engine():
    sb = _load('_t_sbr', 'detection/sbr_signals.py')
    e = sb.SbrEngine(db=None, get_watchlist=lambda: [], fetch=lambda *a: None, notify=None)
    sent = []
    e._vsv_send = lambda gif, cap: (sent.append(cap) or (True, ''))
    e._save_settings = lambda: None
    return sb, e, sent


def test_engine_plans_30m_btc_and_universe():
    sb, e, _ = _engine()
    plan = e._extra_plan(e.get_settings())
    assert 'BTCUSDT' in plan.get('30m', [])
    assert 'BTCUSDT' in e._universe()
    e.update_settings({'vsv_on': False})
    assert 'BTCUSDT' not in e._extra_plan(e.get_settings()).get('30m', [])


def test_engine_sends_once_per_bar_and_not_to_journal():
    sb, e, sent = _engine()
    e._on_signals('BTCUSDT', [('30m', _sig())], 1_700_000_100)
    e._on_signals('BTCUSDT', [('30m', _sig())], 1_700_000_200)
    assert len(sent) == 1
    assert e.get_settings()['vsv_last']['ok'] is True
    assert not e._events          # 30m у журнал книги SBR не йде
    e._on_signals('BTCUSDT', [('30m', _sig(99.0))], 1_700_003_000)
    assert len(sent) == 1


def test_vsv_path_never_trades():
    src = open(os.path.join(ROOT, 'detection/vsv_signal.py')).read()
    for bad in ('on_signal', 'manual_open', '_open(', 'place_order'):
        assert bad not in src
    sb = open(os.path.join(ROOT, 'detection/sbr_signals.py')).read()
    tree = ast.parse(sb)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name in ('_vsv_check', '_vsv_deliver', 'vsv_test'):
            body = ast.unparse(n)
            assert 'on_signal' not in body and 'manual_open' not in body and 'live_enable' not in body


def test_ui_toggle_next_to_alarm():
    h = open(os.path.join(ROOT, 'templates/smart_money.html')).read()
    a, v = h.index('id="sbr-alarm-box"'), h.index('id="vsv-sig-box"')
    assert 0 < v - a < 9000 and 'id="vsv-sig-on"' in h
    assert "'vsv_on'" in open(os.path.join(ROOT, 'web/flask_app.py')).read()
    assert 'Pillow' in open(os.path.join(ROOT, 'requirements.txt')).read()


def test_drawings_text_and_label_sanitized():
    t = ud.norm_item({'id': 'a1', 'type': 'text', 't1': 1, 'p1': 2, 'text': ' Привіт\x07 ' + 'x' * 300}, 'BTCUSDT')
    assert t and t['text'].startswith('Привіт') and len(t['text']) == ud.TEXT_MAX and t['t2'] == 1
    assert ud.norm_item({'id': 'a2', 'type': 'text', 't1': 1, 'p1': 2, 'text': '  '}, 'BTCUSDT') is None
    r = ud.norm_item({'id': 'a3', 'type': 'hline', 't1': 1, 'p1': 2, 'label': 'опір\n'}, 'BTCUSDT')
    assert r['label'] == 'опір'
    js = open(os.path.join(ROOT, 'infosite/js/chart-tools.js')).read()
    assert 'type:"text"' in js and 'draw-cap' in js and 'esc(d.text)' in js and 'esc(d.label)' in js
    assert 'data-draw="text"' in open(os.path.join(ROOT, 'infosite/index.html')).read()


def test_gif_without_duplicate_caption_and_colored_compact_0112():
    """01.12 (друга правка): уся інформація в GIF → без підпису під ним;
    кадр менший і не «квадратний»; Trigger / SL — своїми кольорами."""
    sb = open(os.path.join(ROOT, 'detection/sbr_signals.py')).read()
    assert 'notify_category_animation(TG_CATEGORY, gif, cap, gif_caption=False)' in sb
    tg = open(os.path.join(ROOT, 'web/tg_bot.py')).read()
    fn = tg[tg.index('def notify_category_animation('):]
    fn = fn[:fn.index('\ndef ')]
    assert "f = {'chat_id': chat}" in fn and 'if gif_caption and caption' in fn
    assert 'return notify_category(category, caption)' in fn   # фолбек текстом лишився
    w, h = vs.W * vs.OUT_SCALE, vs.H * vs.OUT_SCALE
    assert w / h >= 1.55 and w <= 640
    body = src = open(os.path.join(ROOT, 'detection/vsv_signal.py')).read()
    assert '_quantize_frames(frames)' in src and 'colors=256' in src   # 02.12: спільна палітра
    body = src[src.index('def _frames('):]
    body = body[:body.index('\ndef ')] if '\ndef ' in body else body
    assert "'TRIGGER'" not in body and "'STOP LOSS'" not in body and "sig.get('sl')" not in body
    assert 'ATTN_TEXT' in body and "('▲ LONG' if L else '▼ SHORT')" in body   # напрямок лишився


def test_mp4_sharp_animation_0712():
    """07.12: Telegram перекодовує GIF і розмиває — основний формат MP4 (H.264,
    1280×800, кадри намальовані у ×2), GIF лишається запасним."""
    src = open(os.path.join(ROOT, 'detection/vsv_signal.py')).read()
    assert 'def render_mp4(' in src and "'libx264'" in src and "'yuv420p'" in src
    assert vs.MP4_SCALE >= 2
    sb = open(os.path.join(ROOT, 'detection/sbr_signals.py')).read()
    assert 'vm.render_mp4(S, side, sig, tf)' in sb and 'mp4=mp4' in sb
    tg = open(os.path.join(ROOT, 'web/tg_bot.py')).read()
    fn = tg[tg.index('def notify_category_animation('):]
    fn = fn[:fn.index('\ndef ')]
    assert "('vsv-signal.mp4', mp4, 'video/mp4')" in fn and fn.index('if mp4:') < fn.index('if gif:')
    try:
        from PIL import Image  # noqa
    except Exception:
        return
    if not vs._ffmpeg_bin():
        return
    m = vs.render_mp4('BTCUSDT', 'SHORT', _sig(), '30m')
    assert m and m[4:8] == b'ftyp' and len(m) < 5 * 1024 * 1024


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); n += 1; print('OK', k)
    print(n, 'passed')
