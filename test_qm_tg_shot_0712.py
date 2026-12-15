"""🔱 07.12: QM на сайті — лише «можна входити»; 🔔 QM → Telegram; 📸 повний знімок графіка."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location('ip_qm_tg', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'info_portal.py'))
ip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ip)


def _src(p):
    return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), p), encoding='utf-8').read()


def _row(stage, price_side='SHORT', **kw):
    r = {'symbol': 'STRKUSDT', 'key': 'SHORT|100', 'side': price_side, 'stage': stage, 'qml': 0.07046,
         'head': {'t': 1, 'p': 0.0730}, 'atr': 0.001, 'tp1': 0.04861, 'score': 79, 'grade': 'B',
         'history': [{'stage': stage, 't': 1000}]}
    r.update(kw)
    return r


def test_late_and_past_tp1_are_hidden():
    # кейс зі скріна: STRK SHORT, план 0.07046, ціна 0.05106 — пішла далеко від входу → не показуємо
    # (13.12: TP-2 немає, ціль = TP1 0.04861, ціна до неї ще не дійшла → «запізно»)
    assert ip.qm_actuality('SHORT', ip.qm_plan(_row('mss')), 0.05106)['state'] == 'late'
    assert ip.qm_actuality('SHORT', ip.qm_plan(_row('mss', tp1=0.069)), 0.0685)['state'] == 'tp1'
    rows = ip.qm_near_rows([_row('mss')], 2000, prices={'STRKUSDT': 0.05106})
    assert rows == []
    # ціна пішла від входу, але ще до TP1 → запізно → теж не показуємо
    r = _row('retest', tp1=0.060, v5={'state': 'wait5'})
    assert ip.qm_actuality('SHORT', ip.qm_plan(r), 0.0660)['state'] == 'late'
    assert ip.qm_near_rows([r], 2000, prices={'STRKUSDT': 0.0660}) == []
    # біля QML → можна входити
    out = ip.qm_near_rows([r], 2000, prices={'STRKUSDT': 0.0703})
    assert len(out) == 1 and out[0]['act']['state'] == 'ok' and out[0]['key'] == 'SHORT|100'


def test_tg_baseline_dedup_and_phases():
    r = dict(_row('retest'), plan={'entry': 0.07, 'sl': 0.073, 'tgt': 0.064}, act={'state': 'ok', 'rr_now': 1.8}, price=0.0703)
    new, st = ip.qm_tg_new([r], {}, 100)
    assert new == [] and st['init']                     # перший прохід — тиха база
    new, st = ip.qm_tg_new([r], st, 200)
    assert new == []                                    # той самий патерн і фаза — не повторюємо
    sig = dict(r, stage='signal')
    new, st = ip.qm_tg_new([sig], st, 300)
    assert len(new) == 1                                # нова фаза — сигнал входу
    other = dict(r, key='SHORT|200')
    new, st = ip.qm_tg_new([other], st, 400)
    assert new == []                                    # 09.12: «біля зони QML» у TG не шлемо
    new, st = ip.qm_tg_new([dict(other, stage='signal')], st, 500)
    assert len(new) == 1
    txt = ip.qm_tg_text(sig)
    assert 'СИГНАЛ ВХОДУ' in txt and '#STRKUSDT' in txt and 'SL' in txt and 'TP2' not in txt
    assert 'біля зони QML' in ip.qm_tg_text(r)


def test_tg_tick_sends_personally():
    m = ip
    m._qm_tg['st'] = {'init': True, 'sent': {}}
    m._qsubs['at'], m._qsubs['data'] = 1e18, ['111']
    sent = []
    r = dict(_row('signal'), plan={'entry': 0.07, 'sl': 0.073, 'tgt': 0.064}, act={'state': 'ok'}, price=0.07)
    m._vsv_db = lambda: None
    done = m.qm_tg_tick(now=1e9, send=lambda c, t: sent.append((c, t)) or True, rows=[r])
    assert done == ['STRKUSDT'] and sent and sent[0][0] == '111'
    m._qsubs['at'] = 0.0


def test_pref_and_wiring():
    cur = {'wl': ['BTCUSDT'], 'sel': 'BTCUSDT'}
    out, err = ip.apply_change(cur, {'qm_tg': True}, ['BTCUSDT'])
    assert out['qm_tg'] is True and not err
    assert ip.user_info({'info': {}}, ['BTCUSDT'])['qm_tg'] is False
    a = _src('web/auth.py')
    assert 'def info_qm_tg_subscribers' in a and "get('qm_tg')" in a
    p = _src('web/info_portal.py')
    assert "('qm_tg', 'sec_signals')" in p and 'qm_tg_tick()' in p
    h = _src('infosite/index.html')
    assert 'id="qm-tg-btn"' in h
    js = _src('infosite/js/app.js')
    assert 'saveMine({ qm_tg: IW.qm_tg })' in js and 'qmTgPaint' in js


def test_screenshot_captures_everything():
    s = _src('infosite/js/chart-pro.js')
    assert 'foreignObject' in s and 'shotClone' in s and 'toDataURL' in s
    assert 'getElementById("iw-box")' in s and 'shotFallback' in s
    assert '"Сповіщення в Telegram: QM готовий до входу"' in _src('infosite/js/i18n-ui.js')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
