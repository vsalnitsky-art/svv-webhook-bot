"""🔱 07.12: Quasimodo на інфосайті · перемикачі показу сигналів · дорожня карта."""
import ast
import importlib.util
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def _ip():
    spec = importlib.util.spec_from_file_location('ip_qm', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _row(stage='signal', side='SHORT', sig_t=1000.0, **kw):
    r = {'symbol': 'XAGUSDT', 'side': side, 'stage': stage, 'score': 89, 'grade': 'A',
         'qml': 46.31, 'zone': [46.2333, 46.3484], 'head': {'t': 1, 'p': 47.35}, 'atr': 0.31,
         'h1': {'t': 0, 'p': 46.31}, 'l1': {'t': 2, 'p': 45.8}, 'mss': {'t': 3, 'p': 45.7},
         'tp1': 45.61, 'history': [{'stage': stage, 't': sig_t}], 'times': {stage: sig_t}}
    if stage == 'signal':
        r.update({'entry': 46.09, 'sl': 47.3807, 'tgt': 43.5086})
    r.update(kw)
    return r


def test_sig_show_norm_and_apply():
    ip = _ip()
    # 15.12: третє джерело — rdy (VSV READY)
    assert ip.sig_show_norm(None) == {'vsv': True, 'qm': True, 'rdy': True}
    assert ip.sig_show_norm({'qm': False, 'x': 1}) == {'vsv': True, 'qm': False, 'rdy': True}
    out, err = ip.apply_change({'wl': ['BTCUSDT'], 'sel': 'BTCUSDT'}, {'sig_show': {'vsv': False}}, ['BTCUSDT'])
    assert out['sig_show'] == {'vsv': False, 'qm': True, 'rdy': True}


def test_xag_case_from_screenshot_is_worked_out():
    """Скрін 07.12: SHORT XAG, вхід ≈46.09, SL 47.38, TP1 45.61, ціна 45.40 —
    TP1 уже пройдено → це не «біля входу», зі списку інфосайту прибирається."""
    ip = _ip()
    r = _row()
    plan = ip.qm_plan(r)
    assert abs(plan['risk_pct'] - 2.8) < 0.05 and not plan['planned']
    act = ip.qm_actuality('SHORT', plan, 45.40)
    assert act['state'] == 'tp1'
    assert ip.qm_near_rows([r], now=1100, prices={'XAGUSDT': 45.40}) == []
    # ціна біля входу — можна
    ok = ip.qm_actuality('SHORT', plan, 46.15)
    assert ok['state'] == 'ok' and ok['rr_now'] > 0     # 13.12: ціль = TP1 (TP2 немає)
    # ціна за SL — зламано
    assert ip.qm_actuality('SHORT', plan, 47.5)['state'] == 'stop'
    # ціна між входом і TP1, але R:R з поточної ціни < 1 — запізно
    # ціна пішла від входу > 0.5R (TP1 ще не задано) — запізно
    assert ip.qm_actuality('SHORT', dict(plan, tp1=None), 45.30)['state'] == 'late'


def test_planned_levels_for_retest_and_long_mirror():
    ip = _ip()
    p = ip.qm_plan(_row(stage='retest'))
    assert p['planned'] and p['entry'] == 46.31 and p['sl'] > 47.35 and p['tgt'] < p['entry']
    L = _row(stage='mss', side='LONG', qml=100.0, head={'t': 1, 'p': 98.0}, atr=1.0, tp1=104.0)
    p = ip.qm_plan(L)
    assert p['sl'] < 98.0 and p['tgt'] == 100.0 + 2 * (100.0 - p['sl'])
    assert ip.QM_SL_BUF_ATR == 0.1 and ip.QM_TARGET_R == 2.0
    q = _src('detection/quasimodo.py')
    assert 'SL_BUF_ATR = 0.1' in q and 'TARGET_R = 2.0' in q
    assert "'atr': d.get('atr'), 'times': d.get('times')" in q


def test_near_rows_only_near_entry_and_fresh():
    ip = _ip()
    # 14.12: ретест без вердикту VOB 15m / 5m («перевіряємо») — не показуємо
    rows = [_row(stage='potential'), _row(stage='sweep'), _row(stage='mss'),
            _row(stage='retest', v5={'state': 'wait5'}), _row(stage='retest', key='X2'),
            _row(stage='signal', sig_t=0), _row(stage='broken')]
    out = ip.qm_near_rows(rows, now=ip.QM_SIG_FRESH + 10, prices={'XAGUSDT': 46.2})
    # 15.12: MSS без ретесту зони на сайті НЕ показуємо
    assert [r['stage'] for r in out] == ['retest']
    for k in ('h1', 'l1', 'mss', 'plan', 'act', 'price', 'times'):
        assert k in out[0]


def test_routes_and_wiring():
    f = _src('web/info_portal.py')
    assert "@app.route('/api/info/qm')" in f and "_perms().get('sec_signals')" in f
    fa = _src('web/flask_app.py')
    assert "_ip.qm_actuality(" in fa and "_ip.qm_plan(r)" in fa
    sm = _src('templates/smart_money.html')
    assert '_qmActCell(r)' in sm and 'Поточна ціна і чи можна входити ЗАРАЗ' in sm  # 08.12: компактні колонки
    ix = _src('infosite/index.html')
    for k in ('id="qm-card"', 'id="sig-show"', 'data-sig="vsv"', 'data-sig="qm"', 'id="qm-body"'):
        assert k in ix
    a = _src('infosite/js/app.js')
    for k in ('function loadQm', 'function qmRoadmap', 'VT.setOverlay(r.symbol', 'VP.place(m.pos)',
              'saveMine({ sig_show: SIG_SHOW })', 'if (!on && QM.map) qmMapDraw(null)'):
        assert k in a
    ct = _src('infosite/js/chart-tools.js')
    assert 'function setOverlay' in ct and 'o.ov=1' in ct
    # тимчасовий шар не зберігається
    assert 'T.overlay' not in ct.split('function coinItems')[1].split('\n')[0]
    cp = _src('infosite/js/chart-pro.js')
    assert 'place: placePos, removeTag: removeTag' in cp


def test_roadmap_objects_under_node():
    js = _src('infosite/js/app.js')
    body = js.split('function qmRoadmap(r, tfSec) {')[1].split('\n  var QM_TF_SEC')[0]
    code = ('var locHM=function(t){return "HH:MM"};function qmRoadmap(r, tfSec) {' + body +
            '\nvar r=' + json.dumps({'side': 'SHORT', 'h1': {'t': 0, 'p': 46.31}, 'l1': {'t': 3600, 'p': 45.8},
                                     'head': {'t': 7200, 'p': 47.35}, 'mss': {'t': 10800, 'p': 45.7},
                                     'zone': [46.23, 46.35], 'qml': 46.31,
                                     'history': [{'stage': 'retest', 't': 14400}, {'stage': 'signal', 't': 18000}],
                                     'plan': {'entry': 46.09, 'sl': 47.38, 'tgt': 43.5, 'tp1': 45.61}}) +
            ';console.log(JSON.stringify(qmRoadmap(r,3600)));')
    out = json.loads(subprocess.check_output(['node', '-e', code]).decode())
    types = [i['type'] for i in out['items']]
    assert types.count('trend') == 3 and 'rect' in types and 'hline' in types and types.count('text') >= 5
    p = out['pos']
    assert p['type'] == 'short' and p['entry'] == 46.09 and p['stop'] == 47.38 and p['target'] == 45.61   # 13.12: ціль = TP1 (TP2 немає)
    assert p['time'] == 18000 and p['tag'] == 'qm'


def test_translations_exist():
    s = _src('infosite/js/i18n-ui.js')
    for k in ('"Показувати сигнали:"', '"⏳ запізно"', '"QML зона"', '"TP1 — екстремум імпульсу"', '"структура {}H · ретест {}M"'):
        assert k in s


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
