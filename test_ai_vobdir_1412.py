"""14.12: ⚡ E2 — перший VOB 5m після старту (без утримання пробою) · 📦 напрямок
угоди ШІ = останній VOB 5m на графіку · тіні ↩ реверсу і 📦 VOB-проти-сценарію ·
🖼 лого — лише вибір на сервері бота."""
import os
import test_ai_discharge_2311 as base

A = base.A
ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return f.read()


def _ob(ft, top=101.0, bot=100.0, breaker=False):
    return {'formation_time': ft, 'top': top, 'bottom': bot, 'breaker': breaker,
            'ob_volume': 10, 'ob_high_volume': 7, 'ob_low_volume': 3}


def test_vobf_state_without_holding():
    d1 = {'LONG': {'state': 'pending', 't': 10_000, 'edge': 100}, 'SHORT': {'state': 'none'}}
    # старт = 13_600; немає VOB → чекаємо (утримання не потрібне)
    st = A.discharge_state_vobf(d1, {}, 'LONG', 14_000, 5)
    assert st['state'] == 'pending' and st['t'] == 10_000
    # перший VOB 5m у бік → confirmed одразу, без утримання 1h
    obs = {'all_bullish': [_ob(13_000)]}                 # видимий 14_500
    st = A.discharge_state_vobf(d1, obs, 'LONG', 15_000, 5)
    assert st['state'] == 'confirmed' and st['conf_t'] == 14_500 and st['zone'] == 100.0
    # перший VOB проти → для боку пробою 'false'
    obs2 = {'all_bearish': [_ob(13_000, 105, 104)]}
    assert A.discharge_state_vobf(d1, obs2, 'LONG', 15_000, 5)['state'] == 'false'
    # напрямок за VOB (any_dir): старт LONG, перший VOB SHORT → SHORT підтверджено
    st = A.discharge_state_vobf(d1, obs2, 'SHORT', 15_000, 5, any_dir=True)
    assert st['state'] == 'confirmed' and st['pierce_side'] == 'LONG'
    # без any_dir старт мусить бути в бік
    assert A.discharge_state_vobf(d1, obs2, 'SHORT', 15_000, 5)['state'] == 'none'
    # VOB так і не з'явився за 4 год → згасло
    assert A.discharge_state_vobf(d1, {}, 'LONG', 13_600 + 4 * 3600 + 1, 5)['state'] == 'false'


def test_last_vob_side_and_pick():
    assert A.last_vob_side({'latest_ob': {'type': 'Bull'}}) == 'LONG'
    assert A.last_vob_side({'latest_ob': {'type': 'Bear'}}) == 'SHORT'
    assert A.last_vob_side({'latest_ob': {'type': 'Bull', 'breaker': True}}) is None
    assert A.last_vob_side(None) is None
    sc = {'key': 'E1', 'ready': True, 'last_t': 100}
    el = {'side': 'LONG', 'veto': 'потік проти', 'score': 20, 'scenario': {}}
    es = {'side': 'SHORT', 'veto': '', 'score': 70, 'scenario': sc, 'scenario_text': 'x'}
    nb = A.vob_dir_pick(el, es, es, 'LONG')
    # тригер — сценарій SHORT, напрямок — VOB LONG; вето напрямку не діє
    assert nb['side'] == 'LONG' and nb['veto'] == '' and nb['scenario'] is sc
    assert nb['dir_src'] == 'vob5' and nb['dir_trigger'] == 'SHORT' and A.entry_decide(nb)
    assert A.vob_dir_pick(el, es, es, None) is None


def test_settings_and_migration():
    s = A.ai_settings_norm({})
    assert s['discharge_tf'] == 'vobf' and s['dir_vob5'] is True
    # збережений старий спосіб (без позначки) → разово vobf
    assert A.ai_settings_norm({'discharge_tf': 'v15'})['discharge_tf'] == 'vobf'
    assert A.ai_settings_norm({'discharge_tf': '1h'})['discharge_tf'] == '1h'
    # після позначки вибір поважається
    assert A.ai_settings_norm({'discharge_tf': 'v15', 'dis_vobf_v1': True})['discharge_tf'] == 'v15'
    assert A.ai_settings_norm({'dir_vob5': False})['dir_vob5'] is False
    assert 'vobf' in A.DISCHARGE_TFS
    assert len(set(A.DIS_SHADOW_TFS)) == len(A.DIS_SHADOW_TFS)
    for k in ('rev', 'vdir', 'vscn'):
        assert k in A.DIS_SHADOW_TFS and k in A.DIS_SHADOW_UA


def test_rev_and_vdir_shadows():
    eng = A.AiEngine.__new__(A.AiEngine)
    eng._dis_shadow, eng._dirty = [], False
    eng._rev_shadow('X', {'side': 'LONG', 'bar_t': 7200, 'edge': 100}, 101.0, 11_000)
    eng._rev_shadow('X', {'side': 'LONG', 'bar_t': 7200, 'edge': 100}, 101.0, 11_100)
    assert len(eng._dis_shadow) == 1 and eng._dis_shadow[0]['side'] == 'SHORT'
    assert eng._dis_shadow[0]['tf'] == 'rev' and eng._dis_shadow[0]['edge'] is None
    trig = {'side': 'SHORT', 'scenario': {'key': 'E1', 'last_t': 500}}
    eng._vdir_shadow('X', trig, 'LONG', 100.0, 12_000)
    eng._vdir_shadow('X', trig, 'LONG', 100.0, 12_030)      # той самий момент — не дублюється
    vd = [r for r in eng._dis_shadow if r['tf'] == 'vdir']
    vs = [r for r in eng._dis_shadow if r['tf'] == 'vscn']
    assert len(vd) == 1 and len(vs) == 1 and vd[0]['side'] == 'LONG' and vs[0]['side'] == 'SHORT'
    assert vd[0]['agree'] is False
    for r in eng._dis_shadow:
        r['last'] = 1.0 if r['tf'] == 'vdir' else -1.0
    st = A.vdir_stats(eng._dis_shadow)
    assert st['vdir']['n'] == 1 and st['vdir']['win_pct'] == 100.0
    assert st['vdir_diff']['n'] == 1 and st['rev']['n'] == 1 and st['vscn_diff']['n'] == 1
    # без VOB — лише тінь сценарію
    eng._vdir_shadow('Y', trig, None, 50.0, 12_000)
    assert [r['tf'] for r in eng._dis_shadow if r['S'] == 'Y'] == ['vscn']


def test_engine_wiring_and_ui():
    src = _src('detection/ai_signals.py')
    assert 'vob_dir_pick(el, es, _tb, _vs)' in src and "s.get('dir_vob5', True)" in src
    assert 'self._vdir_shadow(S, _tb, _vs' in src and 'self._rev_shadow(S, st, px, now)' in src
    assert 'self.dis_scen(S, _d1, now)' in src
    html = _src('templates/smart_money.html')
    assert 'id="aip-dir-vob5"' in html and "dir_vob5: !!(g('aip-dir-vob5')" in html
    assert '<option value="vobf"' in html and '_aipRevVdirHTML' in html


def test_logo_choice_only_on_server():
    idx = _src('infosite/index.html')
    ui = _src('infosite/js/ui.js')
    assert 'logo-picker' not in idx and 'logo-style-btn' not in idx
    assert 'logo-option' not in ui and '/api/site/logo' in ui
    fa = _src('web/flask_app.py')
    assert "@app.route('/api/site/logo', methods=['GET', 'POST'])" in fa
    assert "'admin_only'" in fa
    assert "'/api/site/logo'" in _src('web/auth.py')
    js = _src('static/js/vsv-logo.js')
    assert 'serverSave' in js and 'serverLoad' in js


def test_infosite_boot_waits_only_for_candles():
    app = _src('infosite/js/app.js')
    a = app.index('function initialCoinReady()')
    body = app[a:app.index('function waitInitialCoin()')]
    # LOADING більше не чекає шарів, які сервер рахує фоновим потоком
    for k in ('ob_wait', 'vob_wait', 'hl_wait', 'sbr_wait', 'vol_wait'):
        assert k not in body, k
    assert 'BOOT_COIN_MAX' in app
    ip = _src('web/info_portal.py')
    assert "0 if k[0] == 'bars' else 1" in ip and "hot = [k for k in _want if k[0] == 'bars'" in ip


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            n += 1
    print('OK', n)
