"""14.12: тестова угода ЗАВЖДИ + реальна паралельно (реальна в пріоритеті) ·
лоти: підтягування до мінімуму біржі · ШІ не палить спроби на монеті в угоді ·
кнопка POC у шапці · TRD видно · кольори Decision як у бота · STC без «%»."""
import sys, os, re, subprocess, json
sys.path.insert(0, '.')
import test_manual_open as M   # спільний стаб TM

R = lambda p: open(p, encoding='utf-8').read()


def _tm(test_mode=True, paper_always=True, tradeable=True):
    tm, by = M._make_tm(enabled=True)
    tm._settings['test_mode'] = test_mode
    tm._settings['paper_always'] = paper_always
    if not tradeable:
        from types import SimpleNamespace as _SN
        tm.scanner = _SN(get_tradeable_symbols=lambda: [])
    return tm, by


def test_real_first_then_paper_twin():
    tm, by = _tm()
    r = tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)
    assert r['ok'] and r['mode'] == 'real' and r.get('paper_twin'), r
    assert 'BTCUSDT' in tm._positions and tm._shadow_positions['BTCUSDT'].get('twin_real')
    assert len(by.orders_placed) == 1          # реальна — одним ордером


def test_paper_always_off_keeps_old_behaviour():
    tm, _ = _tm(paper_always=False)
    r = tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)
    assert r['ok'] and r['mode'] == 'real' and not r.get('paper_twin')
    assert 'BTCUSDT' not in tm._shadow_positions


def test_no_real_route_opens_paper_only():
    tm, by = _tm(tradeable=False)
    r = tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)
    assert r['ok'] and r['mode'] == 'test' and not by.orders_placed


def test_real_failure_still_opens_paper():
    tm, by = _tm()
    tm._open_position = lambda *a, **k: {'ok': False, 'reason': 'біржа відмовила'}
    r = tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)
    assert r['ok'] and r['mode'] == 'test' and 'біржа відмовила' in r.get('reason', ''), r


def test_real_close_closes_paper_twin():
    tm, _ = _tm()
    tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)
    tm._close_position('BTCUSDT', 101.0, reason='manual_sl')
    assert 'BTCUSDT' not in tm._positions and 'BTCUSDT' not in tm._shadow_positions
    last = tm._shadow_closed[-1]
    assert last.get('close_reason', last.get('reason')) == 'manual_sl', last


def test_independent_paper_not_closed_by_real():
    tm, _ = _tm(paper_always=False)
    tm._settings['enabled'] = False
    tm.manual_open('BTCUSDT', 'LONG', bypass_gates=True)     # лише paper
    assert not tm._close_paper_twin('BTCUSDT', 100.0, 'x')
    assert 'BTCUSDT' in tm._shadow_positions


def test_lot_fit_min():
    f = M.tm_mod.lot_fit_min
    assert f(5 / 1.31, 1.31, 0.1, 0.1, 5.0) == (3.9, '')      # XRP: 3.8 → 3.9 ($5.11)
    assert f(5 / 0.62, 0.62, 1, 1, 5.0)[0] == 9                # AERO: 8 → 9
    assert f(100 / 40, 40, 0.1, 0.1, 5.0) == (2.5, '')         # великі суми не чіпаємо
    q, why = f(2 / 40, 40, 0.1, 0.1, 5.0)                      # $2 при мінімумі $5
    assert q == 0 and 'мінімум біржі' in why


def test_ai_skips_coin_already_in_trade():
    src = R('detection/ai_signals.py')
    i = src.index('    def _try_signal(')
    body = src[i:src.index('\n    def ', i + 10)]
    assert 'has_open_position' in body and body.index('has_open_position') < body.index('open_n = len(')
    assert "AI_BUSY_WHY = 'по монеті вже відкрита угода'" in src


def test_poc_button_in_chart_head_on_by_default():
    app = R('infosite/js/app.js'); html = R('infosite/index.html')
    assert 'id="iw-poc-ctl"' in html
    assert '<span id="iw-poc-slot"></span>' in app and 'function pocCtlPlace(h)' in app
    assert 'show_poc: false' in app[app.index('var CHART_BOOT'):app.index('var CHART_BOOT') + 300]   # 16.12: POC разовий
    i = app.index('pdBadge(c.pd)'); assert app.index('iw-poc-slot', i) > i


def test_trd_states_visible():
    css = R('static/css/vsv-theme.css')
    assert '.wl-trade-flag.active{' in css and '.wl-trade-flag.inactive{' in css
    assert 'line-through' in css


def test_decision_colors_like_bot_and_stc_label():
    app = R('infosite/js/app.js')
    i = app.index('  function decSideCls(x)')
    fn = app[i:app.index('  function decSeg(', i)]
    js = fn + "console.log(JSON.stringify(['CTR перепроданість (STC 0)','HTF SHORT','Ціна в Premium','Equilibrium','LONG'].map(decSideCls)))"
    out = json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout)
    assert out == [' pos', ' neg', ' neg', ' eq', ' pos'], out
    # 14.12 (друга правка): STC — СЛОВАМИ, а не числом («STC 0» читалось як «нічого»)
    import importlib.util as _u
    sp = _u.spec_from_file_location('pe_w', 'detection/position_evaluator.py')
    pe = _u.module_from_spec(sp); sp.loader.exec_module(pe)
    w = pe.ctr_zone_words
    assert [w(0), w(10), w(20), w(50), w(80), w(90), w(100)] == [
        'максимальна перепроданість', 'сильна перепроданість', 'помірна перепроданість',
        'середина циклу CTR', 'помірна перекупленість', 'сильна перекупленість',
        'максимальна перекупленість']
    assert pe._score_ctr_zone('LONG', {'stc': 0}, 20)[1] == 'CTR максимальна перепроданість: +20'
    dc = R('detection/decision_center.py')
    assert 'STC {' not in dc and 'STC {' not in R('detection/position_evaluator.py')
    assert '_ctr_words(' in dc
    i18 = R('infosite/js/i18n-ui.js')
    for k in ('"CTR максимальна перепроданість"', '"максимальна перекупленість"',
              '"CTR максимальна перепроданість: {}"'):
        assert k in i18, k


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK  ', k)
            except Exception as e:
                fails += 1; import traceback; traceback.print_exc(); print('FAIL', k, e)
    sys.exit(1 if fails else 0)
