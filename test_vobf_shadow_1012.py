"""⚡ 10.12: тінь «старт розряду → ПЕРШИЙ VOB 5m (будь-якого напрямку) → вхід за
напрямком VOB». Угод не відкриває — лише аналітика."""
import test_ai_discharge_2311 as base

A = base.A


def _ob(ft, top=101.0, bot=100.0, breaker=False):
    return {'formation_time': ft, 'top': top, 'bottom': bot, 'breaker': breaker,
            'ob_volume': 10, 'ob_high_volume': 7, 'ob_low_volume': 3}


def test_discharge_start_any_side_latest():
    d1 = {'LONG': {'state': 'pending', 't': 7200, 'edge': 100},
          'SHORT': {'state': 'confirmed', 't': 3600, 'edge': 90}}
    st = A.discharge_start(d1)
    assert st['side'] == 'LONG' and st['bar_t'] == 7200 and st['t'] == 10_800
    assert A.discharge_start({'LONG': {'state': 'live', 't': 1}, 'SHORT': {'state': 'none'}}) is None


def test_first_vob_after_start_any_direction():
    obs = {'all_bullish': [_ob(10_000)], 'all_bearish': [_ob(11_000, 105, 104), _ob(9_000)]}
    # старт 10_500: бичачий видимий 10_000+5*300=11_500, ведмежий 12_500 → перший — LONG
    v = A.first_vob_after(obs, 10_500, 5)
    assert v['side'] == 'LONG' and v['vis_t'] == 11_500 and v['zone'] == 100.0
    # старт пізніше за видимість бичачого → перший — SHORT, стоп за верхом зони
    v = A.first_vob_after(obs, 11_600, 5)
    assert v['side'] == 'SHORT' and v['zone'] == 105.0
    assert A.first_vob_after(obs, 20_000, 5) is None and A.first_vob_after(None, 0) is None


def test_engine_records_shadow_trade_in_vob_direction():
    eng = A.AiEngine.__new__(A.AiEngine)
    eng._vobf_wait, eng._vobf_stat, eng._dis_shadow, eng._dirty = {}, {'expired': 0, 'seen': {}}, [], False
    eng._vob_params = lambda: dict(A.VOB_DEFAULTS, swing_length=5)
    bars = [{'t': i * 300, 'o': 1, 'h': 1, 'l': 1, 'c': 1} for i in range(40)]
    eng.closed_bars = lambda S, tf, now=None: bars
    obs = {'all_bearish': [_ob(20_000, 110, 109)]}
    orig = A.vob_detect
    A.vob_detect = lambda m5, p=None: obs
    try:
        d1 = {'LONG': {'state': 'pending', 't': 15_000, 'edge': 100}}
        # старт = 18_600 (кінець свічки пробою); блок SHORT видимий 21_500
        eng._vobf_tick('XUSDT', d1, 105.0, 22_000)
        # 14.12: на старті ще й тінь «↩ реверс» (вхід проти пробою)
        vf = [x for x in eng._dis_shadow if x['tf'] == 'vobf']
        rv = [x for x in eng._dis_shadow if x['tf'] == 'rev']
        assert len(vf) == 1 and len(rv) == 1 and rv[0]['side'] == 'SHORT'
        r = vf[0]
        assert r['tf'] == 'vobf' and r['side'] == 'SHORT' and r['pierce_side'] == 'LONG'
        assert r['with_pierce'] is False and r['edge'] is None and r['zone'] == 110
        # той самий старт удруге не записується
        eng._vobf_tick('XUSDT', d1, 105.0, 22_100)
        assert len(eng._dis_shadow) == 2
        st = A.vobf_stats(eng._dis_shadow, 0, 0)
        assert st['all']['n'] == 1 and st['against']['n'] == 1 and st['with']['n'] == 0
    finally:
        A.vob_detect = orig


def test_wait_expires_without_vob_and_old_start_ignored():
    eng = A.AiEngine.__new__(A.AiEngine)
    eng._vobf_wait, eng._vobf_stat, eng._dis_shadow, eng._dirty = {}, {'expired': 0, 'seen': {}}, [], False
    eng._vob_params = lambda: dict(A.VOB_DEFAULTS, swing_length=5)
    eng.closed_bars = lambda S, tf, now=None: []
    T0 = 36_000
    d1 = {'SHORT': {'state': 'confirmed', 't': T0, 'edge': 100}}
    eng._vobf_tick('XUSDT', d1, 99.0, T0 + 3700)
    assert 'XUSDT' in eng._vobf_wait
    eng._vobf_tick('XUSDT', d1, 99.0, T0 + 3600 + A.VOBF_WAIT_SEC + 10)
    assert 'XUSDT' not in eng._vobf_wait and eng._vobf_stat['expired'] == 1
    # старт, побачений через 3 год (рестарт), — не беремо
    eng._vobf_tick('YUSDT', {'LONG': {'state': 'pending', 't': T0, 'edge': 1}}, 1.0, T0 + 3600 + 3 * 3600)
    assert 'YUSDT' not in eng._vobf_wait


def test_ui_has_the_block():
    import os
    src = open(os.path.join(base.ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'function _aipVobfHTML' in src and '_aipVobfHTML((sh || {}).vobf)' in src


if __name__ == '__main__':
    import sys
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK', k)
            except Exception as e:
                fails += 1; import traceback; traceback.print_exc(); print('FAIL', k)
    sys.exit(1 if fails else 0)
