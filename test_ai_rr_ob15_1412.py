"""14.12: ШІ — контроль R:R окремим тумблером (деф. ВИМК) · стоп за OB 15m → 5m ·
стеля стопу 2% · VOB 5m: останній блок у бік угоди → вхід одразу, проти → чекаємо
новий (30 хв) · інфосайт: вердикт Decision фразами (повний текст + переклад).

Запуск: python3 test_ai_rr_ob15_1412.py
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import test_ai_brain as TB          # noqa: E402  (ai_brain + стаби рушія)
B = TB.B
A = TB.L.A if hasattr(TB.L, 'A') else None
if A is None:
    import test_ai_struct_sl_0712 as _S   # noqa: E402
    A = _S.A


def _src(rel):
    return open(os.path.join(ROOT, rel), encoding='utf-8').read()


def test_rr_gate_separate_default_off():
    s = A.ai_settings_norm({})
    assert s['rr_gate'] is False
    assert A.ai_settings_norm({'rr_gate': True})['rr_gate'] is True
    # ціль Пружини близько: R < мін. При вимкненому контролі вхід НЕ блокується,
    # R лише рахується (пункт «room» не обовʼязковий)
    rec = {'tgt_long': 100.8}
    off = B.entry_check('LONG', TB._er(), TB.L.pro_ok(), rec, rr_gate=False)
    room = TB._k(off, 'room')
    assert off['ok'] and room['hard'] is False and room['ok'] is False and 'лише рахується' in room['note']
    on = B.entry_check('LONG', TB._er(), TB.L.pro_ok(), rec, rr_gate=True)
    assert not on['ok'] and TB._k(on, 'room')['hard'] is True
    # друга перевірка (після стопа) у _try_signal — теж за тумблером
    src = _src('detection/ai_signals.py')
    i = src.index('def _try_signal(')
    body = src[i:src.index('\n    def ', i + 10)]
    assert "if s.get('rr_gate') and plan0.get('net_rr')" in body
    assert body.count("rr_gate=bool(s.get('rr_gate'))") == 1
    assert "rr_gate=bool(self.ai_settings().get('rr_gate'))" in src


def test_stop_cap_2_with_one_time_migration():
    assert A.ai_settings_norm({})['sl_max_pct'] == 2.0
    assert A.ai_settings_norm({'sl_max_pct': 4.0})['sl_max_pct'] == 2.0            # старий дефолт
    assert A.ai_settings_norm({'sl_max_pct': 3.0})['sl_max_pct'] == 3.0            # свій вибір
    assert A.ai_settings_norm({'sl_max_pct': 4.0, 'sl_cap_v2': True})['sl_max_pct'] == 4.0
    p = A.ai_stop_for('LONG', 100.0, {}, 95.0, 'OB 15m', dict(A.ai_settings_norm({}), sl_source='ob'))
    assert abs(p['stop'] - 98.0) < 1e-9 and 'стелі 2.0%' in p['stop_label']


def test_ob_stop_level_and_15m_chain():
    z = {'internal': [
        {'bias': 'BULLISH', 'bar_high': 99.5, 'bar_low': 99.0, 'bar_time': 2000},
        {'bias': 'BULLISH', 'bar_high': 101.5, 'bar_low': 101.0, 'bar_time': 3000},   # над ціною
        {'bias': 'BEARISH', 'bar_high': 102.0, 'bar_low': 101.6, 'bar_time': 2500}],
        'swing': []}
    lv, o = A.ob_stop_level(z, 'LONG', 100.0, 0.001)
    assert abs(lv - 99.0 * 0.999) < 1e-9 and o['bar_time'] == 2000
    lv, o = A.ob_stop_level(z, 'SHORT', 100.0, 0.0)
    assert lv == 102.0 and o['bias'] == 'BEARISH'
    assert A.ob_stop_level({'internal': [], 'swing': []}, 'LONG', 100.0) is None
    assert A.AI_OB_STOP_TFS == ('15m', '5m')
    src = _src('detection/ai_signals.py')
    i = src.index('    def _ai_ob_stop(')
    body = src[i:src.index('\n    def ', i + 10)]
    assert '_q4_pick_sl' not in body and 'detect_order_blocks' in body and 'ob_stop_level' in body
    # VOB 15m-зона більше не стоп за замовчуванням — OB першим
    ds = {'tf': 'v15', 'vob15': {'side': 'LONG', 'top': 99.5, 'bottom': 99.0}}
    r = A.struct_stop('LONG', 100.0, ds, ob_stop=98.0, ob_label='OB 15m')
    assert r['src'] == 'ob' and r['label'].startswith('OB 15m')


def test_vob5_last_block_in_direction_enters_now():
    g = A.vob5_gate
    ob = lambda typ, ft, br=False: {'latest_ob': {'type': typ, 'formation_time': ft,  # noqa: E731
                                                  'top': 10.2, 'bottom': 10.0, 'breaker': br}}
    assert g('SHORT', ob('Bear', 100), 9000, 9100, 8)['state'] == 'ok'
    assert g('SHORT', ob('Bull', 100), 9000, 9100, 8)['state'] == 'wait'
    r = g('SHORT', ob('Bull', 100), 9000, 9000 + 1801, 8)
    assert r['state'] == 'expired'                        # 30 хв за замовчуванням
    assert A.ai_settings_norm({})['vob5_wait_min'] == 30


def test_ui_controls():
    h = _src('templates/smart_money.html')
    assert 'id="aip-rr-gate"' in h and "rr_gate: !!(g('aip-rr-gate') || {}).checked" in h
    assert "ck('aip-rr-gate', !!a.rr_gate)" in h
    assert '<option value="ob">OB 15m → 5m</option>' in h
    assert "sl_max_pct: n('aip-sl-max', 2)" in h and "|| 30," in h


def test_infosite_decision_phrases_and_translation():
    app = _src('infosite/js/app.js')
    i = app.index('  function decParts(raw)')
    fn = app[i:app.index('  function decHead(', i)]
    js = fn + """
var raw = 'HTF SHORT + Прогноз 4H SHORT 75% → підтверджують SHORT (попри CTR перепроданість (0%)) — ⚠ обмежено: вхід у зону розвороту CTR (перепроданість 0%)';
console.log(JSON.stringify([decParts(raw), decParts('Змішані сигнали: HTF LONG, Прогноз SHORT 60% — чіткої переваги немає')]));
"""
    out = subprocess.run(['node', '-e', js], capture_output=True, text=True, timeout=30)
    a, m = json.loads(out.stdout)
    assert a['pros'] == ['HTF SHORT', 'Прогноз 4H SHORT 75%'] and a['side'] == 'SHORT'
    assert a['why'] == 'CTR перепроданість (0%)' and a['lim'] == 'перепроданість 0%', a
    assert m['mixed'] == ['HTF LONG', 'Прогноз SHORT 60%'], m
    # переклад: кожна фраза окремим вузлом → є ключі словника / шаблонів
    i18 = _src('infosite/js/i18n-ui.js')
    for k in ('"Показувати сигнали"', '"Джерело сигналів"', '"обмежено: вхід у зону розвороту CTR"',
              '"Прогноз {}H SHORT {}%"', '"CTR перепроданість ({}%)"', '"перепроданість {}%"'):
        assert k in i18, k
    css = _src('infosite/css/style.css')
    j = css.index('14.12: вердикт Decision')
    assert 'overflow:visible' in css[j:] and 'white-space:normal' in css[j:]


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('✓', k)
            except Exception as e:
                fails += 1; print('✗', k, repr(e))
    print('FAIL', fails) if fails else print('OK')
    sys.exit(1 if fails else 0)
