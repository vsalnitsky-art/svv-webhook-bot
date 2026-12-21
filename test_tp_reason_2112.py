"""21.12: зрозуміла причина відмови TP / SL (з перекладом), стартовий рівень TP від
поточної ціни, без вкладки «Стоп», E2 лише в бік пробою (кейс FILUSDT)."""
import json, os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(R, 'infosite/js/app.js'), encoding='utf-8').read()
TPJ = open(os.path.join(R, 'infosite/js/trade-panel.js'), encoding='utf-8').read()


def _fn(src, name):
    i = src.index('  var LVL_REASON_UA')
    j = src.index('  window.vsvHumanReason')
    return src[i:j]


def test_human_reason_and_translation():
    js = ("var fmtPrice=function(v){return '$'+Number(v).toLocaleString('en-US');};" + _fn(APP, '') +
          "var r=humanReason('Invalid SL/TP for SHORT BTCUSDT: TP $45463.97 must be BELOW current price $45407.6 for SHORT (take fires when price drops)');"
          "console.log(r);")
    out = subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout.strip()
    assert out.startswith('Тейк-профіт 45463.97 не прийнято: для SHORT'), out
    assert '45407.6' in out and 'НИЖЧЕ' in out
    # переклад: шаблон знаходиться для кожної мови
    ui = open(os.path.join(R, 'infosite/js/i18n-ui.js'), encoding='utf-8').read()
    key = re.sub(r'\d+(?:[.,]\d+)?', '{}', out)
    for l in ('en', 'ru', 'pl', 'de', 'es'):
        assert json.dumps(key, ensure_ascii=False)[1:-1] in ui, l


def test_error_toast_stays_longer():
    i = APP.index('function recToast'); seg = APP[i:i + 800]
    assert 'err ? 12000' in seg
    assert 'humanReason((d && (d.reason || d.error))' in APP
    assert 'vsvHumanReason' in TPJ


def test_default_level_uses_current_price_and_no_stop_tab():
    assert 'Math.max(p.entry, cur)' in TPJ and 'Math.min(p.entry, cur)' in TPJ
    assert 'kindTab("stop"' not in TPJ


def test_e2_only_in_breakout_direction():
    src = open(os.path.join(R, 'detection/ai_signals.py'), encoding='utf-8').read()
    i = src.index('def dis_scen'); seg = src[i:i + 1600]
    assert 'any_dir=False' in seg and 'any_dir=anyd' not in seg
    assert "_tk == 'E2' and _vs != _tb.get('side')" in src
    import detection.ai_signals as a
    d1 = {'SHORT': {'state': 'confirmed', 't': 1000, 'edge': 1.0},
          'LONG': {'state': 'none'}}
    obs = {'bullish_obs': [{'formation_time': 1000 + 3600, 'top': 2, 'bottom': 1, 'breaker': False,
                            'ob_high_volume': 1, 'ob_low_volume': 1}], 'bearish_obs': []}
    st = a.discharge_state_vobf(d1, obs, 'LONG', 1000 + 3600 * 2, 5, any_dir=False)
    assert st['state'] != 'confirmed', st


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
