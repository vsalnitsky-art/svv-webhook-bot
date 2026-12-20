"""16.12: 30m прибрано · Long/Short на нижній панелі · Test/Real поза об'єктом ·
попередження «проти тренду» над об'єктом · діалоги об'єктів (час, кома, статус,
переклад) · VSV-Trend «Перехід ≥» 3 год (разово)."""
import os, re, subprocess, json
ROOT = os.path.dirname(os.path.abspath(__file__))
def src(p): return open(os.path.join(ROOT, p), encoding='utf-8').read()

def test_no_30m():
    a = src('infosite/js/app.js'); w = src('web/info_portal.py')
    for name in ('CHART_TFS', 'OB_TFS', 'VOB_TFS', 'HL_TFS'):
        m = re.search(r'var %s = \[([^\]]*)\]' % name, a); assert m and '30m' not in m.group(1), name
        m = re.search(r'^%s = \(([^)]*)\)' % name, w, re.M); assert m and '30m' not in m.group(1), name

def test_pos_tools_in_bottom_strip():
    h = src('infosite/index.html')
    i = h.index('class="advanced-strip"'); j = h.index('id="tv-long"')
    assert j > i and h.index('id="tv-clear-pos"') > i

def test_object_buttons_and_warn():
    p = src('infosite/js/chart-pro.js'); a = src('infosite/js/app.js'); c = src('infosite/css/style.css')
    assert 'b === "paper" ? "Test" : "Real"' in p and 'data-posopen' in p   # 20.12: кнопки — на панелі ордера
    assert 'pos-warn' in p and 'opt.warn' in p and 'pos.warn = "ПРОТИ ТРЕНДУ VSV-Trend · TP1 ½"' in a
    assert '⚠ ПРОТИ ТРЕНДУ VSV-Trend · TP1 ½", "#ffb020"' not in a
    assert 'posWarnBlink' in c and '.chart-order-ticket' in c

def test_dialogs_time_and_status():
    t = src('infosite/js/chart-tools.js')
    assert 'type="number" step="0.01" data-pos-coord' not in t
    assert t.count('type="datetime-local"') >= 4
    assert 'v=coordNum(iw,x)' in t and 'v=coordNum(iw,n)' in t
    assert t.count('class="fib-apply-status"') == 3 and 'dlgStatus(POS_UI.el,true)' in t

def test_dialog_texts_translated():
    js = ("global.window=global;require(%r);"
          "process.stdout.write(JSON.stringify(Object.keys(window.VSV_I18N_DICTIONARIES.en)))"
          % os.path.join(ROOT, 'infosite/js/i18n-ui.js'))
    keys = set(json.loads(subprocess.run(['node', '-e', js], capture_output=True, text=True).stdout))
    for k in ('Стиль', 'Координати', 'Межі за часом', 'Застосувати', '✓ Зміни застосовано',
              'Ціль і стоп мають відповідати напрямку позиції.', 'ПРОТИ ТРЕНДУ VSV-Trend · TP1 ½'):
        assert k in keys, k

def test_trend_confirm_3h_once():
    f = src('detection/fuel_filter.py')
    assert 'MMN_CONFIRM_DEFAULT = 10800' in f and "'mmn_bias_confirm_sec': 10800" in f
    assert 'mig = not stored.get(MMN_CONFIRM_MIG_KEY)' in f and 'min(86400' in f
    h = src('templates/smart_money.html')
    assert 'id="ff-mmn-bias-confirm" min="0" max="86400"' in h

if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
