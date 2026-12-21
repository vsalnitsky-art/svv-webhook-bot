"""14.12: чистий графік 1H на старті інфосайту · повтор замість «не вдалося завантажити
графік» · лічильники «Показувати сигнали» · QM «перевіряємо VOB» замість «сетап актуальний»."""
import os, re, sys, importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
CT = open(os.path.join(ROOT, 'infosite/js/chart-tools.js'), encoding='utf-8').read()
HTML = open(os.path.join(ROOT, 'infosite/index.html'), encoding='utf-8').read()


def _ip():
    spec = importlib.util.spec_from_file_location('info_portal_t1412', os.path.join(ROOT, 'web/info_portal.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_clean_boot_defaults():
    assert 'ob_tf: "off", vob_tf: "off", hl_tf: "off"' in APP
    assert 'show_imb: false' in APP
    assert 'show_poc: false, show_struct: true, cleanBoot: true' in APP   # 16.12: POC разовий, деф. вимк.
    assert 'if (IW.cleanBoot)' in APP
    assert 'T.ind.ema20=false;T.ind.ema50=false;T.ind.ema200=false;' in CT
    assert 'id="iw-poc-on"' in HTML
    assert 'data-layer="show_struct"' in APP
    assert 'if (!IW.show_struct) st.lines = []' in APP
    assert '!IW.show_poc) return;' in APP


def test_server_defaults_clean():
    ip = _ip()
    u = ip.user_info({}, [])
    assert u['tf'] == '1h' and u['ob_tf'] == 'off' and u['vob_tf'] == 'off' and u['hl_tf'] == 'off'
    assert u['show_imb'] is False and u['show_shl'] is False and u['show_sbr'] is False


def test_no_dead_end_error():
    assert 'setNote("не вдалося завантажити графік")' not in APP
    assert 'coinRetry(sym, req)' in APP and 'function coinWaitText' in APP
    assert 'chart-loading-sub' in APP


def test_signal_counters():
    assert 'function sigCountPaint' in APP and 'sig-cnt' in APP
    i = APP.index('function loadQm'); body = APP[i:i + 900]
    assert 'sigCountPaint()' in body and 'if (!showQm) return d;' in body


def test_qm_decision_check_state():
    ip = _ip()
    d = ip.qm_decision({'stage': 'retest'})
    assert d and d['state'] == 'check'
    assert ip.qm_decision({'stage': 'signal', 'v5': {'state': 'wait5'}})['state'] == 'trigger'
    assert ip.qm_decision({'stage': 'mss'})['state'] == 'retest'
    assert 'check: ["i-clock-plain"' in APP


def test_boot_buttons_and_top_row_1412():
    # 21.12: старт — 1H · OB 1H · FVG; VOB / HH-HL / POC вимкнені, CHoCH/BOS і High/Low — увімкнені
    i = APP.index('var CHART_BOOT'); boot = APP[i:i + 300]
    assert 'tf: "1h", ob_tf: "1h"' in boot and 'show_imb: true' in boot
    assert 'vob_tf: "off"' in boot and 'hl_tf: "off"' in boot
    assert 'show_struct: true' in boot and 'show_shl: true' in boot and 'show_poc: false' in boot
    # збережений на сервері вибір не «вмикає» кнопки після старту
    assert 'else if (IW.chartOwn)' in APP and 'chartKeysNow()' in APP
    # верхній ряд — поруч із Long / Short
    # 16.12: Long / Short переїхали на нижню панель (advanced-strip)
    assert HTML.index('id="iw-layers-top"') < HTML.index('id="iw-fs"') < HTML.index('id="tv-short"')
    j = APP.index('var top = $("#iw-layers-top")'); top = APP[j:j + 600]
    for k in ('show_struct', 'hlCtl()', 'shlCtl()', 'qmBtn()'):
        assert k in top, k
    assert '#iw-layers-top [data-layer]' in APP
    assert 'data-layer="show_poc"' in HTML
    # 16.12: кнопка QM — стани сетап / угода / історія / немає (крапку замінив бейдж ▲/▼)
    assert 'function qmSetupOf' in APP and 'qm-b-st' in APP


def test_qm_unchecked_rows_hidden_1412():
    ip = _ip()
    src = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    i = src.index('def qm_near_rows'); body = src[i:i + 4000]
    assert "dec['state'] in ('notrade', 'check')" in body


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try: f(); print('ok', k)
            except Exception as e: fails += 1; print('FAIL', k, repr(e))
    sys.exit(1 if fails else 0)
