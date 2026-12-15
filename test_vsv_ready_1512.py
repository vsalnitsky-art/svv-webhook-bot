"""15.12: VSV READY у «Показувати сигнали» — монети банера готовності, що готуються до руху."""
import importlib.util, os, re, subprocess, json
ROOT = os.path.dirname(os.path.abspath(__file__))


_IP = None


def _ip():
    global _IP
    if _IP is None:
        import sys, types
        sys.path.insert(0, ROOT)
        pkg = types.ModuleType('detection'); pkg.__path__ = [os.path.join(ROOT, 'detection')]
        sys.modules.setdefault('detection', pkg)
        spec = importlib.util.spec_from_file_location('info_portal_rdy', os.path.join(ROOT, 'web', 'info_portal.py'))
        _IP = importlib.util.module_from_spec(spec); spec.loader.exec_module(_IP)
    return _IP


def test_rows_only_with_direction_and_sorted():
    ip = _ip()
    rows = [
        {'symbol': 'AAA', 'mm': None, 'rdy_score': 60},
        {'symbol': 'BBB', 'mm': 'LONG', 'rdy_score': 50, 'rdy_grade': 'СЕРЕДНІЙ', 'strength': 20, 'rdy_l': 50, 'rdy_s': 30,
         'f1': {'side': 1}, 'f4': {'side': -1}},
        {'symbol': 'CCC', 'mm': 'SHORT', 'rdy_score': 72, 'rdy_grade': 'ВІДМІННИЙ', 'strength': 40, 'rdy_hot': True},
        {'symbol': 'DDD', 'mm': 'SHORT', 'rdy_score': 58, 'rdy_grade': 'ХОРОШИЙ', 'strength': 25},
        {'symbol': 'EEE', 'mm': 'LONG', 'rdy_score': None},
    ]
    out = ip.rdy_sig_rows(rows)
    assert [r['symbol'] for r in out] == ['CCC', 'DDD', 'BBB']
    assert out[0]['hot'] and out[0]['cls'] == 'A' and out[1]['cls'] == 'B' and out[2]['cls'] == 'C'
    assert out[2]['f1'] == 'LONG' and out[2]['f4'] == 'SHORT'
    assert ip._fc_side({'side': 0}) == 'FLAT' and ip._fc_side(None) is None


def test_sig_kinds_and_route():
    ip = _ip()
    assert 'rdy' in ip.SIG_KINDS and ip.sig_show_norm({})['rdy'] is True
    src = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    i = src.index("@app.route('/api/info/rdy')")
    assert "_perms().get('sec_signals')" in src[i:i + 500]


def test_page_has_chip_card_and_translations():
    html = open(os.path.join(ROOT, 'infosite/index.html'), encoding='utf-8').read()
    assert 'data-sig="rdy"' in html and 'id="rdy-card"' in html and 'VSV READY' in html
    assert 'VSV-Готовність' not in html     # своя назва кнопки (вимога 15.12)
    js = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
    assert 'var SIG_KINDS = ["rdy", "qm", "vsv"]' in js and 'api("/api/info/rdy")' in js
    i18n = open(os.path.join(ROOT, 'infosite/js/i18n-ui.js'), encoding='utf-8').read()
    tail = i18n[i18n.index('15.12: VSV READY'):]
    for k in ('VSV READY — сетапи, що готуються до руху', 'Сетап готовий — чекаємо тригер', 'перевага +{} п.п.'):
        for lang in ('"en"', '"ru"', '"pl"', '"de"', '"es"'):
            assert lang in tail
        assert k in tail


def test_sig_pick_js():
    js = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
    a = js.index('function sigPick('); b = js.index('\n  }', a) + 4
    code = js[a:b] + '\nconsole.log(JSON.stringify([sigPick({rdy:true,vsv:false,qm:false}),sigPick({qm:true,vsv:false}),sigPick({}),sigPick({vsv:true,qm:true,rdy:true})]));'
    r = subprocess.run(['node', '-e', code], capture_output=True, text=True)
    assert json.loads(r.stdout) == ['rdy', 'qm', 'vsv', 'vsv']




def test_ready_banner_only_order_names_qm_retest_1512():
    """15.12 (друга правка): READY — лише монети за банером, без вкладок і «Стану сетапу»;
    порядок кнопок READY · Quasimodo · SIGNALS BOT; QM на сайті лише після ретесту;
    «⚖ збір даних» → «накопичення» з перекладом."""
    import json, re, subprocess
    js = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    html = open(os.path.join(ROOT, 'infosite', 'index.html'), encoding='utf-8').read()
    assert 'id="rdy-tabs"' not in html and 'Стан сетапу' not in html and 'rdyState' not in js
    i, q, v = (html.index('data-sig="%s"' % k) for k in ('rdy', 'qm', 'vsv'))
    assert i < q < v and '<span>READY</span>' in html and '<span>SIGNALS BOT</span>' in html
    a = js.index('function rdyBanner'); b = js.index('\n  }', a) + 4
    code = js[a:b] + ('\nconsole.log(JSON.stringify([rdyBanner([{side:"LONG"},{side:"SHORT"}],{dir:"SHORT"}).length,'
                      'rdyBanner([{side:"LONG"}],{dir:"FLAT"}).length, rdyBanner([{side:"LONG"}],null).length]));')
    r = subprocess.run(['node', '-e', code], capture_output=True, text=True, timeout=30)
    assert json.loads(r.stdout) == [1, 0, 0]
    ip = _ip()
    assert ip.QM_NEAR_STAGES == ('retest', 'signal')
    assert '"НАКОПИЧЕННЯ"' in js and 'ЗБІР ДАНИХ' not in js
    sm = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert "'НАКОПИЧЕННЯ'" in sm
    ui = open(os.path.join(ROOT, 'infosite', 'js', 'i18n-ui.js'), encoding='utf-8').read()
    blk = ui[ui.index('15.12: READY за банером'):]
    for k in ('НАКОПИЧЕННЯ', 'MSS · чекаємо ретест', 'ретест QML', 'Банер ринку без напрямку'):
        assert blk.count(k) >= 5, k


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); n += 1
    print(f'OK {n}')
