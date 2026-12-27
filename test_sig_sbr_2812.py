"""28.12: комірка «Фандінг» як у боті · банер «Ринок» прибрано · чип SBR за SIGNALS BOT."""
import os, re
R = os.path.dirname(os.path.abspath(__file__))
rd = lambda p: open(os.path.join(R, p), encoding='utf-8').read()


def test_sbr_banner_backend():
    ff = rd('detection/fuel_filter.py'); ip = rd('web/info_portal.py')
    assert 'def sbr_banner(self)' in ff and "'_mm_bias_sbr'" in ff
    assert "'sbr': sbr" in ip and 'sbr_banner()' in ip


def test_infosite_sbr_chip_and_no_market():
    js = rd('infosite/js/app.js'); html = rd('infosite/index.html'); demo = rd('infosite/js/demo.js')
    assert 'function sbrChipRender' in js and 'id="sig-sbr"' in js
    assert 'insertAdjacentHTML("afterend"' in js
    assert '".sig-segment, #sig-sbr"' in js           # клік по чипу не згортає блок
    assert 'id="rdy-bias"' not in html
    assert 'esc("Ринок")' not in js or 'if (false) {' in js
    assert 'sbr:{key:"sbr"' in demo


def test_fund_cell_like_bot():
    js = rd('infosite/js/app.js'); css = rd('infosite/css/style.css')
    assert 'fnd-fund-mx' in js
    assert '#fnd-tbl .fnd-fund-bar{height:6px' in css
    assert 'linear-gradient(90deg,#fde68a 0%,#fbbf24 35%,#f97316 65%,#ef4444 100%)' in css


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('OK')
