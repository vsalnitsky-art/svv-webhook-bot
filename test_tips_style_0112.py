"""01.12: усі підказки інфосайту — в одному стилі з інструментами графіка (.tv-tip)."""
import re
import os
ROOT = os.path.dirname(os.path.abspath(__file__))


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_global_tips_use_tv_tip_style():
    js = _rd('infosite/js/chart-pro.js')
    assert 'function initGlobalTips' in js and 'initGlobalTips();' in js
    i = js.index('function initGlobalTips')
    seg = js[i:i + 4000]
    assert 'buildInfoTip' in seg and 'tip.className = "tv-tip"' in js   # 20.12: той самий вигляд tv-tip
    assert 'closest("[title],[data-vtip],[data-tvtip]")' in seg and 'stripUps(t)' in seg   # будь-який title, зовнішні не дублюють
    assert 'removeAttribute("title")' in seg and 'setAttribute("title"' in seg   # повертається
    assert 'tip.setAttribute("data-i18n-ignore", "")' in js        # рядки не склеюються
    b = js.index('function buildInfoTip'); bs = js[b:b + 1400]
    assert bs.count('textContent') >= 2 and "/^i-[a-z0-9-]+$/" in js   # текст без розмітки, іконка — лише з білого списку
    assert 'data-tvtip' in js                                     # фірмові не дублюються
    for k in ('[data-draw="arc"]', '[data-draw="text"]'):
        assert k in js


def test_css_and_versions():
    css = _rd('infosite/css/style.css')
    assert '.tv-tip--multi{flex-direction:column' in css and '.tv-tip--text{max-width:340px' in css
    idx = _rd('infosite/index.html')
    assert re.search(r'style\.css\?v=\d+', idx)
    ui = _rd('infosite/js/i18n-ui.js')
    assert '"Початок → кінець → вигин"' in ui and '"Подвійний клік по об’єкту — підпис"' in ui


def test_no_flicker_on_rerender_and_no_row_tip():
    js = _rd('infosite/js/chart-pro.js')
    i = js.index('function initGlobalTips')
    seg = js[i:i + 5000]
    assert '"pointermove", onMove' in seg and 'elementFromPoint' in seg and 'isConnected' in seg
    app = _rd('infosite/js/app.js')
    assert 'Подвійний клік — відкрити на графіку на весь екран' not in app    # підказку рядка прибрано
    assert re.search(r'chart-pro\.js\?v=\d+', _rd('infosite/index.html'))


if __name__ == '__main__':
    test_global_tips_use_tv_tip_style(); test_css_and_versions(); test_no_flicker_on_rerender_and_no_row_tip(); print('OK 3')
