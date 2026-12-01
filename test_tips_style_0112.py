"""01.12: усі підказки інфосайту — в одному стилі з інструментами графіка (.tv-tip)."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))


def _rd(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def test_global_tips_use_tv_tip_style():
    js = _rd('infosite/js/chart-pro.js')
    assert 'function initGlobalTips' in js and 'initGlobalTips();' in js
    i = js.index('function initGlobalTips')
    seg = js[i:i + 4000]
    assert '"tv-tip tv-tip--text"' in seg
    assert 'closest("[title],[data-vtip]")' in seg               # будь-який title
    assert 'removeAttribute("title")' in seg and 'setAttribute("title"' in seg   # повертається
    assert 'data-i18n-ignore' in seg                              # рядки не склеюються
    assert 'textContent' in seg and 'innerHTML' not in seg        # текст без розмітки
    assert 'data-tvtip' in js                                     # фірмові не дублюються
    for k in ('[data-draw="arc"]', '[data-draw="text"]'):
        assert k in js


def test_css_and_versions():
    css = _rd('infosite/css/style.css')
    assert '.tv-tip--multi{flex-direction:column' in css and '.tv-tip--text{max-width:340px' in css
    idx = _rd('infosite/index.html')
    assert 'chart-pro.js?v=215' in idx and 'style.css?v=287' in idx
    ui = _rd('infosite/js/i18n-ui.js')
    assert '"Початок → кінець → вигин"' in ui and '"Подвійний клік по об’єкту — підпис"' in ui


if __name__ == '__main__':
    test_global_tips_use_tv_tip_style(); test_css_and_versions(); print('OK 2')
