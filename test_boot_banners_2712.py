"""27.12: сторінка відкривається, коли з сервера прийшли всі банери; на LOADING — без прокрутки."""
from pathlib import Path
R = Path(__file__).resolve().parent / 'infosite'


def test_reveal_waits_for_banners():
    js = (R / 'js' / 'app.js').read_text(encoding='utf-8')
    assert '.then(waitInitialCoin)\n        .then(waitBanners)\n        .then(revealApp);' in js
    assert 'function bannersReady()' in js and 'SPB.fresh && SPB.gotScan && SPB.gotWl' in js
    assert "if (!d.cached) { SPB.fresh = true;" in js          # кеш браузера не рахується
    assert 'BOOT_BANNER_MAX' in js                             # сторінка не зависає назавжди


def test_no_scrollbar_while_loading():
    css = (R / 'css' / 'style.css').read_text(encoding='utf-8')
    assert 'html:has(body:not(.app-ready)),body:not(.app-ready){overflow:hidden!important' in css
    html = (R / 'index.html').read_text(encoding='utf-8')
    assert '<style>body:not(.app-ready){overflow:hidden}' in html   # ще до завантаження CSS


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
