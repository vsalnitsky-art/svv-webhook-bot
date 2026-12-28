"""27.12: сторінка відкривається, коли з сервера прийшли всі банери; на LOADING — без прокрутки."""
from pathlib import Path
import os
R = Path(__file__).resolve().parent / 'infosite'


def test_reveal_waits_for_banners():
    js = (R / 'js' / 'app.js').read_text(encoding='utf-8')
    # 28.12: графік і банери чекаємо ПАРАЛЕЛЬНО, таблиці старт не тримають
    assert 'Promise.all([c0.then(waitInitialCoin), waitBanners()]).then(revealApp);' in js
    assert 'function bannersReady()' in js and 'SPB.fresh && SPB.gotScan && SPB.gotWl' in js
    assert "if (!d.cached) { SPB.fresh = true;" in js          # кеш браузера не рахується
    assert 'BOOT_BANNER_MAX' in js                             # сторінка не зависає назавжди


def test_no_scrollbar_while_loading():
    css = (R / 'css' / 'style.css').read_text(encoding='utf-8')
    assert 'html.vsv-boot,html.vsv-boot body{overflow:hidden!important' in css
    # 27.12 (друга правка): :has() не всі браузери перераховують → прокрутка
    # лишалась заблокованою після старту. Клас знімає сам скрипт.
    assert ':has(body:not(.app-ready))' not in css
    # сторінки БОТА підключають цей самий CSS, а класу app-ready у них немає →
    # будь-яке блокування прокрутки через body:not(.app-ready) вбивало прокрутку бота
    import re as _re
    assert not _re.search(r'body:not\(\.app-ready\)[^{]*\{[^}]*overflow', css)
    base = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', 'base.html'), encoding='utf-8').read()
    assert '/info/css/style.css' in base and 'vsv-boot' not in _re.search(r'<html[^>]*>', base).group(0)
    html = (R / 'index.html').read_text(encoding='utf-8')
    assert 'class="vsv-boot"' in html and '<style>html.vsv-boot,html.vsv-boot body{overflow:hidden}' in html
    assert 'classList.remove("vsv-boot")},30000)' in html          # запобіжник
    js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert 'document.documentElement.classList.remove("vsv-boot")' in js


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
