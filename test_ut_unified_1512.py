"""15.12: «Мій Trade Manager» і «Мої тестові угоди» — ОДНА картка з вкладками.

Вимога: «щоб було разом, без дублювання». Блок PAPER переїжджає (DOM-вузол,
не копія) у вкладку «🧪 Тестовий рахунок»; таблиці Trade Manager більше не
дублюють тестові угоди."""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return f.read()


def _fn(js, name):
    a = js.index('function ' + name + '(')
    b = js.index('\n  }\n', a)
    return js[a:b]


def test_one_card_with_tabs():
    js = _src('infosite/js/app.js')
    tabs = _fn(js, 'utTabs')
    for k in ('"paper"', '"real"', '"set"', '"log"'):
        assert k in tabs, k
    rt = _fn(js, 'renderTrade')
    # PAPER переноситься всередину, а не малюється вдруге
    assert 'ppDock($("#ut-pp-host"))' in rt and 'data-utpanel="paper"' in rt
    # перебудова каркаса спершу забирає PAPER (інакше innerHTML знищив би блок)
    assert rt.index('ppDock(null)') < rt.index('body.innerHTML')
    dock = _fn(js, 'ppDock')
    assert 'appendChild(pc)' in dock and '#pp-anchor' in dock
    html = _src('infosite/index.html')
    assert html.index('id="pp-anchor"') < html.index('id="pp-card"')


def test_no_duplicate_paper_tables():
    js = _src('infosite/js/app.js')
    real = _fn(js, 'utRealHTML')
    # вкладка реального рахунку — лише реальні угоди
    assert 'utPosRows(d.positions, "real")' in real
    assert 'shadow_positions' not in real and 'shadow_closed' not in real
    assert 'function utHTML(' not in js
    # дії ➕ / ✕ для власних тестових угод — у самому блоці PAPER
    op = _fn(js, 'ppRenderOpen')
    assert 'PP.src === "own"' in op and 'data-utclose=' in op and 'data-utbook="paper"' in op
    assert 'id="pp-open-act"' in _src('infosite/index.html')


def test_open_bar_book_is_fixed_by_tab():
    js = _src('infosite/js/app.js')
    assert 'data-utbar="' in _fn(js, 'utOpenBar')
    assert 'bar.getAttribute("data-utbar")' in js
    assert '#ut-book' not in js and '"#ut-sym"' not in js


def test_translations():
    i18n = _src('infosite/js/i18n-ui.js')
    for k in ('🧪 Тестовий рахунок', '🏦 Реальний рахунок', '⚙ Налаштування', '🧾 Журнал',
              '✋ Відкрити угоду', 'Відкриті реальні угоди'):
        assert re.search(re.escape('"' + k + '"'), i18n), k


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            f()
    print('OK')
