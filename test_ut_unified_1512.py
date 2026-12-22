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
    for k in ('"paper"', '"real"', '"set"'):
        assert k in tabs, k
    # 15.12 (друга правка): журнал — не вкладка, а блок після закритих угод
    assert '"log"' not in tabs
    rt = _fn(js, 'renderTrade')
    # PAPER переноситься всередину, а не малюється вдруге
    # 22.12: перенос робить ppDockActive (тестова книга → #ut-pp-host, реальна → #ut-pp-real-host)
    assert 'ppDockActive()' in rt and 'data-utpanel="paper"' in rt
    act = _fn(js, 'ppDockActive')
    assert '$("#ut-pp-host")' in act and '$("#ut-pp-real-host")' in act
    # перебудова каркаса спершу забирає PAPER (інакше innerHTML знищив би блок)
    assert rt.index('ppDock(null)') < rt.index('body.innerHTML')
    dock = _fn(js, 'ppDock')
    assert 'appendChild(pc)' in dock and '#pp-anchor' in dock
    html = _src('infosite/index.html')
    assert html.index('id="pp-anchor"') < html.index('id="pp-card"')


def test_no_duplicate_paper_tables():
    js = _src('infosite/js/app.js')
    real = _fn(js, 'utRealHTML')
    # 22.12: шапка реального рахунку — без власних таблиць (таблиці дає той самий
    # блок P&L, що й тестовий рахунок, з даними реальної книги)
    assert 'utPosRows(' not in real and '<table' not in real
    assert 'shadow_positions' not in real and 'shadow_closed' not in real
    assert 'function utHTML(' not in js
    # дії ➕ / ✕ — у самому блоці P&L, книга з активної вкладки
    op = _fn(js, 'ppRenderOpen')
    assert 'PP.src === "own"' in op and 'data-utclose=' in op and 'data-utbook="\' + bk + \'"' in op
    assert 'id="pp-open-act"' in _src('infosite/index.html')


def test_open_bar_book_is_fixed_by_tab():
    js = _src('infosite/js/app.js')
    assert 'data-utbar="' in _fn(js, 'utOpenBar')
    assert 'bar.getAttribute("data-utbar")' in js
    assert '#ut-book' not in js and '"#ut-sym"' not in js


def test_translations():
    i18n = _src('infosite/js/i18n-ui.js')
    for k in ('🧪 Тестовий рахунок', '🏦 Реальний рахунок', '⚙ Налаштування',
              '✋ Відкрити угоду', 'Відкриті реальні угоди'):
        assert re.search(re.escape('"' + k + '"'), i18n), k




def test_open_bar_beside_period_and_log_after_closed_1512():
    """15.12: ✋ «Відкрити угоду» — у шапці PAPER одразу за «Період» (місце
    тримається на «Бот» → шапка не стрибає); журнал — після закритих угод."""
    html = _src('infosite/index.html')
    assert html.index('id="pp-period"') < html.index('id="pp-open-slot"') < html.index('id="pp-kpis"')
    assert html.index('id="pp-closed-body"') < html.index('id="pp-log-slot"') < html.index('</section>', html.index('id="pp-closed-body"'))
    js = _src('infosite/js/app.js')
    dock = _fn(js, 'ppDock')
    # 22.12: бар відкриття — книги тієї вкладки, де стоїть блок (тестова / реальна)
    assert '#pp-open-slot' in dock and 'utOpenBar(host.id === "ut-pp-real-host" ? "real" : "paper")' in dock
    ex = _fn(js, 'utPaperExtrasPaint')
    assert 'visibility' in ex and '#pp-log-slot' in ex and 'utLogBlock' in ex
    # журнал — після закритих угод (той самий #pp-log-slot і для реальної книги)
    html = _src('infosite/index.html')
    assert html.index('id="pp-closed-body"') < html.index('id="pp-log-slot"')


def test_user_paper_price_without_keys_1512():
    """15.12: «Could not fetch current price» — тестовий рахунок без ключів
    бере публічну ціну бота (ключі користувача / бота не змішуються)."""
    src = _src('detection/user_tm.py')
    a = src.index('def _get_current_price'); b = src.index('def _paper_lot')
    body = src[a:b]
    assert 'super()._get_current_price' in body and '_bot_tm()' in body
    import detection.user_tm as ut

    class _Bot:
        def _get_current_price(self, s, cache_only=False):
            return 100.0 if s == 'BTCUSDT' else None

        def _paper_lot(self, s):
            return 0.001, 0.001
    t = ut.UserTradeManager.__new__(ut.UserTradeManager)
    t.bybit = None; t.scanner = None; t.owner_uid = 7
    old = ut._bot_tm
    ut._bot_tm = lambda: _Bot()
    try:
        import detection.price_feed as pf
        oldf = pf.get_price_feed
        pf.get_price_feed = lambda b=None: None
        try:
            assert t._get_current_price('BTCUSDT') == 100.0
            assert t._paper_lot('BTCUSDT') == (0.001, 0.001)
        finally:
            pf.get_price_feed = oldf
    finally:
        ut._bot_tm = old


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            f()
    print('OK')
