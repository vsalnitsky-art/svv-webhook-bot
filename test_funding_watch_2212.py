"""22.12: 💰 «Funding — Моніторинг дисбалансу» (ЗАМІЩУЄ «Funding — Пружина»)
+ QM «проти тренду» на інфосайті + орбіта кільця SCORE не роздуває таблиці."""
import importlib.util
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


fw = _load('_t_fw', ('detection', 'funding_watch.py'))
_HTML = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
_APP = open(os.path.join(_ROOT, 'web', 'flask_app.py'), encoding='utf-8').read()
_CSS = open(os.path.join(_ROOT, 'infosite', 'css', 'style.css'), encoding='utf-8').read()

T0 = 1_800_000_000 // 900 * 900


def _bar(t, o, c, v=1000.0):
    return {'t': t * 1000, 'o': o, 'p': c, 'h': max(o, c) + 0.1, 'l': min(o, c) - 0.1, 'v': v}


class _Mkt:
    """Сценарій: спад (натовп SHORT, фандінг −1.2%) → ціна зупинилась → MSS → сквіз."""
    def __init__(self):
        self.px, self.oi, self.rate, self.syms = 96.0, 1e7, -1.2, ['ABCUSDT']
        t = T0 - 30 * 900
        prices = [110 - 0.4 * i for i in range(30)] + [98, 98.6, 99.2, 98.8, 98.0, 97.3,
                                                        96.6, 96.0, 96.5, 96.9, 96.7, 96.4]
        self.bars = [_bar(t + i * 900, p + 0.2, p) for i, p in enumerate(prices)]
        self.now = t + len(prices) * 900
        self.logs = []

    def eng(self, db=None):
        return fw.FundingWatch(
            db, get_symbols=lambda: list(self.syms),
            tickers=lambda: {'ABCUSDT': {'rate': self.rate, 'price': self.px, 'oi': self.oi,
                                         'mark': self.px * 0.998, 'index': self.px,
                                         'turnover': 5e7}},
            fetch_bars=lambda S: list(self.bars), fetch_ls=lambda S: {'buy': 0.35},
            fetch_fhist=lambda S: [-0.01] * 100 + [-0.5, -1.0], threshold=lambda: -1.0,
            log=lambda *a, **k: self.logs.append(a[2]))


def _run(e, mk, n, fn=None):
    for k in range(n):
        if fn:
            fn(k)
        e._last_sample = 0
        e.tick(mk.now)
        mk.now += 60


def _squeeze(mk, e):
    def ph(k):
        mk.px = 96.0 - 0.002 * k if k < 60 else 96.0
        mk.oi = 1e7 * (1 + 0.0006 * k) if k < 60 else 1e7 * 1.036 - 5e3 * k
        mk.rate = -1.2 - 0.003 * min(k, 60)
    _run(e, mk, 130, ph)
    for p in (97.5, 98.4, 99.0, 99.6):
        mk.bars.append(_bar(mk.now - mk.now % 900, p - 0.5, p))
        mk.now = (mk.now // 900 + 1) * 900 + 10
        mk.px = p
        for c in e._coins.values():
            c['bars_mark'] = None
        e._last_sample = 0
        e.tick(mk.now)


def test_full_path_watch_pre_entry_exit():
    mk = _Mkt()
    e = mk.eng()
    _squeeze(mk, e)
    c = e._coins['ABCUSDT']
    assert c['side'] == 'LONG' and c['crowd'] == 'SHORT'
    assert c['stage'] == 'entry', c['stage']
    st = [x['stage'] for x in c['events']]
    assert st[0] == 'watch' and 'pre' in st and st[-1] == 'entry'      # ENTRY лише через PRE
    tr = c['trade']
    assert tr['sl'] < tr['entry'] < tr['tp'] and abs((tr['tp'] - tr['entry']) / (tr['entry'] - tr['sl']) - 2) < 1e-6
    for p in (100.5, 102, 104, 107, 108.5):
        mk.px = p
        mk.now += 60
        e._last_sample = 0
        e.tick(mk.now)
    assert c['stage'] == 'exit' and c['trade']['res'] == 'tp' and c['trade']['r'] == 2.0
    sh = e.state(mk.now)['shadow']
    assert sh['n'] == 1 and sh['win'] == 1
    assert any('🎯 вхід' in x for x in mk.logs) and any('🏁 завершено' in x for x in mk.logs)
    print('✓ шлях 👁 → ⚡ → 🎯 → 🏁, тінь 2R')


def test_no_entry_without_pre_even_with_mss():
    st = {'no_ext': 0, 'mss': True, 'mss_t': T0, 'ext': 95.0}
    m = {'rate': -1.5, 'p_1h': -2.0, 'oi_1h': 5.0, 'f_1h': -0.2}
    nxt, _ = fw.stage_step('watch', m, {'pctl': 0.01}, st, 'LONG', -1.0, 3600, T0 + 900)
    assert nxt == 'accum', nxt                              # погіршення фандінгу — лише накопичення
    nxt, _ = fw.stage_step('accum', m, {'pctl': 0.01}, st, 'LONG', -1.0, 3600, T0 + 900)
    assert nxt != 'entry'
    print('✓ вхід лише з ⚡ перед-сигналу')


def test_stale_mss_does_not_enter():
    st = {'no_ext': 6, 'mss': True, 'mss_t': T0, 'ext': 95.0}
    m = {'rate': -1.5, 'p_1h': 0.5, 'oi_1h': -1.0, 'f_1h': 0.1}
    assert fw.stage_step('pre', m, {}, st, 'LONG', -1.0, 3600, T0 + 3 * 900)[0] == 'entry'
    assert fw.stage_step('pre', m, {}, st, 'LONG', -1.0, 3600, T0 + 20 * 900)[0] == 'pre'
    print('✓ MSS старший за 4 свічки — запізно')


def test_imbalance_gone_before_entry_is_invalid():
    m = {'rate': -0.1, 'p_1h': 0.0, 'oi_1h': 0.0}
    nxt, why = fw.stage_step('accum', m, {}, {}, 'LONG', -1.0, 3600, T0)
    assert nxt == 'invalid' and 'дисбаланс зник' in why
    print('✓ фандінг нормалізувався без входу → ✕')


def test_coin_is_kept_after_the_scanner_drops_it():
    mk = _Mkt()
    e = mk.eng()
    _run(e, mk, 3)
    mk.syms = []                                # сканер прибрав монету
    _run(e, mk, 3)
    assert 'ABCUSDT' in e._coins and e._coins['ABCUSDT']['samples']
    print('✓ монета лишається в моніторі після сканера')


def test_mirror_for_positive_funding():
    assert fw.crowd_side(0.8) == 'LONG' and fw.opp_side('LONG') == 'SHORT'
    bars = [{'t': i, 'o': 100 + i, 'h': 100 + i + 0.5, 'l': 100 + i - 0.5, 'c': 100 + i, 'v': 1}
            for i in range(10)]
    st = fw.structure(bars, 'SHORT', 0)
    assert st['ext'] == bars[-1]['h']           # для SHORT екстремум — максимум
    print('✓ позитивний фандінг — дзеркальний SHORT')


def test_score_uses_only_available_blocks():
    sc = fw.score({'rate': -1.5}, {}, None, {}, {}, 'LONG')
    assert sc['avail'] == ['funding'] and sc['score'] == 100 and 'ls' in sc['missing']
    print('✓ бал нормований на доступні блоки')


def test_persist_roundtrip():
    class DB:
        d = {}

        def get_setting(self, k, default=None):
            return self.d.get(k, default)

        def set_setting(self, k, v):
            self.d[k] = v
            return True
    db = DB()
    mk = _Mkt()
    e = mk.eng(db)
    _run(e, mk, 3)
    e._persist(force=True)
    e2 = mk.eng(db)
    c = e2._coins['ABCUSDT']
    assert c['restored'] and len(c['samples']) == 3 and c['stage'] == 'watch'
    print('✓ стан переживає рестарт')


def test_monitor_never_trades():
    src = open(os.path.join(_ROOT, 'detection', 'funding_watch.py'), encoding='utf-8').read()
    for bad in ('on_signal', 'intercept', 'manual_open', '_open(', 'notify_category', 'tg_send'):
        assert bad not in src, bad
    print('✓ лише моніторинг і тінь')


def test_old_engine_and_ui_are_gone_new_are_wired():
    fs = open(os.path.join(_ROOT, 'detection', 'funding_spring.py'), encoding='utf-8').read()
    assert 'class FundingSpring' not in fs and 'def shape_row' in fs   # хелпери лишились
    assert '/api/funding-spring' not in _APP and 'init_funding_spring' not in _APP
    assert "@app.route('/api/funding-watch/state')" in _APP and 'init_funding_watch' in _APP
    assert 'fspr' not in _HTML and 'funding-spring' not in _HTML
    for k in ('id="fw-enabled"', 'id="fw-pipe"', 'id="fw-tbody"', 'function fwRender',
              "togglePanel('fund')", '💰 Funding — Моніторинг дисбалансу', 'window.ffFundingSyms'):
        assert k in _HTML, k
    print('✓ старий рушій і таблиця прибрані, новий підключено')


def test_qm_against_trend_rows_are_not_shown():
    ip = open(os.path.join(_ROOT, 'web', 'info_portal.py'), encoding='utf-8').read()
    i = ip.index('def qm_near_rows')
    body = ip[i:ip.index('\ndef ', i + 10)]
    assert "if r.get('trend_block') or dec is None:" in body
    print('✓ QM: сетап без рішення бота / проти тренду на сайті не показується')


def test_score_orbit_does_not_inflate_tables():
    assert '.rec-score-ring{overflow:clip;overflow-clip-margin:4px}' in _CSS
    print('✓ орбіта SCORE не роздуває таблицю (смуга не блимає)')


def test_entry_signal_snapshot_is_recorded():
    """📸 22.12: сигнал на вхід зафіксовано — коли, ціна, загальна картина."""
    mk = _Mkt()
    e = mk.eng()
    _squeeze(mk, e)
    c = e._coins['ABCUSDT']
    sn = c['trade']['snap']
    assert sn['t'] == c['trade']['t'] and sn['price'] == c['trade']['entry']
    for k in ('rate', 'oi_1h', 'p_1h', 'basis', 'crowd_share', 'no_ext', 'mss_level',
              'score', 'pre_t', 'entry', 'sl', 'tp'):
        assert k in sn, k
    assert sn['pre_t'] and sn['pre_t'] <= sn['t'] and sn['side'] == 'LONG' and sn['crowd'] == 'SHORT'
    st = e.state(mk.now)
    assert st['signals'] and st['signals'][0]['open'] and st['signals'][0]['snap']['price'] == sn['price']
    rows = e.export_rows()
    assert rows[-1]['res'] == 'open' and rows[-1]['s_price'] == sn['price'] and 'snap' not in rows[-1]
    assert set('s_' + k for k in fw.SNAP_KEYS) <= set(rows[-1])
    assert "'time_utc'" in _APP and 'SNAP_KEYS' in _APP
    print('✓ 📸 сигнал на вхід: час, ціна, картина; у стані й CSV')


def test_charts_live_in_the_dropdown_and_rows_patch_in_place():
    """22.12: графіки — у випадаючому рядку; таблиця оновлює рядки на місці."""
    a = _HTML.index('function _fwRowHTML(r) {')
    b = _HTML.index('function fwRender(force) {')
    assert '_fwSpark' not in _HTML[a:b]                       # у рядку таблиці графіків немає
    d = _HTML.index('function _fwDetail(r, cols) {')
    assert '_fwCharts(r)' in _HTML[d:d + 3000] and '_fwSnapHTML(r.trade)' in _HTML[d:d + 3000]
    r = _HTML[b:_HTML.index('async function fwLoad(force)')]
    assert '_fwPatch(' in r and 'added_at' in r               # оновлення на місці, стабільний порядок
    assert 'id="fw-signals"' in _HTML
    print('✓ графіки у випадаючому рядку, рядки оновлюються на місці')


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            n += 1
    print(f'OK {n}')
