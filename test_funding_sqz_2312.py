"""23.12: 🚀 Funding «після сквізу» → SHORT на виснаженні (лише тінь).
Натовп SHORT (фандінг від'ємний), дисбаланс знято, а ціна пішла ПРОТИ натовпу
(сквіз без нас) → монета лишається: 🚀 сквіз → 🔥 виснаження (вершина стоїть,
Пампометр не каже «рух живий») → ⚡ злам 15m → вхід SHORT у тіні."""
import importlib.util
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


fw = _load('_t_fws', ('detection', 'funding_watch.py'))
_HTML = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
_APP = open(os.path.join(_ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
_I18N = open(os.path.join(_ROOT, 'infosite', 'js', 'i18n-ui.js'), encoding='utf-8').read()

T0 = 1_800_000_000 // 900 * 900


def _b(t, o, c):
    return {'t': t, 'o': o, 'c': c, 'h': max(o, c) + 0.1, 'l': min(o, c) - 0.1, 'v': 1000.0}


def _pump(stall=5, brk=True):
    """Пилка 100 → памп до 110 → вершина стоїть `stall` свічок → закриття нижче свінгу."""
    seq = [100, 100.6, 100.2, 100.8, 100.4, 101.0]
    seq += [101 + 0.6 * i for i in range(1, 15)]           # 101.6 … 109.4
    seq += [110.0, 109.2, 109.6, 108.9, 109.3][:max(0, stall)]
    if brk:
        seq += [107.8]
    bars = [_b(T0 + i * 900, p - 0.2, p) for i, p in enumerate(seq)]
    return bars, bars[-1]['t'] + 900


def test_pump_exhausted_rule():
    assert fw.pump_exhausted(None) is None
    assert fw.pump_exhausted({'stage': 'exhaust', 'exh': 70}) is True
    assert fw.pump_exhausted({'stage': 'pump', 'exh': 80}) is True        # бал вирішує
    assert fw.pump_exhausted({'stage': 'pump', 'exh': 20}) is False
    assert fw.pump_exhausted({'stage': 'calm'}) is None
    print('✓ Пампометр: виснаження / рух живий / немає даних')


def test_sqz_step_flow():
    bars, now = _pump(stall=1, brk=False)
    assert fw.sqz_step('sqz', bars, 'SHORT', T0 + 12 * 900, now)['stage'] == 'sqz'
    bars, now = _pump(stall=5, brk=False)
    r = fw.sqz_step('sqz', bars, 'SHORT', T0 + 12 * 900, now)
    assert r['stage'] == 'sexh' and r['exh_src'] == 'structure', r
    # Пампометр каже «рух живий» — не виснаження
    assert fw.sqz_step('sqz', bars, 'SHORT', T0 + 12 * 900, now, {'stage': 'pump', 'exh': 10})['stage'] == 'sqz'
    bars, now = _pump(stall=5, brk=True)
    r = fw.sqz_step('sexh', bars, 'SHORT', T0 + 12 * 900, now, {'stage': 'exhaust', 'exh': 80})
    assert r['stage'] == 'sentry' and r['exh_src'] == 'pump', r
    # без 🔥 спершу одразу у вхід не стрибаємо
    assert fw.sqz_step('sqz', bars, 'SHORT', T0 + 12 * 900, now)['stage'] == 'sexh'
    plan = fw.entry_plan('SHORT', 107.8, r['st'])
    assert plan['sl'] > r['st']['ext'] and plan['tp'] < 107.8
    print('✓ 🚀 → 🔥 (вершина стоїть) → ⚡ злам 15m; стоп за вершиною сквізу')


def test_sqz_new_high_returns():
    bars, now = _pump(stall=5, brk=False)
    bars.append(_b(bars[-1]['t'] + 900, 109.4, 111.0))
    assert fw.sqz_step('sexh', bars, 'SHORT', T0 + 12 * 900, bars[-1]['t'] + 900)['stage'] == 'sqz'
    print('✓ нова вершина після 🔥 — назад у 🚀')


class _Mkt:
    def __init__(self):
        self.px, self.rate = 100.0, -1.2
        self.bars = []
        self.now = T0 + 40 * 900
        self.pump = None

    def eng(self):
        return fw.FundingWatch(
            None, get_symbols=lambda: ['ABCUSDT'],
            tickers=lambda: {'ABCUSDT': {'rate': self.rate, 'price': self.px, 'oi': 1e7,
                                         'mark': self.px, 'index': self.px, 'turnover': 5e7}},
            fetch_bars=lambda S: [{'t': b['t'] * 1000, 'o': b['o'], 'p': b['c'], 'h': b['h'],
                                   'l': b['l'], 'v': b['v']} for b in self.bars],
            fetch_ls=lambda S: None, fetch_fhist=lambda S: [],
            threshold=lambda: -1.0, pump=lambda S: self.pump)


def _tick(e, mk, n=1):
    for _ in range(n):
        e._last_sample = 0
        for c in e._coins.values():
            c['bars_mark'] = None
        e.tick(mk.now)
        mk.now += 60


def test_engine_squeeze_to_short_shadow():
    mk = _Mkt()
    e = mk.eng()
    assert e.sides('sqz_sides') == ('SHORT',)
    _tick(e, mk, 2)
    c = e._coins['ABCUSDT']
    mk.px, mk.rate = 103.0, -0.1            # фандінг знято, ціна +3% проти натовпу SHORT
    _tick(e, mk)
    assert c['stage'] == 'sqz' and c['side'] == 'SHORT' and c['sqz']['move'] < -1, c['stage']
    assert e._stats.get('brk_squeezed') == 1 and e._stats.get('sqz_started') == 1
    bars, now = _pump(stall=5, brk=False)
    mk.bars, mk.now, mk.px = bars, now, 109.3
    c['sqz']['t'] = T0 + 12 * 900
    _tick(e, mk)
    assert c['stage'] == 'sexh', c['stage']
    bars, now = _pump(stall=5, brk=True)
    mk.bars, mk.now, mk.px, mk.pump = bars, now, 107.8, {'stage': 'exhaust', 'exh': 75}
    _tick(e, mk)
    assert c['stage'] == 'sentry' and c['trade']['kind'] == 'sqz', c['stage']
    assert c['trade']['snap']['exh_src'] == 'pump'
    st = e.state(mk.now)
    assert st['rows'][0]['sqz'] and any(s.get('kind') == 'sqz' for s in st['signals'])
    assert st['sqz_sides'] == ['SHORT']
    mk.px = c['trade']['tp'] - 0.01
    _tick(e, mk)
    assert c['stage'] == 'exit' and c['trade']['res'] == 'tp'
    assert e.state(mk.now)['shadow_kind']['sqz']['win'] == 1
    print('✓ рушій: сквіз → 🚀 → 🔥 → ⚡ вхід SHORT → 🎯 ціль у тіні')


def test_sqz_side_off_and_timeout():
    mk = _Mkt()
    e = mk.eng()
    e._settings['sqz_sides'] = []
    _tick(e, mk, 2)
    mk.px, mk.rate = 103.0, -0.1
    _tick(e, mk)
    assert 'ABCUSDT' not in e._coins                       # вимкнено → ✕, як раніше
    mk = _Mkt()
    e = mk.eng()
    _tick(e, mk, 2)
    mk.px, mk.rate = 103.0, -0.1
    _tick(e, mk)
    c = e._coins['ABCUSDT']
    c['sqz']['t'] = mk.now - fw.SQZ_SEC - 10
    _tick(e, mk)
    assert 'ABCUSDT' not in e._coins
    print('✓ бік вимкнено → ✕; 48 год без входу → ✕')


def test_never_trades():
    src = open(os.path.join(_ROOT, 'detection', 'funding_watch.py'), encoding='utf-8').read()
    for k in ('on_signal', 'manual_open', 'notify_category', '_open('):
        assert k not in src, k
    print('✓ лише тінь — угод не відкриває')


def test_ui_wired():
    for k in ('sqz', 'sexh', 'sentry', 'sqz_sides', '🚀 після сквізу'):
        assert k in _HTML, k
    for k in ('FND_PIPE_SQZ', 'sentry', 'вхід на виснаженні'):
        assert k in _APP, k
    assert 'вхід на виснаженні' in _I18N and 'після сквізу' in _I18N
    print('✓ бот і інфосайт: етапи сценарію, переклад')


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print('OK', n)
