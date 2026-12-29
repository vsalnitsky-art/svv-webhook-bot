"""🚀 29.12: «Пробій із накопичення» — тестові угоди на монетах Пружин (лише paper)."""
import ast
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('spring_break_t', os.path.join(ROOT, 'detection/spring_break.py'))
SB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SB)


def _bars(t0, n=30, hi=101.0, lo=99.0, closes=None):
    out = []
    for k in range(n):
        t = t0 - (n - 1 - k) * 3600
        out.append({'t': t * 1000, 'h': hi, 'l': lo, 'p': 100.0})
    for k, c in enumerate(closes or []):
        t = t0 + (k + 1) * 3600
        out.append({'t': t * 1000, 'h': max(hi, c), 'l': min(lo, c), 'p': c})
    return out


def test_event_rules():
    assert SB.event_of('wl', {'state': 'flat'}, {'state': 'building'})
    assert not SB.event_of('wl', {'state': 'building'}, {'state': 'building'})
    assert not SB.event_of('wl', None, {'state': 'building'})          # перший показ — тиха база
    assert SB.event_of('scan', {'state': 'none'}, {'state': 'charged'})
    assert not SB.event_of('scan', {'state': 'charged'}, {'state': 'charged'})


def test_arm_filters_squeeze_and_lean():
    s = SB.settings_norm({})
    p, why = SB.arm('wl', 'X', {'squeeze_bars': 10, 'bar_t': 3600, 'lean': 'LONG'}, s, 0)
    assert p and p['lean'] == 'LONG' and p['until'] == 3600 + 3600 + 24 * 3600
    assert SB.arm('wl', 'X', {'squeeze_bars': 3, 'bar_t': 3600, 'lean': 'LONG'}, s, 0)[0] is None
    assert SB.arm('wl', 'X', {'squeeze_bars': 30, 'bar_t': 3600, 'lean': 'LONG'}, s, 0)[0] is None
    assert SB.arm('wl', 'X', {'squeeze_bars': 10, 'bar_t': 3600, 'lean': None}, s, 0)[0] is None
    # скан — нахил не потрібен, лише стиснення ≤ 23
    assert SB.arm('scan', 'X', {'squeeze_bars': 2, 'bar_t': 3600}, s, 0)[0]
    assert SB.arm('scan', 'X', {'squeeze_bars': 40, 'bar_t': 3600}, s, 0)[0] is None


def test_breakout_uses_box_before_event_and_first_close():
    t0 = 1798484400
    bars = SB.norm_bars(_bars(t0, closes=[100.5, 101.6, 98.0]))
    p = {'t0': t0, 'until': t0 + 3600 + 24 * 3600, 'kind': 'wl', 'lean': 'LONG'}
    bo = SB.breakout(p, bars, now=t0 + 10 * 3600)
    assert bo['side'] == 'LONG' and bo['close'] == 101.6 and bo['box'] == [101.0, 99.0]
    assert SB.decide(p, 'LONG')[0] and not SB.decide(p, 'SHORT')[0]
    assert SB.decide({'kind': 'scan'}, 'SHORT')[0]
    # свічка, що ще не закрилась, не рахується
    assert SB.breakout(p, bars, now=t0 + 3600 + 1800) is None


class _TM:
    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._shadow_positions = {}
        self.calls = []

    def _get_current_price(self, S):
        return 102.0

    def manual_open(self, S, side, **kw):
        self.calls.append((S, side, kw))
        self._shadow_positions[S] = {'side': side}
        return {'ok': True}

    def _persist_shadow_positions(self):
        pass


def test_engine_event_to_paper_trade():
    t0 = 1798484400
    clock = {'now': t0 + 3600 + 5}
    recs = {'AAAUSDT': {'state': 'flat', 'bar_t': t0 - 3600, 'squeeze_bars': 10, 'lean': 'LONG'}}
    tm = _TM()
    bars = {'AAAUSDT': _bars(t0, closes=[101.8])}
    eng = SB.SpringBreak(db=None, wl=lambda: recs, scan=lambda: {}, tm=lambda: tm,
                         bars=lambda S: bars[S], now=lambda: clock['now'],
                         stop=lambda S, side, px: (99.37, 'OB 15m'), risk=lambda: {'risk_sizing': False},
                         oi=lambda S: [(t0 - 3 * 3600, 100.0), (t0 + 3600, 104.0)])
    eng.tick()                                   # база
    recs['AAAUSDT'] = {'state': 'building', 'bar_t': t0, 'squeeze_bars': 10, 'lean': 'LONG'}
    eng.tick()                                   # подія → чекаємо пробій
    assert 'AAAUSDT' in eng._pend and not tm.calls
    clock['now'] = t0 + 2 * 3600 + 120           # закрилась свічка t0+3600 за коробкою
    eng.tick()
    assert tm.calls and tm.calls[0][1] == 'LONG'
    kw = tm.calls[0][2]
    assert kw['book'] == 'paper' and kw['opened_by'] == 'sbk'
    assert kw['manual_sl'] == 99.37                  # стоп = OB 15m + буфер, не %
    assert tm._shadow_positions['AAAUSDT']['sbk']['hold_h'] == 24
    assert eng.state()['stats']['opened'] == 1


def test_real_path_off_by_default():
    assert SB.DEFAULTS['real'] is False and SB.settings_norm({})['real'] is False
    assert SB.settings_norm({'real': True})['real'] is True
    src = open(os.path.join(ROOT, 'detection/spring_break.py')).read()
    tree = ast.parse(src)
    books = [kw.value.value for n in ast.walk(tree) if isinstance(n, ast.Call)
             for kw in n.keywords if kw.arg == 'book' and isinstance(kw.value, ast.Constant)]
    assert books == ['paper']          # явна книга лише paper; real — звичайний шлях TM (route_book)


def test_engine_real_switch_uses_normal_tm_path():
    t0 = 1798484400
    tm = _TM()
    tm._positions = {}
    eng = SB.SpringBreak(db=None, wl=lambda: {}, scan=lambda: {}, tm=lambda: tm,
                         bars=lambda S: [], now=lambda: t0,
                         stop=lambda S, side, px: (103.1, 'OB 15m'), risk=lambda: {'risk_sizing': False})
    eng.update_settings({'real': True})
    eng._enter('BBBUSDT', 'SHORT', {'kind': 'scan'}, {'close': 100.0, 'box': [101, 99], 't': t0}, t0)
    kw = tm.calls[0][2]
    assert 'book' not in kw and not kw.get('by_hand') and kw['opened_by'] == 'sbk'
    assert kw['manual_sl'] == 103.1


def test_no_ob15_no_trade_and_no_percent_stop():
    t0 = 1798484400
    tm = _TM()
    eng = SB.SpringBreak(db=None, wl=lambda: {}, scan=lambda: {}, tm=lambda: tm, bars=lambda S: [],
                         now=lambda: t0, stop=lambda S, side, px: (None, ''), risk=lambda: {})
    eng._enter('CCCUSDT', 'LONG', {'kind': 'wl'}, {'close': 100.0, 't': t0}, t0)
    assert not tm.calls and eng.state()['stats']['rejected'] == 1
    # OB з неправильного боку ціни — теж не стоп
    eng2 = SB.SpringBreak(db=None, wl=lambda: {}, scan=lambda: {}, tm=lambda: tm, bars=lambda S: [],
                          now=lambda: t0, stop=lambda S, side, px: (105.0, 'OB 15m'), risk=lambda: {})
    eng2._enter('CCCUSDT', 'LONG', {'kind': 'wl'}, {'close': 100.0, 't': t0}, t0)
    assert not tm.calls
    src = open(os.path.join(ROOT, 'detection/spring_break.py')).read()
    assert 'stop_pct' not in SB.DEFAULTS and "_ai_ob_stop(S, side, price, tfs=('15m',))" in src


def test_tm_escort_wired():
    src = open(os.path.join(ROOT, 'detection/trade_manager.py')).read()
    assert src.count('_sbk = (not _manual) and (not _ai) and (not _qm) and self._sbk_owned(pos)') == 2
    assert src.count('if (_ai or (_sbk and self._sbk_lock(pos))) and self._ai_lock_tick') == 2
    assert src.count('if _sbk and self._sbk_time_tick') == 2
    assert 'or self._sbk_owned(pos) or TradeManager._xex_owned(self, pos))' in src            # чужа автоматика не чіпає


def test_ui_and_routes():
    html = open(os.path.join(ROOT, 'templates/smart_money.html')).read()
    for k in ('id="sbk-box"', 'id="sbk-on"', 'id="sbk-real"', 'async function sbkLoad', '/api/spring-break/settings'):
        assert k in html, k
    fa = open(os.path.join(ROOT, 'web/flask_app.py')).read()
    assert "/api/spring-break/state" in fa and 'init_spring_break' in fa


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fns:
        f()
        print('ok ', f.__name__)
    print(f'\n{len(fns)} passed')
