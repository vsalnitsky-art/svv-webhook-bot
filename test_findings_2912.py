"""29.12: знахідки прогону історії бірж → тестові угоди.
🚀 «Пробій із накопичення»: фільтр OI 4 год > +2 % і вихід без 🔒 фіксації.
📉 Funding: SHORT на глибокому від'ємному фандінгу (≤ −0.5 %)."""
import importlib.util
import os
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


SB = _mod('spring_break_f', 'detection/spring_break.py')
FW = _mod('funding_watch_f', 'detection/funding_watch.py')


def test_oi_change_and_gate():
    rows = [(1000, 100.0), (1000 + 3600, 101.0), (1000 + 4 * 3600, 103.0)]
    assert abs(SB.oi_change(rows, 1000 + 4 * 3600) - 3.0) < 1e-9
    assert SB.oi_change(rows, 1000 + 3600) is None            # немає точки 4 год тому
    assert SB.oi_gate(3.0, 2.0)[0] is True
    assert SB.oi_gate(1.5, 2.0)[0] is False
    assert SB.oi_gate(None, 2.0)[0] is False                  # без даних OI — не беремо
    assert SB.oi_gate(None, 0)[0] is True                     # 0 = фільтр вимкнено
    assert SB.DEFAULTS['oi_min_pct'] == 2.0 and SB.DEFAULTS['lock'] is False
    assert SB.settings_norm({'oi_min_pct': '3', 'lock': True}) == dict(
        SB.settings_norm({}), oi_min_pct=3.0, lock=True)


def _bars(t0, closes):
    out = [{'t': (t0 - (29 - k) * 3600) * 1000, 'h': 101.0, 'l': 99.0, 'p': 100.0} for k in range(30)]
    for k, c in enumerate(closes):
        out.append({'t': (t0 + (k + 1) * 3600) * 1000, 'h': max(101.0, c), 'l': min(99.0, c), 'p': c})
    return out


class _TM:
    def __init__(self):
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


def _run(oi_rows):
    t0 = 1798484400
    clock = {'now': t0 + 3600 + 5}
    recs = {'AAAUSDT': {'state': 'flat', 'bar_t': t0 - 3600, 'squeeze_bars': 10, 'lean': 'LONG'}}
    tm = _TM()
    eng = SB.SpringBreak(db=None, wl=lambda: recs, scan=lambda: {}, tm=lambda: tm,
                         bars=lambda S: _bars(t0, [101.8]), now=lambda: clock['now'],
                         stop=lambda S, side, px: (99.37, 'OB 15m'), risk=lambda: {'risk_sizing': False},
                         oi=lambda S: oi_rows)
    eng.tick()
    recs['AAAUSDT'] = {'state': 'building', 'bar_t': t0, 'squeeze_bars': 10, 'lean': 'LONG'}
    eng.tick()
    clock['now'] = t0 + 2 * 3600 + 120
    eng.tick()
    return eng, tm, t0


def test_breakout_without_oi_growth_is_skipped():
    t0 = 1798484400
    eng, tm, _ = _run([(t0 - 3 * 3600, 100.0), (t0 + 3600, 100.5)])
    assert not tm.calls and eng.state()['stats']['oi_low'] == 1


def test_breakout_with_oi_growth_opens_without_lock():
    t0 = 1798484400
    eng, tm, _ = _run([(t0 - 3 * 3600, 100.0), (t0 + 3600, 104.0)])
    assert tm.calls
    sbk = tm._shadow_positions['AAAUSDT']['sbk']
    assert sbk['lock'] is False and abs(sbk['oi4'] - 4.0) < 1e-6


def test_tm_lock_only_when_enabled_at_entry():
    src = open(os.path.join(ROOT, 'detection/trade_manager.py')).read()
    sp = importlib.util.spec_from_file_location('x', os.path.join(ROOT, 'detection/trade_manager.py'))
    assert 'def _sbk_lock(pos)' in src
    assert src.count('(_ai or (_sbk and self._sbk_lock(pos))) and self._ai_lock_tick') == 2
    ns = {}
    i = src.index('    def _sbk_lock(pos)')
    body = src[i:src.index('    def _sbk_time_tick', i)]
    exec('import time\nclass T:\n    @staticmethod\n' + body, ns)
    f = ns['T']._sbk_lock
    assert f({'sbk': {'lock': False}}) is False
    assert f({'sbk': {'lock': True}}) is True
    assert f({'sbk': {}}) is True              # старі угоди — як було


def test_ext_signal_and_plan():
    assert FW.ext_signal(-0.6, None, 1e6) is True
    assert FW.ext_signal(-0.4, None, 1e6) is False
    assert FW.ext_signal(0.8, None, 1e6) is False              # лише від'ємний
    assert FW.ext_signal(-0.6, 1e6 - 3600, 1e6) is False       # раз на 48 год
    assert FW.ext_signal(-0.6, 1e6 - 49 * 3600, 1e6) is True
    p = FW.ext_plan(100.0, [])
    assert abs(p['sl'] - 105.0) < 1e-9 and p['sl_src'] == 'cap5' and abs(p['tp'] - 90.0) < 1e-9
    bars = [{'t': k, 'o': 100, 'h': 101.0, 'l': 99.0, 'c': 100.0, 'v': 1} for k in range(32)]
    p = FW.ext_plan(100.0, bars)
    assert p['sl_src'] == 'hi8h' and 101.0 < p['sl'] < 101.5
    big = [dict(b, h=120.0) for b in bars]
    assert FW.ext_plan(100.0, big)['sl'] == 105.0               # не далі 5 %


def test_engine_ext_short_paper_and_shadow():
    now = {'t': 2_000_000_000.0}
    calls = []
    fw = FW.FundingWatch(db=None, trade=lambda S, side, tr, kind: calls.append((S, side, kind)) or {'status': 'opened'})
    c = {'symbol': 'XUSDT', 'stage': 'watch', 'samples': [[now['t'] - 60, -0.7, 100.0], [now['t'], -0.7, 100.0]],
         'bars': [], 'added_at': now['t'] - 600, 'events': []}
    fw._coins['XUSDT'] = c
    fw._ext_tick('XUSDT', c, now['t'])
    fw._trade_flush(now['t'])
    assert calls == [('XUSDT', 'SHORT', 'ext')]
    assert c['ext']['paper'] == 'opened' and c['ext']['sl'] > 100.0
    fw._ext_tick('XUSDT', c, now['t'] + 60)                    # повторно не входимо
    assert len(calls) == 1
    c['samples'].append([now['t'] + 120, -0.7, 89.0])           # ціна дійшла до цілі 2R
    fw._ext_tick('XUSDT', c, now['t'] + 120)
    assert c['ext']['res'] == 'tp'
    assert FW.shadow_by_kind(fw._shadow)['ext']['n'] == 1
    fw.update_settings({'ext_short': False, 'ext_rate': 0.8})
    assert fw.ext_on() is False and fw.ext_rate() == 0.8


def test_ui_wired():
    html = open(os.path.join(ROOT, 'templates/smart_money.html')).read()
    for k in ('id="sbk-oi"', 'id="sbk-lock"', 'id="fw-ext-short"', 'id="fw-ext-rate"', 'oi_low:'):
        assert k in html, k
    fa = open(os.path.join(ROOT, 'web/flask_app.py')).read()
    assert "'ext_short', 'ext_rate')" in fa


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
