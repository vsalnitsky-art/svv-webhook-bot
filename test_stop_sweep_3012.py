"""🪤 30.12: винос стопу — тінь (повторний вхід + стоп за закриттям 15m), стоп за
ліквідністю, E4 для власних угод, запис у пам'ять ШІ."""
import importlib.util, os, sys
sys.path.insert(0, '.')
ROOT = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('stop_sweep_t', os.path.join(ROOT, 'detection/stop_sweep.py'))
SW = importlib.util.module_from_spec(sp); sp.loader.exec_module(SW)
R = lambda p: open(os.path.join(ROOT, p), encoding='utf-8').read()
T0 = 1_700_000_000 // 900 * 900


def _bar(i, o, h, l, c):
    return {'t': (T0 + i * 900) * 1000, 'o': o, 'h': h, 'l': l, 'p': c, 'v': 1}


def _flat(n, px=100.0, start=-40):
    return [_bar(start + k, px, px + 0.5, px - 0.5, px) for k in range(n)]


def test_liq_stop_goes_behind_the_swing():
    bars = _flat(20, 100.0, -30)
    bars[10] = _bar(-20, 100, 100.5, 98.6, 100)         # свінг-мінімум під рівнем OB
    r = SW.liq_stop('LONG', 98.8, 101.0, bars, 0.3)
    assert r['swing'] == 98.6 and r['atr'] > 0
    assert abs(r['level'] - (98.6 - 0.3 * r['atr'])) < 1e-9 and r['level'] < 98.8
    s = SW.liq_stop('SHORT', 101.2, 99.0, _flat(20, 100.0, -30), 0.3)
    assert s['level'] > 101.2
    assert SW.liq_stop('LONG', 98.8, 101.0, [], 0.3)['level'] == 98.8   # немає свічок → як було


def test_sweep_then_reclaim_is_a_sweep():
    pre = _flat(30, 100.0, -30)
    t_stop = T0 + 0
    aft = [_bar(0, 99, 99.2, 97.0, 97.9),               # винос: ґніт до 97, закриття під стопом 98
           _bar(1, 97.9, 98.8, 97.6, 98.6),             # закриття повернулось за рівень → вхід
           _bar(2, 98.6, 101, 98.4, 100.8),
           _bar(3, 100.8, 104.5, 100.5, 104.2)]          # ціль 104
    rec = SW.new('ZRXUSDT', 'LONG', 100.0, 98.0, 98.0, t_stop + 300, 104.0, {'book': 'paper'})
    SW.evaluate(rec, pre + aft, T0 + 5 * 900)
    assert rec['m1']['state'] == 'win' and abs(rec['m1']['entry'] - 98.6) < 1e-9
    assert rec['m1']['stop'] < 97.0 and rec['m2']['state'] == 'target'
    assert rec['verdict'] == 'sweep'
    c = SW.memory_case(rec) if rec['done'] else None
    rec['done'] = True
    c = SW.memory_case(rec)
    assert c['kind'] == 'sweep' and c['key'].startswith('w|') and c['res'] == 'win'


def test_real_break():
    pre = _flat(30, 100.0, -30)
    aft = [_bar(i, 98 - i, 98.2 - i, 96.5 - i, 96.8 - i) for i in range(6)]
    rec = SW.new('X', 'LONG', 100.0, 98.0, 98.0, T0 + 300, 104.0)
    SW.evaluate(rec, pre + aft, T0 + 7 * 900)
    assert rec['m1']['state'] == 'none' and rec['m2']['state'] == 'stopped'
    assert rec['verdict'] == 'break'


def test_reclaim_event_fresh_once():
    pre = _flat(30, 100.0, -30)
    aft = [_bar(0, 99, 99.2, 97.0, 97.9), _bar(1, 97.9, 98.8, 97.6, 98.6)]
    rec = SW.new('X', 'LONG', 100.0, 98.0, 98.0, T0 + 300, 104.0)
    now = T0 + 2 * 900 + 60
    SW.evaluate(rec, pre + aft, now)
    ev = SW.reclaim_event(rec, now)
    assert ev and ev['side'] == 'LONG' and ev['stop'] < 97.0
    rec['e4'] = {'t': now}
    assert SW.reclaim_event(rec, now) is None
    assert SW.reclaim_event(dict(rec, e4=None), now + 3600) is None     # не свіже


def test_wick_only_reclaim_is_not_e4():
    pre = _flat(30, 100.0, -30)
    aft = [_bar(0, 99, 99.2, 97.0, 98.4)]                 # ґніт до 97, закриття вже за рівнем
    rec = SW.new('X', 'LONG', 100.0, 98.0, 98.0, T0 + 300, 104.0)
    now = T0 + 900 + 60
    SW.evaluate(rec, pre + aft, now)
    assert rec['m1']['state'] == 'open' and rec['m1']['closed_beyond'] is False
    assert SW.reclaim_event(rec, now) is None             # історія: ґніт-повернення −0.09 %


def test_memory_learns_sweep_vs_break():
    sp2 = importlib.util.spec_from_file_location('mem_t', os.path.join(ROOT, 'detection/ai_memory.py'))
    M = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(M)
    mk = lambda pnl, cb, d: {'kind': 'sweep', 'done': True,
                             'ctx': {'m1': {'state': 'win' if pnl > 0 else 'loss', 'pnl': pnl,
                                            'closed_beyond': cb, 'depth_atr': d}}}
    cases = [mk(-0.5, False, 0.2) for _ in range(40)] + [mk(1.0, True, 0.8) for _ in range(40)]
    L = M.sweep_learn(cases)
    assert L['wk|d0']['avg'] < 0 and L['cb|d1']['avg'] > 0
    assert M.sweep_ok({'sweeps': L}, 0.8, True)[0]
    assert not M.sweep_ok({'sweeps': L}, 0.2, False)[0]
    assert M.sweep_ok({}, 0.2, False)[0]                  # досвіду немає → вирішує правило
    assert "'sweeps': sweeps" in R('detection/ai_memory.py')
    assert "sweep_ok(self._mem_learned" in R('detection/ai_signals.py')


def test_only_real_stops_count():
    assert SW.is_stop_close({'reason': 'manual_sl', 'sl_kind': 'auto'})
    assert not SW.is_stop_close({'reason': 'manual_sl', 'sl_kind': 'be'})
    assert not SW.is_stop_close({'reason': 'manual_sl', 'sl_kind': 'trail'})
    assert not SW.is_stop_close({'reason': 'ai_lock_exit'})


def test_wiring():
    tm = R('detection/trade_manager.py')
    assert 'TradeManager._swp_close(self, closed, pos, is_paper)' in tm
    assert "eng.own_spring(ev" in tm and "_liq_deepen(symbol, side, cand" in tm
    assert "'під виносом' in by" in tm
    ai = R('detection/ai_signals.py')
    assert "    def own_spring(self" in ai and "'e4_own': True" in ai and "'stop_liq': True" in ai
    assert "swm.memory_case(r)" in ai and "_sib('stop_sweep').liq_stop" in ai
    fa = R('web/flask_app.py')
    assert "/api/tm/stop-sweep-export" in fa and "/api/tm/stop-sweep'" in fa
    pg = R('templates/smart_money.html')
    assert "/api/tm/stop-sweep-export?fmt=csv" in pg and 'id="aip-e4-own"' in pg and 'id="aip-stop-liq"' in pg
    assert "'xsh', 'swp', 'guard'" in pg


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
