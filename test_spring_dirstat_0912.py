"""09.12: 🧭 журнал точності напрямку Пружини."""
import importlib.util, os
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detection', 'spring_dirstat.py')
_s = importlib.util.spec_from_file_location('_t_dirstat', _p)
D = importlib.util.module_from_spec(_s); _s.loader.exec_module(D)


def _r(state, px, d=None, pl=70.0, fired=None, bt=36000):
    return {'ok': True, 'state': state, 'price': px, 'dir': d, 'lean': d, 'prob_long': pl,
            'charge': 70, 'fired': fired, 'bar_t': bt}


def test_charge_episode_dir_ok_and_fire_match():
    st = D.new_state()
    D.observe(st, 'aaa', _r('charged', 100.0, 'LONG'), 0)
    D.observe(st, 'AAA', _r('charged', 102.0, 'LONG'), 3600)
    D.observe(st, 'AAA', _r('fired', 104.0, None, fired={'side': 'SHORT', 'bars_ago': 0, 'level': 103}), 7200)
    s = D.stats(st)
    assert s['charge']['n'] == 1 and s['charge']['dir_ok'] == 100.0
    assert s['fired_n'] == 1 and s['fire_match'] == 0.0      # вистрілила проти напрямку
    assert s['open']['fire'] == 1


def test_wrong_direction_is_counted():
    st = D.new_state()
    D.observe(st, 'B', _r('charged', 100.0, 'LONG'), 0)
    D.observe(st, 'B', _r('flat', 97.0), 3600)
    s = D.stats(st)
    assert s['charge']['dir_ok'] == 0.0 and s['charge']['avg_last'] == -3.0
    assert s['by_end']['lost'] == 1 and s['by_side']['LONG']['n'] == 1


def test_fire_follow_24h_and_no_duplicates():
    st = D.new_state()
    f = {'side': 'SHORT', 'bars_ago': 0, 'level': 99}
    D.observe(st, 'C', _r('fired', 100.0, fired=f), 0)
    D.observe(st, 'C', _r('fired', 98.0, fired=f), 3600)          # той самий вистріл
    D.observe(st, 'C', _r('flat', 95.0), 5 * 3600)
    D.observe(st, 'C', _r('flat', 96.0), 25 * 3600)
    s = D.stats(st)
    assert s['fire']['n'] == 1 and s['fire']['cont'] == 100.0 and s['fire']['cont4'] == 100.0
    assert s['fire']['avg_mfe'] == 5.0


def test_timeout_and_skew_buckets():
    st = D.new_state()
    D.observe(st, 'E', _r('charged', 100.0, 'SHORT', pl=40.0), 0)   # перекіс 20 п.п.
    D.observe(st, 'E', _r('charged', 99.0, 'SHORT', pl=40.0), D.EP_MAX_SEC + 1)
    s = D.stats(st)
    assert s['by_end']['timeout'] == 1
    strong = [b for b in s['by_skew'] if b['n']][0]
    assert strong['label'].startswith('сильний') and strong['dir_ok'] == 100.0


def test_hooks_and_page():
    root = os.path.dirname(os.path.abspath(__file__))
    sc = open(os.path.join(root, 'detection', 'smc_scanner.py'), encoding='utf-8').read()
    ss = open(os.path.join(root, 'detection', 'spring_scan.py'), encoding='utf-8').read()
    fa = open(os.path.join(root, 'web', 'flask_app.py'), encoding='utf-8').read()
    hm = open(os.path.join(root, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert "_dirstat_mod().note(S, rec" in sc and "_dirstat_mod().flush(self.db)" in sc
    assert "_dirstat_note(sym, rec, 'scan')" in ss
    assert "'dirstat': _spring_dirstat()" in fa and '/api/spring/dirstat-export' in fa
    assert 'id="spr-dir"' in hm and '_sprDirPaint(d.dirstat' in hm


if __name__ == '__main__':
    fails = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            try:
                v(); print('OK', k)
            except Exception as e:
                fails += 1; print('FAIL', k, repr(e))
    raise SystemExit(1 if fails else 0)
