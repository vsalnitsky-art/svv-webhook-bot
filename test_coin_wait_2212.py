"""22.12: VOB / SBR / фірмовий сигнал на графіку кабінету — без 30-секундної паузи."""
import os, re, sys, time, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))


def _ip():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ip_cw', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


class T(unittest.TestCase):
    def test_waiting_rule(self):
        ip = _ip()
        base = {'ohlc': [{'time': 1}]}
        self.assertFalse(ip.coin_waiting(base))
        self.assertTrue(ip.coin_waiting({'ohlc': []}))
        for k in ip.COIN_WAIT_KEYS:
            self.assertTrue(ip.coin_waiting(dict(base, **{k: True})), k)
        self.assertIn('vsv_wait', ip.COIN_WAIT_KEYS)

    def test_sig_changes_when_part_arrives_empty(self):
        ip = _ip()
        p = {'ohlc': [{'time': 1, 'close': 2}], 'vob': [], 'vob_wait': True}
        q = dict(p, vob_wait=False)
        self.assertNotEqual(ip.sig_of(p), ip.sig_of(q))

    def test_front_does_not_hold_stale_wait_snapshot(self):
        ip = _ip()
        now = time.time()

        class SS:
            def __init__(s, t, v): s.t, s.v = t, v
            def get(s, key, max_age=None): return (s.t, s.v)
        ip._warm_touch = lambda *a, **k: None
        w = {'ohlc': [{'time': 1}], 'vob_wait': True}
        ip._snapshot_store = lambda: SS(now - 5, w)
        with self.assertRaises(ip.SnapMiss):
            ip._snap_take(('coin', 'BTCUSDT'))
        ip._snapshot_store = lambda: SS(now - 0.5, w)
        self.assertIs(ip._snap_take(('coin', 'BTCUSDT')), w)
        ok = {'ohlc': [{'time': 1}]}
        ip._snapshot_store = lambda: SS(now - 5, ok)
        self.assertIs(ip._snap_take(('coin', 'BTCUSDT')), ok)

    def test_page_keeps_asking_while_waiting(self):
        s = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
        self.assertIn('if (c.same) { coinWaitAgain(IW.coin, req, want); return c; }', s)
        self.assertIn('COIN_WAIT_MS = 2000', s)
        self.assertIn('"vsv_wait"', s)
        self.assertNotIn('|| c.same) return c;', s)


if __name__ == '__main__':
    unittest.main()
