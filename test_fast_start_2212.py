"""22.12: швидкий старт інфосайту — легкі банери, «швидка смуга» фонового
потоку для щойно попрошених частин (VOB / OB), кеш і заглушки на сторінці."""
import os, re, sys, threading, time, unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from web import info_portal as ip  # noqa: E402

APP = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()


class FreshKeys(unittest.TestCase):
    def test_only_never_computed_bars_first(self):
        now = 1000.0
        want = {('imb', 'A', '1h'): 10, ('vob', 'A', '1h'): 20, ('bars', 'B', '1h'): 30,
                ('ob', 'A', '1h'): 5, ('hl', 'A', '1h'): 1, ('sbr', 'A', '1h'): 2}
        comp = {('imb', 'A', '1h'): {'at': 900},                      # уже пораховано
                ('hl', 'A', '1h'): {'err': 'x', 'err_at': now - 1},  # свіжа помилка
                ('sbr', 'A', '1h'): {'err': 'x', 'err_at': now - 999}}
        ks = ip.fresh_keys(want, comp, {('ob', 'A', '1h')}, now)
        self.assertEqual(ks[0], ('bars', 'B', '1h'))
        self.assertIn(('vob', 'A', '1h'), ks)
        self.assertIn(('sbr', 'A', '1h'), ks)                 # помилка давня → пробуємо
        self.assertNotIn(('imb', 'A', '1h'), ks)
        self.assertNotIn(('hl', 'A', '1h'), ks)
        self.assertNotIn(('ob', 'A', '1h'), ks)               # уже в роботі

    def test_new_part_is_computed_while_main_pass_is_busy(self):
        """Основний потік зайнятий довгою частиною — новий VOB рахує швидка смуга."""
        calls, gate = [], threading.Event()
        def fake_compute(sc, kind, sym, tf):
            calls.append(kind)
            if kind == 'imb':
                gate.wait(5)                          # «довгий» прохід основного потоку
            return {'k': kind}, time.time() + 60
        old = (ip._compute, ip._scanner, ip._bot_part)
        ip._compute = fake_compute
        ip._scanner = lambda: object()
        ip._bot_part = lambda sc, kind, sym, tf: None
        try:
            with ip._lock:
                ip._want.clear(); ip._comp.clear(); ip._inflight.clear()
            ip.want(('imb', 'X', '1h'))
            t0 = time.time()
            while 'imb' not in calls and time.time() - t0 < 3:
                time.sleep(0.02)
            ip.want(('vob', 'X', '1h'))
            t0 = time.time()
            while not ip._get(('vob', 'X', '1h')).get('at') and time.time() - t0 < 4:
                time.sleep(0.02)
            self.assertTrue(ip._get(('vob', 'X', '1h')).get('at'), calls)
            self.assertEqual(calls.count('vob'), 1)
        finally:
            gate.set()
            time.sleep(0.2)
            ip._compute, ip._scanner, ip._bot_part = old
            with ip._lock:
                ip._want.clear(); ip._comp.clear()


class Banners(unittest.TestCase):
    def test_light_shared_banners(self):
        self.assertIn('/api/info/banners', ip.SHARED_PATHS)
        self.assertIn('ban', ip.SNAP_TTL)
        self.assertIn('ban', ip.WARM_EVERY)
        src = open(ip.__file__, encoding='utf-8').read()
        body = src[src.index('def _banners_payload_build'):src.index('def _recommended_payload_build')]
        self.assertIn('spring_banners(', body)
        self.assertIn('mm4_view', body)
        for heavy in ('vsv_signal_rows', 'recommend(', 'vsv_analysis'):
            self.assertNotIn(heavy, body)

    def test_page_draws_banners_first_and_keeps_sides(self):
        boot = APP[APP.index('function boot()'):]
        self.assertLess(boot.index('loadBanners()'), boot.index('loadRec()'))
        self.assertIn('spbBoot()', boot)
        self.assertIn('/api/info/banners', APP)
        self.assertIn('spbSkel(', APP)
        # порожня сторона більше не ховається
        self.assertNotIn('el.style.visibility = by[k[0]] ? "" : "hidden"', APP)


class Decision(unittest.TestCase):
    def test_reserved_row_cache_and_immediate_tick(self):
        head = APP[APP.index('function decHead(sym)'):APP.index('function decTick()')]
        self.assertIn('decSkel()', head)
        self.assertIn('decCacheGet(sym)', head)
        self.assertIn('setTimeout(decTick, 0)', head)
        self.assertIn('decCachePut(sym, d)', APP)


if __name__ == '__main__':
    unittest.main()
