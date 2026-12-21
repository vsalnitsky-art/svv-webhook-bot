"""21.12: лінії угоди на графіку = і стопи бота · SBR вимкнено → не рахується · останні N міток."""
import os, sys, threading, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import term_orders as TO

ROOT = os.path.dirname(os.path.abspath(__file__))
def _read(p): return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _ip():
    import importlib.util
    sp = importlib.util.spec_from_file_location('_ip2112', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


class _TM:
    def __init__(self, pos, shadow=True):
        self._lock = threading.Lock()
        self._positions = {} if shadow else {'BTCUSDT': pos}
        self._shadow_positions = {'BTCUSDT': pos} if shadow else {}
        self._settings = {'leverage': 10}
    def _paper_size_of(self, p): return {'qty': 2.0, 'lev': 10}


class T(unittest.TestCase):
    def test_bot_stops_only_armed(self):
        p = {'side': 'LONG', 'entry_price': 100.0,
             'ai_lock': {'armed': True, 'stop_pct': 0.5},
             'sbr_trail': {'stop_px': 99.0}, 'exh_trail': {}}
        st = TO.bot_stops(p)
        kinds = {x['kind']: x['price'] for x in st}
        self.assertAlmostEqual(kinds['lock'], 100.5)
        self.assertEqual(kinds['sbr_trail'], 99.0)
        self.assertNotIn('exh_trail', kinds)
        self.assertEqual(TO.bot_stops({'side': 'LONG', 'entry_price': 100,
                                       'ai_lock': {'armed': False, 'stop_pct': 0.5}}), [])
        sh = TO.bot_stops({'side': 'SHORT', 'entry_price': 100.0, 'ai_lock': {'armed': True, 'stop_pct': 0.4}})
        self.assertAlmostEqual(sh[0]['price'], 99.6)

    def test_ai_trail_applied_variant(self):
        p = {'side': 'LONG', 'entry_price': 100.0, 'ai_plan': {'risk_pct': 2.0},
             'ai_trail': {'applied': '1/0.5', 'v': {'1/0.5': {'on_t': 1, 'stop_r': 0.5}}}}
        st = TO.bot_stops(p)
        self.assertAlmostEqual(st[0]['price'], 101.0)
        self.assertEqual(TO.bot_stops(p, trail_on=False), [])

    def test_pos_view_falls_back_to_strategy_levels(self):
        pos = {'side': 'LONG', 'entry_price': 100.0, 'sl_price': 95.0, 'tp_price': 110.0, 'remaining_qty': 1.0}
        v = TO.pos_view(_TM(pos), 'BTCUSDT', 'paper')
        self.assertEqual((v['sl'], v['sl_src'], v['tp2'], v['tp2_src']), (95.0, 'strategy', 110.0, 'strategy'))
        pos2 = dict(pos, manual_sl=97.0)
        v2 = TO.pos_view(_TM(pos2), 'BTCUSDT', 'paper')
        self.assertEqual((v2['sl'], v2['sl_src']), (97.0, 'manual'))
        self.assertIn('stops', v2)

    def test_frontend_draws_bot_stops_and_pins_levels(self):
        s = _read('infosite/js/trade-panel.js')
        self.assertIn('(p.stops || []).forEach', s)
        self.assertIn('kind: "stop"', s)
        self.assertIn('kind: "lvl", lvl: r[2], book: p.book, price: v, pin: true', s)
        self.assertIn('strat ? "" :', s)          # стратегічний рівень не знімається ✕

    def test_sbr_off_is_not_computed(self):
        src = _read('web/info_portal.py')
        self.assertIn("sbr_on = sbr is None or bool(sbr)", src)
        self.assertIn("for t in (SBR_TFS if sbr_on else ()):", src)
        self.assertIn("if not sbr_on:\n        sbr, sbr_wait = [], False", src)
        ip = _ip()
        ip._want[('sbr', 'ETHUSDT', '4h')] = 1
        ip._want[('sbrlast', 'ETHUSDT', '1h')] = 1
        ip._want[('bars', 'ETHUSDT', '1h')] = 1
        ip.sbr_unwant('ETHUSDT')
        self.assertNotIn(('sbr', 'ETHUSDT', '4h'), ip._want)
        self.assertNotIn(('sbrlast', 'ETHUSDT', '1h'), ip._want)
        self.assertIn(('bars', 'ETHUSDT', '1h'), ip._want)
        ip._want.pop(('bars', 'ETHUSDT', '1h'), None)
        js = _read('infosite/js/app.js')
        self.assertIn('"&sbr=" + (IW.show_sbr ? 1 : 0)', js)
        self.assertIn('k === "show_sbr") { IW.sig = ""; loadCoin(false, true); }', js)

    def test_only_last_n_marks(self):
        ip = _ip()
        self.assertEqual(ip.SBR_SHOW, 10)
        js = _read('infosite/js/app.js')
        self.assertIn('var SBR_LAST = 10;', js)
        self.assertEqual(js.count('return out.slice(-SBR_LAST);'), 2)


if __name__ == '__main__':
    unittest.main()
