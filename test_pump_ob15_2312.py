"""🎢 Пампометр + 🛑 SL ШІ лише за OB 15m (23.12)."""
import ast, math, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _ilu


def _load(name, rel):
    sp = _ilu.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), rel))
    m = _ilu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


pp = _load('pump_phase_t', 'detection/pump_phase.py')

H = 3600


def bar(t, o, h, l, c, v):
    return {'t': int(t * 1000), 'o': o, 'h': h, 'l': l, 'p': c, 'v': v}


def prepump_bars(n=300, now=1_000_000 * H):
    out, t0 = [], now - n * H
    for i in range(n):
        if i < n - 40:      # шумний ринок
            c = 100 + 3 * math.sin(i / 3.0)
            out.append(bar(t0 + i * H, c, c + 1.5, c - 1.5, c, 1000))
        else:               # стиснення під верхом, вищі мінімуми, обсяг росте
            k = i - (n - 40)
            lo = 99.0 + k * 0.03
            c = 100.4 + k * 0.01
            out.append(bar(t0 + i * H, c - 0.1, 100.8, lo, c, 1000 + (2500 if k > 33 else 300)))
    return out, now


def pump_bars(n=300, now=1_000_000 * H):
    out, t0 = [], now - n * H
    for i in range(n):
        if i < n - 30:
            c = 100 + math.sin(i / 2.0)
            out.append(bar(t0 + i * H, c, c + 1, c - 1, c, 1000))
        elif i < n - 3:
            k = i - (n - 30)
            c = 100 * (1.012 ** k)
            out.append(bar(t0 + i * H, c / 1.012, c * 1.002, c / 1.013, c, 1500))
        else:
            k = i - (n - 3)
            top = 100 * (1.012 ** 27)
            # кульмінація з довгим верхнім ґнотом і слабшим тілом
            out.append(bar(t0 + i * H, top, top * 1.04, top * 0.995, top * (1.002 - k * 0.002), 9000 if k == 0 else 2000))
    return out, now


class PumpTests(unittest.TestCase):
    def test_prepump_scores_before_breakout(self):
        b1, now = prepump_bars()
        r = pp.prepump(pp.closed(b1, H, now + H))
        self.assertIsNotNone(r)
        self.assertGreaterEqual(r['score'], 50, r)
        self.assertLess(r['move'], pp.PRE_MAX_MOVE_PCT)

    def test_exhaustion_at_peak(self):
        b1, now = pump_bars()
        r = pp.exhaustion(b1, [])
        self.assertTrue(r['pumped'])
        self.assertGreaterEqual(r['move'], pp.PUMP_MIN_PCT)
        self.assertGreaterEqual(r['score'], 50, r)
        self.assertEqual(pp.classify(b1, [])['stage'], 'exhaust')

    def test_step_first_sight_is_quiet_then_signals(self):
        st, ev = pp.step(None, {'stage': 'pre', 'pre': 80}, 100)
        self.assertEqual(ev, [])                 # перший показ — тиха база
        st, ev = pp.step(st, {'stage': 'exhaust', 'exh': 80, 'price': 1.0}, 200)
        self.assertEqual([e['stage'] for e in ev], ['exhaust'])
        st, ev = pp.step(st, {'stage': 'pump'}, 300)
        self.assertEqual(st['stage'], 'exhaust')   # назад не йдемо
        st2, ev = pp.step(dict(st, stage='calm', times={}), {'stage': 'pre', 'pre': 40}, 400)
        self.assertEqual(ev, [])                   # нижче порогу — без сигналу

    def test_outcome_shadow(self):
        sig = {'stage': 'pre', 't': 0, 'price': 100}
        up = [bar(H, 100, 106, 99, 105, 1)]
        dn = [bar(H, 100, 101, 96, 97, 1)]
        self.assertEqual(pp.outcome(sig, up, 2 * H), 'win')
        self.assertEqual(pp.outcome(sig, dn, 2 * H), 'loss')
        ex = {'stage': 'exhaust', 't': 0, 'price': 100}
        self.assertEqual(pp.outcome(ex, dn, 2 * H), 'win')

    def test_engine_sends_personal_and_never_trades(self):
        sent = []
        b1, now = pump_bars()
        eng = pp.PumpRadar(fetch=lambda S, tf, n: b1 if tf == '1h' else [],
                           universe=lambda s: ['AAAUSDT'], send=lambda xs: sent.extend(xs) or len(xs),
                           subscribers=lambda: ['42'])
        eng._rows['AAAUSDT'] = {'stage': 'pump', 'times': {}}
        eng.tick(now + 60, force=True)
        self.assertTrue(sent and sent[0][0] == '42' and 'ВИСНАЖЕННЯ' in sent[0][1])
        self.assertEqual(eng.state(now)['rows'][0]['stage'], 'exhaust')
        src = open(pp.__file__, encoding='utf-8').read()
        for bad in ('on_signal', 'manual_open', '_open(', 'notify_category'):
            self.assertNotIn(bad, src)

    def test_only_funding_monitor_coins(self):
        """Уточнення 23.12: Пампометр працює ЛИШЕ з монетами Funding-монітора."""
        src = open(pp.__file__, encoding='utf-8').read()
        body = src[src.index('def _default_universe'):src.index('def _default_send')]
        self.assertIn('get_funding_watch', body)
        self.assertNotIn('get_watchlist', body)
        self.assertNotIn('spring_scan', body)
        fw = open('detection/funding_watch.py', encoding='utf-8').read()
        self.assertIn('def symbols(self)', fw)
        eng = pp.PumpRadar(fetch=lambda *a: [], universe=lambda s: [], send=lambda x: 0, subscribers=lambda: [])
        eng._rows['XUSDT'] = {'stage': 'pre', 'times': {'pre': 1}, 'last': {'pre': 70}, 'pre_parts': [('vol', 20, 'обсяг')]}
        v = eng.view(['XUSDT'])
        self.assertEqual(v['XUSDT']['stage'], 'pre')
        self.assertEqual(v['XUSDT']['parts'], ['обсяг'])

    def test_wiring(self):
        ip = open('web/info_portal.py', encoding='utf-8').read()
        self.assertIn("SIG_KINDS = ('vsv', 'qm', 'rdy')", ip)     # окремого джерела PUMP немає
        self.assertIn("r['pump'] = pv.get(r['symbol'])", ip)
        au = open('web/auth.py', encoding='utf-8').read()
        self.assertIn("'notify_pump'", au)
        self.assertIn('def info_pump_subscribers', au)
        ap = open('web/admin_pages.py', encoding='utf-8').read()
        self.assertIn('id="npump"', ap)
        js = open('infosite/js/app.js', encoding='utf-8').read()
        self.assertIn('var SIG_KINDS = ["rdy", "qm", "vsv"];', js)
        self.assertIn('"<td>" + fndPump(r.pump) + "</td>"', js)
        html = open('infosite/index.html', encoding='utf-8').read()
        self.assertNotIn('pmp-card', html)
        self.assertIn('>Фаза імпульсу</th>', html)
        fa = open('web/flask_app.py', encoding='utf-8').read()
        self.assertIn("init_pump_radar", fa)
        self.assertIn("r['pump'] = pv.get(r['symbol'])", fa)
        sm = open('templates/smart_money.html', encoding='utf-8').read()
        self.assertIn('${_fwPumpCell(r.pump)}', sm)
        head = sm[sm.index('id="fw-table"'):sm.index('id="fw-tbody"')]
        self.assertEqual(head.count('<col '), head.count('<th>') + head.count('<th '))


class Ob15Tests(unittest.TestCase):
    def setUp(self):
        import test_ai_brain as TB
        self.a = TB.L.A if hasattr(TB.L, 'A') else __import__('test_ai_struct_sl_0712').A

    def test_plan_is_exactly_the_ob_level(self):
        p, why = self.a.ob15_plan('LONG', 100.0, {}, 99.0, {'sl_min_pct': 0.8, 'sl_max_pct': 2.0})
        self.assertEqual(why, '')
        self.assertAlmostEqual(p['stop'], 99.0)          # мінімум 0.8% НЕ відсуває
        self.assertEqual(p['stop_src'], 'ob15')
        self.assertIn('OB 15m', p['stop_label'])

    def test_no_ob_or_too_far_means_no_trade(self):
        self.assertIsNone(self.a.ob15_plan('LONG', 100.0, {}, None, {})[0])
        self.assertIsNone(self.a.ob15_plan('SHORT', 100.0, {}, 99.0, {})[0])   # не з того боку
        p, why = self.a.ob15_plan('LONG', 100.0, {}, 96.0, {'sl_max_pct': 2.0})
        self.assertIsNone(p)
        self.assertIn('стелю', why)

    def test_default_on_and_only_15m(self):
        self.assertTrue(self.a.AI_DEFAULTS['sl_ob15_only'])
        src = open(self.a.__file__, encoding='utf-8').read()
        self.assertIn("self._ai_ob_stop(S, side, px0, tfs=('15m',))", src)

    def test_guard_label_check(self):
        tm = open('detection/trade_manager.py', encoding='utf-8').read()
        self.assertIn('def _ai_sl_ob15_guard', tm)
        tree = ast.parse(tm)
        fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_ai_sl_ob15_guard'][0]
        body = ast.unparse(fn)
        self.assertNotIn('sl_fallback_pct', body)          # жодного «% від входу»
        self.assertIn("tfs=('15m',)", body)


if __name__ == '__main__':
    unittest.main()
