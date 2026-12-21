"""21.12: тінь виходу ШІ 24 год · архів QM по монеті (уся історія на графіку) ·
вікно «Ордер» як у TradingView · угода ШІ в мінусі — лише по SL."""
import os, sys, types, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qm_vob_entry_0912 as qv

qm = qv.qm
ROOT = os.path.dirname(os.path.abspath(__file__))


def _read(p): return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _ip():
    import importlib.util
    sp = importlib.util.spec_from_file_location('_ip2112h', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


class T(unittest.TestCase):
    # 1. тінь виходу — 24 год
    def test_exit_horizon_24h(self):
        from detection import ai_selflearn, ai_memory
        self.assertEqual(ai_selflearn.EXIT_HORIZON_SEC, 24 * 3600)
        self.assertEqual(ai_memory.EXIT_HORIZON_SEC, 24 * 3600)

    # 2. архів QM
    def test_arch_record_from_mss_and_no_regress(self):
        d = qv._d(stage='potential'); d['times'] = {'potential': 1}
        self.assertIsNone(qm.arch_record(d, 100))                  # до MSS — ще не QM
        d2 = qv._d(stage='retest')
        r = qm.arch_record(d2, 100)
        self.assertEqual(r['stage'], 'retest'); self.assertEqual(r['first'], 100)
        r2 = qm.arch_record(dict(d2, stage='mss'), 200, r)
        self.assertEqual(r2['stage'], 'retest')                    # етап не відкочується
        r3 = qm.arch_record(d2, 300, r2, entry={'entry': 104, 'sl': 111})
        self.assertEqual(r3['stage'], 'signal'); self.assertEqual(r3['entry']['entry'], 104)
        r4 = qm.arch_record(dict(d2, why='head'), 400, r3, ended=400)
        self.assertEqual(r4['entry']['entry'], 104); self.assertEqual(r4['ended'], 400)

    def test_arch_prune_caps(self):
        now = 10 * 86400 * 10
        rows = [{'key': str(i), 'side': 'LONG', 'first': i, 'upd': now} for i in range(qm.ARCH_PER + 5)]
        old = [{'key': 'o', 'side': 'LONG', 'first': 1, 'upd': now - (qm.ARCH_DAYS + 1) * 86400}]
        out = qm.arch_prune({'A': rows, 'B': old}, now)
        self.assertEqual(len(out['A']), qm.ARCH_PER)
        self.assertEqual(out['A'][-1]['key'], str(qm.ARCH_PER + 4))
        self.assertNotIn('B', out)

    def test_engine_archives_entry(self):
        papers = []
        eng = qv._engine(papers)
        eng._btc_bias = 1
        eng._track = {'XUSDT': {'src': 'wl', 'SHORT': qv._d()}}
        eng._vob_params = lambda: dict(qm.VOB_PARAMS, swing_length=8)
        eng._vob_obs = lambda S, p: (qv._obs('Bear', 10_000), 104.0)
        self.assertEqual(eng.entry_scan(20_000), 1)
        ar = eng.archive('xusdt')
        self.assertEqual(len(ar), 1)
        self.assertEqual(ar[0]['stage'], 'signal'); self.assertEqual(ar[0]['entry']['entry'], 104.0)
        self.assertTrue(eng._arch_dirty)

    def test_engine_end_archives_reason(self):
        eng = qv._engine([])
        d = dict(qv._d(stage='retest'), S='YUSDT', why='head', why_ua='тінь за головою')
        with eng._lock:
            eng._end(d, 500)
        ar = eng.archive('YUSDT')
        self.assertEqual(ar[0]['why'], 'head'); self.assertEqual(ar[0]['ended'], 500)

    def test_map_payload_history_dedup(self):
        ip = _ip()
        rec = qm.arch_record(qv._d(stage='retest'), 100, entry={'t': 150, 'entry': 104, 'sl': 111, 'tp1': 95})
        rec2 = dict(rec, key='SHORT|200')
        fake = types.SimpleNamespace(
            state=lambda: {'settings': {'tf': '1h'}, 'rows': [dict(qv._d(stage='retest'), symbol='XUSDT')]},
            archive=lambda S: [rec, rec2])
        mod = types.ModuleType('detection.quasimodo'); mod.get_qm_engine = lambda: fake
        old = sys.modules.get('detection.quasimodo'); sys.modules['detection.quasimodo'] = mod
        try:
            out = ip.qm_map_payload('XUSDT', hist=True, now=1000)
            out0 = ip.qm_map_payload('XUSDT', hist=False, now=1000)
        finally:
            if old is not None:
                sys.modules['detection.quasimodo'] = old
            else:
                sys.modules.pop('detection.quasimodo', None)
        srcs = [(m['key'], m['src']) for m in out['maps']]
        self.assertIn(('SHORT|100', 'pattern'), srcs)          # живий патерн сильніший за архів
        self.assertIn(('SHORT|200', 'arch'), srcs)
        self.assertEqual(len(out['maps']), 2)
        self.assertNotIn('arch', [m['src'] for m in out0['maps']])
        a2 = [m for m in out['maps'] if m['key'] == 'SHORT|200'][0]
        self.assertEqual(a2['plan']['entry'], 104); self.assertTrue(a2['entered'])

    def test_frontend_history_and_dock(self):
        app = _read('infosite/js/app.js')
        self.assertIn('qm-map?hist=1', app)
        self.assertIn('function qmMapDrawAll', app)
        self.assertIn('"show_qm"', app[app.index('var EPHEMERAL_LAYERS'):][:120])   # вимкнено за замовчуванням
        css = _read('infosite/css/style.css')
        self.assertIn('.iw-box.dock-r{padding-right:var(--dock-w)}', css)
        cp = _read('infosite/js/chart-pro.js')
        self.assertIn('function dockSync', cp); self.assertIn('closeTicket: closeOrderTicket', cp)
        tp = _read('infosite/js/trade-panel.js')
        self.assertIn('VSV_PRO.closeTicket()', tp)
        self.assertIn('window.VSV_TRADE.close()', cp)

    # 4. у мінусі — лише SL
    def test_loss_gate_sl_only(self):
        from detection import ai_brain as B
        ok, why = B.loss_gate('false_start', -0.5, True, True)
        self.assertFalse(ok); self.assertIn('лише SL', why)
        self.assertEqual(B.loss_gate('close', 0.4, True, True), (True, ''))
        self.assertTrue(B.loss_gate('false_start', -0.5, True, False)[0])   # стара поведінка
        self.assertFalse(B.loss_gate('close', -0.5, True, False)[0])

    def test_setting_default_on(self):
        from detection import ai_signals as A
        self.assertTrue(A.AI_DEFAULTS['loss_sl_only'])
        self.assertTrue(A.ai_settings_norm({})['loss_sl_only'])
        self.assertFalse(A.ai_settings_norm({'loss_sl_only': False})['loss_sl_only'])
        tpl = _read('templates/smart_money.html')
        self.assertIn('id="aip-loss-sl"', tpl); self.assertIn("loss_sl_only: !!(g('aip-loss-sl')", tpl)

    def test_sl_guard_sets_ob_stop(self):
        from detection import ai_signals as A
        from detection.trade_manager import TradeManager as TM
        calls = []

        class Eng:
            def _ai_ob_stop(self, S, side, px): return 98.0, 'OB 15m'

        st = types.SimpleNamespace(
            _exit_key=TM._exit_key, _sl_cleared_by_user=TM._sl_cleared_by_user,
            AI_SL_GUARD_GAP=300.0,
            update_manual_sl_tp=lambda S, **k: calls.append((S, k)) or {'ok': True})
        old_e, old_s = A.get_ai_engine, A.ai_settings_now
        A.get_ai_engine = lambda: Eng()
        A.ai_settings_now = lambda: dict(A.AI_DEFAULTS)
        try:
            pos = {'side': 'LONG', 'entry_price': 100.0, 'ai_sl_off': True}
            TM._ai_sl_guard(st, 'XUSDT', pos, 99.5, True)
            self.assertEqual(calls[0][1]['manual_sl'], 98.0)
            self.assertEqual(calls[0][1]['origin'], 'auto')
            self.assertIn('OB 15m', calls[0][1]['origin_label'])
            TM._ai_sl_guard(st, 'XUSDT', pos, 99.5, True)
            self.assertEqual(len(calls), 1)                          # не частіше раз на 5 хв
            TM._ai_sl_guard(st, 'ZUSDT', {'side': 'LONG', 'entry_price': 100.0, 'manual_sl': 97}, 99, True)
            self.assertEqual(len(calls), 1)                          # SL є — не чіпаємо
            # ціна вже за OB-рівнем → гарантія % від ціни
            TM._ai_sl_guard(st, 'WUSDT', {'side': 'LONG', 'entry_price': 100.0}, 97.0, True)
            self.assertLess(calls[-1][1]['manual_sl'], 97.0)
            A.ai_settings_now = lambda: dict(A.AI_DEFAULTS, loss_sl_only=False)
            TM._ai_sl_guard(st, 'VUSDT', {'side': 'LONG', 'entry_price': 100.0}, 99.5, True)
            self.assertEqual(len(calls), 2)                          # вимкнено — не ставимо
        finally:
            A.get_ai_engine, A.ai_settings_now = old_e, old_s


if __name__ == '__main__':
    unittest.main()
