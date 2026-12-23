"""24.12: автоматичні зміни SL / TP видно в колонках — джерело рівня + діючий стоп бота."""
import os, re, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_autosl_chain as _tmb  # noqa: F401  (stub pybit)
from detection.term_orders import levels_view

R = os.path.dirname(os.path.abspath(__file__))


class T(unittest.TestCase):
    def test_lock_stop_tighter_than_manual_sl(self):
        # кейс зі скріна: SHORT 40.80, Manual SL 41.1951 (бот), фіксація +0.96%
        p = {'side': 'SHORT', 'entry_price': 40.8, 'manual_sl': 41.1951, 'manual_sl_src': 'auto',
             'manual_sl_tf': '15M', 'ai_lock': {'armed': True, 'stop_pct': 0.96}}
        v = levels_view(p)
        self.assertEqual(v['sl']['src'], 'auto')
        self.assertEqual(v['stop']['src'], 'lock')
        self.assertAlmostEqual(v['stop']['px'], 40.8 * (1 - 0.0096), places=6)
        self.assertAlmostEqual(v['stop']['pct'], 0.96, places=3)

    def test_no_stop_line_when_manual_is_tighter(self):
        p = {'side': 'LONG', 'entry_price': 100, 'manual_sl': 101.0, 'manual_sl_src': 'user',
             'ai_lock': {'armed': True, 'stop_pct': 0.5}}
        v = levels_view(p)
        self.assertEqual(v['sl']['src'], 'user')
        self.assertNotIn('stop', v)

    def test_breakeven_and_tp_sources(self):
        p = {'side': 'LONG', 'entry_price': 100, 'manual_sl': 100.12, 'manual_sl_src': 'auto',
             'sl_breakeven': True, 'manual_tp1': 102, 'manual_tp1_src': 'auto', 'manual_tp': 105,
             'manual_tp_src': 'user'}
        v = levels_view(p)
        self.assertEqual(v['sl']['src'], 'be')
        self.assertEqual(v['tp1']['src'], 'auto')
        self.assertEqual(v['tp2']['src'], 'user')

    def test_strategy_levels_when_no_manual(self):
        v = levels_view({'side': 'SHORT', 'entry_price': 10, 'sl_price': 10.3, 'tp_price': 9.5})
        self.assertEqual(v['sl']['src'], 'strategy')
        self.assertEqual(v['tp2']['src'], 'strategy')

    def test_wired_everywhere(self):
        ip = open(os.path.join(R, 'web/info_portal.py'), encoding='utf-8').read()
        fa = open(os.path.join(R, 'web/flask_app.py'), encoding='utf-8').read()
        js = open(os.path.join(R, 'infosite/js/app.js'), encoding='utf-8').read()
        sm = open(os.path.join(R, 'templates/smart_money.html'), encoding='utf-8').read()
        self.assertIn("out['lvl'] = _lv(p)", ip)
        self.assertIn("pos['lvl'] = _lvv(pos)", fa)
        for k in ('function lvlTag', 'function lvlStopLine', 'lvs-'):
            self.assertIn(k, js)
        self.assertIn('${_lvStopLine(p)}', sm)
        i18n = open(os.path.join(R, 'infosite/js/i18n-ui.js'), encoding='utf-8').read()
        self.assertIn('"фіксація":"profit lock"', i18n.replace(': ', ':'))


if __name__ == '__main__':
    unittest.main()
