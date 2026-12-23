"""🤖 24.12: тумблер «бот контролює» передає керування SL / TP боту."""
import test_autosl_chain  # noqa: F401  (стаби pybit)
import unittest
from detection import trade_manager as tmm


class T(unittest.TestCase):
    def test_hand_over_pure(self):
        p = {'manual_sl': 99.0, 'manual_sl_src': 'user', 'manual_tp': 110.0,
             'manual_tp_src': 'user', 'sl_cleared_by_user': False, 'pilot_tp_cleared': True}
        m = tmm.hand_over_levels(p, 'auto')
        self.assertEqual(m, ['SL', 'TP-2'])
        self.assertEqual(p['manual_sl_src'], 'auto')
        self.assertNotIn('pilot_tp_cleared', p)
        tmm.hand_over_levels(p, 'user')
        self.assertEqual(p['manual_sl_src'], 'user')

    def test_bot_can_move_sl_after_handover(self):
        TM = tmm.TradeManager
        tm = TM.__new__(TM)
        import threading
        tm._lock = threading.RLock()
        tm._positions = {'BTCUSDT': {'symbol': 'BTCUSDT', 'manual_sl': 99.0,
                                     'manual_sl_src': 'user'}}
        tm._shadow_positions = {}
        tm._persist_positions = lambda: None
        tm._persist_shadow_positions = lambda: None
        tm.set_ai_escort('BTCUSDT', True)
        p = tm._positions['BTCUSDT']
        self.assertTrue(p['ai_escort'])
        self.assertEqual(p['manual_sl_src'], 'auto')   # 23.12-замок більше не блокує бота
        tm.set_ai_escort('BTCUSDT', False)
        self.assertEqual(p['manual_sl_src'], 'user')

    def test_wired(self):
        src = open('detection/trade_manager.py', encoding='utf-8').read()
        i = src.index('def set_ai_escort')
        body = src[i:i + 1800]
        self.assertIn("hand_over_levels(pos, self.SRC_AUTO)", body)
        self.assertIn("hand_over_levels(pos, self.SRC_USER)", body)


if __name__ == '__main__':
    unittest.main()
