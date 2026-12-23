"""24.12: PnL тестової угоди — нетто = брутто − комісії − фандінг; фандінг видно в комірці й підказці."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_autosl_chain as _tmb  # noqa: F401  (стаби pybit тощо)
from detection.trade_manager import paper_position_now

R = os.path.dirname(os.path.abspath(__file__))
def _r(p): return open(os.path.join(R, p), encoding='utf-8').read()


class T(unittest.TestCase):
    def test_screenshot_numbers(self):
        # SHORT 40.80 -> 40.16, маржа $100 ×20, комісія 0.055%, фандінг сплачено $7.34
        sz = {'qty': 2000 / 40.8, 'lev': 20, 'fee_pct': 0.055}
        v = paper_position_now('SHORT', 40.8, 40.16, sz, funding_usd=7.34)
        self.assertAlmostEqual(v['gross_usd'], 31.37, places=1)
        self.assertAlmostEqual(v['fees_usd'], 2.2, places=1)
        self.assertAlmostEqual(v['net_usd'], 21.83, places=1)
        self.assertAlmostEqual(v['roi_pct'], 21.83, places=1)
        self.assertEqual(v['funding_usd'], 7.34)

    def test_funding_shown(self):
        s = _r('templates/smart_money.html')
        self.assertIn('Фандінг: ${', s)
        self.assertIn('· фандінг', s)
        a = _r('infosite/js/app.js')
        self.assertIn('"\\nФандінг: "', a)
        self.assertIn('pp-fund', a)
        self.assertIn('"фандінг":"funding"', _r('infosite/js/i18n-ui.js'))


if __name__ == '__main__':
    unittest.main()
