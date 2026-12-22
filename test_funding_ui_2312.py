"""💰 23.12 (друга правка): таблиця Funding на інфосайті — етапи як у QM,
фандінг смугою, бал як VSV Score, графіки по кліку, пояснення замість «—»."""
import os, re, subprocess, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()


def _fn(name):
    a = APP.index('function ' + name + '(')
    b = APP.index('\n  function ', a + 10)
    return APP[a:b]


class T(unittest.TestCase):
    def test_rows_carry_chart_and_score_parts(self):
        import importlib.util
        sp = importlib.util.spec_from_file_location('_t_ip_ui23', os.path.join(ROOT, 'web', 'info_portal.py'))
        ip = importlib.util.module_from_spec(sp); sp.loader.exec_module(ip)
        rows = ip.fund_rows([{'symbol': 'BMTUSDT', 'stage': 'pre', 'm': {'rate': -2.5, 'f_1h': -0.04},
                              'sc': {'score': 72, 'band': 'помірний', 'parts': {'oi': 0.6}, 'missing': ['liq']},
                              'spark': [[1, -1, 2, 3]] * 200, 'f0_t': 5, 'fmax_t': 6}])
        r = rows[0]
        self.assertEqual(r['parts'], {'oi': 0.6}); self.assertEqual(r['missing'], ['liq'])
        self.assertEqual(r['f_1h'], -0.04); self.assertEqual(len(r['spark']), 97)
        self.assertEqual((r['f0_t'], r['fmax_t']), (5, 6))

    def test_stage_cells_like_qm_and_score_like_vsv(self):
        self.assertIn('qm-steps fnd-steps', _fn('fndSteps'))
        self.assertIn('rec-score-ring', _fn('fndScore'))
        self.assertIn('fnd-fund-bar', _fn('fndFund'))

    def test_no_dash_placeholders(self):
        row = _fn('fndRow')
        self.assertNotIn('"—"', row)
        self.assertIn('fndWinTxt', row)
        self.assertIn('FND_WAIT', _fn('fndEntry'))
        for k in ('watch', 'accum', 'pre', 'brk', 'pull'):
            self.assertIn(k + ':', APP[APP.index('var FND_WAIT'):APP.index('function fndEntry')])

    def test_no_row_title_and_click_opens_charts(self):
        row = _fn('fndRow')
        self.assertNotIn('Подвійний клік — відкрити на графіку', row)
        self.assertIn('fndCharts(r)', row)
        self.assertIn('FND.open.has(S)', APP)
        self.assertIn('clearTimeout(fndClickT)', APP)

    def test_duration_in_hours(self):
        r = subprocess.run(['node', '-e', "const s=require('fs').readFileSync(process.argv[1],'utf8');const i=s.indexOf('function fndDur');eval(s.slice(i,s.indexOf('function fndWin',i)));console.log([fndDur(3900),fndDur(7200),fndDur(2520)].join('|'))",
                            os.path.join(ROOT, 'infosite/js/app.js')], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), '1 год 5 хв|2 год|42 хв')
        h = open(os.path.join(ROOT, 'templates/smart_money.html'), encoding='utf-8').read()
        self.assertIn('function _fwDur(sec)', h)
        self.assertNotIn("Math.round(sp / 60)}хв", h)

    def test_script_parses(self):
        for f in ('infosite/js/app.js', 'infosite/js/i18n-ui.js', 'infosite/js/demo.js'):
            r = subprocess.run(['node', '--check', os.path.join(ROOT, f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
