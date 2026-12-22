"""22.12: QM НЕ за трендом — не використовуємо і не інформуємо (ні лог, ні TG, ні тест,
ні таблиця бота) · смуга прокрутки таблиць інфосайту не блимає на мікро-переповненні."""
import os
import sys
import importlib.util

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location('qm2212', os.path.join(ROOT, 'detection', 'quasimodo.py'))
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)


def _eng(trend):
    logs, tgs, papers, trades = [], [], [], []
    e = qm.QmEngine(db=None, md=None, get_universe=lambda: {}, notify=lambda t: tgs.append(t),
                    trade=lambda *a: trades.append(a) or 'opened',
                    log=lambda *a, **k: logs.append(a), paper=lambda *a: papers.append(a) or 'opened',
                    trend=lambda: trend)
    e._settings = qm.settings_norm({'tg': True, 'trade': True, 'paper': True, 'entry_mode': 'signal',
                                    'min_score': 0, 'learn_gate': False, 'btc_gate': False})
    return e, logs, tgs, papers, trades


D = {'side': 'LONG', 'score': 90, 'grade': 'A', 'entry': 100.0, 'sl': 98.0, 'tp1': 104.0,
     'tgt': 104.0, 'rr1': 2.0, 'stage': 'signal', 'key': 'k1', 'qml': 100.0}


def test_against_trend_is_silent():
    for tr in ('SHORT', 'FLAT', None):
        e, logs, tgs, papers, trades = _eng(tr)
        rec = {}
        e._signal('XUSDT', 'wl', dict(D), rec)
        assert not logs and not tgs and not papers and not trades, (tr, logs, tgs)
        assert rec.get('acted') == 'trend'


def test_with_trend_goes_on():
    e, logs, tgs, papers, trades = _eng('LONG')
    e._signal('XUSDT', 'wl', dict(D), {})
    assert logs and tgs and trades


def test_bot_table_hides_counter_trend_and_rail_threshold():
    html = open(os.path.join(ROOT, 'templates/smart_money.html'), encoding='utf-8').read()
    i = html.index('function _qmVisible(')
    assert 'r.trend_block' in html[i:i + 600]
    ui = open(os.path.join(ROOT, 'infosite/js/ui.js'), encoding='utf-8').read()
    assert 'TABLE_RAIL_MIN = 16' in ui and 'max < TABLE_RAIL_MIN' in ui


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
