"""🎚 21.12: діапазон Score SBR 4H (деф. 70…100) і дія діапазонів на ВЕСЬ алгоритм SBR."""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import sbr_signals as sb


def _sig(t, side, score):
    return {'t': t, 'close_t': t + 1, 'side': side, 'score': score, 'trigger': 1.0, 'sl': 1.1, 'n': 1}


def test_defaults_and_ranges():
    assert sb.DEFAULT_SETTINGS['score_4h_min'] == 70.0 and sb.DEFAULT_SETTINGS['score_4h_max'] == 100.0
    assert sb.score_range_of({}, '4h') == (70.0, 100.0)
    assert sb.score_range_of({}, '1h') == (0.0, 100.0)
    assert sb.score_range_of({'score_4h_min': 95, 'score_4h_max': 80}, '4h') == (80.0, 95.0)
    assert not sb.score_ok('4h', 65, {})
    assert sb.score_ok('4h', 70, {}) and sb.score_ok('4h', 100, {})
    assert sb.score_ok('15m', 10, {})          # інші TF — без діапазону
    assert not sb.score_ok('1h', 80, {'score_1h_min': 90})


def test_snap_view_drops_out_of_range_signals():
    snap = {'closed_t': 300, 'tail': [_sig(100, 'LONG', 90), _sig(300, 'SHORT', 55)]}
    v = sb.snap_view(snap, '4h', {})
    assert v['last']['side'] == 'LONG' and len(v['tail']) == 1
    assert not sb.is_fresh(v)                  # свіжий SHORT 55 — не сигнал
    assert snap['last'] if 'last' in snap else True   # оригінал не змінено
    assert len(snap['tail']) == 2


def _engine(state, settings=None):
    e = sb.SbrEngine.__new__(sb.SbrEngine)
    import threading
    e._lock = threading.Lock()
    st = dict(sb.DEFAULT_SETTINGS)
    st.update({'tg_symbols': [], 'tg_sym_tfs': {}, 'alarm_tfs': [], 'tg_tfs': ['1h', '4h']})
    st.update(settings or {})
    e._settings = st
    e._state = state
    return e


def test_book_rows_and_snaps_honour_range():
    state = {'BTCUSDT': {'4h': {'closed_t': 300, 'price': 1.0,
                                'tail': [_sig(100, 'LONG', 92), _sig(300, 'SHORT', 50)],
                                'last': _sig(300, 'SHORT', 50)}}}
    e = _engine(state)
    r = e.rows()['BTCUSDT']
    assert r['combo']['side'] == 'LONG'        # SHORT 50 поза 70…100 — ніби не було
    assert e.snaps('BTCUSDT')['4h']['last']['side'] == 'LONG'
    e2 = _engine(state, {'score_4h_min': 0})
    assert e2.rows()['BTCUSDT']['combo']['side'] == 'SHORT'


def test_exit_rule_reads_filtered_snaps():
    from detection.trade_manager import TradeManager
    state = {'X': {'4h': {'closed_t': 300, 'tail': [_sig(300, 'SHORT', 50)], 'last': _sig(300, 'SHORT', 50)}}}
    e = _engine(state)
    hit = TradeManager.sbr_exit_hit('LONG', 0, e.snaps('X'), ('4h',))
    assert hit is None                         # слабкий протилежний 4H угоду не закриває


def test_ui_and_route_carry_4h_range():
    root = os.path.dirname(os.path.abspath(__file__))
    html = open(os.path.join(root, 'templates/smart_money.html'), encoding='utf-8').read()
    assert 'sbr-s4h-min' in html and 'sbr-s4h-max' in html and 'SBR 4H Score' in html
    fa = open(os.path.join(root, 'web/flask_app.py'), encoding='utf-8').read()
    assert "'score_4h_min', 'score_4h_max'" in fa
    ip = open(os.path.join(root, 'web/info_portal.py'), encoding='utf-8').read()
    assert 'def sbr_score_filter' in ip and ip.count('sbr_score_filter(') >= 3


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_') and callable(f):
            f(); print('ok', n)
