"""21.12: тумблер «🤖 бот контролює угоду» = супровід ШІ (раніше ШІ угоду
користувача не бачив) · тестові угоди по активах не в USD (GER40) · без смуг
50/50 FVG/VOB, коли обсягу немає · лінії угоди не живуть після її закриття ·
підписи об'єктів поза видимою частиною не малюються."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.abspath(__file__))
from detection import user_tm as U
from detection.trade_manager import TradeManager, stock_guard


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


class _TM:
    def __init__(self):
        self.calls = []
        self.logged = []

    def update_manual_mode(self, S, enabled, is_shadow=False):
        self.calls.append(('mm', S, enabled)); return {'ok': True}

    def set_ai_escort(self, S, on, is_shadow=False):
        self.calls.append(('esc', S, on, is_shadow)); return True

    def clear_manual_tps(self, S, is_shadow=False):
        return []

    def restore_manual_tps(self, S, is_shadow=False):
        return []

    def log(self, *a, **k):
        self.logged.append(a)


def test_bot_control_turns_on_ai_escort():
    t = _TM(); old = U.ensure
    U.ensure = lambda uid, email='': t
    try:
        assert U.hand_bot_control(1, 'x', 'btcusdt', 'paper', True)['ok']
        assert ('esc', 'BTCUSDT', True, True) in t.calls
        U.hand_bot_control(1, 'x', 'btcusdt', 'paper', False)
        assert ('esc', 'BTCUSDT', False, True) in t.calls
    finally:
        U.ensure = old


def test_escort_makes_trade_ai_owned():
    UT = U.UserTradeManager
    assert UT._ai_owned({'ai_escort': True})
    assert not UT._ai_owned({'ai_escort': True, 'manual_mode': True})
    assert not UT._ai_owned({'opened_by': 'manual → TERM'})
    assert TradeManager._ai_owned({'ai_escort': True})
    assert not TradeManager._ai_owned({'ai_escort': True, 'manual_mode': True})
    # рушій ШІ тягне бари і для угод користувачів на супроводі
    assert 'user_tm' in _src('detection/ai_signals.py').split('def _pro_prefetch_open')[1][:1400]


def test_non_usd_assets_are_paper_tradable():
    assert stock_guard('GER40.FX', 'paper', need_open=False) == ''
    assert stock_guard('USDJPY.FX', 'paper', need_open=False) == ''
    assert 'лише тестові' in stock_guard('GER40.FX', 'real')


def test_chart_ui_fixes():
    js = _src('infosite/js/app.js')
    assert 'vHas ? v.hi_pct : null' in js and 'zHas ? z.sell_pct : null' in js
    tp = _src('infosite/js/trade-panel.js')
    assert 'stFresh()' in tp and 'STALE_MS' in tp and 'pin-up' in tp and 'margin-top' in tp
    ct = _src('infosite/js/chart-tools.js')
    assert 'function chipVisible' in ct.split('function chipLayout')[1] and 'if(!chipVisible(c,W,H))return;' in ct


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
