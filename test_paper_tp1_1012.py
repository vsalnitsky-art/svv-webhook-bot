"""🧪 10.12: часткове закриття (TP-1) тестової угоди ЯК НА БІРЖІ — лоти, реалізований
PnL частини, комісії, звільнена маржа, гаманець, фандинг, підсумок угоди, лог.

Дослівно: «Розрахуй алгоритм розрахунків при відпрацюванні тестових угод по TP1,
правильне зняття суми і відображення в розрахунках і в статистиці і відображення в
логах. Все так, як це зробила б біржа»."""
import os
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import test_autosl_chain as _tmb  # noqa: E402

TM = _tmb.TM
tm = sys.modules[TM.__module__]
_SRC = open(os.path.join(_HERE, 'detection', 'trade_manager.py'), encoding='utf-8').read()
_HTML = open(os.path.join(_HERE, 'templates', 'smart_money.html'), encoding='utf-8').read()

S = {'paper_sizing_mode': 'fixed', 'paper_deposit': 1000.0, 'paper_margin_usd': 100.0,
     'paper_leverage': 10, 'paper_fee_pct': 0.055, 'pilot_tp1_close_pct': 50}


def _ok(c, m):
    if not c:
        raise AssertionError(m)


def test_lot_floor_and_split():
    _ok(tm.lot_floor(188.84, 1, 1) == 188, 'крок 1 — ціла к-сть')
    _ok(tm.lot_floor(0.0567, 0.001) == 0.056, 'крок 0.001')
    _ok(tm.lot_floor(0.4, 1, 1) == 0, 'нижче мінімуму → 0')
    sp = tm.paper_part_split(189, 1.0, 50, 1, 1)                   # 94.5 → 94 лоти
    _ok(sp['close_coins'] == 94 and abs(sp['close_frac'] - 94 / 189) < 1e-12 and not sp['all'], sp)
    sp = tm.paper_part_split(3, 1.0, 50, 1, 1)                     # 1 закрито, лишилось 2
    _ok(sp['close_coins'] == 1 and not sp['all'], sp)
    sp = tm.paper_part_split(1, 1.0, 50, 1, 1)                     # 0.5 лоту — біржа не прийме
    _ok(sp['skip'], sp)
    sp = tm.paper_part_split(10, 0.3, 50, 1, 1)                    # залишок 3 → 1, лишилось 2 ≥ мін
    _ok(not sp['all'] and sp['close_coins'] == 1, sp)
    sp = tm.paper_part_split(10, 0.3, 50, 1, 2.5)                  # лишилось 2 < мін 2.5 → закрити весь
    _ok(sp['all'] and sp['close_coins'] == 3, sp)
    sp = tm.paper_part_split(10, 1.0, 50, 0, 0)                    # без кроку — точна частка
    _ok(sp['close_frac'] == 0.5, sp)


def test_funding_like_bybit():
    # ставка 0.01% · розрахунок о 1000 · позиція відкрита ДО нього
    r, at, st = tm.paper_funding_step({}, 0.0001, 1000, 900, 100)
    _ok(r is None and st.get('next_t') == 1000 and st.get('rate') == 0.0001 and not st.get('done'), 'перший погляд — лише запам’ятати')
    r, at, st = tm.paper_funding_step(st, 0.0002, 1000 + 28800, 1001, 100)
    _ok(r == 0.0001 and at == 1000 and st['next_t'] == 29800, 'розрахунок за ставкою ДО моменту')
    r, at, _ = tm.paper_funding_step({'next_t': 1000, 'rate': 0.0001}, 0.0, 29800, 1001, 1500)
    _ok(r is None, 'позицію відкрито ПІСЛЯ моменту — фандингу немає')
    _ok(abs(tm.paper_funding_cost('LONG', 10, 100, 0.0001) - 0.1) < 1e-12, 'LONG платить')
    _ok(abs(tm.paper_funding_cost('SHORT', 10, 100, 0.0001) + 0.1) < 1e-12, 'SHORT отримує')
    v = tm.paper_position_now('LONG', 100, 100, {'qty': 10, 'lev': 10, 'fee_pct': 0}, funding_usd=0.1)
    _ok(v['wallet_delta'] == -0.1 and v['net_usd'] == -0.1 and v['funding_usd'] == 0.1, v)


def _tm(lot=(1.0, 1.0)):
    t = TM.__new__(TM)
    t._lock = threading.RLock()
    t._settings = dict(S)
    t._shadow_closed = []
    t._closed_trades = []
    t._shadow_positions = {}
    t.bybit = type('B', (), {'get_lot_size': lambda self, s: {'qty_step': lot[0], 'min_qty': lot[1]}})()
    t._persist_shadow_positions = lambda: None
    t._notify = lambda *a, **k: None
    t.owner_uid = None
    return t


def test_tp1_partial_full_cycle_like_exchange():
    """LONG 189 монет @ 100 (×10) → TP-1 50% @ 110 → решта @ 105."""
    t = _tm()
    sz = {'qty': 189.0, 'lev': 10, 'fee_pct': 0.055, 'margin': 1890.0, 'notional': 18900.0, 'cash': 1000}
    pos = {'side': 'LONG', 'entry_price': 100.0, 'opened_at': 1, 'sz': sz, 'remaining_qty': 1.0}
    t._shadow_positions['XUSDT'] = pos
    TM._partial_close_shadow(t, 'XUSDT', 50, 110.0, 'manual_tp1')
    part = pos['paper_parts'][0]
    _ok(part['coins'] == 94 and abs(pos['remaining_qty'] - 95 / 189) < 1e-12, 'лоти як на біржі')
    _ok(abs(part['gross_usd'] - 940.0) < 1e-6, part)                         # 94 × (110 − 100)
    _ok(abs(part['fee_usd'] - 94 * 110 * 0.00055) < 1e-6, part)              # комісія виходу частини
    _ok(abs(part['margin_free_usd'] - 940.0) < 1e-6, part)                    # 94 × 100 / 10
    # відкрита позиція зараз (ціна 110): гаманець уже отримав частину
    v = tm.paper_position_now('LONG', 100, 110, sz, pos['remaining_qty'],
                              pos['paper_part_usd'], pos['paper_part_fees'])
    fee_in = 189 * 100 * 0.00055
    _ok(abs(v['wallet_delta'] - (940 - part['fee_usd'] - fee_in)) < 1e-3, v)
    _ok(abs(v['margin_usd'] - 95 * 100 / 10) < 1e-6 and abs(v['upnl_usd'] - 950) < 1e-6, v)
    # закриття решти @ 105 — підсумок = сума записів біржі
    pp = TM._paper_pnl(sz, 100, 105, 'LONG', pos['remaining_qty'], pos['paper_part_usd'],
                       pos['paper_part_fees'])
    gross = 940 + 95 * 5
    fees = fee_in + 94 * 110 * 0.00055 + 95 * 105 * 0.00055
    _ok(abs(pp['gross_usd'] - gross) < 1e-3 and abs(pp['fees_usd'] - fees) < 1e-3, pp)
    _ok(abs(pp['net_usd'] - (gross - fees)) < 1e-3, pp)
    _ok(abs(pp['move_pct'] - gross / 18900 * 100) < 1e-3, 'рух усієї позиції')


def test_close_record_combines_parts():
    _ok("'paper_parts': _parts or None" in _SRC and "'exit_pnl_pct'" in _SRC
        and "pnl_pct = float(_pp['move_pct'])" in _SRC, 'закритий запис = вся позиція')
    _ok("funding_usd=pos.get('paper_funding_usd', 0.0)" in _SRC, 'фандинг у підсумку і в рахунку')
    _ok('self._paper_funding_tick(symbol, pos)' in _SRC, 'фандинг на кожному тіку paper-монітора')
    _ok('реалізовано' in _SRC and 'маржа звільнено' in _SRC, 'лог частини як на біржі')
    _ok("'total_funding_usd'" in _SRC, 'фандинг у статистиці')
    _ok('function _paperPartsTip' in _HTML and 'total_funding_usd' in _HTML, 'показ на сторінці')


def test_real_partial_rounds_to_lot():
    i = _SRC.index('    def _partial_close(self, symbol: str, pct: float')
    body = _SRC[i:i + 2000]
    _ok('paper_part_split(' in body and "close_qty = sp['close_coins']" in body,
        'реальне часткове закриття — ціла к-сть лотів')


def test_closed_stats_funding():
    st = tm.closed_stats([{'pnl_pct': 1, 'paper_result': {'net_usd': 5, 'funding_usd': 0.3}},
                          {'pnl_pct': -1, 'paper_result': {'net_usd': -2, 'funding_usd': -0.1}}])
    _ok(abs(st['total_funding_usd'] - 0.2) < 1e-9, st)


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f(); print('OK', k)
            except Exception:
                fails += 1
                import traceback; traceback.print_exc(); print('FAIL', k)
    sys.exit(1 if fails else 0)
