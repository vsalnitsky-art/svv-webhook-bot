"""🧪 07.12: закриті paper-угоди з помилковою комісією 0.6% перераховуються
за тарифом Bybit; таблиця закритих показує НЕТТО (те саме, що W/L панелі)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import trade_manager as tm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _rec(move_pct=0.41, fee=0.6, margin=28.0, lev=20):
    notional = margin * lev
    gross = notional * move_pct / 100
    fees = notional * fee / 100 * 2
    return {
        'symbol': 'XAGUSDT', 'side': 'SHORT', 'pnl_pct': move_pct,
        'paper_sizing': {'fee_pct': fee, 'notional': notional, 'margin': margin,
                         'cash': 1000.0, 'lev': lev},
        'paper_result': {'gross_usd': gross, 'fees_usd': fees,
                         'net_usd': gross - fees},
    }


def test_old_fee_is_recomputed():
    c = _rec()
    assert c['paper_result']['net_usd'] < 0          # +0.41% руху був «збитком»
    assert tm.paper_closed_fee_fix(c) is True
    pr = c['paper_result']
    notional = 28.0 * 20
    assert abs(pr['fees_usd'] - notional * 0.055 / 100 * 2) < 1e-3
    assert pr['net_usd'] > 0
    assert abs(pr['roi_margin_pct'] - pr['net_usd'] / 28.0 * 100) < 0.01
    assert c['paper_sizing']['fee_pct'] == tm.FEE_PCT_BYBIT
    assert tm.paper_closed_fee_fix(c) is False       # вдруге не чіпає


def test_sane_fee_untouched():
    c = _rec(fee=0.055)
    before = dict(c['paper_result'])
    assert tm.paper_closed_fee_fix(c) is False
    assert c['paper_result'] == before
    assert tm.paper_closed_fee_fix({}) is False


def test_stats_follow_the_fix():
    recs = [_rec(0.41), _rec(1.25), _rec(-0.55)]
    assert tm.closed_stats(recs)['wins'] == 1
    for c in recs:
        tm.paper_closed_fee_fix(c)
    assert tm.closed_stats(recs)['wins'] == 2


def test_closed_table_shows_net():
    src = open(os.path.join(HERE, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'function paperClosedPnlHTML' in src
    assert '${paperClosedPnlHTML(c)}' in src


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('OK')
