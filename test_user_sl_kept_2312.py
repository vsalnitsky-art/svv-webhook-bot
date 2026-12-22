"""✏️ 23.12: «SL якщо виставлений вручну або змінений — то його вже не потрібно
автоматично змінювати». Запуск: python3 test_user_sl_kept_2312.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_autosl_chain as _base  # noqa: E402

TM, _StoreTM = _base.TM, _base._StoreTM


def test_bot_does_not_change_a_user_sl():
    t = _StoreTM('SHORT', 100.0)
    t.update_manual_sl_tp('BTCUSDT', manual_sl=110.0, origin='auto')          # бот поставив
    t.update_manual_sl_tp('BTCUSDT', manual_sl=108.0)                         # людина змінила
    p = t._positions['BTCUSDT']
    r = t.update_manual_sl_tp('BTCUSDT', manual_sl=104.0, origin='auto', origin_label='ШІ · OB 15m + буфер')
    assert not r.get('ok') and r.get('sl_user_set'), r
    assert p['manual_sl'] == 108.0 and p['manual_sl_src'] == TM.SRC_USER
    r = t.update_manual_sl_tp('BTCUSDT', manual_sl=0, origin='auto')        # і не знімає
    assert p['manual_sl'] == 108.0, p


def test_bot_tp_in_the_same_call_still_applies():
    t = _StoreTM('SHORT', 100.0)
    t.update_manual_sl_tp('BTCUSDT', manual_sl=108.0)
    t.update_manual_sl_tp('BTCUSDT', manual_sl=104.0, manual_tp=90.0, origin='auto')
    p = t._positions['BTCUSDT']
    assert p['manual_sl'] == 108.0 and p.get('manual_tp') == 90.0, p


def test_bot_set_sl_still_movable_by_bot():
    t = _StoreTM('SHORT', 100.0)
    t.update_manual_sl_tp('BTCUSDT', manual_sl=110.0, origin='auto')
    r = t.update_manual_sl_tp('BTCUSDT', manual_sl=106.0, origin='auto')
    assert r.get('ok') and t._positions['BTCUSDT']['manual_sl'] == 106.0, r


def test_ob15_guard_accepts_user_sl():
    assert TM.ai_sl_ob15_ok({'manual_sl': 1.0, 'manual_sl_src': TM.SRC_USER, 'manual_sl_by': 'вручну'})


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('✓', k)
