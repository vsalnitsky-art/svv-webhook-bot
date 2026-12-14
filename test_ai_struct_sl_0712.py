"""🛑 ШІ 07.12: SL за структурою (VOB 15m-зона / OB 1H + буфер) · угода в мінусі
закривається лише важливими причинами · тінь стопів і утримання · вивантаження
тіньових журналів.

Вимога: «SL — вмикай одразу і паралельно веди аналіз в тіні» + «де можна
вивантажити ці дані, що стосується тіні?».

Запуск: python3 test_ai_struct_sl_0712.py
"""
import importlib.util
import os
import sys
import types

_ROOT = os.path.dirname(os.path.abspath(__file__))
if 'detection' not in sys.modules:
    _p = types.ModuleType('detection'); _p.__path__ = [os.path.join(_ROOT, 'detection')]
    sys.modules['detection'] = _p


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, rel))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m


_lg = types.ModuleType('detection.activity_log'); _lg.log_activity = lambda *a, **k: None
sys.modules['detection.activity_log'] = _lg
A = _load('detection.ai_signals', 'detection/ai_signals.py')
B = _load('detection.ai_brain', 'detection/ai_brain.py')
L = _load('detection.ai_selflearn', 'detection/ai_selflearn.py')


def _src(rel):
    return open(os.path.join(_ROOT, rel), encoding='utf-8').read()


def test_struct_stop_vob15_then_ob():
    ds = {'tf': 'v15', 'vob15': {'side': 'LONG', 'top': 99.5, 'bottom': 99.0}}
    # 14.12: стоп — за OB (15m → 5m) навіть при підтвердженні «VOB 15m»; зона VOB
    # лишається у тіні і як запас, коли OB немає
    r = A.struct_stop('LONG', 100.0, ds, ob_stop=97.0, ob_label='OB 15m', buf_pct=0.1)
    assert r['src'] == 'ob' and r['level'] == 97.0, r
    assert r['ob_px'] == 97.0 and r['vob15_pct'] is not None
    r = A.struct_stop('LONG', 100.0, ds, ob_stop=None, buf_pct=0.1)
    assert r['src'] == 'vob15' and abs(r['level'] - 99.0 * 0.999) < 1e-9, r
    # «1H закриття» → OB, хоч зона VOB є (у тінь — обидва рівні)
    r = A.struct_stop('LONG', 100.0, dict(ds, tf='1h'), ob_stop=97.0, ob_label='1H OB')
    assert r['src'] == 'ob' and r['level'] == 97.0 and r['vob15_px'], r
    # SHORT — над верхом зони
    r = A.struct_stop('SHORT', 100.0, {'tf': 'v15', 'vob15': {'side': 'SHORT', 'top': 101.0,
                                                               'bottom': 100.5}}, buf_pct=0.2)
    assert r['src'] == 'vob15'  # OB немає → зона VOB and abs(r['level'] - 101.0 * 1.002) < 1e-9
    # зона проти угоди / не з того боку → OB
    r = A.struct_stop('LONG', 100.0, {'tf': 'v15', 'vob15': {'side': 'SHORT', 'top': 101, 'bottom': 100.5}},
                      ob_stop=98.0)
    assert r['src'] == 'ob'
    assert A.struct_stop('LONG', 100.0, {'tf': '1h'}, ob_stop=101.0)['level'] is None


def test_defaults_and_norm():
    s = A.ai_settings_norm({})
    assert s['struct_sl'] is True and s['loss_hard_only'] is True and s['struct_sl_buf_pct'] == 0.1
    s = A.ai_settings_norm({'struct_sl': False, 'struct_sl_buf_pct': 9})
    assert s['struct_sl'] is False and s['struct_sl_buf_pct'] == 2.0


def test_loss_gate():
    assert B.loss_gate('close', -0.4)[0] is False
    for v in B.LOSS_HARD:
        assert B.loss_gate(v, -0.4)[0] is True
    assert B.loss_gate('close', 0.3)[0] is True
    assert B.loss_gate('close', -0.4, on=False)[0] is True
    assert B.loss_gate('close', None)[0] is True


def _closed(**k):
    c = {'symbol': 'ABCUSDT', 'side': 'LONG', 'exit_price': 99.0, 'closed_at': 1000.0,
         'opened_at': 900.0, 'pnl_pct': -1.0, 'mae_pnl_pct': -1.0, 'peak_pnl_pct': 0.4,
         'reason': 'manual_sl',
         'ai_plan': {'risk_pct': 1.0, 'stop_label': 'VOB 15m зона + буфер',
                     'struct': {'src': 'vob15', 'vob15_pct': 1.0, 'ob_pct': 2.5}}}
    c.update(k)
    return c


def test_sls_stop_shadow():
    r = L.sls_new(_closed())
    assert r['stopped'] and not r['done'] and r['stops']['used']['hit'] is True
    assert r['stops']['ob']['hit'] is None          # ширший за поставлений — невідомо
    # за 4 год ціна повернулась +1R (від 99 до ≥ 99.99) → стоп був зарано
    bars = [{'t': 1000 + 600, 'h': 100.2, 'l': 98.9, 'c': 100.1}]
    assert L.sls_update(r, bars, 2000.0) and r['res'] == 'early' and r['done']
    r2 = L.sls_new(_closed(opened_at=901))
    L.sls_update(r2, [{'t': 1600, 'h': 99.1, 'l': 97.9, 'c': 98.0}], 2000.0)
    assert r2['res'] == 'saved'
    # угода, що закрилась у плюсі з просадкою −1.2%: VOB-стоп 1% вибив би її
    r3 = L.sls_new(_closed(opened_at=902, reason='ai_exit', pnl_pct=2.0, mae_pnl_pct=-1.2,
                           ai_loss_held={'pnl': -0.8, 'verdict': 'close', 'n': 3}))
    assert r3['done'] and r3['stops']['vob15']['hit'] and r3['stops']['vob15']['gain'] == -3.0
    assert r3['stops']['ob']['hit'] is False and r3['held']['gain'] == 2.8
    st = L.sls_stats([r, r2, r3])
    assert st['stopped']['early'] == 1 and st['stopped']['saved'] == 1
    assert st['stops']['vob15']['cut_win'] == 1 and st['held']['better'] == 1


def test_wiring():
    sig = _src('detection/ai_signals.py')
    assert "struct_stop(side, px0, discharge" in sig and "plan0['struct']" in sig
    assert "sl_on = bool(s.get('sl_enabled')) or st_on" in sig
    assert "'sls': list(getattr(self, '_sl_sls'" in sig and "def shadow_rows" in sig
    tm = _src('detection/trade_manager.py')
    assert "getattr(ai_brain, 'loss_gate'" in tm and "'ai_loss_held': pos.get('ai_loss_held')" in tm
    fl = _src('web/flask_app.py')
    assert "/api/ai/shadow-export" in fl
    pg = _src('templates/smart_money.html')
    for k in ("aip-struct-sl", "aip-loss-hard", "aiShadowExport('dis')", "aiShadowExport('sls')",
              "_aipSlsHTML"):
        assert k in pg, k


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
