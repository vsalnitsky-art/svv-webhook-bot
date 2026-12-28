"""28.12: Пампометр на всіх монетах сканера · ⛔ стоп задалекий · тінь з беззбитком."""
import os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


fw = _mod('detection.funding_watch', os.path.join(os.path.dirname(__file__), 'detection', 'funding_watch.py'))


def test_risk_gate():
    assert fw.risk_gate({'risk_pct': 23.7}, 6) .startswith('стоп 23.7%')
    assert fw.risk_gate({'risk_pct': 3.0}, 6) == ''
    assert fw.risk_gate({'risk_pct': 23.7}, 0) == ''      # 0 = без обмеження
    assert fw.risk_gate({}, 6) == ''


def test_be_result_and_stats():
    assert fw.be_result('sl', -1.0, 0.8) == 0.0           # дійшла до +0.7R → беззбиток
    assert fw.be_result('sl', -1.0, 0.5) == -1.0
    assert fw.be_result('time', 0.3, 0.9) == 0.3
    rows = [{'res': 'sl', 'r': -1.0, 'mfe_r': 0.8, 'risk_pct': 20.0, 'gate': 'risk'},
            {'res': 'tp', 'r': 2.0, 'mfe_r': 2.0, 'risk_pct': 1.0}]
    st = fw.shadow_stats(rows)
    assert st['avg_r'] == 0.5 and st['avg_r_be'] == 1.0
    assert st['avg_pct'] == -9.0                           # (−20 + 2) / 2
    assert st['gated'] == 1 and st['gated_r'] == -1.0


def test_gate_blocks_paper_but_keeps_shadow():
    w = fw.FundingWatch.__new__(fw.FundingWatch)
    w._settings = {'paper': True, 'max_risk_pct': 6.0}
    w._stats, w._to_trade, w._dirty = {}, [], False
    w._log = lambda *a, **k: None
    c = {'symbol': 'BTWUSDT', 'side': 'SHORT', 'trade': {'risk_pct': 23.7, 'entry': 1, 'sl': 1.2, 'tp': 0.5}}
    w._set_stage(c, 'pentry', 100.0, 'злам відкату')
    assert c['trade']['gate'] == 'risk' and not w._to_trade and w._stats['risk_gated'] == 1
    c2 = {'symbol': 'DYMUSDT', 'side': 'SHORT', 'trade': {'risk_pct': 1.0, 'entry': 1, 'sl': 1.01, 'tp': 0.98}}
    w._set_stage(c2, 'pentry', 100.0, 'злам відкату')
    assert 'gate' not in c2['trade'] and len(w._to_trade) == 1


def test_pump_sees_every_scanner_coin():
    w = fw.FundingWatch.__new__(fw.FundingWatch)
    import threading
    w._lock = threading.RLock()
    w._settings = {'early_filter': True}
    w._coins = {'AUSDT': {'stage': 'watch', 'promoted': False},       # не кандидат, у сканері
                'BUSDT': {'stage': 'invalid'}}
    assert w.pump_symbols() == ['AUSDT']
    pp = open(os.path.join(os.path.dirname(__file__), 'detection', 'pump_phase.py'), encoding='utf-8').read()
    assert "getattr(fw, 'pump_symbols'" in pp


def test_ui_and_route():
    html = open(os.path.join(os.path.dirname(__file__), 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert 'id="fw-max-risk"' in html and '_fwPrePump(x.pump)' in html and 'avg_r_be' in html
    fa = open(os.path.join(os.path.dirname(__file__), 'web', 'flask_app.py'), encoding='utf-8').read()
    assert "'early_filter', 'max_risk_pct')" in fa


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)


def test_bot_name_matches_infosite():
    """28.12: на сторінках бота і в кабінеті — та сама назва, що на інфосайті."""
    for f in ('templates/smart_money.html', 'web/admin_pages.py'):
        t = open(os.path.join(os.path.dirname(__file__), f), encoding='utf-8').read()
        assert 'Пампометр' not in t and 'Фаза імпульсу' in t, f


if __name__ == '__main__':
    test_bot_name_matches_infosite(); print('ok name')
