"""📥 30.12: історичні точки входу ШІ несуть контекст · рік аномалій у калібруванні."""
import gzip
import importlib.util
import json
import os

D = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, os.path.join(D, rel))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


am = _load('am_hc', 'detection/ai_memory.py')
ai = _load('ai_hc', 'detection/ai_signals.py')


def test_hist_case_carries_context():
    r = {'S': 'ABCUSDT', 'side': 'SHORT', 't': 1780000000, 'scen': 'E1', 'sh_res': 'win', 'sh_r': 1.5,
         'feat': {'charge': 0.5}, 'ctx_n': 3, 'ctx_parts': {'trend4h': True, 'ema200': True, 'btc4': True},
         'btc4': 1.2}
    c = am.hist_case(r)
    f = c['feat']
    assert f['x_ctx'] == 1.0 and f['x_t4'] == 1.0 and f['x_e200'] == 1.0 and f['x_btcp'] == 1.0
    assert f['x_e1'] == 1.0 and f['x_e2'] == 0.0
    assert f['x_btc4'] < 0.5                 # BTC ріс, угода SHORT → проти
    assert c['ctx']['ctx_n'] == 3
    # без контексту — як раніше
    r2 = dict(r); [r2.pop(k) for k in ('ctx_n', 'ctx_parts', 'btc4')]
    assert set(am.hist_case(r2)['feat']) == {'charge'}


def test_hist_file_entries_have_context():
    with gzip.open(os.path.join(D, 'storage', 'ai_memory_hist.json.gz'), 'rt', encoding='utf-8') as f:
        d = json.load(f)
    ents = [c for c in d['cases'] if c['kind'] == 'entry']
    assert len(ents) > 40000
    assert sum('x_ctx' in c['feat'] for c in ents) / len(ents) > 0.95
    kinds = {c['kind'] for c in d['cases']}
    assert {'stopx', 'sweep'} <= kinds          # інші види не загубились


def test_anomaly_calibration_blends_history():
    h = ai.anom_hist_stats()
    assert h and all('kind' in r for r in h)
    live = [{'kind': 'side', 'tf': '15m', 'hint_n': 100, 'hint_pct': 70.0}]
    b = ai.cal_blend(live, [{'kind': 'side', 'tf': '15m', 'hint_n': 100, 'hint_pct': 50.0}])
    assert b[1]['hint_n'] == 50                  # історія — половина ваги
    cal = ai.calibration(b)
    assert abs(cal['entry']['side'] - round((100 * 70 + 50 * 50) / 150 / 50, 3)) < 1e-6
    assert ai.anom_hist_stats('/nonexistent.json') == []
    src = open(os.path.join(D, 'detection', 'ai_signals.py'), encoding='utf-8').read()
    assert 'calibration(cal_blend(stats(rows), anom_hist_stats()))' in src


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
    print('OK')
