"""16.12: банер, що повернувся з ⚖ флету в той самий напрямок, продовжує
старий таймер; разова правка таймера VSV-Trend на 84 дні; POC вимкнено → не
рахується і не показується."""
import importlib.util, os, sys, types

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ff = _load('ff_1612', 'detection/fuel_filter.py')
sb = _load('detection.spring_banner', 'detection/spring_banner.py')


def _snap(side, n=5):
    return {f'C{i}': {'status': side, 'strength': 60} for i in range(n)}


def _run(seq, need=0):
    bias, since, cand = {}, 0.0, {}
    out = []
    for t, side in seq:
        bias, since, cand = ff.mm_bias_step(_snap(side), t, need, bias, since, cand)
        out.append((bias.get('dir'), since))
    return out


def test_flat_return_same_side_resumes_timer():
    r = _run([(1000, 'LONG'), (2000, 'LONG'), (3000, None), (4000, 'LONG')])
    assert r[0] == ('LONG', 1000)
    assert r[2][0] is None and r[2][1] == 3000      # флет — свій таймер
    assert r[3] == ('LONG', 1000)                    # повернувся → старий початок


def test_flat_return_other_side_new_timer():
    r = _run([(1000, 'LONG'), (3000, None), (4000, 'SHORT')])
    assert r[2] == ('SHORT', 4000)


def test_direct_flip_clears_memory():
    r = _run([(1000, 'LONG'), (2000, 'SHORT'), (3000, None), (4000, 'LONG')])
    assert r[3] == ('LONG', 4000)


def test_resume_survives_confirm_window():
    r = _run([(1000, 'LONG'), (2000, None), (2100, None), (2200, None),
              (3000, 'LONG'), (3200, 'LONG')], need=120)
    assert r[-1] == ('LONG', 1000)


def test_mmn_fix_keeps_time_of_day():
    now = 100 * 86400.0 + 5000
    since = now - (25 * 86400 + 3725)
    ns = ff.mmn_timer_fix_since(since, now, 84)
    el = now - ns
    assert int(el // 86400) == 84 and abs(el % 86400 - 3725) < 1e-6


def test_spring_banner_flat_resume():
    a = sb.track(None, 'LONG', 1000)
    b = sb.track(a, 'FLAT', 2000)
    c = sb.track(b, 'FLAT', 2500)
    d = sb.track(c, 'LONG', 3000)
    assert b['since'] == 2000 and d == {'lean': 'LONG', 'since': 1000.0}
    e = sb.track(sb.track(a, 'FLAT', 2000), 'SHORT', 3000)
    assert e['since'] == 3000


def test_poc_off_not_computed_nor_shown():
    src = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    assert "poc_on = poc is None or bool(poc)" in src
    assert "_st, poc = 'off', None" in src and 'def poc_unwant' in src
    js = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
    assert '"&poc=" + (IW.show_poc ? 1 : 0)' in js
    assert 'if (!IW.show_poc) return "";' in js
    assert 'poc-off' not in js


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
