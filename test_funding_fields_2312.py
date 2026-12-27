"""23.12: таблиця Funding на інфосайті — поля з таблиці бота (базис, натовп L/S,
структура 15m, обсяг / тиск, «що бачить алгоритм», хронологія)."""
import os, re, sys, subprocess, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))


def _ip():
    import web.info_portal as ip
    return ip


def test_fund_rows_carry_bot_fields():
    ip = _ip()
    r = {'symbol': 'BMTUSDT', 'stage': 'pre', 'side': 'LONG', 'crowd': 'SHORT',
         'm': {'rate': -2.5, 'basis': -0.04, 'basis_1h': 0.006}, 'fh': {'pctl': 0.03, 'streak': 5},
         'st': {'ext': 0.97, 'no_ext': 3, 'mss': False, 'mss_level': 0.99, 'sweep': True, 'atr': 1},
         'vv': {'vol_x': 1.4, 'press': 0.33}, 'ls': {'buy': 0.38, 'at': 1}, 'vol24h': 4e7,
         'events': [{'t': i, 'stage': 'watch', 'why': 'x', 'extra': 1} for i in range(20)],
         'post': {'view': {'ext': 1, 'pull_hi': 2, 'level': 1.5, 'mss_t': 0, 'z': 9}, 'move': -3.1}}
    o = ip.fund_rows([r])[0]
    assert o['m']['basis_1h'] == 0.006 and o['ls_buy'] == 0.38
    assert o['pctl'] == 0.03 and o['streak'] == 5
    assert o['st']['no_ext'] == 3 and 'atr' not in o['st']
    assert o['vol_x'] == 1.4 and o['press'] == 0.33 and o['vol24h'] == 4e7
    assert len(o['events']) == ip.FUND_EVENTS and set(o['events'][0]) == {'t', 'stage', 'why'}
    assert o['post_v'] == {'ext': 1, 'pull_hi': 2, 'level': 1.5, 'mss_t': 0, 'move': -3.1}
    assert o['post'] is True
    o2 = ip.fund_rows([{'symbol': 'X', 'm': {}}])[0]
    assert o2['ls_buy'] is None and o2['post_v'] is None and o2['events'] == []


def test_infosite_table_has_15_columns():
    h = open(os.path.join(ROOT, 'infosite/index.html'), encoding='utf-8').read()
    t = h[h.index('id="fnd-tbl"'):]
    t = t[:t.index('</table>')]
    assert len(re.findall(r'<th[ >]', t)) == 15 and len(re.findall(r'<col[ >]', t)) == 15
    for w in ('Базис', 'Натовп', 'Структура 15m', 'Обсяг / тиск'):
        assert w in t
    js = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
    for f in ('function fndBasis', 'function fndCrowd', 'function fndStruct', 'function fndVol', 'function fndSee'):
        assert f in js
    assert 'colspan="11"' not in js[js.index('function fndCharts'):js.index('function fndRender') + 2000]
    assert 'fndSee(r)' in js


def test_translations_present():
    js = open(os.path.join(ROOT, 'infosite/js/i18n-ui.js'), encoding='utf-8').read()
    blk = js[js.index('23.12: Funding на інфосайті'):]
    for w in ('"Базис"', '"Натовп"', '"Структура 15m"', '"Обсяг / тиск"', '"розрахунків поспіль"'):
        assert blk.count(w) >= 5, w
    for f in ('infosite/js/app.js', 'infosite/js/i18n-ui.js', 'infosite/js/demo.js'):
        assert subprocess.run(['node', '--check', os.path.join(ROOT, f)]).returncode == 0


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
