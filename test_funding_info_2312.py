"""23.12: 💰 Funding-моніторинг — порожні OI / Ціна (збій однієї монети зупиняв
прохід), «смикання» таблиці бота, дубль таблиці на головній інфосайту з тумблером
у кабінеті і персональним приховуванням монет."""
import importlib.util
import os
import re
import subprocess
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


fw = _load('_t_fw23', ('detection', 'funding_watch.py'))
_SRC = lambda *p: open(os.path.join(_ROOT, *p), encoding='utf-8').read()
T0 = 1_800_000_000


def _eng(syms, rate=-1.5):
    st = {'now': T0, 'px': 100.0, 'oi': 1e7}
    tk = lambda: {S: {'rate': rate, 'price': st['px'], 'oi': st['oi'], 'mark': st['px'],
                      'index': st['px'], 'turnover': 5e7} for S in syms}
    e = fw.FundingWatch(None, get_symbols=lambda: list(syms), tickers=tk,
                        fetch_bars=lambda S: [], fetch_ls=lambda S: None,
                        fetch_fhist=lambda S: [], threshold=lambda: -1.0)
    return e, st


def _run(e, st, n):
    for _ in range(n):
        e._last_sample = 0
        e.tick(st['now'])
        st['now'] += 60
        st['px'] *= 1.0005
        st['oi'] *= 1.001


def test_metrics_change_since_first_sample():
    smp = [[T0, -1.0, 100.0, 1e7], [T0 + 600, -1.1, 101.0, 1.1e7]]
    m = fw.metrics(smp, T0 + 600)
    assert m['p_1h'] is None and m['oi_1h'] is None          # вікно 1 год ще не накрите
    assert abs(m['p_0'] - 1.0) < 1e-9 and abs(m['oi_0'] - 10.0) < 1e-9
    assert m['span'] == 600
    print('✓ вікно 1/4 год не накрите → зміна від першого семпла (p_0 / oi_0) з тривалістю')


def test_one_coin_error_does_not_stop_others():
    e, st = _eng(['AAAUSDT', 'BBBUSDT'])
    _run(e, st, 70)
    orig, calls = fw.score, {'n': 0}

    def bad(*a, **k):
        calls['n'] += 1
        if calls['n'] == 1:
            raise TypeError('boom')
        return orig(*a, **k)
    fw.score = bad
    try:
        for c in e._coins.values():
            c.pop('view', None)
        e._last_sample = 0
        e.tick(st['now'])
    finally:
        fw.score = orig
    views = {S: bool((c.get('view') or {}).get('m')) for S, c in e._coins.items()}
    assert list(views.values()).count(True) == 1, views       # друга монета порахована
    assert len(e._stats.get('coin_errors') or {}) == 1
    rows = e.state(st['now'])['rows']
    ok = [r for r in rows if r['m'].get('oi_1h') is not None and r['m'].get('p_1h') is not None]
    assert ok, rows
    print('✓ збій однієї монети не зупиняє прохід — решта отримує OI / Ціну; збій видно в stats.coin_errors')


def test_post_stage_keeps_live_metrics():
    e, st = _eng(['CCCUSDT'])
    _run(e, st, 70)
    c = e._coins['CCCUSDT']
    c['stage'], c['post'], c['side'] = 'brk', {'t': st['now'], 'side': 'SHORT', 'px0': 100.0}, 'SHORT'
    c['view'] = {'m': {}}
    e._last_sample = 0
    e.tick(st['now'])
    assert (c['view'].get('m') or {}).get('p_1h') is not None
    print('✓ після зламу OI / Ціна в рядку живі (view.m оновлюється)')


def test_info_portal_rows_filter_and_prefs():
    ip = _load('_t_ip23', ('web', 'info_portal.py'))
    rows = [{'symbol': 'AAAUSDT', 'stage': 'pre', 'side': 'LONG', 'crowd': 'SHORT', 'rate_now': -1.2,
             'm': {'rate': -1.3, 'oi_1h': 2.0, 'p_1h': -0.5, 'span': 7200, 'samples': [1]},
             'sc': {'score': 61}, 'trade': {'entry': 1, 'sl': 0.9, 'tp': 1.2, 'r': 0.4, 'snap': {}},
             'promoted_at': T0, 'events': ['x'], 'spark': [[1]]},
            {'symbol': 'BBBUSDT', 'stage': 'watch', 'm': {}, 'sc': {}}]
    out = ip.fund_rows(rows)
    a = out[0]
    assert a['rate'] == -1.3 and a['m']['oi_1h'] == 2.0 and a['score'] == 61
    # 23.12 (друга правка): spark потрібен для графіків по кліку — віддається, решта службового — ні
    # 23.12 (третя правка): хронологія тепер віддається — стисло (t, stage, why), лише словники
    assert 'samples' not in a['m'] and a['events'] == [] and 'snap' not in a['trade']
    assert [r['symbol'] for r in ip.fund_filter(out, ['AAAUSDT'])] == ['BBBUSDT']
    assert ip.fund_hide_norm(['aaa', 'AAAUSDT', 'x!', 'bbbusdt']) == ['AAAUSDT', 'BBBUSDT']
    info = ip.user_info({}, [])
    assert not info['fund_show'] and info['fund_hide'] == []           # деф. вимк. (None = не вибирав, 30.12)
    cur, _ = ip.apply_change(info, {'fund_show': True, 'fund_hide': {'symbol': 'aaausdt', 'on': True}}, [])
    assert cur['fund_show'] is True and cur['fund_hide'] == ['AAAUSDT']
    cur, _ = ip.apply_change(cur, {'fund_hide': {'symbol': 'AAAUSDT', 'on': False}}, [])
    assert cur['fund_hide'] == []
    cur, _ = ip.apply_change(dict(cur, fund_hide=['AAAUSDT']), {'fund_unhide_all': True}, [])
    assert cur['fund_hide'] == []
    src = _SRC('web', 'info_portal.py')
    i = src.index("def api_info_funding")
    body = src[i:i + 900]
    assert "sec_signals" in body and 'fund_filter' in body and 'fund_hide' in body
    assert "('fund_show', 'sec_signals'), ('fund_hide', 'sec_signals')" in src
    print('✓ інфосайт: стислі рядки, персональне приховування (сервер не чіпає), показ деф. вимк.')


def test_cabinet_toggle_and_site_card():
    ap, au = _SRC('web', 'admin_pages.py'), _SRC('web', 'auth.py')
    assert 'id="nfw"' in ap and 'savefw()' in ap and "'/api/me/watchlist',{fund_show:b.checked}" in ap
    assert "'fund_show': (bool(u.is_admin) if (_prefs.get('info') or {}).get('fund_show') is None" in au
    html, js = _SRC('infosite', 'index.html'), _SRC('infosite', 'js', 'app.js')
    assert 'id="fnd-card"' in html and 'id="fnd-body"' in html
    assert 'function loadFund' in js and '"/api/info/funding"' in js and 'fund_hide: { symbol: S, on: true }' in js
    assert 'fund_unhide_all' in js and 'fndApplyMine(d)' in js
    i18n = _SRC('infosite', 'js', 'i18n-ui.js')
    for k in ('Моніторинг дисбалансу фандінгу', 'Показувати таблицю на головній', 'показати всі'):
        assert k in i18n, k
    print('✓ кабінет: тумблер «показувати на головній»; інфосайт: таблиця, ✕ лише для себе, переклади')


def test_bot_table_no_jerk():
    h = _SRC('templates', 'smart_money.html')
    i = h.index('function _fwPatch')
    assert '_fwFillLive(tr)' in h[i:i + 600]
    assert '#fw-table { table-layout: fixed;' in h and '<colgroup><col style="width:150px">' in h
    assert '_fwWin(m.oi_1h, m.oi_0, m.span, 3600, 1)' in h
    assert '_fwFillLive(tb)' in h and '_fwFillLive(el)' in h
    for n, sc in enumerate(re.findall(r'<script(?![^>]*src)[^>]*>(.*?)</script>', h, re.S)):
        p = os.path.join(os.environ.get('TMPDIR', '/tmp'), f'_fw23_{n}.js')
        open(p, 'w').write(sc)
        r = subprocess.run(['node', '--check', p], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[:400]
    print('✓ бот: сталі ширини колонок, живі тексти не зникають при оновленні рядка; скрипти розбираються')


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print('OK', n)
