"""20.12: 🔒 фіксація прибутку — контроль і показ · 📦 протилежний VOB 5m лише
інформація · 🔱 QM — VOB 15m / 5m лише на ретесті зони QML · 🧭 банери +
Decision Center + прогноз 1H/4H, ворота «щонайменше N банерів за угодою».

Запуск: python3 test_lock_banners_qm_2012.py
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
__file__ = os.path.join(ROOT, 'test_lock_banners_qm_2012.py')

# Той самий стенд TradeManager, що в test_ai_exh_exit (без мережі й БД).
exec(open(os.path.join(ROOT, 'test_ai_exh_exit.py'), encoding='utf-8').read()
     .split('def test_defaults_and_settings')[0])

import test_qm_retest_1312 as rt   # noqa: E402

qm = rt.qm


def _src(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def _bst():
    spec = importlib.util.spec_from_file_location('bst_2012', os.path.join(ROOT, 'detection', 'banner_stats.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ip():
    spec = importlib.util.spec_from_file_location('ip_2012', os.path.join(ROOT, 'web', 'info_portal.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── 🔒 фіксація прибутку ────────────────────────────────────────────────────
def test_lock_seed_peak_is_pure():
    f = T.TradeManager.lock_seed_peak
    assert f(None, 2.62) == {'peak_pct': 2.62}
    assert f({'peak_pct': 3.0}, 2.0) == {'peak_pct': 3.0}          # не зменшує
    assert f({'peak_pct': 1.0}, None) == {'peak_pct': 1.0}


def test_lock_arms_from_position_peak_and_counts_health():
    """Пік, уже записаний на позиції (рестарт / пропущені тіки), озброює фіксацію."""
    tm = _tm()
    p = dict(_pos(), peak_pnl_pct=2.62)                # кейс LITUSDT: пік +2.62%
    assert tm._ai_lock_tick('LITUSDT', p, 100.5, True, 100.4, 100.6) is False
    lk = p['ai_lock']
    assert lk['armed'] and lk['peak_pct'] == 2.62 and lk['stop_pct'] == 1.31
    assert lk['arm_pct'] == 0.8 and lk['keep'] == 0.5 and lk.get('t')
    assert tm._ai_lock_tick('LITUSDT', p, 101.2, True, 101.1, 101.3) is True   # відкат до стопу
    assert tm.closed and tm.closed[-1][0] == 'ai_lock_exit'
    h = tm._lock_health
    assert h['ticks'] == 2 and h['armed'] == 1 and h['closed'] == 1 and h['last_t']


def test_lock_health_lists_ai_trades():
    tm = _tm()
    import threading
    tm._lock = threading.RLock()
    tm._positions = {}
    tm._shadow_positions = {'LITUSDT': dict(_pos(), ai_lock={'armed': True, 'peak_pct': 2.0, 'stop_pct': 1.0}),
                            'BTCUSDT': {'side': 'LONG', 'entry_price': 1, 'opened_by': 'choch'}}
    h = tm.lock_health()
    assert h['version'] == T.TradeManager.LOCK_VERSION and h['open_n'] == 1 and h['armed_now'] == 1
    assert h['open'][0]['symbol'] == 'LITUSDT' and h['open'][0]['book'] == 'paper'


def test_lock_shown_in_panel_and_trades_table():
    fl = _src('web/flask_app.py')
    assert "st['lock'] = _lock()" in fl and "'lock': _lock()" in fl and 'lock_health' in fl
    html = _src('templates/smart_money.html')
    assert 'id="aip-lock-stats"' in html and 'function _aipLockHTML(' in html
    assert 'старий файл detection/trade_manager.py' in html          # фіксації на сервері немає → видно
    assert 'function aiLockChipHTML(' in html
    assert "aiExitChipHTML(p) || (typeof aiLockChipHTML === 'function' ? aiLockChipHTML(p) : '')" in html           # колонка 🚨 і без вердикту ШІ


# ── 📦 протилежний VOB 5m ───────────────────────────────────────────────────
def test_opposite_vob_is_info_only():
    br = _src('detection/ai_brain.py')
    assert 'OPP_VOB_AS_EVIDENCE = False' in br
    tm = _src('detection/trade_manager.py')
    assert 'лише інформація для статистики (вихід не рахує)' in tm


# ── 🔱 QM: VOB лише на ретесті зони ─────────────────────────────────────────
def test_retest_at_zone_pure():
    d = {'zone': [104.5, 105.5], 'atr': 2.0}               # ± 0.5 (0.25·ATR)
    f = qm.retest_at_zone
    assert f(d, 105.6, 106.0) is True                      # торкнулись зони
    assert f(d, 105.9, 106.5) is True                      # у межах 0.25·ATR
    assert f(d, 106.1, 107.0) is False                     # далі
    assert f(d, 102.0, 103.9) is False
    assert f({'zone': None}, 1, 2) is None and f(d, None, 2) is None


def test_engine_checks_vobs_only_at_the_retest():
    papers = []
    eng = rt._engine(papers)
    d = dict(rt._d(stage='retest'), zone=[104.5, 105.5])
    eng._track = {'XUSDT': {'src': 'wl', 'SHORT': d}}
    eng._vob_obs15 = lambda S, p: rt._obs('Bear', 1)
    eng._vob_obs = lambda S, p: (rt._obs('Bear', 1), 102.0)    # обидва VOB у бік, ціна поза зоною
    eng._rng5 = {'XUSDT': (101.5, 102.5)}
    assert eng.entry_scan(20_000) == 0 and papers == []
    v = eng._v5['XUSDT|SHORT|100']
    assert v['state'] == 'away' and 'лише на ретесті' in v['why']
    eng._vob_obs = lambda S, p: (rt._obs('Bear', 1), 104.0)
    eng._rng5 = {'XUSDT': (103.8, 104.7)}                     # торкнулись зони
    assert eng.entry_scan(20_300) == 1 and len(papers) == 1
    html = _src('templates/smart_money.html')
    assert "away: ['⏳ чекаємо ретест: ціна поза зоною QML'" in html


def test_site_hides_away_rows():
    ip = _ip()
    dec = ip.qm_decision({'stage': 'retest', 'v5': {'state': 'away'}})
    assert dec['state'] == 'check'          # як «перевіряємо VOB» — на сайті не показуємо


# ── 🧭 банери + Decision Center + прогноз ───────────────────────────────────
def test_banner_extra_keys_and_gate():
    b = _bst()
    keys = [k for k, _, _ in b.BANNERS]
    assert keys[-3:] == ['dcc', 'f1h', 'f4h'] and len(keys) == 14
    assert b.dec_dir({'recommended': 'LONG'}) == 'LONG' and b.dec_dir({'recommended': 'NEUTRAL'}) == 'FLAT'
    assert b.dec_dir(None) is None and b.fc_dir(-1) == 'SHORT' and b.fc_dir(0) == 'FLAT' and b.fc_dir(None) is None
    snap = {'new': 'LONG', 'fc': 'LONG', 'dcc': 'LONG', 'f1h': 'SHORT', 'smc': 'FLAT'}
    assert b.with_count('LONG', snap) == {'with': 3, 'against': 1, 'known': 4}
    assert b.gate_reason(0, 'LONG', snap) == ''
    assert b.gate_reason(3, 'LONG', snap) == ''
    assert 'лише 3 банерів' in b.gate_reason(4, 'LONG', snap)


def test_stats_by_n_close_and_entry_score_fallback():
    b = _bst()
    tr = [{'side': 'LONG', 'pnl_pct': 1.0, 'banners_open': {'new': 'LONG'},
           'entry_score': {'recommended': 'LONG'}, 'exit_decision': {'recommended': 'SHORT'}},
          {'side': 'LONG', 'pnl_pct': -1.0, 'banners_open': {'new': 'SHORT'},
           'entry_score': {'recommended': 'NEUTRAL'}, 'exit_decision': {'recommended': 'LONG'}}]
    st = b.stats(tr, min_n=1)
    assert st['by_n']['2']['n'] == 1 and st['by_n']['0']['n'] == 1      # new + dcc за угодою
    assert st['close']['against']['avg'] == 1.0 and st['close']['with']['avg'] == -1.0
    assert st['per']['dcc']['groups']['with']['n'] == 1 and st['per']['dcc']['groups']['flat']['n'] == 1
    rows = b.export_rows(tr)
    assert rows[0]['dcc'] == 'LONG' and rows[0]['dcc_close'] == 'SHORT' and rows[0]['dcc_close_al'] == 'against'


def test_tm_gate_wired_default_off():
    assert T.DEFAULT_SETTINGS['min_banners_with'] == 0
    src = _src('detection/trade_manager.py')
    assert src.count('_bn = self._banner_count_block(symbol, side, opened_by, by_hand)') == 2
    assert "snap['dcc'] = _bst.dec_dir(decision)" in src and "snap['f1h']" in src
    assert src.count('self._banners_dcc_backfill(pos, _d)') == 2
    tm = _tm()
    assert T.TradeManager._banner_count_block(tm, 'XUSDT', 'LONG', 'ai', False) == ''   # 0 = вимкнено
    html = _src('templates/smart_money.html')
    assert 'id="tm-min-banners"' in html and 'min_banners_with:' in html
    assert 'Decision Center на ЗАКРИТТІ угоди' in html and 'st.by_n' in html


if __name__ == '__main__':
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            try:
                f()
                print('✓', k)
            except Exception as e:
                fails += 1
                import traceback
                traceback.print_exc()
                print('✗', k, repr(e))
    print('OK' if not fails else f'FAIL {fails}')
    sys.exit(1 if fails else 0)
