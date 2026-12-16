"""🔱 Quasimodo (07.12): детектор етапів, тінь, статистика, пам'ять, сигнал."""
import ast
import importlib.util
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qm', os.path.join(ROOT, 'detection', 'quasimodo.py'))
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)


class SigEngine(qm.QmEngine):
    """Стара тактика входу (ретест + закриття LTF): ці тести писались під неї;
    з 09.12 за замовчуванням вхід за VOB 5m (test_qm_vob_entry_0912)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._settings['entry_mode'] = 'signal'
        self._settings['counter_trend'] = True      # 16.12: ці тести — не про тренд

T0 = 1_700_000_000


def _path(pts):
    cs = []
    for a, b, n in pts:
        cs += [a + (b - a) * (i + 1) / n for i in range(n)]
    return cs


def _bars(cs, tf=3600):
    out, prev = [], cs[0]
    for i, c in enumerate(cs):
        out.append({'t': (T0 + i * tf) * 1000, 'o': prev, 'p': c, 'h': max(prev, c) + 0.2, 'l': min(prev, c) - 0.2})
        prev = c
    return out


# висхідний тренд → H1 110 → L1 100 → Sweep 113 → MSS 96 → ретест 109.9 → підтвердження
QM_SHORT = _path([(80, 95, 30), (95, 90, 6), (90, 110, 10), (110, 100, 8), (100, 113, 6),
                  (113, 96, 7), (96, 109.9, 8), (109.9, 104, 4)])


def _mirror(bars):
    return [{'t': b['t'], 'o': 200 - b['o'], 'p': 200 - b['p'], 'h': 200 - b['l'], 'l': 200 - b['h']} for b in bars]


def test_stages_from_birth_to_signal():
    b = _bars(QM_SHORT)
    seen = []
    for n in range(44, len(b) + 1):
        d = qm.detect(b[:n], 'SHORT')
        if d and d['h1']['p'] > 109 and (not seen or seen[-1] != d['stage']):
            seen.append(d['stage'])
    assert seen[-1] == 'signal', seen
    assert seen.index('sweep') < seen.index('mss') < seen.index('signal'), seen
    d = qm.detect(b, 'SHORT')
    assert d['sl'] > d['head']['p'] > d['qml'] > d['entry'] > d['tgt']
    assert d['score'] >= 65 and d['grade'] in ('A', 'B')
    h = [x['stage'] for x in qm.history_of(d)]
    assert h[:3] == ['potential', 'sweep', 'mss'] and h[-1] == 'signal'


def test_long_is_the_mirror():
    d = qm.detect(_mirror(_bars(QM_SHORT)), 'LONG')
    s = qm.detect(_bars(QM_SHORT), 'SHORT')
    assert d['stage'] == 'signal'
    assert abs(d['entry'] - (200 - s['entry'])) < 1e-9 and abs(d['sl'] - (200 - s['sl'])) < 1e-9
    assert d['sl'] < d['qml'] < d['tgt'] and d['zone'][0] < d['zone'][1]


def test_broken_when_price_passes_the_head():
    cs = QM_SHORT[:-4] + _path([(109.9, 115, 4)])
    d = qm.detect(_bars(cs), 'SHORT')
    assert d is None or d['stage'] != 'signal'


def test_continuation_is_not_a_qm():
    """Після Sweep підтверджено HL вище L1 → тренд триває, патерну немає."""
    cs = _path([(80, 95, 30), (95, 90, 6), (90, 110, 10), (110, 104, 8), (104, 120, 10), (120, 114, 6), (114, 124, 6)])
    d = qm.detect(_bars(cs), 'SHORT')
    # плече 110 (його «зняли» на 120, але далі HL 114 > L1 104) — не QM;
    # живим лишається новіше плече 120, яке саме знімає ліквідність
    assert d is None or abs(d['h1']['p'] - 110.2) > 0.5


def test_shadow_win_loss_flat():
    d = qm.detect(_bars(QM_SHORT), 'SHORT')
    rec = qm.shadow_new(d, 'BTCUSDT', 'wl', T0)
    t = rec['t']
    risk = rec['sl'] - rec['entry']
    win = qm.shadow_update(rec, [{'t': t * 1000, 'o': rec['entry'], 'p': rec['entry'] - 2.5 * risk,
                                  'h': rec['entry'], 'l': rec['entry'] - 2.5 * risk}], t + 3600)
    assert win['res'] == 'win' and win['r'] == 2.0
    loss = qm.shadow_update(rec, [{'t': t * 1000, 'o': rec['entry'], 'p': rec['entry'], 'h': rec['sl'] + 1,
                                   'l': rec['entry'] - 3 * risk}], t + 3600)
    assert loss['res'] == 'loss'          # обидва в одній свічці → loss
    flat = qm.shadow_update(rec, [{'t': t * 1000, 'o': rec['entry'], 'p': rec['entry'] - 0.5 * risk,
                                   'h': rec['entry'], 'l': rec['entry'] - 0.5 * risk}], t + qm.HORIZON_SEC + 1)
    assert flat['res'] == 'flat' and abs(flat['r'] - 0.5) < 1e-6


def test_stats_coef_gate_and_memory():
    def r(S, src, res, rv):
        return {'S': S, 'src': src, 'side': 'SHORT', 'grade': 'A', 'done': True, 'res': res, 'r': rv, 'tp1_t': 1}
    recs = [r('AAA', 'scan', 'loss', -1.0)] * 20 + [r('BBB', 'wl', 'win', 2.0)] * 5
    st = qm.stats(recs)
    assert st['src']['scan']['avg_r'] == -1.0 and st['src']['wl']['wr'] == 100.0
    assert st['coins'][0]['symbol'] == 'BBB'
    ok, why = qm.learn_gate({'_recs': recs}, 'scan', 'SHORT')
    assert not ok and 'очікування' in why
    ok, why = qm.learn_gate({'_recs': recs}, 'wl', 'SHORT')
    assert ok and 'вчимося' in why
    d = qm.detect(_bars(QM_SHORT), 'SHORT')
    rec = dict(qm.shadow_new(d, 'BTCUSDT', 'wl', T0), done=True, res='win', r=2.0)
    c = qm.memory_case(rec)
    assert c['kind'] == 'qm' and c['key'].startswith('q|') and all(0 <= v <= 1 for v in c['feat'].values())


class _MD:
    def __init__(self, bars):
        self.bars = bars

    def fetch_klines(self, S, limit=60, interval='1h'):
        return self.bars


def _first_signal_bars():
    b = _bars(QM_SHORT)
    n = next(n for n in range(44, len(b) + 1) if (qm.detect(b[:n], 'SHORT') or {}).get('stage') == 'signal')
    return b[:n]


def test_engine_signal_once_with_shadow_log_and_trade():
    b = _first_signal_bars()
    now = b[-1]['t'] / 1000 + 3600 + 5          # прохід одразу після закриття свічки підтвердження
    logs, notes, trades = [], [], []
    eng = SigEngine(db=None, md=_MD(b), get_universe=lambda: {'BTCUSDT': 'sprw'},
                      notify=notes.append, trade=lambda S, side, d: trades.append((S, side)) or 'sent',
                      log=lambda *a: logs.append(a))
    eng.update_settings({'trade': True, 'learn_gate': True, 'min_score': 50})
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)
    eng.process('BTCUSDT', 'sprw', now, need_ltf=False)       # повтор — не дублюється
    assert len(notes) == 1 and trades == [('BTCUSDT', 'SHORT')]
    assert any(a[1] == 'signal' for a in logs)
    st = eng.state()
    assert st['rows'] and st['rows'][0]['stage'] == 'signal'
    assert len(eng.shadow_rows()) == 1 and eng.shadow_rows()[0]['acted'] == 'sent'


def test_old_signal_after_restart_is_silent():
    b = _bars(QM_SHORT)
    now = b[-1]['t'] / 1000 + 3 * 86400
    notes = []
    eng = SigEngine(db=None, md=_MD(b), get_universe=lambda: {'X': 'wl'}, notify=notes.append,
                      trade=lambda *a: 'sent', log=lambda *a: None)
    eng.process('X', 'wl', now, need_ltf=False)
    assert notes == [] and len(eng.shadow_rows()) == 1       # тінь — так, сповіщення — ні


def test_wiring():
    src = open(os.path.join(ROOT, 'detection', 'quasimodo.py'), encoding='utf-8').read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == '_trade_default')
    if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], 'value', None), ast.Constant):
        fn.body = fn.body[1:]                     # докстрінг пояснює, ЧОГО тут немає
    body = ast.unparse(fn)
    # 🔱 самостійний сетап (07.12): жодних спільних воріт / банерів / Пружин
    for bad in ('_signal_allowed', 'on_signal', 'spring', 'banner', 'discharge', 'intercept'):
        assert bad not in body, bad
    assert 'manual_open' in body and "opened_by='qm'" in body and 'bypass_gates=True' in body
    assert "manual_sl=d.get('sl')" in body
    sl = open(os.path.join(ROOT, 'detection', 'signal_labels.py'), encoding='utf-8').read()
    assert "'qm':" in sl and '🔱' in sl
    sm = open(os.path.join(ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()
    assert "'qm': '🔱 Quasimodo'" in sm and "'qm': '🔱'" in sm and 'id="qm-body"' in sm
    app = open(os.path.join(ROOT, 'infosite', 'js', 'app.js'), encoding='utf-8').read()
    assert '"qm": "Quasimodo"' in app and '"qm": "QM"' in app   # 13.12: інфосайт без емодзі
    fa = open(os.path.join(ROOT, 'web', 'flask_app.py'), encoding='utf-8').read()
    assert "/api/quasimodo/state" in fa and "init_qm_engine" in fa



def test_no_duplicate_flask_endpoints_0712():
    """502 07.12: дубль `def api_qm_settings` (старий QM Zone Hunter) клав старт."""
    import ast, collections
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'flask_app.py'), encoding='utf-8').read()
    names = collections.Counter()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and any(
                isinstance(d, ast.Call) and getattr(d.func, 'attr', '') == 'route' for d in n.decorator_list):
            names[n.name] += 1
    dup = [k for k, v in names.items() if v > 1]
    assert not dup, dup

if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            print('ok', k)
