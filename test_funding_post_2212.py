"""22.12: 📉 Funding «після зламу» — дисбаланс знято без сквізу, ціна пішла ЗА
натовпом → відкат → вхід продовження (лише тінь). Основний сценарій — лише LONG,
після зламу — лише SHORT. + скрипти сторінки взагалі розбираються."""
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


fw = _load('_t_fwp', ('detection', 'funding_watch.py'))
_HTML = open(os.path.join(_ROOT, 'templates', 'smart_money.html'), encoding='utf-8').read()

T0 = 1_800_000_000 // 900 * 900


def _b(t, o, c):
    return {'t': t, 'o': o, 'c': c, 'h': max(o, c) + 0.1, 'l': min(o, c) - 0.1, 'v': 1000.0}


def _down_pull(fresh=True, deep=False):
    """Спад 110 → 96, відкат до ~99 (або глибокий до ~108), далі закриття нижче рівня."""
    px = [110 - 0.5 * i for i in range(29)]                     # 110 … 96
    up = [96.6, 97.4, 98.2, 99.0, 98.6] if not deep else [98, 100, 102, 104, 106, 108, 107.5]
    br = [97.6, 96.8]
    seq = px + up + br
    bars = [_b(T0 + i * 900, p + 0.2, p) for i, p in enumerate(seq)]
    now = bars[-1]['t'] + 900 if fresh else bars[-1]['t'] + 20 * 900
    return bars, now


def test_break_kind():
    assert fw.break_kind('SHORT', 100, 98)[0] == 'trend'       # натовп SHORT, ціна вниз
    assert fw.break_kind('SHORT', 100, 102)[0] == 'squeezed'
    assert fw.break_kind('SHORT', 100, 99.5)[0] == 'flat'
    assert fw.break_kind('LONG', 100, 102)[0] == 'trend'
    print('✓ злам: продовження / сквіз без нас / без руху')


def test_post_step_short_pull_then_entry():
    bars, now = _down_pull()
    ps = fw.post_step(bars[:-2], 'SHORT', T0, 110, bars[-3]['t'] + 900)
    assert ps['stage'] == 'pull' and ps['pull_hi'] > ps['ext'] and ps['level'] is not None
    ps = fw.post_step(bars, 'SHORT', T0, 110, now)
    assert ps['stage'] == 'pentry', ps
    plan = fw.post_plan('SHORT', 96.8, ps)
    assert plan['sl'] > ps['pull_hi'] and plan['tp'] < 96.8 and plan['tp1'] == ps['ext']
    print('✓ SHORT: відкат → злам відкату → вхід, стоп за вершиною відкату')


def test_post_step_stale_and_deep():
    bars, now = _down_pull(fresh=False)
    assert fw.post_step(bars, 'SHORT', T0, 110, now)['stage'] == 'pull'   # злам давно — запізно
    bars, now = _down_pull(deep=True)
    assert fw.post_step(bars, 'SHORT', T0, 110, now)['stage'] == 'invalid'
    print('✓ запізнілий злам не входить; відкат > 78.6% — тренд зламано')


def test_post_step_long_mirror():
    bars, now = _down_pull()
    mb = [{'t': b['t'], 'o': 200 - b['o'], 'c': 200 - b['c'], 'h': 200 - b['l'], 'l': 200 - b['h'],
           'v': b['v']} for b in bars]
    ps = fw.post_step(mb, 'LONG', T0, 90, now)
    assert ps['stage'] == 'pentry' and ps['pull_hi'] < ps['ext']
    print('✓ LONG — дзеркально')


class _Mkt:
    def __init__(self, rate=-1.2):
        self.px, self.rate = 96.0, rate
        self.bars = []
        self.now = T0 + 40 * 900

    def eng(self):
        return fw.FundingWatch(
            None, get_symbols=lambda: ['ABCUSDT'],
            tickers=lambda: {'ABCUSDT': {'rate': self.rate, 'price': self.px, 'oi': 1e7,
                                         'mark': self.px, 'index': self.px, 'turnover': 5e7}},
            fetch_bars=lambda S: [{'t': b['t'] * 1000, 'o': b['o'], 'p': b['c'], 'h': b['h'],
                                   'l': b['l'], 'v': b['v']} for b in self.bars],
            fetch_ls=lambda S: None, fetch_fhist=lambda S: [],
            threshold=lambda: -1.0 if self.rate < 0 else 1.0)


def _tick(e, mk, n=1):
    for _ in range(n):
        e._last_sample = 0
        for c in e._coins.values():
            c['bars_mark'] = None
        e.tick(mk.now)
        mk.now += 60


def test_engine_break_to_post_entry_and_shadow():
    mk = _Mkt()
    e = mk.eng()
    _tick(e, mk, 2)
    c = e._coins['ABCUSDT']
    assert c['promoted'] and c['px0'] == 96.0
    mk.px, mk.rate = 94.0, -0.1                      # фандінг знято, ціна далі вниз −2%
    _tick(e, mk)
    assert c['stage'] == 'brk' and c['side'] == 'SHORT' and c['post']['move'] > 1
    bars, now = _down_pull()
    mk.bars, mk.now, mk.px = bars, now, 96.8
    c['promoted_at'] = T0
    _tick(e, mk)
    assert c['stage'] == 'pentry' and c['trade']['kind'] == 'post', c['stage']
    st = e.state(mk.now)
    assert st['rows'][0]['post'] and any(s.get('kind') == 'post' for s in st['signals'])
    mk.px = c['trade']['tp'] - 0.01                  # ціль 2R
    _tick(e, mk)
    assert c['stage'] == 'exit' and c['trade']['res'] == 'tp'
    assert e.state(mk.now)['shadow_kind']['post']['win'] == 1
    print('✓ рушій: злам → 📉 після зламу → ⚡ вхід продовження → 🎯 ціль у тіні')


def test_sides_only_long_main_only_short_post():
    mk = _Mkt(rate=1.2)                              # натовп LONG
    e = mk.eng()
    assert e.sides('main_sides') == ('LONG',) and e.sides('post_sides') == ('SHORT',)
    _tick(e, mk, 2)
    c = e._coins['ABCUSDT']
    mk.px, mk.rate = 98.0, 0.1                       # ціна за натовпом угору — продовження LONG вимкнено
    _tick(e, mk)
    assert 'ABCUSDT' not in e._coins and e._stats.get('brk_side_off') == 1
    print('✓ після зламу лише SHORT; основний — лише LONG')


def test_repeat_wave():
    mk = _Mkt()
    e = mk.eng()
    _tick(e, mk, 2)
    mk.px, mk.rate = 94.0, -0.1
    _tick(e, mk)
    c = e._coins['ABCUSDT']
    assert c['stage'] == 'brk'
    mk.rate = -1.5
    _tick(e, mk)
    assert c['stage'] == 'watch' and c['repeat'] == 1 and not c.get('post')
    print('✓ 🔁 фандінг знову екстремальний → повторна хвиля')


def test_ui_wired():
    for k in ("_FW_POST", "_fwPostStruct", "📉 після зламу", "fwSaveSides", "_fwSideSel", "shadow_kind"):
        assert k in _HTML, k
    print('✓ сторінка: етапи, вкладка, тінь і вибір боків')


def test_page_scripts_parse():
    node = shutil.which('node')
    if not node:
        print('· node немає — пропуск')
        return
    blocks = re.findall(r'<script(?![^>]*src)[^>]*>(.*?)</script>', _HTML, re.S)
    for i, b in enumerate(blocks):
        with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
            f.write(b)
        r = subprocess.run([node, '--check', f.name], capture_output=True, text=True)
        os.unlink(f.name)
        assert r.returncode == 0, r.stderr[:400]
    print('✓ усі скрипти сторінки розбираються (без синтаксичних помилок)')


if __name__ == '__main__':
    n = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            v()
            n += 1
    print('OK', n)
