"""01.12: увесь час на сторінках бота й інфосайту — годинником і часовим поясом
пристрою. Серверні підписи «… UTC» у 🧾 Лозі сторінка переводить у місцевий час;
наївний ISO-час сервера читається як UTC; магніт профілю ліквідності — з перекладом;
у VSV SIGNALS «USDT» видно, а обрізається лише воно."""
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return f.read()


def _fn(src, name):
    i = src.index('function ' + name + '(')
    return src[i:src.index('\n}\n', i) + 2]


def _node(js):
    r = subprocess.run(['node', '-e', js], capture_output=True, text=True, timeout=20,
                       env=dict(os.environ, TZ='Europe/Warsaw'))
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_utc_text_becomes_device_time():
    s = _src('templates/smart_money.html')
    js = '\n'.join(_fn(s, n) for n in ('_pz', '_pcSec', '_pcHM', '_pcDM', '_utcTxtLocal', '_asUtc'))
    ref = 1764619200  # 01.12.2025 20:00 UTC
    out = _node(js + f"""
console.log(_utcTxtLocal('сигнал від 01.12 19:30:05 UTC УЖЕ ВІДПРАЦЮВАВ', {ref}));
console.log(_utcTxtLocal('зʼявився 01.12.25 о 19:00 UTC · ціна', {ref}));
console.log(_utcTxtLocal('утв. 31.12 23:30 UTC', {ref}));
console.log(_utcTxtLocal('без часу', {ref}));
console.log(new Date(_asUtc('2025-12-01T10:00:00')).getUTCHours(), _asUtc('2025-12-01T10:00:00+00:00'));
""").splitlines()
    assert out[0] == 'сигнал від 01.12 20:30:05 УЖЕ ВІДПРАЦЮВАВ', out
    assert out[1] == 'зʼявився 01.12.25 о 20:00 · ціна', out
    assert out[2] == 'утв. 01.01 00:30', out   # минулий рік → новий рік місцевого часу
    assert out[3] == 'без часу'
    assert out[4] == '10 2025-12-01T10:00:00+00:00'


def test_log_details_go_through_the_converter():
    s = _src('templates/smart_money.html')
    assert 'esc(_utcTxtLocal(s.detail, s.t))' in s
    assert "_utcTxtLocal(String(e.detail), e.t)" in s
    assert "_utcTxtLocal(e.detail, e.t) : e.detail)" in s
    assert 'toISOString' not in s


def test_naive_server_iso_is_utc():
    d = _src('templates/dashboard.html')
    assert 'new Date(stats.last_run)' not in d and 'new Date(job.next_run)' not in d
    st = _src('templates/settings.html')
    assert 'data-utc-hm="20:00"' in st and 'setUTCHours' in st


def test_cabinet_access_date_is_local():
    a = _src('web/admin_pages.py')
    assert 'data-local-date' in a and '_access_html(c)' in a
    assert "'access_ts': access_ts" in _src('web/auth.py')


def test_magnet_chip_translated_and_usdt_shown():
    app = _src('infosite/js/app.js')
    assert '"🧲 " + cvT("магніт")' in app and 'cvT(liqBarsLbl(liq.bars))' in app
    css = _src('infosite/css/style.css')
    assert '#rec-tbl .rec-sym .sym-q{display:none}' not in css
    assert re.search(r'#rec-tbl \.rec-sym \.sym-q\{display:inline-block;flex:0 1 auto;min-width:0;overflow:hidden', css)
    assert '#rec-tbl .rec-sym .sym-b{flex:0 0 auto}' in css


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('OK', k)
