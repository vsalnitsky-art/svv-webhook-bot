"""28.12: P&L-період за замовчуванням 7Д · закриті угоди за обраним періодом ·
ЄДИНИЙ довідник причин закриття (Python ↔ бот ↔ інфосайт) · переклади · QM-паличка."""
import importlib.util, json, os, re, subprocess
ROOT = os.path.dirname(os.path.abspath(__file__))


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


CR = _mod('cr_t', 'detection/close_reasons.py')
BOT = open(os.path.join(ROOT, 'templates/smart_money.html'), encoding='utf-8').read()
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()


def _js_obj(src, name):
    m = re.search(r'(?:const|var) ' + name + r' = (\{.*?\});', src)
    assert m, name
    return json.loads(m.group(1))


def test_close_label_tells_who_held_the_level():
    assert CR.close_label({'reason': 'manual_sl', 'sl_kind': 'trail'}) == 'Трейлінг-стоп бота'
    assert CR.close_label({'reason': 'manual_sl', 'sl_kind': 'user'}) == 'Manual SL (ручний)'
    assert CR.close_label({'reason': 'manual_tp', 'tp_src': 'auto'}) == 'TP-2 бота'
    assert CR.close_label({'reason': 'manual_sl'}) == 'Manual SL'
    assert CR.close_label({'reason': 'bos_3_partial'}) == 'Частковий вихід BOS-3'
    assert CR.label('btc_flip', icon=True).startswith('₿ ')


def test_every_reason_the_bot_produces_has_a_label():
    tm = open(os.path.join(ROOT, 'detection/trade_manager.py'), encoding='utf-8').read()
    codes = set(re.findall(r"reason=['\"]([a-z_0-9]+)['\"]", tm))
    codes |= set(re.findall(r"return \('([a-z_0-9]+_exit|ai_exit|qm_time|pilot_target)'", tm))
    codes -= {'side', 'sl', 'tp', 'sl_price', 'tp_price', 'manual_tp1'}
    miss = [c for c in codes if CR.entry(c) is None]
    assert not miss, miss


def test_bot_and_infosite_mirror_the_python_book():
    bl = _js_obj(BOT, 'CLOSE_REASON_LABEL')
    assert bl == {k: f'{v[0]} {v[1]}' for k, v in CR.REASONS.items()}
    assert _js_obj(BOT, 'SL_KIND_LABEL') == {k: f'{v[0]} {v[1]}' for k, v in CR.SL_KIND.items()}
    assert _js_obj(BOT, 'TP_SRC_LABEL') == {k: f'{v[0]} {v[1]}' for k, v in CR.TP_SRC.items()}
    assert _js_obj(APP, 'PP_REASON') == {k: v[1] for k, v in CR.REASONS.items()}
    assert _js_obj(APP, 'PP_REASON_DETAIL') == {k: v[2] for k, v in CR.REASONS.items()}
    assert _js_obj(APP, 'PP_SL_KIND') == {k: v[1] for k, v in CR.SL_KIND.items()}
    assert _js_obj(APP, 'PP_TP_SRC') == {k: v[1] for k, v in CR.TP_SRC.items()}
    # TM: підпис і опис — із довідника; вердикт правила виходу йде в опис
    tm = open(os.path.join(ROOT, 'detection/trade_manager.py'), encoding='utf-8').read()
    assert "_close_reasons().label(reason, icon=True)" in tm
    assert "pos['_exit_why']" in tm and "(pos or {}).get('_exit_why')" in tm


def test_every_label_is_translated():
    js = r"""
global.window = global; require(process.argv[1]);
const D = global.VSV_I18N_DICTIONARIES, keys = JSON.parse(process.argv[2]);
const miss = [];
for (const l of ['en','ru','pl','de','es']) for (const k of keys) if (!(D[l] && D[l][k])) miss.push(l + ':' + k);
console.log(JSON.stringify(miss));
"""
    keys = sorted({v[1] for v in CR.REASONS.values()} | {v[2] for v in CR.REASONS.values()}
                  | {v[1] for v in CR.SL_KIND.values()} | {v[1] for v in CR.TP_SRC.values()})
    out = subprocess.run(['node', '-e', js, os.path.join(ROOT, 'infosite/js/i18n-ui.js'), json.dumps(keys)],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == []


def test_closed_rows_follow_the_period():
    ip = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()
    src = ip[ip.index('def closed_in_period'):ip.index('\n\n\n', ip.index('def closed_in_period'))]
    ns = {'PAPER_CLOSED_SHOW': 50, 'PAPER_CLOSED_PERIOD_MAX': 500}
    exec(src, ns)
    f = ns['closed_in_period']
    rows = [{'closed_at': t} for t in (100, 200, 300, 400)]
    assert [r['closed_at'] for r in f(rows, 150, 350)] == [300, 200]
    assert [r['closed_at'] for r in f(rows)] == [400, 300, 200, 100]
    assert "closed_in_period(_src, a.get('from'), a.get('to'))" in ip


def test_period_defaults_and_bot_filter():
    # інфосайт: на старті 7Д, день = сьогодні, період = 1-ше число … сьогодні
    assert 'PP.period = ppPeriodBoot();' in APP and 'mode: "7d"' in APP
    assert 'new Date(d.getFullYear(), d.getMonth(), 1)' in APP
    assert 'localStorage.getItem(PP_KEY)' not in APP
    # бот: те саме + закриті таблиці фільтруються тим самим періодом
    assert "Object.assign(B.period, _tmPeriodBoot())" in BOT
    assert "_tmClosedInPeriod(rawClosed, _TMS.real.period)" in BOT
    assert "_tmClosedInPeriod(d.shadow_closed || [], _TMS.paper.period)" in BOT
    assert BOT.count('_tmClosedRefresh();') >= 2


def test_qm_badge_stripe_is_yellow():
    css = open(os.path.join(ROOT, 'infosite/css/style.css'), encoding='utf-8').read()
    assert '.rec-badge.qm-badge:before,.qm-badge:before{background:var(--brand)!important}' in css


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
