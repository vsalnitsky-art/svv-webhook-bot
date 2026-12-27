"""16.12: QM ↔ банер VSV-Trend (попередження «проти тренду») · лоадер без «VSV»
· тумблер «Дані зон» · кнопка QM зі станами."""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import quasimodo as qm  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
SM = open(os.path.join(ROOT, 'templates/smart_money.html'), encoding='utf-8').read()


def test_trend_vs_and_label():
    assert qm.trend_vs('LONG', 'SHORT') == 'against'
    assert qm.trend_vs('SHORT', 'SHORT') == 'with'
    assert qm.trend_vs('LONG', 'FLAT') == 'none' and qm.trend_vs('LONG', None) == 'none'
    assert 'ПРОТИ тренду' in qm.trend_label('against', 'SHORT')
    assert '⚖ рівновага' in qm.trend_label('none', 'FLAT')


def test_signal_text_carries_trend():
    d = {'side': 'LONG', 'entry': 1.0, 'qml': 0.98, 'sl': 0.97, 'tp1': 1.02, 'score': 70, 'grade': 'B',
         'trend': 'against', 'trend_dir': 'SHORT'}
    t = qm.signal_text('ONDOUSDT', d, 'wl')
    assert 'VSV-Trend 🔴 SHORT' in t and 'ПРОТИ тренду' in t
    assert 'VSV-Trend' not in qm.signal_text('ONDOUSDT', dict(d, trend=None), 'wl')


def test_trade_trend_view():
    pos = {'side': 'LONG', 'qm': {'trend': 'with', 'trend_dir': 'LONG'}}
    v = qm.trade_trend_view(pos, 'SHORT')
    assert v['open'] == 'with' and v['now'] == 'against' and v['now_dir'] == 'SHORT'
    assert qm.trade_trend_view({'side': 'LONG'}, 'SHORT') is None


def test_tg_text_warns_against_trend():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ip_qm1612', os.path.join(ROOT, 'web', 'info_portal.py'))
    ip = importlib.util.module_from_spec(spec); spec.loader.exec_module(ip)
    r = {'symbol': 'ONDOUSDT', 'side': 'LONG', 'stage': 'signal', 'plan': {'entry': 1, 'sl': 0.9, 'tp1': 1.1},
         'score': 70, 'grade': 'B', 'trend': 'against', 'trend_dir': 'SHORT'}
    assert 'Проти тренду' in ip.qm_tg_text(r)
    assert 'Проти тренду' not in ip.qm_tg_text(dict(r, trend='with'))
    assert 'trend_now' in ip._QM_KEYS and 'qm_trend' in ip._PAPER_POS_KEYS


def test_ui_trend_badges():
    assert 'function qmTrendBadge' in APP and 'ppTrendMark(p)' in APP and 'qmTrendOfRow(r)' in APP
    assert 'pos.warn = "ПРОТИ ТРЕНДУ VSV-Trend · TP1 ½"' in APP   # 16.12: над об'єктом позиції
    assert 'qmTradeTrendHTML(p)' in SM and SM.count('${qmTradeTrendHTML(p)}') == 2
    assert '_qmTrendBadge(' in SM


def test_loader_not_recreated():
    i = APP.index('function setLoading(sub)')
    body = APP[i:i + 1600]
    assert 'querySelector(".chart-loading")' in body and 'alt=""' in body and "img/logo.png" in body
    assert 'alt="VSV"' not in body


def test_zone_data_toggle():
    assert 'localStorage.getItem(ZD_KEY) !== "0"' in APP       # 16.12: за замовчуванням увімкнено
    i = APP.index('function boxesOf(c)')
    body = APP[i:i + 2600]
    assert 'zd = zoneDataOn()' in body
    # 16.12 (друга правка): вимкнено → прибирається ЛИШЕ текст, смуги лишаються
    # 21.12: без даних обсягу смуг немає (vHas), з даними — лишаються
    assert 'quiet: !zd' in body and 'topPct: vHas ? v.hi_pct' in body
    assert 'if (quiet || bh < 8 * vr) return;' in APP and '!b.quiet' in APP
    idx = open(os.path.join(ROOT, 'infosite/index.html'), encoding='utf-8').read()
    # 27.12: «Дані зон» — у верхньому ряду кнопок одразу за QM (zdBtnPlace)
    assert 'id="iw-zdata"' in idx and 'zdBtnPlace' in APP


def test_qm_button_states():
    for k in ('function qmProbe', 'function qmState', 'function qmBtnClick', 'qm-k-', '"show_qm") { qmBtnClick(); return; }'):
        assert k in APP, k
    assert '● угода' in APP and 'історія' in APP


def test_i18n_block():
    js = ("require('./infosite/js/i18n-ui.js');const D=globalThis.VSV_I18N_DICTIONARIES;"
          "const ks=['⚠ проти тренду','Дані зон','● угода','QM — по цій монеті немає ні сетапу, ні угод Quasimodo'];"
          "for(const l of ['en','ru','pl','de','es'])for(const k of ks)if(!D[l][k])throw new Error(l+' '+k);console.log('ok')")
    out = subprocess.run(['node', '-e', js], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == 'ok', out.stderr


if __name__ == '__main__':
    n = 0
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
    print(f'OK {n}')
