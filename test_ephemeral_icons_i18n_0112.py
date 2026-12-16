"""01.12: SBR / ⚠ Сигнали / Обсяг — разові (не запамʼятовуються, скидаються на
зміні монети) · поле тексту не рухає графік · ланцюг джерел іконок монет ·
переклад особистого кабінету й адмін-сторінок."""
import importlib.util
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def _read(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return f.read()


def _ap():
    sp = importlib.util.spec_from_file_location('ap_t', os.path.join(ROOT, 'web/admin_pages.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_ephemeral_layers_not_saved_and_reset_on_coin_change():
    s = _read('infosite/js/app.js')
    assert 'var EPHEMERAL_LAYERS = ["show_sbr", "show_anom", "show_qm", "show_poc"]' in s
    assert 'if (EPHEMERAL_LAYERS.indexOf(k) < 0)' in s
    assert 'ephemeralReset(sym)' in s
    t = _read('infosite/js/chart-tools.js')
    assert 'function volumeOff()' in t and 'volumeOff:volumeOff' in t


def test_signals_button_sits_next_to_sbr():
    s = _read('infosite/js/app.js')
    i = s.index('sbrCtl()')
    j = s.index('show_anom', i)
    k = s.index('shlCtl()', i)
    assert i < j < k


def test_text_input_does_not_scroll_the_chart():
    t = _read('infosite/js/chart-tools.js')
    assert 'preventScroll:true' in t


def test_coin_icon_chain_covers_exchange_catalogues():
    s = _read('infosite/js/app.js')
    for host in ('spothq', 'static.okx.com', 'bin.bnbstatic.com', 'icon.gateimg.com',
                 'assets.coincap.io', 'img/coin-generic.svg'):
        assert host in s, host
    assert 'vsvCoinIconNext' in s and 'onerror="vsvCoinIconNext(this)"' in s
    js = ("global.window={};" + re.search(r'var COIN_ICON_ALIAS[\s\S]*?\n  };', s).group(0) +
          "var img={a:{},getAttribute(k){return this.a[k]},setAttribute(k,v){this.a[k]=v},src:''};"
          "var L=coinIconSrcs('pepe','PEPE');img.src=L[0];img.setAttribute('data-alt',L.slice(1).join('|'));"
          "var seen=[img.src];for(var i=0;i<8;i++){window.vsvCoinIconNext(img);seen.push(img.src)}"
          "console.log(JSON.stringify(seen));")
    out = json.loads(subprocess.check_output(['node', '-e', js]).decode())
    assert out[0].endswith('/pepe.svg') and 'okx' in out[1] and 'PEPE.png' in out[2]
    assert out[-1] == 'img/coin-generic.svg'


def test_admin_shell_has_i18n_and_language_slot():
    m = _ap()
    c = {'email': 'u', 'role': 'Користувач', 'home': '/info/'}
    html = m.render_cabinet(c, '/info/')
    assert 'id="top-language"' in html
    for n in ('config.js', 'i18n-dictionaries.js', 'i18n-patterns.js', 'i18n-ui.js', 'i18n.js'):
        assert '/info/js/' + n in html, n
    assert html.index('i18n-ui.js') < html.index('i18n.js?')
    assert 'id="top-language"' in m.render_list('a', '/info/')


def test_cabinet_strings_have_translations():
    s = _read('infosite/js/i18n-ui.js')
    for k in ('👤 Профіль', '🔑 Змінити пароль', 'Повторіть пароль', 'Новий пароль (мін. 8)',
              '⚠️ Telegram ще не привʼязано — сповіщення не дійдуть.'):
        assert json.dumps(k, ensure_ascii=False) in s, k
    js = ("global.window={};require(%r);var D=window.VSV_I18N_DICTIONARIES;"
          "console.log(JSON.stringify(['ru','en','pl','de','es'].map(l=>D[l]['👤 Профіль'])))"
          % os.path.join(ROOT, 'infosite/js/i18n-ui.js'))
    out = json.loads(subprocess.check_output(['node', '-e', js]).decode())
    assert "['не діє: вимкнено']" in s
    assert out == ['👤 Профиль', '👤 Profile', '👤 Profil', '👤 Profil', '👤 Perfil']


def test_tg_link_message_is_translatable_0112():
    src = _read('web/admin_pages.py')
    assert "'<span>Відкрийте бота і натисніть «Start» — Telegram привʼяжеться до цього акаунта.</span> '" in src
    assert '<span>Відкрити</span> @' in src and '<span>(посилання діє 30 хв, одноразове).</span>' in src
    ui = _read('infosite/js/i18n-ui.js')
    for k in ('Відкрийте бота і натисніть «Start» — Telegram привʼяжеться до цього акаунта.',
              '(посилання діє 30 хв, одноразове).', 'Лист надіслано на', '✓ Схвалити (30 днів)'):
        assert json.dumps(k, ensure_ascii=False) in ui, k


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f()
            print('ok', n)
