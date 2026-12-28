"""28.12: швидкий старт інфосайту — старт чекає лише графік і банери (паралельно),
таблиці не тримають LOADING; свіжий кеш банерів = готово; банери бот тримає
свіжими ЗАВЖДИ; конфіг стиснення nginx без повтору `gzip on`."""
import os, re
ROOT = os.path.dirname(os.path.abspath(__file__))
APP = open(os.path.join(ROOT, 'infosite/js/app.js'), encoding='utf-8').read()
IP = open(os.path.join(ROOT, 'web/info_portal.py'), encoding='utf-8').read()


def test_boot_waits_only_for_chart_and_banners_in_parallel():
    b = APP[APP.index('  function boot() {'):]
    b = b[:b.index('.then(revealApp)') + 20]
    assert 'Promise.all([c0.then(waitInitialCoin), waitBanners()]).then(revealApp);' in b
    assert 'Promise.all([loadUniverse(), loadRows(), loadCoin(true)' not in b
    assert '[loadUniverse, loadRows, loadPaper, loadRec, loadQm, loadRdy].forEach' in b
    assert 'BOOT_RETRY_MS = 1500' in APP and 'now - lastTry >= BOOT_RETRY_MS' in APP


def test_fresh_browser_cache_of_banners_counts_as_ready():
    assert 'SPB.bootCache = c;' in APP
    assert 'BOOT_BANNER_CACHE_MS = 10 * 60 * 1000' in APP
    assert 'spbHasBoth(c)' in APP


def test_banners_are_kept_warm_without_viewers():
    src = IP[IP.index('def warm_plan'):IP.index('def _warm_seen_from_front')]
    ns = {'WARM_IDLE': 60.0, 'WARM_RETRY': 1.0, 'WARM_EVERY': {'ban': 5.0, 'rec': 5.0}}
    exec(src, ns)
    warm = {('ban',): {'seen': 0.0, 'try': 0.0, 'pin': True}, ('rec',): {'seen': 0.0, 'try': 0.0}}
    drop, due = ns['warm_plan'](warm, {}, 1000.0)
    assert drop == [('rec',)] and due == [('ban',)]
    assert "WARM_PINNED = ('ban',)" in IP and '_warm_pin_seed()' in IP


def test_nginx_gzip_snippet_is_safe():
    s = open(os.path.join(ROOT, 'deploy/nginx-gzip.conf'), encoding='utf-8').read()
    lines = [l.strip() for l in s.splitlines() if l.strip() and not l.strip().startswith('#')]
    assert not any(re.match(r'gzip\s+on', l) for l in lines)
    assert any(l.startswith('gzip_types') and 'application/javascript' in l and 'application/json' in l for l in lines)
    assert 'gzip_proxied any;' in lines


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
