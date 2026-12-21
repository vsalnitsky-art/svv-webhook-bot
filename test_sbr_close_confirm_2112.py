"""🐞 21.12: сигнал SBR 1H пішов у Telegram, а на графіку кабінету його немає
(Forex, свічки Yahoo). Бар, після якого біржа ще не віддала наступного, —
не підтверджений; графік такий результат не кешує до наступного закриття."""
import sys, types
sys.path.insert(0, '.')
from detection import sbr_signals as sb


def _bars(n, t0, step):
    return [{'t': (t0 + i * step) * 1000, 'o': 1, 'h': 1, 'l': 1, 'p': 1} for i in range(n)]


def test_last_bar_without_successor_is_not_closed():
    step = 3600
    b = _bars(5, 0, step)                      # останній бар відкрився 4·3600
    close = 5 * step
    # щойно після закриття: нового бару ще немає → останній не підтверджено
    assert len(sb.closed_bars(b, step, close + 3)) == 4
    assert not sb.closed_confirmed(b, step, close + 3)
    # біржа віддала новий живий бар → підтверджено
    b2 = b + _bars(1, close, step)
    assert len(sb.closed_bars(b2, step, close + 3)) == 5
    assert sb.closed_confirmed(b2, step, close + 3)
    # біржа довго мовчить → після CLOSE_CONFIRM_SEC приймаємо
    assert len(sb.closed_bars(b, step, close + sb.CLOSE_CONFIRM_SEC + 1)) == 5


def test_chart_ttl_retries_until_confirmed():
    import importlib.util, os
    sp = importlib.util.spec_from_file_location('info_portal_t', os.path.join('web', 'info_portal.py'))
    ip = importlib.util.module_from_spec(sp); sp.loader.exec_module(ip)
    step = 3600
    b = _bars(40, 0, step)
    close = 40 * step
    now = close + 4
    assert ip.sbr_ttl(b, '1h', now) == now + ip.SBR_RETRY_SEC
    b2 = b + _bars(1, close, step)
    assert ip.sbr_ttl(b2, '1h', now) == ip.next_close(now, '1h') + ip.SETTLE_SEC


def test_parts_use_the_ttl():
    src = open('web/info_portal.py', encoding='utf-8').read()
    i = src.index("if kind == 'sbr':")
    j = src.index("if kind == 'pd':", i)
    assert src[i:j].count('sbr_ttl(sk, tf, now)') == 3


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
