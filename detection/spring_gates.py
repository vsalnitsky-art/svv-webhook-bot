"""🌀 / 🔭 ВОРОТА «ЧЕРЕЗ ПРУЖИНУ» для обох таблиць (вимога 10.11) — ЧИСТІ правила.

Дослівно: «Додай такі ж фільтри як "🔔 Через VSV-SBR" і для обох пружин окремо
кожен» + «Монети "Пружина" WATCHLIST, які проходять ворота (виділи ці монети в
таблиці)».

Той самий принцип, що в VSV-воротах:
- «Через …» — монета стоїть у ВКЛАДЦІ таблиці того самого боку, що й сигнал
  (вкладки 🟢 LONG / 🔴 SHORT рахуються ТИМ САМИМ правилом, що `_sprFilter` на
  сторінці: потенціал у бік більший за протилежний і стан не «без заряду»);
- «за банером …» — ще й банер «Куди накручено» (`spring_coil.aggregate`) має
  той самий напрямок. ⚖ / замало заряджених → відмова.
«Невідомо» ≠ «за напрямком»: монети немає в таблиці → відмова.
Жодного I/O — дані подає сканер.

🧭 НАПРЯМОК — ЗА ⚠ АНОМАЛІЯМИ (вимога 18.11, ЗАМІЩУЄ «вкладка таблиці»).
Дослівно: «напрямок руху, який пропонує таблиця пружин, часто не встигає
оновитись і суперечить… орієнтуватись саме по показниках аномалії, в яку
сторону відбувались певні рухи ціни». Пружина відповідає за «накручена / в
таблиці», а БІК дає `ai_signals.anomaly_direction` (`adir`):
• `dir` LONG/SHORT → бік воріт;
• `mixed` (рухи в обидва боки близькі за силою) → відмова, напрямку немає;
• `weak` / `none` (аномалії мовчать) або `adir` недоступний → фолбек на
  вкладку Пружини (позначено в чипі «вкладка»).
"""
from typing import Dict, Optional, Tuple

SIDES = ('LONG', 'SHORT')
TAG_WL = '🌀Пружина-WL'
TAG_XS = '🔭Пружина-скан'
NAME = {TAG_WL: '🌀 Пружина (WATCHLIST)', TAG_XS: '🔭 Пружина — скан біржі'}


def _f(x) -> float:
    try:
        v = float(x)
        return v if v == v else 0.0
    except (TypeError, ValueError):
        return 0.0


def tab_side(rec: Optional[Dict]) -> Optional[str]:
    """Вкладка монети в таблиці (дзеркало JS `_sprFilter`): LONG / SHORT / None."""
    if not isinstance(rec, dict) or rec.get('ok') is False:
        return None
    if (rec.get('state') or 'flat') == 'flat':
        return None
    pl, ps = _f(rec.get('pot_long')), _f(rec.get('pot_short'))
    if pl > ps:
        return 'LONG'
    if ps > pl:
        return 'SHORT'
    return None


def dir_of(rec: Optional[Dict], adir: Optional[Dict] = None) -> Tuple[Optional[str], str, str]:
    """→ (бік, джерело, підпис). Джерело: 'anom' (за аномаліями) · 'mixed'
    (аномалії суперечливі — боку немає) · 'tab' (аномалії мовчать → вкладка)."""
    if isinstance(adir, dict):
        st = adir.get('state')
        if st == 'dir' and adir.get('dir') in SIDES:
            return adir['dir'], 'anom', f"аномалії {adir['dir']}"
        if st == 'mixed':
            return None, 'mixed', (f"аномалії суперечливі ▲{_f(adir.get('up')):.2f}"
                                   f"/▼{_f(adir.get('dn')):.2f}")
    t = tab_side(rec)
    quiet = 'аномалій немає' if (isinstance(adir, dict) and adir.get('state') == 'none') \
        else ('аномалії слабкі' if isinstance(adir, dict) else 'аномалії недоступні')
    return t, 'tab', f'{quiet} → вкладка {t or "⚖"}'


def banner_side(agg: Optional[Dict]) -> Optional[str]:
    """Напрям банера «Куди накручено»: лише коли заряджених достатньо."""
    if not isinstance(agg, dict) or agg.get('enough') is False:
        return None
    d = agg.get('lean')
    return d if d in SIDES else None


def passes_gates(rec: Optional[Dict], settings: Dict, potential=None,
                 adir: Optional[Dict] = None) -> Tuple[bool, Optional[str], str]:
    """Монета «проходить ворота» Пружини → (ok, бік, причина) — для кантa в
    таблиці й «Рекомендованих». ТЕ САМЕ правило, що «Через Пружину-…»
    (`gates_check`, вимога 29.11): ворота Пружини увімкнені → бік, у який вони
    пропускають; вимкнені → кожна монета таблиці. Бік для показу — за ⚠
    аномаліями / вкладкою, інакше більший потенціал."""
    if not isinstance(rec, dict) or rec.get('ok') is False:
        return False, None, 'немає запису'
    side, _src, _lbl = dir_of(rec, adir)
    if side is None:
        pl, ps = _f(rec.get('pot_long')), _f(rec.get('pot_short'))
        order = ['LONG', 'SHORT'] if pl >= ps else ['SHORT', 'LONG']
    else:
        order = [side] + [x for x in SIDES if x != side]
    first_why = ''
    for sd in order:
        ok, _l, why = gates_check(rec, sd, settings, potential)
        if ok:
            return True, sd, ''
        first_why = first_why or why
    return False, order[0], first_why


STATE_UA = {'building': '⏳ заряджається', 'flat': '😴 без заряду',
            'fired': '💥 вистрілила'}


def scan_member(row: Optional[Dict], wl_rec: Optional[Dict], min_charge) -> Tuple[Optional[Dict], str]:
    """Запис, за яким судимо монету в 🔭 таблиці скану → (запис, джерело).

    Монети WATCHLIST у таблицю скану НЕ потрапляють (вони вже в 🌀 Пружині),
    тож для них «в таблиці скану» = пройшла б її відбір: 🌀 заряджена і заряд
    ≥ фільтра скану — за ТИМ САМИМ записом бота (ті самі закриті 1h-бари)."""
    if isinstance(row, dict):
        return row, 'скан'
    if isinstance(wl_rec, dict):
        st, ch = wl_rec.get('state'), _f(wl_rec.get('charge'))
        if st == 'charged' and ch >= _f(min_charge):
            return wl_rec, 'WATCHLIST'
        # ⚠️ Справжня причина, а не голе «немає в таблиці»: монета WATCHLIST
        # у таблицю скану не потрапляє ніколи, тож судимо за відбором скану.
        if st != 'charged':
            return None, f'WATCHLIST: стан {STATE_UA.get(st, st or "—")}, а не 🌀 заряджена'
        return None, f'WATCHLIST: заряд {ch:.0f} < {_f(min_charge):.0f} (фільтр скану)'
    return None, ''


def gates_check(rec: Optional[Dict], side: str, settings: Optional[Dict] = None,
                potential=None) -> Tuple[bool, str, str]:
    """Ворота самої «Пружини» для монети в бік сигналу → (ok, підпис, причина).

    ТІ САМІ пороги, що 🌀 «потенціал ≥» (`spring_gate_enabled`/`spring_min_pot`)
    і 🔋 «заряд ≥» (`spring_charge_gate_enabled`/`spring_min_charge`); вимкнені
    ворота не діють (монета проходить уже тим, що стоїть у таблиці)."""
    if settings is None:            # налаштувань не дали → лише «в таблиці»
        return True, 'в таблиці', ''
    s = settings
    lbl = []
    if s.get('spring_gate_enabled', True):
        need = _f(s.get('spring_min_pot', 40))
        pot = potential(rec, side) if potential else None
        if pot is None:
            pot = _f(rec.get('pot_long' if side == 'LONG' else 'pot_short'))
        lbl.append(f'пот.{side[0]} {_f(pot):.0f}≥{need:.0f}')
        if _f(pot) < need:
            return False, ' · '.join(lbl), f'потенціал {side} {_f(pot):.0f} < {need:.0f}'
    if s.get('spring_charge_gate_enabled', False):
        need = _f(s.get('spring_min_charge', 50))
        lbl.append(f'заряд {_f(rec.get("charge")):.0f}≥{need:.0f}')
        if _f(rec.get('charge')) < need:
            return False, ' · '.join(lbl), f'заряд {_f(rec.get("charge")):.0f} < {need:.0f}'
    return True, ' · '.join(lbl) or 'в таблиці', ''


def book_decide(tag: str, rec: Optional[Dict], banner: Optional[str], side: str,
                need_banner: bool = False, src: str = '',
                adir: Optional[Dict] = None, settings: Optional[Dict] = None,
                potential=None) -> Tuple[bool, bool, str, str]:
    """(applies, ok, chip, reason) воріт однієї «Пружини».

    🌀 ВИМОГА 29.11 (ЗАМІЩУЄ «бік за ⚠ аномаліями / вкладкою» 10.11-18.11):
    «Через Пружину-…» = монета Є в таблиці цієї Пружини і проходить ворота
    самої Пружини (🌀 потенціал у бік сигналу ≥ / 🔋 заряд ≥), коли вони
    увімкнені; ворота вимкнені → проходить кожна монета таблиці. Напрямку
    вкладки / аномалій тут більше НЕМАЄ (`adir` лишився для сумісності)."""
    side = str(side or '').upper()
    name = NAME.get(tag, tag)
    if side not in SIDES:
        return (False, True, '', '')
    bn = f' · банер {banner or "⚖"}' if need_banner else ''
    where = f' · {src}' if src and src != 'скан' else ''
    if rec is None:
        if src and src != 'скан':
            return (True, False, f'{tag}[{src}{bn}]:✗',
                    f'{name}: {src} — у таблицю скану не пройшла б (сигнал {side} відхилено)')
        return (True, False, f'{tag}[немає в таблиці{bn}]:✗',
                f'{name}: монети немає в таблиці (сигнал {side} відхилено)')
    ok, lbl, why = gates_check(rec, side, settings, potential)
    if not ok:
        return (True, False, f'{tag}[{lbl}{bn}{where}]:✗',
                f'{name}: {why} (сигнал {side} відхилено)')
    if need_banner and banner != side:
        return (True, False, f'{tag}[{lbl}{bn}{where}]:✗',
                f'{name}: банер «Куди накручено» {banner or "⚖"}, а сигнал {side}')
    return (True, True, f'{tag}[{lbl}{bn}{where}]:✓', '')


def banner_only_decide(tag: str, banner: Optional[str], side: str) -> Tuple[bool, bool, str, str]:
    """«за банером Пружини-…» без «Через Пружину-…» (вимога 17.11): сигнал
    лише в бік банера «Куди накручено» цієї Пружини; ⚖ / немає даних → відмова."""
    side = str(side or '').upper()
    name = NAME.get(tag, tag)
    if side not in SIDES:
        return (False, True, '', '')
    if banner == side:
        return (True, True, f'{tag}[банер {banner}]:✓', '')
    return (True, False, f'{tag}[банер {banner or "⚖"}]:✗',
            f'{name}: банер «Куди накручено» {banner or "⚖ без напрямку"}, а сигнал {side}')


def banner_decide(tag: str, banner: Optional[str], side: str) -> Tuple[bool, bool, str, str]:
    """⚖ Ворота за банером «SMC Forecast» (вимога 11.11): банер LONG → лише
    LONG-сигнали, SHORT → лише SHORT; ⚖ рівновага / замало заряджених / немає
    даних → відмова («невідомо» ≠ «за напрямком»)."""
    side = str(side or '').upper()
    if side not in SIDES:
        return (False, True, '', '')
    if banner == side:
        return (True, True, f'{tag}[{banner}]:✓', '')
    return (True, False, f'{tag}[{banner or "⚖"}]:✗',
            f'⚖ SMC Forecast {tag.lstrip("⚖")}: банер {banner or "⚖ без напрямку"}, '
            f'а сигнал {side} (відхилено)')
