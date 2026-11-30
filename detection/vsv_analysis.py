"""🧠 VSV·AI · аналіз монети з таблиці VSV SIGNALS (вимога 30.11).

Розгорнутий аналіз «як у трейдера»: що показують показники, у якому режимі
ринок, які сценарії ймовірні (LONG / SHORT), яка попередня оцінка, що буде
підтвердженням руху і висновок. Аналіз живе, поки монета в таблиці VSV
SIGNALS, і періодично перераховується (`web/info_portal.vsv_analysis_*`).

ЧИСТИЙ модуль, без I/O. Вхід — рядок VSV SIGNALS (ті самі числа, що в
таблиці: заряд, стиснення, ATR-перцентиль, обсяг, амплітуда, фаза, VSV Score,
`hint` = ймовірний напрямок зі складовими і ФАКТИЧНОЮ точністю журналу).

📚 БАЗА СЦЕНАРІЇВ `SCENARIOS` — архетипи поведінки ціни після стиснення /
в імпульсі (Bollinger / TTM squeeze → volatility expansion, liquidity sweep,
order-flow divergence, absorption, mean reversion після виснаження, затяжний
range). Кожен архетип: умова над ознаками → сила 0..1, опис, підтвердження,
скасування. Аналіз ранжує ті, що збіглись.

⚠️ Усі тексти — ШАБЛОНИ з `{}` замість чисел (`_t`): інфосайт перекладає їх
словником шаблонів (`i18n-patterns`), тож аналіз показується мовою
користувача. Знак числа (+ / −) — частина ШАБЛОНУ, у `{}` лише модуль числа.
Це оцінка за правилами, а НЕ статистично гарантований прогноз — тому поруч
завжди фактична точність напрямку з журналу перевірки.
"""
from typing import Dict, List, Optional

VERSION = 1
P_MIN, P_MAX = 25.0, 80.0      # межі попередньої оцінки сценарію
NO_EDGE_ACC = 50.0             # точність журналу нижче — переваги немає
MIN_ACC_N = 20                 # від скількох перевірених точність ураховується


def _f(x, d=None):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return d
    return v if v == v else d


def _n(v, dp=0):
    """Модуль числа без знака — для `{}` шаблону."""
    v = abs(_f(v, 0.0))
    return f'{v:.{dp}f}'


def _t(tpl: str, *vals) -> str:
    """Шаблон з `{}` → текст. Ключ перекладу = сам шаблон."""
    out, i = '', 0
    parts = tpl.split('{}')
    for k, p in enumerate(parts):
        out += p
        if k < len(parts) - 1:
            out += str(vals[i]) if i < len(vals) else '{}'
            i += 1
    return out


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


# ── Ознаки ─────────────────────────────────────────────────────────────────
def features(row: Dict) -> Dict:
    """Рядок VSV SIGNALS → ознаки аналізу (усе, що бракує, — None)."""
    r = row if isinstance(row, dict) else {}
    h = r.get('hint') if isinstance(r.get('hint'), dict) else {}
    parts = {p.get('k'): p for p in (h.get('parts') or []) if isinstance(p, dict)}
    acc = h.get('acc') if isinstance(h.get('acc'), dict) else {}
    sq_b = _f(r.get('squeeze_bars'))
    ch, ch_in = _f(r.get('charge')), _f(r.get('charge_in'))
    flow = parts.get('flow') or {}
    return {
        'charge': ch, 'charge_d': (ch - ch_in) if (ch is not None and ch_in is not None) else None,
        'sq_h': sq_b, 'rank': _f(r.get('atr_rank')), 'vr': _f(r.get('vol_ratio')),
        'amp': _f(r.get('amp_pct')), 'm24': _f(r.get('move24_pct')),
        'impulse': bool(r.get('impulse')), 'ai': bool(r.get('ai_ready')),
        'ai_scen': r.get('ai_scenario'), 'score': _f(r.get('score')), 'grade': r.get('grade'),
        'side': h.get('side') if h.get('side') in ('LONG', 'SHORT') else None,
        'prob': _f(h.get('prob')), 'net': _f(h.get('net'), 0.0),
        'spring': _f((parts.get('spring') or {}).get('s')),
        'flow': _f(flow.get('s')) if flow else None,
        'flow_mixed': bool(flow) and 'конфлікт' in str(flow.get('txt') or ''),
        'trend': _f((parts.get('trend') or {}).get('s')),
        'acc': _f(acc.get('acc')), 'acc_n': int(_f(acc.get('n'), 0) or 0),
        'flip': bool(h.get('flip')),
    }


def _sgn(x, eps=0.05):
    x = _f(x)
    if x is None or abs(x) < eps:
        return 0
    return 1 if x > 0 else -1


def _side_word(s):
    return 'LONG' if s > 0 else 'SHORT'


# ── 📚 База сценаріїв ──────────────────────────────────────────────────────
def _squeeze(f):
    """Наскільки «накручена» пружина: 0..1 (заряд, тривалість, тиша)."""
    ch = _f(f['charge'], 0.0)
    k = _clamp((ch - 45.0) / 45.0, 0.0, 1.0)
    if (f['sq_h'] or 0) >= 12:
        k = min(1.0, k + 0.1)
    if f['rank'] is not None and f['rank'] <= 20:
        k = min(1.0, k + 0.1)
    return 0.0 if f['impulse'] else k


def _bias(f):
    return _f(f['net'], 0.0)


def _sc_squeeze(sign):
    def w(f):
        sq = _squeeze(f)
        if sq <= 0:
            return 0.0
        b = _bias(f) * sign
        return round(sq * _clamp(0.45 + b, 0.15, 1.0), 3)
    return w


def _sc_sweep(sign):
    """Зняття ліквідності з протилежного боку → рух у бік `sign`:
    ціна за 24 год пішла ПРОТИ, а order flow — ЗА."""
    def w(f):
        if _squeeze(f) <= 0.2 or f['m24'] is None or f['flow'] is None:
            return 0.0
        if f['m24'] * sign < -0.7 and f['flow'] * sign > 0.2:
            return round(0.4 + 0.4 * min(1.0, abs(f['flow'])), 3)
        return 0.0
    return w


def _sc_range(f):
    if f['impulse']:
        return 0.0
    k = 0.0
    if f['vr'] is not None and f['vr'] <= 0.8:
        k += 0.35
    if abs(_bias(f)) < 0.15:
        k += 0.35
    if f['flow_mixed'] or (f['flow'] is not None and abs(f['flow']) < 0.15):
        k += 0.2
    return round(min(1.0, k), 3)


def _sc_impulse(sign):
    def w(f):
        if not f['impulse'] or _sgn(f['spring']) != sign:
            return 0.0
        k = 0.6
        if f['flow'] is not None and f['flow'] * sign > 0.2:
            k += 0.25
        if f['vr'] is not None and f['vr'] >= 1.2:
            k += 0.15
        return round(min(1.0, k), 3)
    return w


def _sc_exhaust(f):
    if not f['impulse'] or f['m24'] is None:
        return 0.0
    if abs(f['m24']) >= 6 and (f['flow'] is None or f['flow'] * _sgn(f['m24']) < 0.1):
        return round(min(1.0, 0.4 + abs(f['m24']) / 20.0), 3)
    return 0.0


def _sc_divergence(f):
    if f['m24'] is None or f['flow'] is None:
        return 0.0
    if abs(f['m24']) >= 1.0 and abs(f['flow']) >= 0.3 and _sgn(f['m24']) != _sgn(f['flow']):
        return round(min(1.0, 0.35 + abs(f['flow']) * 0.5), 3)
    return 0.0


def _sc_awaken(f):
    if f['impulse'] or f['vr'] is None or f['vr'] < 1.3 or _squeeze(f) < 0.3:
        return 0.0
    return round(min(1.0, 0.4 + (f['vr'] - 1.3)), 3)


def _sc_long_squeeze(f):
    if f['impulse'] or (f['sq_h'] or 0) < 36:
        return 0.0
    return round(min(1.0, 0.5 + ((f['sq_h'] or 0) - 36) / 48.0), 3)


def _sc_ai(f):
    return 0.8 if f['ai'] else 0.0


def _sc_no_edge(f):
    if f['acc'] is None or f['acc_n'] < MIN_ACC_N or f['acc'] >= NO_EDGE_ACC:
        return 0.0
    return round(min(1.0, 0.5 + (NO_EDGE_ACC - f['acc']) / 20.0), 3)


def _sc_aligned(sign):
    """Перекіс «Пружини» і order flow в один бік — найчистіша перевага."""
    def w(f):
        if f['impulse'] or f['spring'] is None or f['flow'] is None or f['flow_mixed']:
            return 0.0
        if f['spring'] * sign > 0.03 and f['flow'] * sign > 0.2:
            return round(min(1.0, 0.45 + abs(f['flow']) * 0.5 + _squeeze(f) * 0.2), 3)
        return 0.0
    return w


def _sc_conflict(f):
    if f['spring'] is None or f['flow'] is None or f['flow_mixed']:
        return 0.0
    if abs(f['spring']) >= 0.03 and abs(f['flow']) >= 0.2 and _sgn(f['spring'], 0.03) != _sgn(f['flow']):
        return round(min(1.0, 0.45 + abs(f['flow']) * 0.4), 3)
    return 0.0


def _sc_extreme(f):
    if f['impulse'] or f['rank'] is None or f['vr'] is None:
        return 0.0
    if f['rank'] <= 5 and f['vr'] <= 0.5 and _f(f['charge'], 0) >= 75:
        return 0.85
    return 0.0


def _sc_charge_up(f):
    d = f['charge_d']
    return 0.0 if f['impulse'] or d is None or d < 5 else round(min(1.0, 0.35 + d / 30.0), 3)


def _sc_charge_down(f):
    d = f['charge_d']
    return 0.0 if f['impulse'] or d is None or d > -8 else round(min(1.0, 0.35 + abs(d) / 30.0), 3)


def _sc_context(sign):
    """Фон ринку за 24 год і перекіс в один бік, order flow не заперечує."""
    def w(f):
        if f['m24'] is None or f['spring'] is None:
            return 0.0
        if f['m24'] * sign >= 1.0 and f['spring'] * sign > 0.03 and (f['flow'] is None or f['flow'] * sign > -0.2):
            return round(min(1.0, 0.3 + abs(f['m24']) / 10.0), 3)
        return 0.0
    return w


def _sc_fake_impulse(f):
    if not f['impulse'] or f['spring'] is None or f['flow'] is None:
        return 0.0
    if f['flow'] * _sgn(f['spring']) < -0.2:
        return round(min(1.0, 0.5 + abs(f['flow']) * 0.4), 3)
    return 0.0


def _sc_big_target(f):
    if f['amp'] is None or f['amp'] < 10 or _f(f['charge'], 0) < 65:
        return 0.0
    return round(min(1.0, 0.35 + (f['amp'] - 10) / 20.0), 3)


def _sc_flip(f):
    return 0.6 if f['flip'] else 0.0


SCENARIOS = [
    {'key': 'squeeze_up', 'side': 'LONG', 'w': _sc_squeeze(1),
     'title': '📈 Пробій угору після стиснення (volatility expansion)',
     'text': 'Енергія накопичена, перевага доказів — на боці покупців: вихід із діапазону вгору ймовірніший.',
     'confirm': 'Закриття свічки 1H над локальним максимумом діапазону з обсягом вище середнього.',
     'cancel': 'Повернення ціни в діапазон після пробою або пробій мінімуму.'},
    {'key': 'squeeze_down', 'side': 'SHORT', 'w': _sc_squeeze(-1),
     'title': '📉 Пробій униз після стиснення (volatility expansion)',
     'text': 'Енергія накопичена, перевага доказів — на боці продавців: вихід із діапазону вниз ймовірніший.',
     'confirm': 'Закриття свічки 1H під локальною підтримкою з обсягом вище середнього.',
     'cancel': 'Повернення ціни в діапазон після пробою або пробій максимуму.'},
    {'key': 'sweep_up', 'side': 'LONG', 'w': _sc_sweep(1),
     'title': '🪤 Зняття ліквідності знизу → рух угору (liquidity sweep)',
     'text': 'Ціна за добу знизилась, але агресія покупців росте: падіння може бути збором стопів перед розворотом угору.',
     'confirm': 'Швидке повернення ціни вище пробитої підтримки (reclaim) з обсягом.',
     'cancel': 'Закріплення ціни під підтримкою на закритті 1H.'},
    {'key': 'sweep_down', 'side': 'SHORT', 'w': _sc_sweep(-1),
     'title': '🪤 Зняття ліквідності зверху → рух униз (liquidity sweep)',
     'text': 'Ціна за добу зросла, але агресія продавців росте: зростання може бути збором стопів перед розворотом униз.',
     'confirm': 'Швидке повернення ціни нижче пробитого опору з обсягом.',
     'cancel': 'Закріплення ціни над опором на закритті 1H.'},
    {'key': 'range', 'side': None, 'w': _sc_range,
     'title': '↔ Боковик ще триває (range)',
     'text': 'Обсяг низький, явної переваги сторін немає — ринок може ще деякий час залишатися в діапазоні.',
     'confirm': 'Ціна тримається в межах діапазону, обсяг не зростає.',
     'cancel': 'Закриття за межею діапазону з обсягом.'},
    {'key': 'impulse_up', 'side': 'LONG', 'w': _sc_impulse(1),
     'title': '🚀 Продовження імпульсу вгору',
     'text': 'Вихід із діапазону вже відбувся вгору; поки покупці підтримують рух, продовження ймовірніше за розворот.',
     'confirm': 'Неглибокий відкат, що тримається над рівнем пробою.',
     'cancel': 'Повернення ціни під рівень пробою.'},
    {'key': 'impulse_down', 'side': 'SHORT', 'w': _sc_impulse(-1),
     'title': '🚀 Продовження імпульсу вниз',
     'text': 'Вихід із діапазону вже відбувся вниз; поки продавці тиснуть, продовження ймовірніше за розворот.',
     'confirm': 'Неглибокий відскок, що тримається під рівнем пробою.',
     'cancel': 'Повернення ціни над рівень пробою.'},
    {'key': 'exhaust', 'side': None, 'w': _sc_exhaust,
     'title': '🔥 Виснаження руху / відкат (mean reversion)',
     'text': 'Рух за добу вже великий, а order flow його не підтримує — зростає ризик відкату проти руху.',
     'confirm': 'Кульмінаційний обсяг і свічка з довгою тінню проти руху.',
     'cancel': 'Нові максимуми / мінімуми з підтримкою обсягу.'},
    {'key': 'divergence', 'side': None, 'w': _sc_divergence,
     'title': '⚠ Дивергенція: ціна проти order flow',
     'text': 'Напрямок ціни за добу і агресія учасників розходяться — сигнал ненадійний, можливий розворот.',
     'confirm': 'Order flow і ціна знову рухаються в один бік.',
     'cancel': 'Дивергенція зникає без розвороту ціни.'},
    {'key': 'awaken', 'side': None, 'w': _sc_awaken,
     'title': '⚡ Обсяг прокидається — старт виходу з компресії',
     'text': 'Після тиші обсяг зростає: це часто передує розширенню волатильності.',
     'confirm': 'Зростання ATR і закриття за межею діапазону.',
     'cancel': 'Обсяг знову падає, ціна лишається в діапазоні.'},
    {'key': 'long_squeeze', 'side': None, 'w': _sc_long_squeeze,
     'title': '⏳ Затяжне стиснення — ризик різкого руху',
     'text': 'Стиснення триває дуже довго; чим довша компресія, тим різкішим буває вихід — у будь-який бік.',
     'confirm': 'Перша свічка з діапазоном і обсягом вище середнього.',
     'cancel': 'Обсяг і волатильність лишаються мінімальними.'},
    {'key': 'ai_setup', 'side': None, 'w': _sc_ai,
     'title': '🤖 VSV·AI бачить сформований сетап',
     'text': 'Модуль VSV·AI зафіксував завершений сценарій входу за аномаліями обсягу.',
     'confirm': 'Наступна свічка в бік сетапу.',
     'cancel': 'Злам структури проти сетапу.'},
    {'key': 'aligned_up', 'side': 'LONG', 'w': _sc_aligned(1),
     'title': '🧭 Перекіс і order flow разом за LONG',
     'text': 'Перекіс «Пружини» і агресія покупців дивляться в один бік — найчистіша перевага для виходу вгору.',
     'confirm': 'Пробій локального максимуму з обсягом.',
     'cancel': 'Order flow розвертається на бік продавців.'},
    {'key': 'aligned_down', 'side': 'SHORT', 'w': _sc_aligned(-1),
     'title': '🧭 Перекіс і order flow разом за SHORT',
     'text': 'Перекіс «Пружини» і агресія продавців дивляться в один бік — найчистіша перевага для виходу вниз.',
     'confirm': 'Пробій локальної підтримки з обсягом.',
     'cancel': 'Order flow розвертається на бік покупців.'},
    {'key': 'conflict', 'side': None, 'w': _sc_conflict,
     'title': '⚔ Конфлікт доказів: перекіс «Пружини» проти order flow',
     'text': 'Накопичена енергія тягне в один бік, а поточна агресія учасників — в інший. Входити до пробою — лотерея; напрямок покаже перший пробій діапазону з обсягом.',
     'confirm': 'Перекіс і order flow знову збігаються.',
     'cancel': 'Пробій діапазону — він і визначає сценарій.'},
    {'key': 'extreme', 'side': None, 'w': _sc_extreme,
     'title': '🧨 Екстремальна компресія — рух близько',
     'text': 'Волатильність на мінімумі історії, обсяг висох, заряд високий: таке поєднання зазвичай передує різкому розширенню діапазону. Напрямок визначить перший пробій.',
     'confirm': 'Свічка з діапазоном вище середнього і обсягом.',
     'cancel': 'Компресія триває без зростання обсягу.'},
    {'key': 'charge_up', 'side': None, 'w': _sc_charge_up,
     'title': '🔋 Енергія продовжує накопичуватись',
     'text': 'Заряд росте з моменту потрапляння в список — пружина стискається далі, пробій ще попереду.',
     'confirm': 'Заряд утримується високим, ATR починає зростати.',
     'cancel': 'Заряд починає знижуватись без пробою.'},
    {'key': 'charge_down', 'side': None, 'w': _sc_charge_down,
     'title': '🪫 Енергія спадає без пробою',
     'text': 'Заряд знижується, а виходу з діапазону не було — стиснення може «розсмоктатись» без сильного руху.',
     'confirm': 'Заряд нижче 65 і обсяг не зростає.',
     'cancel': 'Новий ріст заряду або пробій із обсягом.'},
    {'key': 'ctx_up', 'side': 'LONG', 'w': _sc_context(1),
     'title': '🌤 Позитивний фон підтримує LONG',
     'text': 'Ціна за добу зростає в той самий бік, куди накручена пружина — фон грає на користь виходу вгору.',
     'confirm': 'Утримання ціни над денним відкриттям.',
     'cancel': 'Розворот фону: ціна йде нижче денного мінімуму.'},
    {'key': 'ctx_down', 'side': 'SHORT', 'w': _sc_context(-1),
     'title': '🌧 Негативний фон підтримує SHORT',
     'text': 'Ціна за добу знижується в той самий бік, куди накручена пружина — фон грає на користь виходу вниз.',
     'confirm': 'Утримання ціни під денним відкриттям.',
     'cancel': 'Розворот фону: ціна йде вище денного максимуму.'},
    {'key': 'fake_impulse', 'side': None, 'w': _sc_fake_impulse,
     'title': '🎭 Ризик хибного імпульсу',
     'text': 'Пробій уже відбувся, але order flow йде проти нього — можливий хибний вихід і повернення в діапазон.',
     'confirm': 'Повернення ціни за рівень пробою.',
     'cancel': 'Order flow підтримує напрямок пробою.'},
    {'key': 'big_target', 'side': None, 'w': _sc_big_target,
     'title': '🎯 Великий потенційний хід',
     'text': 'Орієнтовна амплітуда виходу з діапазону велика: у разі пробою рух може бути значним, тому розмір позиції і стоп важливіші за точку входу.',
     'confirm': 'Перша ціль руху — половина амплітуди.',
     'cancel': 'Пробій без продовження (обсяг падає).'},
    {'key': 'flip', 'side': None, 'w': _sc_flip,
     'title': '🔄 Напрямок нещодавно розвернувся',
     'text': 'Оцінка напрямку змінилась недавно — вона ще нестабільна, краще дочекатися підтвердження.',
     'confirm': 'Новий напрямок утримується кілька годин.',
     'cancel': 'Повторний розворот оцінки.'},
    {'key': 'no_edge', 'side': None, 'w': _sc_no_edge,
     'title': '📏 Індикатор без статистичної переваги',
     'text': 'Фактична точність напрямку нижче 50% — показник краще використовувати для визначення режиму ринку, а не як самостійний сигнал на вхід.',
     'confirm': 'Підтвердження власним аналізом структури.',
     'cancel': '—'},
]


def match_scenarios(f: Dict, top: int = 6) -> List[Dict]:
    out = []
    for sc in SCENARIOS:
        try:
            w = float(sc['w'](f) or 0.0)
        except Exception:
            w = 0.0
        if w > 0.05:
            out.append({'key': sc['key'], 'side': sc['side'], 'w': round(w, 3),
                        'title': sc['title'], 'text': sc['text'],
                        'confirm': sc['confirm'], 'cancel': sc['cancel']})
    out.sort(key=lambda x: -x['w'])
    return out[:top]


# ── 1. Показники ───────────────────────────────────────────────────────────
def _m_charge(f):
    ch = f['charge']
    if ch is None:
        return None
    d = f['charge_d']
    if d is not None and round(d) > 0:
        val = _t('{} (+{})', _n(ch), _n(d))
    elif d is not None and round(d) < 0:
        val = _t('{} (−{})', _n(ch), _n(d))
    else:
        val = _n(ch)
    m = ('Високий рівень накопиченої енергії' if ch >= 80 else
         'Енергія накопичена — пружина заряджена' if ch >= 65 else
         'Накопичення енергії триває' if ch >= 45 else 'Енергії мало')
    return {'k': 'charge', 'name': 'Заряд', 'value': val, 'meaning': m,
            'tone': 'up' if ch >= 65 else 'mid'}


def _m_sq(f):
    h = f['sq_h']
    if h is None:
        return None
    m = ('Ринок дуже довго перебуває в стисненні' if h >= 36 else
         'Ринок довго перебуває в режимі стискання' if h >= 12 else
         'Стиснення нещодавно почалось' if h >= 1 else 'Стиснення немає')
    return {'k': 'sq', 'name': 'Стиснення', 'value': _t('{} год', _n(h)), 'meaning': m,
            'tone': 'up' if h >= 12 else 'mid'}


def _m_atr(f):
    r = f['rank']
    if r is None:
        return None
    m = ('Волатильність майже на мінімумі історичного діапазону' if r <= 10 else
         'Волатильність низька відносно власної історії' if r <= 25 else
         'Волатильність помірна' if r <= 60 else 'Волатильність підвищена')
    return {'k': 'atr', 'name': 'ATR', 'value': _t('P{}', _n(r)), 'meaning': m,
            'tone': 'up' if r <= 25 else 'mid'}


def _m_vol(f):
    v = f['vr']
    if v is None:
        return None
    m = ('Обсяг різко знизився — учасники чекають каталізатора' if v <= 0.5 else
         'Обсяг нижче звичайного рівня' if v <= 0.8 else
         'Обсяг у межах норми' if v < 1.3 else 'Обсяг зростає — можливий старт руху')
    return {'k': 'vol', 'name': 'Обсяг', 'value': _t('×{}', _n(v, 2)), 'meaning': m,
            'tone': 'up' if v >= 1.3 else 'mid'}


def _m_amp(f):
    a = f['amp']
    if a is None:
        return None
    return {'k': 'amp', 'name': 'Амплітуда', 'value': _t('±{}%', _n(a, 2)),
            'meaning': 'Орієнтовний хід (measured move) у разі виходу з діапазону',
            'tone': 'mid'}


def _m_spring(f):
    s = f['spring']
    if s is None:
        return None
    pct = 50 + abs(s) * 50
    side = _side_word(s if s else f['net'] or 1)
    lvl = 0 if abs(s) < 0.15 else 1 if abs(s) < 0.4 else 2
    m = (('Незначна перевага продавців', 'Помірна перевага продавців', 'Виразна перевага продавців')
         if side == 'SHORT' else
         ('Незначна перевага покупців', 'Помірна перевага покупців', 'Виразна перевага покупців'))[lvl]
    return {'k': 'spring', 'name': 'Перекіс «Пружини»', 'value': _t(side + ' {}%', _n(pct)),
            'meaning': m, 'tone': 'dn' if side == 'SHORT' else 'up'}


def _m_flow(f):
    s = f['flow']
    if s is None:
        return None
    if f['flow_mixed']:
        return {'k': 'flow', 'name': 'Order flow · 6 год', 'value': '⇄',
                'meaning': 'Обидва боки активні — переваги немає', 'tone': 'mid'}
    side = 'LONG' if s >= 0 else 'SHORT'
    m = ('Покупці майже зрівнялися з продавцями — явної переваги немає' if abs(s) < 0.15 else
         ('Помірна ініціатива покупців' if s > 0 else 'Помірна ініціатива продавців') if abs(s) < 0.5 else
         ('Сильна ініціатива покупців' if s > 0 else 'Сильна ініціатива продавців'))
    return {'k': 'flow', 'name': 'Order flow · 6 год', 'value': _t(side + ' {}%', _n(abs(s) * 100)),
            'meaning': m, 'tone': 'up' if s > 0.15 else 'dn' if s < -0.15 else 'mid'}


def _m_m24(f):
    m = f['m24']
    if m is None:
        return None
    val = _t('+{}%', _n(m, 2)) if m >= 0 else _t('−{}%', _n(m, 2))
    t = ('Позитивний короткостроковий фон' if m >= 1 else
         'Негативний короткостроковий фон' if m <= -1 else 'Нейтральний короткостроковий фон')
    return {'k': 'm24', 'name': 'Контекст ціни · 24 год', 'value': val, 'meaning': t,
            'tone': 'up' if m >= 1 else 'dn' if m <= -1 else 'mid'}


def _m_score(f):
    s = f['score']
    if s is None:
        return None
    return {'k': 'score', 'name': 'VSV Score', 'value': _t('{} · ', _n(s)) + str(f['grade'] or 'C'),
            'meaning': ('Висока готовність до імпульсу' if s >= 80 else
                        'Підвищена готовність до імпульсу' if s >= 65 else 'Помірна готовність до імпульсу'),
            'tone': 'up' if s >= 65 else 'mid'}


def _m_acc(f):
    if f['acc'] is None or f['acc_n'] < MIN_ACC_N:
        return {'k': 'acc', 'name': 'Точність напрямку', 'value': _t('{} перевірок', f['acc_n']),
                'meaning': 'Статистики ще замало для висновку', 'tone': 'mid'}
    good = f['acc'] >= 55
    return {'k': 'acc', 'name': 'Точність напрямку',
            'value': _t('{}% · {} перевірок', _n(f['acc'], 1), f['acc_n']),
            'meaning': ('Напрямок має статистичну перевагу' if good else
                        'Переваги над випадковим вгадуванням немає' if f['acc'] < NO_EDGE_ACC else
                        'Перевага слабка, близька до випадкової'),
            'tone': 'up' if good else 'dn' if f['acc'] < NO_EDGE_ACC else 'mid'}


METRICS = (_m_charge, _m_sq, _m_atr, _m_vol, _m_amp, _m_spring, _m_flow, _m_m24, _m_score, _m_acc)


# ── 2. Режим ринку ─────────────────────────────────────────────────────────
def regime(f: Dict) -> Dict:
    ch = _f(f['charge'], 0.0)
    if f['impulse']:
        title = 'Режим: імпульс — вихід із діапазону вже почався'
        lead = 'Пружина розпрямилась: ринок у фазі розширення волатильності (expansion).'
        code = 'expansion'
    elif ch >= 65:
        title = 'Режим: накопичення енергії перед можливим сильним рухом'
        lead = 'Поєднання тривалого стиснення, низької волатильності і тихого обсягу говорить про дуже низьку активність ринку.'
        code = 'squeeze'
    else:
        title = 'Режим: формування діапазону, енергія ще накопичується'
        lead = 'Пружина ще не заряджена повністю — передчасно чекати сильного руху.'
        code = 'building'
    bl = []
    if ch >= 80:
        bl.append(_t('Високий заряд {} — потенціал для сильного руху накопичився.', _n(ch)))
    elif ch >= 65:
        bl.append(_t('Заряд {} — пружина заряджена.', _n(ch)))
    if f['rank'] is not None and f['rank'] <= 25:
        bl.append(_t('ATR на рівні P{} — ринок зараз надзвичайно тихий відносно власної історії.', _n(f['rank'])))
    if (f['sq_h'] or 0) >= 12:
        bl.append(_t('{} год стиснення — це вже тривалий період консолідації.', _n(f['sq_h'])))
    if f['vr'] is not None and f['vr'] <= 0.8:
        bl.append(_t('Обсяг ×{} — активність учасників зменшилась, ринок може чекати каталізатора.', _n(f['vr'], 2)))
    elif f['vr'] is not None and f['vr'] >= 1.3:
        bl.append(_t('Обсяг ×{} — учасники активізуються, рух може стартувати.', _n(f['vr'], 2)))
    view = ('Ймовірність виходу з поточного діапазону зростає, але самі ці показники не визначають, чи буде пробій угору або вниз.'
            if code != 'expansion' else
            'Важливо не напрямок пробою (він уже відбувся), а чи підтримає його обсяг і order flow.')
    return {'code': code, 'title': title, 'lead': lead, 'bullets': bl, 'view': view}


# ── 3-4. Сценарії LONG / SHORT і попередня оцінка ─────────────────────────
def _side_bullets(f, sign):
    """Аргументи за / проти сценарію `sign` (+1 LONG / −1 SHORT)."""
    out = []
    fl = f['flow']
    if fl is not None and not f['flow_mixed']:
        pct = _n(abs(fl) * 100)
        if abs(fl) < 0.15:
            out.append(_t('Order flow майже нейтральний — {}%.', pct))
        elif fl * sign > 0:
            out.append(_t('Order flow на боці сценарію — {}%.', pct))
        else:
            out.append(_t('Order flow проти сценарію — {}%.', pct))
    if f['spring'] is not None and abs(f['spring']) >= 0.03:
        p = _n(50 + abs(f['spring']) * 50)
        if f['spring'] * sign > 0:
            out.append(_t('Загальний перекіс «Пружини» на користь сценарію — {}%.', p))
        else:
            out.append(_t('Перекіс «Пружини» проти сценарію — {}% на іншому боці.', p))
    if f['m24'] is not None and abs(f['m24']) >= 0.3:
        mv = _n(f['m24'], 2)
        if f['m24'] > 0:
            out.append(_t('Зміна ціни за 24 години — +{}%.', mv))
        else:
            out.append(_t('Зміна ціни за 24 години — −{}%.', mv))
    if sign > 0:
        out.append('Після тривалого стиснення можливий різкий вихід угору.' if not f['impulse']
                   else 'Утримання ціни над рівнем пробою підтримує сценарій.')
        out.append('Якщо ціна проб’є локальний максимум із зростанням обсягу, SHORT-сценарій швидко втратить актуальність.')
    else:
        out.append('Якщо підтримка буде пробита, низька волатильність може перейти в різке прискорення вниз.' if not f['impulse']
                   else 'Утримання ціни під рівнем пробою підтримує сценарій.')
        out.append('Якщо ціна проб’є локальний мінімум із зростанням обсягу, LONG-сценарій швидко втратить актуальність.')
    return out


SC_PROB_K = 6.0   # вага сценаріїв бази у попередній оцінці (п.п. на одиницю сили)


def probabilities(f: Dict, scs: Optional[List[Dict]] = None) -> Dict:
    """Попередня оцінка LONG / SHORT, %. Перевага доказів (`net`) приглушується,
    коли фактична точність журналу показує, що переваги немає."""
    net = _f(f['net'], 0.0)
    damp = 1.0
    if f['acc'] is not None and f['acc_n'] >= MIN_ACC_N:
        damp = _clamp((f['acc'] - 40.0) / 20.0, 0.3, 1.0)
    pl = 50.0 + 50.0 * net * damp
    wl = sum(x['w'] for x in (scs or []) if x.get('side') == 'LONG')
    ws = sum(x['w'] for x in (scs or []) if x.get('side') == 'SHORT')
    pl = _clamp(pl + SC_PROB_K * (wl - ws) * damp, P_MIN, P_MAX)
    if f['impulse'] and f['spring'] is not None:
        pl = _clamp(pl + (8 if f['spring'] > 0 else -8), P_MIN, P_MAX)
    pl = round(pl)
    ps = 100 - pl
    gap = abs(pl - ps)
    note = ('Перевага невелика. Ринок близький до невизначеного стану.' if gap < 15 else
            'Перевага помірна — потрібне підтвердження пробою.' if gap < 30 else
            'Перевага виразна, але не гарантує руху.')
    return {'long': pl, 'short': ps, 'lead': 'LONG' if pl > ps else 'SHORT' if ps > pl else None,
            'gap': gap, 'note': note, 'damped': damp < 1.0}


def expectation(f: Dict, pr: Dict) -> str:
    lead = pr['lead']
    if f['impulse']:
        return ('Базовий сценарій — продовження поточного імпульсу, доки обсяг і order flow його підтримують; при ослабленні — відкат до рівня пробою.')
    if pr['gap'] < 15 or not lead:
        return ('Базовий сценарій — ще певний час боковий рух, після якого можливе різке розширення волатильності. Переваги для входу немає.')
    if lead == 'SHORT':
        return ('Базовий сценарій — ще певний час боковий рух, після якого можливе різке розширення волатильності. За поточними даними трохи більше схиляюся до руху вниз, але не настільки, щоб відкривати SHORT лише на цих показниках.')
    return ('Базовий сценарій — ще певний час боковий рух, після якого можливе різке розширення волатильності. За поточними даними трохи більше схиляюся до руху вгору, але не настільки, щоб відкривати LONG лише на цих показниках.')


CONFIRMATIONS = (
    ('Пробій локальної підтримки + зростання обсягу', 'Підтвердження SHORT'),
    ('Пробій локального максимуму + обсяг', 'Скасування ведмежого сценарію, LONG'),
    ('Різке збільшення обсягу без пробою', 'Можливе поглинання (absorption), потрібне підтвердження'),
    ('Заряд залишається високим, ATR починає зростати', 'Початок виходу з компресії'),
    ('Обсяг залишається низьким, ціна в діапазоні', 'Сигнал ще не активований'),
    ('Хибний пробій і швидке повернення в діапазон', 'Зняття ліквідності — рух у протилежний бік'),
)


def conclusion(f: Dict, pr: Dict, rg: Dict) -> Dict:
    if rg['code'] == 'expansion':
        head = 'Рух уже почався — важлива якість підтримки імпульсу, а не сам факт пробою.'
    elif pr['gap'] < 30:
        head = 'Ринок готується до потенційно сильного руху, але напрямок ще не підтверджений.'
    else:
        head = 'Ринок готується до руху, перевага одного боку помітна, але потребує підтвердження пробоєм.'
    bl = []
    ch = _f(f['charge'])
    if ch is not None and rg['code'] != 'expansion':
        bl.append(_t('не відкривав би позицію тільки на основі заряду {};', _n(ch)))
    if rg['code'] != 'expansion':
        bl.append('дочекався б пробою діапазону;')
    bl.append('перевірив би, чи підтверджується пробій обсягом;')
    lead = pr['lead']
    if lead == 'SHORT':
        bl.append('не ігнорував би LONG, оскільки перевага SHORT невелика.' if pr['gap'] < 15
                  else 'тримав би в полі зору LONG-сценарій як альтернативу.')
    elif lead == 'LONG':
        bl.append('не ігнорував би SHORT, оскільки перевага LONG невелика.' if pr['gap'] < 15
                  else 'тримав би в полі зору SHORT-сценарій як альтернативу.')
    acc = None
    if f['acc'] is not None and f['acc_n'] >= MIN_ACC_N:
        if f['acc'] < NO_EDGE_ACC:
            acc = _t('Важливо: фактична точність напрямку {}% на {} перевірених випадках — це нижче 50%, тому індикатор поки не має статистичної переваги. Його краще використовувати як інструмент визначення режиму ринку (стиснення / розширення), а не як самостійний генератор входів.',
                     _n(f['acc'], 1), f['acc_n'])
        else:
            acc = _t('Фактична точність напрямку {}% на {} перевірених випадках (50% — випадкове вгадування).',
                     _n(f['acc'], 1), f['acc_n'])
    else:
        acc = _t('Фактичну точність напрямку ще збираємо: перевірено {} з {} потрібних.', f['acc_n'], MIN_ACC_N)
    return {'head': head, 'bullets': bl, 'acc': acc}


def summary_parts(f: Dict, pr: Dict, rg: Dict) -> List[str]:
    """Підсумок ЦІЛИМИ фразами: кожна — окремий ключ перекладу (склеєне
    речення інфосайт перекладав би шматками — «мішанина мов»)."""
    parts = [{'squeeze': 'Сильне стиснення волатильності, накопичення потенційної енергії',
              'expansion': 'Імпульс уже почався'}.get(rg['code'], 'Енергія ще накопичується')]
    if pr['lead'] in ('SHORT', 'LONG') and pr['gap'] >= 5:
        parts.append(('слабкий перекіс у ' if pr['gap'] < 15 else 'перекіс у ') + pr['lead'])
    parts.append('сигнал на напрямок поки неоднозначний.' if pr['gap'] < 30
                 else 'напрямок помітний, але потребує підтвердження.')
    return parts


def summary(f: Dict, pr: Dict, rg: Dict) -> str:
    ps = summary_parts(f, pr, rg)
    return ', '.join(ps[:-1]) + ' — ' + ps[-1]


def analyze(row: Dict) -> Dict:
    """Рядок VSV SIGNALS → повний аналіз (структура, тексти — шаблони)."""
    f = features(row)
    rg = regime(f)
    scs = match_scenarios(f, top=6)
    pr = probabilities(f, scs)
    metrics = [m for m in (fn(f) for fn in METRICS) if m]
    sides = []
    for sign, side in ((1, 'LONG'), (-1, 'SHORT')):
        p = pr['long'] if sign > 0 else pr['short']
        sides.append({
            'side': side, 'prob': p, 'lead': pr['lead'] == side,
            'title': ('LONG — можливий сценарій' if pr['lead'] != side else
                      'LONG — наразі має невелику перевагу' if pr['gap'] < 15 else 'LONG — наразі має перевагу')
            if sign > 0 else
            ('SHORT — можливий сценарій' if pr['lead'] != side else
             'SHORT — наразі має невелику перевагу' if pr['gap'] < 15 else 'SHORT — наразі має перевагу'),
            'bullets': _side_bullets(f, sign)})
    sides.sort(key=lambda s: -s['prob'])
    return {
        'v': VERSION, 'symbol': (row or {}).get('symbol'),
        'summary': summary(f, pr, rg), 'summary_parts': summary_parts(f, pr, rg), 'metrics': metrics, 'regime': rg,
        'scenarios': scs, 'sides': sides, 'prob': pr,
        'expect': expectation(f, pr),
        'confirm': [{'signal': a, 'meaning': b} for a, b in CONFIRMATIONS],
        'conclusion': conclusion(f, pr, rg),
        'note': 'Це оцінка за правилами VSV·AI на основі поточних показників, а не статистично гарантований прогноз і не рекомендація до входу.',
        'key': {'lead': pr['lead'], 'long': pr['long'], 'regime': rg['code'],
                'charge': f['charge'], 'vr': f['vr'],
                'sc': [s['key'] for s in scs[:3]]},
    }


# ── 🔁 Що змінилось між аналізами ──────────────────────────────────────────
def changes(prev: Optional[Dict], cur: Dict) -> List[str]:
    """Ключі двох аналізів → список змін (шаблони)."""
    if not isinstance(prev, dict) or not isinstance(cur, dict):
        return []
    out = []
    if prev.get('regime') != cur.get('regime'):
        out.append({'squeeze': 'Режим змінився: тепер накопичення енергії (стиснення).',
                    'expansion': 'Режим змінився: почався імпульс (вихід із діапазону).',
                    'building': 'Режим змінився: енергія знову накопичується.'}.get(cur.get('regime'), 'Режим змінився.'))
    if prev.get('lead') != cur.get('lead'):
        out.append({'LONG': 'Перевага перейшла до LONG.', 'SHORT': 'Перевага перейшла до SHORT.'}
                   .get(cur.get('lead'), 'Перевага зникла — сторони зрівнялися.'))
    pl0, pl1 = _f(prev.get('long')), _f(cur.get('long'))
    if pl0 is not None and pl1 is not None and abs(pl1 - pl0) >= 5:
        if pl1 > pl0:
            out.append(_t('Оцінка LONG зросла на {} п.п. (до {}%).', _n(pl1 - pl0), _n(pl1)))
        else:
            out.append(_t('Оцінка LONG знизилась на {} п.п. (до {}%).', _n(pl1 - pl0), _n(pl1)))
    c0, c1 = _f(prev.get('charge')), _f(cur.get('charge'))
    if c0 is not None and c1 is not None and abs(c1 - c0) >= 5:
        out.append(_t('Заряд зріс: {} → {}.', _n(c0), _n(c1)) if c1 > c0
                   else _t('Заряд знизився: {} → {}.', _n(c0), _n(c1)))
    v0, v1 = _f(prev.get('vr')), _f(cur.get('vr'))
    if v0 is not None and v1 is not None and v0 < 1.3 <= v1:
        out.append('Обсяг прокинувся — вище середнього.')
    new = [k for k in (cur.get('sc') or []) if k not in (prev.get('sc') or [])]
    names = {s['key']: s['title'] for s in SCENARIOS}
    for k in new[:2]:
        out.append(_t('Новий сценарій') + ': ' + names.get(k, k))
    return out
