"""Канонічні мітки сигналів/двигунів — ЄДИНЕ ДЖЕРЕЛО ПРАВДИ.

Проблема, яку це вирішує: користувач не міг зрозуміти, ВІД ЯКОГО СИГНАЛУ пішла
угода — бо `opened_by` подекуди ніс лише назву двигуна (напр. «Fuel Auto-Filter»,
«🎯 Черга-4»), а оригінальний сигнал (Volumized OB / CHoCH …) губився, коли
сигнал проходив через чергу FF і двигун штампував СВОЮ мітку.

Рішення: `opened_by` тепер зберігається у форматі **"<signal_code> → <engine_code>"**
(сирі коди, машинно-порівнювані — щоб не ламати логіку, що робить substring-
перевірки на 'choch'/'funding'/'POC'…), а ДЛЯ ПОКАЗУ `pretty_opened_by()` мапить
кожну частину в охайний бейдж: «🟪 Volumized OB → 🎯 Черга-4».

Формат обрав користувач: «Сигнал → Двигун», і мітка має супроводжувати угоду
СКРІЗЬ (лог, таблиці, графік, Telegram, інфосайт) — тож і бекенд, і фронтенд
використовують цей самий мапінг (JS-дзеркало — у smart_money.html / infosite).
"""

SEP = ' → '

# --- Оригінальний СИГНАЛ (звідки прийшов) : сирий код → бейдж --------------
SIGNAL_BADGES = {
    'choch':      '🟦 CHoCH',
    'choch_bos':  '🟦 CHoCH+BOS',
    'vob_alert':  '🟪 Volumized OB',
    # 🧮 VOB, знайдений VSV-монітором. ОКРЕМИЙ код, а не `vob_alert`: інакше в
    # черзі й в угоді монітор не відрізнявся б від Черги-4 (та сама причина, що
    # й ENGINE_ICON_OVERRIDE нижче).
    'mm_vob':     '🧮 VOB з VSV-монітора',
    # 💧 Новий VOB, що ЗБІГСЯ з напрямком банера 🧮 VSV-монітора і з монетою в
    # таблиці 💧 Сканера ліквідності (вимога 19.09). ОКРЕМИЙ код, а не
    # `vob_alert`: у черзі й в угоді має бути видно, що це конфлюенс трьох
    # умов, а не звичайний VOB-алерт.
    'liq_vob':    '💧 VOB + Сканер ліквідності',
    'ob_alert':   '🆕 Новий OB',          # 🆕 Новий 1H-OB (за збігом TF)
    'ai':         '🤖 Сигнал ШІ',         # 🤖 розряд зарядженої Пружини (17.11)
    'anom':       '⚠ Аномалії обсягу',
    'qm':         '🔱 Quasimodo',          # 🔱 патерн Quasimodo (QM) — sweep + MSS + ретест QML (07.12)    # ⚠ сценарій входу → торгівля з кабінету (24.11)
    'vob':        '💰 Volumized OB',      # funding-VOB (kind='vob')
    'poc':        '🎯 POC-сетап',         # POC-сетап → черга FF (kind='poc')
    'opp':        '🔄 Реверс',
    'external':   '🔌 Зовнішня',
    'manual':     '✋ Ручний',
}

# --- ДВИГУН, що фактично відкрив : сирий код → бейдж -----------------------
ENGINE_BADGES = {
    'Q1':               '🎯 Черга-1',
    'Q2':               '🎯 Черга-2',
    'Q3':               '🎯 Готовність',
    'Q4':               '🎯 Черга-4',
    'Q3-VOB(funding)':  '💰 VOB+Шари',    # містить 'funding' → детекція funding-угод
    'POC-сетап':        '🎯 POC-сетап',   # містить 'POC-сетап' → POC exit-логіка
    'MMM':              '🧮 VSV-монітор',   # групове ✋ відкриття за живим VSV
    'MMN':              '🧮 VSV-Trend',       # те саме з блоку 🧮 VSV-Trend (новий VSV)
    'MMC':              '⚡ VSV-CTR',       # те саме з блоку ⚡ VSV-CTR (STC 1H+4H)
    'MMF':              '🔮 VSV-Local',   # те саме з блоку 🔮 VSV-Local (Forecast 1H+4H)
    'MMP':              '🧭 VSV-Pull',    # те саме з блоку 🧭 VSV-Pull (скан ліквідності)
    'MMD':              '🧠 VSV-Decision',  # те саме з блоку 🧠 VSV-Decision (вердикт банера Decision)
    'MMR':              '🧩 VSV-Готовність',  # те саме з блоку 🧩 VSV-Готовність (SMC-грейд)
    'MMS':              '🔔 VSV-SBR',         # те саме з блоку 🔔 VSV-SBR (Session Band Reversal)
    'XSPR':             '🔭 Пружина-скан',    # ✋ відкриття з таблиці 🔭 Пружина — скан біржі
    'SPR':              '🌀 Пружина',         # ✋ відкриття з таблиці 🌀 Пружина (WATCHLIST)
    'MIR':              '🪞 Дзеркало бота',   # 👤 TM користувача повторив угоду бота (24.11)
    'QMT':              '🧪 QM',              # 🔱 тестова paper-угода по сетапу Quasimodo (для аналізу, 07.12)
    'EXH':              '🔥 Виснаженість',
    'FF':               '🔥 FF',
    'direct':           '⚡ Прямий',       # FF вимкнено → відкрито одразу з сигналу
}


# --- КАРТИНКА (компактна іконка) поряд із назвою монети --------------------
# Показується в КОЖНІЙ таблиці (угоди, черги, архів, інфосайт); повна мітка
# лишається в підказці. Ключі — сирі коди; крім сигналів тут є й коди ДВИГУНІВ,
# бо в чергах/legacy-рядках у полі інколи стоїть саме двигун.
SIGNAL_ICONS = {
    'choch': '🟦',
    'choch_bos': '🟦',
    'vob_alert': '🟪',
    'mm_vob': '🧮',
    'liq_vob': '💧',
    'vob': '💰',
    'ob_alert': '🆕',
    'ai': '🤖',
    'anom': '⚠',
    'qm': '🔱',
    'poc': '🎯',
    'opp': '🔄',
    'external': '🔌',
    'manual': '✋',
    'manual_ui': '✋',
    'manual_ui_overflow': '✋',
    'Q3-VOB(funding)': '💰',
    'POC-сетап': '🎯',
    'EXH': '🔥',
    'FF': '🔥',
    'MMM': '🧮',
    'MMN': '🧮',
    'MMC': '⚡',
    'MMF': '🔮',
    'MMP': '🧭',
    'MMD': '🧠',
    'MMR': '🧩',
    'MMS': '🔔',
    'XSPR': '🔭',
    'SPR': '🌀',
}

FALLBACK_ICON = '🏷'

# --- ДВИГУН, ЧИЯ КАРТИНКА ПЕРЕКРИВАЄ КАРТИНКУ СИГНАЛУ ----------------------
# Вимога користувача (15.09): «🟪 заміни на 🧮, щоб видно було, що ця угода із
# "🧮 VSV-монітор"». Угоди монітора йдуть від ТОГО САМОГО сигналу, що й угоди
# Черги-4 (`vob_alert → MMM` проти `vob_alert → Q4`), тож картинка сигналу 🟪
# їх не розрізняла — а відрізняє їх саме ДВИГУН. Тому для таких двигунів
# картинкою стає двигун.
# ⚠️ Мітка і `signal_code_of` НЕ змінюються: у підказці далі стоїть повне
# «🟪 Volumized OB → 🧮 VSV-монітор», а логіка, що порівнює код сигналу,
# бачить той самий `vob_alert`. Змінився РІВНО показ.
ENGINE_ICON_OVERRIDE = {
    'MMM': '🧮',
    'MMN': '🧮',
    'MMC': '⚡',
    'MMF': '🔮',
    'MMP': '🧭',
    'MMD': '🧠',
    'MMR': '🧩',
    'MMS': '🔔',
    'XSPR': '🔭',
    'SPR': '🌀',
}


def signal_badge(code):
    """Бейдж оригінального сигналу за сирим кодом (fallback — сам текст)."""
    if not code:
        return ''
    code = str(code).strip()
    return SIGNAL_BADGES.get(code, code)


def engine_badge(code):
    """Бейдж двигуна за сирим кодом (fallback — сам текст)."""
    if not code:
        return ''
    code = str(code).strip()
    return ENGINE_BADGES.get(code, code)


def compose(signal_code, engine_code=None):
    """Зібрати МАШИННИЙ `opened_by` = "<signal> → <engine>" (сирі коди).

    Якщо engine немає — лише сигнал. Якщо немає сигналу — лише двигун.
    Саме цей рядок кладемо в position['opened_by'] / архів (машинно-
    порівнюваний), а `pretty_opened_by` робить з нього людський вигляд.
    """
    s = (signal_code or '').strip()
    e = (engine_code or '').strip()
    if s and e:
        return f"{s}{SEP}{e}"
    return s or e


def pretty_opened_by(raw):
    """Людський вигляд «Сигнал → Двигун» з будь-якого збереженого `opened_by`.

    Приймає: "<signal> → <engine>", одиничний код, або legacy-рядок (напр.
    старі «🎯 Черга-4 (усі 4 шари)» чи «choch»). Кожну частину, розділену
    ' → ', намагається змапити спершу як сигнал, потім як двигун; якщо код
    невідомий — лишає як є (щоб нічого не «зникало»). Може містити хвіст
    " · <verdict>", доданий пізніше — його не чіпаємо.
    """
    if not raw:
        return ''
    raw = str(raw)
    # Відрізати контекстний хвіст " · ..." (verdict), відновимо в кінці.
    tail = ''
    if ' · ' in raw:
        head, tail = raw.split(' · ', 1)
        tail = ' · ' + tail
    else:
        head = raw
    parts = [p.strip() for p in head.split(SEP)]
    pretty = []
    for i, p in enumerate(parts):
        if i == 0:
            # перша частина — очікуємо сигнал; якщо це насправді двигун —
            # мапимо і як двигун (щоб legacy-двигунні мітки теж гарнішали).
            pretty.append(SIGNAL_BADGES.get(p) or ENGINE_BADGES.get(p) or p)
        else:
            pretty.append(ENGINE_BADGES.get(p) or SIGNAL_BADGES.get(p) or p)
    return SEP.join(pretty) + tail


def signal_code_of(raw):
    """Витягти сирий КОД оригінального сигналу з `opened_by` (для логіки).
    Повертає першу частину до ' → ' і до ' · '. Порожньо — якщо немає.
    """
    if not raw:
        return ''
    head = str(raw).split(' · ', 1)[0]
    return head.split(SEP, 1)[0].strip()


def engine_code_of(raw):
    """Витягти сирий КОД двигуна з `opened_by` (остання частина після ' → ').

    Двигуна може не бути взагалі (прямий опен, запис черги несе лише сигнал) —
    тоді повертаємо порожньо, а НЕ перший код: інакше сигнал читався б як
    двигун і картинка «перекрилась» би сама собою.
    """
    if not raw:
        return ''
    head = str(raw).split(' · ', 1)[0]
    parts = [p.strip() for p in head.split(SEP)]
    return parts[-1] if len(parts) > 1 else ''


def icon_of(raw):
    """Компактна КАРТИНКА для показу поряд із назвою монети.

    Двигун із `ENGINE_ICON_OVERRIDE` (зараз — 🧮 VSV-монітор) перекриває
    картинку сигналу; інакше — картинка сигналу; інакше — 🏷.
    """
    if not raw:
        return ''
    eng = ENGINE_ICON_OVERRIDE.get(engine_code_of(raw))
    if eng:
        return eng
    return SIGNAL_ICONS.get(signal_code_of(raw), FALLBACK_ICON)
