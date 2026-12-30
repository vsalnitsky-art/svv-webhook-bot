"""🤖 ШІ: РОЗРЯД ЗАРЯДЖЕНОЇ «ПРУЖИНИ» — сигнал входу · вихід · епізоди (17.11).

Вимога: «Монети саме із "Пружин" мають брати участь у цьому дослідженні. Саме
монети, які "заряджені". Саме в ці моменти потрібно розуміння коли почнеться
момент розряду монети і має бути реакцією на вхід в угоду, а відповідно, коли
вже почались зворотні процеси… що вже потрібно виходити із угоди. Додай…
сигнал "Сигнали ШІ" і… (Вихід з угоди ШІ).»

⚠️ ЧЕСНО ПРО «ШІ». Навченої моделі ще немає — бракує даних. Тут ПРАВИЛА над
показниками, які бот уже рахує (заряд і натяг 🌀 Пружини, живий 1h-бар
«вистрілу», ⚠ аномалії обсягу), з ВАГАМИ, які підлаштовуються під факти:
множник кожного виду аномалії = її історична частка «ціна пішла в бік
підказки» (`vol_anomaly.stats`, ≥ CAL_MIN_N випадків). Плюс кожна заряджена
монета пише ЕПІЗОД (`sob_ai_episode`): як ішов заряд, коли й куди почався
розряд, що показували ворота в ту мить і чим закінчилось — це і є датасет,
на якому правила калібруються далі.

ЧИСТІ функції (без I/O): `box_pos`, `flow_score`, `entry_score`, `exit_score`,
`calibration`, `episode_*`. I/O — лише `AiEngine` (бари 1h монет у заряді,
читання таблиці аномалій, сигнал через СПІЛЬНІ ворота `_signal_allowed`).
"""
import json
import os
import threading
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

# ── налаштування (ключі СКАНЕРА — там, де всі сигнали) ──
# 🧠 Окремих тумблерів «професійного фільтра / OOS-моделі» більше НЕМАЄ
# (17.11, «єдиний мозок»): графік 15m/1h/4h — частина рішення 🤖 завжди.
DEFAULTS = {'ai_signal_enabled': False, 'ai_min_charge': 65,
            'ai_learning_enabled': True}

# ── 🤖 ВЛАСНИЙ СЦЕНАРІЙ ШІ (вимога 22.11) ──────────────────────────────────
# Дослівно: «ШІ не мають зупиняти жоден із воріт, ШІ має працювати за своїм
# окремим сценарієм (дві пружини і окремі налаштування які стосуються лише
# роботи ШІ)… бот відкриває угоду ШІ і супроводжує лише свою відкриту угоду».
# Налаштування ШІ живуть ОКРЕМО (`ai_settings_v1`), а не в сканері / TM.
AI_DB_SETTINGS = 'ai_settings_v1'
AI_SCENARIOS = ('E1', 'E2', 'E3', 'E4')
AI_BOOKS = ('auto', 'paper', 'real')
BRAIN_LEAD_MODES = ('auto', 'on', 'shadow', 'off')
AI_DEFAULTS = {
    'enabled': True,          # ШІ відкриває СВОЇ угоди (деф. ВИМК)
    'exit_enabled': True,      # ШІ супроводжує й закриває СВОЇ угоди
    'exit_mode': 'confirmed',  # 'confirmed' | 'all'
    'min_charge': 35,          # монета Пружини береться в роботу з цього заряду
    # 27.12: E1 «Розворот» + E2 «Пробій» — кожен зі своїм КОНТЕКСТОМ ДО СИГНАЛУ
    # (див. `ctx_gate`). Аналіз 1904 тіньових входів: E1 проти перегрітого руху
    # +0.21R / 40% у плюсі (обидві половини періоду), E2 сам — −0.03R / 23%.
    # 30.12: + E3 «продовження з відкату» — ШІ бачить сценарій ознакою (x_e1…x_e4)
    # і сам відсіює слабкий сценарій за досвідом, а не жорстким вимкненням.
    'scenarios': ['E1', 'E2', 'E3'],
    # 🧠 30.12: ШІ ВЕДЕ ВХІД. Ворота-«підказки» (контекст, Decision, банери,
    # впевненість, кульмінація BTC, погоня, перевертання за VOB 5m…) не блокують,
    # коли ШІ за досвідом каже «брати». 'auto' — спершу тінь «правила проти
    # ШІ», веде, коли тінь довела перевагу в обох половинах періоду;
    # 'on' — веде одразу; 'shadow' — лише записує; 'off' — вимкнено.
    'brain_lead': 'auto',
    # 📦 30.12 (кейс ZEC): бік НЕ перевертаємо за останнім VOB 5m, коли Decision
    # ≥ dec_against_min за сценарієм (поки ШІ не веде; веде — вирішує він).
    'flip_dec_guard': True,
    # 🧭 КОНТЕКСТ ДО СИГНАЛУ (27.12): рішення про вхід — за ситуацією ДО сигналу.
    # Три ознаки «проти старшого руху»: тренд 4H проти угоди · ціна по інший бік
    # EMA200 1h · BTC за 4 год ішов проти угоди. Розворот (E1/E3/E4) — лише коли
    # перегріто ≥ ctx_rev_min з 3; пробій (E2) — лише за рухом (≤ ctx_brk_max).
    'ctx_gate': True,
    'ctx_rev_min': 2,
    'ctx_brk_max': 1,
    # ⏳ 28.12: контекст не підходить → точку НЕ викидаємо, а ЧЕКАЄМО, поки він
    # стане сприятливим (кожен такт), доки точка жива: ≤ ctx_wait_min хв, стоп не
    # зачеплено, ціна не втекла на ctx_wait_run_r R у бік угоди, сценарій не зламано.
    'ctx_wait': True,
    'ctx_wait_min': 240,
    # 🧠 29.12 (кейс ZEC): банер рішення (Decision Center) СИЛЬНО проти угоди
    # (протилежний бік ≥ dec_against_min %) → вхід ШІ не відкриваємо. Захисні ворота:
    # пам'ять їх не знімає.
    'dec_gate': True,
    'dec_against_min': 65,       # 30.12: було 70 (ZEC 69% і 72% — обидва SHORT у мінус)
    'ctx_wait_run_r': 1.0,
    'allow_long': True,
    'allow_short': True,
    'book': 'auto',            # 'auto' (TRD · TM · Test Mode) | 'paper' | 'real'
    # 🏦 РЕАЛЬНІ угоди ШІ — з якої Пружини дозволено (07.12). Вимкнено → угода з
    # цієї Пружини йде лише в 🧪 paper (реальну не відкриваємо). Paper не чіпає.
    'real_from_wl': True,      # 🌀 Пружина WATCHLIST
    'real_from_scan': True,    # 🔭 Пружина — скан біржі
    # 🧭 ворота за банерами (вимога 07.12, деф. УВІМК): SMC Forecast LONG / SHORT →
    # вхід лише в його бік; SMC ⚖ / немає → бік банера VSV-Готовність; 'off' — вимк.
    'banner_filter': 'off',      # 28.12: дефолт вимкнено (банер на вході переваги не дав)
    'banner_off_v1': True,       # позначка разової міграції smc_rdy → off
    'max_open': 50,             # одночасно відкритих угод ШІ
    'max_per_30m': 25,          # нових угод ШІ за 30 хв (кластер = одна подія ринку)
    'flip_cooldown_min': 180,  # протилежний бік по тій самій монеті — не раніше
    'hold_pot': 40,            # 🌀 заряд у бік угоди ≥ → вихід «ще зарано» (0 = вимк)
    'sl_fallback_pct': 2.0,    # стоп, коли плану немає / джерело «%» (% від входу)
    # 🛑 «SL з» ШІ (22.11): plan — структура / ATR 15m мозку графіка · ob — OB
    # 1H → 15m → 5m (той самий ланцюг, що глобальне «🛑 SL з» бота) · pct — % від входу.
    'sl_source': 'ob',
    # 🛑 «SL з» ШІ — головний вимикач (23.11, деф. ВИМК): вимкнено → Manual SL на
    # угоду ШІ НЕ ставиться і стоп плану НЕ закриває угоду; стоп плану лишається
    # лише орієнтиром ризику (R, гейт R ≥ 1.3, база еталонів).
    'sl_enabled': False,
    # 🛑 SL ЗА СТРУКТУРОЮ (07.12, деф. УВІМК): стоп ставиться на КОЖНУ угоду ШІ
    # за тим, чим підтверджено розряд — «VOB 15m» → за зоною блоку VOB 15m +
    # буфер, інакше (1H закриття / 15m / 5m) → за OB 1H → 15m → 5m + буфер.
    # Межі — sl_min_pct / sl_max_pct. Діє незалежно від `sl_enabled`.
    'struct_sl': True,
    # 🛑 23.12 (вимога): SL угоди ШІ — ЛИШЕ останній OB 15m у бік угоди.
    # Немає такого OB → угоду НЕ відкриваємо; жодних 5m / VOB / % / мін-макс зсувів.
    'sl_ob15_only': True,
    'struct_sl_buf_pct': 0.1,  # буфер за зоною VOB 15m, % ціни (OB — буфер Черги-3)
    # 🛑 Угода в мінусі закривається лише жорсткими причинами (ai_brain.LOSS_HARD).
    'loss_hard_only': True,
    # 🛑 21.12: угода в МІНУСІ закривається ЛИШЕ по SL — жоден вердикт ШІ її не
    # закриває. 22.12 (вимога): ВИМКНЕНО за замовчуванням — результати гірші,
    # ШІ знову веде угоди в мінусі (збережене разово → вимк, `loss_sl_off_v1`).
    'loss_sl_only': False,
    'loss_sl_off_v1': True,
    # 📈 ТРЕЙЛ ПРИБУТКУ (07.12): learn — варіант (активація / відстань у R)
    # обирає ШІ за тінню, поки переваги немає — лише тінь; on — варіант
    # мозку, інакше `trail_variant`; off — лише тінь. Стоп не гірший за беззбиток.
    'profit_trail': 'learn',
    'trail_variant': '1/0.5',
    # 🔒 ФІКСАЦІЯ ПРИБУТКУ (15.12): «🤖 вихід ШІ» віддавав майже весь пік
    # (332 угоди: пік +1.38%, закриття +0.11%). Трейл у R не допомагав — R = ризик
    # плану (до 2%), тож пік +1.4% ≈ 0.7R і трейл не озброювався. Тут — у % ціни:
    # пік ≥ lock_arm_pct → стоп = пік × lock_keep, не гірший за беззбиток + комісії.
    'profit_lock': True,
    'lock_arm_pct': 1.0,       # 28.12: 0.8 → 1.0 (обидві половини даних)
    'lock_arm_v2': True,       # позначка разової міграції 0.8 → 1.0
    'lock_keep': 0.5,
    'sl_min_pct': 0.8,         # стоп не ближче N % від входу (шум 15m не вибиває)
    # 14.12: стеля 4% → 2% (лог: XAU / XAG — стоп за OB 1H 4%+ при цілі ~2.4% → R 0.6,
    # 172 відмови за ніч). Збережене 4.0 (старий дефолт) разово переводиться на 2.0.
    'sl_max_pct': 2.0,         # стоп не далі N % (0 = без стелі)
    'sl_cap_v2': True,         # позначка разової міграції стелі 4 → 2
    # ⚖ 28.12 РОЗМІР ПІД ШИРОКИЙ СТОП: стоп за OB 15m без стелі `sl_max_pct`. Розмір
    # — ЗВИЧАЙНИЙ розмір книги (напр. 5% депозиту × плече); стоп ширший за
    # `risk_ref_pct` → частка депозиту зменшується пропорційно (збиток на стопі = як у
    # звичайної угоди зі стопом risk_ref_pct); плече знижується, щоб стоп стояв не
    # далі `liq_share` шляху до ліквідації. Діє на real і paper.
    'risk_sizing': True,
    'risk_ref_pct': 2.0,
    'liq_share': 0.8,
    # 🪤 30.12 СТОП ЗА ЛІКВІДНІСТЮ: рівень OB → за найближчий свінг біля нього
    # (там стоять чужі стопи) і ще на `stop_liq_atr` × ATR 15m (`stop_sweep.liq_stop`).
    'stop_liq': True,
    'stop_liq_atr': 0.3,
    # 🪤 30.12 E4 КОНТРОЛЮЄ ВЛАСНІ УГОДИ: угоду бота вибило виносом стопу, а закриття
    # 15m повернулось за рівень (≤ 3 свічки) → ШІ входить знову (E4, стоп під виносом).
    'e4_own': True,
    'stop_learn': True,   # 🛑 30.12: мінімум стопу + ранній беззбиток за досвідом пам'яті
    # 📐 КОНТРОЛЬ R:R (14.12, деф. ВИМК): увімкнено → вхід лише при R після комісій
    # ≥ ai_brain.MIN_NET_RR (1.3); вимкнено → R лише рахується і записується.
    'rr_gate': False,
    'min_conf': 40,            # 🎯 впевненість мозку ≥ N, інакше вхід не беремо (0 = вимк)
    # 🏃 АНТИ-ПОГОНЯ (15.12, аналіз 616 угод): BTC за 4 год уже пройшов ≥ N % у бік
    # угоди → рух відбувся, вхід запізнілий (такі угоди: −0.42% у середньому, 38% у
    # плюсі проти +0.2% / 58% решти). 0 = вимкнено.
    'chase_btc_pct': 2.0,
    # ⏸ ПАУЗА ПІСЛЯ ЗБИТКУ (15.12): повторний вхід по тій самій монеті ≤ 60 хв після
    # збиткової угоди ШІ дав −0.55% / 39% у плюсі (36 угод; кейс PIEVERSE / GRASS 15.12:
    # два SL поспіль за 50 хв). 0 = вимкнено.
    'loss_cooldown_min': 60,
    # 🧲 ПАЧКА ОДНОБІЧНИХ ВХОДІВ (23.12, кейс 22.12 07:00: 11 SHORT за 1 хв — усі в
    # SL): одна свічка ринку дає «пробій» десяткам монет, а це ОДНА ставка на BTC.
    # Історія 356 угод ШІ: 1 угода в ±10 хв — +0.42% · 62% у плюсі; 4-6 — +0.33% ·
    # 51%; ≥7 — −1.30% · 0%. Не більше N нових угод ШІ одного боку за M хв (0 = вимк).
    'burst_max': 3,
    'burst_min': 10,
    # 🌋 BTC УЖЕ ДАВ КУЛЬМІНАЦІЮ В БІК УГОДИ (23.12): свічка BTC 15m / 1h з обсягом
    # ≥ ×3 медіани (climax, правило ⚠ аномалій) за останні N год у бік угоди → рух
    # BTC видихся. Такі угоди ШІ: +0.03% · 52% у плюсі (181) проти +0.56…+1.02%
    # решти. Кейс 22.12: BTC продав кульмінацією 05:15–05:30, о 07:00 — 11 SHORT на дні.
    'btc_climax_h': 3.0,
    # 🧩 Фільтр за блоком «VSV-Готовність» (23.11): off · banner (бік угоди =
    # банер) · coin (вкладка монети = бік) · both (обидва).
    # 07.12 → деф. off: угоди ПРОТИ банера дали +1.36% у середньому (25), за
    # банером +1.06% (79) — фільтр «за банером» різав прибуткові входи; ⚖ банер
    # пам'ять мозку і так знімає/лишає за фактом.
    'rdy_filter': 'off',
    # 💥 Підтвердження розряду (23.11): пробій коробки рахується лише ЗАКРИТОЮ
    # 1h-свічкою, а вхід — коли ще `discharge_bars` закритих свічок утримали
    # ціну за межею. Повернення в коробку = хибний старт.
    'discharge_confirm': True,
    'discharge_bars': 1,
    'discharge_tf': '15m',       # 29.12: закриття 15m (було 'vobf' — найгірший у тіні)
    'dis_vobf_v1': True,         # разова міграція збереженого → 'vobf'
    'dis_15m_v1': True,          # 29.12: разова міграція 'vobf' → '15m'
    'dir_vob5': True,            # 14.12: напрямок угоди = останній VOB 5m на графіку       # TF підтвердження розряду: '1h' | '15m' (рівень — коробка 1h)
    'discharge_bars_15m': 2,    # для 15m: закритих 15m-свічок утримали ціну за межею
    'false_start_exit': True,   # угода ШІ з E2: ціна повернулась у коробку → вихід
    # 📦 ПІДТВЕРДЖЕННЯ ВХОДУ VOB 5m (вимога 09.12): готовий вхід не відкривається
    # одразу — чекаємо НОВИЙ VOB 5m на графіку (САМИЙ ОСТАННІЙ блок, видимий після
    # моменту готовності). У бік угоди → відкриваємо; проти → хибний пробій, точку
    # відкидаємо. Нового блоку за `vob5_wait_min` — точка згасає.
    'vob5_confirm': True,
    # 🧠 ТЕЗА → ПІДТВЕРДЖЕННЯ (27.12, аналіз архівів): готовий вхід — лише гіпотеза.
    # Угода відкривається, коли ринок її ПІДТВЕРДИВ: відкат проти угоди (≥ thesis_pull_pct
    # % ризику) без дотику стопу і повернення закриттям 5m за свічку, що дала екстремум
    # відкату. Стоп зачеплено до входу → теза зламана, угоди немає; ціна втекла на
    # thesis_runaway_r R без відкату → не женемось. 'auto' — мозок сам вирішує за тінню.
    'thesis_mode': 'off',      # 'auto' | 'on' | 'off' (27.12: деф. off — вхід за контекстом ДО сигналу)
    'thesis_wait_min': 120,
    'thesis_pull_pct': 25,
    'thesis_runaway_r': 1.0,
    'vob5_wait_min': 30,       # 14.12: 90 → 30 хв (збережене 90 разово → 30)
    'vob5_wait_v2': True,
    # 🎯 Вихід на кульмінації (Виснаження) для угод ШІ (24.11): той самий
    # алгоритм і пороги, що в Exit Rules TM (`exh_exit_*`), незалежно від
    # глобального тумблера `use_exh_exit`.
    'exh_exit': True,
    'learning_enabled': True,  # 🎓 champion/challenger на архівах
    # 🧠 ШІ (06.12): пам'ять випадків знімає ворота, що за фактом
    # відсікали кращі точки, і підказує вихід, коли схожі виходи були «зарано».
    'brain_mode': True,
    # 🧠 сценарії E1–E4, яких немає в «scenarios», мозок вмикає сам, коли
    # пам'ять бачить перевагу саме для цього боку.
    'brain_all_scenarios': True,
    'etalon_enabled': True,    # 🏆 база еталонів відмінних угод (самопоповнення)
    'etalon_min_r': 1.5,       # «відмінна» = результат ≥ N R від стопа плану
    'etalon_min_sim': 0.35,    # мозок еталонів: найближчий досвід не далі за цю схожість
    'etalon_min_p': 0.6,
    'mem_gate': True,          # 🧠 29.12: ШІ — головне рішення входу (схожі випадки пам'яті)
    'mem_skip_r': -0.10,       # схожі дають ≤ N R …
    'mem_skip_p': 0.25,        # … або ✅ ≤ частки → «ні»       # мозок еталонів: частка «відмінних» серед схожих входів ≥
    'cleanup_enabled': True,   # 🧹 автоочистка таблиць навчання
    # 🎓 Самонавчання по всіх напрямках (24.11): тіньовий результат кожного
    # рішення (вхід · вихід · TF розряду) → ваги сценаріїв, віртуальний досвід
    # мозку еталонів, довіра до причин виходу. Вимкнено — журнал ведеться, але
    # нічого не застосовується.
    'self_learning': True,
}
AI_SL_SOURCES = ('plan', 'ob', 'pct')
AI_RDY_FILTERS = ('off', 'banner', 'coin', 'both')
AI_RDY_FILTER_UA = {'off': 'вимк', 'banner': 'за банером', 'coin': 'за вкладкою монети',
                    'both': 'банер + вкладка монети'}
DISCHARGE_LOOK = 6             # закритих 1h-свічок назад — шукаємо пробій коробки
DISCHARGE_LOOK_LTF = 16        # закритих 15m-свічок назад (4 год)
# TF / спосіб підтвердження розряду (рівень — завжди коробка 1h). 'v15' (24.11) —
# звичайний старт розряду, підтверджений САМИМ ОСТАННІМ VOB 15m на графіку в його бік
# (29.11: було VOB 1H — ключ 'v1h' нормалізується в 'v15').
# 14.12: 'vobf' — старт розряду (закриття 1h за межею коробки) + ПЕРШИЙ VOB 5m після
# нього, БЕЗ чекання утримання пробою (результат тіні 13.12: найменше хибних стартів).
DISCHARGE_TFS = ('1h', '15m', '5m', 'v15', 'vobf')
DISCHARGE_TF_UA = {'1h': '1H закриття', '15m': '15m закриття', '5m': '5m CHoCH+BOS',
                   'v15': '📦 VOB 15m у бік розряду',
                   'vobf': '⚡ перший VOB 5m після старту',
                   'auto': '🎓 авто (найкращий за тінню)'}
MEM_BACKFILL_DB = 'ai_memory_backfill_v1'
MEM_SEED_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'storage', 'ai_memory_seed.json.gz')   # 🧠 разовий перенос історії в пам'ять
MEM_HIST_DB = 'ai_memory_hist_v1'
MEM_HIST_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'storage', 'ai_memory_hist.json.gz')   # 📥 29.12: історичний прогін свічок бірж
SL_DB = 'ai_selflearn_v1'      # 🎓 журнал самонавчання (окремо від стану рушія)
SL_LEARN_SEC = 600             # перерахунок ваг — раз на 10 хв
SL_FOLLOW_MAX = 40             # монет тіньових записів, яким тягнемо 1h-свічки поза кандидатами
# 📊 Тінь веде ще й «5m VOB» (24.11) — ЛИШЕ для порівняння, вибрати його для
# входу не можна (DISCHARGE_TFS не змінено).
# «5m VOB останній» (24.11) — те саме, але точка входу — НАЙНОВІШИЙ VOB 5m у бік
# розряду після його старту (кожен новий блок — нова точка), а не перший.
# 14.12: 'rev' — вхід ПРОТИ пробою (відкат у коробку) на старті розряду;
# 'vdir' / 'vscn' — на КОЖНІЙ готовій точці входу ШІ: напрямок за останнім VOB 5m
# на графіку проти напрямку сценарію (ті самі точки, порівняння наживо).
DIS_SHADOW_TFS = DISCHARGE_TFS + ('vob', 'vobl', 'rev', 'vdir', 'vscn')
# ⚡ 09.12 тінь «перший VOB 5m після старту розряду, напрямок = напрямок VOB»
VOBF_WAIT_SEC = 4 * 3600        # скільки чекаємо перший VOB 5m після старту
VOBF_START_MAX_AGE = 2 * 3600   # старт, побачений пізніше (рестарт / нова монета), — не беремо
DIS_SHADOW_UA = dict(DISCHARGE_TF_UA, vob='5m VOB', vobl='5m VOB останній',
                     rev='↩ реверс: вхід проти пробою', vdir='📦 напрямок за останнім VOB 5m',
                     vscn='🧩 напрямок сценарію (ті самі точки)')
DISCHARGE_STARTED = ('live', 'pending', 'confirmed')   # 1h: розряд стартував (не 'none' / 'false')
VOB_DEFAULTS = {'swing_length': 10, 'ob_end_method': 'Wick', 'max_atr_mult': 3.5}
STRUCT_LOOK_SEC = 4 * 3600     # 5m-структура: CHoCH+BOS шукаємо за останні 4 год
STRUCT_INTERNAL_SIZE = 5       # півоти внутрішньої структури (як у сканера за замовч.)
DIS_SHADOW_HOURS = 24          # тіньовий запис ведемо 24 год від підтвердження
DIS_SHADOW_MAX = 2000           # 07.12: було 400 (≈16 год) — завершені ще й ідуть у пам'ять мозку
DISCHARGE_BOX = 24             # коробка перед пробоєм — 24 закриті 1h-свічки
DISCHARGE_STATE_UA = {'none': 'пробою немає', 'live': 'пробій лише на живій свічці',
                      'pending': 'пробій закрито, чекаємо підтвердження',
                      'confirmed': 'розряд підтверджено', 'false': 'хибний старт'}
AI_SL_SOURCE_UA = {'plan': 'структура / ATR 15m', 'ob': 'OB 1H → 15m → 5m', 'pct': '% від входу'}
ETALON_DB = 'ai_etalon_v1'
ETALON_MAX = 300
ETALON_MIN_N = 10              # поки еталонів менше — схожість лише довідка
ETALON_K = 5
ETALON_FALLBACK_PNL = 1.5      # «відмінна» без стопа плану: результат ≥ N %
FEAT_KEYS = ('charge', 'pot', 'prob', 'lean', 'break', 'impulse', 'flow', 'conf', 'rr')
CLEANUP_EVERY_SEC = 6 * 3600
CLEANUP_MARK_SEC = 3600        # 🏷 позначення «на видалення» — раз на годину (лише підрахунок)
CLEANUP_RULES = {'episode_nosignal_days': 7, 'episode_days': 0,
                 'anom_aux_days': 2, 'research_other_days': 30,
                 'research_ai_days': 0, 'anom_done_days': 60}
# 🏆🧠 РЕЗУЛЬТАТИ навчання (еталони, антибаза, дослідження угод ШІ, епізоди із
# сигналом) чистяться НЕ за датою, а за ЯКІСТЮ (вимога 22.11): мозок спершу
# оцінює всі записи, позначає найгірші й дублі кращих і видаляє лише їх, коли
# база переповнена. Службові дані (без результату) — за датою, як і раніше.
ETALON_KEEP = 240              # м'яка стеля бази: вище — позначаємо найслабші
ETALON_DUP_DIST = 0.04         # майже той самий вхід — лишається кращий із двох
RESEARCH_AI_KEEP = 600         # дослідження угод ШІ: тримаємо найінформативніші
EPISODE_SIG_KEEP = 2000        # епізоди із сигналом ШІ: тримаємо найінформативніші
CLEANUP_RULES_UA = [
    'епізоди заряду без сигналу ШІ — старші за 7 днів (результату в них немає)',
    'допоміжні аномалії (🧭 напрямок / 👤 підписки) — старші за 2 дні',
    'аномалії з повним наслідком — старші за 60 днів (калібровка бере 30)',
    'дослідження угод НЕ ШІ — старші за 30 днів',
    '🏆 еталони: дубль кращого входу і найслабші, коли базу переповнено (> %d)' % ETALON_KEEP,
    '❌ антибаза: дубль глибшого уроку і найменш збиткові, коли базу переповнено (> %d)' % ETALON_KEEP,
    '🔬 дослідження угод ШІ: найменш показові, коли їх > %d (угоди з еталонів захищені)' % RESEARCH_AI_KEEP,
    '📈 епізоди із сигналом: найменш показові, коли їх > %d' % EPISODE_SIG_KEEP,
]
OPEN_WINDOW_SEC = 1800
BLOCK_LOG_GAP = 900            # однакова відмова ШІ в лог — не частіше раз на 15 хв
HEARTBEAT_SEC = 900            # 🤖 «огляд» ШІ в 🧾 Лог — раз на 15 хв або на зміну точок входу



# 14.12: причина «по монеті вже відкрита угода» (тихо, без лога і без спроб)
AI_BUSY_WHY = 'по монеті вже відкрита угода'

def ai_book_for_src(s: Optional[Dict], src: Optional[str]) -> Tuple[str, str]:
    """🏦 Книга угоди ШІ з урахуванням Пружини-джерела (07.12). ЧИСТА.
    → (книга, причина). Джерелу заборонено реальні угоди → 'paper' (реальну не
    відкриваємо); інакше книга з налаштувань. src: 'wl' | 'scan' | інше."""
    s = s or {}
    book = s.get('book') or 'auto'
    key = {'wl': 'real_from_wl', 'scan': 'real_from_scan'}.get(str(src or '').lower())
    if key and s.get(key) is False and book in ('auto', 'real'):
        name = '🌀 Пружини WATCHLIST' if key == 'real_from_wl' else '🔭 Пружини — скан біржі'
        return 'paper', f'реальні угоди з {name} вимкнено → 🧪 paper'
    return book, ''


def vob5_gate(side: str, obs: Optional[Dict], ready_t, now, swing_length: int = 10,
              wait_sec: float = 1800, tf_sec: int = 300) -> Dict:
    """📦 Підтвердження готового входу НОВИМ VOB 5m (09.12). ЧИСТА.

    `obs` — детектор Volumized OB над 5m-свічками з живою (як на графіку бота);
    береться РІВНО `latest_ob` — самий останній блок. «Новий» = став ВИДИМИМ
    (formation_time + swing_length·5m) не раніше моменту готовності входу
    `ready_t`. 14.12: останній блок на графіку, що був ще ДО готовності, уже в
    бік угоди → `ok` одразу (не чекаємо новий); проти / зламаний → чекаємо
    новий. → {'state': ok | against | wait | expired, 'vob', 'why'}:
      • ok — новий блок у бік угоди (не breaker) → відкриваємо;
      • against — новий блок ПРОТИ → хибний пробій, точку відкидаємо;
      • wait — нового блоку ще немає (або він зламаний) → чекаємо;
      • expired — чекали довше `wait_sec` → точка згасає."""
    sd = str(side or '').upper()
    rt, nw = _f(ready_t), _f(now)
    out = {'state': 'wait', 'vob': None, 'why': ''}
    if sd not in ('LONG', 'SHORT') or rt is None or nw is None:
        out['why'] = 'немає даних'
        return out
    lo = (obs or {}).get('latest_ob') if obs else None
    if lo:
        try:
            ft = float(lo.get('formation_time') or lo.get('start_time') or 0)
        except (TypeError, ValueError):
            ft = 0.0
        if ft > 1e11:
            ft /= 1000.0
        seen = ft + max(1, int(swing_length or 1)) * tf_sec if ft else 0.0
        # 14.12 (вимога): ОСТАННІЙ VOB 5m на графіку, що з'явився ще ДО моменту
        # готовності, — уже в бік угоди (не breaker) → НЕ чекаємо новий, вхід одразу.
        # Проти / зламаний → чекаємо НОВИЙ блок (нижче) у бік угоди.
        if seen and seen < rt and not lo.get('breaker') and \
                ('LONG' if lo.get('type') == 'Bull' else 'SHORT') == sd:
            try:
                top, bot = float(lo['top']), float(lo['bottom'])
            except (KeyError, TypeError, ValueError):
                top = bot = None
            out['vob'] = {'side': sd, 't': int(ft), 'seen_t': int(seen), 'top': top,
                          'bottom': bot, 'last': True}
            out.update(state='ok', why=f'📦 останній VOB 5m на графіку {sd} у бік угоди')
            return out
        if seen and seen >= rt and not lo.get('breaker'):
            vside = 'LONG' if lo.get('type') == 'Bull' else 'SHORT'
            try:
                top, bot = float(lo['top']), float(lo['bottom'])
            except (KeyError, TypeError, ValueError):
                top = bot = None
            out['vob'] = {'side': vside, 't': int(ft), 'seen_t': int(seen), 'top': top, 'bottom': bot}
            if vside == sd:
                out.update(state='ok', why=f'📦 новий VOB 5m {vside} у бік угоди')
            else:
                out.update(state='against',
                           why=f'📦 новий VOB 5m {vside} ПРОТИ входу {sd} — хибний пробій, точку відкинуто')
            return out
    waited = nw - rt
    if waited > float(wait_sec or 0):
        out.update(state='expired', why=f'📦 нового VOB 5m немає {int(waited // 60)} хв — точку відкинуто')
    else:
        out['why'] = f'⏳ чекаємо новий VOB 5m ({int(max(0, waited) // 60)} / {int(float(wait_sec) // 60)} хв)'
    return out


def ai_settings_norm(raw: Optional[Dict]) -> Dict:
    """🤖 Налаштування ШІ з валідацією. ЧИСТА. Невідоме / биті → дефолт."""
    s = dict(AI_DEFAULTS)
    r = raw if isinstance(raw, dict) else {}
    for k in ('enabled', 'exit_enabled', 'allow_long', 'allow_short', 'learning_enabled',
              'etalon_enabled', 'mem_gate', 'cleanup_enabled', 'sl_enabled', 'discharge_confirm',
              'false_start_exit', 'exh_exit', 'self_learning', 'brain_mode',
              'brain_all_scenarios', 'real_from_wl', 'real_from_scan', 'struct_sl',
              'loss_hard_only', 'loss_sl_only', 'vob5_confirm', 'rr_gate', 'dir_vob5',
              'sl_ob15_only', 'ctx_gate', 'risk_sizing', 'ctx_wait', 'dec_gate', 'flip_dec_guard',
              'stop_liq', 'e4_own', 'stop_learn'):
        if k in r:
            s[k] = bool(r[k])
    if r.get('exit_mode') in ('confirmed', 'all'):
        s['exit_mode'] = r['exit_mode']
    if r.get('book') in AI_BOOKS:
        s['book'] = r['book']
    if r.get('sl_source') in AI_SL_SOURCES:
        s['sl_source'] = r['sl_source']
    if r.get('discharge_tf') == 'v1h':      # 29.11: VOB 1H → VOB 15m
        s['discharge_tf'] = 'v15'
    elif r.get('discharge_tf') in DISCHARGE_TFS + ('auto',):
        s['discharge_tf'] = r['discharge_tf']
    if r.get('thesis_mode') in THESIS_MODES:
        s['thesis_mode'] = r['thesis_mode']
    if r.get('brain_lead') in BRAIN_LEAD_MODES:
        s['brain_lead'] = r['brain_lead']
    for k, lo, hi in (('thesis_wait_min', 10, 720), ('thesis_pull_pct', 5, 90),
                      ('thesis_runaway_r', 0.3, 5.0)):
        if r.get(k) is not None:
            try:
                v = max(lo, min(hi, float(r[k])))
                s[k] = int(v) if k != 'thesis_runaway_r' else round(v, 2)
            except (TypeError, ValueError):
                pass
    if r.get('profit_trail') in ('learn', 'on', 'off'):
        s['profit_trail'] = r['profit_trail']
    if 'profit_lock' in r:
        s['profit_lock'] = bool(r.get('profit_lock'))
    try:
        if r.get('lock_arm_pct') is not None:
            s['lock_arm_pct'] = round(min(10.0, max(0.2, float(r['lock_arm_pct']))), 2)
        if r.get('lock_keep') is not None:
            s['lock_keep'] = round(min(0.9, max(0.1, float(r['lock_keep']))), 2)
    except (TypeError, ValueError):
        pass
    _tv = str(r.get('trail_variant') or '')
    try:
        _a, _d = (float(x) for x in _tv.split('/'))
        if 0.2 <= _a <= 5 and 0.1 <= _d <= 3:
            s['trail_variant'] = f'{_a:g}/{_d:g}'
    except (ValueError, TypeError):
        pass
    if r.get('banner_filter') in ('smc_rdy', 'off'):
        s['banner_filter'] = r['banner_filter']
    if r.get('rdy_filter') in AI_RDY_FILTERS:
        s['rdy_filter'] = r['rdy_filter']
    sc = r.get('scenarios')
    if isinstance(sc, (list, tuple)):
        got = [x for x in AI_SCENARIOS if x in {str(v).upper() for v in sc}]
        s['scenarios'] = got or ['E2']
    for k, lo, hi, cast in (('min_charge', 0, 100, float), ('max_open', 1, 50, int),
                            ('max_per_30m', 1, 50, int), ('flip_cooldown_min', 0, 1440, int),
                            ('hold_pot', 0, 100, float), ('sl_fallback_pct', 0.2, 20.0, float),
                            ('etalon_min_r', 0.5, 10.0, float), ('etalon_min_sim', 0.0, 1.0, float),
                            ('etalon_min_p', 0.3, 0.95, float), ('mem_skip_r', -2.0, 1.0, float),
                            ('mem_skip_p', 0.0, 0.9, float), ('sl_min_pct', 0.0, 10.0, float),
                            ('sl_max_pct', 0.0, 20.0, float), ('min_conf', 0, 100, int),
                            ('risk_ref_pct', 0.5, 10.0, float), ('liq_share', 0.3, 0.95, float),
                            ('stop_liq_atr', 0.0, 2.0, float),
                            ('discharge_bars', 1, 4, int), ('discharge_bars_15m', 1, 8, int),
                            ('struct_sl_buf_pct', 0.0, 2.0, float), ('vob5_wait_min', 10, 480, int),
                            ('chase_btc_pct', 0.0, 20.0, float), ('loss_cooldown_min', 0, 1440, int),
                            ('burst_max', 0, 50, int), ('burst_min', 1, 240, int),
                            ('btc_climax_h', 0.0, 24.0, float),
                            ('ctx_rev_min', 0, 3, int), ('ctx_brk_max', 0, 3, int),
                            ('ctx_wait_min', 10, 1440, int), ('ctx_wait_run_r', 0.2, 5.0, float),
                            ('dec_against_min', 50, 100, int)):
        if k in r:
            try:
                s[k] = cast(max(lo, min(hi, float(r[k]))))
            except (TypeError, ValueError):
                pass
    # 27.12: новий алгоритм входу (вимога) — разово: E1 додається до збережених
    # сценаріїв, теза «чекати відкат» вимикається. Далі вибір людини поважається.
    if r and 'ctx_mig_2712' not in r:
        if isinstance(r.get('scenarios'), (list, tuple)) and 'E1' not in s['scenarios']:
            s['scenarios'] = [x for x in AI_SCENARIOS if x in set(s['scenarios']) | {'E1'}]
        if r.get('thesis_mode') in (None, 'auto'):
            s['thesis_mode'] = 'off'
    s['ctx_mig_2712'] = True
    # 14.12: разова міграція стелі стопу — збережений старий дефолт 4% → 2%;
    # вибір, збережений уже після правки (несе позначку), поважається.
    if 'sl_cap_v2' not in r:
        try:
            if abs(float(r.get('sl_max_pct', 4.0)) - 4.0) < 1e-9:
                s['sl_max_pct'] = 2.0
        except (TypeError, ValueError):
            pass
    s['sl_cap_v2'] = True
    # 14.12: «💥 Старт розряду» — лише точки з першим VOB 5m (вимога) → разово
    # переводимо збережений спосіб підтвердження на 'vobf'; далі вибір поважається.
    if r and 'dis_vobf_v1' not in r and r.get('discharge_tf') in (None, 'v15', 'v1h'):
        s['discharge_tf'] = 'vobf'
    s['dis_vobf_v1'] = True
    # 29.12: тінь розряду 24–27.12 — «перший VOB 5m» найгірший (−1.13% за 24 год), закриття
    # 15m — найкращий серед входів у бік пробою за обома мірками → разово vobf → 15m.
    if 'dis_15m_v1' not in r and s.get('discharge_tf') == 'vobf':
        s['discharge_tf'] = '15m'
    s['dis_15m_v1'] = True
    # 14.12: очікування нового VOB 5m — старий дефолт 90 хв разово → 30 хв.
    if 'vob5_wait_v2' not in r:
        try:
            if int(float(r.get('vob5_wait_min', 90))) == 90:
                s['vob5_wait_min'] = 30
        except (TypeError, ValueError):
            pass
    s['vob5_wait_v2'] = True
    # 22.12: «у мінусі — лише по SL» разово вимикаємо (вимога); далі вибір поважається.
    if 'loss_sl_off_v1' not in r:
        s['loss_sl_only'] = False
    s['loss_sl_off_v1'] = True
    # 28.12: озброєння фіксації 0.8 → 1.0 % (збережене рівно 0.8 разово; інше поважаємо).
    if 'lock_arm_v2' not in r:
        try:
            if abs(float(s.get('lock_arm_pct', 1.0)) - 0.8) < 1e-9:
                s['lock_arm_pct'] = 1.0
        except (TypeError, ValueError):
            pass
    s['lock_arm_v2'] = True
    # 28.12: ворота ШІ «за банером» — разово вимикаємо збережене smc_rdy (старий дефолт).
    if 'banner_off_v1' not in r and s.get('banner_filter') == 'smc_rdy':
        s['banner_filter'] = 'off'
    s['banner_off_v1'] = True
    # 30.12: ШІ веде вхід — разово: Decision-поріг 70 → 65, E3 до сценаріїв.
    if r and 'lead_mig_3012' not in r:
        try:
            if int(float(r.get('dec_against_min', 70))) == 70:
                s['dec_against_min'] = 65
        except (TypeError, ValueError):
            pass
        if isinstance(r.get('scenarios'), (list, tuple)) and 'E3' not in s['scenarios']:
            s['scenarios'] = [x for x in AI_SCENARIOS if x in set(s['scenarios']) | {'E3'}]
    s['lead_mig_3012'] = True
    if s['sl_max_pct'] and s['sl_max_pct'] < s['sl_min_pct']:
        s['sl_max_pct'] = s['sl_min_pct']
    return s


def ai_settings_migrate(scanner_s: Optional[Dict], tm_s: Optional[Dict]) -> Dict:
    """Перший запуск: переносимо наявні ключі сканера / TM у власні. ЧИСТА."""
    a, t = scanner_s or {}, tm_s or {}
    raw = {}
    if 'ai_signal_enabled' in a:
        raw['enabled'] = a.get('ai_signal_enabled')
    if 'ai_min_charge' in a:
        raw['min_charge'] = a.get('ai_min_charge')
    if 'ai_learning_enabled' in a:
        raw['learning_enabled'] = a.get('ai_learning_enabled')
    if 'ai_exit_mode' in t:
        raw['exit_mode'] = t.get('ai_exit_mode')
    return ai_settings_norm(raw)


def _mem():
    """🧠 ШІ (пам'ять випадків) — сусідній модуль без пакета."""
    return _sib('ai_memory')


CHASE_SEC = 4 * 3600           # 🏃 вікно руху BTC для анти-погоні


def btc_move_pct(bars: Optional[List[Dict]], sec: int = CHASE_SEC) -> Optional[float]:
    """Зміна ціни (%) за останні `sec` по ЗАКРИТИХ 1h-свічках: закриття останньої
    свічки проти закриття свічки `sec` тому. Мало свічок → None. ЧИСТА."""
    n = int(sec // 3600)
    rows = [b for b in (bars or []) if _bar_close(b) is not None]
    if n < 1 or len(rows) < n + 1:
        return None
    a, b = _bar_close(rows[-1 - n]), _bar_close(rows[-1])
    return round((b - a) / a * 100.0, 3) if a else None


def _bar_close(b) -> Optional[float]:
    for k in ('p', 'close', 'c'):
        try:
            v = float((b or {}).get(k))
        except (TypeError, ValueError, AttributeError):
            continue
        if v > 0:
            return v
    return None


LOCK_FEE_PCT = 0.12      # беззбиток + комісії входу/виходу (taker ×2 + запас)


def profit_lock_step(side, entry, prev, cur, lo=None, hi=None,
                     arm_pct=0.8, keep=0.5, fee_pct=LOCK_FEE_PCT, be_at=None):
    """🔒 ЧИСТА: крок фіксації прибутку угоди ШІ у % ціни (15.12).
    Пік — сприятливий екстремум тіку; озброєння, коли пік ≥ arm_pct; стоп =
    max(fee_pct, пік × keep). Стоп перевіряється НЕсприятливим екстремумом тіку
    проти стопу ПОПЕРЕДНЬОГО стану (ґніт в обидва боки не закриває сам себе).
    → (state, hit) — hit = {'stop_pct', 'stop_px', 'peak_pct'} або None."""
    try:
        en = float(entry); px = float(cur)
    except (TypeError, ValueError):
        return (prev or {}), None
    if en <= 0 or px <= 0:
        return (prev or {}), None
    sg = 1 if str(side).upper() == 'LONG' else -1
    def _pct(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = px
        return sg * (v - en) / en * 100.0
    fav = _pct(hi if sg > 0 else lo) if (hi if sg > 0 else lo) is not None else _pct(px)
    adv = _pct(lo if sg > 0 else hi) if (lo if sg > 0 else hi) is not None else _pct(px)
    st = dict(prev or {})
    hit = None
    if st.get('armed') and st.get('stop_pct') is not None and adv <= float(st['stop_pct']):
        sp = float(st['stop_pct'])
        hit = {'stop_pct': sp, 'stop_px': en * (1 + sg * sp / 100.0),
               'peak_pct': float(st.get('peak_pct') or 0)}
    peak = max(float(st.get('peak_pct') or 0), fav, _pct(px))
    st['peak_pct'] = round(peak, 4)
    be = _f(be_at)
    if peak >= float(arm_pct) or (be is not None and be > 0 and peak >= be):
        # 30.12: `be_at` — ранній беззбиток (стоп на вхід + комісії) до озброєння фіксації
        stop = max(float(fee_pct), peak * float(keep)) if peak >= float(arm_pct) else float(fee_pct)
        st['stop_pct'] = round(max(float(st.get('stop_pct') or -99), stop), 4)
        if not st.get('armed'):
            st['armed'] = True
            st['armed_new'] = True
        else:
            st.pop('armed_new', None)
    return st, hit


def chase_block(side: str, btc_move: Optional[float], max_pct) -> str:
    """🏃 Анти-погоня (15.12): BTC за 4 год уже пройшов ≥ `max_pct` % у бік угоди →
    рух відбувся, вхід запізнілий. Немає даних / 0 → не блокує. ЧИСТА."""
    try:
        mx = float(max_pct or 0)
    except (TypeError, ValueError):
        mx = 0.0
    if mx <= 0 or btc_move is None:
        return ''
    sg = 1.0 if str(side).upper() == 'LONG' else -1.0
    if sg * float(btc_move) >= mx:
        return (f'🏃 погоня: BTC за 4 год {float(btc_move):+.2f}% у бік угоди ≥ {mx:g}% — '
                f'рух уже відбувся, вхід запізнілий')
    return ''


def burst_block(side: str, open_sides, now: float, max_n, minutes) -> str:
    """🧲 Пачка однобічних входів (23.12): за останні `minutes` хв уже `max_n` нових
    угод ШІ в цей самий бік → ще одна — та сама ставка на ринок. 0 → не діє. ЧИСТА."""
    try:
        mx, win = int(max_n or 0), float(minutes or 0) * 60
    except (TypeError, ValueError):
        return ''
    if mx <= 0 or win <= 0:
        return ''
    sd = str(side).upper()
    n = sum(1 for x in (open_sides or [])
            if isinstance(x, (list, tuple)) and len(x) >= 2 and str(x[1]).upper() == sd
            and 0 <= now - float(x[0]) < win)
    if n >= mx:
        return (f'🧲 пачка: за {int(win // 60)} хв уже {n} нових угод ШІ {sd} — одна свічка ринку '
                f'дає «пробій» багатьом монетам, ще одна угода — та сама ставка (не більше {mx})')
    return ''


def btc_climaxes(rows15, rows1h, now: float, hours: float = 3.0) -> List[Dict]:
    """🌋 Свічки-кульмінації BTC (обсяг ≥ ×3 медіани — правило ⚠ аномалій,
    `vol_anomaly.anomaly_at`) на закритих 15m / 1h за останні `hours` год.
    → [{t (кінець свічки), tf, dir up|dn, rv}]. ЧИСТА."""
    va = _sib('vol_anomaly')
    out = []
    if not va or not hours:
        return out
    for tf, rows, sec in (('15m', rows15, 900), ('1h', rows1h, 3600)):
        try:
            rr = va.bar_rows(rows or [])
        except Exception:
            continue
        for i in range(len(rr)):
            end = rr[i]['t'] + sec
            if not (0 <= now - end <= hours * 3600):
                continue
            a = va.anomaly_at(rr, i)
            if a and a.get('k') == 'climax' and rr[i].get('up') is not None:
                out.append({'t': end, 'tf': tf, 'dir': 'up' if rr[i]['up'] else 'dn',
                            'rv': round(float(a.get('rv') or 0), 1)})
    return out


def btc_climax_block(side: str, climaxes, hours) -> str:
    """🌋 BTC уже дав кульмінацію в бік угоди → рух видихся, вхід на виснаженні.
    0 год / немає даних → не блокує. ЧИСТА."""
    try:
        h = float(hours or 0)
    except (TypeError, ValueError):
        h = 0.0
    if h <= 0 or not climaxes:
        return ''
    want = 'up' if str(side).upper() == 'LONG' else 'dn'
    hit = [c for c in climaxes if c.get('dir') == want]
    if not hit:
        return ''
    c = max(hit, key=lambda x: x.get('t') or 0)
    return (f"🌋 BTC уже дав кульмінацію {'вгору' if want == 'up' else 'вниз'} ({c.get('tf')}, "
            f"обсяг ×{c.get('rv')}) за {h:g} год — рух видихся, вхід у бік угоди на виснаженні")


def loss_cooldown_block(loss_t, now: float, minutes) -> str:
    """⏸ Пауза після збитку по монеті (15.12). ЧИСТА."""
    try:
        cd, lt = float(minutes or 0) * 60, float(loss_t or 0)
    except (TypeError, ValueError):
        return ''
    if cd <= 0 or lt <= 0 or now - lt >= cd:
        return ''
    ago, left = int((now - lt) // 60), int((cd - (now - lt)) // 60) + 1
    return (f'⏸ пауза після збитку: угода ШІ по монеті закрилась у мінус {ago} хв тому — '
            f'повтор не раніше ніж через {left} хв')


# ── 🧭 КОНТЕКСТ ДО СИГНАЛУ (27.12) ────────────────────────────────────────
CTX_REV_SCEN = ('E1', 'E3', 'E4')     # розворот / відкат — потрібен перегрів проти угоди
CTX_BRK_SCEN = ('E2',)                # пробій — лише за старшим рухом
CTX_MIN_BARS = 210                    # EMA200 1h + 50 чотиригодинних свічок
CTX_PART_UA = {'trend4h': 'тренд 4H', 'ema200': 'EMA200 1h', 'btc4': 'BTC 4 год'}


def _ema_last(vals: List[float], n: int) -> Optional[float]:
    if len(vals) < n:
        return None
    k, e = 2.0 / (n + 1), vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def pre_context(side: str, bars1h, btc1h=None) -> Optional[Dict]:
    """🧭 Ситуація ДО сигналу (27.12). ЧИСТА. Лише ЗАКРИТІ 1h-свічки монети і BTC.
    Три ознаки «проти старшого руху» (True = проти угоди):
      · trend4h — EMA20 < EMA50 на 4H для LONG (для SHORT навпаки);
      · ema200  — ціна з іншого боку EMA200 1h (LONG під нею, SHORT над нею);
      · btc4    — BTC за 4 год ішов проти угоди.
    Мало свічок монети → None (ворота не блокують). BTC немає → ознака None."""
    rows = [b for b in (bars1h or []) if _bar_close(b) is not None and _bar_sec(b) is not None]
    if len(rows) < CTX_MIN_BARS:
        return None
    d = 1 if str(side).upper() == 'LONG' else -1
    c = [_bar_close(b) for b in rows]
    px = c[-1]
    e200 = _ema_last(c, 200)
    grp: Dict[int, float] = {}
    cnt: Dict[int, int] = {}
    for b, v in zip(rows, c):
        k = _bar_sec(b) // 14400
        grp[k] = v                      # закриття 4H = закриття останньої години
        cnt[k] = cnt.get(k, 0) + 1
    c4 = [grp[k] for k in sorted(grp) if cnt[k] == 4]
    e20, e50 = _ema_last(c4, 20), _ema_last(c4, 50)
    parts: Dict[str, Optional[bool]] = {
        'trend4h': (d * (e20 - e50) < 0) if (e20 is not None and e50 is not None) else None,
        'ema200': (d * (px - e200) < 0) if e200 else None,
        'btc4': None}
    bm = btc_move_pct(btc1h) if btc1h else None
    if bm is not None and bm != 0:
        parts['btc4'] = d * bm < 0
    n = sum(1 for v in parts.values() if v)
    known = sum(1 for v in parts.values() if v is not None)
    txt = ' · '.join(f"{CTX_PART_UA[k]} {'проти' if v else 'за'}"
                     for k, v in parts.items() if v is not None)
    return {'n': n, 'known': known, 'parts': parts, 'btc4': bm,
            'ema200_pct': round((px / e200 - 1) * 100, 3) if e200 else None,
            'text': f'проти старшого руху {n} з 3' + (f' ({txt})' if txt else '')}


CTX_WAIT_PREFIX = '🧭 контекст'
DEC_GATE_PREFIX = '🧠 Decision проти'


def dec_view(dec) -> Optional[Dict]:
    """🧠 29.12 Банер рішення по монеті → {side, p} (p — % переможного боку). ЧИСТА.
    NEUTRAL / немає ймовірностей → None."""
    if not isinstance(dec, dict):
        return None
    reco = str(dec.get('recommended') or '').upper()
    if reco not in ('LONG', 'SHORT'):
        return None
    try:
        p = float(dec.get('prob_long') if reco == 'LONG' else dec.get('prob_short'))
    except (TypeError, ValueError):
        return None
    if p <= 1.0:
        p *= 100.0
    return {'side': reco, 'p': round(p, 1)}


def dec_block(side: str, dec, s: Dict) -> str:
    """🧠 Ворота «Decision проти» (29.12, кейс ZEC: банер LONG 72% «сильний», а ШІ
    відкрив SHORT). ЧИСТА. '' = вхід дозволено. Банер рішення протилежний угоді з
    силою ≥ `dec_against_min` → ні. Немає вердикту / нейтраль → не блокує."""
    if not (s or {}).get('dec_gate', True):
        return ''
    v = dec_view(dec)
    sd = str(side).upper()
    if not v or v['side'] == sd:
        return ''
    mn = float((s or {}).get('dec_against_min', 70))
    if v['p'] >= mn:
        return (f"{DEC_GATE_PREFIX}: банер рішення {v['side']} {v['p']:.0f}% "
                f"(≥ {mn:.0f}%), а вхід {sd}")
    return ''


def ctx_wait_new(S: str, sc_res: Dict, px, stop, now: float, why: str) -> Optional[Dict]:
    """⏳ Точка входу, яку відклали ворота контексту (28.12). ЧИСТА."""
    try:
        px = float(px)
    except (TypeError, ValueError):
        return None
    if px <= 0:
        return None
    sc = (sc_res or {}).get('scenario') or {}
    side = str((sc_res or {}).get('side') or '').upper()
    try:
        st = float(stop) if stop else None
    except (TypeError, ValueError):
        st = None
    if st is not None and (st <= 0 or (side == 'LONG' and st >= px) or (side == 'SHORT' and st <= px)):
        st = None
    risk = abs(px - st) if st else px * 0.01
    return {'S': S, 'side': side, 'scen': sc.get('key'), 'name': sc.get('name'),
            'point': f"{S}|{side}|{sc.get('key')}|{int(float(sc.get('last_t') or now))}",
            't0': float(now), 'px0': px, 'stop': st, 'risk': risk, 'why': why,
            'best': dict(sc_res, ready=True), 'checks': 0, 'last_why': why}


def ctx_wait_step(w: Dict, px, now: float, s: Dict, cur: Optional[Dict] = None) -> str:
    """⏳ Чи ще чекаємо (28.12). ЧИСТА. '' = точка жива; інакше — чому знята.
    `cur` — свіжа оцінка того самого боку (сценарій зламано / готовий інший)."""
    s = s or {}
    wait = float(s.get('ctx_wait_min', 240) or 240) * 60.0
    t0 = w.get('t0')
    if now - float(now if t0 is None else t0) > wait:
        return f"⌛ контекст так і не став сприятливим за {int(wait // 60)} хв"
    try:
        px = float(px)
    except (TypeError, ValueError):
        return ''
    d = 1.0 if w.get('side') == 'LONG' else -1.0
    st = w.get('stop')
    if st and d * (px - float(st)) <= 0:
        return f"🛑 ціна дійшла до стопу {st} до входу — точку знято"
    run = float(s.get('ctx_wait_run_r', 1.0) or 1.0)
    rk = float(w.get('risk') or 0)
    if rk > 0 and d * (px - float(w['px0'])) / rk >= run:
        return f"🏃 ціна пішла на {run:g}R у бік угоди без нас — не женемось"
    sc = (cur or {}).get('scenario') or {}
    if sc.get('key') == w.get('scen') and sc.get('broken'):
        return '✗ сценарій зламано: ' + str(sc.get('broken'))[:120]
    return ''


def ctx_block(scen_key: str, ctx: Optional[Dict], s: Dict) -> str:
    """🧭 Ворота контексту (27.12). ЧИСТА. '' = вхід дозволено.
    Розворот без перегріву старшого руху / пробій проти старшого руху → ні."""
    if not (s or {}).get('ctx_gate', True) or not ctx or int(ctx.get('known') or 0) < 2:
        return ''
    n = int(ctx.get('n') or 0)
    k = str(scen_key or '').upper()
    if k in CTX_REV_SCEN:
        need = int((s or {}).get('ctx_rev_min', 2))
        if n < need:
            return (f"🧭 контекст: розворот без перегріву — {ctx.get('text')}, "
                    f"потрібно ≥ {need}")
    elif k in CTX_BRK_SCEN:
        mx = int((s or {}).get('ctx_brk_max', 1))
        if n > mx:
            return (f"🧭 контекст: пробій проти старшого руху — {ctx.get('text')}, "
                    f"дозволено ≤ {mx}")
    return ''


def ai_entry_block_learned(ep, side, s, brain, eb, open_n, opens, last, now, rdy=None,
                           discharge=None, scen_key='', learned=None, knn_ok=False,
                           banner=None, btc_move=None, loss_t=None, open_sides=None,
                           btc_cl=None, ctx=None, dec=None, mem=None) -> tuple:
    """🧠 Ворота входу з урахуванням ПАМ'ЯТІ (06.12). ЧИСТА (крім імпорту модуля).
    Кожна відмова отримує клас; клас, який за фактичними результатами відсікав
    КРАЩІ точки, ніж ті, що проходили, знімається (і перевіряються наступні
    ворота). Мозок еталонів знімається ще й коли k-NN пам'яті за вхід.
    Захисні (ліміти, вимкнений бік, мозок графіка, R) — ніколи.
    → (причина '' = відкриваємо, [(клас, пояснення знятих воріт)])."""
    m = _mem()
    skip, notes = set(), []
    for _ in range(10):
        why = ai_entry_block(ep, side, s, brain, eb, open_n, opens, last, now, rdy=rdy,
                             discharge=discharge, scen_key=scen_key, skip=skip, banner=banner,
                             btc_move=btc_move, loss_t=loss_t, open_sides=open_sides,
                             btc_cl=btc_cl, ctx=ctx, dec=dec, mem=mem)
        if not why:
            return '', notes
        cls = m.block_class(why)
        if cls in skip:
            return why, notes
        ok, note = m.gate_override(learned, cls, side)
        if not ok:
            return why, notes
        skip.add(cls)
        notes.append((cls, note))
    return why, notes


def ai_entry_block_lead(ep, side, s, brain, eb, open_n, opens, last, now, mem=None,
                        **kw) -> tuple:
    """🧠 30.12 Ворота, коли ВЕДЕ ШІ. ЧИСТА (крім імпорту модуля).
    ШІ «брати» → ворота-підказки (`LEAD_ADVISORY`) знімаються по черзі,
    захисні лишаються; «ні» → відмова ШІ; «збирає досвід» → як правила.
    → (причина '' = відкриваємо, [зняті підказки])."""
    m = _mem()
    v = (mem or {}).get('verdict')
    if v == 'skip':
        return '🧠 ШІ: ' + ((mem or {}).get('reason') or 'ні'), []
    skip, lifted = set(), []
    for _ in range(16):
        why = ai_entry_block(ep, side, s, brain, eb, open_n, opens, last, now, skip=skip,
                             mem=mem, **kw)
        if not why or v != 'take':
            return why, lifted
        cls = m.block_class(why)
        if cls not in getattr(m, 'LEAD_ADVISORY', ()) or cls in skip:
            return why, lifted
        skip.add(cls)
        lifted.append((cls, why))
    return why, lifted


def ai_entry_block(ep: Optional[Dict], side: str, s: Dict, brain: Optional[Dict],
                   eb: Optional[Dict], open_n: int, opens: List[float],
                   last: Optional[tuple], now: float, rdy: Optional[Dict] = None,
                   discharge: Optional[Dict] = None, scen_key: str = '',
                   skip=(), banner: Optional[Dict] = None, btc_move=None, loss_t=None,
                   open_sides=None, btc_cl=None, ctx=None, dec=None, mem=None) -> str:
    """ЧОМУ готова точка входу НЕ стала угодою (22.11) — '' = відкриваємо. ЧИСТА.
    Те саме правило, що в `_try_signal`: показ у таблиці / огляді / тумблері
    пояснює кожен «тихий» пропуск, а не лише ті, що доходять до біржі."""
    s, ep, brain = s or {}, ep or {}, brain or {}
    sd = str(side).upper()
    if not brain.get('ok'):
        return '🧠 мозок не пустив: ' + (brain.get('reason') or 'чек-лист не пройдено')
    # 💥 E2 «Старт розряду»: лише ПІДТВЕРДЖЕНИЙ закритими свічками (23.11)
    skip = set(skip or ())
    if scen_key == 'E2' and s.get('discharge_confirm', True) and 'discharge' not in skip:
        ds = discharge or {}
        if ds.get('state') != 'confirmed':
            return '💥 розряд не підтверджено: ' + (ds.get('note') or
                                                   DISCHARGE_STATE_UA.get(ds.get('state'), 'немає даних'))
    if 'context' not in skip:
        cxb = ctx_block(scen_key, ctx, s)
        if cxb:
            return cxb
    dcb = dec_block(sd, dec, s) if 'decision' not in skip else ''
    if dcb:
        return dcb
    bb = banner_block(sd, banner) if 'banner' not in skip else ''
    if bb:
        return bb
    rb = rdy_block(sd, rdy, s.get('rdy_filter') or 'off')
    if rb and not (skip & {'rdy_flat', 'rdy_against', 'rdy_off'}
                   and _mem().block_class(rb) in skip):
        return rb
    mc = float(s.get('min_conf') or 0)
    conf = brain.get('confidence')
    if mc > 0 and conf is not None and float(conf) < mc and 'conf' not in skip:
        return f'🎯 впевненість {int(conf)} < {int(mc)}'
    if 'chase' not in skip:
        cb = chase_block(sd, btc_move, s.get('chase_btc_pct', 0))
        if cb:
            return cb
    if 'cooldown' not in skip:
        lb = loss_cooldown_block(loss_t, now, s.get('loss_cooldown_min', 0))
        if lb:
            return lb
    if 'btc_climax' not in skip:
        cb2 = btc_climax_block(sd, btc_cl, s.get('btc_climax_h', 0))
        if cb2:
            return cb2
    bu = burst_block(sd, open_sides, now, s.get('burst_max', 0), s.get('burst_min', 0))
    if bu:
        return bu
    sig = ep.get('signal') or {}
    if sig.get('own') and 'episode' not in skip:
        return f"у цьому епізоді заряду вже була угода ШІ ({sig.get('side')})"
    tr = (ep.get('ai_tries') or {}).get(sd) or [0, 0]
    if tr[0] >= SIGNAL_TRIES and 'retry' not in skip:
        return f'{SIGNAL_TRIES} спроби відкриття в цьому епізоді не вдались'
    if tr[1] and now - float(tr[1]) < SIGNAL_RETRY_SEC and 'retry' not in skip:
        return f'повтор відкриття не раніше ніж через {int((SIGNAL_RETRY_SEC - (now - float(tr[1]))) // 60) + 1} хв'
    why = ai_limits_block(sd, s, open_n, opens, last, now)
    if why and not ('flip' in skip and _mem().block_class(why) == 'flip'):
        return why
    # 🧠 29.12: ГОЛОВНЕ рішення — ШІ (схожі випадки всієї пам'яті, де
    # угоди з бази еталонів мають найбільшу вагу). База еталонів права «ні» не має.
    if s.get('mem_gate', True) and mem and mem.get('verdict') == 'skip':
        return '🧠 ШІ: ' + (mem.get('reason') or 'ні')
    return ''


def ai_stop_for(side: str, price, plan: Optional[Dict], ob_stop=None, ob_label: str = '',
                s: Optional[Dict] = None) -> Dict:
    """🛑 «SL з» ШІ → план угоди з обраним стопом. ЧИСТА.
    plan — стоп плану (структура / ATR 15m) · ob — рівень OB (сходи 1H → 15m →
    5m), немає → стоп плану · pct — % від ціни. Потім межі `sl_min_pct` /
    `sl_max_pct` і перерахунок ризику / R; ціль «2.2R» тягнеться за новим стопом,
    ціль Пружини — ні (тож R може змінитись)."""
    s = s or {}
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    try:
        px = float(price)
    except (TypeError, ValueError):
        px = 0.0
    plan = dict(plan or {})
    if px <= 0:
        return plan
    src = s.get('sl_source') or 'ob'

    def _ok(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v > 0 and sg * (px - v) > 0 else None

    stop, label = None, ''
    if src == 'ob':
        stop = _ok(ob_stop)
        label = ob_label or 'OB'
        if stop is None:
            stop, label = _ok(plan.get('stop')), 'структура / ATR 15m (OB не знайдено)'
    elif src == 'plan':
        stop, label = _ok(plan.get('stop')), 'структура / ATR 15m'
    if stop is None:
        pct = float(s.get('sl_fallback_pct') or 2.0)
        stop, label = px * (1 - sg * pct / 100.0), f'{pct}% від входу'
    dist = abs(px - stop) / px * 100.0
    lo, hi = float(s.get('sl_min_pct') or 0.0), float(s.get('sl_max_pct') or 0.0)
    clamp = ''
    if lo > 0 and dist < lo:
        dist, clamp = lo, f'відсунуто до мінімуму {lo}%'
    elif hi > 0 and dist > hi:
        dist, clamp = hi, f'підтягнуто до стелі {hi}%'
    stop = px * (1 - sg * dist / 100.0)
    cost = float(plan.get('cost_pct') or 0.0)
    tgt = plan.get('target')
    if plan.get('target_src') != 'spring' or not tgt:
        tgt = px + sg * 2.2 * abs(px - stop)
        plan['target_src'] = plan.get('target_src') or 'r'
    reward = abs(float(tgt) - px) / px * 100.0
    if sg * (float(tgt) - px) <= 0:
        reward = 0.0
    plan.update({'entry': round(px, 10), 'stop': round(stop, 10), 'target': round(float(tgt), 10),
                 'risk_pct': round(dist, 3), 'reward_pct': round(reward, 3),
                 'net_rr': round((reward - cost) / (dist + cost), 2) if dist > 0 else 0.0,
                 'stop_src': src, 'stop_label': label + (f' · {clamp}' if clamp else '')})
    return plan


def _find_vob15(ds: Optional[Dict]) -> Optional[Dict]:
    """Зона останнього VOB 15m із стану розряду (обраний TF або його alts)."""
    d = ds or {}
    if isinstance(d.get('vob15'), dict):
        return d['vob15']
    for x in ((d.get('alts') or {}).values() if isinstance(d.get('alts'), dict) else []):
        if isinstance(x, dict) and isinstance(x.get('vob15'), dict):
            return x['vob15']
    return None


AI_OB_STOP_TFS = ('15m', '5m')   # 14.12: стоп ШІ — OB 15m, немає → OB 5m
OB15_LABEL = 'OB 15m'            # 23.12: єдиний дозволений підпис стопу в режимі sl_ob15_only


def ob15_plan(side: str, price, plan: Optional[Dict], ob_stop, s: Optional[Dict] = None):
    """🛑 23.12: план угоди ШІ зі стопом РІВНО за останнім OB 15m. ЧИСТА.
    → (план | None, причина відмови). Рівень НЕ зсувається ні мінімумом, ні стелею:
    OB далі за `sl_max_pct` (якщо > 0) → угоди немає (а не «підтягнутий» стоп)."""
    s = s or {}
    try:
        px, lvl = float(price), float(ob_stop) if ob_stop else 0.0
    except (TypeError, ValueError):
        return None, '🛑 немає ціни для стопу OB 15m'
    sd = str(side).upper()
    if not lvl or px <= 0 or (sd == 'LONG' and not lvl < px) or (sd == 'SHORT' and not lvl > px):
        return None, '🛑 немає OB 15m у бік угоди — SL ставимо лише за ним, угоду не відкриваємо'
    dist = abs(px - lvl) / px * 100.0
    hi = 0.0 if s.get('risk_sizing') else float(s.get('sl_max_pct') or 0.0)
    if hi > 0 and dist > hi:
        return None, f'🛑 OB 15m далі за стелю стопу: −{dist:.2f}% > {hi}% — угоду не відкриваємо'
    p = ai_stop_for(sd, px, plan, lvl, OB15_LABEL + ' + буфер',
                    dict(s, sl_source='ob', sl_min_pct=float(s.get('stopx_min') or 0), sl_max_pct=0))
    p['stop_src'] = 'ob15'
    return p, ''


def ob_stop_level(zones: Optional[Dict], side: str, price, buf: float = 0.0):
    """🛑 Стоп із OB-сімей одного TF (14.12). ЧИСТА → (рівень, блок) | None.
    LONG — найновіший БИЧАЧИЙ блок ПІД ціною (стоп під низом − буфер), SHORT —
    найновіший ВЕДМЕЖИЙ НАД ціною (над верхом + буфер). Спершу internal, потім
    swing. Блок, через який ціна вже пройшла, стопом бути не може."""
    try:
        px = float(price)
    except (TypeError, ValueError):
        return None
    sd = str(side or '').upper()
    if px <= 0 or sd not in ('LONG', 'SHORT'):
        return None
    want = 'BULLISH' if sd == 'LONG' else 'BEARISH'

    def _t(o):
        v = _f(o.get('bar_time')) or 0.0
        return v / 1000.0 if v > 1e11 else v

    for fam in ('internal', 'swing'):
        for o in sorted((zones or {}).get(fam) or [], key=_t, reverse=True):
            if o.get('bias') != want:
                continue
            try:
                top, bot = float(o['bar_high']), float(o['bar_low'])
            except (KeyError, TypeError, ValueError):
                continue
            lvl = bot * (1.0 - buf) if sd == 'LONG' else top * (1.0 + buf)
            if (sd == 'LONG' and 0 < lvl < px) or (sd == 'SHORT' and lvl > px):
                return lvl, dict(o, fam=fam)
    return None


def struct_stop(side: str, price, ds: Optional[Dict], ob_stop=None, ob_label: str = '',
                buf_pct: float = 0.1) -> Dict:
    """🛑 SL ЗА СТРУКТУРОЮ (07.12). ЧИСТА.
    Розряд підтверджено «VOB 15m» → стоп за дальньою межею зони блоку (LONG —
    під низом, SHORT — над верхом) + буфер; інакше (1H закриття тощо) → OB
    (ланцюг 1H → 15m → 5m, буфер уже в рівні). Зони немає / не з того боку →
    OB. → {level, label, src, vob15_px, vob15_pct, ob_px, ob_pct}."""
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    try:
        px = float(price)
    except (TypeError, ValueError):
        px = 0.0
    out = {'level': None, 'label': '', 'src': None, 'vob15_px': None, 'vob15_pct': None,
           'ob_px': None, 'ob_pct': None}
    if px <= 0:
        return out

    def _ok(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v > 0 and sg * (px - v) > 0 else None

    b = max(0.0, float(buf_pct or 0)) / 100.0
    v1 = _find_vob15(ds) or {}
    if v1.get('side') in (None, sd):
        edge = v1.get('bottom') if sd == 'LONG' else v1.get('top')
        try:
            z = _ok(float(edge) * (1 - sg * b)) if edge is not None else None
        except (TypeError, ValueError):
            z = None
        if z:
            out.update(vob15_px=round(z, 10), vob15_pct=round(abs(px - z) / px * 100.0, 3))
    ob = _ok(ob_stop)
    if ob:
        out.update(ob_px=round(ob, 10), ob_pct=round(abs(px - ob) / px * 100.0, 3))
    # 14.12 (вимога): стоп — за OB 15m (→ 5m), а НЕ за зоною VOB 15m; зона VOB
    # лишилась лише запасним варіантом, коли OB не знайдено.
    if out['ob_px']:
        out.update(level=out['ob_px'], src='ob', label=(ob_label or 'OB') + ' + буфер')
    elif out['vob15_px']:
        out.update(level=out['vob15_px'], src='vob15', label='VOB 15m зона + буфер (OB не знайдено)')
    return out


def banner_block(side: str, banner: Optional[Dict]) -> str:
    """🧭 Ворота ШІ за банерами (вимога 07.12). '' → можна. ЧИСТА.
    Дослівно: «якщо "SMC Forecast" в LONG, то угоди [SHORT] точно не варті
    таких відкриттів (і навпаки), а якщо в рівновазі або не визначений —
    звертати увагу на банер "🧩 VSV-Готовність" і орієнтуватись на нього».
    • SMC Forecast (спільний напрямок обох Пружин) LONG / SHORT → вхід лише в
      його бік;
    • SMC Forecast ⚖ / немає даних → вирішує банер VSV-Готовність (LONG /
      SHORT → лише в його бік);
    • обидва без напрямку → не блокуємо (орієнтира немає — вирішують решта
      воріт ШІ). Захисні ворота: пам'ять їх не знімає."""
    b = banner or {}
    if (b.get('mode') or 'off') == 'off':
        return ''
    sd = str(side).upper()
    smc = b.get('smc')
    if smc in ('LONG', 'SHORT'):
        return '' if smc == sd else f'🧭 банер SMC Forecast {smc}, а вхід {sd}'
    rdy = b.get('rdy')
    if rdy in ('LONG', 'SHORT') and rdy != sd:
        why = '⚖ рівновага' if smc == 'FLAT' else 'без напрямку'
        return f'🧭 SMC Forecast {why} → банер VSV-Готовність {rdy}, а вхід {sd}'
    return ''


def _sl_banner_align(side, banner) -> str:
    try:
        return _sib('ai_selflearn').banner_align(side, banner)
    except Exception:
        return ''


def conflict_sides(el: Optional[Dict], es: Optional[Dict]) -> str:
    """⚖ Готові ОБИДВА напрямки — конфлікт, входу немає (07.12). ЧИСТА."""
    if el and es and entry_decide(el) and entry_decide(es):
        return '⚖ конфлікт: готові обидва напрямки (LONG і SHORT) — входу немає'
    return ''


def rdy_block(side: str, view: Optional[Dict], mode: str) -> str:
    """🧩 Фільтр ШІ за блоком «VSV-Готовність» (23.11). '' → можна. ЧИСТА.
    `view` = `ff.mm_gate_view(sym, book='rdy')` → {on, dir (банер), coin
    (вкладка монети LONG/SHORT/FLAT | None)}. Невідомо ≠ «за напрямком»:
    блок вимкнено / монети немає в таблиці → відмова з причиною."""
    if mode not in ('banner', 'coin', 'both'):
        return ''
    sd = str(side).upper()
    v = view or {}
    if not v.get('on'):
        return '🧩 VSV-Готовність вимкнено — фільтр ШІ не може перевірити напрямок'
    if mode in ('banner', 'both'):
        d = v.get('dir')
        if d not in ('LONG', 'SHORT'):
            return f'🧩 банер VSV-Готовність без напрямку (⚖), а вхід {sd}'
        if d != sd:
            return f'🧩 банер VSV-Готовність {d}, а вхід {sd}'
    if mode in ('coin', 'both'):
        c = v.get('coin')
        if c is None:
            return '🧩 монети немає в таблиці VSV-Готовність'
        if c != sd:
            return f"🧩 монета у вкладці {'⚖' if c == 'FLAT' else c} VSV-Готовність, а вхід {sd}"
    return ''


def rdy_align(side: str, rdy: Optional[Dict]) -> str:
    """Як угода стояла відносно банера «VSV-Готовність» на вході → 'with' /
    'against' / 'flat' (банер без напрямку) / 'off' (блок вимкнено) /
    'unknown' (знімка немає). ЧИСТА — для статистики угод."""
    r = rdy or {}
    if not r:
        return 'unknown'
    if not r.get('on'):
        return 'off'
    d = r.get('dir')
    if d not in ('LONG', 'SHORT'):
        return 'flat'
    return 'with' if d == str(side).upper() else 'against'


RDY_ALIGN_UA = {'with': '✅ за банером', 'against': '⛔ проти банера', 'flat': '⚖ банер без напрямку',
                'off': '🔌 блок вимкнено', 'unknown': '— без знімка'}


def rdy_trade_stats(trades: List[Dict]) -> Dict:
    """📊 Закриті угоди за положенням відносно банера «VSV-Готовність» на
    вході (`rdy_open`). ЧИСТА. → {groups: {align: {n, win, win_pct, avg,
    sum}}, n, ai: та сама розбивка лише для угод ШІ}."""
    def _grp(rows):
        g = {}
        for t in rows:
            a = rdy_align(t.get('side'), t.get('rdy_open'))
            try:
                pnl = float(t.get('pnl_pct'))
            except (TypeError, ValueError):
                continue
            x = g.setdefault(a, {'n': 0, 'win': 0, 'sum': 0.0})
            x['n'] += 1
            x['win'] += 1 if pnl > 0 else 0
            x['sum'] += pnl
        for x in g.values():
            x['win_pct'] = round(100.0 * x['win'] / x['n'], 1) if x['n'] else None
            x['avg'] = round(x['sum'] / x['n'], 3) if x['n'] else None
            x['sum'] = round(x['sum'], 3)
        return g
    rows = [t for t in (trades or []) if isinstance(t, dict)]
    ai = [t for t in rows if 'ai' == str(t.get('opened_by') or '').split(' ')[0]]
    return {'groups': _grp(rows), 'n': len(rows), 'ai': _grp(ai), 'ai_n': len(ai),
            'labels': RDY_ALIGN_UA}


def _bar_close(b):
    for k in ('p', 'c', 'close'):
        try:
            v = float((b or {}).get(k))
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return None


def _bar_hl(b):
    try:
        return float(b.get('h', b.get('high'))), float(b.get('l', b.get('low')))
    except (TypeError, ValueError, AttributeError):
        return None, None


def _bar_sec(b):
    try:
        t = int(float((b or {}).get('t')))
    except (TypeError, ValueError):
        return None
    return t // 1000 if t > 10 ** 12 else t


def _discharge_walk(seq, side: str, live_price, need: int, box_now, tf: str) -> Dict:
    """Спільна машина станів розряду (23.11). `seq` — закриті свічки вікна
    [(t, close, box_hi, box_lo)] за часом; `box_now` — (hi, lo) коробки зараз.
    → {state, edge, box_hi, box_lo, t, held, need, tf, note}."""
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    out = {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
           'held': 0, 'need': int(need), 'tf': tf, 'note': ''}
    cur = None
    for t, c, hi, lo in seq:
        if cur is None or cur['state'] == 'false':
            edge = hi if sd == 'LONG' else lo
            if sg * (c - edge) > 0:
                cur = {'state': 'pending', 'edge': edge, 'box_hi': hi, 'box_lo': lo,
                       't': t, 'held': 0}
            continue
        if sg * (c - cur['edge']) <= 0:
            cur['state'] = 'false'
            cur['false_t'] = t
        else:
            cur['held'] += 1
            if cur['held'] == int(need):
                # 💥 момент ПІДТВЕРДЖЕННЯ = закриття свічки, що добрала утримання (07.12)
                cur['conf_t'] = t + {'15m': 900, '5m': 300, '4h': 14400}.get(tf, 3600)
    try:
        lp = float(live_price) if live_price is not None else None
    except (TypeError, ValueError):
        lp = None
    if cur is None:
        if box_now:
            hi, lo = box_now
            edge = hi if sd == 'LONG' else lo
            if lp and sg * (lp - edge) > 0:
                out.update(state='live', edge=edge, box_hi=hi, box_lo=lo,
                           note='пробій коробки лише на живій (незакритій) свічці')
                return out
        out['note'] = 'закритого пробою коробки немає'
        return out
    out.update({k: cur.get(k) for k in ('state', 'edge', 'box_hi', 'box_lo', 't', 'held', 'conf_t')})
    if cur['state'] == 'false':
        out['note'] = f'свічка {tf} закрилась назад у коробці — хибний старт'
        out['false_t'] = cur.get('false_t')
    elif cur['held'] >= need:
        if lp is not None and sg * (lp - cur['edge']) <= 0:
            out['state'], out['note'] = 'pending', 'ціна зараз повернулась у коробку'
        else:
            out['state'], out['note'] = 'confirmed', f"пробій утримано {cur['held']} св. {tf}"
    else:
        out['note'] = f"пробій закрито, утримано {cur['held']}/{need} св. {tf}"
    return out


def _clean_bars(bars):
    return [b for b in (bars or []) if _bar_close(b) is not None and _bar_hl(b)[0] is not None
            and _bar_sec(b) is not None]


def _hl_box(bars):
    return max(_bar_hl(b)[0] for b in bars), min(_bar_hl(b)[1] for b in bars)


def discharge_state(closed: List[Dict], side: str, live_price=None, need: int = 1,
                    look: int = DISCHARGE_LOOK, box: int = DISCHARGE_BOX) -> Dict:
    """💥 Розряд Пружини справжній чи хибний старт (23.11). ЧИСТА.
    `closed` — ЗАКРИТІ 1h-свічки (живу відкинуто). Пробій = закриття свічки за
    межею коробки 24 попередніх свічок у бік `side`. Далі:
    • наступна закрита свічка закрилась НАЗАД у коробці → 'false' (хибний старт);
    • `need` закритих свічок після пробою втримали ціну за межею, і жива ціна
      теж за межею → 'confirmed';
    • пробій закрито, підтверджень ще замало (або жива ціна в коробці) → 'pending';
    • закритого пробою немає, лише жива свічка за межею → 'live'; нічого → 'none'.
    → {state, edge, box_lo, box_hi, t (пробій), held, need, tf, note}."""
    bars = _clean_bars(closed)
    n = len(bars)
    if n < box + 2:
        return {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
                'held': 0, 'need': int(need), 'tf': '1h', 'note': 'замало закритих свічок'}
    seq = []
    for k in range(max(box, n - look), n):
        hi, lo = _hl_box(bars[k - box:k])
        seq.append((_bar_sec(bars[k]), _bar_close(bars[k]), hi, lo))
    return _discharge_walk(seq, side, live_price, need, _hl_box(bars[n - box:n]), '1h')


def discharge_state_ltf(closed_1h: List[Dict], closed_ltf: List[Dict], side: str,
                        live_price=None, need: int = 2, look: int = DISCHARGE_LOOK_LTF,
                        box: int = DISCHARGE_BOX, ltf: str = '15m') -> Dict:
    """💥 Те саме підтвердження розряду на МОЛОДШОМУ TF (23.11). ЧИСТА.
    РІВЕНЬ — межа 24-год коробки 1h (як і Пружина): для кожної закритої
    свічки `ltf` коробка = 24 закриті 1h-свічки, що закінчились до її
    відкриття. ТАЙМІНГ — закриття `ltf`: пробій = закриття свічки за межею,
    `need` закритих свічок утримали → 'confirmed', назад у коробці → 'false'."""
    h = _clean_bars(closed_1h)
    lt = _clean_bars(closed_ltf)
    if len(h) < box or not lt:
        return {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
                'held': 0, 'need': int(need), 'tf': ltf, 'note': 'замало закритих свічок'}
    ends = [_bar_sec(b) + 3600 for b in h]
    seq = []
    for b in lt[-look:]:
        t = _bar_sec(b)
        j = 0
        while j < len(h) and ends[j] <= t:
            j += 1
        if j < box:
            continue
        hi, lo = _hl_box(h[j - box:j])
        seq.append((t, _bar_close(b), hi, lo))
    return _discharge_walk(seq, side, live_price, need, _hl_box(h[-box:]), ltf)


def dis_pick(both: Dict, tf: str) -> Dict:
    """Стан розряду ОБРАНОГО TF + `alts` (інші TF — для показу й тіні) + `vob15`
    (друге підтвердження — останній VOB 15m). ЧИСТА."""
    tf = tf if tf in DISCHARGE_TFS else '1h'
    out = dict((both or {}).get(tf) or (both or {}).get('1h') or {})
    if (both or {}).get('vob15') is not None:
        out['vob15'] = both['vob15']
    out['alts'] = [{k: ((both or {}).get(a) or {}).get(k) for k in ('state', 'tf', 'held', 'need', 't', 'note')}
                   for a in DIS_SHADOW_TFS if a != tf and (both or {}).get(a)]
    return out


def discharge_state_struct(closed_1h: List[Dict], closed_5m: List[Dict], side: str,
                           live_price=None, events=None, box: int = DISCHARGE_BOX,
                           look_sec: float = STRUCT_LOOK_SEC,
                           internal_size: int = STRUCT_INTERNAL_SIZE) -> Dict:
    """💥 Підтвердження розряду СТРУКТУРОЮ 5m (23.11). ЧИСТА.
    Напрямок і сигнал — внутрішня структура 5m (той самий `detect_smc_structure`,
    що в боті): після останньої зустрічної події — CHoCH у бік `side`, далі BOS
    у той самий бік, і свічка BOS ЗАКРИЛАСЬ ЗА МЕЖЕЮ 24-год коробки 1h (рівень
    Пружини). Без умови межі CHoCH усередині стиснутої коробки — шум.
    • CHoCH+BOS є, BOS за межею, зустрічної події після нього немає, жива ціна
      за межею → 'confirmed';
    • після BOS — зустрічна подія структури (CHoCH проти) → 'false';
    • CHoCH у бік є, BOS за межею ще немає / ціна в коробці → 'pending';
    • інакше → 'none'. `events` — готові внутрішні події (для тестів)."""
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    d = 'bull' if sd == 'LONG' else 'bear'
    out = {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
           'held': 0, 'need': 1, 'tf': '5m', 'note': ''}
    h = _clean_bars(closed_1h)
    m5 = _clean_bars(closed_5m)
    if len(h) < box or len(m5) < internal_size + 5:
        out['note'] = 'замало закритих свічок'
        return out
    if events is None:
        try:
            from detection.smc_structure import detect_smc_structure
        except Exception:
            try:
                detect_smc_structure = _sib('smc_structure').detect_smc_structure
            except Exception:
                out['note'] = 'немає детектора структури'
                return out
        an = detect_smc_structure(m5, internal_size=internal_size, swing_size=50)
        events = ((an or {}).get('internal') or {}).get('events') or []
    close_at = {_bar_sec(b): _bar_close(b) for b in m5}
    ends = [_bar_sec(b) + 3600 for b in h]

    def _box_at(t):
        j = 0
        while j < len(h) and ends[j] <= t:
            j += 1
        return _hl_box(h[j - box:j]) if j >= box else None

    t_end = _bar_sec(m5[-1]) or 0
    evs = []
    for e in events:
        t = _bar_sec({'t': e.get('to_t')})
        if t is None or t < t_end - look_sec:
            continue
        evs.append((t, str(e.get('tag') or ''), e.get('dir')))
    evs.sort()
    choch_t, bos, cand = None, None, None
    for t, tag, dr in evs:
        if dr != d:
            if bos:                       # структура розвернулась після сигналу
                out.update(state='false', t=bos['t'], edge=bos['edge'], box_hi=bos['hi'],
                           box_lo=bos['lo'], held=1,
                           note=f'після BOS — {tag} проти: структура 5m розвернулась (хибний старт)')
                out['false_t'] = t
                return out
            choch_t, cand = None, None
            continue
        if tag == 'CHoCH':
            choch_t = t
            continue
        if tag == 'BOS' and choch_t is not None:
            bx = _box_at(t)
            c = close_at.get(t)
            if bx and c is not None:
                edge = bx[0] if d == 'bull' else bx[1]
                cand = {'t': t, 'edge': edge, 'hi': bx[0], 'lo': bx[1], 'choch_t': choch_t}
                if sg * (c - edge) > 0 and not bos:
                    bos = cand
    if not bos:
        if choch_t is not None:
            bx = _box_at(t_end + 1)
            out.update(state='pending', t=choch_t,
                       note='CHoCH 5m у бік є, BOS за межею коробки 1h ще немає')
            if bx:
                out.update(edge=bx[0] if d == 'bull' else bx[1], box_hi=bx[0], box_lo=bx[1])
        else:
            out['note'] = 'CHoCH+BOS 5m у бік розряду немає'
        return out
    out.update(t=bos['t'], edge=bos['edge'], box_hi=bos['hi'], box_lo=bos['lo'], held=1,
               choch_t=bos['choch_t'])
    try:
        lp = float(live_price) if live_price is not None else None
    except (TypeError, ValueError):
        lp = None
    if lp is not None and sg * (lp - bos['edge']) <= 0:
        out.update(state='pending', note='CHoCH+BOS 5m є, але ціна зараз повернулась у коробку')
    else:
        out.update(state='confirmed', note='CHoCH+BOS 5m за межею коробки 1h')
    return out


def vob_detect(closed_5m: List[Dict], params: Optional[Dict] = None) -> Optional[Dict]:
    """Детектор Volumized OB (той самий, що бокс бота) над 5m-свічками; усі живі
    блоки без злиття. Немає детектора → None."""
    p = dict(VOB_DEFAULTS, **(params or {}))
    try:
        from detection.volumized_ob import detect_volumized_obs
    except Exception:
        try:
            detect_volumized_obs = _sib('volumized_ob').detect_volumized_obs
        except Exception:
            return None
    return detect_volumized_obs(_clean_bars(closed_5m), swing_length=int(p['swing_length']),
                                ob_end_method=str(p['ob_end_method']),
                                max_atr_mult=float(p['max_atr_mult']),
                                zone_count=str(p.get('zone_count') or 'High'),
                                combine_obs=bool(p.get('combine_obs', False)))


def vob15_check(obs: Optional[Dict], side: str) -> Dict:
    """📦 Друге підтвердження розряду (24.11). ЧИСТА.
    `obs` — результат детектора Volumized OB над 15m-свічками (з ЖИВОЮ, як на
    графіку). Береться РІВНО `latest_ob` — самий останній блок, що бот малює
    останнім; старіший блок у бік НЕ підставляється.
    → {ok, side, t, top, bottom, breaker, note}: ok лише коли останній VOB 15m
    у бік `side` і не зламаний (breaker)."""
    sd = str(side).upper()
    out = {'ok': False, 'side': None, 't': None, 'top': None, 'bottom': None,
           'breaker': False, 'note': ''}
    if obs is None:
        out['note'] = 'VOB 15m не порахувався (немає свічок 15m)'
        return out
    lo = (obs or {}).get('latest_ob')
    if not lo:
        out['note'] = 'останнього VOB 15m на графіку немає'
        return out
    vs = 'LONG' if lo.get('type') == 'Bull' else 'SHORT'
    try:
        out.update(top=float(lo.get('top')), bottom=float(lo.get('bottom')))
    except (TypeError, ValueError):
        pass
    out.update(side=vs, t=_bar_sec({'t': lo.get('formation_time') or lo.get('start_time')}),
               breaker=bool(lo.get('breaker')))
    if vs != sd:
        out['note'] = f'останній VOB 15m — {vs}, проти розряду {sd}'
    elif lo.get('breaker'):
        out['note'] = f'останній VOB 15m ({vs}) зламано — breaker'
    else:
        out.update(ok=True, note=f'останній VOB 15m — {vs}, у бік розряду')
    return out


def discharge_state_v15(st_1h: Optional[Dict], v1: Optional[Dict]) -> Dict:
    """📦 Підтвердження розряду САМИМ ОСТАННІМ VOB 15m (вимога 24.11). ЧИСТА.
    «Має бути звичайний старт розряду, а підтвердженням — саме існуючий на
    графіку VOB 15m в його сторону.» Старт — 1h-стан розряду (пробій коробки,
    і на живій свічці теж), без вимоги утримання закритими свічками:
    • старт є + останній VOB 15m у бік і не зламаний → 'confirmed';
    • старт є, VOB 15m немає / проти / breaker → 'pending' (чекаємо блок);
    • хибний старт 1h ('false') → 'false'; пробою немає → 'none'."""
    st, v1 = dict(st_1h or {}), v1 or {}
    out = {'state': 'none', 'tf': 'v15', 'edge': st.get('edge'), 'box_hi': st.get('box_hi'),
           'box_lo': st.get('box_lo'), 't': None, 'held': 0, 'need': 1, 'vob15': v1,
           'note': ''}
    s1 = st.get('state')
    if s1 == 'false':
        out.update(state='false', note=st.get('note') or 'хибний старт: свічка закрилась назад у коробці')
        return out
    if s1 not in DISCHARGE_STARTED:
        out['note'] = st.get('note') or 'пробою коробки 1h немає'
        return out
    if v1.get('ok'):
        ts = [t for t in (st.get('t'), v1.get('t')) if t]
        out.update(state='confirmed', held=1, t=max(ts) if ts else None,
                   note='старт розряду + ' + (v1.get('note') or 'останній VOB 15m у бік розряду'))
    else:
        out.update(state='pending', t=st.get('t'),
                   note='розряд стартував, чекаємо VOB 15m у бік: ' + (v1.get('note') or 'немає даних'))
    return out


def discharge_state_vob(closed_1h: List[Dict], closed_5m: List[Dict], side: str,
                        live_price=None, obs=None, box: int = DISCHARGE_BOX,
                        look_sec: float = STRUCT_LOOK_SEC, params: Optional[Dict] = None) -> Dict:
    """💥 Підтвердження розряду через 5m VOB (24.11, ЛИШЕ тінь). ЧИСТА.
    Той самий детектор Volumized OB, що й бокс у боті (`detect_volumized_obs`,
    параметри «📦 Volumized OB Trend»). VOB у бік `side` народжується на свічці,
    що ЗАКРИЛАСЬ за свінгом; підтвердження — ця свічка закрилась ще й ЗА МЕЖЕЮ
    24-год коробки 1h (рівень Пружини). Зона блоку — природний рівень стопа.
    • такий VOB є, не зламаний, жива ціна за межею → 'confirmed';
    • ціна пробила низ (LONG) / верх (SHORT) блоку — він став breaker → 'false';
    • VOB у бік є, але народився в коробці / ціна повернулась у коробку → 'pending';
    • інакше → 'none'. `obs` — готовий результат детектора (для тестів).
    → як інші стани + zone (рівень зламу), zone_top/zone_bot, vol_pct (частка
    переважної сторони обсягу блоку, %)."""
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    out = {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
           'held': 0, 'need': 1, 'tf': 'vob', 'note': ''}
    p = dict(VOB_DEFAULTS, **(params or {}))
    h = _clean_bars(closed_1h)
    m5 = _clean_bars(closed_5m)
    if len(h) < box or len(m5) < int(p['swing_length']) + 5:
        out['note'] = 'замало закритих свічок'
        return out
    if obs is None:
        obs = vob_detect(m5, p)
        if obs is None:
            out['note'] = 'немає детектора VOB'
            return out
    lst = (obs or {}).get('all_bullish' if sd == 'LONG' else 'all_bearish') or []
    close_at = {_bar_sec(b): _bar_close(b) for b in m5}
    ends = [_bar_sec(b) + 3600 for b in h]
    t_end = _bar_sec(m5[-1]) or 0

    def _box_at(t):
        j = 0
        while j < len(h) and ends[j] <= t:
            j += 1
        return _hl_box(h[j - box:j]) if j >= box else None

    cand, inside = [], None
    for ob in lst:
        ft = _bar_sec({'t': ob.get('formation_time') or ob.get('start_time')})
        if ft is None or ft < t_end - look_sec:
            continue
        bx = _box_at(ft)
        c = close_at.get(ft)
        if not bx or c is None:
            continue
        edge = bx[0] if sd == 'LONG' else bx[1]
        if sg * (c - edge) > 0:
            cand.append((ft, ob, bx, edge))
        elif inside is None or ft > inside[0]:
            inside = (ft, bx, edge)
    if not cand:
        if inside:
            out.update(state='pending', t=inside[0], edge=inside[2], box_hi=inside[1][0],
                       box_lo=inside[1][1], note='VOB 5m у бік є, але народився в коробці 1h')
        else:
            out['note'] = 'VOB 5m у бік розряду за межею коробки немає'
        return out
    cand.sort(key=lambda x: x[0])
    cur = None
    for ft, ob, bx, edge in cand:        # перший робочий; зламаний — беремо наступний
        bt = _bar_sec({'t': ob.get('break_time')}) if ob.get('breaker') else None
        if cur is None or (cur[4] is not None and cur[4] <= ft):
            cur = (ft, ob, bx, edge, bt)
    ft, ob, bx, edge, bt = cur
    zone = float(ob['bottom']) if sd == 'LONG' else float(ob['top'])
    vol = float(ob.get('ob_volume') or 0)
    dom = max(float(ob.get('ob_high_volume') or 0), float(ob.get('ob_low_volume') or 0))
    out.update(t=ft, edge=edge, box_hi=bx[0], box_lo=bx[1], held=1, zone=zone,
               zone_top=float(ob['top']), zone_bot=float(ob['bottom']),
               vol_pct=round(100.0 * dom / vol, 1) if vol > 0 else None)
    if bt is not None:
        out.update(state='false', note='ціна пробила зону VOB 5m — блок зламано (хибний старт)')
        out['false_t'] = bt
        return out
    try:
        lp = float(live_price) if live_price is not None else None
    except (TypeError, ValueError):
        lp = None
    if lp is not None and sg * (lp - edge) <= 0:
        out.update(state='pending', note='VOB 5m за межею є, але ціна зараз повернулась у коробку')
    else:
        out.update(state='confirmed', note='VOB 5m народився за межею коробки 1h')
    return out


def discharge_state_vob_last(closed_1h: List[Dict], closed_5m: List[Dict], side: str,
                             live_price=None, obs=None, box: int = DISCHARGE_BOX,
                             look_sec: float = STRUCT_LOOK_SEC, params: Optional[Dict] = None) -> Dict:
    """💥 Тінь «5m VOB останній» (24.11). ЧИСТА.
    Старт розряду — поточна серія закритих 5m-свічок ЗА МЕЖЕЮ 24-год коробки 1h
    (свічка назад у коробці серію обриває). У цей момент дивимось на ОСТАННІЙ VOB
    5m — САМИЙ ОСТАННІЙ блок, РІВНО той, що бот малює останнім (`latest_ob`
    детектора: параметри «📦 Volumized OB Trend» разом із Zone Count і Combine,
    свічки з ЖИВОЮ). Лише він: старіший блок у бік НЕ підставляється, якщо
    останній — проти. Він може народитись і ДО старту:
    • останній VOB у бік розряду, не зламаний, жива ціна за межею → 'confirmed'
      (`t` = пізніше з (старт серії, народження блоку): новий блок або нова
      серія — нова точка);
    • останній VOB у бік, але зламаний (breaker) → 'false';
    • останній VOB ПРОТИ розряду / VOB немає / ціна в коробці → 'pending';
    • серії за межею немає → 'none'.
    → як `discharge_state_vob` (+ `start_t`, `vob_t`, `vob_side`)."""
    sd = str(side).upper()
    sg = 1.0 if sd == 'LONG' else -1.0
    out = {'state': 'none', 'edge': None, 'box_hi': None, 'box_lo': None, 't': None,
           'held': 0, 'need': 1, 'tf': 'vobl', 'note': ''}
    p = dict(VOB_DEFAULTS, **(params or {}))
    h = _clean_bars(closed_1h)
    m5 = _clean_bars(closed_5m)
    if len(h) < box or len(m5) < int(p['swing_length']) + 5:
        out['note'] = 'замало закритих свічок'
        return out
    ends = [_bar_sec(b) + 3600 for b in h]
    t_end = _bar_sec(m5[-1]) or 0

    def _box_at(t):
        j = 0
        while j < len(h) and ends[j] <= t:
            j += 1
        return _hl_box(h[j - box:j]) if j >= box else None

    start, sbx, sedge = None, None, None      # поточна серія закриттів за межею
    for b in m5:
        t, c = _bar_sec(b), _bar_close(b)
        if t is None or c is None or t < t_end - look_sec:
            continue
        bx = _box_at(t)
        if not bx:
            continue
        edge = bx[0] if sd == 'LONG' else bx[1]
        if sg * (c - edge) > 0:
            if start is None:
                start, sbx, sedge = t, bx, edge
        else:
            start = None
    if start is None:
        out['note'] = 'розряду немає: закриття 5m у коробці 1h'
        return out
    out.update(edge=sedge, box_hi=sbx[0], box_lo=sbx[1], start_t=start)
    if obs is None:
        obs = vob_detect(m5, p)
        if obs is None:
            out['note'] = 'немає детектора VOB'
            return out
    last = None          # САМИЙ ОСТАННІЙ VOB = `latest_ob` детектора (той, що бот малює останнім)
    lo = (obs or {}).get('latest_ob')
    if lo:
        ft = _bar_sec({'t': lo.get('formation_time') or lo.get('start_time')})
        if ft is not None:
            last = (ft, 'LONG' if lo.get('type') == 'Bull' else 'SHORT', lo)
    else:
        for key, sd_ob in (('all_bullish', 'LONG'), ('all_bearish', 'SHORT')):
            for ob in (obs or {}).get(key) or []:
                ft = _bar_sec({'t': ob.get('formation_time') or ob.get('start_time')})
                if ft is not None and (last is None or ft > last[0]):
                    last = (ft, sd_ob, ob)
    if last is None:
        out.update(state='pending', note='розряд іде, VOB 5m на графіку немає')
        return out
    ft, vside, ob = last
    out.update(vob_t=ft, vob_side=vside)
    if vside != sd:
        out.update(state='pending', note=f'останній VOB 5m — {vside}, проти розряду {sd}')
        return out
    zone = float(ob['bottom']) if sd == 'LONG' else float(ob['top'])
    vol = float(ob.get('ob_volume') or 0)
    dom = max(float(ob.get('ob_high_volume') or 0), float(ob.get('ob_low_volume') or 0))
    out.update(t=max(ft, start), held=1, zone=zone, zone_top=float(ob['top']),
               zone_bot=float(ob['bottom']), vol_pct=round(100.0 * dom / vol, 1) if vol > 0 else None)
    if ob.get('breaker'):
        out.update(state='false', note='останній VOB 5m у бік розряду зламано')
        out['false_t'] = _bar_sec({'t': ob.get('break_time')})
        return out
    try:
        lp = float(live_price) if live_price is not None else None
    except (TypeError, ValueError):
        lp = None
    if lp is not None and sg * (lp - sedge) <= 0:
        out.update(state='pending', note='останній VOB 5m у бік є, але ціна зараз повернулась у коробку')
    else:
        out.update(state='confirmed', note='розряд іде, останній VOB 5m — у бік розряду'
                   + (' (народився до старту)' if ft < start else ''))
    return out


def discharge_start(d1: Dict) -> Optional[Dict]:
    """⚡ 09.12 Старт розряду = ЗАКРИТТЯ 1h-свічки за межею 24-год коробки (той самий
    пробій, що імпульс E2), у будь-який бік. ЧИСТА. `d1` — {LONG, SHORT} з
    `discharge_state`. Обидва боки → найсвіжіший. → {t (кінець свічки пробою),
    bar_t, side, edge, state} | None."""
    best = None
    for sd in ('LONG', 'SHORT'):
        x = (d1 or {}).get(sd) or {}
        if x.get('state') not in ('pending', 'confirmed', 'false') or not x.get('t'):
            continue
        try:
            bt = int(float(x['t']))
        except (TypeError, ValueError):
            continue
        if best is None or bt > best['bar_t']:
            best = {'bar_t': bt, 't': bt + 3600, 'side': sd, 'edge': x.get('edge'),
                    'state': x.get('state')}
    return best


def first_vob_after(obs: Optional[Dict], start_t: float, swing: int = 5) -> Optional[Dict]:
    """⚡ 09.12 ПЕРШИЙ VOB 5m, що став видимим ПІСЛЯ старту розряду, — будь-якого
    напрямку. Видимість = свічка формування + swing×5m (свінг мусить підтвердитись,
    як у детекторі). ЧИСТА. → {side, vis_t, ft, top, bottom, zone, vol_pct} | None."""
    best = None
    for key, sd in (('all_bullish', 'LONG'), ('all_bearish', 'SHORT'),
                    ('bullish_obs', 'LONG'), ('bearish_obs', 'SHORT')):
        for ob in (obs or {}).get(key) or []:
            ft = _bar_sec({'t': ob.get('formation_time') or ob.get('start_time')})
            if ft is None:
                continue
            vis = ft + int(swing) * 300
            if vis <= float(start_t):
                continue
            if best is None or vis < best['vis_t']:
                try:
                    top, bot = float(ob['top']), float(ob['bottom'])
                except (TypeError, ValueError, KeyError):
                    continue
                vol = float(ob.get('ob_volume') or 0)
                dom = max(float(ob.get('ob_high_volume') or 0), float(ob.get('ob_low_volume') or 0))
                best = {'side': sd, 'vis_t': vis, 'ft': ft, 'top': top, 'bottom': bot,
                        'zone': bot if sd == 'LONG' else top, 'breaker': bool(ob.get('breaker')),
                        'vol_pct': round(100.0 * dom / vol, 1) if vol > 0 else None}
    return best


def discharge_state_vobf(d1: Dict, obs: Optional[Dict], side: str, now: float,
                         swing: int = 5, any_dir: bool = False,
                         wait_sec: float = VOBF_WAIT_SEC) -> Dict:
    """⚡ 14.12 Підтвердження розряду «перший VOB 5m після старту» — БЕЗ чекання
    утримання пробою. ЧИСТА. Старт = закриття 1h-свічки за межею 24-год коробки
    (`d1` = {LONG, SHORT} з `discharge_state`); підтвердження = перший блок VOB 5m,
    що став видимим після закриття свічки пробою.
    • `any_dir=False` — старт мусить бути в бік `side`, і перший VOB теж у бік `side`;
    • `any_dir=True` (напрямок за VOB) — старт будь-якого боку, перший VOB у бік `side`.
    → {'state': confirmed | pending | false | none, 'tf': 'vobf', 'edge', 't'
       (свічка пробою), 'conf_t' (видимість VOB), 'pierce_side', 'vob', 'zone', 'note'}."""
    sd = str(side or '').upper()
    out = {'state': 'none', 'tf': 'vobf', 'edge': None, 't': None, 'held': 0, 'need': 0,
           'note': 'старту розряду немає'}
    best = None
    for p in (('LONG', 'SHORT') if any_dir else (sd,)):
        x = (d1 or {}).get(p) or {}
        if x.get('state') not in ('pending', 'confirmed', 'false') or not x.get('t'):
            continue
        try:
            bt = int(float(x['t']))
        except (TypeError, ValueError):
            continue
        if best is None or bt > best[0]:
            best = (bt, p, x)
    if best is None:
        return out
    bt, pside, x = best
    end = bt + 3600
    out.update(t=bt, edge=x.get('edge'), box_hi=x.get('box_hi'), box_lo=x.get('box_lo'),
               pierce_side=pside)
    fv = first_vob_after(obs, end, swing)
    if not fv:
        if now - end > float(wait_sec):
            out.update(state='false', note=f'перший VOB 5m не з’явився за {int(wait_sec // 3600)} год')
        else:
            out.update(state='pending', note='старт є — чекаємо перший VOB 5m')
        return out
    out['vob'] = {k: fv.get(k) for k in ('side', 'vis_t', 'top', 'bottom', 'zone', 'vol_pct')}
    if fv['side'] != sd:
        out.update(state='false', note=f"перший VOB 5m {fv['side']} проти {sd}")
        return out
    out.update(state='confirmed', conf_t=int(fv['vis_t']), zone=fv.get('zone'),
               vol_pct=fv.get('vol_pct'),
               note=(f"перший VOB 5m {sd} після старту"
                     + ('' if pside == sd else f' (пробій був {pside})')))
    return out


def last_vob_side(obs: Optional[Dict]) -> Optional[str]:
    """📦 14.12 Напрямок САМОГО ОСТАННЬОГО VOB 5m на графіку (`latest_ob`
    детектора, не breaker) → 'LONG' | 'SHORT' | None. ЧИСТА."""
    lo = (obs or {}).get('latest_ob') if obs else None
    if not lo or lo.get('breaker'):
        return None
    return 'LONG' if lo.get('type') == 'Bull' else 'SHORT'


def vob_dir_pick(el: Dict, es: Dict, best: Dict, vside: Optional[str]) -> Optional[Dict]:
    """📦 14.12 «Напрямок угоди = останній VOB 5m»: готова точка сценарію (будь-який
    бік) — лише ТРИГЕР; угода йде в бік останнього VOB 5m. ЧИСТА.
    → оцінка входу для боку `vside` із тригерним сценарієм (вето напрямку не діє —
    напрямок задає VOB) | None (VOB немає)."""
    if vside not in ('LONG', 'SHORT'):
        return None
    base = el if vside == 'LONG' else es
    out = dict(base or {})
    out.update(side=vside, scenario=(best or {}).get('scenario'), veto='',
               score=(best or {}).get('score'),
               scenario_text=(best or {}).get('scenario_text'),
               dir_src='vob5', dir_trigger=(best or {}).get('side'))
    return out


def vobf_stats(recs: List[Dict], waiting: int = 0, expired: int = 0) -> Dict:
    """⚡ 09.12 Зведення тіні «перший VOB 5m після старту»: загалом і окремо — VOB
    у бік пробою / проти пробою, + скільки стартів згасли без VOB. ЧИСТА."""
    rs = [r for r in recs or [] if r.get('tf') == 'vobf']

    def agg(xs):
        n = len(xs)
        if not n:
            return {'n': 0}
        def _avg(k):
            v = [float(r[k]) for r in xs if r.get(k) is not None]
            return round(sum(v) / len(v), 3) if v else None
        zr = [r for r in xs if r.get('zone') is not None]
        return {'n': n, 'done': sum(1 for r in xs if r.get('done')),
                'win_pct': round(100.0 * sum(1 for r in xs if (r.get('last') or 0) > 0) / n, 1),
                'avg_last': _avg('last'), 'avg_mfe': _avg('mfe'), 'avg_mae': _avg('mae'),
                'avg_wait_min': _avg('wait_min'), 'avg_risk': _avg('risk'),
                'zone_hit_pct': (round(100.0 * sum(1 for r in zr if r.get('zone_t')) / len(zr), 1)
                                 if zr else None)}
    return {'all': agg(rs), 'with': agg([r for r in rs if r.get('with_pierce')]),
            'against': agg([r for r in rs if r.get('with_pierce') is False]),
            'long': agg([r for r in rs if r.get('side') == 'LONG']),
            'short': agg([r for r in rs if r.get('side') == 'SHORT']),
            'waiting': int(waiting or 0), 'expired': int(expired or 0)}


def vdir_stats(recs: List[Dict]) -> Dict:
    """↩ / 📦 14.12 Зведення тіней «реверс на старті» і «напрямок за останнім VOB 5m
    проти сценарію» (ті самі точки). ЧИСТА."""
    def agg(xs):
        n = len(xs)
        if not n:
            return {'n': 0}
        def _avg(k):
            v = [float(r[k]) for r in xs if r.get(k) is not None]
            return round(sum(v) / len(v), 3) if v else None
        return {'n': n, 'done': sum(1 for r in xs if r.get('done')),
                'win_pct': round(100.0 * sum(1 for r in xs if (r.get('last') or 0) > 0) / n, 1),
                'avg_last': _avg('last'), 'avg_mfe': _avg('mfe'), 'avg_mae': _avg('mae')}
    rs = list(recs or [])
    rev = [r for r in rs if r.get('tf') == 'rev']
    vd = [r for r in rs if r.get('tf') == 'vdir']
    vs = [r for r in rs if r.get('tf') == 'vscn']
    return {'rev': agg(rev), 'rev_long': agg([r for r in rev if r.get('side') == 'LONG']),
            'rev_short': agg([r for r in rev if r.get('side') == 'SHORT']),
            'vdir': agg(vd), 'vscn': agg(vs),
            'agree': agg([r for r in vd if r.get('agree') is True]),
            'vdir_diff': agg([r for r in vd if r.get('agree') is False]),
            'vscn_diff': agg([r for r in vs if r.get('agree') is False]),
            # ⏳ 28.12: точка, відхилена контекстом — тінь трьох рішень з одного моменту
            'cwo': agg([r for r in rs if r.get('tf') == 'cwo']),
            'cwf': agg([r for r in rs if r.get('tf') == 'cwf']),
            'cwd': agg([r for r in rs if r.get('tf') == 'cwd']),
            'cwf_e1': agg([r for r in rs if r.get('tf') == 'cwf' and r.get('scen') == 'E1']),
            'cwf_e2': agg([r for r in rs if r.get('tf') == 'cwf' and r.get('scen') == 'E2']),
            # 🔁 29.12 (кейс ZEC): E1 ЗА старшим трендом (ворота 🧭 його відхилили) — вхід
            # одразу; окремо — коли ще й банер рішення сильно (≥ 70%) за угодою.
            # ⚠️ Вигідно на тіні → правило контексту для E1 треба виправити.
            'cwo_e1': agg([r for r in rs if r.get('tf') == 'cwo' and r.get('scen') == 'E1']),
            'cwo_e1_dec': agg([r for r in rs if r.get('tf') == 'cwo' and r.get('scen') == 'E1'
                               and r.get('dec_side') == r.get('side')
                               and float(r.get('dec_p') or 0) >= 70])}


def dis_shadow_stats(recs: List[Dict]) -> Dict:
    """📊 Тіньове порівняння підтвердження розряду 1H проти 15m (23.11). ЧИСТА.
    Кожен запис — точка, де розряд став «підтвердженим» на своєму TF, і що ціна
    робила далі (у % у бік входу). → {tf: {n, done, win_pct, avg_last, avg_mfe,
    avg_mae, false_pct, avg_lead_min}}."""
    out = {}
    for tf in DIS_SHADOW_TFS:
        rs = [r for r in recs or [] if r.get('tf') == tf]
        n = len(rs)
        if not n:
            out[tf] = {'n': 0}
            continue
        def _avg(k):
            v = [float(r[k]) for r in rs if r.get(k) is not None]
            return round(sum(v) / len(v), 3) if v else None
        lead = []
        if tf != '1h':          # на скільки хвилин раніше за 1h той самий пробій
            for r in recs or []:
                if r.get('tf') != '1h':
                    continue
                v = (r.get('lead') or {}).get(tf)
                if v is None and tf == '15m':
                    v = r.get('lead_min')            # старий формат
                if v is not None:
                    lead.append(float(v))
        out[tf] = {'n': n, 'done': sum(1 for r in rs if r.get('done')),
                   'win_pct': round(100.0 * sum(1 for r in rs if (r.get('last') or 0) > 0) / n, 1),
                   'avg_last': _avg('last'), 'avg_mfe': _avg('mfe'), 'avg_mae': _avg('mae'),
                   'false_pct': round(100.0 * sum(1 for r in rs if r.get('false_t')) / n, 1),
                   'avg_lead_min': round(sum(lead) / len(lead), 1) if lead else None}
        zr = [r for r in rs if r.get('zone') is not None]
        if zr:      # 5m VOB: стоп за зоною блоку — як далеко і як часто вибивало б
            out[tf]['zone_n'] = len(zr)
            out[tf]['zone_hit_pct'] = round(100.0 * sum(1 for r in zr if r.get('zone_t')) / len(zr), 1)
            rk = [float(r['risk']) for r in zr if r.get('risk') is not None]
            out[tf]['avg_risk'] = round(sum(rk) / len(rk), 3) if rk else None
            rr = [float(r['mfe']) / float(r['risk']) for r in zr
                  if r.get('risk') and float(r['risk']) > 0 and r.get('mfe') is not None]
            out[tf]['avg_mfe_r'] = round(sum(rr) / len(rr), 2) if rr else None
    return out


def dis_shadow_update(rec: Dict, price, closed_1h, now: float,
                      horizon: float = None) -> Dict:
    """Оновити тіньовий запис ціною і закритими 1h-свічками. ЧИСТА (мутує rec).
    Рух — % від ціни підтвердження в бік входу; хибний старт — закрита після
    підтвердження 1h-свічка назад за межею пробою (те саме правило, що вихід)."""
    horizon = DIS_SHADOW_HOURS * 3600 if horizon is None else horizon
    if rec.get('done'):
        return rec
    sg = 1.0 if rec.get('side') == 'LONG' else -1.0
    try:
        px0, px = float(rec['px']), float(price)
        if px0 > 0 and px > 0:
            mv = sg * (px / px0 - 1) * 100.0
            rec['last'] = round(mv, 3)
            rec['mfe'] = round(max(float(rec.get('mfe') or 0.0), mv), 3)
            rec['mae'] = round(min(float(rec.get('mae') or 0.0), mv), 3)
            # 5m VOB: ціна дійшла до зони блоку (там стояв би стоп) — один раз.
            if rec.get('zone') is not None and not rec.get('zone_t') \
                    and sg * (px - float(rec['zone'])) <= 0:
                rec['zone_t'] = int(now)
                rec['zone_last'] = rec.get('last')
    except (TypeError, ValueError, KeyError):
        pass
    if not rec.get('false_t'):
        fs = false_start_hit(rec.get('side'), rec.get('edge'), closed_1h or [], rec.get('t'))
        if fs:
            rec['false_t'] = fs['t']
            rec['false_last'] = rec.get('last')
    if now - float(rec.get('t') or now) >= horizon:
        rec['done'] = True
    return rec


def false_start_hit(side: str, edge, closed: List[Dict], opened_at) -> Optional[Dict]:
    """🪤 Хибний старт ПІСЛЯ входу (23.11): закрита 1h-свічка, що закінчилась
    після відкриття угоди, закрилась назад за межею пробою (у коробці) → вихід.
    ЧИСТА. → {t, close, edge} | None."""
    try:
        e = float(edge)
        oa = float(opened_at)
    except (TypeError, ValueError):
        return None
    sg = 1.0 if str(side).upper() == 'LONG' else -1.0
    for b in closed or []:
        t, c = _bar_sec(b), _bar_close(b)
        if t is None or c is None or t + 3600 <= oa:
            continue
        if sg * (c - e) <= 0:
            return {'t': t, 'close': c, 'edge': e}
    return None


def scen_allowed(r: Optional[Dict], allowed) -> bool:
    """Готовий сценарій входу — серед дозволених у налаштуваннях ШІ. ЧИСТА."""
    key = ((r or {}).get('scenario') or {}).get('key')
    return bool(key) and key in set(allowed or ())


def ai_limits_block(side: str, s: Dict, open_n: int, opens: List[float],
                    last: Optional[tuple], now: float) -> str:
    """Власні правила ШІ (не ворота бота). '' → можна. ЧИСТА."""
    sd = str(side).upper()
    if sd == 'LONG' and not s.get('allow_long', True):
        return 'LONG вимкнено в налаштуваннях ШІ'
    if sd == 'SHORT' and not s.get('allow_short', True):
        return 'SHORT вимкнено в налаштуваннях ШІ'
    if open_n >= int(s.get('max_open') or 5):
        return f"відкрито угод ШІ {open_n} — ліміт {s.get('max_open')}"
    recent = [t for t in (opens or []) if now - t < OPEN_WINDOW_SEC]
    if len(recent) >= int(s.get('max_per_30m') or 3):
        return f"за 30 хв уже {len(recent)} нових угод ШІ — ліміт {s.get('max_per_30m')}"
    if last and last[0] != sd:
        cd = float(s.get('flip_cooldown_min') or 0) * 60
        if cd > 0 and now - float(last[1] or 0) < cd:
            left = int((cd - (now - float(last[1]))) // 60) + 1
            return f'протилежний сигнал по монеті був {int((now - float(last[1])) // 60)} хв тому — перевертання не раніше ніж через {left} хв'
    return ''


# ── 🏆 ЕТАЛОН ВІДМІННИХ УГОД (вимога 22.11) ─────────────────────────────────
# «створити базу еталон відмінних угод і щоб бот самостійно її поповнював для
# удосконалення самого себе». Кожна угода ШІ несе ОЗНАКИ ВХОДУ (знімок у
# момент сигналу); закрилась відмінно → ознаки йдуть у базу. Новий вхід
# порівнюється з еталонами (k найближчих) — схожість і є «досвід бота».
def entry_features(side: str, er: Optional[Dict], rec: Optional[Dict],
                   brain: Optional[Dict]) -> Dict:
    """Ознаки входу 0..1 (одна шкала для відстані). ЧИСТА."""
    sd = str(side).upper()
    er, rec, brain = er or {}, rec or {}, brain or {}
    parts = er.get('parts') or {}

    def _n(v, k=100.0):
        try:
            return _c(float(v) / k)
        except (TypeError, ValueError):
            return None
    pot = rec.get('pot_long' if sd == 'LONG' else 'pot_short')
    try:
        pl = float(rec.get('prob_long'))
        prob = pl if sd == 'LONG' else 100.0 - pl
    except (TypeError, ValueError):
        prob = None
    try:
        flow = (float(er.get('flow_raw')) + 1.0) / 2.0
    except (TypeError, ValueError):
        flow = None
    rr = (brain.get('plan') or {}).get('net_rr')
    out = {'charge': _n(rec.get('charge')), 'pot': _n(pot), 'prob': _n(prob),
           'lean': _n(parts.get('lean'), 1.0), 'break': _n(parts.get('break'), 1.0),
           'impulse': _n(parts.get('impulse'), 1.0), 'flow': _c(flow) if flow is not None else None,
           'conf': _n(brain.get('confidence')), 'rr': _n(rr, 5.0)}
    return {k: round(v, 4) for k, v in out.items() if v is not None}


def feat_distance(a: Dict, b: Dict) -> Optional[float]:
    """Середньоквадратична відстань по СПІЛЬНИХ ознаках (≥4). ЧИСТА."""
    ks = [k for k in FEAT_KEYS if k in (a or {}) and k in (b or {})]
    if len(ks) < 4:
        return None
    return (sum((float(a[k]) - float(b[k])) ** 2 for k in ks) / len(ks)) ** 0.5


def etalon_similarity(feat: Dict, base: List[Dict], side: Optional[str] = None,
                      k: int = ETALON_K) -> Optional[float]:
    """Схожість 0..1 на k найближчих еталонів (того самого боку, якщо є). ЧИСТА."""
    rows = [e for e in (base or []) if isinstance(e, dict) and e.get('feat')]
    if side:
        same = [e for e in rows if e.get('side') == str(side).upper()]
        rows = same if len(same) >= max(3, k) else rows
    ds = sorted(d for d in (feat_distance(feat, e['feat']) for e in rows) if d is not None)
    if not ds:
        return None
    top = ds[:max(1, k)]
    return round(sum(1.0 - min(1.0, d) for d in top) / len(top), 3)


def trade_r(closed: Dict) -> Optional[float]:
    """Результат угоди в R (від ризику плану). ЧИСТА."""
    try:
        pnl = float(closed.get('pnl_pct'))
        risk = float(((closed.get('ai_plan') or {}).get('risk_pct')))
        return round(pnl / risk, 2) if risk > 0 else None
    except (TypeError, ValueError):
        return None


def etalon_excellent(closed: Dict, s: Dict) -> bool:
    """Угода ШІ — ВІДМІННА: ≥ `etalon_min_r` R, а без стопа плану — результат
    ≥ ETALON_FALLBACK_PNL %. ЧИСТА."""
    if not (closed or {}).get('ai_feat'):
        return False
    r = trade_r(closed)
    if r is not None:
        return r >= float(s.get('etalon_min_r') or 1.5)
    try:
        return float(closed.get('pnl_pct')) >= ETALON_FALLBACK_PNL
    except (TypeError, ValueError):
        return False


ETALON_ANTI_DB = 'ai_etalon_anti_v1'   # ❌ антибаза: збиткові угоди ШІ (контраст для навчання)
ETALON_ANTI_R = -0.5                   # «невдала» = результат ≤ −0.5R (без плану — ≤ −1%)
ETALON_ANTI_PNL = -1.0
ETALON_EVENTS_MAX = 25


def etalon_failed(closed: Dict) -> bool:
    """Угода ШІ — НЕВДАЛА (в антибазу): ≤ ETALON_ANTI_R, без плану — ≤ ETALON_ANTI_PNL %. ЧИСТА."""
    if not (closed or {}).get('ai_feat'):
        return False
    r = trade_r(closed)
    if r is not None:
        return r <= ETALON_ANTI_R
    try:
        return float(closed.get('pnl_pct')) <= ETALON_ANTI_PNL
    except (TypeError, ValueError):
        return False


def _fnum(v, nd=4):
    try:
        f = float(v)
        return round(f, nd) if f == f else None
    except (TypeError, ValueError):
        return None


def ai_entry_snapshot(side: str, er: Optional[Dict], rec: Optional[Dict], brain: Optional[Dict],
                      sim: Optional[float] = None, px=None, now: Optional[float] = None,
                      adir: Optional[Dict] = None, anti_sim: Optional[float] = None) -> Dict:
    """📸 Повний знімок МОМЕНТУ ВХОДУ ШІ для бази еталонів: сценарій з етапами,
    складові балу, Пружина, чек-лист мозку, план, напрямок аномалій, схожість.
    Компактно (без сирих барів). ЧИСТА."""
    er, rec, brain = er or {}, rec or {}, brain or {}
    sc = er.get('scenario') or {}
    sp = {k: rec.get(k) for k in ('charge', 'pot_long', 'pot_short', 'prob_long', 'state', 'phase',
                                   'lean', 'lean_pp', 'box_hi', 'box_lo', 'atr', 'move_long_pct',
                                   'move_short_pct', 'tgt_long', 'tgt_short', 'move24_pct')
          if rec.get(k) is not None}
    ctx = brain.get('context') or {}
    return {
        't': int(now or time.time()), 'side': str(side).upper(), 'px': _fnum(px, 8),
        'scenario': {'key': sc.get('key'), 'name': sc.get('name'), 'done': sc.get('done'),
                     'total': sc.get('total'), 'last_t': sc.get('last_t'),
                     'stages': [{'label': x.get('label'), 'done': bool(x.get('done')), 't': x.get('t')}
                                for x in (sc.get('stages') or [])][:8]},
        'score': er.get('score'), 'parts': dict(er.get('parts') or {}),
        'spring': sp,
        'brain': {'ok': brain.get('ok'), 'confidence': brain.get('confidence'),
                  'checks': [{'label': c.get('label'), 'ok': c.get('ok'), 'note': c.get('note')}
                             for c in (brain.get('checks') or [])][:12],
                  'plan': brain.get('plan'),
                  'strict_ready': (brain.get('strict') or {}).get('ready'),
                  'strict_vetoes': list((brain.get('strict') or {}).get('vetoes') or [])[:6],
                  'context': ctx.get('note') if isinstance(ctx, dict) else None},
        'adir': ({k: (adir or {}).get(k) for k in ('dir', 'state', 'long', 'short')} if adir else None),
        'sim': sim, 'anti_sim': anti_sim,
    }


def etalon_lessons(closed: Dict) -> List[str]:
    """🎓 Уроки угоди людською мовою (для самовдосконалення). ЧИСТА."""
    out: List[str] = []
    pnl, peak = _fnum(closed.get('pnl_pct'), 2), _fnum(closed.get('peak_pnl_pct'), 2)
    mae = _fnum(closed.get('mae_pnl_pct'), 2)
    risk = _fnum((closed.get('ai_plan') or {}).get('risk_pct'), 4)
    if pnl is not None and peak and peak > 0:
        cap = round(100 * pnl / peak)
        out.append(f'взято {cap}% піку ({pnl:+.2f}% з {peak:+.2f}%)')
        if cap < 50:
            out.append('вихід запізнився: віддано більше половини руху')
    if mae is not None and risk:
        out.append(f'найглибший відкат {mae:+.2f}% = {round(mae / risk, 2)}R від стопа плану')
    summ = closed.get('research_summary') or {}
    for k, v in (summ.get('first') or {}).items() if isinstance(summ.get('first'), dict) else []:
        if isinstance(v, dict) and v.get('pnl') is not None and pnl is not None:
            better = float(v['pnl']) > pnl
            out.append(f"на першій події «{k}» було б {float(v['pnl']):+.2f}%" + (' — краще' if better else ''))
    ex = closed.get('ai_exit') or {}
    if ex.get('verdict'):
        out.append(f"вердикт виходу: {ex.get('verdict_ua') or ex.get('verdict')}")
    ent = closed.get('ai_entry') or {}
    if ent.get('sim') is not None:
        out.append(f"схожість на еталони при вході {ent['sim']}")
    return out[:10]


def etalon_record(closed: Dict) -> Dict:
    """🏆 Запис бази еталонів / антибази: ключі для k-NN (feat, side, scen, r) +
    УСЕ корисне для самовдосконалення — момент входу, план, шлях угоди, вихід,
    події дослідження, уроки. ЧИСТА."""
    try:
        dur = int(float(closed.get('closed_at')) - float(closed.get('opened_at')))
    except (TypeError, ValueError):
        dur = None
    plan = closed.get('ai_plan') or {}
    risk = _fnum(plan.get('risk_pct'), 4)
    peak, mae = _fnum(closed.get('peak_pnl_pct'), 3), _fnum(closed.get('mae_pnl_pct'), 3)
    pnl = _fnum(closed.get('pnl_pct'), 3)
    ex = closed.get('ai_exit') or {}
    rs = closed.get('research') if isinstance(closed.get('research'), dict) else {}
    evs = rs.get('ev') if isinstance(rs, dict) else None
    if evs is None and isinstance(closed.get('research'), list):
        evs = closed.get('research')
    t0 = _fnum(closed.get('opened_at'), 0) or 0
    events = []
    for e in (evs or [])[-ETALON_EVENTS_MAX:]:
        if isinstance(e, dict):
            events.append({'dt': int((_fnum(e.get('t'), 0) or t0) - t0), 'k': e.get('k') or e.get('kind'),
                           'n': e.get('note') or e.get('label'), 'pnl': e.get('pnl')})
    return {'sym': closed.get('symbol'), 'side': str(closed.get('side') or '').upper(),
            't': int(float(closed.get('closed_at') or time.time())),
            'scen': closed.get('ai_scenario'), 'feat': dict(closed.get('ai_feat') or {}),
            'pnl': pnl, 'peak': peak, 'mae': mae,
            'r': trade_r(closed), 'peak_r': round(peak / risk, 2) if (peak is not None and risk) else None,
            'mae_r': round(mae / risk, 2) if (mae is not None and risk) else None,
            'capture': round(pnl / peak, 2) if (pnl is not None and peak and peak > 0) else None,
            'reason': closed.get('reason'), 'dur_sec': dur,
            'paper': bool(closed.get('is_paper', closed.get('paper'))),
            'entry_px': _fnum(closed.get('entry_price'), 8), 'exit_px': _fnum(closed.get('exit_price'), 8),
            'plan': ({k: plan.get(k) for k in ('stop', 'target', 'risk_pct', 'reward_pct', 'net_rr',
                                                'target_src')} if plan else None),
            'entry': closed.get('ai_entry'),
            'spring_open': closed.get('spring_open'),
            'exit': ({'verdict': ex.get('verdict'), 'verdict_ua': ex.get('verdict_ua'),
                      'groups': ex.get('groups'), 'r': ex.get('r'), 'peak_r': ex.get('peak_r'),
                      'charge': ex.get('charge'),
                      'checklist': [{'label': c.get('label'), 'v': c.get('v'), 'say': c.get('say')}
                                    for c in (ex.get('checklist') or [])][:10]} if ex else None),
            'partials': list(closed.get('partial_closes_done') or [])[:6],
            'events': events,
            'summary': closed.get('research_summary'),
            'lessons': etalon_lessons(closed)}


ETALON_MATURE_GOOD = 10   # мозок еталонів вирішує, коли є ≥10 відмінних
ETALON_MATURE_ANTI = 5    # … і ≥5 невдалих угод (є з чим порівнювати)
ETALON_TP_CAPTURE = 0.8   # ціль = 0.8 × типовий пік схожих еталонів (реалістичний вихід)


def etalon_brain(feat: Dict, good: List[Dict], anti: List[Dict], side: Optional[str] = None,
                 s: Optional[Dict] = None, k: int = ETALON_K, vgood: Optional[List[Dict]] = None,
                 vanti: Optional[List[Dict]] = None) -> Dict:
    """🏆🧠 ГОЛОВНИЙ МОЗОК ШІ — досвід самого ШІ (вимога 22.11: «база Еталон —
    основний мозок»). k найближчих угод з ОБОХ баз (відмінні + невдалі) того
    самого боку голосують зважено за близькістю:
      p_good — частка «відмінних» серед схожих входів;
      exp_r  — очікуваний результат у R; tp_r — типовий пік схожих відмінних.
    `mature` — бази зібрані: тоді вердикт `take`/`skip` є ОСТАТОЧНИМ рішенням
    на вхід; до того `learning` — рішення за правилами (вони й наповнюють базу).
    🎓 `vgood` / `vanti` (24.11) — ВІРТУАЛЬНИЙ досвід (тіньові входи, що дійшли
    до +1.5R / −1R): голос і внесок у зрілість — вага VIRTUAL_W (½ реальної угоди).
    ЧИСТА."""
    s = s or {}
    sd = str(side or '').upper()
    vw_ = 0.5

    def _pool(base, lab):
        rows = [e for e in (base or []) if isinstance(e, dict) and e.get('feat')]
        same = [e for e in rows if e.get('side') == sd] if sd else rows
        rows = same if len(same) >= 3 else rows
        return [(d, lab, e) for e in rows for d in [feat_distance(feat, e['feat'])] if d is not None]
    g_n = len([e for e in (good or []) if e.get('feat')])
    a_n = len([e for e in (anti or []) if e.get('feat')])
    vg_n = len([e for e in (vgood or []) if e.get('feat')])
    va_n = len([e for e in (vanti or []) if e.get('feat')])
    mature = (g_n + vw_ * vg_n >= ETALON_MATURE_GOOD and a_n + vw_ * va_n >= ETALON_MATURE_ANTI)
    out = {'n_good': g_n, 'n_anti': a_n, 'n_vgood': vg_n, 'n_vanti': va_n, 'mature': mature,
           'need_good': ETALON_MATURE_GOOD, 'need_anti': ETALON_MATURE_ANTI,
           'p_good': None, 'exp_r': None, 'tp_r': None,
           'nearest': [], 'verdict': 'learning', 'reason': ''}
    pool = sorted(_pool(good, 1) + _pool(anti, 0) + _pool(vgood, 1) + _pool(vanti, 0),
                  key=lambda x: x[0])[:max(1, k)]
    if not pool:
        out['reason'] = 'досвіду ще немає — вирішують правила'
        return out
    ws = [max(0.02, 1.0 - min(1.0, d)) * (vw_ if e.get('virtual') else 1.0) for d, _, e in pool]
    W = sum(ws)
    out['p_good'] = round(sum(w for w, (_, lab, _) in zip(ws, pool) if lab) / W, 3)
    rs = [(w, e.get('r')) for w, (_, _, e) in zip(ws, pool) if isinstance(e.get('r'), (int, float))]
    if rs:
        out['exp_r'] = round(sum(w * r for w, r in rs) / sum(w for w, _ in rs), 2)
    pk = sorted(e.get('peak_r') for _, lab, e in pool if lab and isinstance(e.get('peak_r'), (int, float)))
    if len(pk) >= 3:
        out['tp_r'] = round(ETALON_TP_CAPTURE * pk[len(pk) // 2], 2)
    out['nearest'] = [{'sym': e.get('sym'), 'side': e.get('side'), 'good': bool(lab), 'r': e.get('r'),
                       'd': round(d, 3), 'virtual': bool(e.get('virtual'))} for d, lab, e in pool]
    if not mature:
        out['reason'] = (f'мозок еталонів вчиться: відмінних {g_n}/{ETALON_MATURE_GOOD}, '
                         f'невдалих {a_n}/{ETALON_MATURE_ANTI}'
                         + (f' (+ віртуальних 🎓 {vg_n}/{va_n} з вагою ½)' if vg_n or va_n else '')
                         + ' — вирішують правила')
        return out
    p_min = float(s.get('etalon_min_p') or 0.6)
    sim_min = float(s.get('etalon_min_sim') or 0)
    near = 1.0 - pool[0][0]
    if near < sim_min:
        out['verdict'], out['reason'] = 'skip', f'немає схожого досвіду (найближчий {near:.2f} < {sim_min:.2f})'
    elif out['p_good'] < p_min:
        out['verdict'], out['reason'] = 'skip', (f"схожі входи частіше були невдалими "
                                                 f"(відмінних {round(out['p_good'] * 100)}% < {round(p_min * 100)}%)")
    elif out['exp_r'] is not None and out['exp_r'] <= 0:
        out['verdict'], out['reason'] = 'skip', f"очікуваний результат схожих угод {out['exp_r']}R"
    else:
        out['verdict'] = 'take'
        out['reason'] = (f"схожі входи: відмінних {round(out['p_good'] * 100)}%"
                         + (f" · очікувано {out['exp_r']}R" if out['exp_r'] is not None else ''))
    return out


def etalon_plan(plan: Optional[Dict], side: str, eb: Optional[Dict]) -> Optional[Dict]:
    """🎯 Ціль угоди з досвіду: зрілий мозок еталонів і типовий пік схожих
    відмінних (tp_r) → ціль = вхід ± tp_r × ризик плану. ЧИСТА."""
    if not plan or not eb or not eb.get('mature') or not eb.get('tp_r'):
        return plan
    try:
        stop, tgt = float(plan['stop']), float(plan['target'])
        risk = float(plan.get('risk_pct'))
    except (TypeError, ValueError, KeyError):
        return plan
    if risk <= 0:
        return plan
    sd = str(side).upper()
    ref = stop / (1 - risk / 100.0) if sd == 'LONG' else stop / (1 + risk / 100.0)
    rw = float(eb['tp_r']) * risk
    new_t = ref * (1 + rw / 100.0) if sd == 'LONG' else ref * (1 - rw / 100.0)
    out = dict(plan)
    out.update({'target': round(new_t, 10), 'reward_pct': round(rw, 3), 'target_src': 'etalon',
                'target_prev': tgt, 'net_rr': round(float(eb['tp_r']), 2)})
    return out


def etalon_quality(e: Dict, kind: str = 'good') -> float:
    """Якість запису бази. Еталон: результат у R (без плану — % / 1.5) + половина
    взятої частки піку. Антибаза: що глибший збиток, то цінніший урок. ЧИСТА."""
    r = (e or {}).get('r')
    pnl = (e or {}).get('pnl')
    if isinstance(r, (int, float)):
        base = float(r)
    elif isinstance(pnl, (int, float)):
        base = float(pnl) / ETALON_FALLBACK_PNL
    else:
        base = 0.0
    if kind == 'good':
        cap = (e or {}).get('capture')
        return round(base + 0.5 * (float(cap) if isinstance(cap, (int, float)) else 0.0), 4)
    return round(-base, 4)


def etalon_prune_plan(base: List[Dict], kind: str = 'good', keep: int = ETALON_KEEP,
                      dup: float = ETALON_DUP_DIST) -> List[tuple]:
    """🏷 Що позначити на видалення в базі: (index, причина). Спершу оцінка ВСІХ
    записів, потім (1) дубль кращого — майже той самий вхід того самого боку,
    лишається якісніший; (2) база понад `keep` — найслабші. Дата не важить. ЧИСТА."""
    rows = list(base or [])
    q = [etalon_quality(e, kind) for e in rows]
    order = sorted(range(len(rows)), key=lambda i: (-q[i], -float(rows[i].get('t') or 0)))
    kept, out = [], []
    for i in order:
        e = rows[i]
        twin = None
        for j in kept:
            if rows[j].get('side') != e.get('side'):
                continue
            d = feat_distance(e.get('feat') or {}, rows[j].get('feat') or {})
            if d is not None and d < dup:
                twin = j
                break
        if twin is not None:
            out.append((i, f"дубль кращого входу {rows[twin].get('sym') or ''} "
                           f"(якість {q[twin]} > {q[i]})"))
        else:
            kept.append(i)
    if len(kept) > keep:
        for i in kept[keep:]:
            out.append((i, f'найслабший у переповненій базі (якість {q[i]})'))
    return sorted(out)


def learning_info(row: Dict, kind: str) -> float:
    """Показовість результату для навчання: що сильніший рух (у будь-який бік) і
    що більший розрив пік ↔ підсумок, то більше вчить. ЧИСТА."""
    def _a(v):
        return abs(float(v)) if isinstance(v, (int, float)) else 0.0
    if kind == 'research':
        pnl, peak = row.get('pnl'), row.get('peak')
        give = max(0.0, float(peak) - float(pnl)) if isinstance(peak, (int, float)) and isinstance(pnl, (int, float)) else 0.0
        return round(_a(pnl) + 0.5 * give + 0.5 * _a(row.get('mae')), 4)
    return round(max(_a(row.get('best')), _a(row.get('worst'))) + _a(row.get('end')), 4)


def learning_prune_plan(rows: List[Dict], kind: str, keep: int, protected=()) -> List[int]:
    """id найменш показових записів понад `keep` (захищені — ніколи). ЧИСТА."""
    prot = set(protected or ())
    free = [r for r in (rows or []) if (r.get('sym'), int(float(r.get('t') or 0))) not in prot]
    room = max(0, int(keep) - (len(rows or []) - len(free)))
    if len(free) <= room:
        return []
    free.sort(key=lambda r: (-learning_info(r, kind), -float(r.get('t') or 0)))
    return [r['id'] for r in free[room:] if r.get('id') is not None]


def ai_readiness(s: Dict, spring_on: bool, tm_on: bool, test_mode: bool,
                 coins: int = 0, ready: int = 0, open_n: int = 0,
                 tick: Optional[Dict] = None, now: Optional[float] = None,
                 anom_on: bool = True) -> Dict:
    """🤖 ГОЛОВНИЙ ТУМБЛЕР ШІ (22.11): чи може ШІ ЗАРАЗ відкривати угоди і що
    саме заважає. ЧИСТА функція. → {state, blockers[], book_ua, text}.
    state: off (тумблер вимкнено) · blocked (є перешкода) · watching (працює,
    точок входу немає) · ready (є готова точка) · full (ліміт угод ШІ)."""
    s = s or {}
    bl = []
    if not spring_on:
        bl.append('🌀 Пружина вимкнена — немає заряджених монет')
    if not anom_on:
        bl.append('⚠ «Аномалії обсягу» вимкнено — сценаріям входу немає з чого скластись')
    book = str(s.get('book') or 'auto')
    if book == 'real' and not tm_on:
        bl.append('книга «реальна», а Trade Manager вимкнено')
    if book == 'paper' and not test_mode:
        bl.append('книга «paper», а Test Mode вимкнено')
    if book == 'auto' and not tm_on and not test_mode:
        bl.append('Trade Manager і Test Mode вимкнені — книги немає')
    if not (s.get('allow_long', True) or s.get('allow_short', True)):
        bl.append('обидва напрямки ШІ вимкнені')
    if not (s.get('scenarios') or []):
        bl.append('не обрано жодного сценарію')
    book_ua = {'real': '🏦 реальна', 'paper': '🧪 paper'}.get(
        book, '📒 авто (' + ('реальна/paper' if tm_on else ('paper' if test_mode else '—')) + ')')
    mx = int(s.get('max_open') or 0)
    if not s.get('enabled'):
        st = 'off'
    elif bl:
        st = 'blocked'
    elif mx and open_n >= mx:
        st = 'full'
    elif ready:
        st = 'ready'
    else:
        st = 'watching'
    tk = tick or {}
    last_at = float(tk.get('last_at') or 0)
    err = ''
    if tk.get('last_err') and float(tk.get('err_at') or 0) >= last_at - 60:
        err = str(tk.get('last_err'))
    if st in ('watching', 'ready') and not last_at:
        st = 'starting'
    txt = {'off': 'вимкнено — угод ШІ не буде',
           'starting': 'перший перебір ще йде (до кількох хвилин після запуску)',
           'blocked': 'не може відкривати: ' + '; '.join(bl),
           'full': f'ліміт угод ШІ ({open_n}/{mx})',
           'ready': f'готових точок входу: {ready}',
           'watching': f'перебирає {coins} заряджених — точки входу ще немає'}[st]
    cand = tk.get('cand')
    if st == 'watching' and cand is not None and int(cand) != int(coins or 0):
        txt += f' (кандидатів {int(cand)}, оцінено {int(coins or 0)})'
    if err:
        txt += ' · ⚠ ' + err
    age = (float(now) - last_at) if (now and last_at) else None
    return {'state': st, 'blockers': bl, 'book_ua': book_ua, 'text': txt, 'error': err,
            'last_at': last_at or None, 'age': None if age is None else int(age),
            'coins': int(coins or 0), 'ready': int(ready or 0), 'open_n': int(open_n or 0),
            'max_open': mx}


def ai_heartbeat_text(view: Dict, s: Dict, etalon: Dict, open_n: int = 0,
                      opens_30m: int = 0) -> tuple:
    """🤖 Рядок «огляду» ШІ для 🧾 Логу (вимога 22.11: «по логу не зрозуміло, чи
    взагалі відбувається перебір варіантів»): скільки монет перебрано, точки
    входу, що формується, хто відсіяв, стан мозку еталонів. → (текст, ключ
    змін — набір готових точок). ЧИСТА."""
    rows = list((view or {}).values())
    n_wl = sum(1 for r in rows if r.get('src') != 'scan')
    ready, forming, brain_no, et_no, blocked = [], [], 0, 0, []
    for r in rows:
        p = r.get('pick') or {}
        sc = p.get('scenario') or {}
        side = r.get('best') or p.get('side')
        arrow = '▲' if side == 'LONG' else '▼'
        name = str(r.get('symbol') or '').replace('USDT', '')
        if r.get('ready'):
            if r.get('block'):
                blocked.append(f"{name} {arrow} {sc.get('key') or ''} — {r.get('block')}")
            else:
                ready.append(f"{name} {arrow} {sc.get('key') or ''}".strip())
            continue
        if sc.get('ready') and not (r.get('brain') or {}).get('ok', True):
            brain_no += 1
        if sc.get('ready') and (r.get('mem') or {}).get('verdict') == 'skip':
            et_no += 1
        if sc.get('done') and not sc.get('broken') and not sc.get('stale'):
            forming.append((sc.get('done', 0) / max(1, sc.get('total') or 1),
                            f"{name} {arrow} {sc.get('key') or ''} {sc.get('done')}/{sc.get('total')}"))
    forming.sort(key=lambda x: -x[0])
    parts = [f"перебрано {len(rows)} монет (🌀 {n_wl} · 🔭 {len(rows) - n_wl})"]
    parts.append(('✅ точки входу: ' + ', '.join(ready[:6])) if ready else '✅ точок входу немає')
    if blocked:
        parts.append('⛔ не відкрито: ' + '; '.join(blocked[:4])
                     + (f' (+{len(blocked) - 4})' if len(blocked) > 4 else ''))
    if forming:
        parts.append('⏳ формується: ' + ', '.join(t for _, t in forming[:5])
                     + (f' (+{len(forming) - 5})' if len(forming) > 5 else ''))
    if brain_no:
        parts.append(f'🧠 мозок графіка відсіяв {brain_no}')
    if et_no:
        parts.append(f'🧠 ШІ відсіяв {et_no}')
    et = etalon or {}
    parts.append(f"🏆 база еталонів (накопичує): {et.get('n', 0)} відмінних · {et.get('anti_n', 0)} невдалих")
    scen = ', '.join((s or {}).get('scenarios') or ['E2'])
    if (s or {}).get('enabled'):
        parts.append(f'угоди ШІ: відкрито {open_n} (за 30 хв {opens_30m}) · сценарії {scen}')
    else:
        parts.append('⏸ ШІ ВИМКНЕНО — лише нагляд, угоди не відкриває')
    return '🤖 ШІ · огляд: ' + ' · '.join(parts), tuple(sorted(ready))


def ai_rank(view: Dict, sim: Optional[float]) -> float:
    """Ранг рекомендації ШІ. Зрілий мозок еталонів — ГОЛОВНА складова
    (ймовірність «відмінна» серед схожих входів), до того — готовність
    сценарію, прогрес, впевненість правил і схожість. ЧИСТА."""
    best = (view or {}).get('pick') or {}
    sc = best.get('scenario') or {}
    prog = (sc.get('done') or 0) / max(1, sc.get('total') or 1)
    conf = float(((view or {}).get('brain') or {}).get('confidence') or 0) / 100.0
    ready = 1.0 if view.get('ready') else 0.0
    mv = (view or {}).get('mem') or {}
    if mv.get('verdict') in ('take', 'skip') and mv.get('p_win') is not None:
        return round(100 * (0.5 * float(mv['p_win']) + 0.3 * ready + 0.1 * prog + 0.1 * conf), 1)
    return round(100 * (0.45 * ready + 0.2 * prog + 0.2 * conf + 0.15 * (sim if sim is not None else 0.5)), 1)


TICK_SEC = 30               # такт рушія
LIVE_TTL = 60               # 1h-бари монети в заряді — не частіше раз на хвилину
WORKERS = 4
MAX_COINS = 40              # стеля монет, які ведемо одночасно
ANOM_LOOK_SEC = 2 * 3600    # аномалії, що враховуються «зараз»
SAMPLE_SEC = 300            # зріз епізоду
SAMPLES_MAX = 288
EVENTS_MAX = 60
EPISODE_IDLE_SEC = 1800     # не заряджена й без розряду 30 хв → епізод закрито
EPISODE_AFTER_SEC = 24 * 3600   # стежимо після розряду / сигналу
EPISODE_MAX_SEC = 72 * 3600
SIGNAL_RETRY_SEC = 1800     # ворота відхилили → не частіше раз на 30 хв
SIGNAL_TRIES = 3            # спроб сигналу в один бік на епізод
CAL_REFRESH_SEC = 3600
CAL_MIN_N = 30
CAL_DAYS = 30
DB_STATE = 'ai_engine_state_v1'
THESIS_DB = 'ai_thesis_v1'          # 🧠 27.12: журнал тез (тінь «одразу» проти «після підтвердження»)
DB_PRO_LEARNING = 'ai_professional_learning_v1'
PRO_BAR_LIMIT = 300
PRO_CACHE_TTL = {'5m': 150, '15m': 240, '1h': 900, '4h': 1800}
PRO_ANALYSIS_TTL = 45
LEARN_REFRESH_SEC = 900
LEARN_ROWS = 5000            # найновіших рядків на джерело (епізоди / дослідження)
PRO_TFS = ('15m', '1h', '4h')
PRO_OPEN_CAP = 60            # стеля монет відкритих угод для префетчу барів

W_ENTRY = {'lean': 0.25, 'break': 0.30, 'impulse': 0.25, 'flow': 0.20}
W_EXIT = {'against': 0.25, 'choch': 0.10, 'flow': 0.20, 'climax': 0.20,
          'target': 0.125, 'fade': 0.125}
FLOW_W = {'side': 1.0, 'absorb': 0.8}      # аномалії з напрямком
FLOW_VETO = -0.6
EXIT_MIN_PARTS = 2          # вихід — щонайменше два НЕЗАЛЕЖНІ свідчення
HOLD_PENALTY = 15           # продовження в бік угоди знижує бал виходу
COMBO_EXIT_SCORE = 90       # підтверджений 🔥→🧽 проти угоди
COMBO_WAIT_SCORE = 60       # 🔥→🧽 є, підтвердження ще немає
COMBO_ENTRY_SCORE = 85      # підтверджений 🔥→🧽 у бік розряду
# 🤖 Вихід під контролем ⚠ аномалій обсягу (вимога 17.11): без свідчення
# аномалій бот НЕ виходить; коли «кажуть закривати» ВСІ групи — максимум.
ANOM_GATE = 0.3             # мін. сила «аномалії кажуть закривати»
ALL_EXIT_SCORE = 95         # аномалії + ціна + прибуток — усі за вихід
SCENARIO_EXIT_SCORE = 92    # 🧩 сценарій виходу завершено (комплекс реакцій)
EXIT_LOOK_MAX = 24 * 3600   # аномалії від входу (сценарії виходу), не давніші за добу
HOLD_BLOCK = 0.6            # продовження за угодою ≥ цього — тримаємо
ANOM_PARTS = ('flow', 'climax')
PRICE_PARTS = ('against', 'choch')
PROFIT_PARTS = ('target', 'fade')
EXIT_VERDICT_UA = {'scenario': '🧩 сценарій виходу завершено',
                   'all': '✅ усі показники за вихід', 'combo': '🔥→🧽 підтверджений розворот',
                   'close': '⚠ аномалії + підтвердження — вихід',
                   'hold': '⚡ продовження за угодою — тримаємо',
                   'watch': '👁 аномалії є, підтвердження ще немає',
                   'wait': '⏳ ціна / прибуток кажуть «вийти», аномалії — ні',
                   'none': '— сигналів виходу немає'}
EXIT_CHECK_UA = {'flow': '📖 аномалії проти угоди', 'climax': '🔥 виснаження / кульмінація за угодою',
                 'against': '↩ ціна проти (коробка / вистріл)', 'choch': '🔀 CHoCH проти угоди',
                 'target': '🎯 ціль Пружини пройдена', 'fade': '📉 віддача від піку',
                 'hold': '⚡ продовження за угодою'}
PART_UA = {'lean': 'натяг', 'break': 'пробій коробки', 'impulse': 'імпульс',
           'flow': 'потік обсягу', 'against': 'розворот ціни', 'climax': 'кульмінація',
           'target': 'ціль Пружини', 'fade': 'віддача від піку', 'choch': 'CHoCH проти'}


def _c(x, lo=0.0, hi=1.0):
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return lo


def _opp(side):
    return 'SHORT' if str(side).upper() == 'LONG' else 'LONG'


# ───────────────────────── ЧИСТІ ФУНКЦІЇ ─────────────────────────
def box_pos(vw: Optional[Dict], side: str) -> Optional[float]:
    """Де ціна живого бару в 24-год коробці В БІК угоди: 0 = середина,
    1 = межа коробки, >1 — за межею. None — коробки немає."""
    vw = vw or {}
    try:
        hi, lo, px = float(vw['box_hi']), float(vw['box_lo']), float(vw['price'])
    except (KeyError, TypeError, ValueError):
        return None
    half = (hi - lo) / 2.0
    if half <= 0:
        return None
    v = (px - (hi + lo) / 2.0) / half
    return max(-3.0, min(3.0, v if str(side).upper() == 'LONG' else -v))


def flow_score(anoms: List[Dict], side: str, now: float, mult: Optional[Dict] = None,
               look: float = ANOM_LOOK_SEC):
    """Потік обсягу В БІК `side` за останні `look` секунд: −1…+1 + нотатки.
    ⚡ перекіс — бік тиску, 🧽 поглинання — бік розвороту; 🔥/📈 без напрямку
    не рахуються. Свіжіші за годину важать удвічі більше."""
    sd = str(side).upper()
    tot, notes = 0.0, []
    for a in anoms or []:
        k, h = a.get('kind'), a.get('hint')
        if k not in FLOW_W or h not in ('up', 'dn'):
            continue
        try:
            age = now - float(a.get('ts') or 0)
        except (TypeError, ValueError):
            continue
        if age < 0 or age > look:
            continue
        m = mult or {}
        w = FLOW_W[k] * float(m.get(f"{k}|{a.get('tf')}", m.get(k, 1.0))) * (1.0 if age <= 3600 else 0.5)
        sgn = 1.0 if (h == 'up') == (sd == 'LONG') else -1.0
        tot += sgn * w
        notes.append(f"{'+' if sgn > 0 else '−'}{k}{(' ' + str(a.get('tf'))) if a.get('tf') else ''}")
    return max(-1.0, min(1.0, tot)), notes


# ───── 📖 ЧИТАННЯ АНОМАЛІЙ (правила користувача 17.11) ─────
# • 🧽 Поглинання — НАЙСИЛЬНІШИЙ сигнал розвороту (бік — `hint`); найсильніше
#   на РІВНІ (межа діапазону, OB, High/Low, POC).
# • 🔥 Кульмінація — виснаження ЛИШЕ після ТРИВАЛОГО руху: розворот ПРОТИ
#   свічки кульмінації; посеред спокою / на пробої — навпаки СТАРТ руху в бік свічки.
# • ⚡ Перекіс і 📈 Сплеск — ПРОДОВЖЕННЯ в бік агресії; виняток — ⚡ ПРОТИ
#   тренду прямо на рівні: перша ознака зміни ініціативи (треба підтвердити).
# • 🔥 після довгого руху + 🧽 на наступних 1–3 свічках — найсильніший сценарій.
# • Підтвердження — наступна свічка закрилась у новий бік (`o1`) або CHoCH.
# • Одна позначка без рівня й контексту — лише «придивитись», не причина діяти.
TF_SEC = {'15m': 900, '1h': 3600, '4h': 14400}
TREND_PCT = {'15m': 0.8, '1h': 1.5, '4h': 3.0}   # «тривалий рух» за 8 свічок до
COMBO_BARS = 3              # 🧽 на 1–3 свічках після 🔥
LEVEL_TOL_PCT = 0.35        # «на рівні» — не далі (або 0.5·ATR)
CONF_O1_PCT = 0.05          # наступна свічка «закрилась у новий бік»
READ_BASE = {'absorb': 1.0, 'climax_rev': 0.8, 'climax_start': 0.5,
             'side': 0.6, 'side_shift': 0.5, 'spike': 0.4, 'combo': 1.0}
READ_ROLE_UA = {'reversal': 'розворот', 'continuation': 'продовження',
                'start': 'старт руху', 'shift': 'зміна ініціативи', 'combo': '🔥→🧽 розворот'}
KIND_ICON = {'absorb': '🧽', 'climax': '🔥', 'side': '⚡', 'spike': '📈'}


def _f(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def near_level(price, levels, tol_pct: float = LEVEL_TOL_PCT) -> Optional[str]:
    """Назва рівня, біля якого стоїть ціна (у межах tol_pct %), або None.
    `levels` = [(назва, ціна), …]."""
    px = _f(price)
    if not px or px <= 0:
        return None
    best, bd = None, None
    for nm, lv in levels or []:
        lv = _f(lv)
        if not lv or lv <= 0:
            continue
        d = abs(px / lv - 1) * 100
        if d <= tol_pct and (bd is None or d < bd):
            best, bd = nm, d
    return best


def last_choch(events) -> Optional[Dict]:
    """Останній CHoCH зі структури сканера → {'dir': 'up'|'dn', 't': сек}."""
    best = None
    for e in events or []:
        if str(e.get('tag') or '').upper() != 'CHOCH':
            continue
        t = _f(e.get('to_t') or e.get('t'))
        if t is None:
            continue
        t = t / 1000.0 if t > 1e12 else t
        d = str(e.get('dir') or '').lower()
        d = 'up' if d in ('bull', 'up', 'long') else ('dn' if d in ('bear', 'dn', 'short') else None)
        if d and (best is None or t > best['t']):
            best = {'dir': d, 't': t}
    return best


def classify_anomaly(a: Dict, levels=None, tol_pct: float = LEVEL_TOL_PCT) -> Optional[Dict]:
    """Одна аномалія → {dir, role, base, level, why} за правилами вище.
    `dir` — куди вона вказує ('up'/'dn'); None — напрямку немає."""
    k, tf = a.get('kind'), a.get('tf')
    pre = _f(a.get('pre_chg'))
    bd = a.get('bar_dir') if a.get('bar_dir') in ('up', 'dn') else None
    h = a.get('hint') if a.get('hint') in ('up', 'dn') else None
    thr = TREND_PCT.get(tf, 1.5)
    trend = None if pre is None or abs(pre) < thr else ('up' if pre > 0 else 'dn')
    lvl = near_level(a.get('price'), levels, tol_pct)
    if k == 'absorb' and h:
        return {'dir': h, 'role': 'reversal', 'base': READ_BASE['absorb'], 'level': lvl,
                'why': '🧽 поглинання' + (f' на рівні {lvl}' if lvl else ' (без рівня)')}
    if k == 'climax' and bd:
        if trend == bd:                       # після тривалого руху в бік свічки
            d = 'dn' if bd == 'up' else 'up'
            return {'dir': d, 'role': 'reversal', 'base': READ_BASE['climax_rev'], 'level': lvl,
                    'why': f'🔥 кульмінація після руху {pre:+.1f}% — виснаження', 'climax_of': bd}
        return {'dir': bd, 'role': 'start', 'base': READ_BASE['climax_start'], 'level': lvl,
                'why': '🔥 кульмінація без тривалого руху — старт / пробій'}
    if k == 'side' and h:
        if trend and trend != h and lvl:
            return {'dir': h, 'role': 'shift', 'base': READ_BASE['side_shift'], 'level': lvl,
                    'why': f'⚡ перекіс ПРОТИ тренду на рівні {lvl} — зміна ініціативи'}
        return {'dir': h, 'role': 'continuation', 'base': READ_BASE['side'], 'level': lvl,
                'why': '⚡ перекіс — продовження в бік агресії'}
    if k == 'spike' and bd:
        return {'dir': bd, 'role': 'continuation', 'base': READ_BASE['spike'], 'level': lvl,
                'why': '📈 сплеск — продовження'}
    return None


def combo_bar_end(x: Dict) -> Optional[float]:
    """28.12 ЧИСТА: момент закриття свічки аномалії (bar_t + TF; без bar_t — її ts)."""
    bt = x.get('bar_t')
    if bt is not None:
        return float(bt) + TF_SEC.get(x.get('tf'), 3600)
    return None                      # немає часу свічки — правило не застосовуємо


def combo_after(x_end: Optional[float], y: Dict) -> bool:
    """28.12 ЧИСТА: 🧽 мусить ПОЧАТИСЬ після закриття 🔥. Свічка старшого TF, що
    накриває саму кульмінацію (1h-🧽 поверх 15m-🔥), — та сама подія, а не
    наступна реакція: такі пари розвертались лише в 17% випадків."""
    if x_end is None:
        return True
    bt = y.get('bar_t')
    if bt is None:
        return True
    return float(bt) >= x_end - 1


def read_anomalies(anoms: List[Dict], now: float, levels=None, choch: Optional[Dict] = None,
                   cal: Optional[Dict] = None, look: float = ANOM_LOOK_SEC,
                   tol_pct: float = LEVEL_TOL_PCT) -> Dict:
    """📖 Прочитати потік аномалій як людина. → {'up': {...}, 'dn': {...}, 'items': […]}.
    На кожен бік: `rev` — сила розвороту В цей бік (0..1), `cont` — продовження
    в цей бік, `start` — старт руху, `combo` — сценарій 🔥→🧽, `exhaust` —
    🔥-виснаження руху, що йшов У цей бік (для виходу), `notes`.
    Сила = база × рівень (без рівня ×0.6 для 🧽/⚡-зсуву) × підтвердження
    (наступна свічка в новий бік або CHoCH ×1.0, ще невідомо ×0.6, проти ×0.2)
    × калібровка з досліджень (`cal[kind|tf]` → `cal[kind]`)."""
    m = cal or {}
    items = []
    rows = []
    for a in anoms or []:
        t = _f(a.get('ts'))
        if t is None or now - t < 0 or now - t > look:
            continue
        rows.append((t, a))
    rows.sort(key=lambda x: x[0])
    for t, a in rows:
        c = classify_anomaly(a, levels, tol_pct)
        if not c:
            continue
        o1 = _f(a.get('o1'))
        conf = None
        if o1 is not None and abs(o1) >= CONF_O1_PCT:
            conf = (o1 > 0) == (c['dir'] == 'up')
        if not conf and choch and choch.get('dir') == c['dir'] and float(choch.get('t') or 0) >= t - 1:
            conf = True
        k, tf = a.get('kind'), a.get('tf')
        w = c['base'] * float(m.get(f'{k}|{tf}', m.get(k, 1.0)))
        if c['role'] in ('reversal', 'shift') and not c.get('level') and k != 'climax':
            w *= 0.6                          # без рівня — лише «придивитись»
        w *= 1.0 if conf else (0.2 if conf is False else 0.6)
        if now - t > 3600:
            w *= 0.7
        if now - t > 4 * 3600:
            w *= 0.7                          # вихід дивиться від входу — старі слабшають
        items.append(dict(c, t=t, kind=k, tf=tf, w=round(min(1.0, w), 3), conf=conf,
                          bar_t=_f(a.get('bar_t')),
                          price=_f(a.get('price')), o1=o1, o4=_f(a.get('o4'))))
    # сценарій 🔥 (після руху) → 🧽 у бік розвороту на 1–3 свічках
    for i, x in enumerate(items):
        if x['kind'] != 'climax' or x['role'] != 'reversal':
            continue
        span = COMBO_BARS * TF_SEC.get(x['tf'], 3600)
        x_end = combo_bar_end(x)
        for y in items[i + 1:]:
            if (y['kind'] == 'absorb' and y['dir'] == x['dir']
                    and 0 < y['t'] - x['t'] <= span and combo_after(x_end, y)):
                # 28.12: підтвердження — ЛИШЕ свічкою після САМОГО 🧽 (або CHoCH);
                # від 🔥 його більше не успадковуємо (ціна йшла далі в бік угоди в 71%).
                items.append({'dir': x['dir'], 'role': 'combo', 'kind': 'combo', 'tf': x['tf'],
                              't': y['t'], 'level': y.get('level') or x.get('level'),
                              'conf': y['conf'],
                              'w': round(min(1.0, READ_BASE['combo'] * (1.0 if y['conf'] else 0.8)), 3),
                              'why': '🔥→🧽 кульмінація + поглинання — найсильніший розворот'})
                break
    out = {}
    for d in ('up', 'dn'):
        side = {'rev': 0.0, 'cont': 0.0, 'start': 0.0, 'combo': 0.0, 'exhaust': 0.0,
                'combo_conf': False, 'notes': []}
        for x in items:
            if x['role'] == 'reversal' and x['kind'] == 'climax' and x.get('climax_of') == d:
                side['exhaust'] = max(side['exhaust'], x['w'])
            if x['dir'] != d:
                continue
            if x['role'] == 'combo' and x.get('conf'):
                side['combo_conf'] = True
            key = {'reversal': 'rev', 'shift': 'rev', 'combo': 'combo',
                   'continuation': 'cont', 'start': 'start'}[x['role']]
            side[key] = min(1.0, side[key] + x['w'] if key in ('cont',) else max(side[key], x['w']))
            side['notes'].append(x['why'] + ('' if x['conf'] is None else (' ✓' if x['conf'] else ' ✗')))
        side['rev'] = max(side['rev'], side['combo'])
        out[d] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in side.items()}
    out['items'] = items
    return out


# 🧭 НАПРЯМОК ЗА ⚠ АНОМАЛІЯМИ (вимога 18.11) — для воріт «Через Пружину».
# Дослівно: «напрямок руху, який пропонує таблиця пружин, часто не встигає
# оновитись і суперечить… на напрямок потрібно орієнтуватись саме по показниках
# аномалії, а саме в яку сторону відбувались певні рухи ціни».
# Пружина рахується по ЗАКРИТИХ 1h-барах (раз на годину), тож її бік відстає;
# аномалії пишуться на кожному закритті 15m/1h. Читання — ТЕ САМЕ
# `read_anomalies`, що й вхід ШІ (рівні, підтвердження, вік, калібровка).
DIR_LOOK_SEC = 6 * 3600        # рухи за останні 6 год (старші важать менше)
DIR_MIN = 0.3                  # сила бокового свідчення (= ANOM_GATE виходу)
DIR_MARGIN = 0.15              # перевага над протилежним боком
DIR_TTL = 120                  # кеш рушія вважається свіжим


def anomaly_direction(anoms: List[Dict], now: float, levels=None,
                      choch: Optional[Dict] = None, cal: Optional[Dict] = None,
                      look: float = DIR_LOOK_SEC) -> Dict:
    """→ {'dir': LONG|SHORT|None, 'state': dir|mixed|weak|none, 'up', 'dn',
    'margin', 'n', 'notes'}. Сила боку = max(розворот, 🔥→🧽, 0.8·старт) +
    0.5·продовження (як `entry_score`). Напрямок — лише коли переможець ≥
    DIR_MIN і випереджає інший бік на DIR_MARGIN; обидва сильні й близькі →
    `mixed` (суперечливі рухи), слабкі → `weak`, аномалій немає → `none`."""
    rd = read_anomalies(anoms, now, levels, choch, _cal_part(cal, 'entry'), look=look)
    sc = {}
    for d in ('up', 'dn'):
        x = rd[d]
        sc[d] = round(_c(max(x['rev'], x['combo'], 0.8 * x['start']) + 0.5 * x['cont']), 3)
    n = len(rd['items'])
    win = 'up' if sc['up'] >= sc['dn'] else 'dn'
    lose = 'dn' if win == 'up' else 'up'
    margin = round(sc[win] - sc[lose], 3)
    if not n:
        state, dr = 'none', None
    elif sc[win] >= DIR_MIN and margin >= DIR_MARGIN:
        state, dr = 'dir', ('LONG' if win == 'up' else 'SHORT')
    elif sc[win] >= DIR_MIN:
        state, dr = 'mixed', None
    else:
        state, dr = 'weak', None
    notes = [('▲ ' + t) for t in rd['up']['notes'][:3]] + [('▼ ' + t) for t in rd['dn']['notes'][:3]]
    last = max((x['t'] for x in rd['items']), default=None)
    return {'dir': dr, 'state': state, 'up': sc['up'], 'dn': sc['dn'], 'margin': margin,
            'n': n, 'notes': notes, 'last_t': last}


ADIR_UA = {'dir': 'напрямок', 'mixed': 'суперечливі рухи', 'weak': 'слабкі рухи',
           'none': 'аномалій немає'}


def levels_of(vw: Optional[Dict], extra=None) -> List:
    """Рівні для «на рівні»: межі 24-год коробки живого бару + додаткові
    (OB, High/Low, POC — їх дає той, хто має доступ до сканера)."""
    vw = vw or {}
    lv = [('межа коробки', vw.get('box_hi')), ('межа коробки', vw.get('box_lo'))]
    return lv + list(extra or [])


def scanner_context(sc, symbol: str):
    """(рівні, останній CHoCH) монети з ПАМʼЯТІ сканера — без мережі:
    межі живих OB (internal + swing) і CHoCH внутрішньої структури головного TF.
    Монети немає в скані → ([], None) — тоді працює лише коробка Пружини."""
    lv, ch = [], None
    if sc is None:
        return lv, ch
    S = str(symbol or '').upper()
    try:
        z = (getattr(sc, '_ob_zones', {}) or {}).get(S) or {}
        tf = str(z.get('tf') or '').upper()
        for fam in ('internal', 'swing'):
            for ob in (z.get(fam) or [])[:4]:
                for k in ('bar_high', 'bar_low'):
                    if ob.get(k):
                        lv.append((f'OB {tf}', ob.get(k)))
    except Exception:
        pass
    try:
        an = ((getattr(sc, '_cache', {}) or {}).get(S) or {}).get('analysis') or {}
        ch = last_choch((an.get('internal') or {}).get('events'))
    except Exception:
        ch = None
    return lv, ch


def _tol_of(vw) -> float:
    vw = vw or {}
    atr, px = _f(vw.get('atr')), _f(vw.get('price'))
    if atr and px and px > 0:
        return max(LEVEL_TOL_PCT, 0.5 * atr / px * 100)
    return LEVEL_TOL_PCT


def _fired_side(rec, vw):
    f = (vw or {}).get('fired') or (rec or {}).get('fired')
    return f.get('side') if isinstance(f, dict) else None


def _sib(name: str):
    """Сусідній модуль detection/<name>.py: пакетний імпорт, а якщо він
    недоступний (ізольовані тести без pybit) — напряму з файлу."""
    import sys
    full = f'detection.{name}'
    m = sys.modules.get(full)
    if m is None:
        try:
            import importlib
            m = importlib.import_module(full)
        except Exception:
            import importlib.util, os
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{name}.py')
            sp = importlib.util.spec_from_file_location(full, p)
            m = importlib.util.module_from_spec(sp)
            sys.modules[full] = m
            sp.loader.exec_module(m)
    return m


def _scen():
    return _sib('anomaly_scenarios')


def entry_score(side: str, rec: Optional[Dict], vw: Optional[Dict], anoms: List[Dict],
                now: float, mult: Optional[Dict] = None, levels=None,
                choch: Optional[Dict] = None, charged: Optional[bool] = None,
                dis: Optional[Dict] = None, charged_since: Optional[float] = None) -> Dict:
    """Бал «розряд почався в бік `side`» 0…100.
    `dis` — {'LONG': discharge_state, 'SHORT': …} за ЗАКРИТИМИ 1h-свічками
    (сценарій E2 бере імпульс / підтвердження звідти); `charged_since` —
    відколи монета заряджена (епізод), для етапу «стиснення ДО імпульсу».
    • натяг — частка натягу Пружини в цей бік (prob_long);
    • пробій — ціна живого бару біля / за межею коробки в цей бік;
    • імпульс — діапазон і обсяг живого бару відносно порогів вистрілу
      (лише коли ціна йде саме в цей бік);
    • потік — ⚠ аномалії обсягу в цей бік.
    `started` — розряд справді почався (не лише «накручено»); `veto` — ціна
    пробиває коробку В ІНШИЙ бік або сильний зустрічний потік."""
    sd = str(side).upper()
    rec, vw = rec or {}, vw or {}
    try:
        pl = float(rec.get('prob_long'))
    except (TypeError, ValueError):
        pl = 50.0
    p = pl / 100.0 if sd == 'LONG' else 1.0 - pl / 100.0
    fs = _fired_side(rec, vw)
    lean = 1.0 if fs == sd else _c((p - 0.5) * 2)
    pos = box_pos(vw, sd)
    if vw.get('beyond') == sd or fs == sd:
        brk = 1.0
    else:
        brk = _c(pos) * 0.6 if pos is not None else 0.0
    rx, vx = vw.get('range_x'), vw.get('vol_x')
    rn, vn = vw.get('range_need') or 1.8, vw.get('vol_need') or 1.8
    rpart = _c(float(rx) / float(rn)) if rx is not None else 0.0
    vpart = _c(float(vx) / float(vn)) if vx is not None else 0.0
    toward = (pos is not None and pos > 0) or vw.get('beyond') == sd or fs == sd
    imp = (0.5 * rpart + 0.5 * vpart) if toward else 0.0
    # 📖 Потік — як людина читає аномалії: розворот / старт / продовження В бік
    # угоди мінус те саме ПРОТИ неї (рівні, тренд до, підтвердження, 🔥→🧽).
    d = 'up' if sd == 'LONG' else 'dn'
    rd = read_anomalies(anoms, now, levels_of(vw, levels), choch,
                        _cal_part(mult, 'entry'), tol_pct=_tol_of(vw))
    me, ot = rd[d], rd['dn' if d == 'up' else 'up']
    pro = _c(max(me['rev'], 0.8 * me['start']) + 0.5 * me['cont'])
    con = _c(max(ot['rev'], 0.7 * ot['cont'], 0.7 * ot['start']))
    fl = max(-1.0, min(1.0, pro - con))
    notes = list(me['notes']) + [f'проти: {n}' for n in ot['notes']]
    parts = {'lean': round(lean, 3), 'break': round(brk, 3), 'impulse': round(imp, 3),
             'flow': round(max(0.0, fl), 3)}
    score = round(100.0 * sum(W_ENTRY[k] * parts[k] for k in W_ENTRY), 1)
    veto = ''
    if vw.get('beyond') == _opp(sd) or fs == _opp(sd):
        veto = 'ціна пробиває коробку в ПРОТИЛЕЖНИЙ бік'
    elif ot['combo'] >= 0.8:
        veto = '🔥→🧽 зустрічний сценарій розвороту'
    elif fl <= FLOW_VETO:
        veto = 'сильний зустрічний сигнал обсягу (розворот / тиск проти)'
    started = bool(vw.get('beyond') == sd or fs == sd
                   or (pos is not None and pos > 0.5 and (rpart >= 0.8 or vpart >= 0.8)))
    if me['combo_conf'] and started and not veto:
        # 🔥→🧽 розворот У бік угоди, підтверджений, і розряд почався
        score = max(score, COMBO_ENTRY_SCORE)
    # 🧩 КОМПЛЕКС РЕАКЦІЙ (17.11): весь процес до точки входу — сценарії за
    # аномаліями до 12 год (не одна позначка). Рішення про вхід — ЛИШЕ за
    # готовим сценарієм (`entry_decide`), бал — довідка.
    sm = _scen()
    if charged is None:
        charged = (rec.get('state') == 'charged')
    rs = read_anomalies(anoms, now, levels_of(vw, levels), choch, _cal_part(mult, 'entry'),
                        look=sm.SCEN_LOOK_SEC, tol_pct=_tol_of(vw))
    ctx = {'price': _f(vw.get('price')), 'beyond': vw.get('beyond'), 'fired': fs,
           'charged': bool(charged), 'bar_t': _f(vw.get('t')),
           'box_hi': _f(vw.get('box_hi')), 'box_lo': _f(vw.get('box_lo')),
           'dis': dis if isinstance(dis, dict) else None, 'charged_since': _f(charged_since)}
    scens = sm.match_entry(rs['items'], sd, ctx, choch, now)
    top = sm.best(scens)
    ready = bool(top and top.get('ready') and not veto)
    return {'side': sd, 'score': score, 'parts': parts, 'flow_raw': round(fl, 3),
            'flow_notes': notes, 'started': started, 'veto': veto,
            'combo': me['combo'],
            'ready': ready, 'pos': None if pos is None else round(pos, 2),
            'scenario': sm.view(top), 'scenario_text': sm.stages_text(top),
            'scenarios': [sm.view(x) for x in scens]}


def entry_decide(r: Dict) -> bool:
    """🤖 Вхід — лише коли КОМПЛЕКС реакцій склався в готовий сценарій
    (свіжа точка входу, без зламу) і немає вето. Порогу балу немає."""
    sc = (r or {}).get('scenario') or {}
    return bool(r and not r.get('veto') and sc.get('ready') and not sc.get('broken'))


def exit_score(side: str, vw: Optional[Dict], anoms: List[Dict], now: float,
               exh: Optional[Dict] = None, pnl: Optional[float] = None,
               peak: Optional[float] = None, mult: Optional[Dict] = None,
               levels=None, choch: Optional[Dict] = None,
               opened_at: Optional[float] = None, look: Optional[float] = None) -> Dict:
    """Бал «почались зворотні процеси» для угоди в бік `side` 0…100 — ПІД
    КОНТРОЛЕМ ⚠ АНОМАЛІЙ ОБСЯГУ (вимога 17.11). Три групи свідчень:
    • 📖 аномалії (`flow` — 🧽/⚡-зсув/🔥→🧽 і тиск ПРОТИ угоди; `climax` —
      🔥 виснаження руху за угодою або сплеск живого бару за угодою);
    • ціна (`against` — коробка пробита / пружина вистрілила проти, або ціна йде
      до протилежної межі; `choch` — CHoCH проти угоди ПІСЛЯ входу);
    • прибуток (`target` — ≥70% шляху до цілі Пружини; `fade` — віддача піку).
    `hold` — ⚡/📈 продовження ЗА угодою (свіжі 2 год) — тримаємо.
    Рішення (`verdict`): вихід лише коли аномалії кажуть «закривати»
    (≥ ANOM_GATE) І є підтвердження з ціни або прибутку, а продовження не
    тримає; ВСІ три групи за вихід → `all` (бал ≥ ALL_EXIT_SCORE);
    підтверджений 🔥→🧽 проти угоди → `combo` (вихід). Без аномалій ціна й
    прибуток лише `wait` — для них є інші правила виходу (SL, трейли).
    ⚠️ ЛИШЕ НОВЕ ПІСЛЯ ВХОДУ (`opened_at`): аномалії до входу і сплеск свічки,
    на якій угоду відкрито, — це те, ЧОМУ увійшли, а не причина виходити
    (інакше щойно відкрита угода тут же «мала б закриватись»). Вихід можливий
    не раніше, ніж зʼявиться нова аномалія — закриття наступної 15m/1h свічки."""
    sd = str(side).upper()
    op = _opp(sd)
    vw = vw or {}
    fs = _fired_side(None, vw)
    if vw.get('beyond') == op or fs == op:
        against = 1.0
    else:
        po = box_pos(vw, op)
        against = _c(po) * 0.6 if po is not None and po > 0 else 0.0
    xm = _cal_part(mult, 'exit')
    d = 'up' if sd == 'LONG' else 'dn'
    od = 'dn' if d == 'up' else 'up'
    lk = max(ANOM_LOOK_SEC, float(look or ANOM_LOOK_SEC))
    oa = _f(opened_at)
    after = [a for a in (anoms or []) if oa is None or (_f(a.get('ts')) or 0) >= oa]
    rd = read_anomalies(after, now, levels_of(vw, levels), choch, xm, look=lk,
                        tol_pct=_tol_of(vw))
    me, ot = rd[d], rd[od]
    sm = _scen()
    _px0, _atr0 = _f(vw.get('price')), _f(vw.get('atr'))
    xs = sm.match_exit(rd['items'], sd, {'price': _px0, 'beyond': vw.get('beyond'),
                                         'box_hi': _f(vw.get('box_hi')),
                                         'box_lo': _f(vw.get('box_lo')),
                                         # 07.12: ATR(1h) у % ціни — пороги X3 / X4 від волатильності
                                         'atr_pct': (_atr0 / _px0 * 100) if (_px0 and _atr0) else None},
                       choch, now, opened_at=oa)
    xdone = [x for x in xs if x.get('complete')]
    xtop = max(xdone, key=lambda x: x['total']) if xdone else sm.best(xs)
    # продовження за угодою — СВІЖЕ (2 год, зокрема й до входу): воно тримає
    rr = read_anomalies(anoms, now, levels_of(vw, levels), choch, xm,
                        look=ANOM_LOOK_SEC, tol_pct=_tol_of(vw))
    mr = rr[d]
    fl = _c(max(ot['rev'], ot['combo']) + 0.5 * ot['cont'] + 0.5 * ot['start'])
    notes = [f'проти: {n}' for n in ot['notes']]
    # сплеск живого бару за угодою — лише на свічці, що ВІДКРИЛАСЬ після входу
    bt = _f(vw.get('t'))
    live_cl = vw.get('climax') == sd and (oa is None or (bt is not None and bt >= oa))
    climax = max(1.0 if live_cl else 0.0, me['exhaust'])
    if me['exhaust']:
        notes.append('🔥 виснаження руху за угодою')
    if live_cl:
        notes.append('💥 сплеск живого бару за угодою')
    hold = _c(mr['cont'] + 0.5 * mr['start'])
    if hold:
        notes.append('за угодою: ' + ', '.join(mr['notes'][:2]))
    ch = 0.0
    if choch and choch.get('dir') == od:
        t = _f(choch.get('t')) or 0.0
        if (opened_at is None and now - t <= lk) or (opened_at is not None and t >= float(opened_at)):
            ch = 1.0
            notes.append('🔀 CHoCH проти угоди')
    target = 0.0
    try:
        if exh and exh.get('pct') is not None:
            target = _c((float(exh['pct']) - 70.0) / 30.0)
    except (TypeError, ValueError):
        target = 0.0
    fade = 0.0
    try:
        if peak is not None and pnl is not None and float(peak) >= 0.6:
            share = (float(peak) - float(pnl)) / float(peak)
            fade = _c((share - 0.3) / 0.4)
    except (TypeError, ValueError, ZeroDivisionError):
        fade = 0.0
    parts = {'against': round(against, 3), 'choch': ch, 'flow': round(max(0.0, fl), 3),
             'climax': round(climax, 3), 'target': round(target, 3), 'fade': round(fade, 3)}
    score = round(max(0.0, 100.0 * sum(W_EXIT[k] * parts[k] for k in W_EXIT)
                      - HOLD_PENALTY * hold), 1)
    strong = [k for k, v in parts.items() if v > 0.3]
    anom = max(parts[k] for k in ANOM_PARTS)
    anom_ok = anom >= ANOM_GATE
    price_ok = any(parts[k] > 0.3 for k in PRICE_PARTS)
    profit_ok = any(parts[k] > 0.3 for k in PROFIT_PARTS)
    combo = ot['combo'] >= 0.8
    held = hold >= HOLD_BLOCK
    if xdone:
        # 🧩 Сценарій виходу завершено — КОМПЛЕКС реакцій проти угоди склався.
        verdict, ready = 'scenario', True
        score = max(score, SCENARIO_EXIT_SCORE)
    elif ot['combo_conf']:
        # 🔥→🧽 проти угоди, ПІДТВЕРДЖЕНИЙ свічкою / CHoCH — найсильніший
        # сценарій розвороту: виходимо, продовження вже не тримає.
        verdict, ready = 'combo', True
        score = max(score, COMBO_EXIT_SCORE)
    elif anom_ok and price_ok and profit_ok and hold < ANOM_GATE:
        verdict, ready = 'all', True
        score = max(score, ALL_EXIT_SCORE)
    elif held:
        verdict, ready = 'hold', False
    elif anom_ok and (price_ok or profit_ok):
        verdict, ready = 'close', True
    elif anom_ok:
        verdict, ready = 'watch', False
        if combo:
            score = max(score, COMBO_WAIT_SCORE)   # сценарій є, чекаємо підтвердження
    elif price_ok or profit_ok:
        verdict, ready = 'wait', False
    else:
        verdict, ready = 'none', False
    checklist = [{'k': k, 'label': EXIT_CHECK_UA[k], 'v': parts[k],
                  'say': 'close' if parts[k] > 0.3 else ''} for k in
                 ('flow', 'climax', 'against', 'choch', 'target', 'fade')]
    checklist.append({'k': 'hold', 'label': EXIT_CHECK_UA['hold'], 'v': round(hold, 3),
                      'say': 'hold' if hold >= ANOM_GATE else ''})
    return {'side': sd, 'score': score, 'parts': parts, 'flow_notes': notes,
            'strong': strong, 'hold': round(hold, 3), 'combo': combo,
            'combo_conf': ot['combo_conf'], 'ready': ready, 'verdict': verdict,
            'verdict_ua': EXIT_VERDICT_UA[verdict], 'anom': round(anom, 3),
            'groups': {'anom': anom_ok, 'price': price_ok, 'profit': profit_ok},
            'checklist': checklist, 'scenario': sm.view(xtop),
            'scenario_text': sm.stages_text(xtop),
            'scenarios': [sm.view(x) for x in xs]}


AI_EXIT_MODES = ('confirmed', 'all')
AI_EXIT_MODE_UA = {'confirmed': 'аномалії + підтвердження',
                   'all': 'лише коли всі показники за вихід'}


def exit_decide(r: Dict, mode: str = 'confirmed') -> bool:
    """🤖 Рішення «закривати» — за ВЕРДИКТОМ аномалій, а не за порогом балу
    (вимога 17.11: «не просто з порогом бал ≥ 70»). Бал — лише довідка.
    • 'confirmed' (деф.): аномалії кажуть закривати + підтвердження ціною або
      прибутком (`close`), усі групи разом (`all`) або підтверджений 🔥→🧽;
    • 'all': лише коли ВСІ групи за вихід (`all`) або підтверджений 🔥→🧽."""
    v = (r or {}).get('verdict')
    if not (r or {}).get('ready'):
        return False
    if mode == 'all':
        return v in ('scenario', 'all', 'combo')
    return v in ('scenario', 'all', 'combo', 'close')


def exit_checklist_text(r: Dict) -> str:
    """«✓ аномалії · ✓ ціна · ✗ прибуток» — для рядка 🧾 Логу."""
    g = (r or {}).get('groups') or {}
    return ' · '.join(f"{'✓' if g.get(k) else '✗'} {nm}" for k, nm in
                      (('anom', 'аномалії'), ('price', 'ціна'), ('profit', 'прибуток')))


def parts_text(parts: Dict) -> str:
    return ' · '.join(f"{PART_UA.get(k, k)} {int(round(float(v) * 100))}%"
                      for k, v in (parts or {}).items() if float(v or 0) > 0)


def _cal_part(cal, part):
    """Частина калібровки ('entry'/'exit'); плаский словник (стара форма) — як є."""
    if not isinstance(cal, dict):
        return {}
    if 'entry' in cal or 'exit' in cal:
        return cal.get(part) or {}
    return cal


ANOM_CAL_HIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'storage', 'anom_calib_hist.json')   # 📥 30.12: рік аномалій з історії бірж
ANOM_CAL_HIST_W = 0.5            # історичний рядок важить половину живого


def anom_hist_stats(path: str = None) -> List[Dict]:
    """📥 30.12: статистика ⚠ аномалій за рік історії бірж (той самий формат, що
    `vol_anomaly.stats`). Немає / битий файл → []."""
    try:
        with open(path or ANOM_CAL_HIST, encoding='utf-8') as f:
            d = json.load(f)
        return [r for r in (d.get('stats') or []) if isinstance(r, dict)]
    except Exception:
        return []


def cal_blend(live: List[Dict], hist: List[Dict], w: float = ANOM_CAL_HIST_W) -> List[Dict]:
    """Живі рядки статистики + історичні з вагою `w` (лічильники × w). ЧИСТА."""
    out = [dict(r) for r in (live or []) if isinstance(r, dict)]
    for r in hist or []:
        x = dict(r)
        for k in ('n', 'done', 'decided', 'hint_n'):
            if x.get(k) is not None:
                x[k] = int(float(x[k]) * w)
        out.append(x)
    return out


def calibration(stats: List[Dict]) -> Dict:
    """🎓 Ваги з ДОСЛІДЖЕНЬ «⚠ Аномалії обсягу» (`vol_anomaly.stats`):
    • entry[kind] і entry[kind|tf] — частка «ціна через 4 свічки пішла в бік
      підказки» / 50% (⚡ перекіс, 🧽 поглинання) — наскільки аномалія справді
      вказує бік розряду;
    • exit[…] — те саме для зустрічних аномалій + exit[climax] = частка
      «після 🔥 кульмінації рух розвернувся» / 50%;
    межі 0.5…1.5, випадків < CAL_MIN_N → 1.0 (не вигадуємо). `n` — обсяг вибірки."""
    ent: Dict = {}
    rev: Dict = {}
    for r in stats or []:
        k, tf = r.get('kind'), r.get('tf')
        n, pct = int(r.get('hint_n') or 0), r.get('hint_pct')
        if k in FLOW_W and pct is not None and n > 0:
            for key in (k, f'{k}|{tf}'):
                a = ent.setdefault(key, [0, 0.0])
                a[0] += n
                a[1] += n * float(pct)
        dn, rp = int(r.get('decided') or 0), r.get('reversal_pct')
        if k == 'climax' and rp is not None and dn > 0:
            for key in (k, f'{k}|{tf}'):
                a = rev.setdefault(key, [0, 0.0])
                a[0] += dn
                a[1] += dn * float(rp)

    def _m(acc):
        return {k: (round(_c((s / n) / 50.0, 0.5, 1.5), 3) if n >= CAL_MIN_N else 1.0)
                for k, (n, s) in acc.items()}
    em = _m(ent)
    xm = dict(em)
    xm.update(_m(rev))
    return {'entry': em, 'exit': xm,
            'n': {k: n for k, (n, _s) in {**ent, **rev}.items()}}


# ── епізоди: заряджена монета від заряду до розряду і наслідку ──
def _px(vw, rec):
    for src in (vw or {}, rec or {}):
        try:
            v = float(src.get('price'))
            if v > 0:
                return v
        except (TypeError, ValueError):
            continue
    return None


def episode_new(symbol: str, now: float, rec: Dict, vw: Optional[Dict], src: str) -> Dict:
    px = _px(vw, rec)
    return {'symbol': symbol, 'src': src, 'started_at': int(now), 'seen_at': int(now),
            'charge0': rec.get('charge'), 'price0': px, 'lean0': rec.get('lean'),
            'prob0': rec.get('prob_long'), 'hi': px, 'lo': px, 'charge_max': rec.get('charge'),
            'fire': None, 'signal': None, 'tries': {}, 's': [], 'ev': [], 'charged_at': int(now)}


def _ev(ep, now, kind, **kw):
    e = {'t': int(now), 'k': kind}
    e.update({k: v for k, v in kw.items() if v is not None})
    ep.setdefault('ev', []).append(e)
    if len(ep['ev']) > EVENTS_MAX:
        del ep['ev'][:len(ep['ev']) - EVENTS_MAX]


def episode_step(ep: Dict, now: float, rec: Dict, vw: Optional[Dict], el: Dict, es: Dict,
                 charged: bool) -> None:
    """Оновити епізод: екстремуми ціни, заряд, момент розряду, супровід сигналу."""
    px = _px(vw, rec)
    ep['seen_at'] = int(now)
    if charged:
        ep['charged_at'] = int(now)
    if px:
        ep['hi'] = max(ep.get('hi') or px, px)
        ep['lo'] = min(ep.get('lo') or px, px)
    try:
        ep['charge_max'] = max(float(ep.get('charge_max') or 0), float(rec.get('charge') or 0))
    except (TypeError, ValueError):
        pass
    fs = _fired_side(rec, vw)
    if fs and not ep.get('fire'):
        ep['fire'] = {'t': int(now), 'side': fs, 'px': px}
        _ev(ep, now, 'fire', side=fs, px=px)
    for sd, sc in (('LONG', el), ('SHORT', es)):
        k = 'start_' + sd
        if sc.get('started') and not sc.get('veto') and k not in ep:
            ep[k] = int(now)
            _ev(ep, now, 'discharge', side=sd, px=px, score=sc.get('score'),
                parts=sc.get('parts'))
    sig = ep.get('signal')
    if sig and px and sig.get('px'):
        m = (px / sig['px'] - 1) * 100 * (1 if sig['side'] == 'LONG' else -1)
        sig['best'] = round(max(float(sig.get('best', m)), m), 3)
        sig['worst'] = round(min(float(sig.get('worst', m)), m), 3)
        sig['last'] = round(m, 3)
    s = ep.setdefault('s', [])
    if not s or now - float(s[-1][0]) >= SAMPLE_SEC:
        s.append([int(now), px, rec.get('charge'), rec.get('state'), el.get('score'),
                  es.get('score'), (vw or {}).get('range_x'), (vw or {}).get('vol_x'),
                  (vw or {}).get('beyond'), (vw or {}).get('climax'), el.get('flow_raw')])
        if len(s) > SAMPLES_MAX:
            ep['s'] = s[::2]


SAMPLE_KEYS = ('t', 'px', 'charge', 'state', 'score_long', 'score_short', 'range_x',
               'vol_x', 'beyond', 'climax', 'flow')


def episode_done(ep: Dict, now: float, charged: bool) -> str:
    """Причина закриття епізоду або ''."""
    if now - float(ep.get('started_at') or now) >= EPISODE_MAX_SEC:
        return 'max'
    anchor = max(float((ep.get('fire') or {}).get('t') or 0),
                 float((ep.get('signal') or {}).get('t') or 0))
    if anchor:
        return 'after' if now - anchor >= EPISODE_AFTER_SEC else ''
    if not charged and now - float(ep.get('charged_at') or now) >= EPISODE_IDLE_SEC:
        return 'idle'
    return ''


def episode_outcome(ep: Dict) -> Dict:
    p0, hi, lo = ep.get('price0'), ep.get('hi'), ep.get('lo')
    last = None
    for row in reversed(ep.get('s') or []):
        if row[1]:
            last = row[1]
            break
    out = {}
    try:
        p0 = float(p0)
        out['max_up_pct'] = round((float(hi) / p0 - 1) * 100, 3)
        out['max_dn_pct'] = round((float(lo) / p0 - 1) * 100, 3)
        if last:
            out['move_pct'] = round((float(last) / p0 - 1) * 100, 3)
        out['discharge'] = ('LONG' if out['max_up_pct'] >= -out['max_dn_pct'] else 'SHORT')
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    sig = ep.get('signal') or {}
    if sig:
        out.update({'sig_best_pct': sig.get('best'), 'sig_worst_pct': sig.get('worst'),
                    'sig_end_pct': sig.get('last')})
    return out


# ───────────────────────── РУШІЙ ─────────────────────────
def _scanner():
    try:
        from detection.smc_scanner import get_smc_scanner
        return get_smc_scanner()
    except Exception:
        return None


def _spring_rows():
    import sys
    m = sys.modules.get('detection.spring_scan')
    eng = m.get_spring_scan() if m and hasattr(m, 'get_spring_scan') else None
    try:
        return list(eng.rows()) if eng else []
    except Exception:
        return []


# ── ⚠ ОСОБИСТІ СПОВІЩЕННЯ «АНОМАЛІЇ ОБСЯГУ» (вимога 18.11) ────────────────
# Дослівно: «оповіщення в телеграм по вибору монети, сигнал стосовно "Аномалії
# обсягів"… максимально близько до моменту для входу в угоду». Найближча до
# входу точка, яку бот уміє визначити, — ГОТОВИЙ сценарій входу ШІ (E1–E4:
# комплекс реакцій обсягу склався, останній етап ≤ 2 свічки тому, без вето).
# Той самий `entry_score`/`entry_decide`, що й 🤖 сигнал ШІ — другого правила
# немає. Ворота бота (VSV, Пружини…) тут НЕ діють: це підказка людині.
ANOM_SUB_COOLDOWN = 3600       # одна монета й бік — не частіше раз на годину
ANOM_SENT_KEEP = 48 * 3600
# ⚠ позначки сигналів «Аномалії обсягу» на графіку кабінету (вимога 24.11)
ANOM_MARK_KEEP = 7 * 86400     # скільки днів тримаємо позначки
ANOM_MARK_MAX = 80             # позначок на монету
ANOM_MARK_COINS = 400          # монет у памʼяті


def anom_pick(rl: Dict, rs: Dict, adir: Optional[Dict] = None):
    """ЧИСТА: (бік, результат entry_score) або (None, причина). Готовий
    сценарій лише в ОДИН бік (обидва → суперечливо, тиша) і ⚠ напрямок за
    аномаліями (6 год) не проти нього."""
    ready = [r for r in (rl, rs) if r and entry_decide(r)]
    if not ready:
        return None, 'сценарію входу немає'
    if len(ready) > 1:
        return None, 'сценарії в обидва боки — суперечливо'
    r = ready[0]
    side = r.get('side')
    if adir and adir.get('state') == 'dir' and adir.get('dir') and adir['dir'] != side:
        return None, f"аномалії 6 год показують рух {adir['dir']}, а сценарій {side}"
    return side, r


def _anom_pattern_context(key) -> str:
    """Опис патерна, який уже пройшов `entry_decide` в `anom_pick`."""
    return {
        'E1': 'Послідовність кульмінації й абсорбції: ринок перевіряє зміну балансу ініціативи біля рівня.',
        'E2': 'Після стиснення зафіксовано імпульс на обсязі: ринок перевіряє прийняття ціни за межею діапазону.',
        'E3': 'Після імпульсу сформовано відкат і нову реакцію біля рівня: перевіряється стійкість поточної структури.',
        'E4': 'Межу діапазону проколото з подальшим поверненням: ринок перевіряє, чи був це збір ліквідності, а не справжній пробій.',
    }.get(str(key or '').upper(),
          'Зафіксовано незвичну послідовність обсягу та реакції ціни: баланс ринкової активності може змінюватися.')


def _anom_direction_context(key, side) -> str:
    """Ймовірний бік готового сценарію та його ринкове підтвердження.

    Це той самий `side`, який повертає `anom_pick` після `entry_decide` і
    шестигодинної перевірки `adir`. Ми не вигадуємо відсоток імовірності:
    наявний `score` є рейтингом сценарію, а не відкаліброваною ймовірністю.
    """
    sd = str(side or '').upper()
    suffix = 'short' if sd == 'SHORT' else 'long'
    reasons = {
        ('E1', 'long'): 'Поглинання тиску продавців може передати ініціативу покупцям. Підтвердження — утримання зони реакції й закриття наступної свічки вище неї.',
        ('E1', 'short'): 'Поглинання купівель може передати ініціативу продавцям. Підтвердження — утримання зони реакції й закриття наступної свічки нижче неї.',
        ('E2', 'long'): 'Імпульс на підвищеному обсязі може означати прийняття ціни вище діапазону. Підтвердження — закриття над межею без швидкого повернення всередину.',
        ('E2', 'short'): 'Імпульс на підвищеному обсязі може означати прийняття ціни нижче діапазону. Підтвердження — закриття під межею без швидкого повернення всередину.',
        ('E3', 'long'): 'Відкат може бути перевіркою підтримки перед продовженням угору. Підтвердження — утримання рівня й поновлення купівель.',
        ('E3', 'short'): 'Відкат може бути перевіркою опору перед продовженням униз. Підтвердження — утримання рівня й поновлення продажів.',
        ('E4', 'long'): 'Прокол нижньої межі з поверненням може означати збір ліквідності перед рухом угору. Підтвердження — закриття назад над межею.',
        ('E4', 'short'): 'Прокол верхньої межі з поверненням може означати збір ліквідності перед рухом униз. Підтвердження — закриття назад під межею.',
        ('', 'long'): 'Сукупність реакцій обсягу вказує на можливу перевагу покупців. Підтвердження — утримання зони реакції й подальше закриття вище неї.',
        ('', 'short'): 'Сукупність реакцій обсягу вказує на можливу перевагу продавців. Підтвердження — утримання зони реакції й подальше закриття нижче неї.',
    }
    direction = 'LONG · угору' if suffix == 'long' else 'SHORT · униз'
    reason = reasons.get((str(key or '').upper(), suffix), reasons[('', suffix)])
    return f'🧭 <b>Ймовірний напрямок: {direction}</b>\n{reason}'


def anom_tg_text(symbol: str, side: str, r: Dict, price=None, adir: Optional[Dict] = None) -> str:
    """Повне сповіщення: ймовірний сценарій, його обґрунтування й перевірка."""
    sc = (r or {}).get('scenario') or {}
    out = ['🤖 <b>VSV·AI</b>', '⚠️ <b>Аномалії обсягу · ринковий контекст</b>',
           f'<b>#{symbol}</b>', f"📊 {_anom_pattern_context(sc.get('key'))}",
           _anom_direction_context(sc.get('key'), side)]
    try:
        if price:
            from detection.sbr_signals import fmt_price
            out.append(f"💵 Ціна в момент спостереження: <code>{fmt_price(float(price))}</code>")
    except Exception:
        pass
    out.extend([
        '📈 <b>На що звернути увагу на графіку</b>',
        '• Реакція ціни на найближчий рівень або межу діапазону.',
        '• Чи підтверджує наступна свічка реакцію, а не одразу скасовує її.',
        '• Чи не з’являється поглинання імпульсу та повернення в попередній діапазон.',
        '<i>Ймовірний сценарій, а не гарантія чи сигнал до входу — використовуйте його лише після підтвердження на графіку.</i>',
    ])
    return '\n'.join(out)


def anom_tg_short(symbol: str, side: str, r: Dict, price=None) -> str:
    """Коротке сповіщення з ймовірним напрямком, але без заклику до входу."""
    sc = (r or {}).get('scenario') or {}
    px = ''
    try:
        if price:
            from detection.sbr_signals import fmt_price
            px = f" · 💵 <code>{fmt_price(float(price))}</code>"
    except Exception:
        px = ''
    return '\n'.join([
        '⚠️ <b>VSV · Аномалія обсягу</b>',
        f'<b>#{symbol}</b>{px}',
        f"📊 {_anom_pattern_context(sc.get('key'))}",
        _anom_direction_context(sc.get('key'), side),
        '🔍 На графіку перевірте реакцію біля рівня та закриття наступної свічки.',
        '<i>Ймовірний сценарій, а не гарантія чи сигнал до входу.</i>',
    ])


def _alarm_engine():
    import sys
    m = sys.modules.get('detection.sbr_signals')
    try:
        return m.get_sbr_engine() if m is not None else None
    except Exception:
        return None


def anom_watch_symbols() -> List[str]:
    """⚠ Монети, по яких шукаємо сигнал «Аномалії обсягу»: особисті підписки
    кабінету + монета ⏰ будильника (джерело ⚠). Їх ведуть монітор аномалій і
    рушій ШІ навіть поза Пружинами."""
    import sys
    out: List[str] = []
    ip = sys.modules.get('web.info_portal')
    try:
        out = [str(x).upper() for x in (ip.anom_symbols() or [])] if ip is not None else []
    except Exception:
        out = []
    eng = _alarm_engine()
    try:
        a = eng.alarm_anom_symbol() if eng is not None else None
    except Exception:
        a = None
    if a and a not in out:
        out.append(a)
    # 📈 графіки кабінету з увімкненим шаром ⚠ (24.11) — рахуємо, поки дивляться
    try:
        for S in (ip.anom_chart_symbols() or []) if ip is not None else []:
            S = str(S).upper()
            if S not in out:
                out.append(S)
    except Exception:
        pass
    return out


_anom_sub_default = anom_watch_symbols


def _anom_alarm_default(symbol, side, scenario, price, now):
    eng = _alarm_engine()
    if eng is None or not hasattr(eng, 'alarm_from_anom'):
        return False
    return bool(eng.alarm_from_anom(symbol, side, scenario, price, now))


def _anom_send_default(symbol, text):
    import sys
    ip = sys.modules.get('web.info_portal')
    if ip is None:
        return 0, 0
    return ip.anom_personal_send(symbol, text)


def block_sig(why) -> str:
    """ЧИСТА (14.12): «суть» причини відмови — без чисел, щоб анти-флуд 🧾 Логу
    не плутав «R 0.61» і «R 0.6» (або «3 / 90 хв» і «4 / 90 хв») з новою причиною."""
    return re.sub(r'[-−+]?\d+(?:[.,]\d+)?', '#', str(why or ''))


# ═══ 🧠 ТЕЗА → ПІДТВЕРДЖЕННЯ (27.12) ═══════════════════════════════════════════
# Аналіз 428 угод і 1997 тіньових точок (22.11–27.12): точки входу мають майже
# нульову перевагу (+0.05R), а 25 угод ШІ, що закрились по SL, від входу майже не
# мали плюса (пік 0.1–0.3%) — бот входив у мить сигналу, і ринок одразу йшов проти.
# Трейдер так не робить: сигнал — гіпотеза, вхід — лише коли ринок її підтвердив.
THESIS_MODES = ('auto', 'on', 'off')
THESIS_DB_MAX = 600
THESIS_HORIZON_SEC = 8 * 3600      # результат тіні — як у 🎓 тіні входу (8 год)
THESIS_WIN_R = 1.5                 # +1.5R раніше −1R → ✅ (те саме правило, що entry_update)
THESIS_LEARN_MIN = 30              # 'auto': рішення мозку — після 30 завершених тез
THESIS_STATE_UA = {'wait': '⏳ чекаємо підтвердження', 'confirmed': '✅ підтверджено — вхід',
                   'invalid': '❌ теза зламана до входу (стоп зачеплено)',
                   'missed': '🏃 ціна втекла без відкату — не женемось',
                   'expired': '⌛ підтвердження не прийшло', 'dropped': '✕ знято'}


def _tb(b):
    """(t_відкриття, h, l, c) свічки; None — бита."""
    try:
        t = _bar_sec(b)
        h, l = float(b.get('h')), float(b.get('l'))
        c = float(b.get('c') if b.get('c') is not None else b.get('p'))
    except (TypeError, ValueError, AttributeError):
        return None
    if t is None or not (h >= l > 0):
        return None
    return t, h, l, c


def thesis_new(side: str, px: float, stop: float, now: float) -> Optional[Dict]:
    """ЧИСТА: нова теза. Стоп мусить стояти з правильного боку ціни."""
    try:
        px, stop = float(px), float(stop)
    except (TypeError, ValueError):
        return None
    if px <= 0 or stop <= 0 or (side == 'LONG' and stop >= px) or (side == 'SHORT' and stop <= px):
        return None
    return {'side': side, 't0': float(now), 'px0': px, 'stop': stop, 'risk': abs(px - stop),
            'risk_pct': round(abs(px - stop) / px * 100.0, 3), 'state': 'wait',
            'ext': px, 'ext_t': None, 'ext_hi': None, 'pulled': False, 'pull_t': None,
            'seen_t': 0, 'best': px}


def thesis_step(th: Dict, bars5, live_px, now: float, s: Dict) -> Dict:
    """ЧИСТА: крок тези за ЗАКРИТИМИ свічками 5m після її появи + жива ціна.
    LONG (SHORT — дзеркально): нижня точка відкату `ext`; відкат зараховано, коли
    ext ≤ вхід − pull·ризик; стоп зачеплено → 'invalid'; без відкату ціна пішла на
    runaway·ризик у бік угоди → 'missed'; після відкату свічка ЗАКРИЛАСЬ вище
    максимуму свічки-екстремуму відкату → 'confirmed'; час вийшов → 'expired'."""
    if not th or th.get('state') != 'wait':
        return th
    th = dict(th)
    sg = 1.0 if th['side'] == 'LONG' else -1.0
    risk = float(th['risk'])
    pull = float(s.get('thesis_pull_pct', 25) or 25) / 100.0 * risk
    run = float(s.get('thesis_runaway_r', 1.0) or 1.0) * risk
    px0, stop = float(th['px0']), float(th['stop'])

    def adv(h, l):          # найгірша для угоди ціна свічки
        return l if sg > 0 else h

    def fav(h, l):
        return h if sg > 0 else l
    for b in bars5 or []:
        x = _tb(b)
        if not x:
            continue
        t, h, l, c = x
        if t + 300 <= th['t0'] or t <= th['seen_t']:
            continue
        th['seen_t'] = t
        a, f_ = adv(h, l), fav(h, l)
        if sg * (a - stop) <= 0:
            th.update(state='invalid', t_end=float(t + 300), px_end=stop)
            return th
        if sg * (f_ - th['best']) > 0:
            th['best'] = f_
        if th['pulled'] and th['ext_t'] is not None and t > th['ext_t'] \
                and sg * (c - th['ext_hi']) > 0 and sg * (c - stop) > 0:
            th.update(state='confirmed', t_end=float(t + 300), px_end=c)
            return th
        if sg * (th['ext'] - a) > 0:          # новий екстремум відкату
            th.update(ext=a, ext_t=t, ext_hi=fav(h, l))
        if not th['pulled'] and sg * (px0 - th['ext']) >= pull:
            th.update(pulled=True, pull_t=t)
        if not th['pulled'] and sg * (th['best'] - px0) >= run:
            th.update(state='missed', t_end=float(t + 300), px_end=th['best'])
            return th
    try:
        lp = float(live_px) if live_px is not None else None
    except (TypeError, ValueError):
        lp = None
    if lp and lp > 0:
        if sg * (lp - stop) <= 0:
            th.update(state='invalid', t_end=float(now), px_end=stop)
            return th
        if not th['pulled'] and sg * (lp - px0) >= run:
            th.update(state='missed', t_end=float(now), px_end=lp)
            return th
    if now - th['t0'] > float(s.get('thesis_wait_min', 120) or 120) * 60.0:
        th.update(state='expired', t_end=float(now), px_end=lp)
    return th


def thesis_outcome(side: str, px_in, stop, bars5, t_in, now, horizon=THESIS_HORIZON_SEC,
                   win_r=THESIS_WIN_R) -> Optional[Dict]:
    """ЧИСТА: результат входу `px_in` зі стопом `stop` за закритими 5m після `t_in`
    (те саме правило, що 🎓 тінь входу): +win_r·R раніше −1R → win; −1R першим або
    обидва в одній свічці → loss; горизонт вичерпано → flat (r = рух / ризик);
    інакше None (ще рано)."""
    try:
        px_in, stop, t_in = float(px_in), float(stop), float(t_in)
    except (TypeError, ValueError):
        return None
    risk = abs(px_in - stop)
    if risk <= 0:
        return None
    sg = 1.0 if side == 'LONG' else -1.0
    tgt = px_in + sg * win_r * risk
    last = None
    for b in bars5 or []:
        x = _tb(b)
        if not x or x[0] + 300 <= t_in:
            continue
        t, h, l, c = x
        if t > t_in + horizon:
            break
        hit_s = (l <= stop) if sg > 0 else (h >= stop)
        hit_t = (h >= tgt) if sg > 0 else (l <= tgt)
        if hit_s:
            return {'res': 'loss', 'r': -1.0, 't': t + 300}
        if hit_t:
            return {'res': 'win', 'r': float(win_r), 't': t + 300}
        last = (t, c)
    if now - t_in >= horizon and last:
        return {'res': 'flat', 'r': round(sg * (last[1] - px_in) / risk, 3), 't': last[0] + 300}
    return None


def thesis_stats(journal) -> Dict:
    """ЧИСТА: що дає підтвердження. Порівнює дві політики на ОДНИХ тезах:
    «вхід одразу» (r_imm кожної тези) і «вхід після підтвердження» (r_conf для
    підтверджених, 0 — коли угоди не було)."""
    by = {}
    imm, conf = [], []
    for r in journal or []:
        st_ = r.get('state')
        if st_ == 'wait':
            continue
        d = by.setdefault(st_, {'n': 0, 'imm': [], 'conf': []})
        d['n'] += 1
        ri = (r.get('imm') or {}).get('r')
        rc = (r.get('conf') or {}).get('r')
        done = (r.get('imm') or {}).get('res') is not None and \
            (st_ != 'confirmed' or (r.get('conf') or {}).get('res') is not None)
        if ri is not None:
            d['imm'].append(float(ri))
        if rc is not None:
            d['conf'].append(float(rc))
        if done and ri is not None:
            imm.append(float(ri))
            conf.append(float(rc) if st_ == 'confirmed' and rc is not None else 0.0)
    out = {}
    for k, d in by.items():
        out[k] = {'n': d['n'],
                  'imm_r': round(sum(d['imm']) / len(d['imm']), 3) if d['imm'] else None,
                  'imm_n': len(d['imm']),
                  'conf_r': round(sum(d['conf']) / len(d['conf']), 3) if d['conf'] else None,
                  'conf_n': len(d['conf']),
                  'imm_win': (round(sum(1 for x in d['imm'] if x > 0) / len(d['imm']) * 100)
                              if d['imm'] else None)}
    n = len(imm)
    return {'states': out, 'done': n,
            'imm_total': round(sum(imm), 2) if n else None,
            'conf_total': round(sum(conf), 2) if n else None,
            'imm_avg': round(sum(imm) / n, 3) if n else None,
            'conf_avg': round(sum(conf) / n, 3) if n else None,
            'verdict': (None if n < THESIS_LEARN_MIN else
                        ('confirm' if sum(conf) >= sum(imm) else 'immediate'))}


def thesis_active(s: Dict, stats: Optional[Dict]) -> bool:
    """ЧИСТА: чи чекати підтвердження. 'auto' — так, доки тінь не довела (≥30
    завершених тез), що вхід одразу дає більше R."""
    m = (s or {}).get('thesis_mode', 'auto')
    if m == 'off':
        return False
    if m == 'on':
        return True
    return (stats or {}).get('verdict') != 'immediate'


def thesis_slim(th: Optional[Dict]) -> Optional[Dict]:
    if not th:
        return None
    return {k: th.get(k) for k in ('state', 't0', 'px0', 'stop', 'risk_pct', 'ext', 'pulled',
                                   'pull_t', 't_end', 'px_end')}


def thesis_text(th: Optional[Dict]) -> str:
    """Рядок у лог сигналу: як ринок підтвердив тезу."""
    if not th:
        return ''
    try:
        dep = abs(float(th['px0']) - float(th['ext'])) / float(th['risk']) * 100.0
        wait = (float(th.get('t_end') or th['t0']) - float(th['t0'])) / 60.0
        sg = 1.0 if th.get('side') == 'LONG' else -1.0
        gain = sg * (float(th['px0']) - float(th.get('px_end') or th['px0'])) / float(th['px0']) * 100.0
        return (f"🧠 теза підтверджена: відкат {dep:.0f}% ризику без зламу стопу, "
                f"повернення закриттям 5m · чекали {wait:.0f} хв · вхід "
                f"{'краще' if gain >= 0 else 'гірше'} за сигнал на {abs(gain):.2f}%")
    except (TypeError, ValueError, ZeroDivisionError, KeyError):
        return '🧠 теза підтверджена'



class AiEngine:
    def __init__(self, db=None, md=None, scanner=None, tm=None, clock=time.time,
                 anom_subs=None, anom_send=None, anom_alarm=None):
        self._anom_subs = anom_subs or _anom_sub_default
        self._anom_send = anom_send or _anom_send_default
        self._anom_alarm = anom_alarm or _anom_alarm_default
        self._anom_sent: Dict[str, float] = {}   # 'S|side|key|last_t' → коли надіслано
        self._anom_marks: Dict[str, List[Dict]] = {}   # ⚠ позначки на графіку (24.11)
        self._anom_last: Dict[str, float] = {}   # 'S|side' → останнє надсилання
        self._loss_at: Dict[str, float] = {}     # ⏸ S → коли угода ШІ закрилась у мінус
        self.db = db
        self._md = md
        self._sc = scanner
        self._tm = tm
        self._clock = clock
        self._lock = threading.Lock()
        self._eps: Dict[str, Dict] = {}
        self._thesis: Dict[str, Dict] = {}      # 🧠 27.12: теза → підтвердження
        self._ctxw: Dict[str, Dict] = {}        # ⏳ 28.12: точки, що чекають контексту
        self._thesis_j: List[Dict] = []
        self._thesis_done: Dict[str, tuple] = {}   # точка сценарію → (стан, час): одна теза на точку
        self._thesis_dirty = False
        self._live: Dict[str, tuple] = {}     # S → (ts, rec, vw)
        self._dis_shadow: List[Dict] = []     # 📊 тіньове порівняння розряду 1H / 15m
        self._vobf_wait: Dict = {}            # ⚡ SYM → старт розряду, чекаємо перший VOB 5m
        self._vobf_stat: Dict = {'expired': 0, 'seen': {}}
        self._view: Dict[str, Dict] = {}      # S → останні бали (для UI)
        self._pro = None                       # ProfessionalBrain, лінивий import
        self._learner = None                   # champion/challenger на архівах
        self._pro_lock = threading.RLock()
        self._pro_bars: Dict[str, Dict] = {}
        self._pro_analysis: Dict[str, tuple] = {}
        self._pro_open_syms: set = set()
        self._learn_at = 0.0
        self._learning_state: Dict = {'status': 'not_run'}
        self._cal: Dict = {}
        self._cal_at = 0.0
        self._adir: Dict[str, Dict] = {}       # 🧭 напрямок за аномаліями (усі монети)
        self._adir_at = 0.0
        self._stat = {'last_at': 0, 'coins': 0, 'signals': 0, 'episodes_closed': 0,
                      'errors': 0, 'last_err': ''}
        self._dirty = False
        self._thread = None
        # 🤖 власний сценарій ШІ (22.11)
        self._ai_s: Optional[Dict] = None
        self._ai_s_at = 0.0
        self._etalon: List[Dict] = []
        self._anti: List[Dict] = []
        self._ai_opens: List[float] = []          # часи відкриттів угод ШІ (ліміт 30 хв)
        self._ai_open_sides: List[list] = []      # [час, бік] — 🧲 пачка однобічних входів
        self._ai_last: Dict[str, list] = {}       # S → [бік, час] останнього сигналу ШІ
        self._ai_block: Dict[str, list] = {}      # 'S|side' → [причина, час] (анти-флуд логу)
        self._cleanup_at = 0.0
        self._cleanup_mark: Dict = {}
        self._hb_at = 0.0
        self._hb_key: tuple = ()
        self._cleanup_stat: Dict = {}
        # 🎓 самонавчання (24.11)
        self._sl_entries: List[Dict] = []
        self._sl_exits: List[Dict] = []
        self._sl_ovob: List[Dict] = []      # 📦 моменти протилежного VOB 5m (07.12)
        self._sl_sls: List[Dict] = []       # 🛑 тінь стопів / утримання в мінусі (07.12)
        self._sl_trail: List[Dict] = []     # 📈 тінь трейлу прибутку (07.12)
        self._trail_mem: Dict = {}          # 📈 вивчене з пам'яті ШІ
        self._sl_learned: Dict = {}
        self._sl_vgood: List[Dict] = []
        self._sl_vanti: List[Dict] = []
        self._sl_at = 0.0
        self._sl_dirty = False
        # 🧠 ШІ — пам'ять випадків (06.12)
        self._mem_q: List[Dict] = []
        self._mem_learned: Dict = {}
        self._mem_pool: List[Dict] = []
        self._mem_at = 0.0
        self._mem_prune_at = 0.0
        self._mem_sz: Dict = {'rows': 0, 'bytes': 0}
        self._mem_bf: Dict = {'state': 'idle'}
        self._mem_ovr: Dict[str, int] = {}
        self._load()
        try:                                  # 🧠 журнал тез переживає рестарт
            j = self.db.get_setting(THESIS_DB, None) if self.db else None
            if isinstance(j, str):
                j = json.loads(j)
            if isinstance(j, list):
                self._thesis_j = [r for r in j if isinstance(r, dict) and r.get('k')][-THESIS_DB_MAX:]
                for r in self._thesis_j:      # незавершена «wait» без живої тези — знято рестартом
                    if r.get('state') == 'wait':
                        r.update(state='dropped', why='рестарт')
        except Exception:
            self._thesis_j = []
        self._load_etalon()
        self._sl_load()

    # джерела
    def _scn(self):
        return self._sc or _scanner()

    def ai_settings(self) -> Dict:
        """🤖 ВЛАСНІ налаштування ШІ (`ai_settings_v1`, 5с кеш). Перший запуск —
        міграція наявних ключів сканера / TM."""
        now = time.time()
        if self._ai_s is not None and now - self._ai_s_at < 5:
            return dict(self._ai_s)
        raw = None
        try:
            raw = self.db.get_setting(AI_DB_SETTINGS, None) if self.db else None
            if isinstance(raw, str):
                raw = json.loads(raw)
        except Exception:
            raw = None
        if isinstance(raw, dict):
            st = ai_settings_norm(raw)
        else:
            sc_s, tm_s = {}, {}
            try:
                sc_s = self._scn().get_settings() or {}
            except Exception:
                pass
            try:
                tm_s = getattr(self._tm_get(), '_settings', None) or {}
            except Exception:
                pass
            st = ai_settings_migrate(sc_s, tm_s)
            try:
                if self.db:
                    self.db.set_setting(AI_DB_SETTINGS, st)
            except Exception:
                pass
        self._ai_s, self._ai_s_at = st, now
        return dict(st)

    def update_ai_settings(self, patch: Dict) -> Dict:
        cur = self.ai_settings()
        cur.update({k: v for k, v in (patch or {}).items() if k in AI_DEFAULTS})
        st = ai_settings_norm(cur)
        if self.db:
            self.db.set_setting(AI_DB_SETTINGS, st)
        self._ai_s, self._ai_s_at = st, time.time()
        return dict(st)

    def settings(self) -> Dict:
        """Сумісність: старі ключі (`ai_signal_enabled` …) — з ВЛАСНИХ налаштувань ШІ."""
        a = self.ai_settings()
        return {'ai_signal_enabled': a['enabled'], 'ai_min_charge': a['min_charge'],
                'ai_learning_enabled': a['learning_enabled'], **a}

    def _md_get(self):
        if self._md is None:
            from detection.market_data import get_market_data
            self._md = get_market_data()
        return self._md

    def _tm_get(self):
        if self._tm is not None:
            return self._tm
        try:
            from detection.trade_manager import get_trade_manager
            return get_trade_manager()
        except Exception:
            return None

    def calibration(self) -> Dict:
        return {k: dict(v) for k, v in self._cal.items()} if self._cal else {}

    # ── Професійне ядро: закриті 15m/1h/4h бари + архівне навчання ──
    def _pro_get(self):
        with self._pro_lock:
            if self._pro is None:
                self._pro = _sib('professional_ai').ProfessionalBrain()
            if self._learner is not None:
                self._pro.model = self._learner.model
            return self._pro

    @staticmethod
    def _pro_compact(a: Optional[Dict]) -> Optional[Dict]:
        if not isinstance(a, dict):
            return None
        out = {k: a.get(k) for k in ('ok', 'action', 'side', 'best_side', 'quality',
                                     'ts', 'data_issues', 'vetoes', 'regime', 'data',
                                     'features', 'limitations') if k in a}
        model = a.get('model') or {}
        out['model'] = {k: model.get(k) for k in ('version', 'ready', 'oos_samples',
                                                  'min_oos', 'brier', 'accuracy') if k in model}
        out['sides'] = {}
        for side, row in (a.get('sides') or {}).items():
            out['sides'][side] = {k: row.get(k) for k in (
                'quality', 'ready', 'model_probability', 'model_is_ready', 'vetoes',
                'components', 'risk_plan') if k in row}
        if 'risk_plan' in a:
            out['risk_plan'] = a.get('risk_plan')
        return out

    def _pro_fetch_bars(self, symbol: str, tf: str, now: float, fetch: bool = True):
        """Закриті бари для 🧠 мозку з власного кешу (`PRO_CACHE_TTL`).
        `fetch=False` — ЛИШЕ кеш (монітор угод у мережу не ходить: бари для
        відкритих угод заздалегідь тягне такт рушія, `_pro_prefetch_open`)."""
        with self._pro_lock:
            hit = (self._pro_bars.get(symbol) or {}).get(tf)
        if hit and (not fetch or now - hit[0] < PRO_CACHE_TTL[tf]):
            return hit[1]
        if not fetch:
            return []
        try:
            rows = self._md_get().fetch_klines(symbol, limit=PRO_BAR_LIMIT, interval=tf) or []
            if rows:
                with self._pro_lock:
                    self._pro_bars.setdefault(symbol, {})[tf] = (now, rows)
                return rows
        except Exception as e:
            self._stat['last_err'] = f'professional {symbol} {tf}: {e}'[:200]
        # Мережа тимчасово недоступна → старий кеш; analyze сам перевірить вік
        # останнього закритого бару й заборонить рішення на застарілих даних.
        return hit[1] if hit else []

    def _pro_market(self, symbol: str, now: float, fetch: bool = True) -> Dict:
        return {tf: self._pro_fetch_bars(symbol, tf, now, fetch) for tf in PRO_TFS}

    def closed_bars(self, symbol: str, tf: str = '1h', now: Optional[float] = None) -> List[Dict]:
        """ЗАКРИТІ свічки `tf` монети з кешу рушія (жива відкинута). Без мережі."""
        now = self._clock() if now is None else now
        sec = {'5m': 300, '15m': 900, '1h': 3600, '4h': 14400}.get(tf, 3600)
        with self._pro_lock:
            hit = (self._pro_bars.get(str(symbol or '').upper()) or {}).get(tf)
        rows = list(hit[1]) if hit else []
        while rows and (_bar_sec(rows[-1]) or 0) + sec > now:
            rows.pop()
        return rows

    def dis_1h(self, symbol: str, now: Optional[float] = None, live_price=None) -> Dict:
        """💥 Розряд 1h для ОБОХ боків (07.12) — імпульс / підтвердження сценарію E2.
        Лише кеш рушія, без мережі; немає свічок → {} (E2 за старою логікою)."""
        h = self.closed_bars(symbol, '1h', now)
        if len(h) < DISCHARGE_BOX + 2:
            return {}
        need = int(self.ai_settings().get('discharge_bars') or 1)
        return {sd: discharge_state(h, sd, live_price, need=need) for sd in ('LONG', 'SHORT')}

    def _vob5_closed_obs(self, symbol: str, now: Optional[float] = None) -> Optional[Dict]:
        """VOB 5m над ЗАКРИТИМИ свічками кешу (усі живі блоки — для «першого після
        старту»). Без мережі."""
        vp = self._vob_params()
        m5 = self.closed_bars(symbol, '5m', now)
        if len(m5) < int(vp['swing_length']) + 5:
            return None
        return vob_detect(m5, vp)

    def dis_scen(self, symbol: str, d1: Dict, now: Optional[float] = None) -> Dict:
        """💥 Стан розряду для сценарію E2. Спосіб «⚡ перший VOB 5m» (14.12) — імпульс
        лишається закриттям 1h за межею коробки, а follow-through — перший VOB 5m після
        старту (без утримання пробою). Інші способи — сирий 1h, як раніше."""
        s = self.ai_settings()
        if not d1 or self.dis_tf(s) != 'vobf':
            return d1
        now = self._clock() if now is None else now
        try:
            obs = self._vob5_closed_obs(symbol, now)
            sw = int(self._vob_params().get('swing_length') or 10)
        except Exception:
            return d1
        # 🐞 21.12 (кейс FILUSDT LONG): для СЦЕНАРІЮ E2 перший VOB 5m мусить бути в
        # бік ПРОБОЮ. Раніше з `dir_vob5` (any_dir) пробій ВНИЗ + перший відскок-VOB
        # угору давали «💥 розряд підтверджено» для LONG — вхід проти самого пробою.
        # Варіант «будь-який бік» лишився лише в тіні (`discharge_both['vobf']`).
        return {sd: discharge_state_vobf(d1, obs, sd, now, sw, any_dir=False) for sd in ('LONG', 'SHORT')}

    def closed_1h(self, symbol: str, now: Optional[float] = None) -> List[Dict]:
        return self.closed_bars(symbol, '1h', now)

    def discharge_both(self, symbol: str, side: str, now: Optional[float] = None,
                       live_price=None) -> Dict:
        """💥 Стан розряду в бік `side` на ОБОХ TF підтвердження {'1h', '15m'}
        (рівень — коробка 1h). Лише кеш рушія, без мережі."""
        s = self.ai_settings()
        h = self.closed_bars(symbol, '1h', now)
        m5 = self.closed_bars(symbol, '5m', now)
        out = {'1h': discharge_state(h, side, live_price, need=int(s.get('discharge_bars') or 1)),
               '15m': discharge_state_ltf(h, self.closed_bars(symbol, '15m', now), side, live_price,
                                          need=int(s.get('discharge_bars_15m') or 2)),
               '5m': discharge_state_struct(h, m5, side, live_price,
                                            internal_size=self._struct_isize())}
        try:        # 📊 лише тінь — збій детектора VOB не чіпає решту
            vp = self._vob_params()
            obs = vob_detect(m5, vp) if len(m5) >= int(vp['swing_length']) + 5 else None
            out['vob'] = discharge_state_vob(h, m5, side, live_price, obs=obs, params=vp)
            out['vobl'] = discharge_state_vob_last(h, m5, side, live_price,
                                                   obs=self._vob_chart(symbol, vp), params=vp)
        except Exception as e:
            for k in ('vob', 'vobl'):
                out.setdefault(k, {'state': 'none', 'tf': k, 'note': f'помилка VOB: {e}'[:120]})
        try:        # 📦 спосіб підтвердження «VOB 15m у бік розряду»
            out['vob15'] = vob15_check(self._vob15_obs(symbol), side)
        except Exception as e:
            out['vob15'] = {'ok': False, 'note': f'помилка VOB 15m: {e}'[:120]}
        out['v15'] = discharge_state_v15(out.get('1h'), out['vob15'])
        try:        # ⚡ 14.12: старт розряду + перший VOB 5m (без утримання пробою)
            _n = self._clock() if now is None else now
            need = int(s.get('discharge_bars') or 1)
            d1 = {sd: discharge_state(h, sd, live_price, need=need) for sd in ('LONG', 'SHORT')}
            out['vobf'] = discharge_state_vobf(d1, self._vob5_closed_obs(symbol, _n), side, _n,
                                               int(self._vob_params().get('swing_length') or 10),
                                               any_dir=bool(s.get('dir_vob5', True)))
        except Exception as e:
            out['vobf'] = {'state': 'none', 'tf': 'vobf', 'note': f'помилка VOB 5m: {e}'[:120]}
        return out

    def _vob15_obs(self, symbol: str) -> Optional[Dict]:
        """VOB 15m «як на графіку» (вимога 29.11, ЗАМІЩУЄ VOB 1H): 15m-свічки кешу
        рушія РАЗОМ із живою, параметри «📦 Volumized OB Trend» разом із Zone
        Count / Combine. Без мережі."""
        vp = self._vob_params()
        with self._pro_lock:
            hit = (self._pro_bars.get(str(symbol or '').upper()) or {}).get('15m')
        rows = list(hit[1]) if hit else []
        if len(rows) < int(vp['swing_length']) + 5:
            return None
        return vob_detect(rows, dict(vp, zone_count=vp.get('chart_zone_count') or 'Low',
                                     combine_obs=vp.get('chart_combine', True)))

    def _vob_chart(self, symbol: str, vp: Dict) -> Optional[Dict]:
        """«Самий останній» VOB 5m — як на графіку бота: ті самі параметри разом із
        Zone Count / Combine, свічки з ЖИВОЮ (кеш рушія, без мережі)."""
        with self._pro_lock:
            hit = (self._pro_bars.get(str(symbol or '').upper()) or {}).get('5m')
        rows = list(hit[1]) if hit else []
        if len(rows) < int(vp['swing_length']) + 5:
            return None
        return vob_detect(rows, dict(vp, zone_count=vp.get('chart_zone_count') or 'Low',
                                     combine_obs=vp.get('chart_combine', True)))

    def _vob_params(self) -> Dict:
        """Параметри VOB = блок «📦 Volumized OB Trend» сканера (одне джерело)."""
        try:
            st = self._scn().get_settings() or {}
        except Exception:
            st = {}
        p = dict(VOB_DEFAULTS)
        try:
            p['swing_length'] = max(3, min(50, int(st.get('volumized_swing_length') or p['swing_length'])))
        except (TypeError, ValueError):
            pass
        if st.get('volumized_ob_end_method') in ('Wick', 'Close'):
            p['ob_end_method'] = st['volumized_ob_end_method']
        try:
            p['max_atr_mult'] = float(st.get('volumized_max_atr_mult') or p['max_atr_mult'])
        except (TypeError, ValueError):
            pass
        if st.get('volumized_zone_count') in ('Low', 'Medium', 'High', 'One'):
            p['chart_zone_count'] = st['volumized_zone_count']
        if 'volumized_combine_obs' in st:
            p['chart_combine'] = bool(st.get('volumized_combine_obs'))
        return p

    def _struct_isize(self) -> int:
        try:
            v = int((self._scn().get_settings() or {}).get('internal_size') or STRUCT_INTERNAL_SIZE)
            return max(2, min(20, v))
        except Exception:
            return STRUCT_INTERNAL_SIZE

    def discharge_for(self, symbol: str, side: str, now: Optional[float] = None,
                      live_price=None) -> Dict:
        """💥 Стан розряду на ОБРАНОМУ TF (`discharge_tf`); поруч — `alt`
        (інший TF, для показу й тіньового порівняння)."""
        tf = self.dis_tf(self.ai_settings())
        both = self.discharge_both(symbol, side, now, live_price)
        return dis_pick(both, tf)

    def _dis_shadow_tick(self, S: str, side: str, both: Dict, price, now: float) -> None:
        """📊 Тіньовий журнал (23.11): точка, де розряд став «підтвердженим» на
        КОЖНОМУ TF, і що ціна робила далі. Угод не відкриває. Для 1h рахуємо, на
        скільки хвилин раніше той самий пробій підтвердив 15m (`lead_min`)."""
        try:
            px = float(price)
        except (TypeError, ValueError):
            return
        if px <= 0:
            return
        for tf in DIS_SHADOW_TFS:
            if tf == 'vobf':          # веде _vobf_tick (будь-який напрямок першого VOB)
                continue
            d = both.get(tf) or {}
            if d.get('state') != 'confirmed' or not d.get('t'):
                continue
            key = f"{S}|{side}|{tf}|{int(d['t'])}"
            if any(r.get('key') == key for r in self._dis_shadow):
                continue
            rec = {'key': key, 'S': S, 'side': side, 'tf': tf, 't': int(now), 'brk_t': int(d['t']),
                   'px': px, 'edge': d.get('edge'), 'last': 0.0, 'mfe': 0.0, 'mae': 0.0}
            if d.get('zone') is not None:      # 5m VOB: зона блоку = рівень стопа
                try:
                    z = float(d['zone'])
                    rec['zone'] = z
                    rec['risk'] = round(abs(px - z) / px * 100.0, 3)
                    rec['vol_pct'] = d.get('vol_pct')
                except (TypeError, ValueError):
                    pass
            if tf == '1h':
                lead = {}
                for ltf in ('15m', '5m', 'vob', 'vobl', 'v15'):
                    early = [r for r in self._dis_shadow if r.get('S') == S and r.get('side') == side
                             and r.get('tf') == ltf and 0 <= now - float(r.get('t') or 0) <= 4 * 3600]
                    if early:
                        lead[ltf] = round((now - float(early[-1]['t'])) / 60.0, 1)
                if lead:
                    rec['lead'] = lead
            self._dis_shadow.append(rec)
            self._dirty = True
        if len(self._dis_shadow) > DIS_SHADOW_MAX:
            self._dis_shadow = self._dis_shadow[-DIS_SHADOW_MAX:]

    def _vobf_tick(self, S: str, d1: Dict, price, now: float) -> None:
        """⚡ 09.12 Тінь «старт розряду → ПЕРШИЙ VOB 5m → вхід за напрямком VOB»:
        угод не відкриває. Старт = закрита 1h-свічка за межею коробки (будь-який бік);
        далі чекаємо перший блок VOB 5m, що став видимим після старту (будь-якого
        напрямку), і ведемо тіньову угоду в ЙОГО бік 24 год (як решту тіні розряду)."""
        try:
            px = float(price)
        except (TypeError, ValueError):
            return
        if px <= 0:
            return
        st = discharge_start(d1)
        seen = self._vobf_stat.setdefault('seen', {})
        w = self._vobf_wait.get(S)
        if st and seen.get(S) != st['bar_t']:
            seen[S] = st['bar_t']
            if now - st['t'] <= VOBF_START_MAX_AGE:      # старий старт (рестарт) — не беремо
                if w:                                    # новий старт замість старого очікування
                    self._vobf_stat['expired'] = int(self._vobf_stat.get('expired') or 0) + 1
                w = self._vobf_wait[S] = {'t': st['t'], 'bar_t': st['bar_t'], 'side': st['side'],
                                          'edge': st.get('edge'), 'px': px}
                self._dirty = True
                self._rev_shadow(S, st, px, now)
        if not w:
            return
        if now - float(w['t']) > VOBF_WAIT_SEC:
            self._vobf_wait.pop(S, None)
            self._vobf_stat['expired'] = int(self._vobf_stat.get('expired') or 0) + 1
            self._dirty = True
            return
        vp = self._vob_params()
        m5 = self.closed_bars(S, '5m', now)
        if len(m5) < int(vp['swing_length']) + 5:
            return
        ob = first_vob_after(vob_detect(m5, vp), w['t'], int(vp['swing_length']))
        if not ob:
            return
        self._vobf_wait.pop(S, None)
        side = ob['side']
        key = f"{S}|{side}|vobf|{int(w['bar_t'])}"
        if any(r.get('key') == key for r in self._dis_shadow):
            return
        withp = side == w['side']
        rec = {'key': key, 'S': S, 'side': side, 'tf': 'vobf', 't': int(now), 'brk_t': int(w['bar_t']),
               'px': px, 'edge': w.get('edge') if withp else None, 'last': 0.0, 'mfe': 0.0, 'mae': 0.0,
               'pierce_side': w['side'], 'with_pierce': withp, 'vob_t': int(ob['vis_t']),
               'wait_min': round((now - float(w['t'])) / 60.0, 1), 'vol_pct': ob.get('vol_pct'),
               'start_px': w.get('px')}
        try:
            z = float(ob['zone'])
            if (side == 'LONG' and z < px) or (side == 'SHORT' and z > px):
                rec['zone'] = z
                rec['risk'] = round(abs(px - z) / px * 100.0, 3)
        except (TypeError, ValueError):
            pass
        self._dis_shadow.append(rec)
        if len(self._dis_shadow) > DIS_SHADOW_MAX:
            self._dis_shadow = self._dis_shadow[-DIS_SHADOW_MAX:]
        self._dirty = True

    def _shadow_add(self, rec: Dict) -> bool:
        if any(r.get('key') == rec['key'] for r in self._dis_shadow):
            return False
        self._dis_shadow.append(rec)
        if len(self._dis_shadow) > DIS_SHADOW_MAX:
            self._dis_shadow = self._dis_shadow[-DIS_SHADOW_MAX:]
        self._dirty = True
        return True

    def _rev_shadow(self, S: str, st: Dict, px: float, now: float) -> None:
        """↩ 14.12 Тінь «реверс»: на старті розряду — вхід ПРОТИ пробою (відкат у
        коробку), 24 год. Угод не відкриває."""
        side = 'SHORT' if st.get('side') == 'LONG' else 'LONG'
        self._shadow_add({'key': f"{S}|{side}|rev|{int(st['bar_t'])}", 'S': S, 'side': side,
                          'tf': 'rev', 't': int(now), 'brk_t': int(st['bar_t']), 'px': px,
                          'edge': None, 'last': 0.0, 'mfe': 0.0, 'mae': 0.0,
                          'pierce_side': st.get('side'), 'box_edge': st.get('edge')})

    def _cw_shadow(self, S: str, w: Dict, now: float) -> None:
        """⏳ 28.12 Тінь точки, відхиленої контекстом: вхід ОДРАЗУ у бік точки ('cwo')
        і ПРОТИЛЕЖНИЙ — у бік старшого руху ('cwf'), 24 год. Угод не відкриває."""
        side = w.get('side')
        if side not in ('LONG', 'SHORT'):
            return
        opp = 'SHORT' if side == 'LONG' else 'LONG'
        base = {'S': S, 't': int(now), 'px': w['px0'], 'edge': None, 'last': 0.0, 'mfe': 0.0,
                'mae': 0.0, 'scen': w.get('scen'), 'point': w['point'], 'why': w.get('why')}
        try:
            dv = dec_view(self.decision_for(S, now))
        except Exception:
            dv = None
        if dv:
            base['dec_side'], base['dec_p'] = dv['side'], dv['p']
        self._shadow_add(dict(base, key=f"{w['point']}|cwo", side=side, tf='cwo'))
        self._shadow_add(dict(base, key=f"{w['point']}|cwf", side=opp, tf='cwf'))

    def _cw_shadow_open(self, S: str, w: Dict, px, now: float) -> None:
        """⏳ Точка дочекалась контексту і відкрилась — той самий облік для порівняння."""
        try:
            px = float(px)
        except (TypeError, ValueError):
            return
        self._shadow_add({'key': f"{w['point']}|cwd", 'S': S, 'side': w.get('side'), 'tf': 'cwd',
                          't': int(now), 'px': px, 'edge': None, 'last': 0.0, 'mfe': 0.0,
                          'mae': 0.0, 'scen': w.get('scen'), 'point': w['point'],
                          'wait_min': round((now - float(now if w.get('t0') is None else w['t0'])) / 60)})

    def _vdir_shadow(self, S: str, trig: Dict, vside: Optional[str], px, now: float) -> None:
        """📦 14.12 Тінь «напрямок за останнім VOB 5m»: на КОЖНІЙ готовій точці
        входу ШІ — дві тіньові угоди з одного моменту: у бік останнього VOB 5m
        ('vdir') і в бік сценарію ('vscn'). Угод не відкриває."""
        try:
            px = float(px)
        except (TypeError, ValueError):
            return
        if px <= 0:
            return
        sc = (trig or {}).get('scenario') or {}
        pk = f"{sc.get('key')}|{int(float(sc.get('last_t') or now))}"
        sside = (trig or {}).get('side')
        agree = (vside == sside) if vside else None
        base = {'S': S, 't': int(now), 'px': px, 'edge': None, 'last': 0.0, 'mfe': 0.0,
                'mae': 0.0, 'scen': sc.get('key'), 'scen_side': sside, 'vob_side': vside,
                'agree': agree}
        if sside in ('LONG', 'SHORT'):
            self._shadow_add(dict(base, key=f"{S}|vscn|{pk}", side=sside, tf='vscn'))
        if vside:
            self._shadow_add(dict(base, key=f"{S}|vdir|{pk}", side=vside, tf='vdir'))

    def _dis_shadow_follow(self, prices: Dict, now: float) -> None:
        """Ведемо відкриті тіньові записи ціною монети (з такту) і 1h-свічками."""
        for r in self._dis_shadow:
            if r.get('done'):
                continue
            S = r.get('S')
            px = prices.get(S)
            if px is None:
                if now - float(r.get('t') or now) >= DIS_SHADOW_HOURS * 3600:
                    r['done'] = True
                continue
            was = bool(r.get('done'))
            dis_shadow_update(r, px, self.closed_1h(S, now), now)
            self._dirty = True
            if r.get('done') and not was:       # 📥 завершена точка → пам'ять ШІ
                try:
                    self._mem_put(_mem().case_from_dis(r))
                except Exception:
                    pass

    SHADOW_KINDS = ('dis', 'sls', 'ovob', 'entries', 'exits', 'trail', 'thesis')

    def shadow_rows(self, kind: str) -> List[Dict]:
        """⬇ Тіньові журнали для вивантаження (лише читання памʼяті). kind:
        dis (📊 тінь розряду) · sls (🛑 стопи / утримання в мінусі) · ovob ·
        entries (🎓 тінь входів) · exits (🎓 тінь виходів)."""
        src = {'dis': self._dis_shadow, 'sls': getattr(self, '_sl_sls', []),
               'ovob': getattr(self, '_sl_ovob', []), 'entries': self._sl_entries,
               'exits': self._sl_exits, 'trail': getattr(self, '_sl_trail', [])}.get(kind) or []
        if kind == 'thesis':               # 🧠 27.12: результат обох політик — пласкими колонками
            out = []
            for r in list(getattr(self, '_thesis_j', [])):
                d = {k: v for k, v in r.items() if k not in ('imm', 'conf')}
                for pre, x in (('imm', r.get('imm')), ('conf', r.get('conf'))):
                    d[f'{pre}_res'] = (x or {}).get('res')
                    d[f'{pre}_r'] = (x or {}).get('r')
                out.append(d)
            return out
        if kind == 'trail':                # варіанти — пласкими колонками для CSV
            out = []
            for r in list(src):
                d = {k: v for k, v in r.items() if k != 'res'}
                for key, x in (r.get('res') or {}).items():
                    d[f'gain_{key}'] = x.get('gain')
                    d[f'hit_{key}'] = 1 if x.get('hit') else 0
                    d[f'on_min_{key}'] = x.get('on_min')
                out.append(d)
            return out
        return [dict(r) for r in list(src)]

    def trail_stats(self) -> Dict:
        """📈 Статистика трейлу: пам'ять ШІ (повна історія), якщо вона
        вже щось має, інакше — журнал тіні."""
        at = _sib('ai_trail')
        if at is None:
            return {}
        m = getattr(self, '_trail_mem', None) or {}
        if m.get('n'):
            return dict(m, src='memory')
        return dict(at.stats(list(getattr(self, '_sl_trail', []) or [])), src='journal')

    def trail_pick(self, scen: str, side: str, mode: str = 'learn', fixed=None) -> tuple:
        """🧠 Варіант трейлу прибутку для нової угоди ШІ."""
        at = _sib('ai_trail')
        if at is None:
            return None, ''
        return at.pick(self.trail_stats(), scen, side, mode, fixed)

    def dis_shadow_state(self) -> Dict:
        recs = list(self._dis_shadow)
        return {'stats': dis_shadow_stats(recs), 'n': len(recs),
                'vobf': vobf_stats(recs, len(self._vobf_wait), self._vobf_stat.get('expired')),
                'vdir': vdir_stats(recs),
                'last': [{k: r.get(k) for k in ('S', 'side', 'tf', 't', 'px', 'last', 'mfe', 'mae',
                                                 'false_t', 'lead', 'done', 'zone', 'risk', 'zone_t')}
                         for r in recs[-12:]]}

    def false_start_check(self, symbol: str, side: str, edge, opened_at) -> Optional[Dict]:
        """🪤 Для виходу з угоди ШІ (TM): закрита після входу свічка повернулась
        у коробку за межу пробою. Лише кеш (монітор у мережу не ходить)."""
        return false_start_hit(side, edge, self.closed_1h(symbol), opened_at)

    def structure_check(self, symbol: str, side: str, opened_at) -> Optional[Dict]:
        """🧱 X6 «Structural Failure» (07.12) для виходу з угоди ШІ: закриті 15m
        з КЕШУ рушія (монітор у мережу не ходить)."""
        return _sib('ai_brain').structure_failure(side, self.closed_bars(symbol, '15m'), opened_at)

    def opp_vob_check(self, symbol: str, side: str, opened_at) -> Optional[Dict]:
        """📦 Протилежний VOB 5m у відкритій угоді ШІ (07.12): САМИЙ ОСТАННІЙ блок
        графіка 5m (детектор і параметри «📦 Volumized OB Trend», свічки з живою)
        з КЕШУ рушія — монітор у мережу не ходить (5m тягне `_pro_prefetch_open`)."""
        vp = self._vob_params()
        obs = self._vob_chart(symbol, vp)
        return _sib('ai_brain').opposite_vob(side, obs, opened_at, int(vp.get('swing_length') or 10))

    def ovob_note(self, symbol: str, side: str, vob: Dict, price, risk_pct=None, r=None,
                  pnl=None, opened_at=None) -> bool:
        """📦 Записати момент появи протилежного VOB 5m в угоді — тінь 4 год
        (чи мав блок рацію) + фінал угоди при закритті (`selflearn_exit`)."""
        try:
            sl = self._sl()
            rec = sl.ovob_new(str(symbol or '').upper(), side, (vob or {}).get('seen_t'), price,
                              risk_pct, r, pnl, vob, opened_at)
        except Exception:
            return False
        if not rec or any(x.get('k') == rec['k'] for x in self._sl_ovob):
            return False
        self._sl_ovob.append(rec)
        self._sl_ovob = sl.keep_tail(self._sl_ovob, int(getattr(sl, 'OVOB_MAX', 600)))
        self._sl_dirty = True
        return True

    def rdy_view(self, symbol: str) -> Optional[Dict]:
        """🧩 Що каже блок «VSV-Готовність» про монету (банер + вкладка)."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.mm_gate_view(symbol, book='rdy') if ff else None
        except Exception:
            return None

    def _pro_exit_on(self) -> bool:
        """Чи увімкнено «🤖 Вихід з угоди ШІ» у Trade Manager — супровід угоди
        за планом мозку графіка тепер його частина (бари треба готувати)."""
        return bool(self.ai_settings().get('exit_enabled'))

    def _pro_prefetch_open(self, now: float) -> int:
        """Бари 15m/1h/4h для монет ВІДКРИТИХ угод (real + paper) — паралельно,
        у такті рушія. Так монітор TM читає готовий кеш і не чекає біржу."""
        # Лише ВЛАСНІ угоди ШІ: він супроводжує тільки їх (22.11).
        try:
            tm = self._tm_get()
            syms = [S for S, _b in (tm.ai_open_positions() if tm and hasattr(tm, 'ai_open_positions') else [])]
        except Exception:
            syms = []
        # 🤖 21.12: + угоди користувачів, які людина віддала на супровід ШІ
        try:
            from detection import user_tm as _utm
            for _t in (_utm.all_tms() or []):
                syms += [S for S, _b in _t.ai_open_positions()]
        except Exception:
            pass
        syms = sorted(set(syms))[:PRO_OPEN_CAP]
        self._pro_open_syms = set(syms)
        if not syms:
            return 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            # 📦 + 5m: протилежний VOB 5m для виходу (07.12)
            list(ex.map(lambda S: (self._pro_market(S, now), self._pro_fetch_bars(S, '5m', now)), syms))
        return len(syms)

    def _pro_prune(self, keep_view) -> None:
        """Кеші 🧠 — лише для монет таблиці ШІ та відкритих угод (памʼять
        обмежена; монета, що вибула, рахується наново, коли повернеться)."""
        keep = set(keep_view) | set(getattr(self, '_pro_open_syms', ()) or ())
        with self._pro_lock:
            for S in [k for k in self._pro_bars if k not in keep]:
                self._pro_bars.pop(S, None)
        for S in [k for k in self._pro_analysis if k not in keep]:
            self._pro_analysis.pop(S, None)

    def _professional_snapshot(self, symbol: str, now: float) -> Dict:
        symbol = str(symbol or '').upper()
        hit = self._pro_analysis.get(symbol)
        if hit and now - hit[0] < PRO_ANALYSIS_TTL:
            return hit[1]
        market = self._pro_market(symbol, now)
        try:
            with self._pro_lock:
                result = self._pro_get().analyze(market, now, require_model=False)
        except Exception as e:
            result = {'ok': False, 'action': 'WAIT', 'side': None,
                      'data_issues': [f'помилка аналізу: {e}'],
                      'vetoes': [f'помилка аналізу: {e}'], 'model': {},
                      'ts': now, 'sides': {}}
            self._stat['errors'] += 1
            self._stat['last_err'] = f'professional {symbol}: {e}'[:200]
        self._pro_analysis[symbol] = (now, result)
        return result

    def _learn_professional(self, now: float, force: bool = False) -> Optional[Dict]:
        """🎓 Champion/challenger на архівах (епізоди ШІ + 🔬 дослідження угод).
        Лише коли 🤖 справді задіяний (сигнали або вихід ШІ): без нього в
        архівах немає нових ознак, а читання 2×5000 рядків БД раз на 15 хв
        було б марною роботою."""
        s = self.settings()
        if not s.get('ai_learning_enabled') or not self.db:
            return None
        if not (s.get('ai_signal_enabled') or self._pro_exit_on()):
            return None
        if not force and now - self._learn_at < LEARN_REFRESH_SEC:
            return self._learning_state
        self._learn_at = now
        if not (hasattr(self.db, 'get_ai_episodes') and hasattr(self.db, 'get_research')):
            self._learning_state = {'status': 'archive_api_unavailable', 'promoted': False}
            return self._learning_state
        try:
            ArchiveLearner = _sib('professional_learning').ArchiveLearner
            # БД читаємо ПОЗА локом мозку: аналіз монет не чекає запиту.
            episodes = self.db.get_ai_episodes(limit=LEARN_ROWS) or []
            research = self.db.get_research(limit=LEARN_ROWS) or []
            with self._pro_lock:
                if self._learner is None:
                    self._learner = ArchiveLearner()
                report = self._learner.run(episodes, research)
                if self._pro is not None:
                    self._pro.model = self._learner.model
                self._learning_state = dict(report)
                state = self._learner.state()
            # Пишемо стан лише коли партію СПОЖИТО (promoted / rejected) —
            # «немає нових міток» нічого не міняє, а блоб великий.
            if report.get('status') in ('promoted', 'rejected_no_improvement'):
                self.db.set_setting(DB_PRO_LEARNING, state)
            return report
        except Exception as e:
            self._learning_state = {'status': 'learning_error', 'error': str(e)[:200],
                                    'promoted': False}
            self._stat['last_err'] = f'архівне навчання: {e}'[:200]
            return self._learning_state

    @staticmethod
    def _pro_exit_slim(d: Dict) -> Dict:
        """Те, що лягає на ПОЗИЦІЮ (і їде в /api/tm/state щополла): рішення й
        пояснення без повного аналізу (ознаки 3 TF — кілобайти на угоду)."""
        out = {k: d.get(k) for k in ('action', 'close', 'reason', 'explanation',
                                     'r_multiple', 'peak_r', 'risk_source',
                                     'current_price', 'monitor', 'ts', 'error') if k in d}
        er = d.get('entry_risk') or {}
        if er:
            out['plan'] = {k: er.get(k) for k in ('stop', 'tp1', 'tp2', 'risk_pct',
                                                  'net_rr_after_costs')}
        an = d.get('analysis') or {}
        if an:
            out['data_ok'] = bool(an.get('ok'))
            if an.get('data_issues'):
                out['data_issues'] = list(an.get('data_issues'))[:4]
        return out

    def professional_exit(self, symbol: str, side: str, entry_price: float,
                          opened_at: float, current_price: Optional[float] = None,
                          peak_price: Optional[float] = None, fetch: bool = False) -> Dict:
        """Супровід позиції для Trade Manager. Не виконує жодного ордера.
        За замовчуванням ЛИШЕ кеш барів (монітор TM у мережу не ходить)."""
        now = self._clock()
        try:
            market = self._pro_market(str(symbol).upper(), now, fetch)
            with self._pro_lock:
                decision = self._pro_get().manage_position(
                    market, side, entry_price, opened_at, now,
                    current_price=current_price, peak_price=peak_price,
                    require_model=False)
            decision['analysis'] = self._pro_compact(decision.get('analysis'))
            return decision
        except Exception as e:
            self._stat['last_err'] = f'professional exit {symbol}: {e}'[:200]
            return {'action': 'HOLD', 'close': False, 'reason': 'professional_exit_error',
                    'error': str(e)[:200], 'ts': now}

    def _refresh_cal(self, now):
        if now - self._cal_at < CAL_REFRESH_SEC or not self.db:
            return
        self._cal_at = now
        try:
            from detection.vol_anomaly import stats
            rows = self.db.get_vol_anomalies(since=now - CAL_DAYS * 86400, limit=50000) or []
            self._cal = calibration(cal_blend(stats(rows), anom_hist_stats()))
        except Exception as e:
            self._stat['last_err'] = f'калібровка: {e}'[:200]

    def _refresh_adir(self, anoms: Dict[str, List[Dict]], now: float) -> None:
        """🧭 Напрямок за аномаліями для КОЖНОЇ монети з рядками аномалій (ті самі
        рядки, що читає такт; лише памʼять сканера для рівнів / CHoCH)."""
        out = {}
        for S, al in (anoms or {}).items():
            if not S:
                continue
            try:
                lv, ch = scanner_context(self._scn(), S)
                out[str(S).upper()] = anomaly_direction(al, now, lv, ch, self._cal)
            except Exception as e:
                self._stat['last_err'] = f'напрямок аномалій {S}: {e}'[:200]
        with self._lock:
            self._adir, self._adir_at = out, now

    def anomaly_dir(self, symbol: str) -> Optional[Dict]:
        """🧭 Напрямок за аномаліями (кеш такту). Кеш застарів (рушій стоїть) →
        None: ворота тоді йдуть за вкладкою Пружини, а не за старими рухами.
        Свіжий кеш без рядків монети → `state: none` («аномалій немає»)."""
        now = self._clock()
        with self._lock:
            if not self._adir_at or now - self._adir_at > DIR_TTL:
                return None
            r = self._adir.get(str(symbol or '').upper())
        return dict(r) if r else {'dir': None, 'state': 'none', 'up': 0.0, 'dn': 0.0,
                                  'margin': 0.0, 'n': 0, 'notes': [], 'last_t': None}

    def candidates(self, min_charge: float) -> Dict[str, tuple]:
        """{S: (запис Пружини, джерело)} — заряджені монети обох Пружин +
        монети з відкритим епізодом (ведемо до наслідку)."""
        out: Dict[str, tuple] = {}
        sc = self._scn()
        try:
            uni = sc.scan_universe() if sc and hasattr(sc, 'scan_universe') else None
            recs = sc.spring_for(uni) if sc else {}
        except Exception:
            recs = {}
        for S, r in (recs or {}).items():
            if r.get('state') == 'charged' or float(r.get('charge') or 0) >= min_charge:
                out[S] = (r, 'wl')
        for r in _spring_rows():
            S = r.get('symbol')
            if S and S not in out and r.get('bybit') is not False:
                out[S] = (r, 'scan')
        for S, ep in list(self._eps.items()):
            if S not in out:
                out[S] = ({}, ep.get('src') or 'wl')
        ranked = sorted(out.items(), key=lambda kv: (kv[0] not in self._eps,
                                                      -float(kv[1][0].get('charge') or 0)))
        return dict(ranked[:MAX_COINS])

    def _fetch_live(self, S, now):
        hit = self._live.get(S)
        if hit and now - hit[0] < LIVE_TTL:
            return hit[1], hit[2]
        from detection import spring_coil
        kl = self._md_get().fetch_klines(S, limit=300, interval='1h') or []
        if len(kl) < 2:
            return (hit[1], hit[2]) if hit else (None, None)
        rec = spring_coil.analyze(kl[:-1])
        vw = spring_coil.live_fire_view(kl)
        rec = rec if rec.get('ok') else None
        self._live[S] = (now, rec, vw)
        # ті самі 300 1h-барів — у кеш мозку графіка (другий запит не потрібен)
        with self._pro_lock:
            self._pro_bars.setdefault(S, {})['1h'] = (now, kl)
        return rec, vw

    def tick(self, now: Optional[float] = None) -> int:
        now = self._clock() if now is None else now
        s = self.settings()
        self._learn_professional(now)
        try:                                  # 🧠 27.12: тези чекають підтвердження ринком
            self._thesis_tick(now)
        except Exception as e:
            self._stat['last_err'] = f'🧠 тези: {e}'[:200]
        if self._pro_exit_on():
            try:
                self._pro_prefetch_open(now)
            except Exception as e:
                self._stat['last_err'] = f'professional prefetch: {e}'[:200]
        else:
            self._pro_open_syms = set()
        sc = self._scn()
        spring_on = sc is not None and bool((sc.get_settings() or {}).get('spring_enabled', True))
        try:
            subs = [str(x).upper() for x in (self._anom_subs() or [])]
        except Exception:
            subs = []
        if not spring_on and not subs:
            with self._lock:
                self._view = {}
            self._stat.update({'last_at': now, 'coins': 0, 'cand': 0})
            if s.get('enabled') and now - self._hb_at >= HEARTBEAT_SEC:
                self._hb_at = now
                self._ai_log('', 'ai_scan', '🤖 ШІ · огляд: 🌀 Пружина вимкнена — '
                             'немає заряджених монет для перебору, угод ШІ не буде')
            return 0
        self._refresh_cal(now)
        min_charge = float(s.get('min_charge') or 65)
        allowed = s.get('scenarios') or ['E2']
        cand = self.candidates(min_charge) if spring_on else {}
        self._stat.update({'tick_at': now, 'cand': len(cand)})
        anoms: Dict[str, List[Dict]] = {}
        try:
            look = max(ANOM_LOOK_SEC, DIR_LOOK_SEC,
                       getattr(_scen(), 'SCEN_LOOK_SEC', ANOM_LOOK_SEC))
            for a in (self.db.get_vol_anomalies(since=now - look, limit=20000)
                      if self.db else []) or []:
                anoms.setdefault(a.get('symbol'), []).append(a)
        except Exception:
            pass
        self._refresh_adir(anoms, now)

        brain = _sib('ai_brain')

        def load(S):
            try:
                live = self._fetch_live(S, now)
                if S in cand:                 # графік 15m/1h/4h — лише кандидатам мозку
                    self._pro_market(S, now)
                    if (s.get('discharge_confirm', True) or s.get('vob5_confirm', True)
                            or s.get('dir_vob5', True)):
                        # 💥 5m-свічки для структурного підтвердження розряду і
                        # 📦 підтвердження входу VOB 5m (кеш 150с)
                        self._pro_fetch_bars(S, '5m', now)
                return S, live
            except Exception as e:
                self._stat['errors'] += 1
                self._stat['last_err'] = f'{S}: {e}'[:200]
                return S, (None, None)

        pool = list(cand.keys()) + [S for S in subs if S not in cand]
        _in = set(pool)
        pool += [S for S in self._sl_open_syms() if S not in _in][:SL_FOLLOW_MAX]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            lives = dict(ex.map(load, pool))
        view = {}
        scored = {}
        try:
            _tm = self._tm_get()
            _open_n = len(_tm.ai_open_positions()) if _tm and hasattr(_tm, 'ai_open_positions') else 0
        except Exception:
            _open_n = 0
        for S, (rec0, src) in cand.items():
            try:
                rec, vw = lives.get(S) or (None, None)
                rec = rec or rec0 or {}
                if not rec:
                    continue
                charged = rec.get('state') == 'charged' or float(rec.get('charge') or 0) >= min_charge
                al = anoms.get(S) or []
                lv, ch = scanner_context(self._scn(), S)
                ep = self._eps.get(S)
                if ep is None and charged:
                    ep = self._eps[S] = episode_new(S, now, rec, vw, src)
                    _ev(ep, now, 'charged', charge=rec.get('charge'), lean=rec.get('lean'))
                _d1 = self.dis_1h(S, now, _px(vw, rec))
                try:        # ⚡ тінь «старт розряду → перший VOB 5m» (лише аналітика)
                    self._vobf_tick(S, _d1, _px(vw, rec), now)
                except Exception as e:
                    self._stat['last_err'] = f'тінь VOB-first {S}: {e}'[:200]
                _d1 = self.dis_scen(S, _d1, now)   # 14.12: E2 — перший VOB 5m замість утримання
                _cs = (ep or {}).get('started_at')
                el = entry_score('LONG', rec, vw, al, now, self._cal, lv, ch, charged, _d1, _cs)
                es = entry_score('SHORT', rec, vw, al, now, self._cal, lv, ch, charged, _d1, _cs)
                scored[S] = (el, es, rec, vw)
                if ep is not None:
                    episode_step(ep, now, rec, vw, el, es, charged)
                    self._dirty = True
                # головний бік: готовий ДОЗВОЛЕНИЙ сценарій (налаштування ШІ, деф.
                # лише E2 «💥 Старт розряду») → прогрес сценарію → бал
                def _rk(x):
                    sc = x.get('scenario') or {}
                    return (1 if (entry_decide(x) and self._scen_ok(x, allowed, s)[0]) else 0,
                            (sc.get('done') or 0) / max(1, sc.get('total') or 1), x['score'])
                best = el if _rk(el) >= _rk(es) else es
                _sok, _snote = self._scen_ok(best, allowed, s)
                # ⚖ 07.12: готові ОБИДВА напрямки — це конфлікт, а не вибір навмання
                conflict = conflict_sides(el, es)
                ready = entry_decide(best) and _sok and not conflict
                # 📦 14.12: готова точка сценарію — ТРИГЕР; напрямок угоди = САМИЙ
                # ОСТАННІЙ VOB 5m на графіку (налаштування `dir_vob5`). Тінь обох
                # напрямків ('vdir' / 'vscn') пишемо завжди — для аналізу правила.
                _vdir_block = None
                _vs, _trig_side, _flip_alt, _flip_note = None, None, None, None
                _trig = [x for x in (el, es) if entry_decide(x) and self._scen_ok(x, allowed, s)[0]]
                if _trig:
                    _tb = best if best in _trig else _trig[0]
                    _trig_side = _tb.get('side')
                    try:
                        _vs = last_vob_side(self._vob_chart(S, self._vob_params()))
                    except Exception:
                        _vs = None
                    try:
                        self._vdir_shadow(S, _tb, _vs, _px(vw, rec), now)
                    except Exception as e:
                        self._stat['last_err'] = f'тінь VOB-напрямку {S}: {e}'[:200]
                    if s.get('dir_vob5', True):
                        _nb = vob_dir_pick(el, es, _tb, _vs)
                        _tk = ((_tb.get('scenario') or {}).get('key'))
                        if _nb is None:
                            ready = False
                            _vdir_block = '📦 останнього VOB 5m на графіку немає — напрямок не визначено'
                        elif _tk == 'E2' and _vs != _tb.get('side'):
                            # 🐞 21.12: E2 = пробій у конкретний бік; останній VOB 5m проти
                            # пробою — це вже відкат / розворот, а не продовження розряду.
                            ready = False
                            _vdir_block = (f"📦 останній VOB 5m {_vs} проти пробою {_tb.get('side')} "
                                           f"— «💥 пробій після стиснення» не підтверджено")
                        else:
                            # 🧠 30.12: перевертати бік — рішення за ПОВНОЮ картиною:
                            # ШІ веде → бік із кращим досвідом; не веде → не
                            # перевертаємо, коли Decision сильно за сценарієм (кейс ZEC).
                            _keep = False
                            if _vs != _tb.get('side'):
                                _flip_alt = _nb
                                _keep, _flip_note = self._flip_choice(S, _tb, _nb, rec, now, s, _vs)
                            if _keep:
                                best, conflict = _tb, None
                            else:
                                best, conflict = _nb, None
                            _sok, _snote = self._scen_ok(_tb, allowed, s)
                            ready = True
                # 🤖🧠 ЄДИНИЙ МОЗОК: напрямок → старт → санітарні перевірки графіка → план
                pro = self._professional_snapshot(S, now)
                bc = brain.entry_check(best['side'], best, pro, rec,
                                       rr_gate=bool(self.ai_settings().get('rr_gate')))
                feat = entry_features(best['side'], best, rec, bc)
                # 🧠 30.12: повна картина — контекст, Decision, банери, VOB 5m, перевертання
                feat.update(self._ctx_feat(S, best['side'], (best.get('scenario') or {}).get('key'),
                                           now, _vs, _trig_side))
                bc = self._sl_conf(bc, best, s)       # 🎓 множник сценарію з тіні
                sim = etalon_similarity(feat, self._etalon, best['side']) if self._etalon else None
                anti_sim = etalon_similarity(feat, self._anti, best['side']) if self._anti else None
                view[S] = {'symbol': S, 'src': src, 'charge': rec.get('charge'),
                           'state': rec.get('state'), 'lean': rec.get('lean'),
                           'prob_long': rec.get('prob_long'), 'long': el, 'short': es,
                           'best': best['side'], 'episode_age': (int(now - ep['started_at'])
                                                                 if ep else None),
                           'signal': (ep or {}).get('signal'),
                           'brain': bc, 'pick': best, 'ready': bool(ready and bc.get('ok')),
                           'feat': feat, 'sim': sim, 'anti_sim': anti_sim,
                           'etalon': self._eb(feat, best['side'], s)}
                view[S]['rank'] = ai_rank(view[S], sim)
                view[S]['confidence'] = bc.get('confidence')
                kn = self._knn(feat, best['side']) if self._mem_on(s) else {}
                view[S]['knn'] = kn or None
                view[S]['scen_note'] = _snote or None
                view[S]['conflict'] = conflict or None
                # 🧠 29.12: головне рішення — ШІ; база еталонів лише голос
                view[S]['mem'] = _mem().brain_verdict(kn, s) if self._mem_on(s) else None
                if (view[S]['mem'] or {}).get('verdict') == 'skip' and s.get('mem_gate', True):
                    view[S]['ready'] = False
                _skey = (best.get('scenario') or {}).get('key') or ''
                ds = None
                if _skey == 'E2':
                    _both = self.discharge_both(S, best['side'], now, _px(vw, rec))
                    ds = dis_pick(_both, self.dis_tf(s))
                    self._dis_shadow_tick(S, best['side'], _both, _px(vw, rec), now)
                rv = (self.rdy_view(S) if ((s.get('rdy_filter') or 'off') != 'off'
                                           or (s.get('banner_filter') or 'off') != 'off') else None)
                bn = self.banner_state(s, rv)
                view[S]['discharge'] = ds
                view[S]['banner'] = bn
                if ready and bc.get('ok'):
                    # ЧОМУ готова точка не стане угодою (показ: таблиця · огляд · тумблер)
                    view[S]['block'] = ('ШІ вимкнено головним тумблером' if not s.get('enabled')
                                        else (f"заряд {rec.get('charge')} < {min_charge:g} — монета не в роботі ШІ"
                                              if ep is None else None)
                                        or self._entry_block(ep, best['side'], s, bc, view[S]['etalon'],
                                                             _open_n, self._ai_last.get(S), now, rdy=rv,
                                                             discharge=ds, scen_key=_skey, kn=kn,
                                                             banner=bn, S=S)[0])
                if conflict:
                    view[S]['block'] = conflict
                if _vdir_block:
                    view[S]['block'] = _vdir_block
                if best.get('dir_src') == 'vob5':
                    view[S]['dir_src'] = {'side': best['side'], 'trigger': best.get('dir_trigger')}
                if _flip_note:
                    view[S]['flip_note'] = _flip_note
                if ep is not None:
                    for x in (el, es):
                        sc = x.get('scenario') or {}
                        if entry_decide(x):
                            k = f"scen_{x['side']}_{sc.get('key')}"
                            if k not in ep:
                                ep[k] = int(now)
                                _ev(ep, now, 'scenario', side=x['side'], key=sc.get('key'),
                                    name=sc.get('name'), score=x.get('score'))
                try:      # 🎓 тінь: КОЖНА готова точка входу (обидва боки, усі сценарії)
                    _pts = [x for x in (el, es) if entry_decide(x)]
                    # 📦 30.12: бік, у який перевернув би VOB 5m, — окрема точка тіні:
                    # ШІ вчиться, КОЛИ перевертання допомагає, а коли шкодить
                    if _flip_alt is not None and all(x['side'] != _flip_alt['side'] for x in _pts):
                        _pts.append(_flip_alt)
                    elif best is not None and best.get('dir_src') == 'vob5' \
                            and all(x['side'] != best['side'] for x in _pts):
                        _pts.append(best)
                    for x in _pts:
                        same = x['side'] == best['side']
                        if same:
                            fx = feat
                        else:
                            fx = entry_features(x['side'], x, rec, None)
                            fx.update(self._ctx_feat(S, x['side'], (x.get('scenario') or {}).get('key'),
                                                     now, _vs, _trig_side))
                        self._sl_entry(S, x, rec, vw, now, bc if same else None, fx,
                                       ds if same else None,
                                       (view[S].get('block') or '') if same else '',
                                       mctx=self._mem_ctx(S, x, rec, vw, bc if same else None,
                                                          ds if same else None, al, pro,
                                                          banner=bn, conflict=bool(conflict)),
                                       banner=bn, conflict=bool(conflict),
                                       xtra={'vob_side': _vs,
                                             'flip': (bool(_trig_side) and x['side'] != _trig_side)
                                             if _trig_side else None,
                                             'lv': self._lead_lv(S, x['side'], now, same and ready
                                                                 and bc.get('ok'))})
                except Exception as e:
                    self._stat['last_err'] = f'🎓 тінь {S}: {e}'[:200]
                _cw = (self._ctxw_resume(S, el, es, rec, vw, now, s)
                       if (not ready and ep is not None) else None)
                if _cw is not None:
                    # ⏳ 28.12: точка чекає сприятливого контексту — повторна спроба входу
                    _b2 = dict(_cw['best'])
                    _bc2 = self._sl_conf(brain.entry_check(_b2['side'], _b2, pro, rec,
                                                           rr_gate=bool(s.get('rr_gate'))), _b2, s)
                    _f2 = entry_features(_b2['side'], _b2, rec, _bc2)
                    view[S]['block'] = (f"⏳ чекаємо контекст {int((now - _cw['t0']) // 60)} хв: "
                                        f"{_cw.get('last_why') or ''}")
                    view[S]['ctx_wait'] = {'side': _cw['side'], 'scen': _cw.get('scen'),
                                           't0': _cw['t0'], 'stop': _cw.get('stop')}
                    if _bc2.get('ok'):
                        self._try_signal(S, _b2, rec, vw, ep, now, professional=pro, brain=_bc2,
                                         feat=_f2,
                                         sim=(etalon_similarity(_f2, self._etalon, _b2['side'])
                                              if self._etalon else None),
                                         anti_sim=(etalon_similarity(_f2, self._anti, _b2['side'])
                                                   if self._anti else None),
                                         src=src,
                                         scen_note=f"⏳ після очікування контексту "
                                                   f"{int((now - _cw['t0']) // 60)} хв")
                if s.get('enabled') and ep is not None and ready:
                    self._try_signal(S, best, rec, vw, ep, now, professional=pro, brain=bc,
                                     feat=feat, sim=sim, anti_sim=anti_sim, eb=view[S]['etalon'],
                                     rdy=rv, discharge=ds, kn=kn, scen_note=_snote, src=src,
                                     banner=bn)
                if ep is None:
                    # 07.12: монета без заряду і без епізоду — не в роботі ШІ; у таблицю
                    # не йде (рядок скану з застарілим «заряджена» показувався з живим
                    # зарядом 19 — два джерела одного числа). Тінь 🎓 її вже записала.
                    view.pop(S, None)
                if ep is not None:
                    why = episode_done(ep, now, charged)
                    if why:
                        self._close_episode(S, ep, now, why)
            except Exception as e:      # одна монета не обнуляє весь перебір
                self._stat['errors'] += 1
                self._stat['err_at'] = now
                self._stat['last_err'] = f'{S}: {type(e).__name__}: {e}'[:200]
                print(f'[AI] {S}: {e}')

        try:
            self._dis_shadow_follow({S: _px(lv[1], lv[0]) for S, lv in lives.items()
                                     if lv and (lv[0] or lv[1])}, now)
        except Exception as e:
            self._stat['last_err'] = f'тінь розряду: {e}'[:200]
        try:
            self._sl_follow(lives, now)
            self._sl_learn(now)
        except Exception as e:
            self._stat['last_err'] = f'🎓 самонавчання: {e}'[:200]
        try:                      # 🧠 ШІ: запис пам'яті → навчання → перенос історії
            self._mem_shadow_pull(now)
            self._mem_flush()
            self._mem_learn(now)
            self._mem_backfill_kick()
            self._mem_hist_kick()
        except Exception as e:
            self._stat['last_err'] = f"🧠 пам'ять: {e}"[:200]
        try:
            self._anom_personal(subs, scored, lives, anoms, now)
        except Exception as e:
            self._stat['last_err'] = f'⚠ особисті: {e}'[:200]
        with self._lock:
            self._view = view
        try:
            self._heartbeat(view, s, now)
        except Exception as e:
            self._stat['last_err'] = f'огляд: {e}'[:200]
        try:
            self._cleanup(now)
        except Exception as e:
            self._stat['last_err'] = f'🧹 очистка: {e}'[:200]
        self._pro_prune(view.keys())
        self._stat.update({'last_at': now, 'coins': len(view)})
        if self._dirty:
            self._persist()
        return len(view)

    def _heartbeat(self, view: Dict, s: Dict, now: float) -> None:
        """🤖 Огляд перебору в 🧾 Лог: раз на HEARTBEAT_SEC або щойно змінився
        набір точок входу (щоб лог показував, що ШІ працює, але не флудив)."""
        tm = self._tm_get()
        try:
            open_n = len(tm.ai_open_positions()) if tm and hasattr(tm, 'ai_open_positions') else 0
        except Exception:
            open_n = 0
        opens = len([t for t in self._ai_opens if now - t < OPEN_WINDOW_SEC])
        text, key = ai_heartbeat_text(view, s, self.etalon_state(), open_n, opens)
        if key == self._hb_key and now - self._hb_at < HEARTBEAT_SEC:
            return
        self._hb_key, self._hb_at = key, now
        self._ai_log('', 'ai_scan', text, coins=len(view), ready=list(key))

    def _ai_log(self, S, event, text, side=None, **extra):
        try:
            from detection.activity_log import log_activity
            log_activity(S, event, text, side=side, source='AI', extra=extra or None)
        except Exception:
            pass

    @staticmethod
    def _ai_block_ev(ep: Dict, side: str, why: str, now: float) -> None:
        """Подія епізоду «ШІ не відкрив» — лише коли причина ЗМІНИЛАСЬ (такт 30с)."""
        last = ep.setdefault('block_last', {})
        if last.get(side) != why:
            last[side] = why
            _ev(ep, now, 'ai_block', side=side, reason=why)

    def _ai_block_note(self, S, side, why, now) -> None:
        """Власна відмова ШІ → 🧾 Лог ОДИН раз (та сама причина — раз на 15 хв)."""
        k = f'{S}|{side}'
        last = self._ai_block.get(k)
        # 🐞 14.12 (лог: XAU SHORT 85 рядків, XAG SHORT 62 за ніч): у причині стоять
        # ЧИСЛА (R 0.61 / 0.6, стоп −1.026% / −1.004%, «0 / 90 хв»), тож «та сама
        # причина» щотакту виглядала новою. Порівнюємо СУТЬ — причину без чисел.
        sig = block_sig(why)
        if last and block_sig(last[0]) == sig and now - float(last[1] or 0) < BLOCK_LOG_GAP:
            return
        self._ai_block[k] = [why, now]
        self._ai_log(S, 'rejected', f'🤖 ШІ {side}: {why}', side=side)

    def _ai_ob_stop(self, S: str, side: str, price, tfs=None) -> tuple:
        """🛑 Стоп ШІ за OB (14.12): OB 15m → OB 5m — ТОЙ САМИЙ детектор OB, що
        малює блоки на графіку (`ob_detector`, Pine), над ЗАКРИТИМИ свічками кешу
        рушія; буфер `queue3_vob_sl_buffer_pct`. Раніше — ланцюг 1H OB → 15m VOB →
        5m: на металах стоп за 1H OB стояв 4%+ від входу й різав R (лог 14.12).
        Кличеться ЛИШЕ в момент сигналу. → (рівень | None, підпис)."""
        buf = 0.001
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff is not None:
                buf = max(0.0, float((ff.get_settings() or {}).get(
                    'queue3_vob_sl_buffer_pct', 0.10) or 0)) / 100.0
        except Exception:
            pass
        isz, ssz = 5, 50
        try:
            ss = self._scn().get_settings() or {}
            isz = int(ss.get('internal_size') or 5)
            ssz = int(ss.get('swing_size') or 50)
        except Exception:
            pass
        try:
            from detection.smc_structure import detect_smc_structure
            from detection.ob_detector import detect_order_blocks
        except Exception as e:
            self._stat['last_err'] = f'SL з OB {S}: {e}'[:200]
            return None, ''
        now = self._clock()
        sec = {'5m': 300, '15m': 900}
        for tf in (tfs or AI_OB_STOP_TFS):
            try:
                rows = list(self._pro_fetch_bars(S, tf, now) or [])
                while rows and (_bar_sec(rows[-1]) or 0) + sec[tf] > now:
                    rows.pop()                     # лише закриті свічки
                if len(rows) < 60:
                    continue
                res = detect_smc_structure(rows, internal_size=isz, swing_size=ssz)
                zones = {}
                for fam in ('internal', 'swing'):
                    f = res.get(fam, {}) or {}
                    zones[fam] = detect_order_blocks(klines=rows, pivots=f.get('pivots', []),
                                                     events=f.get('events', []), limit=8)
                hit = ob_stop_level(zones, side, price, buf)
            except Exception as e:
                self._stat['last_err'] = f'SL з OB {S} {tf}: {e}'[:200]
                continue
            if hit:
                lvl, lbl = hit[0], f'OB {tf}'
                try:
                    s_ = self.settings()
                except Exception:
                    s_ = {}
                if s_.get('stop_liq', True) and float(s_.get('stop_liq_atr', 0.3) or 0) > 0:
                    try:
                        lq = _sib('stop_sweep').liq_stop(side, lvl, price, rows,
                                                         float(s_.get('stop_liq_atr', 0.3)))
                        if lq.get('level') and lq['level'] != lvl:
                            lvl, lbl = lq['level'], lbl + ' · за ліквідністю'
                    except Exception as e:
                        self._stat['last_err'] = f'SL за ліквідністю {S}: {e}'[:200]
                return lvl, lbl
        return None, ''

    def _vob5_check(self, S: str, side: str, sc_res: Dict, now: float, s: Dict) -> Dict:
        """📦 Готовий вхід → чекаємо новий VOB 5m (09.12). Точка = монета · бік ·
        сценарій · остання реакція; момент готовності запамʼятовується при першому
        зверненні. Відкинута точка (проти / згасла) більше не перевіряється.
        Результат іде і в тінь входу (`vob5`) — для аналітики правила."""
        sc = sc_res.get('scenario') or {}
        key = f"{S}|{side}|{sc.get('key')}|{int(float(sc.get('last_t') or now))}"
        w = getattr(self, '_vob5_wait', None)
        if w is None:
            w = self._vob5_wait = {}
        for k in [k for k, v in w.items() if now - float(v.get('t') or now) > 86400]:
            w.pop(k, None)
        cur = w.get(key)
        if cur and cur.get('state') in ('against', 'expired'):
            return dict(cur, noted=True)
        if cur is None:
            cur = w[key] = {'t': float(now), 'state': 'wait'}
        vp = self._vob_params()
        try:
            obs = self._vob_chart(S, vp)
        except Exception:
            obs = None
        res = vob5_gate(side, obs, cur['t'], now, int(vp.get('swing_length') or 10),
                        float(s.get('vob5_wait_min', 30) or 30) * 60.0)
        if res['state'] != 'wait':
            cur.update(state=res['state'], why=res['why'], vob=res.get('vob'), at=float(now))
            for r in reversed(getattr(self, '_sl_entries', []) or []):
                if r.get('k') == key:
                    r['vob5'] = res['state']
                    self._sl_dirty = True
                    break
        return dict(res)

    def _try_signal(self, S, sc_res, rec, vw, ep, now, professional=None, brain=None,
                    feat=None, sim=None, anti_sim=None, eb=None, rdy=None, discharge=None,
                    kn=None, scen_note='', src=None, banner=None):
        """🤖 ВЛАСНИЙ СЦЕНАРІЙ ШІ (22.11): ворота бота (кнопки напрямку, VSV,
        Пружини, OB/PD/…, черги) НЕ діють — ШІ відкриває СВОЮ угоду за своїми
        правилами (налаштування ШІ) і далі супроводжує лише її."""
        side = sc_res['side']
        s = self.ai_settings()
        pro_side = ((professional or {}).get('sides') or {}).get(side) or {}
        if brain is None:
            brain = _sib('ai_brain').entry_check(side, sc_res, professional, rec,
                                                  rr_gate=bool(s.get('rr_gate')))
        if not brain.get('ok'):
            # 🧠 мозок не дав входу: подія в епізоді — ЛИШЕ коли причина змінилась
            last = ep.setdefault('brain_veto', {})
            if last.get(side) != brain.get('reason'):
                last[side] = brain.get('reason')
                _ev(ep, now, 'brain_veto', side=side, reason=brain.get('reason'),
                    strict=(brain.get('strict') or {}).get('ready'))
            return
        tm = self._tm_get()
        if tm is None or not hasattr(tm, 'ai_open'):
            self._stat['last_err'] = 'Trade Manager без ai_open'
            return
        # 14.12 (лог: XAG / XLM «уже є paper-позиція» щопів години + «3 спроби не
        # вдались»): по монеті вже є угода → тихо пропускаємо, спроби не палимо.
        try:
            _busy = bool(hasattr(tm, 'has_open_position') and tm.has_open_position(S))
        except Exception:
            _busy = False
        if _busy:
            self._ai_block_ev(ep, side, AI_BUSY_WHY, now)
            return
        try:
            open_n = len(tm.ai_open_positions()) if hasattr(tm, 'ai_open_positions') else 0
        except Exception:
            open_n = 0
        # 🏆🧠 ГОЛОВНИЙ МОЗОК — база еталонів: коли досвід зібрано, саме вона
        # ухвалює остаточне рішення на вхід (k-NN за відмінними й невдалими угодами).
        if eb is None and feat is not None:
            eb = self._eb(feat, side, s)
        _skey = (sc_res.get('scenario') or {}).get('key') or ''
        if discharge is None and _skey == 'E2':
            discharge = self.discharge_for(S, side, now, _px(vw, rec))
        if rdy is None:
            rdy = self.rdy_view(S)
        if kn is None and feat is not None and self._mem_on(s):
            kn = self._knn(feat, side)
        if banner is None:
            banner = self.banner_state(s, rdy)
        why, mem_notes = self._entry_block(ep, side, s, brain, eb, open_n, self._ai_last.get(S), now,
                                           rdy=rdy, discharge=discharge, scen_key=_skey, kn=kn,
                                           banner=banner, S=S)
        if scen_note:
            mem_notes = [('scenario', scen_note)] + list(mem_notes or [])
        if why:
            if not (ep.get('signal') or {}).get('own'):   # уже відкрита угода — не шумимо
                self._ai_block_note(S, side, why, now)
                self._ai_block_ev(ep, side, why, now)
                # ⏳ 28.12: контекст не підходить → не викидаємо точку, а чекаємо
                if s.get('ctx_wait', True) and str(why).startswith(CTX_WAIT_PREFIX):
                    self._ctxw_register(S, sc_res, brain, rec, vw, why, now, s)
            return
        # 🛑 «SL з» ШІ: стоп за обраним джерелом + межі мін / макс → перерахунок R.
        # Вимкнено (деф.) → стоп плану (структура / ATR 15m у межах мін / макс) —
        # ЛИШЕ орієнтир ризику: на угоду не ставиться і її не закриває.
        px0 = _px(vw, rec)
        # 🛑 21.12: «у мінусі — лише SL» → SL за структурою (OB 15m → 5m) обовʼязковий
        ob15 = bool(s.get('sl_ob15_only', True))
        st_on = bool(s.get('struct_sl', True)) or bool(s.get('loss_sl_only', False))
        sl_on = bool(s.get('sl_enabled')) or st_on or ob15
        if ob15:
            ob_stop, ob_label = self._ai_ob_stop(S, side, px0, tfs=('15m',))
        else:
            ob_stop, ob_label = (self._ai_ob_stop(S, side, px0)
                                 if st_on or (sl_on and s.get('sl_source') == 'ob') else (None, ''))
        sst = None
        if ob15:
            # 🛑 23.12: SL — ЛИШЕ останній OB 15m, жодних інших варіантів
            sxp = None
            if s.get('stop_learn', True) and ob_stop:
                # 🛑 30.12: ШІ обирає мінімум стопу і ранній беззбиток за досвідом
                try:
                    sxp = _mem().stopx_pick(getattr(self, '_mem_learned', None) or {},
                                            abs(px0 - float(ob_stop)) / px0 * 100.0)
                except Exception:
                    sxp = None
            plan0, why = ob15_plan(side, px0, brain.get('plan') or {}, ob_stop,
                                   dict(s, stopx_min=(sxp or {}).get('min_pct') or 0))
            if plan0 is not None and sxp:
                plan0['stopx'] = sxp
                plan0['be_at'] = sxp.get('be_at')
            if plan0 is None:
                self._ai_block_note(S, side, why, now)
                self._ai_block_ev(ep, side, why, now)
                return
        elif st_on:
            # 🛑 07.12: стоп за структурою — VOB 15m-зона / OB 1H за способом підтвердження
            if discharge is None:
                try:
                    discharge = self.discharge_for(S, side, now, px0)
                except Exception:
                    discharge = None
            sst = struct_stop(side, px0, discharge, ob_stop, ob_label,
                              s.get('struct_sl_buf_pct', 0.1))
            plan0 = ai_stop_for(side, px0, brain.get('plan') or {}, sst['level'], sst['label'],
                                dict(s, sl_source='ob'))
            plan0['struct'] = {k: sst.get(k) for k in ('src', 'vob15_px', 'vob15_pct', 'ob_px', 'ob_pct')}
            plan0['struct']['raw_pct'] = (round(abs(px0 - sst['level']) / px0 * 100.0, 3)
                                          if sst.get('level') and px0 else None)
        else:
            plan0 = ai_stop_for(side, px0, brain.get('plan') or {}, ob_stop, ob_label,
                                s if sl_on else dict(s, sl_source='plan'))
        if not sl_on:
            plan0['stop_off'] = True
            plan0['stop_label'] = 'SL вимкнено · орієнтир ризику ' + (plan0.get('stop_label') or '')
        brain = dict(brain, plan=plan0)
        mrr = getattr(_sib('ai_brain'), 'MIN_NET_RR', 1.3)
        # 14.12: R:R — окремий контроль `rr_gate` (деф. ВИМК): вимкнено → R лише
        # рахується (план, лог, тінь, еталони), вхід не блокує.
        if s.get('rr_gate') and plan0.get('net_rr') is not None and plan0['net_rr'] < mrr:
            why = (f"🛑 стоп з «{plan0.get('stop_label')}» −{plan0.get('risk_pct')}% → "
                   f"R {plan0.get('net_rr')} < {mrr} до цілі")
            self._ai_block_note(S, side, why, now)
            self._ai_block_ev(ep, side, why, now)
            return
        # 📦 09.12: готовий вхід чекає НОВИЙ VOB 5m у бік угоди (проти → хибний пробій)
        v5 = None
        if s.get('vob5_confirm', True):
            v5 = self._vob5_check(S, side, sc_res, now, s)
            if v5.get('state') != 'ok':
                if v5.get('state') in ('against', 'expired') and not v5.get('noted'):
                    self._ai_log(S, 'rejected', f"🤖 ШІ {side}: {v5.get('why')}", side=side)
                    _ev(ep, now, 'vob5_reject', side=side, state=v5.get('state'),
                        vob=v5.get('vob'))
                self._ai_block_note(S, side, v5.get('why') or '📦 VOB 5m', now)
                return
        ctx = {'side': side, 'sc_res': sc_res, 'rec': rec, 'vw': vw, 'brain': brain,
               'feat': feat, 'sim': sim, 'anti_sim': anti_sim, 'eb': eb, 'kn': kn,
               'mem_notes': mem_notes, 'v5': v5, 'discharge': discharge, 'rdy': rdy,
               'banner': banner, 'src': src, 'professional': professional,
               'pro_side': pro_side, 'sl_on': sl_on}
        # 🧠 27.12: ТЕЗА → ПІДТВЕРДЖЕННЯ. Готовий вхід — лише гіпотеза: угоду
        # відкриваємо, коли ринок її підтвердив (відкат без зламу стопу + повернення
        # закриттям 5m), а не в ту саму мить. Зламалась до входу → угоди немає.
        if self._thesis_on(s):
            self._thesis_register(S, ctx, ep, now, s)
            return
        self._open_ai(S, ctx, ep, now)

    # ── ⏳ ОЧІКУВАННЯ СПРИЯТЛИВОГО КОНТЕКСТУ (28.12) ───────────────────────────
    def _ctxw_register(self, S, sc_res, brain, rec, vw, why, now, s) -> None:
        w0 = self.__dict__.setdefault('_ctxw', {})
        side = str(sc_res.get('side') or '').upper()
        cur = w0.get(S)
        if cur and cur.get('side') == side:
            cur['last_why'] = why
            cur['checks'] = int(cur.get('checks') or 0) + 1
            return
        done = self.__dict__.setdefault('_ctxw_done', {})
        for k in [k for k, v in done.items() if now - float(v) > 86400]:
            done.pop(k, None)
        stop = ((brain or {}).get('plan') or {}).get('stop')
        w = ctx_wait_new(S, sc_res, _px(vw, rec), stop, now, why)
        if w is None or w['point'] in done:
            return
        if cur:
            self._ctxw_drop(S, 'протилежна точка входу', now)
        w0[S] = w
        self._stat['ctx_wait_new'] = int(self._stat.get('ctx_wait_new') or 0) + 1
        try:
            self._cw_shadow(S, w, now)
        except Exception as e:
            self._stat['last_err'] = f'⏳ тінь {S}: {e}'[:200]
        self._ai_log(S, 'signal',
                     f"⏳ ШІ {side}: точку {w.get('scen') or ''} відкладено — {why}. Чекаємо "
                     f"сприятливого контексту до {s.get('ctx_wait_min', 240)} хв "
                     f"(стоп {w.get('stop') or '—'}, ціна {w['px0']})", side=side)

    def _ctxw_drop(self, S, why, now, log=True) -> None:
        w = (self.__dict__.get('_ctxw') or {}).pop(S, None)
        if not w:
            return
        self.__dict__.setdefault('_ctxw_done', {})[w['point']] = float(now)
        self._stat['ctx_wait_drop'] = int(self._stat.get('ctx_wait_drop') or 0) + 1
        if log:
            self._ai_log(S, 'rejected', f"⏳ ШІ {w['side']}: очікування {w.get('scen') or ''} "
                         f"завершено без угоди — {why}", side=w['side'])

    def _ctxw_resume(self, S, el, es, rec, vw, now, s) -> Optional[Dict]:
        """Точка чекає контексту → свіжа перевірка. Жива → збережений результат
        сценарію (для повторної спроби входу). Знята / немає → None."""
        w = (self.__dict__.get('_ctxw') or {}).get(S)
        if not w:
            return None
        if not s.get('ctx_wait', True) or not s.get('enabled'):
            self._ctxw_drop(S, 'очікування вимкнено', now, log=False)
            return None
        cur = el if w['side'] == 'LONG' else es
        why = ctx_wait_step(w, _px(vw, rec), now, s, cur)
        if why:
            self._ctxw_drop(S, why, now)
            return None
        return w

    def ctxw_state(self) -> Dict:
        now = time.time()
        return {'pending': [{'S': S, 'side': w.get('side'), 'scen': w.get('scen'),
                             'age_min': round((now - w['t0']) / 60), 'px0': w.get('px0'),
                             'stop': w.get('stop'), 'why': w.get('last_why')}
                            for S, w in (self.__dict__.get('_ctxw') or {}).items()],
                'opened': int(self._stat.get('ctx_wait_open') or 0),
                'dropped': int(self._stat.get('ctx_wait_drop') or 0),
                'new': int(self._stat.get('ctx_wait_new') or 0)}

    # ── 🧠 ТЕЗА → ПІДТВЕРДЖЕННЯ ─────────────────────────────────────────────
    def _thesis_on(self, s: Dict) -> bool:
        return thesis_active(s, self.thesis_learned())

    def thesis_learned(self) -> Dict:
        now = time.time()
        c = getattr(self, '_thesis_lc', None)
        if c and now - c[0] < 60:
            return c[1]
        st_ = thesis_stats(getattr(self, '_thesis_j', []))
        self._thesis_lc = (now, st_)
        return st_

    def _thesis_register(self, S: str, ctx: Dict, ep, now: float, s: Dict) -> None:
        side = ctx['side']
        plan = (ctx.get('brain') or {}).get('plan') or {}
        cur = self._thesis.get(S)
        if cur and cur.get('side') == side and cur.get('state') == 'wait':
            cur['ctx'] = ctx                 # свіжий контекст, ті самі рівні тези
            return
        if cur and cur.get('side') != side and cur.get('state') == 'wait':
            self._thesis_close(S, cur, 'dropped', now, why='протилежна теза')
        sc = (ctx.get('sc_res') or {}).get('scenario') or {}
        point = f"{S}|{side}|{sc.get('key')}|{int(float(sc.get('last_t') or 0))}"
        done = self._thesis_done
        for k in [k for k, v in done.items() if now - float(v[1]) > 86400]:
            done.pop(k, None)
        if point in done:                    # ця точка вже мала тезу — не повторюємо
            return
        px = _px(ctx.get('vw'), ctx.get('rec'))
        th = thesis_new(side, px, plan.get('stop'), now)
        if th is None:                       # немає стопу — тезу перевірити нічим
            self._open_ai(S, ctx, ep, now)
            return
        th['scen'] = ((ctx.get('sc_res') or {}).get('scenario') or {}).get('key')
        th['ctx'] = ctx
        th['point'] = point
        th['k'] = f"{S}|{side}|{int(now)}"
        self._thesis[S] = th
        self._thesis_j.append({'k': th['k'], 'S': S, 'side': side, 'scen': th['scen'],
                               't0': th['t0'], 'px0': th['px0'], 'stop': th['stop'],
                               'risk_pct': th['risk_pct'], 'state': 'wait', 'src': ctx.get('src')})
        self._thesis_j = self._thesis_j[-THESIS_DB_MAX:]
        self._thesis_dirty = True
        self._ai_log(S, 'signal', f"🧠 ШІ {side}: теза — {th['scen'] or ''} @ {px} · стоп "
                     f"{th['stop']} (−{th['risk_pct']}%) · чекаємо підтвердження: відкат ≥ "
                     f"{s.get('thesis_pull_pct', 25)}% ризику без зламу стопу і повернення "
                     f"закриттям 5m (до {s.get('thesis_wait_min', 120)} хв)", side=side)
        _ev(ep, now, 'thesis', side=side, px=px, stop=th['stop'])

    def _thesis_close(self, S, th, state, now, why=''):
        self._thesis.pop(S, None)
        if th.get('point'):
            self._thesis_done[th['point']] = (state, float(now))
        for r in reversed(self._thesis_j):
            if r.get('k') == th.get('k'):
                r.update(state=state, t_end=th.get('t_end') or now, px_end=th.get('px_end'),
                         ext=th.get('ext'), pulled=th.get('pulled'), why=why or None)
                break
        self._thesis_dirty = True

    def _thesis_last_px(self, S):
        with self._pro_lock:
            hit = (self._pro_bars.get(S) or {}).get('5m')
        rows = list(hit[1]) if hit else []
        x = _tb(rows[-1]) if rows else None
        return x[3] if x else None

    def _thesis_tick(self, now: float) -> None:
        """Кожен такт: кожна теза — крок; підтверджена → угода (з повторною перевіркою
        зайнятості й лімітів); журнал тіні — результат обох політик."""
        s = self.ai_settings()
        want = set(self._thesis) | {r['S'] for r in self._thesis_j if not r.get('done')}
        for S in list(want)[:60]:
            try:
                self._pro_fetch_bars(S, '5m', now)
            except Exception:
                pass
        for S, th in list(self._thesis.items()):
            try:
                bars = self.closed_bars(S, '5m', now)
                nt = thesis_step(th, bars, self._thesis_last_px(S), now, s)
            except Exception as e:
                self._stat['last_err'] = f'🧠 теза {S}: {e}'[:200]
                continue
            nt['ctx'] = th.get('ctx')
            self._thesis[S] = nt
            st_ = nt.get('state')
            if st_ == 'wait':
                continue
            side = nt['side']
            if st_ == 'confirmed':
                why = self._thesis_recheck(S, side, s)
                if why:
                    self._thesis_close(S, nt, 'dropped', now, why=why)
                    self._ai_log(S, 'rejected', f"🧠 ШІ {side}: теза підтверджена, але {why}",
                                 side=side)
                    continue
                self._thesis_close(S, nt, 'confirmed', now)
                try:
                    self._open_ai(S, nt['ctx'], self._eps.get(S), now,
                                  px_override=nt.get('px_end'), thesis=nt)
                except Exception as e:
                    self._stat['last_err'] = f'🧠 вхід за тезою {S}: {e}'[:200]
            else:
                self._thesis_close(S, nt, st_, now)
                self._ai_log(S, 'rejected', f"🧠 ШІ {side}: {THESIS_STATE_UA.get(st_, st_)} — "
                             f"угоду НЕ відкрито", side=side)
        for r in self._thesis_j:
            if r.get('done') or r.get('state') == 'wait':
                continue
            try:
                bars = self.closed_bars(r['S'], '5m', now)
                if r.get('imm') is None:
                    r['imm'] = thesis_outcome(r['side'], r['px0'], r['stop'], bars, r['t0'], now)
                if r.get('state') == 'confirmed' and r.get('conf') is None and r.get('px_end'):
                    r['conf'] = thesis_outcome(r['side'], r['px_end'], r['stop'], bars,
                                               r['t_end'], now)
                if r.get('imm') is not None and (r.get('state') != 'confirmed' or r.get('conf') is not None):
                    r['done'] = True
                    self._thesis_dirty = True
                elif now - float(r.get('t0') or now) > THESIS_HORIZON_SEC * 2 + 86400:
                    r['done'] = True           # свічок так і не стало — не рахуємо
                    r['lost'] = True
            except Exception:
                continue
        if getattr(self, '_thesis_dirty', False):
            self._thesis_dirty = False
            try:
                if self.db:
                    self.db.set_setting(THESIS_DB, self._thesis_j[-THESIS_DB_MAX:])
            except Exception:
                pass

    def _thesis_recheck(self, S, side, s) -> str:
        """Перед входом за підтвердженою тезою: ШІ ще увімкнено, монета вільна, ліміт."""
        if not s.get('enabled'):
            return 'ШІ вимкнено'
        if side == 'LONG' and not s.get('allow_long', True) or side == 'SHORT' and not s.get('allow_short', True):
            return 'напрямок вимкнено'
        tm = self._tm_get()
        try:
            if tm is not None and hasattr(tm, 'has_open_position') and tm.has_open_position(S):
                return 'по монеті вже є угода'
            n = len(tm.ai_open_positions()) if tm is not None and hasattr(tm, 'ai_open_positions') else 0
        except Exception:
            n = 0
        if n >= int(s.get('max_open') or 5):
            return f'ліміт угод ШІ ({n})'
        return ''

    def thesis_state(self) -> Dict:
        now = time.time()
        pend = [{'S': S, 'side': t.get('side'), 'scen': t.get('scen'), 't0': t.get('t0'),
                 'px0': t.get('px0'), 'stop': t.get('stop'), 'risk_pct': t.get('risk_pct'),
                 'pulled': t.get('pulled'), 'ext': t.get('ext'), 'age_min': round((now - t['t0']) / 60)}
                for S, t in self._thesis.items()]
        return {'pending': pend, 'stats': self.thesis_learned(),
                'recent': [{k: r.get(k) for k in ('S', 'side', 'scen', 't0', 'state', 'px0', 'px_end',
                                                  'risk_pct', 'imm', 'conf', 'why')}
                           for r in self._thesis_j[-20:]][::-1],
                'active': self._thesis_on(self.ai_settings())}

    def own_spring(self, ev: Dict, meta: Optional[Dict] = None) -> Dict:
        """🪤 30.12 E4 «Spring власної угоди»: угоду бота вибило виносом стопу, а
        закриття 15m повернулось за рівень стопу (`stop_sweep.reclaim_event`) → ШІ
        входить знову в той самий бік. Стоп — під мінімумом виносу − 0.1·ATR, ціль —
        початкова ціль угоди (або 2R). Технічні умови ШІ (головний тумблер, бік,
        ліміт угод, монета вільна) діють; ворота сценаріїв — ні (повернення за рівень
        і є підтвердження). Розмір — як у звичайної угоди ШІ (від стопу)."""
        s = self.settings()
        S = str((ev or {}).get('symbol') or '').upper()
        side = str((ev or {}).get('side') or '').upper()
        if not s.get('e4_own', True):
            return {'ok': False, 'reason': 'E4 для власних угод вимкнено'}
        if not s.get('enabled'):
            return {'ok': False, 'reason': 'ШІ вимкнено'}
        if side not in ('LONG', 'SHORT') or not S:
            return {'ok': False, 'reason': 'невірні параметри'}
        if not s.get('allow_long' if side == 'LONG' else 'allow_short', True):
            return {'ok': False, 'reason': f'{side} для ШІ вимкнено'}
        tm = self._tm_get()
        if tm is None:
            return {'ok': False, 'reason': 'Trade Manager недоступний'}
        try:
            if hasattr(tm, 'has_open_position') and tm.has_open_position(S):
                return {'ok': False, 'reason': 'по монеті вже є угода'}
            if len(tm.ai_open_positions()) >= int(s.get('max_open') or 5):
                return {'ok': False, 'reason': 'ліміт угод ШІ'}
        except Exception:
            pass
        e, st, tg = _f(ev.get('entry')), _f(ev.get('stop')), _f(ev.get('target'))
        if not e or not st or not tg:
            return {'ok': False, 'reason': 'немає рівнів'}
        try:                               # 🧠 досвід виносів (жива тінь + історія бірж)
            ok_, why_ = _mem().sweep_ok(self._mem_learned, ev.get('depth_atr'),
                                        bool(ev.get('closed_beyond', True)))
        except Exception:
            ok_, why_ = True, ''
        if not ok_:
            self._ai_log(S, 'rejected', f"🪤 E4 {side}: повторний вхід не відкрито — {why_}", side=side)
            return {'ok': False, 'reason': why_}
        risk = abs(e - st) / e * 100.0
        plan = {'stop': st, 'target': tg, 'risk_pct': round(risk, 4),
                'reward_pct': round(abs(tg - e) / e * 100.0, 4),
                'stop_label': f"E4 · під виносом ({ev.get('depth_atr')}×ATR)", 'stop_src': 'sweep'}
        txt = (f"🪤 E4 «Spring власної угоди» {side}: угоду вибило виносом стопу, закриття 15m "
               f"повернулось за рівень · вхід {e} · стоп {st} (−{risk:.2f}%) · ціль {tg}"
               f" · попередня: {(meta or {}).get('opened_by') or (meta or {}).get('src') or '—'}")
        self._ai_log(S, 'signal', txt, side=side, ai_scenario='E4', ai_plan=plan)
        try:
            res = tm.ai_open(S, side, plan=plan, book=s.get('book') or 'auto',
                             sl_fallback_pct=s.get('sl_fallback_pct'), scenario='E4',
                             scenario_name='🪤 Spring власної угоди',
                             risk=({'ref_pct': s.get('risk_ref_pct', 2.0),
                                    'liq_share': s.get('liq_share', 0.8)}
                                   if s.get('risk_sizing') else None),
                             entry={'own_spring': dict(ev), 'prev': dict(meta or {}), 'plan_final': plan})
        except Exception as ex:
            res = {'ok': False, 'reason': f'помилка відкриття: {ex}'}
        if not (res or {}).get('ok'):
            self._ai_log(S, 'rejected', f"🪤 E4 {side}: угоду НЕ відкрито — {(res or {}).get('reason')}",
                         side=side)
        else:
            self._stat['e4_own'] = int(self._stat.get('e4_own') or 0) + 1
        return res or {'ok': False}

    def _open_ai(self, S, ctx, ep, now, px_override=None, thesis=None):
        """🤖 Відкриття угоди ШІ за зібраним контекстом (одразу або після
        підтвердження тези). Ті самі кроки, що й раніше: лог сигналу, ai_open,
        облік епізоду."""
        s = self.ai_settings()
        side, sc_res, rec, vw = ctx['side'], ctx['sc_res'], ctx['rec'], ctx['vw']
        brain, feat, sim, anti_sim = ctx['brain'], ctx['feat'], ctx['sim'], ctx['anti_sim']
        eb, kn, mem_notes, v5 = ctx['eb'], ctx['kn'], ctx['mem_notes'], ctx['v5']
        discharge, rdy, banner, src = ctx['discharge'], ctx['rdy'], ctx['banner'], ctx['src']
        professional, pro_side, sl_on = ctx['professional'], ctx['pro_side'], ctx['sl_on']
        tm = self._tm_get()
        if tm is None or not hasattr(tm, 'ai_open'):
            self._stat['last_err'] = 'Trade Manager без ai_open'
            return
        if ep is None:
            ep = {}
        tr = ep.setdefault('ai_tries', {}).get(side) or [0, 0]
        ep['ai_tries'][side] = [tr[0] + 1, int(now)]
        px = px_override or _px(vw, rec)
        pro_compact = self._pro_compact(professional)
        bm = _sib('ai_brain')
        plan = brain.get('plan') or {}
        if s.get('etalon_enabled'):
            plan = etalon_plan(plan, side, eb) or plan      # 🎯 ціль — з досвіду
        scen = sc_res.get('scenario') or {}
        head = (f"Сигнал ШІ {side} · 🧩 {sc_res.get('scenario_text') or ''} · "
                f"заряд Пружини {rec.get('charge')} · 🧠 {bm.checks_text(brain)}")
        if plan:
            head += (f" · план: стоп {plan.get('stop')} (−{plan.get('risk_pct')}%, {plan.get('stop_label') or 'план'}) · ціль "
                     f"{plan.get('target')} (+{plan.get('reward_pct')}%) · R {plan.get('net_rr')}")
        head += f" · впевненість {brain.get('confidence')}"
        _cx = self.pre_context(S, side, now)
        if _cx:
            head += f" · 🧭 {_cx.get('text')}"
        if thesis:
            head += ' · ' + thesis_text(thesis)
        if v5 and v5.get('state') == 'ok':
            head += f" · {v5.get('why')}"
        if mem_notes:
            head += ' · ' + ' · '.join(t_ for _, t_ in mem_notes[:4])
            for c_, _t in mem_notes:
                self._mem_ovr[c_] = self._mem_ovr.get(c_, 0) + 1
        if kn and kn.get('ok'):
            head += f" · 🧠 k-NN: ✅ {round((kn.get('p_win') or 0) * 100)}% · {kn.get('exp_r')}R"
        if eb:
            head += (f" · 🏆🧠 мозок еталонів: {eb.get('reason')}"
                     + (f" · ціль з досвіду {eb.get('tp_r')}R" if plan.get('target_src') == 'etalon' else ''))
        elif sim is not None:
            head += f" · 🏆 схожість на еталони {sim:.2f} (база {len(self._etalon)})"
        self._ai_log(S, 'signal', head, side=side, ai_score=sc_res['score'],
                     ai_parts=sc_res['parts'], ai_scenario=scen.get('key'),
                     ai_plan=plan or None, ai_confidence=brain.get('confidence'),
                     ai_sim=sim, professional_quality=pro_side.get('quality'))
        res = None
        _book, _book_why = ai_book_for_src(s, src or (ep or {}).get('src'))
        if _book_why:
            self._ai_log(S, 'signal', f"🤖 ШІ {side}: {_book_why}", side=side)
        try:
            res = tm.ai_open(S, side, plan=plan or None, book=_book,
                             sl_fallback_pct=s.get('sl_fallback_pct'), place_sl=sl_on,
                             feat=feat, scenario=scen.get('key'),
                             risk=({'ref_pct': s.get('risk_ref_pct', 2.0),
                                    'liq_share': s.get('liq_share', 0.8)}
                                   if s.get('risk_sizing') else None),
                             scenario_name=scen.get('name'), context=pro_compact or {},
                             entry={**ai_entry_snapshot(side, sc_res, rec, brain, sim, px, now,
                                                        self.anomaly_dir(S), anti_sim),
                                    'etalon': {k: (eb or {}).get(k) for k in
                                               ('mature', 'verdict', 'p_good', 'exp_r', 'tp_r', 'reason')},
                                    'plan_final': plan or None,
                                    'memory': {'notes': [t_ for _, t_ in (mem_notes or [])],
                                               'knn': kn or None,
                                               'verdict': _mem().brain_verdict(kn, s)},
                                    'discharge': discharge, 'rdy': rdy, 'banner': banner,
                                    'vob5': v5, 'thesis': thesis_slim(thesis),
                                    'src': ('scan' if (src or (ep or {}).get('src')) == 'scan' else 'wl'),
                                    'context': self.pre_context(S, side, now)})
        except Exception as e:
            res = {'ok': False, 'reason': f'помилка відкриття: {e}'}
            self._stat['last_err'] = f'ai_open {S}: {e}'[:200]
        ok = bool((res or {}).get('ok'))
        if not ok:
            self._ai_log(S, 'rejected', f"🤖 ШІ {side}: угоду НЕ відкрито — {(res or {}).get('reason')}",
                         side=side)
            _ev(ep, now, 'signal_rejected', side=side, score=sc_res['score'],
                reason=(res or {}).get('reason'))
            return
        _cw = (self.__dict__.get('_ctxw') or {}).get(S)
        if _cw and _cw.get('side') == side:       # ⏳ точка дочекалась контексту
            self._stat['ctx_wait_open'] = int(self._stat.get('ctx_wait_open') or 0) + 1
            try:
                self._cw_shadow_open(S, _cw, px, now)
            except Exception:
                pass
            self._ctxw_drop(S, 'відкрито', now, log=False)
        self._ai_opens = [t for t in self._ai_opens if now - t < OPEN_WINDOW_SEC] + [now]
        self._ai_open_sides = [x for x in (getattr(self, '_ai_open_sides', None) or [])
                               if now - float(x[0]) < 4 * 3600] + [[now, side]]
        self._ai_last[S] = [side, now]
        ep['signal'] = {'t': int(now), 'side': side, 'px': px, 'score': sc_res['score'],
                        'parts': sc_res['parts'], 'result': (res or {}).get('mode'), 'own': True,
                        'scenario': scen.get('key'), 'scenario_name': scen.get('name'),
                        'professional': pro_compact, 'feat': feat, 'sim': sim, 'anti_sim': anti_sim,
                        'etalon': {k: (eb or {}).get(k) for k in ('mature', 'verdict', 'p_good', 'exp_r', 'tp_r')},
                        'brain': {'checks': brain.get('checks'), 'plan': plan or None,
                                  'confidence': brain.get('confidence'),
                                  'strict': brain.get('strict'), 'context': brain.get('context')}}
        _ev(ep, now, 'signal', side=side, px=px, score=sc_res['score'])
        self._stat['signals'] += 1
        self._dirty = True

    # ── 🏆 ЕТАЛОН ──────────────────────────────────────────────────────────
    def _load_etalon(self):
        for key, attr in ((ETALON_DB, '_etalon'), (ETALON_ANTI_DB, '_anti')):
            try:
                raw = self.db.get_setting(key, None) if self.db else None
                if isinstance(raw, str):
                    raw = json.loads(raw)
                if isinstance(raw, list):
                    setattr(self, attr, [e for e in raw if isinstance(e, dict) and e.get('feat')][-ETALON_MAX:])
            except Exception:
                setattr(self, attr, [])

    def etalon_consider(self, closed: Dict) -> bool:
        """Закрита угода ШІ: відмінна → у базу еталонів, невдала → в антибазу
        (контраст для навчання). У запис іде все корисне: вхід, план, шлях,
        вихід, події, уроки."""
        s = self.ai_settings()
        if not s.get('etalon_enabled'):
            return False
        if etalon_excellent(closed, s):
            attr, key, kind = '_etalon', ETALON_DB, 'good'
        elif etalon_failed(closed):
            attr, key, kind = '_anti', ETALON_ANTI_DB, 'bad'
        else:
            return False
        rec = etalon_record(closed)
        with self._lock:
            cur = getattr(self, attr)
            k2 = (rec['sym'], rec['t'])
            if any((e.get('sym'), e.get('t')) == k2 for e in cur):
                return False
            cur = cur + [rec]
            if len(cur) > ETALON_MAX:           # переповнено → геть найслабший, а не найстаріший
                qk = 'good' if kind == 'good' else 'bad'
                worst = min(range(len(cur)), key=lambda i: (etalon_quality(cur[i], qk),
                                                            float(cur[i].get('t') or 0)))
                cur.pop(worst)
            setattr(self, attr, cur)
            base = list(cur)
            added = any(e is rec for e in cur)
        try:
            if self.db:
                self.db.set_setting(key, base)
        except Exception:
            pass
        if not added:                           # новий запис слабший за всю повну базу
            return False
        res = f"результат {rec['pnl']}%" + (f" · {rec['r']}R" if rec['r'] is not None else '')
        if kind == 'good':
            msg = f"🏆 ШІ: угоду {rec['side']} додано в еталони ({res}) — база {len(base)}"
        else:
            msg = f"❌ ШІ: невдалу угоду {rec['side']} додано в антибазу ({res}) — база {len(base)}"
        if rec.get('lessons'):
            msg += ' · уроки: ' + '; '.join(rec['lessons'][:3])
        self._ai_log(rec['sym'], 'signal', msg, side=rec['side'])
        return True

    def etalon_state(self) -> Dict:
        base = list(self._etalon)
        rs = [e.get('r') for e in base if isinstance(e.get('r'), (int, float))]
        by_sc: Dict[str, int] = {}
        for e in base:
            by_sc[e.get('scen') or '?'] = by_sc.get(e.get('scen') or '?', 0) + 1
        anti = list(self._anti)
        caps = [e.get('capture') for e in base if isinstance(e.get('capture'), (int, float))]
        return {'n': len(base), 'min_n': ETALON_MIN_N, 'active': len(base) >= ETALON_MIN_N,
                'anti_n': len(anti), 'contrast': len(base) >= ETALON_MIN_N and len(anti) >= ETALON_MIN_N,
                'mature': len(base) >= ETALON_MATURE_GOOD and len(anti) >= ETALON_MATURE_ANTI,
                'need_good': ETALON_MATURE_GOOD, 'need_anti': ETALON_MATURE_ANTI,
                'avg_capture': round(sum(caps) / len(caps), 2) if caps else None,
                'anti_last': [{k: e.get(k) for k in ('sym', 'side', 'r', 'pnl', 'scen', 't')}
                              for e in anti[-5:][::-1]],
                'avg_r': round(sum(rs) / len(rs), 2) if rs else None,
                'long': sum(1 for e in base if e.get('side') == 'LONG'),
                'short': sum(1 for e in base if e.get('side') == 'SHORT'),
                'by_scenario': by_sc,
                'last': [{k: e.get(k) for k in ('sym', 'side', 'r', 'pnl', 'scen', 't', 'capture', 'lessons')}
                         for e in base[-8:][::-1]]}

    def etalon_clear(self) -> int:
        n = len(self._etalon) + len(self._anti)
        self._etalon, self._anti = [], []
        try:
            if self.db:
                self.db.set_setting(ETALON_DB, [])
                self.db.set_setting(ETALON_ANTI_DB, [])
        except Exception:
            pass
        return n

    # ── 🎯 ВИБІР ШІ ДЛЯ «Рекомендовані ботом» ──────────────────────────────
    def recommend(self) -> Dict[str, Dict]:
        """{S: {side, ready, rank, scenario, sim, confidence, plan}} — ТІ САМІ
        рішення, за якими ШІ відкриває свої угоди (лише памʼять)."""
        with self._lock:
            view = dict(self._view)
        out = {}
        for S, v in view.items():
            p = v.get('pick') or {}
            sc = p.get('scenario') or {}
            b = v.get('brain') or {}
            out[S] = {'side': p.get('side'), 'ready': bool(v.get('ready')), 'src': v.get('src'),
                      'rank': v.get('rank'), 'sim': v.get('sim'),
                      'etalon': {k: (v.get('etalon') or {}).get(k) for k in
                                 ('mature', 'verdict', 'p_good', 'exp_r', 'tp_r', 'reason')},
                      'scenario': sc.get('key'), 'scenario_name': sc.get('name'),
                      'stage': f"{sc.get('done') or 0}/{sc.get('total') or 0}" if sc else None,
                      'confidence': b.get('confidence'),
                      'plan': etalon_plan(b.get('plan'), p.get('side') or '', v.get('etalon')) or b.get('plan')}
        return out

    # ── 🧹 АВТООЧИСТКА ТАБЛИЦЬ НАВЧАННЯ ────────────────────────────────────
    def _quality_plan(self) -> Dict:
        """🏷 Позначення на видалення ЗА ЯКІСТЮ (а не за датою): еталони,
        антибаза, дослідження угод ШІ, епізоди із сигналом."""
        plan = {'etalon': [], 'anti': [], 'research': [], 'episodes': [], 'list': []}
        for attr, kind, key in (('_etalon', 'good', 'etalon'), ('_anti', 'bad', 'anti')):
            base = list(getattr(self, attr))
            for i, why in etalon_prune_plan(base, kind):
                e = base[i]
                plan[key].append((e.get('sym'), e.get('t')))
                plan['list'].append({'kind': key, 'sym': e.get('sym'), 'side': e.get('side'),
                                     'r': e.get('r'), 'pnl': e.get('pnl'), 'why': why})
        if self.db and hasattr(self.db, 'ai_learning_brief'):
            try:
                brief = self.db.ai_learning_brief() or {}
            except Exception:
                brief = {}
            prot = {(e.get('sym'), int(float(e.get('t') or 0)))
                    for e in list(self._etalon) + list(self._anti)}
            plan['research'] = learning_prune_plan(brief.get('research') or [], 'research',
                                                   RESEARCH_AI_KEEP, prot)
            plan['episodes'] = learning_prune_plan(brief.get('episodes') or [], 'episodes',
                                                   EPISODE_SIG_KEEP)
        return plan

    def _apply_quality_plan(self, plan: Dict) -> Dict:
        out = {'etalon': 0, 'research': 0, 'episodes': 0}
        for attr, key, dbk in (('_etalon', 'etalon', ETALON_DB), ('_anti', 'anti', ETALON_ANTI_DB)):
            drop = set(plan.get(key) or ())
            if not drop:
                continue
            with self._lock:
                cur = list(getattr(self, attr))
                keep = [e for e in cur if (e.get('sym'), e.get('t')) not in drop]
                setattr(self, attr, keep)
            out['etalon'] += len(cur) - len(keep)
            try:
                if self.db:
                    self.db.set_setting(dbk, keep)
            except Exception:
                pass
        if (plan.get('research') or plan.get('episodes')) and hasattr(self.db, 'delete_learning_ids'):
            try:
                r = self.db.delete_learning_ids(plan.get('research') or (), plan.get('episodes') or ()) or {}
                out['research'] += int(r.get('research') or 0)
                out['episodes'] += int(r.get('episodes') or 0)
            except Exception as e:
                print(f'[AI] 🧹 delete_learning_ids: {e}')
        return out

    @staticmethod
    def _plan_counts(plan: Dict) -> Dict:
        return {'etalon': len(plan.get('etalon') or ()) + len(plan.get('anti') or ()),
                'research_q': len(plan.get('research') or ()),
                'episodes_q': len(plan.get('episodes') or ())}

    def _cleanup(self, now: float, force: bool = False) -> Optional[Dict]:
        """🧹 Прибрати з таблиць навчання те, що лише заважає (вимоги 22.11).
        Раз на годину — ПОЗНАЧЕННЯ: мозок оцінює ВСІ результати й позначає
        найгірші та дублі (видно в панелі ШІ); раз на 6 год — видалення
        позначеного. Результати не видаляються за датою — лише за якістю."""
        if not force and not self.ai_settings().get('cleanup_enabled'):
            return None
        if not self.db or not hasattr(self.db, 'cleanup_ai_learning'):
            return None
        if not force and now - self._cleanup_at < CLEANUP_EVERY_SEC:
            if now - float((self._cleanup_mark or {}).get('at') or 0) >= CLEANUP_MARK_SEC:
                try:
                    m = self.db.cleanup_ai_learning(now + (CLEANUP_EVERY_SEC - (now - self._cleanup_at)),
                                                    dry=True, **CLEANUP_RULES) or {}
                except TypeError:
                    m = {}
                plan = self._quality_plan()
                pc = self._plan_counts(plan)
                m['etalon'] = pc['etalon']
                m['research'] = int(m.get('research') or 0) + pc['research_q']
                m['episodes'] = int(m.get('episodes') or 0) + pc['episodes_q']
                self._cleanup_mark = {'at': int(now), 'next_at': int(self._cleanup_at + CLEANUP_EVERY_SEC),
                                      'list': plan['list'][:12], **m}
            return None
        self._cleanup_at = now
        try:
            res = self.db.cleanup_ai_learning(now, **CLEANUP_RULES) or {}
        except TypeError:                       # старіший шар БД без нових правил
            res = self.db.cleanup_ai_learning(now) or {}
        q = self._apply_quality_plan(self._quality_plan())
        res['etalon'] = q['etalon']
        res['research'] = int(res.get('research') or 0) + q['research']
        res['episodes'] = int(res.get('episodes') or 0) + q['episodes']
        self._cleanup_stat = {'at': int(now), **res}
        self._cleanup_mark = {'at': int(now), 'next_at': int(now + CLEANUP_EVERY_SEC),
                              'episodes': 0, 'anomalies': 0, 'research': 0, 'etalon': 0, 'list': []}
        if any(v for k, v in res.items() if k != 'list'):
            print(f'[AI] 🧹 очистка таблиць навчання: {res}')
            self._ai_log('', 'signal', '🧹 ШІ: очистка навчання — видалено найгірше й службове: '
                         + ', '.join(f'{k} {v}' for k, v in res.items() if v))
        return res

    def _anom_personal(self, subs, scored, lives, anoms, now) -> int:
        """⚠ Особисті сповіщення: монета з підписки, сценарій входу ГОТОВИЙ →
        одне повідомлення підписникам (той самий сценарій не повторюється,
        монета+бік — не частіше раз на `ANOM_SUB_COOLDOWN`)."""
        sent = 0
        for k in [k for k, t in self._anom_sent.items() if now - t > ANOM_SENT_KEEP]:
            self._anom_sent.pop(k, None)
        subset = set(subs)
        # ⚠ позначки на графіку (24.11): той самий сигнал фіксуємо для ВСІХ
        # монет, які веде рушій (Пружини + підписки + графіки кабінету),
        # а надсилаємо / будимо / торгуємо — лише по монетах підписок.
        for S in list(dict.fromkeys(list(subs) + list(scored))):
            if S in scored:
                el, es, rec, vw = scored[S]
            else:
                rec, vw = lives.get(S) or (None, None)
                rec = rec or {}
                al = anoms.get(S) or []
                if not al:
                    continue
                lv, ch = scanner_context(self._scn(), S)
                charged = rec.get('state') == 'charged'
                _d1 = self.dis_1h(S, now, _px(vw, rec))
                _cs = (self._eps.get(S) or {}).get('started_at')
                el = entry_score('LONG', rec, vw, al, now, self._cal, lv, ch, charged, _d1, _cs)
                es = entry_score('SHORT', rec, vw, al, now, self._cal, lv, ch, charged, _d1, _cs)
            adir = self.anomaly_dir(S)
            side, r = anom_pick(el, es, adir)
            if not side:
                continue
            sc = r.get('scenario') or {}
            px = _px(vw, rec)
            try:
                self._anom_mark(S, side, r, px, adir, now)
            except Exception as e:
                self._stat['last_err'] = f'⚠ позначка {S}: {e}'[:200]
            if S not in subset:
                continue
            key = f"{S}|{side}|{sc.get('key')}|{int(float(sc.get('last_t') or 0))}"
            if key in self._anom_sent:
                continue
            self._anom_sent[key] = now
            self._dirty = True
            # ⏰ будильник (вимога 18.11): той самий сигнал — на КОЖЕН новий
            # сценарій (дія ідемпотентна: усе вже в потрібному стані → тиша).
            try:
                self._anom_alarm(S, side, sc.get('name') or '', px, now)
            except Exception as e:
                self._stat['last_err'] = f'⚠ будильник {S}: {e}'[:200]
            if now - self._anom_last.get(f'{S}|{side}', 0) < ANOM_SUB_COOLDOWN:
                continue
            # два формати (24.11): кожен підписник отримує обраний у кабінеті
            text = {'short': anom_tg_short(S, side, r, px),
                    'full': anom_tg_text(S, side, r, px, adir)}
            try:
                ok, bad = self._anom_send(S, text)
            except Exception as e:
                ok, bad = 0, 1
                self._stat['last_err'] = f'⚠ TG {S}: {e}'[:200]
            if not ok and not bad:
                continue                  # підписників немає (монета лише будильника)
            self._anom_last[f'{S}|{side}'] = now
            if ok:
                sent += 1
                self._stat['anom_sent'] = self._stat.get('anom_sent', 0) + ok
            try:
                from detection.activity_log import log_activity
                log_activity(S, 'signal', f"⚠ Аномалії обсягу {side} · {sc.get('name') or ''} · "
                             f"👤 особисто: {ok}" + (f' · не доставлено {bad}' if bad else ''),
                             side=side, source='ANOM')
            except Exception:
                pass
        return sent

    def _anom_mark(self, S, side, r, px, adir, now) -> bool:
        """⚠ Запамʼятати сигнал «Аномалії обсягу» для графіка кабінету (24.11).
        Один запис на сценарій (бік · ключ · час останньої реакції)."""
        sc = (r or {}).get('scenario') or {}
        t = int(float(sc.get('last_t') or now))
        key = f"{side}|{sc.get('key')}|{t}"
        lst = self._anom_marks.setdefault(S, [])
        if any(m.get('k') == key for m in lst):
            return False
        lst.append({'k': key, 't': t, 'at': int(now), 'side': side, 'key': sc.get('key'),
                    'name': sc.get('name') or '', 'px': px, 'score': (r or {}).get('score'),
                    'stages': [str(x.get('label') or '') for x in (sc.get('stages') or [])
                               if x.get('done')][:6],
                    'adir': (adir or {}).get('dir') if (adir or {}).get('state') == 'dir' else None})
        lst.sort(key=lambda m: m.get('t') or 0)
        cut = now - ANOM_MARK_KEEP
        self._anom_marks[S] = [m for m in lst if (m.get('t') or 0) >= cut][-ANOM_MARK_MAX:]
        if len(self._anom_marks) > ANOM_MARK_COINS:
            old = sorted(self._anom_marks, key=lambda k: max([m.get('t') or 0 for m in self._anom_marks[k]] or [0]))
            for k in old[:len(self._anom_marks) - ANOM_MARK_COINS]:
                self._anom_marks.pop(k, None)
        self._dirty = True
        return True

    def anom_marks(self, symbol: str) -> List[Dict]:
        """⚠ Позначки сигналів по монеті (лише памʼять, для графіка кабінету)."""
        cut = self._clock() - ANOM_MARK_KEEP
        return [dict(m) for m in (self._anom_marks.get(str(symbol or '').upper()) or [])
                if (m.get('t') or 0) >= cut]

    def _close_episode(self, S, ep, now, why):
        self._eps.pop(S, None)
        ep['ended_at'] = int(now)
        ep['end_reason'] = why
        out = episode_outcome(ep)
        try:
            if self.db and hasattr(self.db, 'archive_ai_episode'):
                self.db.archive_ai_episode(ep, out)
        except Exception as e:
            self._stat['last_err'] = f'архів {S}: {e}'[:200]
        self._stat['episodes_closed'] += 1
        self._dirty = True

    # ── 🧠 ШІ: пам'ять випадків (06.12) ──
    def _mem_on(self, s: Optional[Dict] = None) -> bool:
        return bool((s or self.ai_settings()).get('brain_mode', True))

    BANNERS_TTL = 60.0

    def _banners_snap(self, S, now: Optional[float] = None) -> Optional[Dict]:
        """🧭 30.12: знімок УСІХ 14 банерів для монети (той самий `_banners_now`, що
        знімок угоди на відкритті). Кеш хвилину. Лише читання."""
        now = self._clock() if now is None else now
        S = str(S or '').upper()
        cache = self.__dict__.setdefault('_bn_cache', {})
        hit = cache.get(S)
        if hit and now - hit[0] < self.BANNERS_TTL:
            return hit[1]
        snap = None
        try:
            tm = self._tm_get()
            if tm is not None and hasattr(tm, '_banners_now'):
                snap = tm._banners_now(S, self.decision_for(S, now))
        except Exception:
            snap = None
        if len(cache) > 300:
            cache.clear()
        cache[S] = (now, snap)
        return snap

    def _ctx_feat(self, S, side, scen, now, vob_side=None, trig_side=None) -> Dict:
        """🧠 30.12: ознаки ПОВНОЇ картини точки входу для ШІ: Decision ·
        контекст до сигналу (3 показники) · рух BTC · READINESS · 14 банерів ·
        останній VOB 5m · бік перевернуто за VOB 5m · сценарій. Помилка → {}."""
        try:
            cx = self.pre_context(S, side, now)
        except Exception:
            cx = None
        try:
            dv = dec_view(self.decision_for(S, now))
        except Exception:
            dv = None
        try:
            bm = self.btc_move(now)
        except Exception:
            bm = None
        try:
            bn = self._banners_snap(S, now)
        except Exception:
            bn = None
        flip = (str(side).upper() != str(trig_side).upper()) if trig_side else None
        try:
            return _mem().ctx_feat(side, scen, dv['side'] if dv else None, dv['p'] if dv else None,
                                   (cx or {}).get('n'), (cx or {}).get('parts'), bm,
                                   self.readiness_banner(), vob_side=vob_side, flip=flip,
                                   banners=bn)
        except Exception:
            return {}

    def _lead_lv(self, S, side, now, decided) -> Optional[str]:
        """Рішення правил і ШІ для точки ('o|b' …) — лише коли ворота
        справді рахувались цим тактом для цього боку. ЧИСТА над памʼяттю."""
        if not decided:
            return None
        x = (self.__dict__.get('_lead_last') or {}).get(str(S or '').upper())
        if not x or x.get('side') != str(side).upper() or now - float(x.get('t') or 0) > 5:
            return None
        return ('o' if not x.get('rule') else 'b') + '|' + ('o' if not x.get('lead') else 'b')

    def _flip_choice(self, S, tb, nb, rec, now, s, vside) -> tuple:
        """📦 30.12 Перевертати бік за останнім VOB 5m чи ні. → (лишити сценарний бік?, примітка).
        ШІ веде → бік, де досвід кращий (лише коли він «брати»); інакше —
        правило: Decision ≥ dec_against_min за сценарієм → не перевертаємо."""
        m = _mem()
        ts, fs = tb.get('side'), nb.get('side')
        if m.lead_active(s.get('brain_lead') or 'auto', self._mem_learned) and self._mem_on(s):
            def _v(x, flip):
                f = entry_features(x['side'], x, rec, None)
                f.update(self._ctx_feat(S, x['side'], (x.get('scenario') or {}).get('key'),
                                        now, vside, ts))
                return m.brain_verdict(self._knn(f, x['side']), s)
            vt, vf = _v(tb, False), _v(nb, True)
            ok_t, ok_f = vt.get('verdict') == 'take', vf.get('verdict') == 'take'
            if ok_t or ok_f:
                rt, rf = float(vt.get('exp_r') or -9), float(vf.get('exp_r') or -9)
                keep = ok_t and (not ok_f or rt >= rf)
                return keep, (f"🧠 ШІ: {ts if keep else fs} — досвід кращий "
                              f"({ts} {rt:+.2f}R · {fs} {rf:+.2f}R)")
        if s.get('flip_dec_guard', True):
            try:
                dv = dec_view(self.decision_for(S, now))
            except Exception:
                dv = None
            mn = float(s.get('dec_against_min', 65))
            if dv and dv['side'] == ts and dv['p'] >= mn:
                return True, (f"📦 VOB 5m {vside}, але Decision {ts} {dv['p']:.0f}% (≥ {mn:.0f}%) — "
                              f"бік не перевертаємо")
        return False, None

    def _mem_put(self, case: Optional[Dict]) -> None:
        if case and case.get('key'):
            self._mem_q.append(case)
            if len(self._mem_q) > 4000:          # БД лягла — не тримаємо безмежно
                self._mem_q = self._mem_q[-4000:]

    def _mem_ctx(self, S, x, rec, vw, bc, ds, anoms, pro, banner=None, conflict=False) -> Dict:
        """Усе, що бачив бот у момент точки входу (для пам'яті)."""
        def _sc(d):
            return {k: v for k, v in (d or {}).items()
                    if isinstance(v, (int, float, str, bool)) or v is None}
        sc = x.get('scenario') or {}
        out = {'score': x.get('score'), 'parts': x.get('parts'), 'veto': x.get('veto'),
               'started': x.get('started'), 'flow_notes': (x.get('flow_notes') or [])[:8],
               'scenario': {k: sc.get(k) for k in ('key', 'name', 'done', 'total', 'ready', 'stale',
                                                   'broken', 'last_t', 'last_px', 'stages')},
               'spring': _sc(rec), 'live': _sc(vw),
               'brain': {k: (bc or {}).get(k) for k in ('ok', 'reason', 'checks', 'plan', 'confidence',
                                                        'conf_raw', 'conf_learn', 'strict', 'context')},
               'discharge': ds, 'adir': self.anomaly_dir(S) if hasattr(self, 'anomaly_dir') else None,
               # 🧭 07.12: банери в момент точки (аналітика воріт за банерами)
               'banner': dict(banner) if isinstance(banner, dict) else None,
               'banner_align': _sl_banner_align(x.get('side'), banner),
               'conflict': bool(conflict),
               'anoms': [{k: a.get(k) for k in ('ts', 'tf', 'kind', 'hint', 'bar_dir', 'rv', 'buy_share',
                                                'price', 'bar_chg', 'pre_chg', 'o1', 'o4', 'o8')}
                         for a in (anoms or [])[:40]]}
        try:
            out['pro'] = self._pro_compact(pro) if pro else None
        except Exception:
            out['pro'] = None
        return out

    MEM_PULL_SEC = 300.0

    def _mem_shadow_pull(self, now: float, force: bool = False) -> int:
        """📥 30.12: УСІ тіні бота → пам'ять ШІ: 🧠 теза, 🧪 тінь виходів
        (кожна закрита угода бота), 💰 Funding-монітор, 🎢 Фаза імпульсу,
        🧭 точність напрямку Пружини. Раз на 5 хв, лише завершені записи, кожен —
        один раз (ключ стабільний, запис — «оновити або вставити»)."""
        if not force and now - float(getattr(self, '_mem_pull_at', 0) or 0) < self.MEM_PULL_SEC:
            return 0
        self._mem_pull_at = now
        m = _mem()
        if not hasattr(m, 'shadow_case'):
            return 0
        sent = self.__dict__.setdefault('_mem_pulled', set())
        if len(sent) > 60000:
            sent.clear()
        srcs = [('thesis', list(getattr(self, '_thesis_j', []) or []))]
        import sys as _sys
        for mod, getter, kind, attr in (('detection.trade_manager', 'get_trade_manager', 'xsh', None),
                                        ('detection.funding_watch', 'get_funding_watch', 'fund', '_shadow'),
                                        ('detection.pump_phase', 'get_pump_radar', 'pump', '_log')):
            try:
                md = _sys.modules.get(mod)
                obj = getattr(md, getter)() if md is not None else None
                if obj is None:
                    continue
                if kind == 'xsh':
                    rows = list(((obj._xsh_store() if hasattr(obj, '_xsh_store') else {}) or {})
                                .get('journal') or [])
                else:
                    rows = list(getattr(obj, attr, None) or [])
                srcs.append((kind, rows))
            except Exception:
                continue
        try:                                   # 🪤 30.12: тінь виносу стопу
            md = _sys.modules.get('detection.trade_manager')
            tmo = md.get_trade_manager() if md is not None else None
            if tmo is not None and hasattr(tmo, '_swp_store'):
                swm = _sib('stop_sweep')
                for r in list(tmo._swp_store().get('journal') or []):
                    c = swm.memory_case(r)
                    if c and c['key'] not in sent:
                        sent.add(c['key'])
                        self._mem_put(c)
        except Exception:
            pass
        try:
            sd = _sys.modules.get('detection.spring_dirstat')
            if sd is not None:
                srcs.append(('sdir', list((getattr(sd, '_ST', {}) or {}).get('done') or [])))
        except Exception:
            pass
        n = 0
        for kind, rows in srcs:
            for r in rows:
                try:
                    c = m.shadow_case(kind, r)
                except Exception:
                    c = None
                if c and c['key'] not in sent:
                    sent.add(c['key'])
                    self._mem_put(c)
                    n += 1
        return n

    def _mem_flush(self) -> None:
        if not self._mem_q or not self.db or not hasattr(self.db, 'ai_memory_write'):
            return
        q, self._mem_q = self._mem_q, []
        for i in range(0, len(q), 300):
            try:
                if not self.db.ai_memory_write(q[i:i + 300]):
                    self._mem_q = q[i:] + self._mem_q        # повтор наступного такту
                    break
            except Exception as e:
                self._stat['last_err'] = f"🧠 пам'ять: {e}"[:200]
                self._mem_q = q[i:] + self._mem_q
                break

    def _mem_shadow_sync(self) -> int:
        """📥 Разово на старті: усі ЗАВЕРШЕНІ записи тіньових журналів → пам'ять
        (upsert за ключем — дублів немає; входи / виходи — лише результат)."""
        if getattr(self, '_mem_synced', False):
            return 0
        self._mem_synced = True
        m, n = _mem(), 0
        for rows, fn in ((self._dis_shadow, m.case_from_dis),
                         (getattr(self, '_sl_ovob', []), m.case_from_ovob),
                         (getattr(self, '_sl_sls', []), m.case_from_sls)):
            for r in list(rows or []):
                c = fn(r)
                if c:
                    self._mem_put(c); n += 1
        for rows, pre in ((self._sl_entries, 'e|'), (self._sl_exits, 'x|')):
            for r in list(rows or []):
                if r.get('done') and r.get('res') and r.get('k'):
                    self._mem_put({'key': pre + str(r['k'])[:110], 'update_only': True, 'done': True,
                                   'res': r.get('res'), 'r': r.get('r') if pre == 'e|' else None,
                                   'mfe': r.get('mfe'), 'mae': r.get('mae')})
                    n += 1
        return n

    def loss_close_ok(self, verdict: str) -> tuple:
        """🛑 Мʼякий вихід у мінусі — чи дозволяє ШІ (пам'ять)."""
        if not self._mem_on():
            return False, ''
        try:
            return _mem().loss_close_ok(self._mem_learned, verdict)
        except Exception:
            return False, ''

    def _mem_learn(self, now: float, force: bool = False) -> Dict:
        try:
            self._mem_shadow_sync()
        except Exception:
            pass
        if not force and now - self._mem_at < SL_LEARN_SEC:
            return self._mem_learned
        self._mem_at = now
        if not self.db or not hasattr(self.db, 'ai_memory_slim'):
            return self._mem_learned
        m = _mem()
        if force:                       # тести / ручний запуск — синхронно
            self._mem_learn_run(now)
        else:
            # 07.12: до 300 000 випадків — у ФОНОВОМУ потоці, такт ШІ не чекає
            th = getattr(self, '_mem_th', None)
            if th is None or not th.is_alive():
                self._mem_th = threading.Thread(target=self._mem_learn_run, args=(now,),
                                                name='ai-mem-learn', daemon=True)
                self._mem_th.start()
        if now - self._mem_prune_at >= 3600 and hasattr(self.db, 'ai_memory_brief'):
            self._mem_prune_at = now
            try:
                sz = int((self._mem_sz or {}).get('bytes') or 0)
                mx = int(m.MEM_MAX_MB * 1048576)
                if sz > mx:
                    ids = m.prune_plan(self.db.ai_memory_brief(), sz, mx)
                    if ids:
                        self.db.ai_memory_delete(ids)
            except Exception as e:
                self._stat['last_err'] = f"🧠 стеля пам'яті: {e}"[:200]
        return self._mem_learned

    def _mem_learn_run(self, now: float) -> None:
        """Навчання ШІ: стислі випадки → вивчене + індекс k-NN."""
        m = _mem()
        try:
            cases = self.db.ai_memory_slim(m.LEARN_LIMIT) or []
            learned = m.learn(cases)
            learned['at'] = int(now)
            try:                          # 📈 трейл прибутку — з УСІЄЇ пам'яті
                _at = _sib('ai_trail')
                self._trail_mem = _at.stats(_at.from_memory(cases)) if _at is not None else {}
            except Exception:
                pass
            ents = [c for c in cases if c.get('kind') == 'entry' and c.get('done')
                    and c.get('res') and c.get('feat')]
            trs = [c for c in cases if c.get('kind') == 'trade' and c.get('res') and c.get('feat')]
            if hasattr(m, 'pool_merge'):     # 🧠 29.12: + реальні угоди + еталони (з вагою)
                pool = m.pool_merge(ents, trs, m.etalon_cases(self._etalon, self._anti))[-m.KNN_POOL * 2:]
            else:
                pool = ents[-m.KNN_POOL * 2:]
            del cases
            ix = m.knn_index(pool) if hasattr(m, 'knn_index') else {}
            # 29.12: з індексом numpy повний пул у памʼяті не тримаємо (лише запас
            # для старого k-NN без numpy) — так пул 150 тис. не їсть RAM сервера
            self._mem_learned, self._mem_pool, self._mem_index = learned, (pool[-2000:] if ix else pool), ix
            self._mem_sz = self.db.ai_memory_size() if hasattr(self.db, 'ai_memory_size') else self._mem_sz
        except Exception as e:
            self._stat['last_err'] = f"🧠 навчання пам'яті: {e}"[:200]

    def _mem_backfill_kick(self) -> None:
        """Разовий перенос історії (епізоди + дослідження) у пам'ять — у фоні."""
        if self._mem_bf.get('state') != 'idle' or not self.db:
            return
        if not all(hasattr(self.db, a) for a in ('vol_anomaly_prices', 'get_ai_episodes',
                                                  'ai_memory_write', 'get_setting')):
            self._mem_bf['state'] = 'n/a'
            return
        try:
            if self.db.get_setting(MEM_BACKFILL_DB, None):
                self._mem_bf['state'] = 'done'
                return
        except Exception:
            return
        self._mem_bf['state'] = 'running'
        threading.Thread(target=self._mem_backfill_run, name='ai-memory-backfill', daemon=True).start()

    def _mem_hist_kick(self) -> None:
        """📥 29.12: разове завантаження історичних випадків (storage/ai_memory_hist.json.gz)
        у пам'ять ШІ — у фоні, після основного переносу. Нова версія файлу → ще раз."""
        st = getattr(self, '_mem_hist', None)
        if st is None:
            st = self._mem_hist = {'state': 'idle'}
        if st.get('state') != 'idle' or self._mem_bf.get('state') not in ('done', 'n/a'):
            return
        if not self.db or not hasattr(self.db, 'ai_memory_write') or not os.path.exists(MEM_HIST_PATH):
            st['state'] = 'n/a'
            return
        try:
            ver = int(os.path.getsize(MEM_HIST_PATH))
            have = self.db.get_setting(MEM_HIST_DB, None) or {}
            if isinstance(have, dict) and have.get('ver') == ver:
                st.update(have, state='done')
                return
        except Exception:
            return
        st['state'] = 'running'
        threading.Thread(target=self._mem_hist_run, args=(ver,), name='ai-memory-hist', daemon=True).start()

    def _mem_hist_run(self, ver: int) -> None:
        m = _mem()
        st = self._mem_hist
        try:
            live = {m.point_key(r.get('S'), r.get('side'), r.get('t')) for r in list(self._sl_entries)}
            raw = m.load_seed(MEM_HIST_PATH)
            cases = [c for c in raw if c.get('src') == m.HIST_SRC
                     and m.point_key(c.get('symbol'), c.get('side'), c.get('t')) not in live]
            n = 0
            for i in range(0, len(cases), 300):
                n += int(self.db.ai_memory_write(cases[i:i + 300]) or 0)
            info = {'at': int(time.time()), 'ver': ver, 'cases': n, 'file': len(raw),
                    'dup': len(raw) - len(cases)}
            self.db.set_setting(MEM_HIST_DB, info)
            st.update(info, state='done')
            self._ai_log('', 'ai_scan', f"🧠 ШІ: завантажено історичні випадки — {n} "
                                         f"(у файлі {len(raw)}, збіглись із живою тінню {len(raw) - len(cases)}; "
                                         f"вага історичного випадку {m.HIST_W})")
            self._mem_at = 0.0
        except Exception as e:
            st.update(state='error', error=str(e)[:200])

    def _mem_backfill_run(self) -> None:
        """Наповнення пам'яті ВСІМ, що вже зібрано (без дублів — ключ випадку
        однаковий для тієї самої події з будь-якого джерела, запис — «оновити
        або вставити», а точку, вже записану журналом тіні, епізоди не дублюють):
        журнал 🎓 тіні · посівний файл з експортів · епізоди · дослідження угод ·
        аномалії обсягу з наслідком."""
        m = _mem()
        try:
            cases, skip = [], set()
            for r in list(self._sl_entries):            # 🎓 тінь: точки входу з результатом
                if r.get('done') and r.get('res'):
                    c = m.case_from_entry(r)
                    if c:
                        cases.append(c)
                        skip.add(m.point_key(r.get('S'), r.get('side'), r.get('t')))
            for r in list(self._sl_exits):
                if r.get('done') and r.get('res'):
                    c = m.case_from_exit(r)
                    if c:
                        cases.append(c)
            seed = m.load_seed(MEM_SEED_PATH)
            for c in seed:
                if c.get('kind') == 'entry' and m.point_key(c.get('symbol'), c.get('side'), c.get('t')) in skip:
                    continue
                cases.append(c)
            eps = self.db.get_ai_episodes(limit=50000) or []
            res = []
            if hasattr(self.db, 'get_research'):
                try:
                    res = self.db.get_research(limit=20000) or []
                except TypeError:
                    res = self.db.get_research() or []
            prices = self.db.vol_anomaly_prices() or {}
            cases += m.backfill_cases(eps, prices, res, skip_points=skip)
            an = 0
            if hasattr(self.db, 'get_vol_anomalies'):
                for a in self.db.get_vol_anomalies(limit=200000) or []:
                    c = m.anom_case(a)
                    if c:
                        cases.append(c)
                        an += 1
            cases = m.unique_cases(cases)
            n = 0
            for i in range(0, len(cases), 300):
                n += int(self.db.ai_memory_write(cases[i:i + 300]) or 0)
            info = {'at': int(time.time()), 'cases': n, 'seed': len(seed), 'episodes': len(eps),
                    'research': len(res), 'anomalies': an, 'shadow': len(skip)}
            self.db.set_setting(MEM_BACKFILL_DB, info)
            self._mem_bf = dict(info, state='done')
            self._ai_log('', 'ai_scan', f"🧠 ШІ: наповнено пам'ять наявними даними — {n} випадків "
                                         f"(посівний файл {len(seed)}, журнал тіні {len(skip)}, епізодів {len(eps)}, "
                                         f"досліджень угод {len(res)}, аномалій {an}; дублі відсіяно)")
            self._mem_at = 0.0
        except Exception as e:
            self._mem_bf = {'state': 'error', 'error': str(e)[:200]}

    def _scen_ok(self, x: Dict, allowed, s: Dict) -> tuple:
        """Сценарій дозволено налаштуваннями — або пам'ять бачить перевагу. → (ok, пояснення)."""
        if scen_allowed(x, allowed):
            return True, ''
        if not (self._mem_on(s) and s.get('brain_all_scenarios', True)):
            return False, ''
        key = (x.get('scenario') or {}).get('key')
        if not key:
            return False, ''
        return _mem().scen_edge(self._mem_learned, key, x.get('side'))

    def _knn(self, feat, side) -> Dict:
        if not self._mem_pool or not feat:
            return {}
        try:
            ix = getattr(self, '_mem_index', None)
            if ix:
                r = _mem().knn_fast(feat, side, ix)
                if r is not None:
                    return r
            return _mem().knn(feat, side, self._mem_pool)
        except Exception:
            return {}

    def _entry_block(self, ep, side, s, brain, eb, open_n, last, now, rdy=None, discharge=None,
                     scen_key='', kn=None, banner=None, S='') -> tuple:
        """Ворота входу ШІ: з пам'яттю (коли 🧠 увімкнено) або як раніше."""
        bm = self.btc_move(now) if float(s.get('chase_btc_pct') or 0) > 0 else None
        lt = (getattr(self, '_loss_at', {}) or {}).get(str(S or '').upper())
        osd = getattr(self, '_ai_open_sides', None) or []
        bc = self.btc_climax(now) if float(s.get('btc_climax_h') or 0) > 0 else None
        cx = self.pre_context(S, side, now) if (S and s.get('ctx_gate', True)) else None
        # 🧠 Decision рахується лише для точки, яку пустив мозок (важкий розрахунок)
        dc = (self.decision_for(S, now) if (S and s.get('dec_gate', True)
                                            and (brain or {}).get('ok')) else None)
        mv = _mem().brain_verdict(kn, s)
        if not self._mem_on(s):
            rule = (ai_entry_block(ep, side, s, brain, eb, open_n, self._ai_opens, last, now,
                                   rdy=rdy, discharge=discharge, scen_key=scen_key,
                                   banner=banner, btc_move=bm, loss_t=lt, open_sides=osd,
                                   btc_cl=bc, ctx=cx, dec=dc, mem=mv), [])
        else:
            rule = ai_entry_block_learned(ep, side, s, brain, eb, open_n, self._ai_opens, last, now,
                                          rdy=rdy, discharge=discharge, scen_key=scen_key,
                                          learned=self._mem_learned, knn_ok=_mem().knn_good(kn),
                                          banner=banner, btc_move=bm, loss_t=lt, open_sides=osd,
                                          btc_cl=bc, ctx=cx, dec=dc, mem=mv)
        # 🧠 30.12: рішення ШІ поруч із правилами — завжди (тінь), веде — за режимом
        mode = s.get('brain_lead') or 'auto'
        lead = rule
        if mode != 'off' and self._mem_on(s) and mv.get('verdict') in ('take', 'skip'):
            lw, lifted = ai_entry_block_lead(ep, side, s, brain, eb, open_n, self._ai_opens, last, now,
                                             mem=mv, rdy=rdy, discharge=discharge, scen_key=scen_key,
                                             banner=banner, btc_move=bm, loss_t=lt, open_sides=osd,
                                             btc_cl=bc, ctx=cx, dec=dc)
            lead = (lw, [('lead', f"🧠 ШІ зняв підказку: {w}") for _, w in lifted])
        self.__dict__.setdefault('_lead_last', {})[str(S or '').upper()] = {
            't': now, 'side': str(side).upper(), 'rule': rule[0] or '', 'lead': lead[0] or '',
            'v': mv.get('verdict'), 'p': mv.get('p_win'), 'r': mv.get('exp_r')}
        if mode != 'off' and _mem().lead_active(mode, self._mem_learned):
            return lead[0], list(rule[1] or []) + list(lead[1] or [])
        return rule

    DEC_TTL = 90.0

    def decision_for(self, S, now: Optional[float] = None) -> Optional[Dict]:
        """🧠 Вердикт банера рішення по монеті (29.12) — той самий
        `TradeManager.compute_decision(force=True)`, що банер над графіком.
        Кеш DEC_TTL на монету; помилка → None (ворота не блокують)."""
        now = self._clock() if now is None else now
        S = str(S or '').upper()
        if not S:
            return None
        cache = self.__dict__.setdefault('_dec_cache', {})
        hit = cache.get(S)
        if hit and now - hit[0] < self.DEC_TTL:
            return hit[1]
        r = None
        try:
            tm = self._tm_get()
            if tm is not None:
                px = tm._get_current_price(S)
                if px:
                    try:
                        r = tm.compute_decision(S, float(px), force=True)
                    except TypeError:
                        r = tm.compute_decision(S, float(px))
        except Exception:
            r = None
        if len(cache) > 300:
            cache.clear()
        cache[S] = (now, r)
        return r

    def pre_context(self, S, side, now: Optional[float] = None) -> Optional[Dict]:
        """🧭 Контекст до сигналу (27.12): закриті 1h-свічки монети і BTC з кешу рушія
        (за потреби — один запит). Кеш на хвилину. Помилка → None (не блокує)."""
        now = self._clock() if now is None else now
        S = str(S or '').upper()
        key = (S, str(side).upper(), int(now // 60))
        cache = self.__dict__.setdefault('_ctx_cache', {})
        if key in cache:
            return cache[key]
        try:
            self._pro_fetch_bars(S, '1h', now)
            self._pro_fetch_bars('BTCUSDT', '1h', now)
            r = pre_context(side, self.closed_bars(S, '1h', now),
                            self.closed_bars('BTCUSDT', '1h', now))
        except Exception:
            r = None
        if len(cache) > 400:
            cache.clear()
        cache[key] = r
        return r

    def btc_climax(self, now: Optional[float] = None) -> Optional[List[Dict]]:
        """🌋 Кульмінації BTC 15m / 1h за вікно `btc_climax_h` (кеш барів рушія, за
        потреби — один запит на TF). Помилка → None (ворота не блокують)."""
        now = self._clock() if now is None else now
        try:
            h = float(self.ai_settings().get('btc_climax_h') or 0)
            if h <= 0:
                return None
            for tf in ('15m', '1h'):
                self._pro_fetch_bars('BTCUSDT', tf, now)
            return btc_climaxes(self.closed_bars('BTCUSDT', '15m', now),
                                self.closed_bars('BTCUSDT', '1h', now), now, h)
        except Exception:
            return None

    def readiness_banner(self) -> Optional[float]:
        """⚡ 29.12: READINESS спільного банера VSV Forecast (лише памʼять банера)."""
        try:
            import sys as _sys
            sb = _sys.modules.get('detection.spring_banner')
            if sb is None:
                return None
            v = (sb.readiness_now() or {}).get('all')
            return None if v is None else float(v)
        except Exception:
            return None

    def btc_move(self, now: Optional[float] = None) -> Optional[float]:
        """🏃 Рух BTC за 4 год (%, закриті 1h-свічки). Кеш рушія (`PRO_CACHE_TTL`),
        за потреби — один запит. Помилка → None (ворота не блокують)."""
        now = self._clock() if now is None else now
        try:
            self._pro_fetch_bars('BTCUSDT', '1h', now)
            return btc_move_pct(self.closed_bars('BTCUSDT', '1h', now))
        except Exception:
            return None

    def banner_state(self, s: Optional[Dict] = None, rdy: Optional[Dict] = None) -> Dict:
        """🧭 Напрямок банерів для воріт ШІ (07.12): спільний «VSV Forecast»
        (SMC Forecast, обидві Пружини) + «🧩 VSV-Готовність». Лише читання."""
        s = s or self.ai_settings()
        if (s.get('banner_filter') or 'off') == 'off':
            return {'mode': 'off'}
        smc = None
        try:
            import sys
            m = sys.modules.get('detection.spring_banner') or _sib('spring_banner')
            smc = m.lean_for('all') if m else None
        except Exception:
            smc = None
        if rdy is None:
            rdy = self.rdy_view_any()
        rv = rdy or {}
        return {'mode': s.get('banner_filter'), 'smc': smc,
                'rdy': rv.get('dir') if rv.get('on') else None, 'rdy_on': bool(rv.get('on'))}

    def rdy_view_any(self) -> Optional[Dict]:
        """Банер VSV-Готовність без прив'язки до монети."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.mm_gate_view('BTCUSDT', book='rdy') if ff else None
        except Exception:
            return None

    def memory_state(self) -> Dict:
        m = _mem()
        v = m.memory_view(self._mem_learned, int((self._mem_sz or {}).get('bytes') or 0),
                          int((self._mem_sz or {}).get('rows') or 0))
        v.update(enabled=self._mem_on(), all_scen=bool(self.ai_settings().get('brain_all_scenarios', True)),
                 backfill=self._mem_bf, hist=dict(getattr(self, '_mem_hist', None) or {}), overrides=dict(self._mem_ovr), queue=len(self._mem_q))
        return v

    # ── 🎓 самонавчання по всіх напрямках (24.11) ──
    def _sl(self):
        return _sib('ai_selflearn')

    def _sl_on(self, s: Optional[Dict] = None) -> bool:
        return bool((s or self.ai_settings()).get('self_learning', True))

    def _eb(self, feat, side, s):
        """🏆🧠 мозок еталонів + 🎓 віртуальний досвід тіні (коли самонавчання ✓)."""
        if self._sl_on(s):
            return etalon_brain(feat, self._etalon, self._anti, side, s,
                                vgood=self._sl_vgood, vanti=self._sl_vanti)
        return etalon_brain(feat, self._etalon, self._anti, side, s)

    def dis_tf(self, s: Optional[Dict] = None) -> str:
        """TF підтвердження розряду; «авто» → найкращий за тінню (інакше 1H)."""
        tf = (s or self.ai_settings()).get('discharge_tf') or '1h'
        if tf != 'auto':
            return tf if tf in DISCHARGE_TFS else '1h'
        best = ((self._sl_learned or {}).get('dis') or {}).get('best')
        return best if best in DISCHARGE_TFS else '1h'

    def _sl_conf(self, bc: Dict, x: Dict, s: Dict) -> Dict:
        """Впевненість мозку × множник сценарію, вивчений на тіні."""
        if not self._sl_on(s) or not bc or bc.get('confidence') is None:
            return bc
        key = (x.get('scenario') or {}).get('key') or ''
        c, fac = self._sl().conf_adjust(bc.get('confidence'), key, x.get('side'), self._sl_learned)
        if fac == 1.0:
            return bc
        return dict(bc, confidence=c, conf_raw=bc.get('confidence'), conf_learn=fac)

    def _sl_entry(self, S, x, rec, vw, now, bc, feat, ds, block, mctx=None, banner=None,
                  conflict=False, xtra=None) -> bool:
        sc = x.get('scenario') or {}
        key = f"{S}|{x['side']}|{sc.get('key')}|{int(float(sc.get('last_t') or now))}"
        if any(r.get('k') == key for r in self._sl_entries[-400:]):
            return False
        risk = ((bc or {}).get('plan') or {}).get('risk_pct')
        r = self._sl().entry_new(S, x['side'], sc.get('key') or '', now, _px(vw, rec), risk, feat,
                                 (bc or {}).get('conf_raw', (bc or {}).get('confidence')),
                                 dis=ds, block=block, banner=banner, conflict=conflict)
        if r is not None:
            try:                   # 🧠 29.12: вердикт ШІ в момент точки (аналітика)
                _mv = _mem().brain_verdict(self._knn(feat, x['side']), self.ai_settings())
                r['mem_v'], r['mem_p'], r['mem_r'] = _mv['verdict'], _mv['p_win'], _mv['exp_r']
            except Exception:
                pass
            try:                   # 🏃 15.12: рух BTC за 4 год у момент точки (аналітика)
                r['btc4'] = self.btc_move(now)
            except Exception:
                r['btc4'] = None
            try:                   # 🧭 27.12: контекст до сигналу (аналітика + навчання)
                cx = self.pre_context(S, x['side'], now)
                r['ctx_n'] = cx.get('n') if cx else None
                r['ctx'] = cx.get('parts') if cx else None
            except Exception:
                r['ctx_n'], r['ctx'] = None, None
            r['rdns'] = self.readiness_banner()   # ⚡ 29.12: READINESS банера (тінь «≥ 60»)
            try:                   # 🧠 29.12: банер рішення в момент точки (аналітика E1–E4)
                draw = self.decision_for(S, now)
            except Exception:
                draw = None
            dv = dec_view(draw)
            # немає вердикту → None (невідомо); вердикт без боку → NEUTRAL (⚖)
            r['dec_side'] = dv['side'] if dv else ('NEUTRAL' if isinstance(draw, dict) else None)
            r['dec_p'] = dv['p'] if dv else None
            r['dec_al'] = self._sl().dec_align(x['side'], r['dec_side'], r['dec_p'])
            for _k, _v in (xtra or {}).items():     # 🧠 30.12: VOB 5m · перевертання · рішення
                if _v is not None:
                    r[_k] = _v
            try:
                r['banners'] = self._banners_snap(S, now)
            except Exception:
                pass
        if not r:
            return False
        r['k'] = key
        try:                       # 🧠 ШІ: випадок із ПОВНИМ контекстом
            self._mem_put(_mem().case_from_entry(r, mctx))
        except Exception:
            pass
        self._sl_entries.append(r)
        self._sl_entries = self._sl().keep_tail(self._sl_entries, self._sl().ENTRY_MAX)
        self._sl_dirty = True
        return True

    def _sl_open_syms(self) -> List[str]:
        out = []
        for r in (self._sl_entries + self._sl_exits + list(getattr(self, '_sl_ovob', []) or [])
                  + list(getattr(self, '_sl_sls', []) or [])):
            if not r.get('done') and r.get('S') not in out:
                out.append(r['S'])
        return out

    def _sl_follow(self, lives: Dict, now: float) -> None:
        """Ведемо відкриті тіньові записи: 1h-свічки кешу (з живою) + ціна такту."""
        sl = self._sl()
        _ov = getattr(self, '_sl_ovob', None)
        _ovf = getattr(sl, 'ovob_update', None)
        _ss = getattr(self, '_sl_sls', None)
        _ssf = getattr(sl, 'sls_update', None)
        for rows, fn in ((self._sl_entries, sl.entry_update), (self._sl_exits, sl.exit_update),
                         ((_ov, _ovf) if (_ov is not None and _ovf) else ([], sl.exit_update)),
                         ((_ss, _ssf) if (_ss is not None and _ssf) else ([], sl.exit_update))):
            for r in rows:
                if r.get('done'):
                    continue
                S = r.get('S')
                lv = lives.get(S) or (None, None)
                px = _px(lv[1], lv[0]) if (lv[0] or lv[1]) else None
                with self._pro_lock:
                    hit = (self._pro_bars.get(S) or {}).get('1h')
                bars = list(hit[1]) if hit else []
                if not bars and px is None:
                    if now - float(r.get('t') or now) >= sl.HORIZON_SEC * 2:
                        r.update(done=True, res=None, lost=True)      # даних не було — не рахуємо
                        self._sl_dirty = True
                    continue
                was = bool(r.get('done'))
                if fn(r, bars, now, px):
                    self._sl_dirty = True
                    if r.get('done') and not was and (fn is _ovf or fn is _ssf):
                        try:                    # 📥 тінь VOB 5m / стопів → пам'ять ШІ
                            self._mem_put(_mem().case_from_ovob(r) if fn is _ovf else _mem().case_from_sls(r))
                        except Exception:
                            pass
                    if r.get('done') and not was and r.get('res') and fn is not _ovf and fn is not _ssf:
                        # 🧠 результат + шлях ціни після точки → у пам'ять
                        pre = 'e|' if fn is sl.entry_update else 'x|'
                        self._mem_put({'key': pre + str(r['k'])[:110], 'update_only': True,
                                       'done': True, 'res': r.get('res'),
                                       'r': r.get('r') if pre == 'e|' else None,
                                       'mfe': r.get('mfe'), 'mae': r.get('mae'),
                                       'path': _mem().bars_path(bars, float(r.get('t') or now))})

    def _sl_learn(self, now: float, force: bool = False) -> Dict:
        if not force and now - self._sl_at < SL_LEARN_SEC:
            return self._sl_learned
        self._sl_at = now
        sl = self._sl()
        try:
            dst = (self.dis_shadow_state() or {}).get('stats') or {}
        except Exception:
            dst = {}
        try:
            self._sl_learned = sl.learn(self._sl_entries, self._sl_exits, dst,
                                        ovob=list(getattr(self, '_sl_ovob', []) or []))
        except TypeError:                 # старіший ai_selflearn без ovob=
            self._sl_learned = sl.learn(self._sl_entries, self._sl_exits, dst)
        self._sl_learned['at'] = int(now)
        self._sl_vgood, self._sl_vanti = sl.virtual_etalons(self._sl_entries)
        return self._sl_learned

    def selflearn_exit(self, closed: Dict) -> bool:
        """Угода ШІ закрилась → тінь «чи вийшли вчасно»."""
        try:                       # ⏸ 15.12: пауза після збитку по монеті
            if float(closed.get('pnl_pct') or 0) < 0 and closed.get('symbol'):
                if not isinstance(getattr(self, '_loss_at', None), dict):
                    self._loss_at = {}
                self._loss_at[str(closed['symbol']).upper()] = float(closed.get('closed_at') or self._clock())
                self._loss_at = {k: v for k, v in self._loss_at.items()
                                 if self._clock() - v < 86400}
        except (TypeError, ValueError):
            pass
        try:                       # 🛑 тінь стопів і утримання в мінусі (07.12)
            _sn = getattr(self._sl(), 'sls_new', None)
            rec_s = _sn(closed) if _sn else None
            if rec_s and not any(x.get('k') == rec_s['k'] for x in self._sl_sls):
                self._sl_sls.append(rec_s)
                if rec_s.get('done'):
                    self._mem_put(_mem().case_from_sls(rec_s))
                self._sl_sls = self._sl().keep_tail(self._sl_sls, int(getattr(self._sl(), 'SLS_MAX', 600)))
                self._sl_dirty = True
        except Exception:
            pass
        try:                       # 📈 тінь трейлу прибутку (07.12)
            _at = _sib('ai_trail')
            rec_t = _at.record(closed) if _at is not None else None
            if rec_t and not any(x.get('k') == rec_t['k'] for x in self._sl_trail):
                self._sl_trail.append(rec_t)
                self._sl_trail = self._sl_trail[-600:]
                self._mem_put(_at.memory_case(rec_t))
                self._sl_dirty = True
        except Exception:
            pass
        try:
            ex = closed.get('ai_exit') or {}
            r = self._sl().exit_new(closed.get('symbol'), closed.get('side'),
                                    ex.get('verdict') or closed.get('reason'),
                                    closed.get('exit_price'),
                                    float(closed.get('closed_at') or self._clock()),
                                    (closed.get('ai_plan') or {}).get('risk_pct'),
                                    closed.get('reason'), closed.get('pnl_pct'),
                                    peak=closed.get('peak_pnl_pct'), held=closed.get('ai_exit_held'))
        except TypeError:                  # старіший ai_selflearn без peak / held
            try:
                r = self._sl().exit_new(closed.get('symbol'), closed.get('side'),
                                        ex.get('verdict') or closed.get('reason'),
                                        closed.get('exit_price'),
                                        float(closed.get('closed_at') or self._clock()),
                                        (closed.get('ai_plan') or {}).get('risk_pct'),
                                        closed.get('reason'), closed.get('pnl_pct'))
            except Exception:
                r = None
        except Exception:
            r = None
        if not r:
            return False
        if any(x.get('k') == r['k'] for x in self._sl_exits):
            return False
        try:              # 📦 моменти протилежного VOB 5m цієї угоди → фінал угоди
            ovc = getattr(self._sl(), 'ovob_close', None)
            if ovc and getattr(self, '_sl_ovob', None):
                ovc(self._sl_ovob, str(closed.get('symbol') or '').upper(), closed.get('opened_at'),
                    closed.get('pnl_pct'), (closed.get('ai_exit') or {}).get('verdict'))
        except Exception:
            pass
        try:                       # 🧠 ШІ: вихід + повний запис угоди
            self._mem_put(_mem().case_from_exit(r, closed))
            self._mem_put(_mem().case_from_trade(closed))
            self._mem_flush()
        except Exception:
            pass
        self._sl_exits.append(r)
        self._sl_exits = self._sl().keep_tail(self._sl_exits, self._sl().EXIT_MAX)
        self._sl_dirty = True
        self._sl_persist()
        return True

    def exit_trust(self, verdict: str, r=None) -> tuple:
        """Чи може ця причина виходу закрити угоду САМА: 🧠 пам'ять (окремо для
        угоди в плюсі і в мінусі) → досвід тіні. Захисні — завжди."""
        if self._mem_on():
            try:
                hold, why = _mem().exit_hold(self._mem_learned, verdict, r)
                if hold:
                    return False, why
            except Exception:
                pass
        if not self._sl_on():
            return True, ''
        return self._sl().exit_allowed(verdict, self._sl_learned)

    def selflearn_state(self) -> Dict:
        L = dict(self._sl_learned or {})
        L['enabled'] = self._sl_on()
        L['vgood'], L['vanti'] = len(self._sl_vgood), len(self._sl_vanti)
        # лічильники журналу — живі (ваги перераховуються раз на 10 хв)
        L['entries'] = {'n': len(self._sl_entries),
                        'done': len([r for r in self._sl_entries if r.get('done') and r.get('res')]),
                        'open': len([r for r in self._sl_entries if not r.get('done')])}
        L['exits'] = {'n': len(self._sl_exits),
                      'done': len([r for r in self._sl_exits if r.get('done') and r.get('res')])}
        L['dis_tf'] = self.dis_tf()
        try:                               # 📦 моменти протилежного VOB 5m — живі лічильники
            L['ovob'] = self._sl().ovob_stats(list(getattr(self, '_sl_ovob', []) or []))
            L['last_ovob'] = [{k: r.get(k) for k in ('S', 'side', 't', 'px', 'r_at', 'pnl_at', 'res',
                                                     'mfe', 'mae', 'trade_pnl', 'acted', 'vol_pct')}
                              for r in list(getattr(self, '_sl_ovob', []) or [])[-8:]][::-1]
        except Exception:
            pass
        try:                               # 🛑 тінь стопів і утримання в мінусі (07.12)
            L['sls'] = self._sl().sls_stats(list(getattr(self, '_sl_sls', []) or []))
        except Exception:
            pass
        try:                               # 📈 тінь трейлу прибутку (07.12)
            L['trail'] = self.trail_stats()
        except Exception:
            pass
        L['last'] = [{k: r.get(k) for k in ('S', 'side', 'scen', 't', 'px', 'risk', 'res', 'r',
                                            'mfe', 'mae', 'conf', 'vob15', 'block')}
                     for r in self._sl_entries[-12:]][::-1]
        L['last_exits'] = [{k: r.get(k) for k in ('S', 'side', 'verdict', 't', 'px', 'res', 'mfe', 'mae')}
                           for r in self._sl_exits[-8:]][::-1]
        return L

    def _sl_persist(self):
        if not self._sl_dirty or not self.db:
            return
        self._sl_dirty = False
        try:
            self.db.set_setting(SL_DB, {'entries': self._sl_entries, 'exits': self._sl_exits,
                                        'ovob': list(getattr(self, '_sl_ovob', []) or []),
                                        'sls': list(getattr(self, '_sl_sls', []) or []),
                                        'trail': list(getattr(self, '_sl_trail', []) or [])})
        except Exception:
            pass

    def _sl_load(self):
        if not self.db:
            return
        try:
            st = self.db.get_setting(SL_DB, None) or {}
            if isinstance(st, str):
                st = json.loads(st)
            sl = self._sl()
            self._sl_entries = [r for r in (st.get('entries') or []) if isinstance(r, dict) and r.get('k')][-sl.ENTRY_MAX:]
            self._sl_exits = [r for r in (st.get('exits') or []) if isinstance(r, dict) and r.get('k')][-sl.EXIT_MAX:]
            self._sl_ovob = [r for r in (st.get('ovob') or []) if isinstance(r, dict) and r.get('k')][
                -int(getattr(sl, 'OVOB_MAX', 600)):]
            self._sl_sls = [r for r in (st.get('sls') or []) if isinstance(r, dict) and r.get('k')][
                -int(getattr(sl, 'SLS_MAX', 600)):]
            self._sl_trail = [r for r in (st.get('trail') or []) if isinstance(r, dict) and r.get('k')][-600:]
            self._sl_learn(self._clock(), force=True)
        except Exception:
            self._sl_entries, self._sl_exits = [], []

    # стан
    def _persist(self):
        self._dirty = False
        if not self.db:
            return
        try:
            self.db.set_setting(DB_STATE, {'eps': self._eps, 'anom_sent': self._anom_sent,
                                           'anom_marks': self._anom_marks,
                                           'anom_last': self._anom_last,
                                           'loss_at': getattr(self, '_loss_at', {}),
                                           'ai_opens': self._ai_opens[-50:],
                                           'ai_open_sides': self._ai_open_sides[-50:],
                                           'ai_last': self._ai_last,
                                           'cleanup_at': self._cleanup_at,
                                           'dis_shadow': self._dis_shadow[-DIS_SHADOW_MAX:],
                                           'vobf_wait': self._vobf_wait,
                                           'vobf_stat': self._vobf_stat})
        except Exception:
            pass
        self._sl_persist()

    def _load(self):
        if not self.db:
            return
        try:
            st = self.db.get_setting(DB_STATE, None) or {}
            if isinstance(st, str):
                st = json.loads(st)
            eps = st.get('eps') or {}
            if isinstance(eps, dict):
                self._eps = {str(k).upper(): v for k, v in eps.items() if isinstance(v, dict)}
            ao = st.get('ai_opens')
            if isinstance(ao, list):
                self._ai_opens = [float(x) for x in ao if isinstance(x, (int, float))]
            aos = st.get('ai_open_sides')
            if isinstance(aos, list):
                self._ai_open_sides = [[float(x[0]), str(x[1])] for x in aos
                                       if isinstance(x, (list, tuple)) and len(x) >= 2]
            al = st.get('ai_last')
            if isinstance(al, dict):
                self._ai_last = {str(k).upper(): list(v) for k, v in al.items()
                                 if isinstance(v, (list, tuple)) and len(v) == 2}
            dsh = st.get('dis_shadow')
            if isinstance(dsh, list):
                self._dis_shadow = [r for r in dsh if isinstance(r, dict) and r.get('key')][-DIS_SHADOW_MAX:]
            vw_ = st.get('vobf_wait')
            if isinstance(vw_, dict):
                self._vobf_wait = {str(k).upper(): v for k, v in vw_.items() if isinstance(v, dict)}
            vs_ = st.get('vobf_stat')
            if isinstance(vs_, dict):
                self._vobf_stat = {'expired': int(vs_.get('expired') or 0),
                                   'seen': dict(vs_.get('seen') or {})}
            try:
                self._cleanup_at = float(st.get('cleanup_at') or 0)
            except (TypeError, ValueError):
                self._cleanup_at = 0.0
            am = st.get('anom_marks')
            if isinstance(am, dict):
                self._anom_marks = {str(k).upper(): [m for m in v if isinstance(m, dict)]
                                    for k, v in am.items() if isinstance(v, list)}
            for k, attr in (('anom_sent', '_anom_sent'), ('anom_last', '_anom_last'),
                            ('loss_at', '_loss_at')):
                v = st.get(k)
                if isinstance(v, dict):
                    setattr(self, attr, {str(a): float(b) for a, b in v.items()
                                         if isinstance(b, (int, float))})
        except Exception:
            self._eps = {}
        try:
            pro_state = self.db.get_setting(DB_PRO_LEARNING, None)
            if isinstance(pro_state, str):
                pro_state = json.loads(pro_state)
            if pro_state:
                ArchiveLearner = _sib('professional_learning').ArchiveLearner
                self._learner = ArchiveLearner.from_state(pro_state)
                self._learning_state = dict(self._learner.last_report or
                                            {'status': self._learner.last_status})
        except Exception as e:
            # Пошкоджена модель НЕ завантажується частково і не використовується.
            self._learner = None
            self._learning_state = {'status': 'model_load_error', 'error': str(e)[:200]}

    def readiness(self) -> Dict:
        """Стан для ГОЛОВНОГО ТУМБЛЕРА (легкий: лише памʼять, без БД)."""
        s = self.ai_settings()
        sc = self._scn()
        try:
            spring_on = sc is not None and bool((sc.get_settings() or {}).get('spring_enabled', True))
        except Exception:
            spring_on = False
        tm = self._tm_get()
        try:
            tm_on = bool(tm and tm.is_enabled())
        except Exception:
            tm_on = False
        try:
            test_mode = bool(tm and (getattr(tm, '_settings', {}) or {}).get('test_mode', True))
        except Exception:
            test_mode = False
        try:
            own = list(tm.ai_open_positions()) if tm and hasattr(tm, 'ai_open_positions') else []
        except Exception:
            own = []
        import sys as _sys
        va = _sys.modules.get('detection.vol_anomaly')
        try:
            mon = va.get_vol_anomaly() if va and hasattr(va, 'get_vol_anomaly') else None
            anom_on = True if mon is None else bool((getattr(mon, '_settings', {}) or {}).get('enabled', True))
        except Exception:
            anom_on = True
        with self._lock:
            view = list(self._view.values())
        ready = len([v for v in view if v.get('ready') and not v.get('block')])
        blocked = [(v.get('symbol'), v.get('block')) for v in view if v.get('ready') and v.get('block')]
        r = ai_readiness(s, spring_on, tm_on, test_mode, len(view), ready, len(own),
                         tick=dict(self._stat), now=self._clock(), anom_on=anom_on)
        r['own'] = [{'symbol': S, 'paper': b} for S, b in own]
        r['blocked'] = [{'symbol': a, 'why': b} for a, b in blocked[:8]]
        r['enabled'] = bool(s.get('enabled'))
        return r

    def state(self) -> Dict:
        with self._lock:
            view = sorted(self._view.values(),
                          key=lambda v: -max(v['long']['score'], v['short']['score']))
        model = self._pro_get().model_state()
        learning = {k: v for k, v in (self._learning_state or {}).items() if k != 'model'}
        professional = {
            'enabled': True,                   # частина 🤖 рішення завжди (17.11)
            'learning_enabled': bool(self.settings().get('ai_learning_enabled')),
            'model': {k: model.get(k) for k in ('version', 'ready', 'train_samples',
                                                'oos_samples', 'min_oos', 'brier', 'accuracy')},
            'learning': learning,
            'processed_archive_records': len(self._learner.seen) if self._learner else 0,
            'monitored_symbols': len(self._pro_analysis),
        }
        tm = self._tm_get()
        try:
            own = [{'symbol': S, 'paper': b} for S, b in
                   (tm.ai_open_positions() if tm and hasattr(tm, 'ai_open_positions') else [])]
        except Exception:
            own = []
        try:
            rdy_stats = tm.rdy_stats() if tm and hasattr(tm, 'rdy_stats') else None
        except Exception:
            rdy_stats = None
        return {'ok': True, 'settings': self.settings(), 'ai': self.ai_settings(),
                'rdy_stats': rdy_stats, 'dis_shadow': self.dis_shadow_state(),
                'selflearn': self.selflearn_state(),
                'thesis': self.thesis_state(),
                'memory': self.memory_state(),
                'ai_defaults': AI_DEFAULTS, 'scenario_keys': list(AI_SCENARIOS),
                'etalon': self.etalon_state(), 'cleanup': dict(self._cleanup_stat),
                'cleanup_rules': CLEANUP_RULES, 'cleanup_rules_ua': CLEANUP_RULES_UA,
                'cleanup_mark': dict(self._cleanup_mark),
                'cleanup_next': int(self._cleanup_at + CLEANUP_EVERY_SEC) if self._cleanup_at else None,
                'own_trades': own,
                'readiness': self.readiness(),
                'opens_30m': len([t for t in self._ai_opens if self._clock() - t < OPEN_WINDOW_SEC]),
                'stat': dict(self._stat),
                'calibration': self.calibration(), 'coins': view,
                'professional': professional,
                'episodes_open': len(self._eps), 'server_now': self._clock(),
                'weights': {'entry': W_ENTRY, 'exit': W_EXIT},
                'catalog': getattr(_scen(), 'CATALOG', None),
                'brain_rules': getattr(_sib('ai_brain'), 'RULES', None)}

    def _loop(self):
        time.sleep(45)
        while True:
            try:
                self.tick()
            except Exception as e:
                self._stat['errors'] += 1
                self._stat['err_at'] = time.time()
                self._stat['last_err'] = f'такт: {type(e).__name__}: {e}'[:200]
                print(f'[AI] tick error: {e}')
            time.sleep(TICK_SEC)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name='ai-engine', daemon=True)
        self._thread.start()


_instance: Optional[AiEngine] = None


def init_ai_engine(db=None, start_loop: bool = True, **kw) -> AiEngine:
    global _instance
    if _instance is None:
        _instance = AiEngine(db=db, **kw)
        if start_loop:
            _instance.start()
    return _instance


def get_ai_engine() -> Optional[AiEngine]:
    return _instance


def ai_settings_now() -> Dict:
    """Налаштування ШІ для інших модулів (немає рушія → дефолти)."""
    eng = get_ai_engine()
    try:
        return eng.ai_settings() if eng else dict(AI_DEFAULTS)
    except Exception:
        return dict(AI_DEFAULTS)


def on_ai_trade_closed(closed: Dict) -> bool:
    """TM: закрилась угода ШІ → кандидат у еталони."""
    eng = get_ai_engine()
    try:
        eng and eng.selflearn_exit(closed)        # 🎓 тінь «чи вийшли вчасно»
    except Exception as e:
        print(f'[AI] selflearn exit: {e}')
    try:
        return bool(eng and eng.etalon_consider(closed))
    except Exception as e:
        print(f'[AI] etalon: {e}')
        return False
