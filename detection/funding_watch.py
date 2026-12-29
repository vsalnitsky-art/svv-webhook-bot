"""💰 «Funding — Моніторинг дисбалансу» (вимога 22.12, ЗАМІЩУЄ «Funding — Пружина»).

Ідея (професійна торгівля на Funding Rate, стратегія «Extreme Funding Reversal»):
екстремальний фандінг сам по собі НЕ сигнал. Він показує переповнену сторону
(негативний — забагато SHORT, позитивний — забагато LONG). Ми ведемо монету й
чекаємо, коли ринок ПЕРЕСТАНЕ реагувати на агресію переповненої сторони, і лише
після підтвердження структурою (MSS на 15m) фіксуємо точку входу ПРОТИ натовпу.

Конвеєр:
  💰 Funding Rate Scanner (монета з фандінгом ≤ порогу) → цей монітор → монету
  ведемо до завершення сценарію, навіть коли сканер її вже прибрав (під час
  сквізу фандінг якраз нормалізується — саме тоді спостереження найважливіше).

Стани (`STAGES`), лише вперед; злам → INVALID:
  watch  👁  виявлено аномалію фандінгу
  accum  📥  НАКОПИЧЕННЯ: дисбаланс наростає (фандінг екстремальний / гіршає +
             OI росте, ціна ще йде за натовпом)
  pre    ⚡  ПЕРЕД-СИГНАЛ: натовп тисне, а ціна більше не йде за ним (немає
             нового екстремуму, OI / фандінг / базис починають розвертатись)
  entry  🎯  ВХІД: підтвердження структурою — MSS (злам останнього свінгу проти
             натовпу) на ЗАКРИТИХ 15m після мінімуму / максимуму
  exit   🏁  сценарій завершено (ціль 2R / стоп / дисбаланс знято)
  invalid ✕  сценарій зламано без входу (дисбаланс зник, час вийшов)
ENTRY можливий ЛИШЕ з PRE — погіршення фандінгу само по собі вхід не дає.

Дані (без зайвого навантаження на біржу):
  • ОДИН bulk-запит тікерів Bybit linear раз на `SAMPLE_SEC` на ВСІ монети:
    фандінг, ціна, OI ($), mark, index (базис перп/спот), обіг 24h, наступна виплата;
  • історія фандінгу (до 200 розрахунків) — раз на `FHIST_SEC` на монету:
    процентиль екстремальності і серія розрахунків одного знаку;
  • Long/Short (частка акаунтів) — раз на `LS_SEC` на монету;
  • 15m-свічки (`BARS15`) — раз на закриття 15m-бару на монету: структура,
    обсяг, тиск свічок.
Чого немає в публічному API пачкою — і що чесно позначено як ОЦІНКУ:
  ліквідації (оцінка: ціна в бік сквізу + OI падає), CVD (оцінка: тиск свічок
  = обсяг × положення закриття в діапазоні), стакан (не рахується).

Оцінка (`score`) 0–100 за вагами розмови (фандінг 15 · OI 15 · L/S 10 · ціна/SMC
20 · обсяг/тиск 15 · ліквідації 10 · базис 10), нормована на доступні блоки.
Бал НЕ відкриває угоду — це лише інформація (рішення ухвалює стан).

Лише моніторинг і тінь: нічого не відкриває. Вхід → тіньова угода (ціль 2R /
стоп за екстремумом) → статистика «що дав би вхід» для калібровки.
"""
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

STAGES = ('watch', 'accum', 'pre', 'entry', 'brk', 'pull', 'pentry', 'sqz', 'sexh', 'sentry',
          'exit', 'invalid')
STAGE_UA = {'watch': '👁 спостереження', 'accum': '📥 накопичення',
            'pre': '⚡ перед-сигнал', 'entry': '🎯 вхід', 'exit': '🏁 завершено',
            'invalid': '✕ злам', 'brk': '📉 після зламу', 'pull': '↩ відкат',
            'pentry': '⚡ вхід продовження', 'sqz': '🚀 після сквізу',
            'sexh': '🔥 виснаження', 'sentry': '⚡ вхід на виснаженні'}
ACTIVE = ('watch', 'accum', 'pre', 'entry')
# 📉 22.12: «ПІСЛЯ ЗЛАМУ» — дисбаланс знято без сквізу, ціна пішла ЗА натовпом
# → чекаємо відкат і шукаємо вхід у БІК натовпу (продовження тренду). Лише тінь.
POST = ('brk', 'pull', 'pentry')
SQZ = ('sqz', 'sexh', 'sentry')   # 23.12: після сквізу → вхід на виснаженні
DONE = ('exit', 'invalid')

SAMPLE_SEC = 60            # bulk-тікери
LS_SEC = 300               # Long/Short на монету
FHIST_SEC = 4 * 3600       # історія фандінгу на монету
BAR15 = 900
BARS15 = 200
SETTLE_SEC = 8
TICK_SEC = 5
WORKERS = 4
FINE_KEEP_SEC = 6 * 3600   # 1-хв семпли — останні 6 год
COARSE_SEC = 300           # далі — раз на 5 хв
MAX_AGE_SEC = 5 * 86400    # монету ведемо щонайбільше 5 діб
LINGER_SEC = 6 * 3600      # завершену показуємо ще 6 год
SHADOW_SEC = 24 * 3600     # тінь входу — 24 год
SHADOW_MAX = 600
EVENTS_MAX = 40
MAX_COINS = 80
SHOW_MIN_PCT = 1.0         # у таблицю моніторингу — коли |фандінг| ≥ 1% (до того лише збираємо дані)
PRE_MAX = 250              # стеля монет «збираємо дані, ще не в моніторингу»
PRE_DROP_SEC = 6 * 3600    # монета зникла зі сканера й не дійшла до порогу → забуваємо через 6 год
PERSIST_SEC = 120
POST_SEC = 72 * 3600       # після зламу ведемо ≤ 72 год без входу
POST_TREND_PCT = 1.0       # ціна від входу в моніторинг ≥ 1% за натовпом → злам = продовження
PULL_ATR = 1.0             # відкат ≥ 1·ATR(15m) від екстремуму
POST_MAX_RETRACE = 0.786   # відкат > 78.6% руху → тренд зламано
MAIN_SIDES = ('LONG',)     # 22.12: основний сценарій (проти натовпу) — лише LONG
POST_SIDES = ('SHORT',)    # після зламу (за натовпом) — лише SHORT
SQZ_SIDES = ('SHORT',)     # 23.12: після сквізу (вхід у бік натовпу на виснаженні) — лише SHORT
SQZ_SEC = 48 * 3600        # після сквізу ведемо ≤ 48 год без входу
SQZ_PUMP_EXH = 65          # бал «🔥 виснаження» Фази імпульсу, що підтверджує вершину
IGNORE_SEC = 24 * 3600   # 22.12: видалена вручну монета не повертається 24 год          # стан у БД — раз на 2 хв (рестарт не починає все спочатку)
PRE_KEEP_SEC = 24 * 3600   # до моніторингу: історія 24 год (1-хв — остання година, далі раз на 5 хв)
# 📉 29.12: SHORT на глибокому від'ємному фандінгу — за історією бірж (136 монет, рік):
# фандінг ≤ −0.5 % → ціна за 24 год у середньому −3.3 %, обидві половини року.
EXT_RATE = 0.5             # фандінг ≤ −0.5 %
EXT_COOLDOWN_SEC = 48 * 3600
EXT_LOOK_BARS = 32         # стоп за максимумом 8 год 15m
EXT_STOP_MAX_PCT = 5.0     # …але не далі 5 % від входу
DB_KEY = 'funding_watch_v1'
DB_SETTINGS = 'funding_watch_settings'

# пороги станів (% — у відсотках ставки фандінгу / руху ціни)
EXTREME_RATE = 0.5         # |фандінг| ≥ 0.5% — екстремум і без історії
EXTREME_PCTL = 0.10        # або серед 10% найекстремальніших за історію
OI_BUILD_1H = 2.0          # OI +2% за 1 год (або +5% за 4 год) — набір позицій
OI_BUILD_4H = 5.0
FWORSE_1H = 0.05           # фандінг погіршився на ≥0.05 п.п. за 1 год
PRICE_STALL_1H = 0.3       # ціна за 1 год пішла за натовпом не більше 0.3%
NO_EXT_BARS = 3            # 3 закриті 15m без нового екстремуму
NORMAL_SHARE = 0.25        # фандінг знято до ¼ порогу входу → дисбаланс зник
SL_ATR_BUF = 0.1           # стоп = екстремум ± 0.1·ATR(15m)
MAX_RISK_PCT = 6.0         # 28.12: стоп далі за N% від входу → тестову угоду не відкриваємо (лише тінь)
BE_AT_R = 0.7              # 28.12: тінь «беззбиток»: після +0.7R стоп на вхід
# 28.12: 🧪 тінь «TP-1 → трейл → підлога TP-2» (лише порівняння, угод не змінює)
T2_TP1_R = 0.7             # TP-1: закриваємо частину, стоп → беззбиток
T2_PART = 0.5              # яку частку закриває TP-1
T2_TP2_R = 2.0             # TP-2: НЕ закриває — після нього стоп не нижче TP-2
T2_TRAIL_R = 0.5           # трейл після TP-1: стоп = пік − 0.5R
T2_MAX_SEC = 48 * 3600     # з підлогою TP-2 ведемо до 48 год (без неї — 24 год)
TARGET_R = 2.0
PIVOT_N = 2
PRE_TRACK_SEC = 6 * 3600
MSS_FRESH_SEC = 5 * BAR15   # MSS свіжий: не старший за 4 закриті 15m (інакше — запізно)

WEIGHTS = {'funding': 15, 'oi': 15, 'ls': 10, 'price': 20, 'volume': 15,
           'liq': 10, 'basis': 10}
SCORE_BANDS = ((90, 'максимальна відповідність'), (75, 'сильне підтвердження'),
               (60, 'потенційний сигнал'), (40, 'цікава ситуація'), (0, 'спостереження'))


def _f(x, d=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def bar_t(b) -> int:
    t = int(_f((b or {}).get('t'), 0) or 0)
    return t // 1000 if t > 10 ** 12 else t


def closed15(bars, now) -> List[Dict]:
    out = []
    for b in bars or []:
        t = bar_t(b)
        if t and t + BAR15 <= now:
            c = _f(b.get('p'), _f(b.get('c')))
            h, lo, o = _f(b.get('h')), _f(b.get('l')), _f(b.get('o'), c)
            if None in (c, h, lo):
                continue
            out.append({'t': t, 'o': o, 'h': h, 'l': lo, 'c': c, 'v': _f(b.get('v'), 0.0) or 0.0})
    out.sort(key=lambda x: x['t'])
    return out


def thin_pre(samples: List[list], now: float) -> List[list]:
    """Історія монети ДО моніторингу: 1-хв семпли за останню годину, далі раз на 5 хв, ≤ 24 год."""
    out, last_coarse = [], None
    for smp in samples:
        t = smp[0]
        if now - t > PRE_KEEP_SEC:
            continue
        if now - t <= 3600:
            out.append(smp)
            continue
        k = int(t // COARSE_SEC)
        if k != last_coarse:
            out.append(smp)
            last_coarse = k
    return out


def _rnd(x):
    return float('%.6g' % x) if isinstance(x, float) else x


def fund_track(c: Dict, rate, now: float) -> None:
    """Фандінг монети: на СТАРТІ (перша ставка, яку бачили), МАКСИМУМ (найекстремальніша
    за модулем) і час кожного. Пишеться в запис монети → переживає рестарт."""
    r = _f(rate)
    if r is None:
        return
    if c.get('f0') is None:
        c['f0'], c['f0_t'] = r, now
    if c.get('fmax') is None or abs(r) > abs(c['fmax']):
        c['fmax'], c['fmax_t'] = r, now


def row_ok(c, show_min) -> bool:
    """ЧИСТА (22.12): чи показувати монету в таблиці моніторингу.
    ✕ злам — ні (критерії відбору вже не виконуються). Решта — лише коли
    найекстремальніший фандінг досягав порогу (вхід / тінь — завжди)."""
    if not c.get('promoted') or c.get('stage') == 'invalid':
        return False
    if c.get('stage') in ('entry', 'exit') + POST + SQZ or c.get('early'):
        return True          # 24.12: ⚡ рання подія (до порогу) — теж показуємо
    fm = _f(c.get('fmax'))
    return fm is not None and abs(fm) >= (show_min or 0) - 1e-9


# 🎯 24.12: КАНДИДАТИ ДО МОНІТОРИНГУ. Вести ВСІ монети сканера — важко
# (15m-свічки й історія на кожну); беремо ті, що сильно заряджені або вже
# розряджаються. Рішення — з даних, які вже є (bulk-тікери + памʼять Пружини /
# Фази імпульсу), без додаткових запитів.
CAND_RATE = 0.5            # |фандінг| ≥ — дисбаланс уже великий
CAND_LOAD_RATE = 0.1       # нижче — потрібна ще ознака накачування / розряду
CAND_F1H = 0.05            # фандінг поглибився за 1 год у бік натовпу, п.п.
CAND_OI1H, CAND_OI4H = 2.0, 5.0   # OI росте, %
CAND_PX1H = 2.0            # ціна за 1 год (будь-який бік) — розряд почався, %
CAND_CHARGE = 65           # заряд Пружини
CAND_HOLD_SEC = 2 * 3600   # кандидат тримається 2 год (без мерехтіння)


def early_candidate(m: Dict, spring: Optional[Dict] = None, pump: Optional[Dict] = None):
    """ЧИСТА: (так/ні, чому). m — `metrics`; spring — запис Пружини {charge, state};
    pump — етап Фази імпульсу {stage}."""
    m = m or {}
    r = _f(m.get('rate'))
    sp = spring or {}
    ch, st = _f(sp.get('charge')), sp.get('state')
    if st == 'fired':
        return True, '💥 Пружина вистрілила — розряд'
    if st == 'charged' or (ch is not None and ch >= CAND_CHARGE):
        return True, f'🌀 заряд Пружини {ch:.0f}' if ch is not None else '🌀 Пружина заряджена'
    pst = (pump or {}).get('stage')
    if pst in ('pre', 'ignite', 'pump'):
        return True, {'pre': '🎢 перед пампом', 'ignite': '🎢 памп стартував', 'pump': '🎢 памп іде'}[pst]
    if r is None:
        return False, 'немає фандінгу'
    if abs(r) >= CAND_RATE:
        return True, f'фандінг {r:+.3f}% ≥ {CAND_RATE:g}%'
    if abs(r) < CAND_LOAD_RATE:
        return False, f'фандінг {r:+.3f}% — слабкий'
    f1 = _f(m.get('f_1h'))
    if f1 is not None and abs(f1) >= CAND_F1H and (f1 < 0) == (r < 0):
        return True, f'фандінг поглиблюється {f1:+.3f} п.п./1г'
    o1, o4 = _f(m.get('oi_1h')), _f(m.get('oi_4h'))
    if (o1 is not None and o1 >= CAND_OI1H) or (o4 is not None and o4 >= CAND_OI4H):
        return True, f'OI росте {o1 if o1 is not None else o4:+.1f}%'
    p1 = _f(m.get('p_1h'))
    if p1 is not None and abs(p1) >= CAND_PX1H:
        return True, f'ціна {p1:+.1f}% за 1г — рух почався'
    return False, 'без ознак заряду / розряду'


def promote_ok(rate, show_min: float) -> bool:
    """Монета переходить у таблицю моніторингу, коли |фандінг| ≥ порогу (деф. 1%)."""
    r = _f(rate)
    return r is not None and abs(r) >= max(0.0, _f(show_min, SHOW_MIN_PCT))


def crowd_side(rate_pct) -> Optional[str]:
    """Переповнена сторона: фандінг < 0 → SHORT (ми шукаємо LONG), > 0 → LONG."""
    r = _f(rate_pct)
    if r is None or r == 0:
        return None
    return 'SHORT' if r < 0 else 'LONG'


def opp_side(crowd: Optional[str]) -> Optional[str]:
    return {'SHORT': 'LONG', 'LONG': 'SHORT'}.get(crowd)


# ── історія семплів ────────────────────────────────────────────────────────
def thin_samples(samples: List[list], now: float) -> List[list]:
    """1-хв семпли останні 6 год, старіші — один на 5 хв; старші за 5 діб — геть."""
    out, last_coarse = [], None
    for s in samples:
        t = s[0]
        if now - t > MAX_AGE_SEC + 3600:
            continue
        if now - t <= FINE_KEEP_SEC:
            out.append(s)
            continue
        k = int(t // COARSE_SEC)
        if k != last_coarse:
            out.append(s)
            last_coarse = k
    return out


def _at(samples, t_ago, now, idx):
    """Значення поля idx у семплі ≈ now − t_ago (найближчий не пізніший)."""
    best = None
    for s in samples:
        if s[0] <= now - t_ago:
            best = s
        else:
            break
    if best is None:
        return None
    return best[idx] if idx < len(best) else None


def _chg(cur, old):
    if cur is None or old in (None, 0):
        return None
    return (cur - old) / abs(old) * 100.0


def metrics(samples: List[list], now: float) -> Dict:
    """samples: [t, rate%, price, oi$, mark, index]. Зміни за 15 хв / 1 / 4 год."""
    if not samples:
        return {}
    last = samples[-1]
    t, rate, px, oi, mark, ix = (list(last) + [None] * 6)[:6]
    m = {'t': t, 'rate': rate, 'price': px, 'oi': oi, 'mark': mark, 'index': ix,
         'span': now - samples[0][0]}
    for lbl, sec in (('15m', 900), ('1h', 3600), ('4h', 14400)):
        m['p_' + lbl] = _chg(px, _at(samples, sec, now, 2))
        m['oi_' + lbl] = _chg(oi, _at(samples, sec, now, 3))
        r0 = _at(samples, sec, now, 1)
        m['f_' + lbl] = (rate - r0) if (rate is not None and r0 is not None) else None
    # 23.12: вікно 1 / 4 год ще не накрите історією (монета щойно в моніторі,
    # або семплів бракує) → зміна від ПЕРШОГО семпла з підписом тривалості,
    # замість порожньої комірки.
    f0 = samples[0]
    m['p_0'] = _chg(px, f0[2] if len(f0) > 2 else None)
    m['oi_0'] = _chg(oi, f0[3] if len(f0) > 3 else None)
    m['basis'] = ((mark - ix) / ix * 100.0) if (mark and ix) else None
    old_m, old_i = _at(samples, 3600, now, 4), _at(samples, 3600, now, 5)
    b0 = ((old_m - old_i) / old_i * 100.0) if (old_m and old_i) else None
    m['basis_1h'] = (m['basis'] - b0) if (m['basis'] is not None and b0 is not None) else None
    rates = [s[1] for s in samples if s[1] is not None]
    m['f_min'] = min(rates) if rates else None
    m['f_max'] = max(rates) if rates else None
    return m


def fund_history_stats(hist: List[float], rate) -> Dict:
    """Історія розрахунків фандінгу (у %): процентиль поточного значення
    (частка історії, екстремальніша за нього в його бік) і серія одного знаку."""
    r = _f(rate)
    h = [x for x in (hist or []) if x is not None]
    if r is None or not h:
        return {'pctl': None, 'streak': 0, 'n': len(h)}
    if r < 0:
        pctl = sum(1 for x in h if x <= r) / len(h)
    else:
        pctl = sum(1 for x in h if x >= r) / len(h)
    streak = 0
    for x in reversed(h):          # h — від старого до нового
        if (x < 0) == (r < 0) and x != 0:
            streak += 1
        else:
            break
    return {'pctl': round(pctl, 4), 'streak': streak, 'n': len(h)}


def is_extreme(rate, pctl=None) -> bool:
    r = _f(rate)
    if r is None:
        return False
    if abs(r) >= EXTREME_RATE:
        return True
    return pctl is not None and pctl <= EXTREME_PCTL


# ── структура 15m ──────────────────────────────────────────────────────────
def _pivots(bars, key, n=PIVOT_N, high=True):
    out = []
    for i in range(n, len(bars) - n):
        v = bars[i][key]
        win = [bars[j][key] for j in range(i - n, i + n + 1) if j != i]
        if (high and all(v > w for w in win)) or (not high and all(v < w for w in win)):
            out.append(i)
    return out


def structure(bars: List[Dict], side: str, since_t: float = 0) -> Dict:
    """Структура на ЗАКРИТИХ 15m для входу в бік `side` (проти натовпу).

    LONG (натовп SHORT): екстремум = найнижчий low від `since_t` (або останні 48
    свічок); `no_ext` — скільки останніх свічок не оновили його; `sweep` —
    екстремум проколов попередній свінг-low і свічка закрилась назад вище;
    `mss` — після екстремуму закриття ВИЩЕ останнього свінг-high, що стояв ДО
    екстремуму (злам низхідної структури). SHORT — дзеркально.
    """
    if not bars:
        return {}
    long_ = side == 'LONG'
    if not long_:   # дзеркало: працюємо з LONG-логікою на віддзеркалених цінах
        mb = [{'t': b['t'], 'o': -b['o'], 'h': -b['l'], 'l': -b['h'], 'c': -b['c'], 'v': b['v']}
              for b in bars]
        r = structure(mb, 'LONG', since_t)
        for k in ('ext', 'mss_level', 'sweep_level'):
            if r.get(k) is not None:
                r[k] = -r[k]
        return r
    # екстремум шукаємо від ~6 год ДО появи монети в моніторі (сканер бачить фандінг
    # із запізненням — мінімум міг бути трохи раніше)
    win = [b for b in bars if b['t'] >= since_t - PRE_TRACK_SEC] if since_t else []
    if len(win) < 3:
        win = bars[-48:]
    lo_i = min(range(len(win)), key=lambda i: win[i]['l'])
    ext = win[lo_i]
    gi = bars.index(ext)
    no_ext = len(bars) - 1 - gi
    hi_piv = [i for i in _pivots(bars, 'h', high=True) if i < gi]
    lo_piv = [i for i in _pivots(bars, 'l', high=False) if i < gi]
    mss_level = bars[hi_piv[-1]]['h'] if hi_piv else None
    mss, mss_t = False, None
    if mss_level is not None:
        for b in bars[gi + 1:]:
            if b['c'] > mss_level:
                mss, mss_t = True, b['t']
                break
    sweep, sweep_level = False, None
    if lo_piv:
        prev_lo = bars[lo_piv[-1]]['l']
        if ext['l'] < prev_lo and any(b['c'] > prev_lo for b in bars[gi:gi + 4]):
            sweep, sweep_level = True, prev_lo
    tr = [b['h'] - b['l'] for b in bars[-14:]]
    atr = sum(tr) / len(tr) if tr else 0.0
    return {'ext': ext['l'], 'ext_t': ext['t'], 'no_ext': no_ext, 'mss': mss, 'mss_t': mss_t,
            'mss_level': mss_level, 'sweep': sweep, 'sweep_level': sweep_level, 'atr': atr}


def volume_view(bars: List[Dict], side: str) -> Dict:
    """Обсяг останньої закритої 15m проти середнього 20 і ТИСК свічок (оцінка
    CVD): Σ обсяг × (2·(c−l)/(h−l) − 1) за 4 свічки / Σ обсяг; + = покупці."""
    if len(bars) < 5:
        return {}
    v = [b['v'] for b in bars]
    base = sum(v[-21:-1]) / max(1, len(v[-21:-1]))
    last = bars[-1]
    num = den = 0.0
    for b in bars[-4:]:
        rng = b['h'] - b['l']
        pos = (2 * (b['c'] - b['l']) / rng - 1) if rng > 0 else 0.0
        num += b['v'] * pos
        den += b['v']
    press = num / den if den > 0 else 0.0
    if side == 'SHORT':
        press = -press
    return {'vol_x': (last['v'] / base) if base > 0 else None, 'press': round(press, 3)}


# ── оцінка і стани ─────────────────────────────────────────────────────────
def score(m: Dict, fh: Dict, ls: Optional[Dict], st: Dict, vv: Dict, side: str) -> Dict:
    """Бали 0–100 за блоками (лише доступні блоки, нормовано)."""
    sgn = 1 if side == 'LONG' else -1        # бік угоди (проти натовпу)
    parts = {}
    r = m.get('rate')
    if r is not None:
        e = _clip(abs(r) / 1.5)
        p = fh.get('pctl')
        if p is not None:
            e = max(e, _clip((0.2 - p) / 0.2))
        parts['funding'] = e
    oi4 = m.get('oi_4h') if m.get('oi_4h') is not None else m.get('oi_1h')
    if oi4 is not None:
        parts['oi'] = _clip(oi4 / 10.0)
    if ls and ls.get('buy') is not None:
        crowd = (1 - ls['buy']) if side == 'LONG' else ls['buy']
        parts['ls'] = _clip((crowd - 0.5) / 0.2)
    if st:
        parts['price'] = (0.4 * _clip(st.get('no_ext', 0) / NO_EXT_BARS)
                          + 0.3 * (1.0 if st.get('sweep') else 0.0)
                          + 0.3 * (1.0 if st.get('mss') else 0.0))
    if vv:
        vx = vv.get('vol_x') or 0
        parts['volume'] = 0.5 * _clip((vx - 1) / 1.5) + 0.5 * _clip(vv.get('press', 0) / 0.5)
    p15, o15 = m.get('p_15m'), m.get('oi_15m')
    if p15 is not None and o15 is not None:
        parts['liq'] = _clip(sgn * p15 / 1.0) * _clip(-o15 / 2.0)
    b = m.get('basis')
    if b is not None:
        db = m.get('basis_1h') or 0.0
        parts['basis'] = 0.5 * _clip(-sgn * b / 0.3) + 0.5 * _clip(sgn * db / 0.1)
    tot_w = sum(WEIGHTS[k] for k in parts)
    val = round(sum(WEIGHTS[k] * v for k, v in parts.items()) / tot_w * 100) if tot_w else 0
    band = next(lbl for lim, lbl in SCORE_BANDS if val >= lim)
    return {'score': val, 'band': band, 'parts': {k: round(v, 2) for k, v in parts.items()},
            'avail': sorted(parts), 'missing': sorted(set(WEIGHTS) - set(parts))}


def stage_step(prev: str, m: Dict, fh: Dict, st: Dict, side: str, entry_thr: float,
               age: float, now: Optional[float] = None) -> Tuple[str, str]:
    """Наступний стан (лише вперед; злам — invalid). → (стан, причина)."""
    if prev in DONE or prev == 'entry':
        return prev, ''
    r = m.get('rate')
    sgn = 1 if side == 'LONG' else -1
    if age > MAX_AGE_SEC:
        return 'invalid', 'час спостереження вийшов (5 діб) без входу'
    if r is not None and entry_thr:
        if (r < 0) != (entry_thr < 0) or abs(r) <= abs(entry_thr) * NORMAL_SHARE:
            return 'invalid', f'дисбаланс зник без сигналу: фандінг {r:+.3f}%'
    ext = is_extreme(r, fh.get('pctl'))
    p1h = m.get('p_1h')
    oi_up = ((m.get('oi_1h') or 0) >= OI_BUILD_1H) or ((m.get('oi_4h') or 0) >= OI_BUILD_4H)
    f1 = m.get('f_1h')
    worse = f1 is not None and (-sgn * f1) <= -FWORSE_1H     # натовп посилюється
    follows = p1h is not None and (sgn * p1h) <= PRICE_STALL_1H
    nxt, why = prev, ''
    if prev == 'watch' and (ext or worse) and oi_up and follows:
        nxt, why = 'accum', 'дисбаланс наростає: ' + ('фандінг екстремальний' if ext else 'фандінг гіршає') + \
            f', OI {m.get("oi_1h") or 0:+.1f}%/1г, ціна йде за натовпом'
    if nxt in ('watch', 'accum') and st:
        stalled = st.get('no_ext', 0) >= NO_EXT_BARS and (p1h is None or sgn * p1h >= -PRICE_STALL_1H)
        turn = []
        # «немає даних» (історії ще < 1 год) ≠ «OI перестав рости»
        if m.get('oi_1h') is not None and m['oi_1h'] <= 0:
            turn.append('OI перестав рости')
        if f1 is not None and sgn * f1 >= FWORSE_1H:
            turn.append('фандінг послаблюється')
        if (m.get('basis_1h') or 0) * sgn > 0:
            turn.append('базис розвертається')
        if stalled and turn and (ext or nxt == 'accum'):
            nxt, why = 'pre', f'ціна не оновлює екстремум {st.get("no_ext")} св. 15m · ' + ', '.join(turn)
    fresh = st.get('mss_t') is not None and (now is None or now - st['mss_t'] <= MSS_FRESH_SEC) \
        if st else False
    if nxt == 'pre' and prev == 'pre' and st and st.get('mss') and fresh:
        nxt, why = 'entry', 'MSS на 15m: закриття за свінгом ' + \
            (f'{st["mss_level"]:.6g}' if st.get('mss_level') else '') + \
            (' після зняття ліквідності' if st.get('sweep') else '')
    return nxt, why


def entry_plan(side: str, price: float, st: Dict) -> Optional[Dict]:
    ext, atr = _f(st.get('ext')), _f(st.get('atr'), 0.0) or 0.0
    if not price or ext is None:
        return None
    sl = ext - SL_ATR_BUF * atr if side == 'LONG' else ext + SL_ATR_BUF * atr
    risk = (price - sl) if side == 'LONG' else (sl - price)
    if risk <= 0:
        return None
    tp = price + TARGET_R * risk if side == 'LONG' else price - TARGET_R * risk
    return {'entry': price, 'sl': sl, 'tp': tp, 'risk_pct': risk / price * 100.0}


SNAP_KEYS = ('price', 'rate', 'f_1h', 'pctl', 'streak', 'oi_1h', 'oi_4h', 'p_1h', 'p_4h',
             'basis', 'basis_1h', 'crowd_share', 'no_ext', 'sweep', 'mss_level', 'ext',
             'vol_x', 'press', 'score', 'band', 'accum_t', 'pre_t', 'age_min', 'oi_usd')


def signal_snapshot(side, crowd, now, m, fh, ls, st, vv, sc, plan, added_at=None,
                    stage_t=None, oi_usd=None) -> Dict:
    """📸 22.12: ЗАГАЛЬНА КАРТИНА в момент сигналу на вхід (ЧИСТА) — коли,
    за якою ціною і що бачив алгоритм: фандінг, OI, ціна, базис, L/S, структура,
    обсяг, бал і рівні плану."""
    m, fh, st, vv, sc = m or {}, fh or {}, st or {}, vv or {}, sc or {}
    buy = _f((ls or {}).get('buy'))
    share = None if buy is None else (1 - buy if crowd == 'SHORT' else buy)
    stage_t = stage_t or {}
    out = {'t': now, 'side': side, 'crowd': crowd,
           'price': _f(m.get('price')), 'rate': _f(m.get('rate')), 'f_1h': _f(m.get('f_1h')),
           'pctl': _f(fh.get('pctl')), 'streak': fh.get('streak'),
           'oi_1h': _f(m.get('oi_1h')), 'oi_4h': _f(m.get('oi_4h')),
           'p_1h': _f(m.get('p_1h')), 'p_4h': _f(m.get('p_4h')),
           'basis': _f(m.get('basis')), 'basis_1h': _f(m.get('basis_1h')),
           'crowd_share': share, 'no_ext': st.get('no_ext'), 'sweep': bool(st.get('sweep')),
           'mss_level': _f(st.get('mss_level')), 'ext': _f(st.get('ext')),
           'vol_x': _f(vv.get('vol_x')), 'press': _f(vv.get('press')),
           'score': sc.get('score'), 'band': sc.get('band'),
           'accum_t': stage_t.get('accum'), 'pre_t': stage_t.get('pre'),
           'age_min': round((now - added_at) / 60.0, 1) if added_at else None,
           'oi_usd': _f(oi_usd)}
    if plan:
        out.update({k: plan.get(k) for k in ('entry', 'sl', 'tp', 'risk_pct')})
    return out


def exit_step(side: str, plan: Dict, price: float, lo: float, hi: float, rate,
              entry_thr: float) -> Tuple[Optional[str], str]:
    """Після ВХОДУ: ціль 2R / стоп / дисбаланс знято (фіксація в плюсі)."""
    if not plan or not price:
        return None, ''
    lo = lo if lo is not None else price
    hi = hi if hi is not None else price
    if side == 'LONG':
        if lo <= plan['sl']:
            return 'sl', 'стоп: ціна повернулась за екстремум'
        if hi >= plan['tp']:
            return 'tp', f'ціль {TARGET_R:g}R досягнута — сквіз відпрацьовано'
        gain = price > plan['entry']
    else:
        if hi >= plan['sl']:
            return 'sl', 'стоп: ціна повернулась за екстремум'
        if lo <= plan['tp']:
            return 'tp', f'ціль {TARGET_R:g}R досягнута — сквіз відпрацьовано'
        gain = price < plan['entry']
    r = _f(rate)
    if gain and r is not None and entry_thr and \
            ((r < 0) != (entry_thr < 0) or abs(r) <= abs(entry_thr) * NORMAL_SHARE):
        return 'norm', f'дисбаланс знято (фандінг {r:+.3f}%) — фіксація в плюсі'
    return None, ''


def risk_gate(plan: Optional[Dict], max_pct) -> str:
    """ЧИСТА (28.12): причина НЕ відкривати тестову угоду через задалекий стоп
    ('' — можна). Тінь пишеться завжди: так видно, що дали відсічені входи."""
    mx = _f(max_pct, 0.0) or 0.0
    rp = _f((plan or {}).get('risk_pct'))
    if mx <= 0 or rp is None or rp <= mx:
        return ''
    return f'стоп {rp:.1f}% від входу > {mx:g}% — тестову угоду не відкрито'


def be_result(res: str, r, mfe_r, be_at: float = BE_AT_R):
    """ЧИСТА (28.12): результат тієї самої тіні з беззбитком — після +be_at·R
    стоп переноситься на вхід, тож вибитий стоп = 0R (комісії не рахуємо)."""
    rr = _f(r)
    if rr is None:
        return None
    if res == 'sl' and (_f(mfe_r, 0.0) or 0.0) >= be_at:
        return 0.0
    return rr


def t2_new(t0: float) -> Dict:
    """ЧИСТА: стан тіні «TP-1 → трейл → підлога TP-2» (одиниці — R від стопу плану)."""
    return {'t0': t0, 'tp1': False, 'part': 0.0, 'rem': 1.0, 'stop': -1.0,
            'peak': 0.0, 'floor': False, 'done': False, 'r': None, 'res': None}


def t2_step(st: Dict, side: str, plan: Dict, px, lo, hi, now: float) -> Dict:
    """ЧИСТА (28.12): один такт тіні. Стоп перевіряється несприятливим екстремумом
    проти стопу ПОПЕРЕДНЬОГО стану (як у трейлах бота), далі пік / TP-1 / трейл /
    підлога. TP-1 (+0.7R) закриває 50 % і ставить беззбиток; далі стоп = пік − 0.5R;
    пік ≥ TP-2 (2R) → стоп не нижче 2R, угода йде далі. Час: 24 год, з підлогою — 48."""
    st = dict(st or t2_new(now))
    if st.get('done') or not plan or not px:
        return st
    lo = lo if lo is not None else px
    hi = hi if hi is not None else px
    adv = result_r(side, plan, lo if side == 'LONG' else hi)
    fav = result_r(side, plan, hi if side == 'LONG' else lo)
    cur = result_r(side, plan, px)
    if adv is None or fav is None or cur is None:
        return st

    def _close(exit_r, res):
        st.update(done=True, res=res, exit_r=round(exit_r, 2), exit_t=now,
                  r=round(st['part'] + st['rem'] * exit_r, 2))
        return st
    if adv <= st['stop']:
        res = 'sl' if not st['tp1'] else ('floor' if st['floor'] else
                                          ('be' if st['stop'] <= 0.001 else 'trail'))
        return _close(st['stop'], res)
    st['peak'] = round(max(st['peak'], fav), 3)
    if not st['tp1'] and st['peak'] >= T2_TP1_R:
        st.update(tp1=True, part=round(T2_PART * T2_TP1_R, 3), rem=1 - T2_PART, stop=0.0, tp1_t=now)
    if st['tp1']:
        st['stop'] = round(max(st['stop'], st['peak'] - T2_TRAIL_R), 3)
        if st['peak'] >= T2_TP2_R:
            st['floor'] = True
            st['stop'] = round(max(st['stop'], T2_TP2_R), 3)
    t0 = st.get('t0')
    if now - (now if t0 is None else t0) >= (T2_MAX_SEC if st['floor'] else SHADOW_SEC):
        return _close(cur, 'time')
    return st


def t2_live(c: Dict) -> bool:
    """ЧИСТА: монету не прибираємо, поки її тінь «TP-1 → трейл» ще відкрита."""
    st = (c.get('trade') or {}).get('t2') or {}
    return bool(st) and not st.get('done')


def t2_stats(rows: List[Dict]) -> Dict:
    """ЧИСТА: порівняння на ТИХ САМИХ входах, де завершились обидві тіні."""
    both = [r for r in rows if r.get('res') and (r.get('t2') or {}).get('done')]
    if not both:
        return {'n': 0}
    n = len(both)
    new = [(_f(r['t2'].get('r'), 0.0) or 0.0) for r in both]
    old = [(_f(r.get('r'), 0.0) or 0.0) for r in both]
    return {'n': n, 'avg_r': round(sum(new) / n, 2), 'old_r': round(sum(old) / n, 2),
            'tp1': sum(1 for r in both if r['t2'].get('tp1')),
            'floor': sum(1 for r in both if r['t2'].get('floor')),
            'better': sum(1 for a, b in zip(new, old) if a > b + 0.01),
            'worse': sum(1 for a, b in zip(new, old) if a < b - 0.01)}


def result_r(side: str, plan: Dict, px: float) -> Optional[float]:
    if not plan or not px:
        return None
    risk = abs(plan['entry'] - plan['sl'])
    if risk <= 0:
        return None
    d = (px - plan['entry']) if side == 'LONG' else (plan['entry'] - px)
    return round(d / risk, 2)


def shadow_stats(rows: List[Dict]) -> Dict:
    done = [r for r in rows if r.get('res')]
    if not done:
        return {'n': 0}
    rs = [r.get('r') or 0.0 for r in done]
    out = {'n': len(done), 'win': sum(1 for r in done if r['res'] == 'tp'),
           'loss': sum(1 for r in done if r['res'] == 'sl'),
           'other': sum(1 for r in done if r['res'] not in ('tp', 'sl')),
           'avg_r': round(sum(rs) / len(rs), 2),
           'mfe_r': round(sum(r.get('mfe_r') or 0 for r in done) / len(done), 2)}
    out['wr'] = round(out['win'] / len(done) * 100)
    be = [be_result(r.get('res'), r.get('r'), r.get('mfe_r')) for r in done]
    be = [x for x in be if x is not None]
    if be:
        out['avg_r_be'] = round(sum(be) / len(be), 2)
    # 28.12: R у відсотках ціни (R × ризик) — при ризику 20 % «+0.3R» це +6 %
    pc = [(_f(r.get('r'), 0.0) or 0.0) * (_f(r.get('risk_pct'), 0.0) or 0.0) for r in done]
    out['avg_pct'] = round(sum(pc) / len(pc), 2)
    t2 = t2_stats(done)
    if t2.get('n'):
        out['t2'] = t2
    gated = [r for r in done if r.get('gate')]
    if gated:
        out['gated'] = len(gated)
        out['gated_r'] = round(sum((_f(r.get('r'), 0.0) or 0.0) for r in gated) / len(gated), 2)
    return out


def shadow_by_kind(rows: List[Dict]) -> Dict:
    """22.12: тінь окремо — 'main' (проти натовпу) і 'post' (після зламу, за натовпом)."""
    return {k: shadow_stats([r for r in rows if (r.get('kind') or 'main') == k])
            for k in ('main', 'post', 'sqz', 'ext')}


def ext_signal(rate, last_t, now: float, thr: float = EXT_RATE,
               cooldown: float = EXT_COOLDOWN_SEC) -> bool:
    """📉 29.12: фандінг ≤ −thr % і попередній такий вхід по монеті ≥ 48 год тому."""
    r = _f(rate)
    if r is None or thr <= 0 or r > -thr:
        return False
    return not last_t or now - float(last_t) >= cooldown


def ext_plan(price, bars: List[Dict]) -> Optional[Dict]:
    """📉 SHORT: стоп = максимум останніх 8 год (32 закриті 15m) + 0.1·ATR,
    але не далі EXT_STOP_MAX_PCT від входу; ціль 2R. Без свічок — стоп 5 %."""
    px = _f(price)
    if not px or px <= 0:
        return None
    cap = px * (1 + EXT_STOP_MAX_PCT / 100.0)
    sl = cap
    bs = (bars or [])[-EXT_LOOK_BARS:]
    if len(bs) >= 15:
        trs = [max(b['h'] - b['l'], abs(b['h'] - a['c']), abs(b['l'] - a['c']))
               for a, b in zip(bs[-15:-1], bs[-14:])]
        atr = sum(trs) / len(trs) if trs else 0.0
        hi = max(b['h'] for b in bs) + SL_ATR_BUF * atr
        if hi > px:
            sl = min(hi, cap)
    risk = sl - px
    if risk <= 0:
        return None
    return {'entry': px, 'sl': sl, 'tp': px - TARGET_R * risk, 'risk_pct': risk / px * 100.0,
            'kind': 'ext', 'sl_src': 'hi8h' if sl < cap - 1e-12 else 'cap5'}


# ── 📉 ПІСЛЯ ЗЛАМУ: продовження руху за натовпом (22.12) ───────────────────
def break_kind(crowd: Optional[str], px0, px_now) -> Tuple[str, Optional[float]]:
    """ЧИСТА: чим закінчився дисбаланс, що знявся без нашого входу.
    → ('trend' | 'squeezed' | 'flat', рух % у бік натовпу від входу в моніторинг).
    trend — ціна пішла ЗА натовпом ≥ POST_TREND_PCT (натовп мав рацію, тренд сильний,
    «палива» для сквізу вже немає) → кандидат на продовження; squeezed — ціна
    пішла ПРОТИ натовпу (сквіз пройшов без нас) → не беремо; flat — нічого."""
    a, b = _f(px0), _f(px_now)
    if not a or not b or crowd not in ('LONG', 'SHORT'):
        return 'flat', None
    mv = (b / a - 1) * 100.0 * (1 if crowd == 'LONG' else -1)
    if mv >= POST_TREND_PCT:
        return 'trend', round(mv, 2)
    if mv <= -POST_TREND_PCT:
        return 'squeezed', round(mv, 2)
    return 'flat', round(mv, 2)


def post_step(bars: List[Dict], side: str, t0: float, px0, now: Optional[float] = None) -> Dict:
    """ЧИСТА: структура «після зламу» на ЗАКРИТИХ 15m для входу в бік `side`
    (= бік натовпу, продовження). Для SHORT: екстремум = найнижчий low від `t0`;
    ↩ відкат = найвищий high ПІСЛЯ екстремуму, якщо ≥ PULL_ATR·ATR; ⚡ вхід —
    свіжа (≤ MSS_FRESH_SEC) закрита свічка ПІСЛЯ вершини відкату нижче рівня
    зламу (останній свінг-low між екстремумом і вершиною відкату). Відкат, що
    перекрив > POST_MAX_RETRACE руху від `px0`, — тренд зламано. LONG — дзеркально.
    → {'stage': brk|pull|pentry|invalid, 'why', 'ext', 'pull_hi', 'level', 'atr', 'mss_t'}."""
    if not bars or len(bars) < 5:
        return {'stage': 'brk', 'why': ''}
    if side == 'LONG':      # дзеркало: працюємо з SHORT-логікою на віддзеркалених цінах
        mb = [{'t': b['t'], 'o': -b['o'], 'h': -b['l'], 'l': -b['h'], 'c': -b['c'], 'v': b['v']}
              for b in bars]
        r = post_step(mb, 'SHORT', t0, (-_f(px0)) if _f(px0) else None, now)
        for k in ('ext', 'pull_hi', 'level'):
            if r.get(k) is not None:
                r[k] = -r[k]
        return r
    idx = [i for i, b in enumerate(bars) if b['t'] >= (t0 or 0)] or list(range(max(0, len(bars) - 48), len(bars)))
    ei = min(idx, key=lambda i: bars[i]['l'])
    ext = bars[ei]['l']
    tr = [b['h'] - b['l'] for b in bars[-14:]]
    atr = sum(tr) / len(tr) if tr else 0.0
    out = {'stage': 'brk', 'why': '', 'ext': ext, 'ext_t': bars[ei]['t'], 'atr': atr,
           'pull_hi': None, 'level': None, 'mss_t': None}
    after = list(range(ei + 1, len(bars)))
    if not after:
        out['why'] = f'новий екстремум {ext:.6g} — чекаємо відкат'
        return out
    pi = max(after, key=lambda i: bars[i]['h'])
    ph = bars[pi]['h']
    out['pull_hi'], out['pull_t'] = ph, bars[pi]['t']
    # верх руху — найвищий high від початку спостереження до екстремуму (і ціна входу в моніторинг)
    top = max([bars[i]['h'] for i in idx if i <= ei] + ([_f(px0)] if _f(px0) else []))
    leg = top - ext
    if leg > 0 and ph - ext > POST_MAX_RETRACE * leg:
        out['stage'] = 'invalid'
        out['why'] = f'відкат перекрив {(ph - ext) / leg * 100:.0f}% руху — тренд зламано'
        return out
    if atr <= 0 or ph - ext < PULL_ATR * atr:
        out['why'] = f'екстремум {ext:.6g} · відкат ще замалий ({(ph - ext) / atr if atr else 0:.1f}·ATR)'
        return out
    lows = [i for i in _pivots(bars, 'l', high=False) if ei < i < pi]
    if lows:
        lvl = bars[lows[-1]]['l']
    else:
        # монотонний відкат без свінгу → останній «higher low»: мінімум двох свічок біля вершини
        seg = bars[max(ei + 1, pi - 1):pi + 1]
        lvl = min(b['l'] for b in seg)
    out['level'] = lvl
    out['stage'] = 'pull'
    out['why'] = f'відкат до {ph:.6g} ({(ph - ext) / atr:.1f}·ATR) — чекаємо злам нижче {lvl:.6g}'
    for b in bars[pi + 1:]:
        if b['c'] < lvl:
            out['mss_t'] = b['t']
            break
    if out['mss_t'] is not None and (now is None or now - out['mss_t'] <= MSS_FRESH_SEC):
        out['stage'] = 'pentry'
        out['why'] = f'злам відкату: закриття 15m нижче {lvl:.6g} — продовження руху'
    return out


def post_plan(side: str, price: float, ps: Dict) -> Optional[Dict]:
    """ЧИСТА: вхід «після зламу». Стоп — за вершиною відкату ± 0.1·ATR, ціль 2R,
    TP-1 (для статистики) — екстремум тренду."""
    ph, atr = _f(ps.get('pull_hi')), _f(ps.get('atr'), 0.0) or 0.0
    if not price or ph is None:
        return None
    sl = ph + SL_ATR_BUF * atr if side == 'SHORT' else ph - SL_ATR_BUF * atr
    risk = (sl - price) if side == 'SHORT' else (price - sl)
    if risk <= 0:
        return None
    tp = price - TARGET_R * risk if side == 'SHORT' else price + TARGET_R * risk
    return {'entry': price, 'sl': sl, 'tp': tp, 'tp1': _f(ps.get('ext')),
            'risk_pct': risk / price * 100.0}


# ── 🚀 ПІСЛЯ СКВІЗУ: вхід у бік натовпу на виснаженні руху (23.12) ───────
def pump_exhausted(pump: Optional[Dict]) -> Optional[bool]:
    """ЧИСТА: що каже Фаза імпульсу про вершину. True — 🔥 виснаження / 📉 падіння
    (або бал виснаження ≥ SQZ_PUMP_EXH); False — рух ще живий (🚀 / 📈);
    None — Фаза імпульсу монету не веде / даних немає (вирішує лише структура)."""
    if not pump:
        return None
    stg = pump.get('stage')
    if stg in ('exhaust', 'drop') or (_f(pump.get('exh'), 0) or 0) >= SQZ_PUMP_EXH:
        return True
    if stg in ('ignite', 'pump'):
        return False
    return None


def sqz_step(prev: str, bars: List[Dict], side: str, t0: float, now: Optional[float] = None,
             pump: Optional[Dict] = None) -> Dict:
    """ЧИСТА: сценарій «після сквізу» на ЗАКРИТИХ 15m для входу в бік `side`
    (= бік натовпу; для від'ємного фандінгу — SHORT після пампу).
    🚀 sqz — сквіз триває; 🔥 sexh — вершина ≥ NO_EXT_BARS свічок не оновлюється
    і Фаза імпульсу не каже, що рух ще живий; ⚡ sentry — після 🔥 свіже закриття 15m
    за останнім свінгом (MSS) проти руху сквізу. Нова вершина після 🔥 — назад у 🚀.
    → {'stage', 'why', 'st' (структура), 'exh_src'}."""
    st = structure(bars or [], side, t0) if bars else {}
    if st and st.get('mss_level') is None and st.get('ext_t') is not None:
        # монотонний сквіз без свінгу до вершини → рівень зламу = останній «higher low»:
        # мінімум (SHORT) / максимум (LONG) двох свічок перед вершиною
        gi = next((i for i, b in enumerate(bars) if b['t'] == st['ext_t']), None)
        if gi is not None and gi >= 2:
            seg = bars[gi - 2:gi]
            lvl = min(b['l'] for b in seg) if side == 'SHORT' else max(b['h'] for b in seg)
            st = dict(st, mss_level=lvl, mss=False, mss_t=None)
            for b in bars[gi + 1:]:
                if (b['c'] < lvl) if side == 'SHORT' else (b['c'] > lvl):
                    st['mss'], st['mss_t'] = True, b['t']
                    break
    out = {'stage': prev if prev in SQZ else 'sqz', 'why': '', 'st': st, 'exh_src': None}
    if not st or st.get('ext') is None:
        out['why'] = 'чекаємо 15m-свічки'
        return out
    top = 'вершина' if side == 'SHORT' else 'дно'
    ne = st.get('no_ext') or 0
    pe = pump_exhausted(pump)
    if ne < NO_EXT_BARS:
        if prev == 'sexh':
            out['stage'], out['why'] = 'sqz', f'нова {top} {st["ext"]:.6g} — сквіз продовжився'
        else:
            out['why'] = f'{top} {st["ext"]:.6g} оновлюється — сквіз ще триває'
        return out
    if pe is False:
        out['stage'] = 'sqz'
        out['why'] = f'{top} {st["ext"]:.6g} стоїть {ne} св., але Фаза імпульсу: рух ще живий'
        return out
    src = 'pump' if pe else 'structure'
    out['exh_src'] = src
    fresh = st.get('mss_t') is not None and (now is None or now - st['mss_t'] <= MSS_FRESH_SEC)
    if prev == 'sexh' and st.get('mss') and fresh:
        out['stage'] = 'sentry'
        out['why'] = ('злам 15m: закриття за свінгом '
                      + (f'{st["mss_level"]:.6g}' if st.get('mss_level') else '')
                      + ' після виснаження сквізу')
        return out
    out['stage'] = 'sexh'
    out['why'] = (f'{top} {st["ext"]:.6g} не оновлюється {ne} св. 15m'
                  + (' · Фаза імпульсу: 🔥 виснаження' if src == 'pump' else ' · за структурою')
                  + ' — чекаємо злам 15m')
    return out


# ── рушій ──────────────────────────────────────────────────────────────────
class FundingWatch:
    def __init__(self, db=None, get_symbols: Callable = None, tickers: Callable = None,
                 fetch_bars: Callable = None, fetch_ls: Callable = None,
                 fetch_fhist: Callable = None, threshold: Callable = None,
                 log: Callable = None, pump: Callable = None, trade: Callable = None,
                 spring: Callable = None):
        self._db = db
        self._spring = spring or _default_spring   # 🎯 24.12: заряд Пружини (лише памʼять)
        self._pump = pump
        self._trade = trade            # 💰 24.12: відкриття paper-угоди за сигналом (хук)
        self._to_trade: List[tuple] = []
        self._get_symbols = get_symbols or (lambda: [])
        self._tickers = tickers or (lambda: {})
        self._fetch_bars = fetch_bars or (lambda s: [])
        self._fetch_ls = fetch_ls or (lambda s: None)
        self._fetch_fhist = fetch_fhist or (lambda s: [])
        self._threshold = threshold or (lambda: -1.0)
        self._log = log or (lambda *a, **k: None)
        self._lock = threading.RLock()
        self._coins: Dict[str, Dict] = {}
        self._shadow: List[Dict] = []
        self._settings = {'enabled': True, 'show_min_pct': SHOW_MIN_PCT,
                          'main_sides': list(MAIN_SIDES), 'post_sides': list(POST_SIDES),
                          'sqz_sides': list(SQZ_SIDES), 'paper': True, 'early': True,
                          'early_filter': True, 'max_risk_pct': MAX_RISK_PCT,
                          'ext_short': True, 'ext_rate': EXT_RATE}
        self._stats = {'tick_at': 0.0, 'sample_at': 0.0, 'bars_at': 0.0, 'errors': 0,
                       'last_err': '', 'added': 0}
        self._last_sample = 0.0
        self._bars_mark = 0
        self._dirty = False
        self._persist_at = 0.0
        self._ignore: Dict[str, float] = {}
        self._thread = None
        self._stop = threading.Event()
        self._load()

    # ── налаштування / персист ───────────────────────────────────────────
    def _load(self):
        if not self._db:
            return
        try:
            s = self._db.get_setting(DB_SETTINGS, None)
            if isinstance(s, str):
                s = json.loads(s)
            if isinstance(s, dict):
                self._settings.update({k: v for k, v in s.items()
                                       if k in ('enabled', 'show_min_pct', 'main_sides', 'post_sides', 'sqz_sides',
                                                'paper', 'early', 'early_filter', 'max_risk_pct',
                                                'ext_short', 'ext_rate')})
        except Exception:
            pass
        try:
            raw = self._db.get_setting(DB_KEY, None)
            if isinstance(raw, str):
                raw = json.loads(raw)
            if isinstance(raw, dict):
                now = time.time()
                for S, c in (raw.get('coins') or {}).items():
                    if not isinstance(c, dict):
                        continue
                    # старий запис (до 22.12 b) — уже в моніторингу
                    c.setdefault('promoted', True)
                    if c.get('promoted'):
                        c.setdefault('promoted_at', c.get('added_at'))
                        if now - (c.get('promoted_at') or 0) > MAX_AGE_SEC + LINGER_SEC:
                            continue
                    elif now - (c.get('seen_at') or c.get('added_at') or 0) > PRE_DROP_SEC:
                        continue
                    if c.get('stage') == 'invalid':
                        continue
                    c.setdefault('stage', 'watch')
                    c.setdefault('samples', [])
                    c.setdefault('events', [])
                    c['bars'] = []
                    c.pop('bars_mark', None)     # свічки не зберігаються → дотягнемо одразу
                    c['restored'] = True
                    if c.get('f0') is None:
                        for smp in c['samples']:
                            fund_track(c, smp[1] if len(smp) > 1 else None, smp[0])
                    # 22.12: старий запис, що потрапив у моніторинг, не досягнувши
                    # порогу (до 22.12 c) → назад у «збираємо дані»
                    fm = _f(c.get('fmax'))
                    if (c.get('promoted') and c.get('stage') not in ('entry', 'exit') + POST + SQZ
                            and not c.get('early') and (fm is None or abs(fm) < self.show_min() - 1e-9)):
                        c['promoted'] = False
                        c.pop('promoted_at', None)
                        c['stage'] = 'watch'
                        c['seen_at'] = now
                    self._coins[S] = c
                self._ignore = {str(k): _f(v) for k, v in (raw.get('ignore') or {}).items()
                                if _f(v) and now - _f(v) < IGNORE_SEC}
                self._stats['restored'] = len(self._coins)
                self._stats['restored_ts'] = _f(raw.get('ts'))
                self._shadow = [x for x in (raw.get('shadow') or []) if isinstance(x, dict)][-SHADOW_MAX:]
        except Exception as e:
            print(f'[FUND-WATCH] load error: {e}')

    def _persist(self, force=False):
        if not self._db or (not self._dirty and not force):
            return
        now = time.time()
        if not force and now - self._persist_at < PERSIST_SEC:
            return
        with self._lock:
            coins = {}
            for S, c in self._coins.items():
                d = {k: v for k, v in c.items() if k not in ('bars', 'restored', 'samples')}
                d['samples'] = [[int(smp[0])] + [_rnd(x) for x in smp[1:]] for smp in c.get('samples') or [] if smp]
                coins[S] = d
            blob = {'coins': coins, 'ignore': dict(self._ignore),
                    'shadow': self._shadow[-SHADOW_MAX:], 'ts': now}
        try:
            self._db.set_setting(DB_KEY, blob)
            self._dirty = False
            self._persist_at = now
        except Exception as e:
            print(f'[FUND-WATCH] persist error: {e}')

    def remove(self, symbol: str, now: Optional[float] = None) -> Dict:
        """22.12: ✕ видалити монету з моніторингу вручну. Сканер не поверне
        її IGNORE_SEC (24 год); тінь угоди, якщо була, лишається в журналі."""
        now = time.time() if now is None else now
        S = str(symbol or '').upper().strip()
        if not S:
            return {'ok': False, 'error': 'symbol'}
        with self._lock:
            had = self._coins.pop(S, None) is not None
            self._ignore[S] = now
            self._dirty = True
        try:
            self._log(S, 'fund_stage', '💰 Funding: ✕ видалено з моніторингу вручну', source='FUND',
                      extra={'stage': 'removed'})
        except Exception:
            pass
        self._persist(force=True)
        return {'ok': True, 'symbol': S, 'removed': had}

    def paper_on(self) -> bool:
        return bool(self._settings.get('paper', True))

    def filter_on(self) -> bool:
        """🎯 24.12: до моніторингу ведемо лише кандидатів (`early_candidate`)."""
        return bool(self._settings.get('early_filter', True))

    def _is_cand(self, c: Dict, now: float) -> bool:
        if c.get('promoted') or not self.filter_on():
            return True
        return (c.get('cand_until') or 0) > now

    def _cand_update(self, now: float) -> None:
        """Хто з «👁 збираємо дані» — кандидат (дані вже є, мережі не треба)."""
        if not self.filter_on():
            return
        with self._lock:
            pre = [(S, c) for S, c in self._coins.items()
                   if not c.get('promoted') and c['stage'] not in DONE and c.get('samples')]
        if not pre:
            return
        syms = [S for S, _ in pre]
        try:
            spring = self._spring(syms) or {}
        except Exception:
            spring = {}
        try:
            pump = self._pump_view(syms) or {}
        except Exception:
            pump = {}
        n = 0
        with self._lock:
            for S, c in pre:
                ok, why = early_candidate(metrics(c['samples'], now), spring.get(S), pump.get(S))
                if ok:
                    if (c.get('cand_until') or 0) <= now:
                        self._ev(c, now, 'cand', f'🎯 кандидат: {why} — алгоритм веде монету')
                    c['cand_until'], c['cand_why'] = now + CAND_HOLD_SEC, why
                elif (c.get('cand_until') or 0) <= now:
                    c['cand_why'] = why
                if (c.get('cand_until') or 0) > now:
                    n += 1
            self._stats['cand_n'] = n
            self._stats['pre_n'] = len(pre)

    def _pump_view(self, syms):
        if self._pump:
            return self._pump(syms)
        mod = sys.modules.get('detection.pump_phase')
        r = mod.get_pump_radar() if mod and hasattr(mod, 'get_pump_radar') else None
        return r.view(syms) if r else {}

    def early_on(self) -> bool:
        return bool(self._settings.get('early', True))

    def is_enabled(self) -> bool:
        return bool(self._settings.get('enabled', True))

    def max_risk(self) -> float:
        return max(0.0, _f(self._settings.get('max_risk_pct'), MAX_RISK_PCT))

    def ext_on(self) -> bool:
        return bool(self._settings.get('ext_short', True))

    def ext_rate(self) -> float:
        return max(0.05, _f(self._settings.get('ext_rate'), EXT_RATE))

    def show_min(self) -> float:
        return max(0.0, _f(self._settings.get('show_min_pct'), SHOW_MIN_PCT))

    def sides(self, key: str) -> Tuple[str, ...]:
        v = self._settings.get(key)
        dfl = {'main_sides': MAIN_SIDES, 'sqz_sides': SQZ_SIDES}.get(key, POST_SIDES)
        out = tuple(x for x in (v if isinstance(v, (list, tuple)) else dfl) if x in ('LONG', 'SHORT'))
        return out

    def update_settings(self, patch: Dict) -> Dict:
        for k in ('main_sides', 'post_sides', 'sqz_sides'):
            if k in (patch or {}) and isinstance(patch[k], (list, tuple)):
                self._settings[k] = [x for x in ('LONG', 'SHORT') if x in patch[k]]
        for k in ('enabled', 'paper', 'early', 'early_filter', 'ext_short'):
            if k in (patch or {}):
                self._settings[k] = bool(patch[k])
        if 'max_risk_pct' in (patch or {}):
            v = _f(patch['max_risk_pct'])
            if v is not None:
                self._settings['max_risk_pct'] = round(min(50.0, max(0.0, v)), 2)
        if 'ext_rate' in (patch or {}):
            v = _f(patch['ext_rate'])
            if v is not None:
                self._settings['ext_rate'] = round(min(10.0, max(0.05, abs(v))), 3)
        if 'show_min_pct' in (patch or {}):
            v = _f(patch['show_min_pct'])
            if v is not None:
                self._settings['show_min_pct'] = round(min(10.0, max(0.0, v)), 3)
        saved = True
        if self._db:
            try:
                if self._db.set_setting(DB_SETTINGS, dict(self._settings)) is False:
                    saved = False
            except Exception:
                saved = False
        if self.is_enabled():
            self.start()
        out = dict(self._settings)
        out['saved'] = saved
        return out

    # ── такт ──────────────────────────────────────────────────────────────
    def tick(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        self._stats['tick_at'] = now
        if not self.is_enabled():
            return
        thr = _f(self._threshold(), -1.0)
        # 1. монети зі сканера — СЛІДКУЄМО від першої появи (дані збираємо одразу);
        #    у таблицю моніторингу — коли |фандінг| ≥ порогу (`show_min_pct`, деф. 1%).
        #    Монету в моніторингу ведемо й тоді, коли сканер її прибрав.
        scan = [str(s).upper() for s in (self._get_symbols() or [])]
        with self._lock:
            for S in [k for k, t in self._ignore.items() if now - t > IGNORE_SEC]:
                del self._ignore[S]
            for S in scan:
                if S in self._ignore:
                    continue
                c = self._coins.get(S)
                if c is None:
                    if sum(1 for x in self._coins.values() if not x.get('promoted')) >= PRE_MAX:
                        continue
                    c = self._coins[S] = {'symbol': S, 'added_at': now, 'stage': 'watch',
                                          'stage_t': {}, 'samples': [], 'events': [],
                                          'entry_thr': thr, 'ls': None, 'ls_at': 0, 'fhist': [],
                                          'fhist_at': 0, 'bars': [], 'bars_t': 0,
                                          'promoted': False}
                    self._ev(c, now, 'scan', 'монета з 💰 Funding Rate Scanner — збираємо дані')
                    self._stats['added'] += 1
                    self._dirty = True
                c['seen_at'] = now
            for S in [S for S, c in self._coins.items()
                      if not c.get('promoted') and now - (c.get('seen_at') or c['added_at']) > PRE_DROP_SEC]:
                del self._coins[S]
                self._dirty = True
        # 2. семпли раз на хвилину (один запит на всі монети)
        if now - self._last_sample >= SAMPLE_SEC:
            self._last_sample = now
            self._sample(now)
        # 2б. 🎯 24.12: хто до моніторингу — кандидат (заряджена / розряджається)
        self._cand_update(now)
        # 3. 15m-свічки, L/S, історія фандінгу — по монетах, коли настав час
        self._fetch_extras(now)
        # 4. стани
        self._decide(now, thr)
        # 4б. 💰 24.12: тестові угоди за сигналами входу (поза замком монітора)
        self._trade_flush(now)
        # 5. прибирання завершених: ✕ злам — одразу (критерії вже не виконуються),
        #    🏁 тінь — показуємо ще LINGER_SEC
        with self._lock:
            for S in [S for S, c in self._coins.items()
                      if c['stage'] == 'invalid'
                      or (c['stage'] in DONE and now - (c.get('done_at') or now) > LINGER_SEC
                          and not t2_live(c))]:
                del self._coins[S]
                self._dirty = True
        self._persist()

    def _sample(self, now):
        try:
            tk = self._tickers() or {}
        except Exception as e:
            self._err(e)
            return
        self._stats['sample_at'] = now
        with self._lock:
            for S, c in self._coins.items():
                t = tk.get(S)
                if not t:
                    continue
                c['samples'].append([now, _f(t.get('rate')), _f(t.get('price')), _f(t.get('oi')),
                                     _f(t.get('mark')), _f(t.get('index'))])
                c['samples'] = (thin_samples(c['samples'], now) if c.get('promoted')
                                else thin_pre(c['samples'], now))
                c.pop('restored', None)
                fund_track(c, t.get('rate'), now)
                self._promote(c, t.get('rate'), now)
                c['vol24h'] = _f(t.get('turnover'))
                c['next_ms'] = t.get('next_ms')
                lo, hi = c.get('px_lo'), c.get('px_hi')
                p = _f(t.get('price'))
                if p:
                    c['px_lo'] = p if lo is None else min(lo, p)
                    c['px_hi'] = p if hi is None else max(hi, p)
            self._dirty = True

    def _promote(self, c: Dict, rate, now: float) -> None:
        if c.get('promoted') or not promote_ok(rate, self.show_min()):
            return
        if sum(1 for x in self._coins.values() if x.get('promoted') and x['stage'] in ACTIVE + POST + SQZ) >= MAX_COINS:
            return
        c['promoted'], c['promoted_at'] = True, now
        c['px0'] = (c['samples'][-1][2] if c.get('samples') and len(c['samples'][-1]) > 2 else None)
        c['stage'], c['stage_t'] = 'watch', {'watch': now}
        self._set_stage(c, 'watch', now, f'фандінг {_f(rate):+.3f}% ≥ {self.show_min():g}% — у моніторинг'
                        + (f' (у сканері з {time.strftime("%d.%m %H:%M", time.gmtime(c["added_at"]))} UTC)'
                           if now - c['added_at'] > 120 else ''))

    def _promote_early(self, c: Dict, rate, now: float, nxt: str) -> bool:
        """⚡ 24.12: монета ще під порогом таблиці, але алгоритм уже бачить
        корисну подію (накопичення / виснаження / вхід) → у моніторинг ОДРАЗУ."""
        if sum(1 for x in self._coins.values() if x.get('promoted') and x['stage'] in ACTIVE + POST + SQZ) >= MAX_COINS:
            return False
        c['promoted'], c['promoted_at'], c['early'] = True, c.get('added_at') or now, True
        c['px0'] = self._px0(c)
        self._stats['early'] = self._stats.get('early', 0) + 1
        self._ev(c, now, 'watch', f'⚡ рання подія до порогу {self.show_min():g}% '
                 f'(фандінг {_f(rate, 0):+.3f}%) — у моніторинг негайно: {STAGE_UA.get(nxt, nxt)}')
        return True

    def _fetch_extras(self, now):
        mark = int((now - SETTLE_SEC) // BAR15)
        jobs = []
        with self._lock:
            for S, c in self._coins.items():
                if c['stage'] in DONE:
                    continue
                pre = not c.get('promoted')
                if pre and (not self.early_on() or not self._is_cand(c, now)):
                    continue
                need = []
                if c.get('bars_mark') != mark:
                    need.append('bars')
                # до моніторингу L/S не тягнемо (найчастіший запит) — бал без нього
                if not pre and now - (c.get('ls_at') or 0) >= LS_SEC:
                    need.append('ls')
                if now - (c.get('fhist_at') or 0) >= FHIST_SEC:
                    need.append('fhist')
                if need:
                    jobs.append((S, need))
        if not jobs:
            return

        def _one(job):
            S, need = job
            out = {}
            try:
                if 'bars' in need:
                    out['bars'] = closed15(self._fetch_bars(S), now)
                if 'ls' in need:
                    out['ls'] = self._fetch_ls(S)
                if 'fhist' in need:
                    out['fhist'] = self._fetch_fhist(S)
            except Exception as e:
                out['err'] = str(e)
            return S, need, out

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            res = list(ex.map(_one, jobs))
        with self._lock:
            for S, need, out in res:
                c = self._coins.get(S)
                if not c:
                    continue
                if out.get('err'):
                    self._err(out['err'])
                if 'bars' in need and out.get('bars'):
                    c['bars'] = out['bars']
                    c['bars_mark'] = mark
                if 'ls' in need:
                    c['ls_at'] = now
                    if out.get('ls'):
                        c['ls'] = out['ls']
                if 'fhist' in need:
                    c['fhist_at'] = now
                    if out.get('fhist'):
                        h = [x for x in out['fhist'] if x is not None]
                        pts = [[int(_f(x[0], 0) or 0), _f(x[1])] for x in h
                               if isinstance(x, (list, tuple)) and len(x) > 1 and _f(x[1]) is not None]
                        if pts:
                            c['fhist_pts'] = pts[-200:]
                            c['fhist'] = [v for _, v in pts][-200:]
                        else:
                            c['fhist'] = [x for x in h if not isinstance(x, (list, tuple))][-200:]
            self._stats['bars_at'] = now

    def _decide(self, now, thr):
        # 23.12: помилка ОДНІЄЇ монети більше не зупиняє решту — раніше виняток
        # переривав увесь прохід, і монети після неї лишались без показників
        # (порожні OI / Ціна в таблиці), а етапи не рухались.
        with self._lock:
            bad = {}
            for S, c in list(self._coins.items()):
                if c['stage'] in DONE and c['samples'] and t2_live(c):
                    # 🧪 28.12: тінь «TP-1 → трейл» живе довше за стару (до 48 год)
                    try:
                        self._t2_tick(S, c, metrics(c['samples'], now).get('price'), now)
                    finally:
                        c.pop('px_lo', None)
                        c.pop('px_hi', None)
                    continue
                if c['samples']:
                    try:
                        self._ext_tick(S, c, now)       # 📉 29.12: окремо від етапів
                    except Exception as e:
                        bad[S] = f'ext {type(e).__name__}: {e}'[:160]
                if c['stage'] in DONE or not c['samples']:
                    continue
                if not c.get('promoted') and (not self.early_on() or not self._is_cand(c, now)):
                    continue
                try:
                    self._decide_one(S, c, now)
                except Exception as e:
                    bad[S] = f'{type(e).__name__}: {e}'[:160]
                    self._err(f'{S}: {e}')
            self._stats['coin_errors'] = bad

    def _decide_one(self, S, c, now):
        if True:
            if True:
                m = metrics(c['samples'], now)
                rate = m.get('rate')
                self._t2_tick(S, c, m.get('price'), now)
                if c.get('crowd') is None:
                    c['crowd'] = crowd_side(rate if rate is not None else c.get('entry_thr'))
                if c['stage'] in SQZ:
                    c['view'] = dict(c.get('view') or {}, m=m)
                    self._sqz_decide(c, m, now)
                    return
                if c['stage'] in POST:
                    v = c.get('view') or {}
                    c['view'] = dict(v, m=m)          # 23.12: OI / ціна живі й після зламу
                    self._post_decide(c, m, now, rate)
                    return
                side = opp_side(c.get('crowd'))
                if side is None:
                    c['view'] = dict(c.get('view') or {}, m=m)
                    return
                c['side'] = side
                fh = fund_history_stats(c.get('fhist'), rate)
                st = structure(c.get('bars') or [], side, c.get('added_at') or 0) if c.get('bars') else {}
                vv = volume_view(c.get('bars') or [], side)
                sc = score(m, fh, c.get('ls'), st, vv, side)
                c['view'] = {'m': m, 'fh': fh, 'st': st, 'vv': vv, 'sc': sc}
                prev = c['stage']
                if prev == 'entry':
                    px = m.get('price')
                    plo, phi = c.pop('px_lo', px), c.pop('px_hi', px)
                    tr = c.get('trade') or {}
                    if px and tr:
                        rr = result_r(side, tr, px)
                        tr['mfe_r'] = max(tr.get('mfe_r') or 0.0,
                                          result_r(side, tr, phi if side == 'LONG' else plo) or 0.0)
                        tr['r'] = rr
                        why_k, why = exit_step(side, tr, px, plo, phi, rate, c.get('entry_thr'))
                        if not why_k and now - (tr.get('t') or now) >= SHADOW_SEC:
                            why_k, why = 'time', 'тінь 24 год завершена'
                        if why_k:
                            exit_px = tr['sl'] if why_k == 'sl' else (tr['tp'] if why_k == 'tp' else px)
                            tr['res'], tr['r'], tr['exit'] = why_k, result_r(side, tr, exit_px), exit_px
                            tr['exit_t'] = now
                            self._set_stage(c, 'exit', now, why + f' · {tr["r"]:+.2f}R')
                            self._shadow.append(dict(tr, symbol=S, side=side))
                            self._shadow = self._shadow[-SHADOW_MAX:]
                    return
                c.pop('px_lo', None)
                c.pop('px_hi', None)
                nxt, why = stage_step(prev, m, fh, st, side, c.get('entry_thr'),
                                      now - (c.get('promoted_at') or c['added_at']), now)
                if nxt == prev:
                    return
                if not c.get('promoted'):
                    # ⚡ 24.12: корисна подія ДО порогу таблиці — реагуємо негайно:
                    # монета одразу переходить у моніторинг і далі йде алгоритмом
                    if nxt not in ('accum', 'pre', 'entry'):
                        return           # злам / таймаут до моніторингу — просто чекаємо
                    if not self._promote_early(c, rate, now, nxt):
                        return
                if nxt == 'invalid' and why.startswith('дисбаланс зник'):
                    if self._post_start(c, m, now, why):
                        return
                if nxt == 'entry' and side not in self.sides('main_sides'):
                    # 22.12: основний сценарій — лише дозволений бік; монета чекає далі на ⚡
                    if c.get('side_block') != side:
                        c['side_block'] = side
                        self._ev(c, now, 'pre', f'сигнал {side} пропущено — основний сценарій лише '
                                 + ('/'.join(self.sides('main_sides')) or 'вимкнено'))
                        self._dirty = True
                    return
                if nxt == 'entry':
                    plan = entry_plan(side, m.get('price'), st)
                    if not plan:
                        return
                    _oi = (c['samples'][-1][3] if c['samples'] and len(c['samples'][-1]) > 3 else None)
                    snap = signal_snapshot(side, c.get('crowd'), now, m, fh, c.get('ls'), st, vv, sc,
                                           plan, c.get('added_at'), c.get('stage_t'), _oi)
                    c['trade'] = dict(plan, t=now, score=sc['score'], rate=rate, mfe_r=0.0, snap=snap)
                    self._persist_at = 0   # 📸 сигнал записуємо в БД одразу
                    why += f' · вхід {plan["entry"]:.6g}, стоп {plan["sl"]:.6g}, ціль {plan["tp"]:.6g}'
                self._set_stage(c, nxt, now, why)

    # ── 📉 після зламу ─────────────────────────────────────────────────────
    def _px0(self, c):
        if _f(c.get('px0')):
            return c['px0']
        t0 = c.get('promoted_at') or c.get('added_at') or 0
        for smp in c.get('samples') or []:
            if smp[0] >= t0 and len(smp) > 2 and _f(smp[2]):
                return smp[2]
        return None

    def _post_start(self, c, m, now, why) -> bool:
        """Злам без сквізу, ціна пішла ЗА натовпом → «після зламу» (True); інакше ✕."""
        kind, mv = break_kind(c.get('crowd'), self._px0(c), m.get('price'))
        if kind == 'trend' and c.get('crowd') not in self.sides('post_sides'):
            kind = 'side_off'
        self._stats['brk_' + kind] = self._stats.get('brk_' + kind, 0) + 1
        if kind == 'squeezed' and c.get('crowd') in self.sides('sqz_sides'):
            # 🚀 23.12: сквіз пройшов без нас — шукаємо вхід у бік натовпу на виснаженні
            self._stats['sqz_started'] = self._stats.get('sqz_started', 0) + 1
            c['sqz'] = {'t': now, 'side': c.get('crowd'), 'px0': self._px0(c), 'sqz_px': m.get('price'),
                        'move': mv, 'thr': c.get('entry_thr'), 'rate': m.get('rate')}
            c['side'] = c.get('crowd')
            c.pop('trade', None)
            self._set_stage(c, 'sqz', now, why + f' · ціна пішла проти натовпу {mv:+.2f}% (сквіз) — '
                            f'чекаємо виснаження руху для входу {c["side"]}')
            return True
        if kind != 'trend':
            tail = {'squeezed': ' · ціна вже пішла проти натовпу — сквіз пройшов без нас',
                    'flat': ' · ціна стоїть — продовження немає',
                    'side_off': f' · продовження {c.get("crowd")} не ведемо (після зламу лише '
                                + ('/'.join(self.sides('post_sides')) or 'вимкнено') + ')'}[kind]
            self._set_stage(c, 'invalid', now, why + (f' (рух {mv:+.2f}%)' if mv is not None else '') + tail)
            return True
        c['post'] = {'t': now, 'side': c.get('crowd'), 'px0': self._px0(c), 'brk_px': m.get('price'),
                     'move': mv, 'thr': c.get('entry_thr'), 'rate': m.get('rate')}
        c['side'] = c.get('crowd')
        c.pop('trade', None)
        self._set_stage(c, 'brk', now, why + f' · ціна пішла за натовпом {mv:+.2f}% — '
                        f'шукаємо продовження {c["side"]} після відкату')
        return True

    def _t2_tick(self, S, c, px, now):
        """🧪 28.12: тінь «TP-1 → трейл → підлога TP-2» — веде її далі й тоді,
        коли стара тінь уже завершилась (на 2R), до власного кінця."""
        try:
            tr = c.get('trade') or {}
            if not tr or not tr.get('entry') or not tr.get('sl') or not px:
                return
            st = tr.get('t2')
            if st is None:
                if tr.get('res'):
                    return                      # угода, завершена до 28.12
                st = t2_new(tr.get('t') or now)
                if now - (tr.get('t') or now) > 300:
                    st['late'] = True
            if st.get('done'):
                return
            side = tr.get('side') or c.get('side')
            st = t2_step(st, side, tr, px, c.get('px_lo'), c.get('px_hi'), now)
            tr['t2'] = st
            if st.get('done'):
                for row in self._shadow:
                    if row.get('symbol') == S and row.get('t') == tr.get('t'):
                        row['t2'] = dict(st)
                self._dirty = True
        except Exception as e:
            self._err(e)

    def _post_decide(self, c, m, now, rate):
        p = c.get('post') or {}
        side = c['side'] = p.get('side') or c.get('crowd')
        px = m.get('price')
        if c['stage'] == 'pentry':
            plo, phi = c.pop('px_lo', px), c.pop('px_hi', px)
            tr = c.get('trade') or {}
            if px and tr:
                tr['r'] = result_r(side, tr, px)
                tr['mfe_r'] = max(tr.get('mfe_r') or 0.0,
                                  result_r(side, tr, plo if side == 'SHORT' else phi) or 0.0)
                why_k, why = exit_step(side, tr, px, plo, phi, None, None)
                if not why_k and now - (tr.get('t') or now) >= SHADOW_SEC:
                    why_k, why = 'time', 'тінь 24 год завершена'
                if why_k:
                    if why_k == 'tp':
                        why = f'ціль {TARGET_R:g}R досягнута — продовження відпрацювало'
                    elif why_k == 'sl':
                        why = 'стоп: ціна повернулась за вершину відкату'
                    exit_px = tr['sl'] if why_k == 'sl' else (tr['tp'] if why_k == 'tp' else px)
                    tr['res'], tr['r'], tr['exit'], tr['exit_t'] = why_k, result_r(side, tr, exit_px), exit_px, now
                    self._set_stage(c, 'exit', now, why + f' · {tr["r"]:+.2f}R')
                    self._shadow.append(dict(tr, symbol=c['symbol'], side=side))
                    self._shadow = self._shadow[-SHADOW_MAX:]
            return
        c.pop('px_lo', None)
        c.pop('px_hi', None)
        thr = _f(p.get('thr'))
        # 🔁 фандінг знову екстремальний у той самий бік → повторна хвиля
        if rate is not None and thr and (rate < 0) == (thr < 0) and is_extreme(rate, None):
            c['repeat'] = (c.get('repeat') or 0) + 1
            self._stats['repeat'] = self._stats.get('repeat', 0) + 1
            c.pop('post', None)
            c['crowd'] = crowd_side(rate)
            c['side'] = opp_side(c['crowd'])
            c['promoted_at'], c['px0'] = now, px
            c['stage_t'] = {}
            self._set_stage(c, 'watch', now, f'🔁 повторна хвиля: фандінг знову {rate:+.3f}% — назад у моніторинг')
            return
        if now - (p.get('t') or now) > POST_SEC:
            self._set_stage(c, 'invalid', now, 'після зламу 72 год без входу')
            return
        ps = post_step(c.get('bars') or [], side, c.get('promoted_at') or c.get('added_at') or 0,
                       p.get('px0'), now)
        p['view'] = {k: ps.get(k) for k in ('ext', 'ext_t', 'pull_hi', 'pull_t', 'level', 'atr', 'mss_t')}
        nxt, why = ps.get('stage') or c['stage'], ps.get('why') or ''
        if nxt == c['stage']:
            return
        if nxt == 'brk':
            # новий екстремум перекреслив відкат — тихо назад (без рядка в лозі: це стан)
            c['stage'] = 'brk'
            self._ev(c, now, 'brk', why)
            self._dirty = True
            return
        if nxt == 'pentry':
            plan = post_plan(side, px, ps)
            if not plan:
                return
            fh = fund_history_stats(c.get('fhist'), rate)
            st = {'ext': ps.get('ext'), 'mss_level': ps.get('level'), 'no_ext': None}
            vv = volume_view(c.get('bars') or [], side)
            _oi = (c['samples'][-1][3] if c['samples'] and len(c['samples'][-1]) > 3 else None)
            sc = self._score_safe(m, fh, c.get('ls'), st, vv, side)
            snap = signal_snapshot(side, c.get('crowd'), now, m, fh, c.get('ls'), st, vv, sc,
                                   plan, c.get('added_at'), c.get('stage_t'), _oi)
            snap.update({'kind': 'post', 'pull_hi': ps.get('pull_hi'), 'brk_t': p.get('t'),
                         'move': p.get('move')})
            c['trade'] = dict(plan, t=now, kind='post', rate=rate, mfe_r=0.0, snap=snap,
                              score=sc.get('score'))
            self._persist_at = 0
            why += f' · вхід {plan["entry"]:.6g}, стоп {plan["sl"]:.6g}, ціль {plan["tp"]:.6g}'
        self._set_stage(c, nxt, now, why)

    def _pump_brief(self, S):
        """🎢 28.12: етап Фази імпульсу для монет ДО моніторингу (лише памʼять)."""
        try:
            v = self._pump_view(S) or {}
        except Exception:
            return None
        if not v.get('stage') or v.get('stage') == 'calm':
            return None
        return {k: v.get(k) for k in ('stage', 'pre', 'exh')}

    def _pump_view(self, S):
        try:
            if self._pump:
                return self._pump(S)
            mod = sys.modules.get('detection.pump_phase')
            pr = mod.get_pump_radar() if mod else None
            return (pr.view([S]) or {}).get(S) if pr else None
        except Exception:
            return None

    def _sqz_decide(self, c, m, now):
        """🚀 23.12: після сквізу → вхід у бік натовпу на виснаженні (лише тінь)."""
        q = c.get('sqz') or {}
        side = c['side'] = q.get('side') or c.get('crowd')
        px = m.get('price')
        if c['stage'] == 'sentry':
            plo, phi = c.pop('px_lo', px), c.pop('px_hi', px)
            tr = c.get('trade') or {}
            if px and tr:
                tr['r'] = result_r(side, tr, px)
                tr['mfe_r'] = max(tr.get('mfe_r') or 0.0,
                                  result_r(side, tr, plo if side == 'SHORT' else phi) or 0.0)
                why_k, why = exit_step(side, tr, px, plo, phi, None, None)
                if not why_k and now - (tr.get('t') or now) >= SHADOW_SEC:
                    why_k, why = 'time', 'тінь 24 год завершена'
                if why_k:
                    if why_k == 'tp':
                        why = f'ціль {TARGET_R:g}R досягнута — вхід на виснаженні відпрацював'
                    elif why_k == 'sl':
                        why = 'стоп: сквіз оновив ' + ('вершину' if side == 'SHORT' else 'дно')
                    exit_px = tr['sl'] if why_k == 'sl' else (tr['tp'] if why_k == 'tp' else px)
                    tr['res'], tr['r'], tr['exit'], tr['exit_t'] = why_k, result_r(side, tr, exit_px), exit_px, now
                    self._set_stage(c, 'exit', now, why + f' · {tr["r"]:+.2f}R')
                    self._shadow.append(dict(tr, symbol=c['symbol'], side=side))
                    self._shadow = self._shadow[-SHADOW_MAX:]
            return
        c.pop('px_lo', None)
        c.pop('px_hi', None)
        if now - (q.get('t') or now) > SQZ_SEC:
            self._set_stage(c, 'invalid', now, 'після сквізу 48 год без входу')
            return
        pump = self._pump_view(c['symbol'])
        ss = sqz_step(c['stage'], c.get('bars') or [], side, q.get('t') or now, now, pump)
        st = ss.get('st') or {}
        q['view'] = {k: st.get(k) for k in ('ext', 'ext_t', 'no_ext', 'mss', 'mss_t', 'mss_level', 'atr')}
        q['pump'] = {k: (pump or {}).get(k) for k in ('stage', 'exh')} if pump else None
        q['exh_src'] = ss.get('exh_src')
        nxt, why = ss.get('stage') or c['stage'], ss.get('why') or ''
        if nxt == c['stage']:
            return
        if nxt == 'sqz':
            # сквіз продовжився — тихо назад (стан, без рядка в лозі)
            c['stage'] = 'sqz'
            self._ev(c, now, 'sqz', why)
            self._dirty = True
            return
        if nxt == 'sentry':
            plan = entry_plan(side, px, st)
            if not plan:
                return
            plan['tp1'] = _f(q.get('px0'))
            fh = fund_history_stats(c.get('fhist'), m.get('rate'))
            vv = volume_view(c.get('bars') or [], side)
            _oi = (c['samples'][-1][3] if c['samples'] and len(c['samples'][-1]) > 3 else None)
            sc = self._score_safe(m, fh, c.get('ls'), st, vv, side)
            snap = signal_snapshot(side, c.get('crowd'), now, m, fh, c.get('ls'), st, vv, sc,
                                   plan, c.get('added_at'), c.get('stage_t'), _oi)
            snap.update({'kind': 'sqz', 'sqz_t': q.get('t'), 'move': q.get('move'),
                         'exh_src': q.get('exh_src'), 'pump_stage': (pump or {}).get('stage'),
                         'pump_exh': (pump or {}).get('exh')})
            c['trade'] = dict(plan, t=now, kind='sqz', rate=m.get('rate'), mfe_r=0.0, snap=snap,
                              score=sc.get('score'))
            self._persist_at = 0
            why += f' · вхід {plan["entry"]:.6g}, стоп {plan["sl"]:.6g}, ціль {plan["tp"]:.6g}'
        self._set_stage(c, nxt, now, why)

    # ── 📉 29.12: SHORT на глибокому від'ємному фандінгу ───────────────────
    def _ext_tick(self, S, c, now):
        m = metrics(c['samples'], now)
        px = _f(m.get('price'))
        e = c.get('ext')
        if e and not e.get('res') and px:
            rr = result_r('SHORT', e, px)
            e['mfe_r'] = max(e.get('mfe_r') or 0.0, rr or 0.0)
            e['r'] = rr
            res = None
            if px >= e['sl']:
                res, xp = 'sl', e['sl']
            elif px <= e['tp']:
                res, xp = 'tp', e['tp']
            elif now - (e.get('t') or now) >= SHADOW_SEC:
                res, xp = 'time', px
            if res:
                e.update(res=res, r=result_r('SHORT', e, xp), exit=xp, exit_t=now)
                self._shadow.append(dict(e, symbol=S, side='SHORT', snap=None))
                self._shadow = self._shadow[-SHADOW_MAX:]
                self._ev(c, now, c['stage'], f'📉 SHORT за фандінгом: тінь {res} · {e["r"]:+.2f}R')
                self._dirty = True
            return
        if not self.ext_on():
            return
        rate = m.get('rate')
        if not ext_signal(rate, (e or {}).get('t'), now, self.ext_rate()):
            return
        plan = ext_plan(px, c.get('bars') or [])
        if not plan:
            return
        c['ext'] = dict(plan, t=now, rate=rate, mfe_r=0.0)
        self._stats['ext_signals'] = self._stats.get('ext_signals', 0) + 1
        why = (f'📉 SHORT за фандінгом {rate:+.3f}% ≤ −{self.ext_rate():g}% · вхід {plan["entry"]:.6g} · '
               f'стоп {plan["sl"]:.6g} (−{plan["risk_pct"]:.2f}%) · ціль {plan["tp"]:.6g}')
        self._ev(c, now, c['stage'], why)
        self._dirty = True
        self._persist_at = 0
        if self.paper_on():
            self._to_trade.append((S, 'SHORT', dict(c['ext']), 'ext'))
        try:
            self._log(S, 'fund_stage', f'💰 Funding: {why}', side='SHORT', source='FUND',
                      extra={'stage': 'ext'})
        except Exception:
            pass

    def _trade_flush(self, now):
        with self._lock:
            jobs, self._to_trade = self._to_trade, []
        for S, side, tr, kind in jobs:
            fn = self._trade or _default_trade
            try:
                res = fn(S, side, tr, kind) or {}
            except Exception as e:
                res = {'status': 'error', 'reason': str(e)[:160]}
            st = res.get('status') or '?'
            self._stats['paper_' + st] = self._stats.get('paper_' + st, 0) + 1
            with self._lock:
                c = self._coins.get(S)
                if c and kind == 'ext' and (c.get('ext') or {}).get('t') == tr.get('t'):
                    c['ext']['paper'] = st
                    if res.get('reason'):
                        c['ext']['paper_why'] = res['reason']
                    self._dirty = True
                elif c and c.get('trade') and c['trade'].get('t') == tr.get('t'):
                    c['trade']['paper'] = st
                    if res.get('reason'):
                        c['trade']['paper_why'] = res['reason']
                    self._ev(c, now, c['stage'], '🧪 тестову угоду відкрито — супровід ШІ'
                             if st == 'opened' else f'🧪 тестову угоду не відкрито: {res.get("reason") or st}')
                    self._dirty = True
            try:
                self._log(S, 'opened' if st == 'opened' else 'rejected',
                          (f'💰 Funding: 🧪 тестову угоду {side} відкрито · вхід {tr.get("entry"):.6g} · '
                           f'стоп {tr.get("sl"):.6g} · ціль {tr.get("tp"):.6g} — супровід ШІ')
                          if st == 'opened' else f'💰 Funding: 🧪 тестову угоду не відкрито — '
                                                 f'{res.get("reason") or st}',
                          side=side, source='FUND')
            except Exception:
                pass

    @staticmethod
    def _score_safe(m, fh, ls, st, vv, side) -> Dict:
        try:
            return score(m, fh, ls, st, vv, side) or {}
        except Exception:
            return {}

    def _ev(self, c, now, stage, why):
        c.setdefault('events', []).append({'t': now, 'stage': stage, 'why': why})
        c['events'] = c['events'][-EVENTS_MAX:]

    def _set_stage(self, c, stage, now, why):
        c['stage'] = stage
        c.setdefault('stage_t', {})[stage] = now
        if stage in DONE:
            c['done_at'] = now
        self._ev(c, now, stage, why)
        self._dirty = True
        if stage in ('entry', 'pentry', 'sentry') and c.get('trade'):
            tr = c['trade']
            g = risk_gate(tr, self.max_risk())
            if g:
                tr['gate'] = 'risk'          # тінь пишеться, угоди немає
                why += ' · ⛔ ' + g
                self._stats['risk_gated'] = self._stats.get('risk_gated', 0) + 1
            elif self.paper_on():
                self._to_trade.append((c['symbol'], c.get('side'), dict(tr, snap=None),
                                       tr.get('kind') or 'main'))
        try:
            self._log(c['symbol'], 'fund_stage', f'💰 Funding: {STAGE_UA[stage]} — {why}',
                      side=c.get('side'), source='FUND', extra={'stage': stage})
        except Exception:
            pass

    def _err(self, e):
        self._stats['errors'] += 1
        self._stats['last_err'] = str(e)[:160]

    # ── показ ─────────────────────────────────────────────────────────────
    def state(self, now: Optional[float] = None) -> Dict:
        now = time.time() if now is None else now
        rows = []
        pre = []
        with self._lock:
            smin = self.show_min()
            for S, c in self._coins.items():
                if c.get('promoted') and not row_ok(c, smin):
                    continue
                if not c.get('promoted'):
                    last = c['samples'][-1] if c['samples'] else None
                    pre.append({'symbol': S, 'rate': last[1] if last else None,
                                'f0': c.get('f0'), 'fmax': c.get('fmax'),
                                'added_at': c.get('added_at'), 'next_ms': c.get('next_ms'),
                                'cand': (c.get('cand_until') or 0) > now or not self.filter_on(),
                                'cand_why': c.get('cand_why'),
                                'pump': self._pump_brief(S)})
                    continue
                v = c.get('view') or {}
                m = v.get('m') or {}
                spark = [[s[0], s[1], s[2], s[3]] for s in c['samples'] if now - s[0] <= 24 * 3600]
                if len(spark) > 96:
                    step = len(spark) / 96.0
                    spark = [spark[int(i * step)] for i in range(96)] + [spark[-1]]
                rows.append({'symbol': S, 'stage': c['stage'], 'stage_ua': STAGE_UA[c['stage']],
                             'stage_t': c.get('stage_t') or {}, 'side': c.get('side'),
                             'crowd': c.get('crowd'), 'added_at': c.get('added_at'),
                             'entry_thr': c.get('entry_thr'), 'm': m, 'fh': v.get('fh') or {},
                             'st': v.get('st') or {}, 'vv': v.get('vv') or {},
                             'sc': v.get('sc') or {}, 'ls': c.get('ls'),
                             'trade': c.get('trade'), 'ext': c.get('ext'), 'events': c.get('events') or [],
                             'vol24h': c.get('vol24h'), 'next_ms': c.get('next_ms'),
                             'f0': c.get('f0'), 'f0_t': c.get('f0_t'), 'fmax': c.get('fmax'),
                             'fmax_t': c.get('fmax_t'), 'promoted_at': c.get('promoted_at'),
                             'rate_now': (c['samples'][-1][1] if c['samples'] else None),
                             'restored': bool(c.get('restored')), 'spark': spark,
                             'post': c.get('post'), 'sqz': c.get('sqz'), 'repeat': c.get('repeat') or 0,
                             'early': bool(c.get('early'))})
            sh = list(self._shadow)
            sigs = [dict(c['trade'], symbol=S, side=c.get('side'), open=True)
                    for S, c in self._coins.items()
                    if c.get('trade') and c.get('stage') in ('entry', 'pentry', 'sentry')]
        sigs = sorted(sigs + [dict(x) for x in sh if x.get('snap')],
                      key=lambda x: -(x.get('t') or 0))[:30]
        order = {k: i for i, k in enumerate(('pentry', 'sentry', 'entry', 'pull', 'sexh', 'pre', 'brk', 'sqz',
                                             'accum', 'watch', 'exit', 'invalid'))}
        rows.sort(key=lambda r: (order.get(r['stage'], 9), -(r['sc'].get('score') or 0)))
        cnt = {k: sum(1 for r in rows if r['stage'] == k) for k in STAGES}
        pre.sort(key=lambda x: (not x.get('cand'), -abs(x.get('rate') or 0)))
        return {'ok': True, 'enabled': self.is_enabled(), 'rows': rows, 'counts': cnt,
                'main_sides': list(self.sides('main_sides')), 'post_sides': list(self.sides('post_sides')),
                'sqz_sides': list(self.sides('sqz_sides')),
                'show_min_pct': self.show_min(), 'pre': pre, 'pre_n': len(pre),
                'paper': self.paper_on(), 'early': self.early_on(), 'early_filter': self.filter_on(), 'max_risk_pct': self.max_risk(), 'ext_short': self.ext_on(), 'ext_rate': self.ext_rate(),
                'stats': dict(self._stats), 'shadow': shadow_stats(sh), 'shadow_kind': shadow_by_kind(sh),
                'shadow_last': sh[-8:][::-1], 'signals': sigs, 'server_now': now, 'stages': STAGE_UA,
                'weights': WEIGHTS, 'running': bool(self._thread and self._thread.is_alive())}

    def fund_map(self, symbol: str) -> Optional[Dict]:
        """🗺 24.12: усе, що монітор знає про монету, — для графіка кабінету:
        крива фандінгу (усі збережені семпли), етапи з часом, вхід / тінь.
        Лише читання памʼяті. Немає монети (і в тіні її немає) → None."""
        S = str(symbol or '').upper()
        with self._lock:
            c = self._coins.get(S)
            sh = [dict(x, snap=None) for x in self._shadow if x.get('symbol') == S][-10:]
            if not c and not sh:
                return None
            out = {'symbol': S, 'shadow': sh}
            if c:
                out.update({'stage': c.get('stage'), 'stage_ua': STAGE_UA.get(c.get('stage')),
                            'stage_t': dict(c.get('stage_t') or {}), 'side': c.get('side'),
                            'crowd': c.get('crowd'), 'promoted': bool(c.get('promoted')),
                            'promoted_at': c.get('promoted_at'), 'added_at': c.get('added_at'),
                            'events': list(c.get('events') or []),
                            'curve': [[x[0], x[1]] for x in c.get('samples') or []
                                      if len(x) > 1 and x[1] is not None],
                            'hist': [list(x) for x in c.get('fhist_pts') or []],
                            'trade': dict(c['trade'], snap=None) if c.get('trade') else None,
                            'f0': c.get('f0'), 'fmax': c.get('fmax'),
                            'post_v': (c.get('post') or {}).get('view'),
                            'sqz_v': (c.get('sqz') or {}).get('view')})
            return out

    def symbols(self) -> List[str]:
        """🎢 23.12: монети, які монітор зараз веде (у сканері й у моніторингу,
        крім ✕ зламу) — їх і аналізує Фаза імпульсу. Лише читання памʼяті."""
        with self._lock:
            now = time.time()
            return [S for S, c in self._coins.items() if c.get('stage') != 'invalid'
                    and (c.get('promoted') or not self.filter_on() or (c.get('cand_until') or 0) > now
                         )]

    def pump_symbols(self) -> List[str]:
        """🎢 28.12: Фаза імпульсу бачить ВСІ монети 💰 Funding Rate Scanner — ще ДО
        моніторингу (памп має бути видно до того, як монета дійде до порогу).
        Лише читання памʼяті; ✕ злам — ні."""
        with self._lock:
            return [S for S, c in self._coins.items() if c.get('stage') != 'invalid']

    def export_rows(self) -> List[Dict]:
        """Тінь входів + ВІДКРИТІ сигнали; знімок 📸 розкладено в колонки `s_*`."""
        with self._lock:
            rows = [dict(x) for x in self._shadow]
            rows += [dict(c['trade'], symbol=S, side=c.get('side'), res='open')
                     for S, c in self._coins.items() if c.get('trade') and c.get('stage') in ('entry', 'pentry', 'sentry')]
        for r in rows:
            for k, v in (r.pop('snap', None) or {}).items():
                r['s_' + k] = v
            for k, v in (r.pop('t2', None) or {}).items():
                r['t2_' + k] = v
        return sorted(rows, key=lambda x: x.get('t') or 0)

    # ── потік ─────────────────────────────────────────────────────────────
    def _run(self):
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as e:
                self._err(e)
            self._stop.wait(TICK_SEC)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name='funding-watch')
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._persist(force=True)


# ── джерела за замовчуванням (Bybit public) ─────────────────────────────────
_BYBIT = 'https://api.bybit.com'


def _http(path, params):
    import requests
    r = requests.get(_BYBIT + path, params=params, timeout=10)
    d = r.json()
    if d.get('retCode') != 0:
        raise RuntimeError(f"{path}: {d.get('retMsg')}")
    return (d.get('result') or {}).get('list') or []


def _default_symbols() -> List[str]:
    try:
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        if not fm or not fm.is_enabled() or not getattr(fm, '_running', False):
            return []
        return [s.upper() for s in (fm.get_symbols() if hasattr(fm, 'get_symbols') else [])]
    except Exception:
        return []


def _default_threshold() -> float:
    try:
        from detection.funding_monitor import get_funding_monitor
        fm = get_funding_monitor()
        return float(getattr(fm, '_entry_threshold', -1.0)) if fm else -1.0
    except Exception:
        return -1.0


def parse_tickers(lst) -> Dict[str, Dict]:
    out = {}
    for t in lst or []:
        S = str(t.get('symbol') or '').upper()
        if not S.endswith('USDT'):
            continue
        rate = _f(t.get('fundingRate'))
        out[S] = {'rate': rate * 100.0 if rate is not None else None,
                  'price': _f(t.get('lastPrice')), 'oi': _f(t.get('openInterestValue')),
                  'mark': _f(t.get('markPrice')), 'index': _f(t.get('indexPrice')),
                  'turnover': _f(t.get('turnover24h')),
                  'next_ms': int(_f(t.get('nextFundingTime'), 0) or 0)}
    return out


def _default_tickers() -> Dict[str, Dict]:
    return parse_tickers(_http('/v5/market/tickers', {'category': 'linear'}))


def _default_bars(S):
    from detection.market_data import get_market_data
    return get_market_data().fetch_klines(S, limit=BARS15, interval='15m') or []


def _default_ls(S):
    lst = _http('/v5/market/account-ratio', {'category': 'linear', 'symbol': S,
                                              'period': '5min', 'limit': 1})
    if not lst:
        return None
    x = lst[0]
    return {'buy': _f(x.get('buyRatio')), 'sell': _f(x.get('sellRatio')),
            't': int(_f(x.get('timestamp'), 0) or 0) // 1000}


def _default_fhist(S):
    lst = _http('/v5/market/funding/history', {'category': 'linear', 'symbol': S, 'limit': 200})
    vals = [(int(_f(x.get('fundingRateTimestamp'), 0) or 0), _f(x.get('fundingRate'))) for x in lst]
    vals.sort()
    # 24.12: [час, ставка %] — час потрібен кривій фандінгу на графіку
    return [[t // 1000, v * 100.0] for t, v in vals if v is not None and t]


def _default_spring(syms):
    """🌀 Записи Пружини (лише памʼять): сканер WATCHLIST, далі таблиця 🔭 скану."""
    out = {}
    mod = sys.modules.get('detection.smc_scanner')
    sc = mod.get_smc_scanner() if mod and hasattr(mod, 'get_smc_scanner') else None
    if sc and hasattr(sc, 'spring_for'):
        try:
            out.update({str(k).upper(): v for k, v in (sc.spring_for(syms) or {}).items() if v})
        except Exception:
            pass
    mod = sys.modules.get('detection.spring_scan')
    eng = mod.get_spring_scan() if mod and hasattr(mod, 'get_spring_scan') else None
    if eng and hasattr(eng, 'row_for'):
        for S in syms:
            if S in out:
                continue
            try:
                r = eng.row_for(S)
            except Exception:
                r = None
            if r:
                out[S] = r
    return out


def _default_trade(S, side, tr, kind):
    """Відкриття paper-угоди — окремий модуль `funding_trade` (монітор сам не торгує)."""
    try:
        from detection import funding_trade
    except Exception:
        import importlib.util, os
        sp = importlib.util.spec_from_file_location(
            'detection.funding_trade', os.path.join(os.path.dirname(__file__), 'funding_trade.py'))
        funding_trade = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(funding_trade)
    return funding_trade.open_paper(S, side, tr, kind)


def _default_log(*a, **k):
    try:
        from detection.activity_log import log_activity
        log_activity(*a, **k)
    except Exception:
        pass


_instance: Optional[FundingWatch] = None


def init_funding_watch(db=None, **kw) -> FundingWatch:
    global _instance
    if _instance is None:
        _instance = FundingWatch(db, kw.get('get_symbols') or _default_symbols,
                                 kw.get('tickers') or _default_tickers,
                                 kw.get('fetch_bars') or _default_bars,
                                 kw.get('fetch_ls') or _default_ls,
                                 kw.get('fetch_fhist') or _default_fhist,
                                 kw.get('threshold') or _default_threshold,
                                 kw.get('log') or _default_log)
        if _instance.is_enabled():
            _instance.start()
        try:
            import atexit
            atexit.register(lambda: _instance._persist(force=True))
        except Exception:
            pass
    return _instance


def get_funding_watch() -> Optional[FundingWatch]:
    return _instance
