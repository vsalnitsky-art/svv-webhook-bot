"""🧠 ШІ — пам'ять випадків і навчання на ній (вимога 06.12).

Дослівно: «розробив алгоритм для наповнення ШІ бота, переносити
саму корисну інформацію із досліджень і аналізів бота… Розвивай її як мінімум
до об'єму в 300 мегабайт… ігнорується хороших сигналів… ранніми виходами…
задіювати всі сценарії, а не лише ті що увімкнені».

ЩО БУЛО НЕ ТАК (аналіз вкладень 06.12):
• мозок учився з журналу-блобу на 3000 записів (налаштування БД) і з бази
  еталонів на 240 угод; епізоди без сигналу автоочистка стирала через 7 днів —
  разом з усіма відмовами «чому не відкрито» та їх наслідком. Тобто «пам'ять»
  постійно губилась;
• ворота входу ніхто не судив за результатом: за 8 год після відмови точки,
  зарізані 🏆🧠 мозком еталонів, дали 55% ✅ (+2.15% у кінці) проти 40% у
  точок, що стали угодою; повторні спроби — 60%; банер VSV-Готовність
  ⚖/LONG проти SHORT-входу — 79%. Натомість «впевненість < N», «потенціал <»,
  банер SHORT проти LONG — справді рятували (11 / 0 / 16%);
• 🤖 вихід ШІ (127 угод): сер. +0.33%, віддавав 1.17% піку, 56 закрито в
  мінус; 🎯 вихід на кульмінації — +2.49% і 95% у плюсі.

РІШЕННЯ — окрема таблиця `sob_ai_memory` (кожен випадок окремим рядком, з
ПОВНИМ контекстом) + ЧИСТЕ навчання над нею:
1. ВХІД — кожна готова точка (обидва боки, E1–E4, і та, що стала угодою, і та,
   що ні) з усім, що бачив бот: складові балу, етапи сценарію, Пружина, чек-
   лист мозку, план, розряд, VSV-Готовність, напрямок і список аномалій,
   графік 15m/1h/4h, причина відмови; результат — тіньовий (+1.5R раніше −1R),
   шлях ціни після входу;
2. ВИХІД — кожне закриття угоди ШІ і що ціна зробила ПІСЛЯ (зарано / вчасно);
3. УГОДА — повний запис закритої угоди ШІ (вхід, план, події дослідження, уроки).
Плюс разовий перенос історії з епізодів і досліджень (`backfill_cases`).

Що мозок робить із пам'яттю (усе з порогами вибірки, усушкою до нуля і стелею):
• ВОРОТА: кожна причина відмови отримує фактичний результат. Причина, яка
  систематично відсікала КРАЩІ точки, ніж ті, що проходили, перестає
  блокувати (override). Захисні межі (ліміти угод, вимкнені напрямки, головний
  тумблер, мозок графіка, R < 1.3) — НІКОЛИ;
• СЦЕНАРІЇ: сценарій входу, вимкнений у налаштуваннях, мозок вмикає сам, коли
  пам'ять показує перевагу саме для цього боку (і вимкнути без переваги —
  теж: увімкнене людиною лишається);
• k-NN: найближчі ✅/❌ випадки пам'яті — друга думка проти «ні» мозку еталонів;
• ВИХІД: причина виходу, що в пам'яті частіше була «зарано» (окремо для угоди
  в плюсі і в мінусі), сама не закриває — чекаємо ще одного свідчення.
⚠️ Розмір 4 ГБ (29.12; 07.12 — 1 ГБ, раніше 300 МБ) — це СТЕЛЯ ємності (MEM_MAX_MB), а не «набивка»: пам'ять
росте лише реальними випадками з повним контекстом. Сміття не пишемо.
"""
import json
import math
from typing import Dict, Iterable, List, Optional, Tuple

MEM_TARGET_MB = 4096           # 29.12: база ШІ — до 4 ГБ (було 1 ГБ; диск сервера ~37 ГБ вільно)
MEM_MAX_MB = 4096              # стеля ємності: вище — прибираємо найменш показові
HORIZON_SEC = 8 * 3600         # результат точки входу (як 🎓 тінь)
EXIT_HORIZON_SEC = 24 * 3600     # 21.12: як 🎓 тінь виходу (було 4 год)
WIN_R = 1.5
DEF_RISK = 1.0
SHRINK = 20                    # усушка середнього: × n / (n + SHRINK)
GATE_MIN_N = 30                # стільки результатів — і ворота отримують вердикт
GATE_EDGE_R = 0.05             # зарізані точки мусять давати ≥ +0.05R (усушено)
SCEN_MIN_N = 30
SCEN_EDGE_R = 0.10
SCEN_MIN_WR = 33.0             # 07.12: було 40 (break-even лише без «flat»); головний
                               # критерій — усушений R ≥ SCEN_EDGE_R. При 40 жоден сценарій
                               # не вмикався (E3▲ 35.7% · +0.18R)
EXIT_MIN_N = 20
EXIT_EARLY_MAX = 0.5           # частка «зарано» ≥ → ця причина сама не закриває
KNN_K = 30
KNN_MIN_N = 60                 # стільки випадків того боку — і k-NN голосує
KNN_POOL = 150000               # 07.12: було 8000 — k-NN векторизований (numpy, `knn_index`)
LEARN_LIMIT = 600000           # 07.12: було 60 000 — навчання йде у фоновому потоці, без ознак
# 07.12: 'reversal' прибрано — підтверджений розворот пам'ять не відкладає.
EXIT_ADJUSTABLE = ('close', 'giveback', 'target', 'time', 'opp_vob', 'ai_exit')

# причини відмови → клас воріт. Порядок важливий (перший збіг).
_CLASSES = (
    ('memory', ('🧠 ШІ',)),
    ('master', ('ШІ вимкнено головним',)),
    ('side_off', ('вимкнено в налаштуваннях ШІ',)),
    ('limit', ('— ліміт', 'ліміт ')),
    ('brain', ('🧠 мозок не пустив',)),
    ('rr', ('🛑 стоп з',)),
    ('banner', ('🧭 банер SMC Forecast', '🧭 SMC Forecast')),
    ('etalon', ('🏆🧠',)),
    ('retry', ('повтор відкриття', 'спроби відкриття')),
    ('episode', ('вже була угода ШІ',)),
    ('rdy_flat', ('без напрямку (⚖)', 'вкладці ⚖')),
    ('rdy_against', ('VSV-Готовність LONG, а вхід', 'VSV-Готовність SHORT, а вхід',
                     'вкладці LONG VSV', 'вкладці SHORT VSV')),
    ('rdy_off', ('VSV-Готовність вимкнено', 'немає в таблиці VSV-Готовність')),
    ('discharge', ('💥 розряд не підтверджено',)),
    ('conf', ('🎯 впевненість',)),
    ('flip', ('перевертання',)),
    ('chase', ('🏃 погоня',)),
    ('cooldown', ('⏸ пауза після збитку',)),
    ('burst', ('🧲 пачка',)),
    ('btc_climax', ('🌋 BTC',)),
    ('charge', ('монета не в роботі ШІ',)),
    ('context', ('🧭 контекст',)),
    ('decision', ('🧠 Decision проти',)),
)
# ворота, які пам'ять може зняти (власні фільтри якості ШІ). Захисні — ні.
OVERRIDABLE = ('etalon', 'retry', 'episode', 'rdy_flat', 'rdy_against', 'rdy_off',
               'discharge', 'conf', 'flip', 'chase', 'cooldown', 'btc_climax', 'banner',
               'context')
# 27.12: 'context' — ворота «контекст до сигналу»; пам'ять знімає їх лише коли
# факти покажуть, що вони відсікають кращі точки, ніж пропускають.
# 27.12: 'banner' — з NEVER у OVERRIDABLE. Тінь 22.11–27.12: точки, які ворота
# банерів ВІДСІКАЛИ (VSV Forecast проти угоди), дали +0.41R (75), а пропущені
# (за банером) −0.27R (84). Тепер пам'ять знімає ці ворота, коли факти це доводять.
NEVER = ('master', 'side_off', 'limit', 'brain', 'rr', 'charge', 'burst', 'decision', 'memory')
CLASS_UA = {'': '✅ точка без відмови', 'memory': '🧠 ШІ проти', 'master': 'головний тумблер', 'side_off': 'напрямок вимкнено',
            'limit': 'ліміт угод', 'banner': '🧭 банери SMC Forecast / Готовність', 'brain': '🧠 мозок графіка', 'rr': '🛑 R < 1.3',
            'etalon': '🏆🧠 мозок еталонів', 'retry': 'повтор / спроби', 'episode': 'угода в епізоді вже була',
            'rdy_flat': '🧩 Готовність ⚖', 'rdy_against': '🧩 Готовність проти', 'rdy_off': '🧩 Готовність недоступна',
            'discharge': '💥 розряд не підтверджено', 'conf': '🎯 впевненість', 'flip': 'перевертання',
            'charge': 'заряд', 'chase': '🏃 погоня за рухом BTC', 'cooldown': '⏸ пауза після збитку', 'burst': '🧲 пачка однобічних входів', 'btc_climax': '🌋 BTC уже дав кульмінацію',
            'context': '🧭 контекст до сигналу', 'decision': '🧠 Decision проти угоди',
            'other': 'інше'}


def block_class(reason) -> str:
    """Текст відмови → клас воріт. '' — відмови немає. ЧИСТА."""
    t = str(reason or '').strip()
    if not t:
        return ''
    for cls, keys in _CLASSES:
        if any(k in t for k in keys):
            return cls
    return 'other'


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


def shrunk(mean: float, n: int, k: int = SHRINK) -> float:
    return mean * n / (n + k) if n > 0 else 0.0


def _stat(rs: List[Dict]) -> Dict:
    n = len(rs)
    if not n:
        return {'n': 0, 'wr': None, 'exp_r': None, 'shr': 0.0}
    w = sum(1 for r in rs if r.get('res') == 'win')
    rr = [float(r.get('r') or 0) for r in rs]
    m = sum(rr) / n
    return {'n': n, 'win': w, 'loss': sum(1 for r in rs if r.get('res') == 'loss'),
            'wr': round(100.0 * w / n, 1), 'exp_r': round(m, 3), 'shr': round(shrunk(m, n), 3)}


# ── запис випадку ─────────────────────────────────────────────────────────
def _slim(v, depth=0):
    """JSON-безпечна копія без величезних/циклічних полів. ЧИСТА."""
    if depth > 6:
        return None
    if isinstance(v, dict):
        return {str(k): _slim(x, depth + 1) for k, x in list(v.items())[:80]}
    if isinstance(v, (list, tuple)):
        return [_slim(x, depth + 1) for x in list(v)[:120]]
    if isinstance(v, float):
        return v if v == v and not math.isinf(v) else None
    if isinstance(v, (int, str, bool)) or v is None:
        return v
    return str(v)[:200]


# 🧠 30.12: ПОВНА КАРТИНА ДЛЯ ШІ. Раніше схожі випадки шукались лише за
# ознаками самої точки (заряд, потенціал, імовірність, нахил, пробій, імпульс,
# тиск обсягу) — ШІ не бачив, що Decision проти угоди, що бік перевернуто
# за VOB 5m, що старший рух проти (кейс ZEC 29.12). Ці ознаки — тут, 0..1, одна
# шкала з рештою. Випадок, у якого ознаки контексту немає (стара пам'ять), а в
# запиті вона є, отримує штраф відстані MISS_D2 — так ШІ віддає перевагу
# випадкам, про які знає ПОВНУ картину, і не плутає їх зі старими.
# 🧭 30.12: УСІ банери (вимога: «показники банерів — він має розуміти, що
# відбувається по банерах») — ті самі 14, що знімок угоди `banners_open`:
# 8 банерів VSV · VSV Forecast і обидві його сторони · Decision Center · прогноз 1H / 4H.
BANNER_KEYS = ('old', 'new', 'ctr', 'fc', 'pull', 'dec', 'rdy', 'sbr',
               'smc', 'smc_scan', 'smc_wl', 'dcc', 'f1h', 'f4h')
CTX_KEYS = (('x_dec', 'x_ctx', 'x_t4', 'x_e200', 'x_btcp', 'x_btc4', 'x_rdns',
             'x_smc', 'x_rdy', 'x_vob', 'x_flip', 'x_e1', 'x_e2', 'x_e3', 'x_e4',
             'x_bwith', 'x_bagainst')
            + tuple('x_b_' + k for k in BANNER_KEYS))
CTX_SET = frozenset(CTX_KEYS)
MISS_D2 = 0.0625               # (0.25)² за кожну ознаку контексту, якої випадок не знає
CTX_UA = {'x_dec': 'Decision за / проти угоди', 'x_ctx': 'скільки показників проти старшого руху',
          'x_t4': 'тренд 4H проти', 'x_e200': 'ціна з іншого боку EMA200 1h', 'x_btcp': 'BTC 4 год проти',
          'x_btc4': 'рух BTC за 4 год у бік угоди', 'x_rdns': 'READINESS банера',
          'x_smc': 'банер VSV Forecast за угодою', 'x_rdy': 'банер VSV-Готовність за угодою',
          'x_vob': 'останній VOB 5m за угодою', 'x_flip': 'бік перевернуто за VOB 5m',
          'x_e1': 'сценарій E1', 'x_e2': 'сценарій E2', 'x_e3': 'сценарій E3', 'x_e4': 'сценарій E4',
          'x_bwith': 'частка банерів за угодою', 'x_bagainst': 'частка банерів проти угоди'}
CTX_UA.update({'x_b_' + k: 'банер ' + k + ' за / проти угоди' for k in BANNER_KEYS})


def _al(side: str, other) -> Optional[float]:
    o = str(other or '').upper()
    if o in ('LONG', 'SHORT'):
        return 1.0 if o == side else 0.0
    if o in ('FLAT', 'NEUTRAL', 'BALANCE'):
        return 0.5
    return None


def _bdir(v):
    """Знімок банера (рядок / dict) → 'LONG' | 'SHORT' | 'FLAT' | None (вимк / невідомо)."""
    if isinstance(v, dict):
        v = v.get('dir') or v.get('side') or v.get('lean')
    d = str(v or '').upper()
    if d in ('LONG', 'SHORT'):
        return d
    if d in ('FLAT', 'NEUTRAL', 'BALANCE', '⚖'):
        return 'FLAT'
    return None


def banners_feat(side, banners) -> Dict:
    """14 банерів → ознаки 0..1 (за 1 · рівновага 0.5 · проти 0) + частки «за» /
    «проти» серед банерів з напрямком. Вимкнений / невідомий — ключа немає. ЧИСТА."""
    sd = str(side or '').upper()
    if sd not in ('LONG', 'SHORT') or not isinstance(banners, dict):
        return {}
    out, w, a, known = {}, 0, 0, 0
    for k in BANNER_KEYS:
        d = _bdir(banners.get(k))
        if d is None:
            continue
        known += 1
        if d == 'FLAT':
            out['x_b_' + k] = 0.5
        elif d == sd:
            out['x_b_' + k] = 1.0
            w += 1
        else:
            out['x_b_' + k] = 0.0
            a += 1
    if known:
        out['x_bwith'] = round(w / known, 4)
        out['x_bagainst'] = round(a / known, 4)
    return out


def ctx_feat(side, scen=None, dec_side=None, dec_p=None, ctx_n=None, ctx_parts=None,
             btc4=None, rdns=None, smc=None, rdy=None, vob_side=None, flip=None,
             banners=None) -> Dict:
    """Ознаки контексту точки входу 0..1 (30.12). ЧИСТА. Невідоме — ключа немає."""
    sd = str(side or '').upper()
    if sd not in ('LONG', 'SHORT'):
        return {}
    sg = 1.0 if sd == 'LONG' else -1.0
    out: Dict[str, float] = {}
    ds, dp = str(dec_side or '').upper(), _f(dec_p)
    if ds in ('LONG', 'SHORT') and dp is not None:
        v = min(0.5, max(0.0, (dp - 50.0) / 100.0))
        out['x_dec'] = 0.5 + v if ds == sd else 0.5 - v
    elif ds in ('NEUTRAL', 'FLAT'):
        out['x_dec'] = 0.5
    n = _f(ctx_n)
    if n is not None:
        out['x_ctx'] = min(1.0, max(0.0, n / 3.0))
    for k, x in (('trend4h', 'x_t4'), ('ema200', 'x_e200'), ('btc4', 'x_btcp')):
        v = (ctx_parts or {}).get(k) if isinstance(ctx_parts, dict) else None
        if isinstance(v, bool):
            out[x] = 1.0 if v else 0.0
    b = _f(btc4)
    if b is not None:
        out['x_btc4'] = 0.5 + min(0.5, max(-0.5, sg * b / 4.0))
    r = _f(rdns)
    if r is not None:
        out['x_rdns'] = min(1.0, max(0.0, r / 100.0))
    for x, v in (('x_smc', smc), ('x_rdy', rdy), ('x_vob', vob_side)):
        a = _al(sd, v)
        if a is not None:
            out[x] = a
    if isinstance(flip, bool):
        out['x_flip'] = 1.0 if flip else 0.0
    sk = str(scen or '').upper()
    if sk in ('E1', 'E2', 'E3', 'E4'):
        for e in ('E1', 'E2', 'E3', 'E4'):
            out['x_' + e.lower()] = 1.0 if e == sk else 0.0
    out.update(banners_feat(sd, banners))
    if 'x_smc' not in out and 'x_b_smc' in out:
        out['x_smc'] = out['x_b_smc']
    if 'x_rdy' not in out and 'x_b_rdy' in out:
        out['x_rdy'] = out['x_b_rdy']
    return {k: round(v, 4) for k, v in out.items()}


def case_ctx_feat(c: Dict) -> Dict:
    """Ознаки контексту з уже ЗБЕРЕЖЕНОГО випадку (його `ctx`) — для переносу
    старої пам'яті (30.12). ЧИСТА."""
    c = c or {}
    x = c.get('ctx') if isinstance(c.get('ctx'), dict) else {}
    bn = x.get('banner') if isinstance(x.get('banner'), dict) else {}
    return ctx_feat(c.get('side'), c.get('scen'), x.get('dec_side'), x.get('dec_p'),
                    x.get('ctx_n'), x.get('ctx_parts'), x.get('btc4'), x.get('rdns'),
                    bn.get('smc'), bn.get('rdy'), x.get('vob_side'), x.get('flip'),
                    x.get('banners') or c.get('banners_open'))


# 🧠 30.12: ШІ ВЕДЕ ВХІД. Ворота-«підказки» — фільтри якості (контекст,
# Decision, банери, впевненість, кульмінація BTC, погоня, перевертання за VOB…):
# коли ШІ за досвідом каже «брати», вони НЕ блокують; «ні» — блокує сам
# ШІ; «збирає досвід» — діють як раніше. Захисні межі (головний тумблер,
# ліміти, вимкнений бік, мозок графіка, R, пачка входів, пауза після збитку,
# заряд) — НІКОЛИ не знімаються.
LEAD_ADVISORY = ('context', 'decision', 'conf', 'btc_climax', 'chase', 'banner',
                 'rdy_flat', 'rdy_against', 'rdy_off', 'discharge', 'etalon', 'retry',
                 'episode', 'flip')
LEAD_MIN_N = 40               # стільки точок, де рішення ШІ і правил РІЗНІ
LEAD_HALF_MIN = 15            # … і в кожній половині періоду — не менше


def lead_stats(cases: List[Dict]) -> Dict:
    """Тінь «правила проти ШІ» (30.12). ЧИСТА. У випадку точки входу
    `verdict` = 'o|b': перша літера — рішення правил, друга — ШІ
    (o = відкрити, b = ні). Порівнюємо лише точки, де вони РІЗНІ:
    виграш = Σ R(відкрив лише ШІ) − Σ R(відкрили лише правила).
    proven — виграш > 0 у кожній половині (за часом) і досить точок."""
    rows = sorted((c for c in cases or [] if c.get('kind') == 'entry' and c.get('done')
                   and _f(c.get('r')) is not None and len(str(c.get('verdict') or '')) == 3
                   and str(c.get('verdict'))[1] == '|'),
                  key=lambda c: _f(c.get('t')) or 0)

    def grp(rs):
        g = {'both': [], 'rule': [], 'lead': [], 'none': []}
        for c in rs:
            v = str(c['verdict'])
            ro, lo = v[0] == 'o', v[2] == 'o'
            g['both' if (ro and lo) else 'rule' if ro else 'lead' if lo else 'none'].append(float(c['r']))
        st = {k: {'n': len(v), 'avg_r': round(sum(v) / len(v), 3) if v else None,
                  'sum_r': round(sum(v), 2)} for k, v in g.items()}
        st['gain_r'] = round(sum(g['lead']) - sum(g['rule']), 2)
        st['dis_n'] = len(g['lead']) + len(g['rule'])
        return st
    out = grp(rows)
    h = len(rows) // 2
    out['halves'] = [grp(rows[:h]), grp(rows[h:])]
    out['n'] = len(rows)
    out['proven'] = bool(out['dis_n'] >= LEAD_MIN_N
                         and all(x['dis_n'] >= LEAD_HALF_MIN and x['gain_r'] > 0 for x in out['halves']))
    return out


def lead_active(mode, learned: Optional[Dict]) -> bool:
    """Чи веде ШІ вхід зараз. ЧИСТА. on — так; off / shadow — ні;
    auto — коли тінь довела перевагу (`lead_stats.proven`)."""
    m = str(mode or 'auto')
    if m == 'on':
        return True
    if m != 'auto':
        return False
    return bool(((learned or {}).get('lead') or {}).get('proven'))


def case_from_entry(sl_rec: Dict, ctx: Optional[Dict] = None) -> Optional[Dict]:
    """🎓 тіньовий запис точки входу → випадок пам'яті. ЧИСТА."""
    if not isinstance(sl_rec, dict) or not sl_rec.get('k'):
        return None
    return {'key': 'e|' + str(sl_rec['k'])[:110], 'kind': 'entry', 'symbol': sl_rec.get('S'),
            'side': sl_rec.get('side'), 'scen': sl_rec.get('scen') or '',
            'verdict': str(sl_rec.get('lv') or '')[:3],
            'src': sl_rec.get('src') or 'ai', 't': _f(sl_rec.get('t')),
            'done': bool(sl_rec.get('done')), 'res': sl_rec.get('res'), 'r': _f(sl_rec.get('r')),
            'mfe': _f(sl_rec.get('mfe')), 'mae': _f(sl_rec.get('mae')), 'conf': _f(sl_rec.get('conf')),
            'block': (sl_rec.get('block') or '')[:160], 'block_cls': block_class(sl_rec.get('block')),
            'feat': dict(sl_rec.get('feat') or {}),
            'ctx': _slim(dict(ctx or {}, px=sl_rec.get('px'), risk=sl_rec.get('risk'),
                              dis_tf=sl_rec.get('dis_tf'), dis_state=sl_rec.get('dis_state'),
                              vob15=sl_rec.get('vob15'), btc4=sl_rec.get('btc4'), rdns=sl_rec.get('rdns'),
                              dec_side=sl_rec.get('dec_side'), dec_p=sl_rec.get('dec_p'),
                              dec_al=sl_rec.get('dec_al'), mem_v=sl_rec.get('mem_v'),
                              mem_p=sl_rec.get('mem_p'), mem_r=sl_rec.get('mem_r'),
                              ctx_n=sl_rec.get('ctx_n'), ctx_parts=sl_rec.get('ctx'),
                              vob_side=sl_rec.get('vob_side'), flip=sl_rec.get('flip'),
                              lv=sl_rec.get('lv'), banners=sl_rec.get('banners'))),
            'path': None}


def case_from_exit(sl_rec: Dict, closed: Optional[Dict] = None) -> Optional[Dict]:
    """🎓 тінь виходу (+ закрита угода) → випадок пам'яті. ЧИСТА."""
    if not isinstance(sl_rec, dict) or not sl_rec.get('k'):
        return None
    c = closed or {}
    ax = c.get('ai_exit') or {}
    return {'key': 'x|' + str(sl_rec['k'])[:110], 'kind': 'exit', 'symbol': sl_rec.get('S'),
            'side': sl_rec.get('side'), 'scen': c.get('ai_scenario') or '',
            'verdict': (sl_rec.get('verdict') or '')[:24], 'src': 'ai', 't': _f(sl_rec.get('t')),
            'done': bool(sl_rec.get('done')), 'res': sl_rec.get('res'), 'r': _f(ax.get('r')),
            'mfe': _f(sl_rec.get('mfe')), 'mae': _f(sl_rec.get('mae')), 'conf': _f(c.get('ai_conf')),
            'block': (sl_rec.get('reason') or '')[:160], 'block_cls': '',
            'feat': dict(c.get('ai_feat') or {}),
            'ctx': _slim({'pnl': sl_rec.get('pnl'), 'risk': sl_rec.get('risk'), 'px': sl_rec.get('px'),
                          'exit': ax, 'plan': c.get('ai_plan'), 'peak': c.get('peak_pnl_pct'),
                          'late': sl_rec.get('late'), 'held': c.get('ai_exit_held')}),
            'path': None}


def case_from_trade(closed: Dict) -> Optional[Dict]:
    """Закрита угода ШІ → випадок «угода» з ПОВНИМ записом. ЧИСТА."""
    c = closed or {}
    S, t = c.get('symbol'), _f(c.get('closed_at'))
    if not S or t is None:
        return None
    plan = c.get('ai_plan') or {}
    risk = _f(plan.get('risk_pct')) or DEF_RISK
    pnl = _f(c.get('pnl_pct'))
    r = round(pnl / risk, 3) if pnl is not None and risk > 0 else None
    res = None if r is None else ('win' if r >= 1.0 else ('loss' if r <= -0.5 else 'flat'))
    keep = {k: c.get(k) for k in ('symbol', 'side', 'entry_price', 'exit_price', 'pnl_pct', 'peak_pnl_pct',
                                  'mae_pnl_pct', 'reason', 'opened_at', 'closed_at', 'opened_by',
                                  'ai_plan', 'ai_entry', 'ai_exit', 'ai_discharge', 'ai_conf',
                                  'research', 'research_summary', 'cab_tranches', 'rdy_open',
                                  'banners_open')}
    return {'key': f"t|{S}|{int(t)}", 'kind': 'trade', 'symbol': S, 'side': c.get('side'),
            'scen': c.get('ai_scenario') or '', 'verdict': ((c.get('ai_exit') or {}).get('verdict') or c.get('reason') or '')[:24],
            'src': 'ai', 't': t, 'done': True, 'res': res, 'r': r,
            'mfe': _f(c.get('peak_pnl_pct')), 'mae': _f(c.get('mae_pnl_pct')), 'conf': _f(c.get('ai_conf')),
            'block': (c.get('reason') or '')[:160], 'block_cls': '',
            'feat': _trade_feat(c), 'ctx': _slim(keep), 'path': None}


def _trade_feat(c: Dict) -> Dict:
    """Ознаки угоди: ознаки точки входу + 14 банерів на відкритті (30.12). ЧИСТА."""
    f = dict(c.get('ai_feat') or {})
    for k, v in banners_feat(c.get('side'), c.get('banners_open')).items():
        f.setdefault(k, v)
    return f


# ── 📥 30.12: УСІ ТІНІ БОТА → ПАМ'ЯТЬ ШІ ──
# Вимога: «передавай ШІ всі результати тіней, щоб він міг проводити
# повний аналіз всіх функцій бота». Крім тіней ШІ (входи, виходи, розряд,
# стопи, трейл, протилежний VOB) — ще: 🧠 теза → підтвердження, 🧪 тінь виходів
# «БЗ → TP1 → трейл» (кожна закрита угода бота будь-якої книги з фактом і
# варіантами), 💰 тінь Funding-монітора, 🎢 Фаза імпульсу, 🧭 точність напрямку
# Пружини. Один генератор — `shadow_case`; ключ стабільний → запис «оновити або
# вставити», дублів немає.
SHADOW_KINDS = {'thesis': 'h|', 'xsh': 'z|', 'fund': 'f|', 'pump': 'p|', 'sdir': 'g|'}


def _res_pct(v) -> Optional[str]:
    x = _f(v)
    return None if x is None else ('win' if x > 0 else ('loss' if x < 0 else 'flat'))


def shadow_case(kind: str, rec: Dict) -> Optional[Dict]:
    """Завершений запис будь-якої тіні → випадок пам'яті. ЧИСТА.
    → None, коли запис ще не завершений або без ключових полів."""
    if kind not in SHADOW_KINDS or not isinstance(rec, dict):
        return None
    pre = SHADOW_KINDS[kind]
    if kind == 'thesis':
        if not rec.get('done') or not rec.get('k'):
            return None
        cf, im = rec.get('conf') or {}, rec.get('imm') or {}
        key, sym, side, t = rec['k'], rec.get('S'), rec.get('side'), _f(rec.get('t'))
        res, r, verdict, scen = cf.get('res') or rec.get('state'), _f(cf.get('r')), rec.get('state'), rec.get('scen')
        mfe, mae = _f(cf.get('mfe')), _f(cf.get('mae'))
    elif kind == 'xsh':
        if rec.get('fact') is None or not rec.get('symbol'):
            return None
        sym, side, t = rec['symbol'], rec.get('side'), _f(rec.get('t0'))
        key = f"{sym}|{rec.get('book')}|{int(t or 0)}"
        res, r, verdict, scen = _res_pct(rec.get('fact')), _f(rec.get('fact')), rec.get('reason'), rec.get('src')
        mfe, mae = _f(rec.get('mfe')), None
    elif kind == 'fund':
        if not rec.get('res') or not rec.get('symbol'):
            return None
        sym, side, t = rec['symbol'], rec.get('side'), _f(rec.get('t'))
        key = f"{sym}|{rec.get('kind') or 'main'}|{int(t or 0)}"
        res, r, verdict, scen = rec.get('res'), _f(rec.get('r')), rec.get('res'), rec.get('kind') or 'main'
        mfe, mae = _f(rec.get('mfe')), _f(rec.get('mae'))
    elif kind == 'pump':
        if not rec.get('res') or not rec.get('symbol'):
            return None
        sym, t = rec['symbol'], _f(rec.get('t'))
        side = 'SHORT' if rec.get('stage') == 'exhaust' else 'LONG'
        key = f"{sym}|{rec.get('stage')}|{int(t or 0)}"
        res, r, verdict, scen = rec.get('res'), None, rec.get('stage'), 'pump'
        mfe, mae = _f(rec.get('mfe')), _f(rec.get('mae'))
    else:                                   # sdir — точність напрямку Пружини
        if not rec.get('end') and rec.get('kind') != 'fire':
            return None
        sym, side, t = rec.get('sym'), rec.get('dir') or rec.get('side'), _f(rec.get('t'))
        if not sym:
            return None
        key = f"{sym}|{rec.get('kind')}|{int(t or 0)}"
        res, r = _res_pct(rec.get('last')), _f(rec.get('last'))
        verdict, scen = rec.get('end') or rec.get('kind'), rec.get('kind')
        mfe, mae = _f(rec.get('mfe')), _f(rec.get('mae'))
    if not key or not sym:
        return None
    return {'key': (pre + str(key))[:120], 'kind': kind, 'symbol': sym,
            'side': str(side or '').upper() or None, 'scen': str(scen or '')[:24],
            'verdict': str(verdict or '')[:24], 'src': kind, 't': t, 'done': True, 'res': res, 'r': r,
            'mfe': mfe, 'mae': mae, 'conf': None, 'block': '', 'block_cls': '',
            'feat': {}, 'ctx': _slim(rec), 'path': None}


# ── 📥 ТІНЬОВІ ЖУРНАЛИ → ПАМ'ЯТЬ ШІ (07.12) ──
# Кожен ЗАВЕРШЕНИЙ тіньовий запис автоматично стає випадком пам'яті: 📊 розряд
# (точка підтвердження кожним способом), 📦 протилежний VOB 5m, 🛑 стопи /
# утримання в мінусі. Журнали в рушії обмежені (сотні записів), пам'ять — ні.
def case_from_dis(rec: Dict) -> Optional[Dict]:
    """📊 Тінь розряду → випадок `dis`: verdict = спосіб підтвердження (1h, 15m,
    5m, vob, vobl, v15), r = рух % за 24 год у бік входу, res = up | dn | false
    (хибний старт). ЧИСТА."""
    if not isinstance(rec, dict) or not rec.get('key') or not rec.get('done'):
        return None
    last = _f(rec.get('last'))
    res = 'false' if rec.get('false_t') else ('up' if (last or 0) > 0 else 'dn')
    return {'key': 'd|' + str(rec['key'])[:110], 'kind': 'dis', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': 'E2', 'verdict': str(rec.get('tf') or '')[:24],
            'src': 'shadow', 't': _f(rec.get('t')), 'done': True, 'res': res, 'r': last,
            'mfe': _f(rec.get('mfe')), 'mae': _f(rec.get('mae')), 'conf': None,
            'block': '', 'block_cls': '', 'feat': {},
            'ctx': _slim({k: rec.get(k) for k in ('px', 'edge', 'brk_t', 'false_t', 'false_last', 'zone',
                                                  'risk', 'vol_pct', 'zone_t', 'zone_last', 'lead',
                                                  'pierce_side', 'with_pierce', 'wait_min')}),
            'path': None}


def case_from_ovob(rec: Dict) -> Optional[Dict]:
    """📦 Момент протилежного VOB 5m → випадок `ovob` (res right | false | flat). ЧИСТА."""
    if not isinstance(rec, dict) or not rec.get('k') or not rec.get('done'):
        return None
    return {'key': 'o|' + str(rec['k'])[:110], 'kind': 'ovob', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': '', 'verdict': str(rec.get('exit_verdict') or '')[:24],
            'src': 'shadow', 't': _f(rec.get('t')), 'done': True, 'res': rec.get('res'),
            'r': _f(rec.get('r_at')), 'mfe': _f(rec.get('mfe')), 'mae': _f(rec.get('mae')),
            'conf': None, 'block': '', 'block_cls': '', 'feat': {},
            'ctx': _slim({k: rec.get(k) for k in ('px', 'risk', 'pnl_at', 'trade_pnl', 'zone', 'vol_pct',
                                                  'acted', 'opened_at')}),
            'path': None}


def case_from_sls(rec: Dict) -> Optional[Dict]:
    """🛑 Тінь стопів угоди → випадок `stop`: res = early | saved | flat (угоду
    закрив стоп) або kept (не стоп). ЧИСТА."""
    if not isinstance(rec, dict) or not rec.get('k') or not rec.get('done'):
        return None
    return {'key': 's|' + str(rec['k'])[:110], 'kind': 'stop', 'symbol': rec.get('S'),
            'side': rec.get('side'), 'scen': '', 'verdict': str(rec.get('verdict') or rec.get('reason') or '')[:24],
            'src': 'shadow', 't': _f(rec.get('t')), 'done': True,
            'res': rec.get('res') if rec.get('stopped') else 'kept', 'r': _f(rec.get('pnl')),
            'mfe': _f(rec.get('peak')), 'mae': _f(rec.get('mae')), 'conf': None,
            'block': (rec.get('stop_label') or '')[:160], 'block_cls': '', 'feat': {},
            'ctx': _slim({k: rec.get(k) for k in ('px', 'risk', 'stop_src', 'stops', 'held', 'stopped',
                                                  'mfe_after', 'mae_after')}),
            'path': None}


def bars_path(bars: Iterable, t0: float, horizon: float = HORIZON_SEC) -> List[List[float]]:
    """Шлях ціни після точки: [[t, o, h, l, c], …] у вікні. ЧИСТА."""
    out = []
    for b in bars or []:
        if not isinstance(b, dict):
            continue
        t = _f(b.get('t', b.get('time')))
        if t is None:
            continue
        if t > 1e11:
            t /= 1000.0
        if t + 3600 < t0 or t > t0 + horizon:
            continue
        vals = [_f(b.get(k1, b.get(k2))) for k1, k2 in (('o', 'open'), ('h', 'high'), ('l', 'low'), ('p', 'close'))]
        if None in vals:
            continue
        out.append([int(t)] + [round(v, 10) for v in vals])
    return out[-48:]


def case_size(case: Dict) -> int:
    try:
        return len(json.dumps({k: case.get(k) for k in ('feat', 'ctx', 'path', 'block')},
                              ensure_ascii=False, default=str).encode('utf-8'))
    except Exception:
        return 0


# ── перенос історії (разово) ──────────────────────────────────────────────
def _outcome(prices: List[Tuple[float, float]], t: float, side: str, risk: float = DEF_RISK,
             horizon: float = HORIZON_SEC, up_r: float = WIN_R, dn_r: float = 1.0):
    """Результат за ціновими точками (час ↑): (res, r, mfe, mae) | None. ЧИСТА."""
    seg = [(tt, p) for tt, p in prices if t <= tt <= t + horizon]
    if len(seg) < 3 or seg[0][0] - t > 3600:
        return None
    p0, sg = seg[0][1], (1.0 if str(side).upper() == 'LONG' else -1.0)
    if not p0:
        return None
    mfe = mae = 0.0
    last = 0.0
    for _, p in seg[1:]:
        mv = sg * (p - p0) / p0 * 100.0
        mfe, mae, last = max(mfe, mv), min(mae, mv), mv
        if mv <= -dn_r * risk:
            return 'loss', -dn_r, round(mfe, 3), round(mae, 3)
        if mv >= up_r * risk:
            return 'win', up_r, round(mfe, 3), round(mae, 3)
    return 'flat', round(max(-dn_r, min(up_r, last / risk)), 3), round(mfe, 3), round(mae, 3)


def point_key(symbol, side, t) -> tuple:
    """Одна точка ринку = (монета, бік, година). ЄДИНЕ правило проти дублів між
    джерелами (журнал тіні · епізоди · посівний файл). ЧИСТА."""
    tt = _f(t)
    return (str(symbol or '').upper(), str(side or '').upper(), int(tt // 3600) if tt is not None else None)


def backfill_cases(episodes: List[Dict], prices: Dict[str, List[Tuple[float, float]]],
                   research: Optional[List[Dict]] = None, skip_points=None) -> List[Dict]:
    """Історія епізодів «Пружини» і досліджень угод → випадки пам'яті. ЧИСТА.
    Кожна відмова / сигнал епізоду (подія з часом і боком) отримує результат
    за цінами аномалій (8 год, +1.5R раніше −1R, R = 1%); дублі (символ · бік ·
    клас · година) — один раз. Закриті угоди ШІ з досліджень → «вихід»
    (що ціна зробила за 4 год після закриття)."""
    out: List[Dict] = []
    seen = set()
    skip_points = set(skip_points or ())
    for ep in sorted(episodes or [], key=lambda e: (_f(e.get('started_at')) or 0, str(e.get('symbol')))):
        S = ep.get('symbol')
        evs = ep.get('events') or []
        if isinstance(evs, str):
            try:
                evs = json.loads(evs)
            except Exception:
                evs = []
        pr = prices.get(S) or []
        for e in evs:
            if not isinstance(e, dict):
                continue
            k = e.get('k')
            if k not in ('ai_block', 'brain_veto', 'signal', 'signal_rejected'):
                continue
            side = str(e.get('side') or '').upper()
            t = _f(e.get('t'))
            if side not in ('LONG', 'SHORT') or t is None:
                continue
            if k == 'signal':
                reason = ''
            elif k == 'brain_veto':
                reason = '🧠 мозок не пустив: ' + str(e.get('reason') or '')
            else:
                reason = str(e.get('reason') or 'інше')
            cls = block_class(reason)
            dk = (S, side, cls, int(t) // 3600)
            if dk in seen or point_key(S, side, t) in skip_points:
                continue
            seen.add(dk)
            o = _outcome(pr, t, side)
            if not o:
                continue
            out.append({'key': f"b|{S}|{side}|{cls or 'sig'}|{int(t) // 3600}", 'kind': 'entry', 'symbol': S,
                        'side': side, 'scen': ((ep.get('signal') or {}).get('scenario') or '') if k == 'signal' else '',
                        'verdict': '', 'src': 'backfill', 't': t, 'done': True, 'res': o[0], 'r': o[1],
                        'mfe': o[2], 'mae': o[3], 'conf': None, 'block': str(reason)[:160],
                        'block_cls': cls, 'feat': dict((ep.get('signal') or {}).get('feat') or {}) if k == 'signal' else {},
                        'ctx': _slim({'episode': {kk: ep.get(kk) for kk in (
                            'id', 'src', 'started_at', 'ended_at', 'charge0', 'charge_max', 'lean0',
                            'prob0', 'fire_side', 'discharge', 'move_pct', 'max_up_pct', 'max_dn_pct')},
                            'event': e}), 'path': None})
    for c in research or []:
        if not str(c.get('opened_by') or '').startswith('ai'):
            continue
        S, side, t = c.get('symbol'), str(c.get('side') or '').upper(), _f(c.get('closed_at'))
        if not S or side not in ('LONG', 'SHORT') or t is None:
            continue
        ctx = c.get('entry_ctx') or {}
        risk = _f(((ctx.get('ai_plan') or ctx.get('plan') or {}) if isinstance(ctx, dict) else {}).get('risk_pct')) or DEF_RISK
        o = _outcome(prices.get(S) or [], t, side, risk, EXIT_HORIZON_SEC, 1.0, 0.5)
        res = None if not o else ('early' if o[0] == 'win' else 'right')
        pnl = _f(c.get('pnl_pct'))
        out.append({'key': f"bx|{S}|{int(t)}", 'kind': 'exit', 'symbol': S, 'side': side, 'scen': '',
                    'verdict': (str(c.get('reason') or ''))[:24], 'src': 'backfill', 't': t,
                    'done': res is not None, 'res': res,
                    'r': round(pnl / risk, 3) if pnl is not None else None,
                    'mfe': o[2] if o else None, 'mae': o[3] if o else None, 'conf': None,
                    'block': str(c.get('reason') or '')[:160], 'block_cls': '', 'feat': {},
                    'ctx': _slim({k: c.get(k) for k in ('pnl_pct', 'peak_pnl_pct', 'mae_pnl_pct', 'reason',
                                                         'opened_at', 'closed_at', 'entry_ctx', 'summary',
                                                         'events', 'anomalies')}), 'path': None})
    return out


def anom_case(a: Dict) -> Optional[Dict]:
    """Аномалія обсягу з наслідком (o1/o4/o8) → випадок «аномалія» пам'яті. ЧИСТА.
    Таблиця аномалій чиститься через 60 днів — пам'ять зберігає їх назавжди."""
    if not isinstance(a, dict):
        return None
    S, t = a.get('symbol'), _f(a.get('ts'))
    o4, o8 = _f(a.get('o4')), _f(a.get('o8'))
    if not S or t is None or (o4 is None and o8 is None):
        return None
    hint = str(a.get('hint') or '')
    sd = 'LONG' if hint == 'up' else ('SHORT' if hint == 'down' else '')
    mv = o8 if o8 is not None else o4
    sg = 1.0 if sd == 'LONG' else (-1.0 if sd == 'SHORT' else 0.0)
    r = round(sg * mv, 3) if sg else None
    res = None if r is None else ('win' if r > 0.05 else ('loss' if r < -0.05 else 'flat'))
    ctx = a.get('ctx')
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except Exception:
            ctx = None
    keep = {k: a.get(k) for k in ('tf', 'bar_t', 'kind', 'hint', 'bar_dir', 'rv', 'buy_share', 'vol', 'med',
                                  'price', 'bar_chg', 'pre_chg', 'o1', 'o4', 'o8', 'hi', 'lo')}
    keep['ctx'] = ctx
    return {'key': f"a|{S}|{a.get('tf')}|{int(_f(a.get('bar_t')) or t)}|{a.get('kind')}", 'kind': 'anom',
            'symbol': S, 'side': sd, 'scen': str(a.get('kind') or '')[:8], 'verdict': str(a.get('tf') or ''),
            'src': 'anom', 't': t, 'done': True, 'res': res, 'r': r, 'mfe': _f(a.get('hi')),
            'mae': _f(a.get('lo')), 'conf': None, 'block': '', 'block_cls': '', 'feat': {},
            'ctx': _slim(keep), 'path': None}


def unique_cases(cases: List[Dict]) -> List[Dict]:
    """Один випадок на ключ (перший виграє) + одна точка входу на (монета · бік ·
    година · клас): журнал тіні йде першим, тож перенесене з історії його не
    дублює. ЧИСТА."""
    out, keys, pts = [], set(), set()
    for c in cases or []:
        k = c.get('key')
        if not k or k in keys:
            continue
        if c.get('kind') == 'entry':
            pk = point_key(c.get('symbol'), c.get('side'), c.get('t')) + (c.get('block_cls') or '',)
            if pk in pts:
                continue
            pts.add(pk)
        keys.add(k)
        out.append(c)
    return out


def _hist_feat(rec: Dict, feat: Dict, side: str, scen: str) -> Dict:
    """📥 30.12: ознаки історичної точки = ознаки входу + КОНТЕКСТ (тренд 4H, EMA200,
    BTC 4 год, сценарій) — ті самі, що в живих точок, тож k-NN їх порівнює без штрафу."""
    out = {k: v for k, v in (feat or {}).items() if _f(v) is not None}
    if rec.get('ctx_n') is not None or rec.get('btc4') is not None:
        out.update(ctx_feat(side, scen, ctx_n=rec.get('ctx_n'), ctx_parts=rec.get('ctx_parts'),
                            btc4=rec.get('btc4')))
    return out


def hist_case(rec: Dict) -> Optional[Dict]:
    """📥 29.12: точка входу з історичного прогону свічок бірж → випадок пам'яті
    `entry` з джерелом `hist` (вага HIST_W). Результат — те саме правило тіні, що
    й у живих точок (+1.5R раніше −1R за 8 год). ЧИСТА; без ознак / результату → None."""
    if not isinstance(rec, dict):
        return None
    S, sd, t = str(rec.get('S') or '').upper(), str(rec.get('side') or '').upper(), _f(rec.get('t'))
    feat = rec.get('feat') if isinstance(rec.get('feat'), dict) else None
    if not S or sd not in ('LONG', 'SHORT') or t is None or not feat or rec.get('sh_res') not in ('win', 'loss', 'flat'):
        return None
    scen = str(rec.get('scen') or '')[:8]
    return {'key': f"hh|{S}|{sd}|{scen}|{int(t) // 900}", 'kind': 'entry', 'src': HIST_SRC,
            'symbol': S, 'side': sd, 'scen': scen, 'verdict': '', 't': t, 'done': True,
            'res': rec['sh_res'], 'r': _f(rec.get('sh_r')), 'mfe': _f(rec.get('sh_mfe')),
            'mae': _f(rec.get('sh_mae')), 'conf': None, 'block': '', 'block_cls': '',
            'feat': _hist_feat(rec, feat, sd, scen),
            'ctx': _slim({k: rec.get(k) for k in HIST_KEEP if rec.get(k) is not None}),
            'path': None}


def load_seed(path: str) -> List[Dict]:
    """Посівний файл пам'яті (tools/build_ai_memory_seed.py). Немає / битий → []."""
    import gzip
    import os
    if not path or not os.path.exists(path):
        return []
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            d = json.load(f)
        return [c for c in (d.get('cases') or []) if isinstance(c, dict) and c.get('key')]
    except Exception:
        return []


def dedup_entries(entries: List[Dict]) -> List[Dict]:
    """Один голос на точку: (монета · бік · година · клас відмови). Живий запис
    сильніший за перенесений з історії. ЧИСТА."""
    best: Dict[tuple, Dict] = {}
    for c in entries or []:
        k = point_key(c.get('symbol'), c.get('side'), c.get('t')) + (c.get('block_cls') or '',)
        old = best.get(k)
        _weak = ('backfill', HIST_SRC)
        if old is None or (old.get('src') in _weak and c.get('src') not in _weak):
            best[k] = c
    return list(best.values())


# ── навчання ──────────────────────────────────────────────────────────────
def learn(cases: List[Dict]) -> Dict:
    """🧠 Усе, чого мозок навчився з пам'яті. ЧИСТА.
    → {'base', 'gates' {cls: stat+verdict}, 'gates_side' {cls|SIDE}, 'scen'
       {E2|LONG: stat+edge}, 'exits' {verdict|bucket: {n, early, share, hold}}, 'n'}."""
    entries = dedup_entries([c for c in cases or [] if c.get('kind') == 'entry' and c.get('done') and c.get('res')])
    base = _stat([c for c in entries if not c.get('block_cls')])
    gates: Dict[str, Dict] = {}
    gates_side: Dict[str, Dict] = {}
    by: Dict[str, List[Dict]] = {}
    for c in entries:
        if c.get('block_cls'):
            by.setdefault(c['block_cls'], []).append(c)
    thr = max(GATE_EDGE_R, base['shr'] if base['n'] >= GATE_MIN_N else GATE_EDGE_R)

    def _verdict(cls, st):
        if cls in NEVER:
            return 'protective'
        if st['n'] < GATE_MIN_N:
            return 'learning'
        if cls in OVERRIDABLE and st['shr'] >= thr:
            return 'override'
        return 'keep'
    for cls, rs in by.items():
        st = _stat(rs)
        st['verdict'] = _verdict(cls, st)
        st['label'] = CLASS_UA.get(cls, cls)
        gates[cls] = st
        for sd in ('LONG', 'SHORT'):
            s2 = _stat([c for c in rs if c.get('side') == sd])
            if s2['n']:
                s2['verdict'] = _verdict(cls, s2)
                gates_side[f'{cls}|{sd}'] = s2
    scen: Dict[str, Dict] = {}
    for c in entries:
        if c.get('scen') and c.get('src') != 'backfill':
            scen.setdefault(f"{c['scen']}|{c.get('side')}", []).append(c)
    scen = {k: _stat(v) for k, v in scen.items()}
    for k, st in scen.items():
        st['edge'] = bool(st['n'] >= SCEN_MIN_N and st['shr'] >= SCEN_EDGE_R and (st['wr'] or 0) >= SCEN_MIN_WR)
    exits: Dict[str, Dict] = {}
    for c in cases or []:
        if c.get('kind') != 'exit' or not c.get('done') or c.get('res') not in ('early', 'right', 'late'):
            continue
        v = c.get('verdict') or '?'
        r = _f(c.get('r'))
        bk = 'pos' if (r is not None and r >= 0) else ('neg' if r is not None else 'any')
        for key in (v, f'{v}|{bk}'):
            st = exits.setdefault(key, {'n': 0, 'early': 0, 'right': 0})
            st['n'] += 1
            st['early'] += 1 if c['res'] == 'early' else 0
            st['right'] += 1 if c['res'] == 'right' else 0
    for key, st in exits.items():
        # частка «зарано», усушена до 0.4 (нейтраль) на малій вибірці
        st['share'] = round((st['early'] + 0.4 * 10) / (st['n'] + 10), 3)
        st['hold'] = bool(key.split('|')[0] in EXIT_ADJUSTABLE and st['n'] >= EXIT_MIN_N
                          and st['share'] >= EXIT_EARLY_MAX)
    # 📊 способи підтвердження розряду (тінь, кожна точка кожним способом)
    dis: Dict[str, Dict] = {}
    for c in cases or []:
        if c.get('kind') != 'dis' or not c.get('done'):
            continue
        d = dis.setdefault(c.get('verdict') or '?', {'n': 0, 'up': 0, 'false': 0, 'sum': 0.0})
        d['n'] += 1
        d['up'] += 1 if c.get('res') == 'up' else 0
        d['false'] += 1 if c.get('res') == 'false' else 0
        d['sum'] += float(_f(c.get('r')) or 0.0)
    for d in dis.values():
        d['avg'] = round(d['sum'] / d['n'], 3) if d['n'] else None
        d['up_pct'] = round(100.0 * d['up'] / d['n'], 1) if d['n'] else None
        d['false_pct'] = round(100.0 * d['false'] / d['n'], 1) if d['n'] else None
        d['sum'] = round(d['sum'], 2)
    stops: Dict[str, int] = {}
    for c in cases or []:
        if c.get('kind') == 'stop' and c.get('done'):
            stops[c.get('res') or '?'] = stops.get(c.get('res') or '?', 0) + 1
    sweeps = sweep_learn(cases)
    stopx = stopx_learn(cases)
    kinds = {}
    for c in cases or []:
        kinds[c.get('kind') or '?'] = kinds.get(c.get('kind') or '?', 0) + 1
    return {'base': base, 'sweeps': sweeps, 'stopx': stopx, 'thr': round(thr, 3), 'gates': gates, 'gates_side': gates_side,
            'scen': scen, 'exits': exits, 'n': len(cases or []), 'kinds': kinds,
            'dis': dis, 'stops': stops, 'lead': lead_stats(cases),
            'done': len(entries)}


SWEEP_MIN_N = 30

# 🛑 30.12: стоп × вихід. Історія бірж (17 640 входів, 3% депозиту ризику, проковзування
# 0.05% на вихід): тісний стоп OB 15m — найгірше, мінімальна відстань + ранній беззбиток —
# найкраще в усіх кварталах. Політика = «мінімум стопу % | беззбиток на +N %».
STOPX_MIN_N = 200
STOPX_STOPS = {'ob': 0.0, 'ob_min3': 3.0, 'ob_min4': 4.0, 'ob_min5': 5.0, 'ob_min6': 6.0}
STOPX_EXITS = {'lock': None, 'be02': 0.2, 'be03': 0.3, 'be05': 0.5}
STOPX_DEFAULT = ('ob_min4', 'be02')


def stopx_bucket(rk) -> str:
    """Відстань стопу OB 15m від входу: s0 < 1.5% · s1 < 2.5% · s2 < 4% · s3 далі."""
    r = _f(rk)
    if r is None:
        return 's?'
    return 's0' if r < 1.5 else ('s1' if r < 2.5 else ('s2' if r < 4.0 else 's3'))


def stopx_learn(cases: List[Dict]) -> Dict:
    """ЧИСТА: {bucket: {policy: {n, avg}}} — результат кожної політики стопу (% депозиту
    на угоду при 3% ризику, з проковзуванням) на випадках `stopx`."""
    acc: Dict[str, Dict[str, list]] = {}
    for c in cases or []:
        if c.get('kind') != 'stopx' or not c.get('done'):
            continue
        ctx = c.get('ctx') or {}
        dep = ctx.get('dep') or {}
        w = case_w(c)
        for b in (stopx_bucket(ctx.get('rk')), 'all'):
            d = acc.setdefault(b, {})
            for k, v in dep.items():
                st, _, ex = str(k).partition('|')
                if st not in STOPX_STOPS or ex not in STOPX_EXITS:
                    continue
                v = _f(v)
                if v is None:
                    continue
                a = d.setdefault(k, [0, 0.0, 0.0])
                a[0] += 1
                a[1] += w
                a[2] += w * v
    out: Dict[str, Dict] = {}
    for b, d in acc.items():
        out[b] = {k: {'n': a[0], 'avg': round(a[2] / a[1], 4) if a[1] else None} for k, a in d.items()}
    return out


def stopx_pick(learned: Optional[Dict], rk) -> Dict:
    """ЧИСТА: політика стопу для угоди з відстанню OB 15m `rk` %.
    Спершу група відстані (≥ STOPX_MIN_N), інакше всі, інакше STOPX_DEFAULT.
    → {name, min_pct, be_at, bucket, n, avg, src}."""
    sx = (learned or {}).get('stopx') or {}
    b = stopx_bucket(rk)
    for g in (b, 'all'):
        pol = {k: v for k, v in (sx.get(g) or {}).items()
               if (v or {}).get('n', 0) >= STOPX_MIN_N and v.get('avg') is not None}
        if pol:
            k = max(pol, key=lambda z: pol[z]['avg'])
            st, _, ex = k.partition('|')
            return {'name': k, 'min_pct': STOPX_STOPS[st], 'be_at': STOPX_EXITS[ex], 'bucket': g,
                    'n': pol[k]['n'], 'avg': pol[k]['avg'], 'src': 'memory'}
    st, ex = STOPX_DEFAULT
    return {'name': st + '|' + ex, 'min_pct': STOPX_STOPS[st], 'be_at': STOPX_EXITS[ex],
            'bucket': b, 'n': 0, 'avg': None, 'src': 'default'}


def sweep_bucket(depth_atr) -> str:
    """Глибина виносу за стоп у ATR 15m: d0 < 0.5 · d1 < 1.5 · d2 далі."""
    d = _f(depth_atr)
    if d is None:
        return 'd?'
    return 'd0' if d < 0.5 else ('d1' if d < 1.5 else 'd2')


def sweep_learn(cases: List[Dict]) -> Dict:
    """🪤 30.12: винос стопу — що дав повторний вхід після повернення за рівень, за
    глибиною виносу (жива тінь + історія бірж). ЧИСТА → {bucket: {n, win, avg, w}}."""
    out: Dict[str, Dict] = {}
    for c in cases or []:
        if c.get('kind') != 'sweep' or not c.get('done'):
            continue
        m1 = ((c.get('ctx') or {}).get('m1') or {})
        if m1.get('state') not in ('win', 'loss', 'time'):
            continue
        r = _f(m1.get('pnl'))
        if r is None:
            continue
        w = case_w(c)
        cb = 'cb' if m1.get('closed_beyond') else 'wk'
        for k in (cb + '|' + sweep_bucket(m1.get('depth_atr')), cb, 'all'):
            d = out.setdefault(k, {'n': 0, 'w': 0.0, 'sw': 0.0, 'wins': 0.0})
            d['n'] += 1
            d['w'] += w
            d['sw'] += w * r
            d['wins'] += w * (1.0 if r > 0 else 0.0)
    for d in out.values():
        d['avg'] = round(d['sw'] / d['w'], 3) if d['w'] else None
        d['win'] = round(100.0 * d['wins'] / d['w'], 1) if d['w'] else None
        d.pop('sw', None)
        d.pop('wins', None)
        d['w'] = round(d['w'], 1)
    return out


def sweep_ok(learned: Optional[Dict], depth_atr, closed_beyond: bool = True) -> Tuple[bool, str]:
    """Чи варто повторно входити після виносу такої глибини (E4 власних угод).
    Спершу досвід тієї самої групи (закриття за рівнем / ґніт + глибина), далі лише
    за закриттям. Досвіду < SWEEP_MIN_N → так (вирішує правило); середній ≤ 0 → ні."""
    sw = (learned or {}).get('sweeps') or {}
    cb = 'cb' if closed_beyond else 'wk'
    b = cb + '|' + sweep_bucket(depth_atr)
    if (sw.get(b) or {}).get('n', 0) < SWEEP_MIN_N:
        b = cb
    st = sw.get(b) if (sw.get(b) or {}).get('n', 0) >= SWEEP_MIN_N else None
    if not st:
        return True, ''
    if (st.get('avg') or 0) <= 0:
        return False, (f"🧠 досвід: повторний вхід після виносу {b} давав "
                       f"{st.get('avg')}% (у плюсі {st.get('win')}%, n {st.get('n')})")
    return True, f"🧠 досвід: {st.get('avg')}% · у плюсі {st.get('win')}% (n {st.get('n')})"


def gate_override(learned: Optional[Dict], cls: str, side: str) -> Tuple[bool, str]:
    """Чи знімає пам'ять ці ворота для цього боку. ЧИСТА.
    Статистика саме боку (≥ GATE_MIN_N) сильніша за загальну класу."""
    if not cls or cls not in OVERRIDABLE:
        return False, ''
    L = learned or {}
    st = (L.get('gates_side') or {}).get(f'{cls}|{str(side).upper()}') or {}
    if st.get('n', 0) < GATE_MIN_N:
        st = (L.get('gates') or {}).get(cls) or {}
    if st.get('verdict') != 'override':
        return False, ''
    b = L.get('base') or {}
    return True, (f"🧠 пам'ять: ворота «{CLASS_UA.get(cls, cls)}» відсікали кращі точки — "
                  f"{st.get('n')} випадків, ✅ {st.get('wr')}%, {st.get('exp_r')}R"
                  + (f" (пройдені: ✅ {b.get('wr')}%, {b.get('exp_r')}R)" if b.get('n') else ''))


def scen_edge(learned: Optional[Dict], key: str, side: str) -> Tuple[bool, str]:
    """Сценарій, якого немає в налаштуваннях, але пам'ять бачить перевагу. ЧИСТА."""
    st = ((learned or {}).get('scen') or {}).get(f'{key}|{str(side).upper()}') or {}
    if not st.get('edge'):
        return False, ''
    return True, (f"🧠 пам'ять: сценарій {key} {str(side).upper()} — {st['n']} випадків, "
                  f"✅ {st['wr']}%, {st['exp_r']}R")


def exit_hold(learned: Optional[Dict], verdict: str, r=None) -> Tuple[bool, str]:
    """Причина виходу, що в пам'яті частіше була «зарано», сама не закриває. ЧИСТА.
    Захисні (не в EXIT_ADJUSTABLE) — ніколи не тримаємо."""
    if verdict not in EXIT_ADJUSTABLE:
        return False, ''
    ex = (learned or {}).get('exits') or {}
    rv = _f(r)
    bk = 'pos' if (rv is not None and rv >= 0) else ('neg' if rv is not None else None)
    for key in ([f'{verdict}|{bk}'] if bk else []) + [verdict, f'ai_exit|{bk}' if bk else 'ai_exit', 'ai_exit']:
        st = ex.get(key) or {}
        if st.get('n', 0) >= EXIT_MIN_N:
            if st.get('hold'):
                return True, (f"🧠 пам'ять: вихід «{verdict}» у {st['early']} з {st['n']} схожих випадків "
                              f"був зарано — тримаємо до ще одного свідчення")
            return False, ''
    return False, ''


LOSS_MIN_N = 12                # стільки виходів у мінусі — і пам'ять судить причину
LOSS_RIGHT_MIN = 0.6           # частка «вчасно» серед них ≥ → причина закриває і в мінусі


def loss_close_ok(learned: Optional[Dict], verdict: str) -> Tuple[bool, str]:
    """🛑 Мʼякий вихід у МІНУСІ: ШІ дозволяє закрити, коли в пам'яті такі
    виходи в мінусі (≥ LOSS_MIN_N) були «вчасно» ≥ 60% (ціна потім не повернулась
    на 1R у бік угоди). Мало досвіду → ні (діє правило). ЧИСТА."""
    st = ((learned or {}).get('exits') or {}).get(f'{verdict}|neg') or {}
    n = int(st.get('n') or 0)
    if n < LOSS_MIN_N:
        return False, ''
    sh = float(st.get('right') or 0) / n
    if sh >= LOSS_RIGHT_MIN:
        return True, (f"🧠 пам'ять: вихід «{verdict}» у мінусі був вчасно в {st.get('right')} з {n} "
                      f"випадків — закриваємо")
    return False, ''


# 🧠 29.12: ШІ — ГОЛОВНЕ РІШЕННЯ ВХОДУ (база еталонів лише накопичує).
# k-NN по всій пам'яті; кожен випадок має ВАГУ: реальна угода ШІ важить більше
# за тіньову точку, а угода з бази еталонів (відмінна / антибаза, з повним
# записом) — найбільше. Так ШІ бере з бази еталонів максимум, але не
# покладається на кілька її записів.
ENTRY_W = 1.0
TRADE_W = 3.0
ETALON_W = 4.0
HIST_W = 0.5            # 29.12: історичний випадок (прогін свічок бірж) — голос слабший за живу тінь
HIST_SRC = 'hist'
HIST_KEEP = ('px', 'charge', 'lean', 'risk', 'ob_risk', 'oi4', 'fund', 'btc24', 'ex', 'flow_raw',
             'ctx_n', 'ctx_parts', 'btc4')
MEM_SKIP_R = -0.10            # схожі випадки дають ≤ −0.1R …
MEM_SKIP_P = 0.25             # … або ✅ ≤ 25% → ШІ каже «ні»
MEM_MIN_REAL = 0              # (резерв) мінімум реальних угод серед сусідів


def case_w(c: Dict) -> float:
    """Вага випадку для k-NN. ЧИСТА."""
    w = _f((c or {}).get('w'))
    if w is not None and w > 0:
        return w
    if (c or {}).get('src') == HIST_SRC:
        return HIST_W
    return {'trade': TRADE_W, 'etalon': ETALON_W}.get((c or {}).get('kind'), ENTRY_W)


def etalon_cases(good: List[Dict], anti: List[Dict]) -> List[Dict]:
    """🏆 Записи бази еталонів / антибази → випадки пам'яті (kind 'etalon'). ЧИСТА."""
    out = []
    for base, res in ((good or [], 'win'), (anti or [], 'loss')):
        for e in base:
            if not isinstance(e, dict) or not e.get('feat') or not e.get('sym'):
                continue
            sd = str(e.get('side') or '').upper()
            if sd not in ('LONG', 'SHORT'):
                continue
            out.append({'key': f"x|{e['sym']}|{int(_f(e.get('t')) or 0)}", 'kind': 'etalon',
                        'symbol': e['sym'], 'side': sd, 'scen': e.get('scen') or '',
                        't': _f(e.get('t')), 'done': True, 'res': res, 'r': _f(e.get('r')),
                        'feat': dict(e['feat']), 'w': ETALON_W})
    return out


def pool_merge(entries: List[Dict], trades: List[Dict], etalons: List[Dict]) -> List[Dict]:
    """Пул k-NN: тіньові точки + реальні угоди ШІ + еталони. Угода, яка є в базі
    еталонів, береться ОДИН раз — як еталон (вища вага). ЧИСТА."""
    ex = {(e.get('symbol'), int(_f(e.get('t')) or 0)) for e in etalons or []}
    tr = [c for c in trades or [] if (c.get('symbol'), int(_f(c.get('t')) or 0)) not in ex]
    ok = lambda c: c.get('res') and c.get('feat') and c.get('done', True)
    rows = sorted((c for c in list(entries or []) + tr if ok(c)), key=lambda c: _f(c.get('t')) or 0)
    # еталони — в КІНЦІ: зріз «найсвіжіших N» їх ніколи не відкидає
    return rows + [c for c in etalons or [] if ok(c)]


def brain_verdict(kn: Optional[Dict], s: Optional[Dict] = None) -> Dict:
    """🧠 Вердикт ШІ на вхід. ЧИСТА.
    → {verdict take|skip|learning, reason, p_win, exp_r, n, n_real}."""
    s = s or {}
    kn = kn or {}
    out = {'verdict': 'learning', 'reason': '', 'p_win': kn.get('p_win'),
           'exp_r': kn.get('exp_r'), 'n': kn.get('n') or 0, 'n_real': kn.get('n_real')}
    if not kn.get('ok'):
        out['reason'] = (f"ШІ збирає досвід: схожих випадків цього боку {out['n']} "
                         f"(потрібно ≥ {KNN_MIN_N}) — вирішують правила")
        return out
    sr = float(s.get('mem_skip_r', MEM_SKIP_R))
    sp = float(s.get('mem_skip_p', MEM_SKIP_P))
    p, r = float(kn.get('p_win') or 0), float(kn.get('exp_r') or 0)
    tail = f" (схожих {KNN_K} з {out['n']}" + (f", з них реальних угод {kn.get('n_real')}" if kn.get('n_real') else '') + ')'
    if r <= sr or p <= sp:
        out['verdict'] = 'skip'
        out['reason'] = f"схожі випадки: ✅ {round(p * 100)}% · очікувано {r:+.2f}R — вхід не вигідний" + tail
    else:
        out['verdict'] = 'take'
        out['reason'] = f"схожі випадки: ✅ {round(p * 100)}% · очікувано {r:+.2f}R" + tail
    return out


def knn(feat: Dict, side: str, pool: List[Dict], k: int = KNN_K) -> Dict:
    """k найближчих результатів пам'яті того самого боку. ЧИСТА.
    → {n, p_win, exp_r, ok (голос є)}."""
    sd = str(side).upper()
    rows = [c for c in pool or [] if c.get('side') == sd and c.get('feat') and c.get('res')]
    out = {'n': len(rows), 'p_win': None, 'exp_r': None, 'ok': False}
    if len(rows) < KNN_MIN_N or not feat:
        return out
    ds = []
    for c in rows[-KNN_POOL:]:
        f2 = c['feat']
        ks = [x for x in feat if x in f2 and _f(feat[x]) is not None and _f(f2[x]) is not None]
        if len(ks) < 4:
            continue
        # 30.12: ознака контексту, якої випадок не знає → штраф (повна картина важливіша)
        miss = sum(1 for x in feat if x in CTX_SET and _f(feat[x]) is not None and _f(f2.get(x)) is None)
        d = math.sqrt((sum((float(feat[x]) - float(f2[x])) ** 2 for x in ks) + miss * MISS_D2)
                      / (len(ks) + miss))
        ds.append((d, c))
    if len(ds) < k:
        return out
    ds.sort(key=lambda x: x[0])
    near = ds[:k]
    ws = [max(0.02, 1.0 - min(1.0, d)) * case_w(c) for d, c in near]
    W = sum(ws)
    out['n_real'] = sum(1 for _, c in near if c.get('kind') in ('trade', 'etalon'))
    out['p_win'] = round(sum(w for w, (_, c) in zip(ws, near) if c['res'] == 'win') / W, 3)
    out['exp_r'] = round(sum(w * float(c.get('r') or 0) for w, (_, c) in zip(ws, near)) / W, 3)
    out['ok'] = True
    out['near_d'] = round(near[0][0], 3)
    return out


def knn_index(pool: List[Dict]) -> Dict:
    """🧠 Індекс k-NN (07.12): матриця ознак по кожному боку (numpy) — щоб
    40 000 випадків порівнювались за мілісекунди. Немає numpy → None (тоді
    `knn` рахує по-старому)."""
    try:
        import numpy as np
    except Exception:
        return {}
    out = {}
    for sd in ('LONG', 'SHORT'):
        rows = [c for c in pool or [] if c.get('side') == sd and c.get('feat') and c.get('res')][-KNN_POOL:]
        if not rows:
            continue
        keys = sorted({k for c in rows for k in c['feat']})
        M = np.full((len(rows), len(keys)), np.nan)
        for i, c in enumerate(rows):
            f2 = c['feat']
            for j, k in enumerate(keys):
                v = _f(f2.get(k))
                if v is not None:
                    M[i, j] = v
        out[sd] = {'keys': keys, 'M': M, 'win': np.array([c['res'] == 'win' for c in rows]),
                   'r': np.array([float(_f(c.get('r')) or 0.0) for c in rows]), 'n': len(rows),
                   'w': np.array([case_w(c) for c in rows]),
                   'real': np.array([c.get('kind') in ('trade', 'etalon') for c in rows])}
    return out


def knn_fast(feat: Dict, side: str, index: Dict, k: int = KNN_K) -> Optional[Dict]:
    """k-NN за індексом — той самий результат, що `knn`. ЧИСТА (numpy)."""
    ix = (index or {}).get(str(side).upper())
    if ix is None:
        return None
    import numpy as np
    out = {'n': ix['n'], 'p_win': None, 'exp_r': None, 'ok': False}
    if ix['n'] < KNN_MIN_N or not feat:
        return out
    f = np.array([(_f(feat.get(kk)) if _f(feat.get(kk)) is not None else np.nan) for kk in ix['keys']])
    D = (ix['M'] - f) ** 2
    ok = ~np.isnan(D)
    cnt = ok.sum(axis=1)
    sq = np.where(ok, D, 0.0).sum(axis=1)
    valid = cnt >= 4
    if valid.sum() < k:
        return out
    # 30.12: штраф за ознаки контексту, яких випадок не знає (як у `knn`)
    qctx = np.array([kk in CTX_SET for kk in ix['keys']]) & ~np.isnan(f)
    miss = (np.isnan(ix['M']) & qctx).sum(axis=1)
    miss = miss + sum(1 for kk in feat if kk in CTX_SET and _f(feat.get(kk)) is not None
                      and kk not in ix['keys'])
    d = np.full(len(cnt), np.inf)
    d[valid] = np.sqrt((sq[valid] + miss[valid] * MISS_D2) / (cnt[valid] + miss[valid]))
    # стабільне сортування — та сама черговість, що в `knn` (свіжіші при рівній відстані — пізніше)
    near = np.argsort(d, kind='stable')[:k]
    ws = np.maximum(0.02, 1.0 - np.minimum(1.0, d[near]))
    if 'w' in ix:
        ws = ws * ix['w'][near]
    W = ws.sum()
    if 'real' in ix:
        out['n_real'] = int(ix['real'][near].sum())
    out['p_win'] = round(float((ws * ix['win'][near]).sum() / W), 3)
    out['exp_r'] = round(float((ws * ix['r'][near]).sum() / W), 3)
    out['ok'] = True
    out['near_d'] = round(float(d[near[0]]), 3)
    return out


def knn_good(kn: Optional[Dict]) -> bool:
    """k-NN за вхід: ✅ ≥ 45% і очікувано > +0.1R. ЧИСТА."""
    kn = kn or {}
    return bool(kn.get('ok') and (kn.get('p_win') or 0) >= 0.45 and (kn.get('exp_r') or 0) > 0.1)


def prune_plan(rows: List[Dict], total_bytes: int, max_bytes: int) -> List[int]:
    """Стеля ємності: які id прибрати (найменш показові першими). ЧИСТА.
    rows: [{id, t, done, res, kind, size}]. Порядок: незавершені старші за
    добу (результату вже не буде) → «flat» найстаріші → решта найстаріші.
    Угоди (kind trade) — останніми."""
    if total_bytes <= max_bytes:
        return []
    need = total_bytes - int(max_bytes * 0.95)
    def _rank(r):
        if not r.get('done'):
            g = 0
        elif r.get('kind') == 'trade':
            g = 3
        elif r.get('res') == 'flat':
            g = 1
        else:
            g = 2
        return (g, float(r.get('t') or 0))
    out, freed = [], 0
    for r in sorted(rows or [], key=_rank):
        if freed >= need:
            break
        out.append(r['id'])
        freed += int(r.get('size') or 0)
    return out


def memory_view(learned: Optional[Dict], size_bytes: int, rows: int) -> Dict:
    """Стан для панелі ШІ. ЧИСТА."""
    L = learned or {}
    mb = round(size_bytes / 1048576.0, 2)
    gates = sorted(((k, v) for k, v in (L.get('gates') or {}).items()), key=lambda kv: -kv[1].get('n', 0))
    return {'mb': mb, 'target_mb': MEM_TARGET_MB, 'max_mb': MEM_MAX_MB, 'rows': rows,
            'fill_pct': round(min(100.0, 100.0 * mb / MEM_TARGET_MB), 1),
            'base': L.get('base'), 'thr': L.get('thr'), 'kinds': L.get('kinds') or {},
            'done': L.get('done'),
            'gates': [dict(v, cls=k) for k, v in gates],
            'scen': [dict(v, key=k) for k, v in sorted((L.get('scen') or {}).items())],
            'exits': [dict(v, key=k) for k, v in sorted((L.get('exits') or {}).items()) if '|' not in k],
            'exits_neg': [dict(v, key=k.split('|')[0]) for k, v in sorted((L.get('exits') or {}).items())
                          if k.endswith('|neg')],
            'dis': L.get('dis') or {}, 'stops': L.get('stops') or {},
            'sweeps': L.get('sweeps') or {},
            'stopx': L.get('stopx') or {},
            'lead': L.get('lead') or {},
            'at': L.get('at')}
