"""🎓 САМОНАВЧАННЯ ШІ ПО ВСІХ НАПРЯМКАХ (вимога 24.11). ЧИСТІ функції, без I/O.

Дослівно: «Бот має самостійно тренувати і вдосконалювати свій мозок по всіх
напрямках, з якими він працює.»

До цього мозок учився лише на ВЛАСНИХ закритих угодах (еталон / антибаза), а
угод мало — вчився б місяцями. Тепер кожне рішення ШІ має ТІНЬОВИЙ результат,
незалежно від того, чи стало воно угодою:

• ВХІД — кожна готова точка входу (сценарії E1–E4, і ті, що йдуть ⚠ сигналом у
  Telegram / на графік) пишеться в журнал і ведеться 8 год закритими 1h-свічками:
  що сталося раніше — ціна пройшла +WIN_R × ризик (✅) чи −1 × ризик (❌).
  Обидва в одній свічці — рахуємо ❌ (консервативно, як у бектесті).
• ВИХІД — кожне закриття угоди ШІ: чи продовжила ціна рух у бік угоди на ≥1R
  раніше, ніж відкотилась на ½R (вихід «зарано») — 4 год.
• ПІДТВЕРДЖЕННЯ РОЗРЯДУ — тінь 1H / 15m / 5m (уже ведеться) → найкращий TF.

Що мозок робить із цим (кожна вага має стелю і поріг вибірки):
1. сценарій × бік → множник впевненості 0.6…1.4 (очікуваний R, усушений до
   нуля на малій вибірці) — гірші сценарії отримують нижчу впевненість і
   відсікаються порогом «🎯 впевненість ≥», кращі — вищу;
2. тіньові ✅ / ❌ — ВІРТУАЛЬНИЙ досвід для 🏆🧠 мозку еталонів (вага ½ від
   реальної угоди) — мозок дозріває на ринку, а не лише на власних угодах;
3. причина виходу, яка частіше за все виявлялась «зарано», перестає закривати
   сама (потрібне ще одне свідчення). Захисні виходи (стоп, хибний старт,
   сценарій, 🔥→🧽, усі групи) НЕ чіпаються ніколи;
4. TF підтвердження розряду «авто» → TF з найкращим тіньовим результатом.
Аномалії обсягу (ваги видів) калібруються як і раніше — `calibration()`.
"""
from typing import Dict, List, Optional

HORIZON_SEC = 8 * 3600          # тіньовий вхід ведемо 8 год
EXIT_HORIZON_SEC = 24 * 3600    # тінь після виходу — 24 год (21.12; було 4 год)
WIN_R = 1.5                     # ✅ = +1.5R раніше за −1R
EXIT_LATE_R = 1.0               # «зарано» = ще +1R у бік угоди після виходу …
EXIT_BACK_R = 0.5               # … раніше, ніж ½R проти
LATE_PEAK_R = 1.0               # «запізно» (07.12): пік угоди ≥ 1R …
LATE_GIVE_SHARE = 0.5           # … і до виходу віддано ≥ половини піку
DEF_RISK_PCT = 1.0              # ризик тіні, коли плану немає (% від ціни)
RISK_MIN, RISK_MAX = 0.3, 6.0
MIN_N = 15                      # менше випадків — вага 1.0 (не вигадуємо)
SHRINK = 20                     # усушка: вага × n / (n + SHRINK)
FACT_LO, FACT_HI = 0.6, 1.4
TRUST_MIN = 0.4                 # частка «вихід був вчасно» нижче → вихід сам не закриває
ENTRY_MAX = 3000
EXIT_MAX = 600
# 📦 Моменти «протилежний VOB 5m у відкритій угоді» (07.12): кожна поява
# ведеться в тіні OVOB_HORIZON_SEC — чи мав блок рацію.
OVOB_HORIZON_SEC = 4 * 3600
OVOB_R = 1.0                    # «мав рацію» = ціна пішла проти угоди ≥1R раніше +1R у бік
OVOB_MAX = 600
VIRTUAL_W = 0.5                 # вага віртуального досвіду в мозку еталонів
DIS_MIN_DONE = 20               # тінь TF розряду: стільки завершених, щоб обирати «авто»
PROTECTIVE = ('invalid', 'false_start', 'structure', 'lost', 'scenario', 'combo', 'all')
# 07.12: підтверджений розворот 15m/1h — не «м'яка» причина, навчання його не відкладає.
ADJUSTABLE = ('close', 'giveback', 'target', 'time', 'opp_vob')
SCEN_UA = {'E1': '🔁 Розворот (climax)', 'E2': '💥 Пробій (squeeze)',
           'E3': '↗ Продовження (pullback)', 'E4': '🪤 Spring (sweep)'}


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _sg(side) -> float:
    return 1.0 if str(side).upper() == 'LONG' else -1.0


def _bar(b) -> Optional[tuple]:
    """(відкриття, сек), high, low, close з бару будь-якого формату бота."""
    if not isinstance(b, dict):
        return None
    t = b.get('t', b.get('time', b.get('open_time')))
    t = _f(t)
    if t is None:
        return None
    if t > 1e11:
        t /= 1000.0
    h = _f(b.get('h', b.get('high')))
    lo = _f(b.get('l', b.get('low')))
    c = _f(b.get('p', b.get('close', b.get('c'))))
    if h is None or lo is None or c is None:
        return None
    return t, h, lo, c


def risk_of(plan_risk_pct) -> float:
    r = _f(plan_risk_pct)
    if r is None or r <= 0:
        return DEF_RISK_PCT
    return max(RISK_MIN, min(RISK_MAX, r))


def banner_align(side: str, banner: Optional[Dict]) -> str:
    """🧭 Положення точки входу відносно банерів (07.12, аналітика). ЧИСТА.
    smc_with / smc_against — SMC Forecast має напрямок · rdy_with / rdy_against —
    SMC без напрямку, вирішує VSV-Готовність · none — орієнтира немає ·
    '' — банери не зчитувались (ворота вимкнені / старий запис)."""
    b = banner or {}
    if not b or (b.get('mode') or 'off') == 'off':
        return ''
    sd = str(side).upper()
    smc, rdy = b.get('smc'), b.get('rdy')
    if smc in ('LONG', 'SHORT'):
        return 'smc_with' if smc == sd else 'smc_against'
    if rdy in ('LONG', 'SHORT'):
        return 'rdy_with' if rdy == sd else 'rdy_against'
    return 'none'


BANNER_UA = {'smc_with': '✅ за SMC Forecast', 'smc_against': '⛔ проти SMC Forecast',
             'rdy_with': '✅ SMC ⚖ → за Готовністю', 'rdy_against': '⛔ SMC ⚖ → проти Готовності',
             'none': '⚖ обидва без напрямку'}


RDNS_SHADOW = 60.0       # ⚡ 29.12: тінь правила «READINESS ≥ 60 → ШІ не входить»
RDNS_WINDOW = (20.0, 40.0)   # ⚡ 29.12: тінь вікна «READINESS 20–40 → входимо»


def RDNS_ZONE(x):
    """Положення READINESS відносно вікна: below (< 20) · window · above (≥ 40). ЧИСТА."""
    v = _f(x)
    if v is None:
        return None
    lo, hi = RDNS_WINDOW
    return 'below' if v < lo else ('window' if v < hi else 'above')


def RDNS_BUCKET(x):
    """Кошик READINESS банера в момент точки входу (= banner_stats.rdns_bucket). ЧИСТА."""
    v = _f(x)
    if v is None:
        return None
    if v < 20:
        return 'lt20'
    if v < 40:
        return '20_40'
    if v < 50:
        return '40_50'
    if v < 60:
        return '50_60'
    return 'ge60'


def CHASE_BUCKET(m: float) -> str:
    """Кошик руху BTC за 4 год у бік угоди (%). ЧИСТА."""
    if m < -1:
        return 'against'
    if m <= 1:
        return 'flat'
    if m < 2:
        return 'with_1_2'
    return 'with_2'


DEC_STRONG = 70.0     # 🧠 29.12: «сильний» банер рішення, %


def dec_align(side, dec_side, dec_p) -> Optional[str]:
    """🧠 29.12 Банер рішення відносно угоди. ЧИСТА. 'with70' · 'with' · 'flat' ·
    'against' · 'against70'; немає даних → None."""
    if dec_side is None and dec_p is None:
        return None
    ds = str(dec_side or '').upper()
    if ds not in ('LONG', 'SHORT'):
        return 'flat'
    p = _f(dec_p) or 0.0
    w = ds == str(side).upper()
    if p >= DEC_STRONG:
        return 'with70' if w else 'against70'
    return 'with' if w else 'against'


def entry_new(S, side, scen, t, px, risk_pct=None, feat=None, conf=None,
              src='ai', dis=None, block='', banner=None, conflict=False) -> Optional[Dict]:
    """Тіньовий запис готової точки входу. ЧИСТА. `banner` / `conflict` — для
    аналітики воріт за банерами і конфлікту напрямків (07.12)."""
    p = _f(px)
    if not p or p <= 0 or str(side).upper() not in ('LONG', 'SHORT'):
        return None
    d = dis or {}
    v1 = d.get('vob15') or {}
    return {'k': f'{S}|{str(side).upper()}|{scen}|{int(t)}', 'S': S, 'side': str(side).upper(),
            'scen': scen or '', 'src': src, 't': int(t), 'px': p, 'risk': round(risk_of(risk_pct), 3),
            'feat': dict(feat or {}), 'conf': _f(conf), 'dis_tf': d.get('tf'),
            'dis_state': d.get('state'), 'vob15': v1.get('ok') if v1 else None,
            'block': (block or '')[:120], 'bn': banner_align(side, banner),
            'bn_smc': (banner or {}).get('smc'), 'bn_rdy': (banner or {}).get('rdy'),
            'conflict': bool(conflict),
            'mfe': 0.0, 'mae': 0.0, 'res': None, 'done': False}


def _walk(rec, bars, start, horizon, up_lim, dn_lim, price=None, now=None):
    """Пройти бари після `start` до `horizon`: (mfe%, mae%, перший дотик 'up'|'dn'|None,
    кінцевий рух %). Дотик в одній свічці обох меж → 'dn' (консервативно)."""
    sg, p0 = _sg(rec['side']), float(rec['px'])
    mfe, mae, first, last = float(rec.get('mfe') or 0), float(rec.get('mae') or 0), None, None
    for b in bars or []:
        x = _bar(b)
        if x is None:
            continue
        t, h, lo, c = x
        if t < start or t >= start + horizon:
            continue
        fav = (h - p0) / p0 * 100.0 if sg > 0 else (p0 - lo) / p0 * 100.0
        adv = (lo - p0) / p0 * 100.0 if sg > 0 else (p0 - h) / p0 * 100.0
        mfe, mae = max(mfe, fav), min(mae, adv)
        if first is None:
            if adv <= -dn_lim:
                first = 'dn'
            elif fav >= up_lim:
                first = 'up'
        last = sg * (c - p0) / p0 * 100.0
    if price is not None and _f(price):
        mv = sg * (float(price) - p0) / p0 * 100.0
        mfe, mae = max(mfe, mv), min(mae, mv)
        last = mv
        if first is None:
            if mv <= -dn_lim:
                first = 'dn'
            elif mv >= up_lim:
                first = 'up'
    return round(mfe, 3), round(mae, 3), first, last


def entry_update(rec: Dict, bars: List[Dict], now: float, price=None) -> bool:
    """Ведемо тіньовий вхід 1h-свічками ПІСЛЯ нього (+ поточна ціна). ЧИСТА.
    → True, якщо запис змінився. res: 'win' (+WIN_R раніше −1R) · 'loss' ·
    'flat' (горизонт минув без дотику, r_end = кінцевий рух / ризик)."""
    if rec.get('done'):
        return False
    risk = float(rec.get('risk') or DEF_RISK_PCT)
    start = float(rec['t'])
    mfe, mae, first, last = _walk(rec, bars, start, HORIZON_SEC, WIN_R * risk, risk, price, now)
    ch = (mfe, mae) != (rec.get('mfe'), rec.get('mae'))
    rec['mfe'], rec['mae'] = mfe, mae
    if last is not None:
        rec['last'] = round(last, 3)
    if first == 'up':
        rec.update(res='win', r=WIN_R, done=True, end_t=int(now))
        return True
    if first == 'dn':
        rec.update(res='loss', r=-1.0, done=True, end_t=int(now))
        return True
    if now - start >= HORIZON_SEC:
        r = round(max(-1.0, min(WIN_R, float(rec.get('last') or 0) / risk)), 3)
        rec.update(res='flat', r=r, done=True, end_t=int(now))
        return True
    return ch


def late_of(pnl, peak, risk_pct) -> Optional[Dict]:
    """⏰ Чи вийшли ЗАПІЗНО (07.12): пік угоди ≥ LATE_PEAK_R ризику, а до виходу
    віддано ≥ LATE_GIVE_SHARE піку. → {peak_r, exit_r, gave_r, gave_pct} | None. ЧИСТА."""
    pn, pk = _f(pnl), _f(peak)
    rk = risk_of(risk_pct)
    if pn is None or pk is None or rk <= 0 or pk <= 0:
        return None
    pr, er = pk / rk, pn / rk
    if pr < LATE_PEAK_R or (pk - pn) < LATE_GIVE_SHARE * pk:
        return None
    return {'peak_r': round(pr, 2), 'exit_r': round(er, 2), 'gave_r': round(pr - er, 2),
            'gave_pct': round((pk - pn) / pk * 100, 1)}


def exit_new(S, side, verdict, px, t, risk_pct=None, reason='', pnl=None,
             peak=None, held=None) -> Optional[Dict]:
    """Тіньовий запис виходу угоди ШІ. ЧИСТА. `peak` — пік угоди %, `held` —
    перше відкладене свідчення за вихід (`pos['ai_exit_held']`) — ЧОМУ запізно."""
    p = _f(px)
    if not p or p <= 0 or str(side).upper() not in ('LONG', 'SHORT'):
        return None
    lt = late_of(pnl, peak, risk_pct)
    if lt is not None:
        h = held or {}
        lt['why'] = (f"свідчення за вихід було ще на {h.get('r')}R ({h.get('verdict_ua') or h.get('verdict')}), "
                     f"але вихід відклали: {h.get('why')}" if h.get('why') else
                     'свідчень за вихід до закриття не було — правила виходу не побачили розвороту')
        lt['held'] = {k: h.get(k) for k in ('t', 'r', 'verdict', 'why', 'n')} if h else None
    return {'k': f'{S}|{int(t)}', 'S': S, 'side': str(side).upper(), 'verdict': verdict or '',
            'reason': reason or '', 'px': p, 't': int(t), 'risk': round(risk_of(risk_pct), 3),
            'pnl': _f(pnl), 'peak': _f(peak), 'late': lt,
            'mfe': 0.0, 'mae': 0.0, 'res': None, 'done': False}


def ovob_new(S, side, seen_t, px, risk_pct=None, r=None, pnl=None, vob=None,
             opened_at=None) -> Optional[Dict]:
    """📦 Момент: у відкритій угоді ШІ зʼявився протилежний VOB 5m. ЧИСТА.
    Ведемо від ціни моменту: проти угоди ≥ OVOB_R·ризику раніше, ніж стільки ж
    у бік угоди → 'right' (блок мав рацію, вихід на ньому був би кращим);
    навпаки → 'false' (блок помилився); горизонт → 'flat'."""
    p = _f(px)
    if not p or p <= 0 or str(side).upper() not in ('LONG', 'SHORT') or not seen_t:
        return None
    v = vob or {}
    return {'k': f'{S}|{int(seen_t)}', 'S': S, 'side': str(side).upper(), 't': int(seen_t),
            'px': p, 'risk': round(risk_of(risk_pct), 3), 'r_at': _f(r), 'pnl_at': _f(pnl),
            'opened_at': int(_f(opened_at) or 0) or None,
            'zone': [_f(v.get('bottom')), _f(v.get('top'))], 'vol_pct': _f(v.get('vol_pct')),
            'acted': False, 'trade_pnl': None, 'exit_verdict': None,
            'mfe': 0.0, 'mae': 0.0, 'res': None, 'done': False}


def ovob_update(rec: Dict, bars: List[Dict], now: float, price=None) -> bool:
    """Тінь моменту протилежного VOB 5m. ЧИСТА."""
    if rec.get('done'):
        return False
    risk = float(rec.get('risk') or DEF_RISK_PCT)
    mfe, mae, first, last = _walk(rec, bars, float(rec['t']), OVOB_HORIZON_SEC,
                                  OVOB_R * risk, OVOB_R * risk, price, now)
    ch = (mfe, mae) != (rec.get('mfe'), rec.get('mae'))
    rec['mfe'], rec['mae'] = mfe, mae
    if first == 'dn':
        rec.update(res='right', done=True, end_t=int(now))
        return True
    if first == 'up':
        rec.update(res='false', done=True, end_t=int(now))
        return True
    if now - float(rec['t']) >= OVOB_HORIZON_SEC:
        rec.update(res='flat', done=True, end_t=int(now), last=last)
        return True
    return ch


def ovob_close(rows: List[Dict], S: str, opened_at, trade_pnl, verdict=None) -> int:
    """Угода закрилась → моменти цієї угоди отримують фінальний результат угоди
    (щоб порівняти «вийти на VOB» з тим, як вийшли насправді). ЧИСТА."""
    oa, n = _f(opened_at), 0
    for r in rows or []:
        if r.get('S') != S or r.get('trade_pnl') is not None:
            continue
        if oa and r.get('opened_at') and abs(float(r['opened_at']) - oa) > 2:
            continue
        r['trade_pnl'] = _f(trade_pnl)
        r['exit_verdict'] = verdict
        r['acted'] = verdict == 'opp_vob'
        n += 1
    return n


def ovob_stats(rows: List[Dict]) -> Dict:
    """📦 Що показали моменти протилежного VOB 5m. ЧИСТА.
    right% — блок мав рацію · gain — сер. (PnL у момент VOB − фінальний PnL угоди),
    тобто скільки % дав би вихід саме на VOB (плюс = краще за фактичний вихід)."""
    rs = list(rows or [])
    done = [r for r in rs if r.get('done') and r.get('res')]
    n = len(done)
    rt = sum(1 for r in done if r['res'] == 'right')
    fl = sum(1 for r in done if r['res'] == 'false')
    cmp_ = [(float(r['pnl_at']) - float(r['trade_pnl'])) for r in rs
            if r.get('pnl_at') is not None and r.get('trade_pnl') is not None]
    prof = [r for r in done if (r.get('r_at') or 0) >= 0.3]
    return {'n': len(rs), 'done': n, 'right': rt, 'false': fl, 'flat': n - rt - fl,
            'right_pct': round(100.0 * rt / n, 1) if n else None,
            'right_pct_profit': (round(100.0 * sum(1 for r in prof if r['res'] == 'right') / len(prof), 1)
                                 if prof else None), 'n_profit': len(prof),
            'acted': sum(1 for r in rs if r.get('acted')),
            'cmp_n': len(cmp_), 'gain': round(sum(cmp_) / len(cmp_), 3) if cmp_ else None}


# ── 🛑 ТІНЬ СТОПІВ І УТРИМАННЯ В МІНУСІ (07.12) ──
# Кожна закрита угода ШІ → запис: (1) які стопи її зачепили б (використаний
# структурний, VOB 15m-зона, OB 1H, фіксовані 1% / 2%) і що це дало б проти
# фактичного результату; (2) угоду закрив стоп → 4 год після: ціна повернулась
# +1R у бік угоди раніше, ніж пішла ще −1R → «зарано», навпаки → «врятував»;
# (3) мʼякий вихід, відкладений, поки угода в мінусі → фінал проти моменту.
SLS_HORIZON_SEC = 4 * 3600
SLS_MAX = 600
SLS_FIXED = (1.0, 2.0)
SLS_STOP_REASONS = ('manual_sl', 'stop_loss')


def sls_new(closed: Dict) -> Optional[Dict]:
    """Закрита угода ШІ → тіньовий запис стопів. ЧИСТА."""
    c = closed or {}
    S, sd = str(c.get('symbol') or '').upper(), str(c.get('side') or '').upper()
    px, t = _f(c.get('exit_price')), _f(c.get('closed_at'))
    if not S or sd not in ('LONG', 'SHORT') or not px or not t:
        return None
    plan = c.get('ai_plan') or {}
    st = plan.get('struct') or {}
    pnl, mae = _f(c.get('pnl_pct')), _f(c.get('mae_pnl_pct'))
    reason = str(c.get('reason') or '')
    verdict = (c.get('ai_exit') or {}).get('verdict')
    stopped = reason in SLS_STOP_REASONS or (reason == 'ai_exit' and verdict == 'invalid')
    used = _f(plan.get('risk_pct'))
    cands = {}
    if used:
        cands['used'] = used
    for nm in ('vob15', 'ob'):
        v = _f(st.get(nm + '_pct'))
        if v:
            cands[nm] = v
    for v in SLS_FIXED:
        cands[f'pct{v:g}'] = v
    stops = {}
    for nm, pct in cands.items():
        if mae is None or pnl is None:
            hit = None
        elif stopped and used and pct > used + 1e-9:
            hit = None                      # угоду вибило раніше — далі невідомо
        else:
            hit = mae <= -pct + 1e-9
        alt = (-pct if hit else pnl) if hit is not None else None
        stops[nm] = {'pct': round(pct, 3), 'hit': hit,
                     'gain': round(alt - pnl, 3) if alt is not None and pnl is not None else None}
    held = c.get('ai_loss_held') or {}
    hp = _f(held.get('pnl'))
    return {'k': f"{S}|{int(_f(c.get('opened_at')) or 0)}", 'S': S, 'side': sd, 't': int(t), 'px': px,
            'risk': round(used or DEF_RISK_PCT, 3), 'pnl': pnl, 'mae': mae,
            'peak': _f(c.get('peak_pnl_pct')), 'reason': reason, 'verdict': verdict,
            'stopped': stopped, 'stop_src': st.get('src'), 'stop_label': plan.get('stop_label'),
            'stops': stops,
            'held': ({'verdict': held.get('verdict'), 'pnl': hp, 'n': held.get('n'),
                      'gain': round(pnl - hp, 3) if pnl is not None and hp is not None else None}
                     if held else None),
            'mfe_after': 0.0, 'mae_after': 0.0, 'res': None, 'done': not stopped}


def sls_update(rec: Dict, bars: List[Dict], now: float, price=None) -> bool:
    """Угоду закрив стоп: що ціна зробила за 4 год після. ЧИСТА."""
    if rec.get('done'):
        return False
    risk = float(rec.get('risk') or DEF_RISK_PCT)
    tmp = {'side': rec['side'], 'px': rec['px'], 'mfe': rec.get('mfe_after'), 'mae': rec.get('mae_after')}
    mfe, mae, first, last = _walk(tmp, bars, float(rec['t']), SLS_HORIZON_SEC, risk, risk, price, now)
    ch = (mfe, mae) != (rec.get('mfe_after'), rec.get('mae_after'))
    rec['mfe_after'], rec['mae_after'] = mfe, mae
    if first == 'up':
        rec.update(res='early', done=True, end_t=int(now))
        return True
    if first == 'dn':
        rec.update(res='saved', done=True, end_t=int(now))
        return True
    if now - float(rec['t']) >= SLS_HORIZON_SEC:
        rec.update(res='flat', done=True, end_t=int(now), last=last)
        return True
    return ch


def sls_stats(rows: List[Dict]) -> Dict:
    """🛑 Підсумок тіні стопів. ЧИСТА.
    stops[nm]: n · hit (зачепив би) · cut_win (зачепив би угоду, що закрилась у
    плюсі) · gain (сума: «стоп − факт», плюс = стоп кращий) ·
    stopped: n · early · saved · flat · held: n · gain (фінал − момент утримання)."""
    rs = list(rows or [])
    stops = {}
    for r in rs:
        for nm, x in (r.get('stops') or {}).items():
            a = stops.setdefault(nm, {'n': 0, 'hit': 0, 'cut_win': 0, 'gain': 0.0, 'pct': []})
            if x.get('hit') is None:
                continue
            a['n'] += 1
            a['pct'].append(float(x.get('pct') or 0))
            if x['hit']:
                a['hit'] += 1
                if (r.get('pnl') or 0) > 0:
                    a['cut_win'] += 1
            a['gain'] += float(x.get('gain') or 0)
    for a in stops.values():
        a['avg_pct'] = round(sum(a['pct']) / len(a['pct']), 2) if a['pct'] else None
        a['gain'] = round(a['gain'], 2)
        a['hit_pct'] = round(100.0 * a['hit'] / a['n'], 1) if a['n'] else None
        del a['pct']
    st = [r for r in rs if r.get('stopped')]
    dn = [r for r in st if r.get('done') and r.get('res')]
    ea = sum(1 for r in dn if r['res'] == 'early')
    sv = sum(1 for r in dn if r['res'] == 'saved')
    hl = [r for r in rs if (r.get('held') or {}).get('gain') is not None]
    return {'n': len(rs), 'stops': stops,
            'stopped': {'n': len(st), 'done': len(dn), 'early': ea, 'saved': sv,
                        'flat': len(dn) - ea - sv,
                        'early_pct': round(100.0 * ea / len(dn), 1) if dn else None},
            'held': {'n': len(hl),
                     'better': sum(1 for r in hl if r['held']['gain'] > 0),
                     'gain': round(sum(r['held']['gain'] for r in hl), 2) if hl else None,
                     'avg': round(sum(r['held']['gain'] for r in hl) / len(hl), 3) if hl else None}}


def exit_update(rec: Dict, bars: List[Dict], now: float, price=None) -> bool:
    """Чи вийшли вчасно: після виходу ціна пройшла ще +1R у бік угоди раніше
    за ½R проти → 'early' (зарано); інакше 'late' (до виходу віддано ≥ ½ піку
    ≥ 1R — `late_of`) або 'right'. ЧИСТА."""
    if rec.get('done'):
        return False
    risk = float(rec.get('risk') or DEF_RISK_PCT)
    mfe, mae, first, last = _walk(rec, bars, float(rec['t']), EXIT_HORIZON_SEC,
                                  EXIT_LATE_R * risk, EXIT_BACK_R * risk, price, now)
    ch = (mfe, mae) != (rec.get('mfe'), rec.get('mae'))
    rec['mfe'], rec['mae'] = mfe, mae
    if first == 'up':
        rec.update(res='early', done=True, end_t=int(now))
        return True
    if first == 'dn' or now - float(rec['t']) >= EXIT_HORIZON_SEC:
        rec.update(res='late' if rec.get('late') else 'right', done=True, end_t=int(now))
        return True
    return ch


def shrunk(mean: float, n: int) -> float:
    return mean * n / (n + SHRINK)


def scen_factor(rs: List[float]) -> float:
    """Множник впевненості з очікуваного R сценарію. ЧИСТА."""
    n = len(rs)
    if n < MIN_N:
        return 1.0
    m = sum(rs) / n
    return round(max(FACT_LO, min(FACT_HI, 1.0 + 0.4 * shrunk(m, n))), 3)


def learn(entries: List[Dict], exits: List[Dict], dis_stats: Optional[Dict] = None,
          ovob: Optional[List[Dict]] = None) -> Dict:
    """🎓 Усе, чого мозок навчився з тіньових результатів. ЧИСТА.
    → {'scen': {E2|LONG: {n, win, loss, flat, wr, exp_r, factor}}, 'conf': [...],
       'exit': {verdict: {n, early, late, right, trust, ok, late_why}}, 'dis': {'best', 'by'},
       'entries': {n, done, open}, 'exits': {n, done}}."""
    done = [r for r in entries or [] if r.get('done') and r.get('res')]
    scen: Dict[str, Dict] = {}
    grp: Dict[str, List[Dict]] = {}
    for r in done:
        grp.setdefault(f"{r.get('scen') or '?'}|{r.get('side')}", []).append(r)
    for k, rs in sorted(grp.items()):
        rr = [float(r.get('r') or 0) for r in rs]
        n = len(rs)
        w = sum(1 for r in rs if r['res'] == 'win')
        lo = sum(1 for r in rs if r['res'] == 'loss')
        scen[k] = {'n': n, 'win': w, 'loss': lo, 'flat': n - w - lo,
                   'wr': round(100.0 * w / n, 1), 'exp_r': round(sum(rr) / n, 3),
                   'factor': scen_factor(rr)}
    conf = []
    for lo_b, hi_b in ((0, 40), (40, 55), (55, 70), (70, 101)):
        rs = [r for r in done if r.get('conf') is not None and lo_b <= float(r['conf']) < hi_b]
        if rs:
            conf.append({'lo': lo_b, 'hi': min(100, hi_b), 'n': len(rs),
                         'wr': round(100.0 * sum(1 for r in rs if r['res'] == 'win') / len(rs), 1),
                         'exp_r': round(sum(float(r.get('r') or 0) for r in rs) / len(rs), 3)})
    v1 = {}
    for key, cond in (('ok', True), ('no', False)):
        rs = [r for r in done if r.get('scen') == 'E2' and r.get('vob15') is cond]
        if rs:
            v1[key] = {'n': len(rs), 'wr': round(100.0 * sum(1 for r in rs if r['res'] == 'win') / len(rs), 1),
                       'exp_r': round(sum(float(r.get('r') or 0) for r in rs) / len(rs), 3)}
    def _grp(rs):
        return {'n': len(rs), 'win': sum(1 for r in rs if r['res'] == 'win'),
                'loss': sum(1 for r in rs if r['res'] == 'loss'),
                'wr': round(100.0 * sum(1 for r in rs if r['res'] == 'win') / len(rs), 1),
                'exp_r': round(sum(float(r.get('r') or 0) for r in rs) / len(rs), 3)}
    # 🧭 07.12: точки входу за положенням відносно банерів (усі, і заблоковані
    # воротами теж — так видно, чи ворота рятують, чи ріжуть хороші входи)
    bn = {}
    for a in BANNER_UA:
        rs = [r for r in done if r.get('bn') == a]
        if rs:
            bn[a] = _grp(rs)
    cf = {}
    for key, cond in (('yes', True), ('no', False)):
        rs = [r for r in done if bool(r.get('conflict')) is cond and 'conflict' in r]
        if rs:
            cf[key] = _grp(rs)
    # 📦 09.12: підтвердження входу VOB 5m — що дали точки, підтверджені блоком
    # у бік угоди, відкинуті блоком проти і ті, що згасли без блоку
    v5 = {}
    for a in ('ok', 'against', 'expired'):
        rs = [r for r in done if r.get('vob5') == a]
        if rs:
            v5[a] = _grp(rs)
    # 🏃 15.12: точки входу за рухом BTC за 4 год у бік угоди (анти-погоня)
    ch = {}
    for r in done:
        b = _f(r.get('btc4'))
        if b is None:
            continue
        m = b * _sg(r.get('side'))
        k = CHASE_BUCKET(m)
        ch.setdefault(k, []).append(r)
    ch = {k: _grp(v) for k, v in ch.items()}
    # 🧭 27.12: контекст до сигналу — тип сценарію × к-сть ознак «проти старшого руху»
    cx: Dict[str, Dict] = {}
    for r in done:
        n = r.get('ctx_n')
        if n is None:
            continue
        kind = 'brk' if str(r.get('scen') or '').upper() == 'E2' else 'rev'
        cx.setdefault(f'{kind}{int(n)}', []).append(r)
    cx = {k: _grp(v) for k, v in cx.items()}
    # 🧠 29.12: банер рішення в момент точки — сценарій × узгодженість із угодою
    dc: Dict[str, List] = {}
    for r in done:
        al = r.get('dec_al')
        if not al:
            continue
        dc.setdefault(f"{str(r.get('scen') or '?').upper()}|{al}", []).append(r)
        dc.setdefault(f'ALL|{al}', []).append(r)
    dc = {k: _grp(v) for k, v in dc.items()}
    # 🧠 29.12: вердикт супермозку в момент точки — чи він правий
    mv: Dict[str, List] = {}
    for r in done:
        v = r.get('mem_v')
        if v:
            mv.setdefault(f"{str(r.get('scen') or '?').upper()}|{v}", []).append(r)
            mv.setdefault(f'ALL|{v}', []).append(r)
    mv = {k: _grp(v) for k, v in mv.items()}
    # ⚡ 29.12: READINESS банера в момент точки + тінь правила «≥ 60 → не входимо»
    rd: Dict[str, List] = {}
    rg: Dict[str, List] = {}
    for r in done:
        k = RDNS_BUCKET(r.get('rdns'))
        if k is None:
            continue
        rd.setdefault(k, []).append(r)
        rg.setdefault('block' if float(r['rdns']) >= RDNS_SHADOW else 'pass', []).append(r)
        rg.setdefault(RDNS_ZONE(r['rdns']), []).append(r)
    rd = {k: _grp(v) for k, v in rd.items()}
    rg = {k: _grp(v) for k, v in rg.items()}
    ex: Dict[str, Dict] = {}
    xd = [r for r in exits or [] if r.get('done') and r.get('res')]
    for v in sorted({r.get('verdict') or '?' for r in xd}):
        rs = [r for r in xd if (r.get('verdict') or '?') == v]
        n = len(rs)
        e = sum(1 for r in rs if r['res'] == 'early')
        lt = sum(1 for r in rs if r['res'] == 'late')
        # частка «не зарано», усушена до ½ на малій вибірці (запізнілий вихід —
        # не причина ЧЕКАТИ довше, тож у довіру він іде як «не зарано»)
        trust = round((n - e + 0.5 * SHRINK * 0.5) / (n + SHRINK * 0.5), 3)
        ok = not (v in ADJUSTABLE and n >= MIN_N and trust < TRUST_MIN)
        whys: Dict[str, int] = {}
        for r in rs:
            if r['res'] == 'late':
                hv = (((r.get('late') or {}).get('held') or {}).get('verdict')) or 'none'
                whys[hv] = whys.get(hv, 0) + 1
        ex[v] = {'n': n, 'early': e, 'late': lt, 'right': n - e - lt, 'trust': trust, 'ok': ok,
                 'late_why': whys}
    best, by = None, {}
    for tf, st in (dis_stats or {}).items():
        dn = int((st or {}).get('done') or 0)
        al = _f((st or {}).get('avg_last'))
        by[tf] = {'done': dn, 'avg_last': al}
    cands = [(v['avg_last'], tf) for tf, v in by.items()
             if tf in ('1h', '15m', '5m', 'v15', 'vobf') and v['done'] >= DIS_MIN_DONE and v['avg_last'] is not None]
    if cands:
        best = max(cands)[1]
    return {'scen': scen, 'conf': conf, 'vob15': v1, 'exit': ex, 'dis': {'best': best, 'by': by},
            'banner': bn, 'banner_ua': BANNER_UA, 'conflict': cf, 'vob5': v5, 'chase': ch, 'ctx': cx, 'dec': dc, 'mem': mv,
            'rdns': rd, 'rdns_gate': rg, 'rdns_shadow': RDNS_SHADOW,
            'rdns_window': list(RDNS_WINDOW),
            'ovob': ovob_stats(ovob),
            'entries': {'n': len(entries or []), 'done': len(done),
                        'open': len([r for r in entries or [] if not r.get('done')])},
            'exits': {'n': len(exits or []), 'done': len(xd)}}


def conf_adjust(conf, scen: str, side: str, learned: Optional[Dict]) -> tuple:
    """Впевненість мозку × множник сценарію → (нова, множник). ЧИСТА."""
    c = _f(conf)
    k = f'{scen}|{str(side).upper()}'
    fac = float((((learned or {}).get('scen') or {}).get(k) or {}).get('factor') or 1.0)
    if c is None or fac == 1.0:
        return conf, 1.0
    return round(max(0.0, min(100.0, c * fac)), 1), fac


def exit_allowed(verdict: str, learned: Optional[Dict]) -> tuple:
    """Чи може ця причина виходу закрити угоду САМА. Захисні — завжди. ЧИСТА.
    → (ok, пояснення)."""
    if verdict in PROTECTIVE or verdict not in ADJUSTABLE:
        return True, ''
    st = ((learned or {}).get('exit') or {}).get(verdict) or {}
    if st and not st.get('ok', True):
        return False, (f"🎓 досвід: вихід «{verdict}» у {st['early']} з {st['n']} випадків був "
                       f"зарано (вчасно {round(st['trust'] * 100)}%) — чекаємо ще одного свідчення")
    return True, ''


def virtual_etalons(entries: List[Dict]) -> tuple:
    """✅ / ❌ тіньові входи → віртуальний досвід мозку еталонів. ЧИСТА."""
    good, anti = [], []
    for r in entries or []:
        if not r.get('done') or not r.get('feat') or len(r['feat']) < 4:
            continue
        base = {'sym': r.get('S'), 'side': r.get('side'), 't': r.get('t'), 'feat': r['feat'],
                'scen': r.get('scen'), 'virtual': True,
                'peak_r': round(float(r.get('mfe') or 0) / float(r.get('risk') or DEF_RISK_PCT), 2)}
        if r.get('res') == 'win':
            good.append(dict(base, r=WIN_R))
        elif r.get('res') == 'loss':
            anti.append(dict(base, r=-1.0))
    return good, anti


def keep_tail(rows: List[Dict], cap: int) -> List[Dict]:
    """Стеля журналу: спершу геть найстаріші ЗАВЕРШЕНІ, відкриті лишаються. ЧИСТА."""
    rows = list(rows or [])
    if len(rows) <= cap:
        return rows
    extra = len(rows) - cap
    out = []
    for r in rows:
        if extra > 0 and r.get('done'):
            extra -= 1
            continue
        out.append(r)
    return out[-cap:]
