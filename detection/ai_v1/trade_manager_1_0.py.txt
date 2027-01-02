"""
Trade Manager v1.0 — Real-money position management for SMC signals.

Responsibilities:
  - Listen for signals from SMC scanner (LONG/SHORT)
  - Open positions on Bybit when conditions allow
  - Monitor open positions every 10s
  - Close/partial-close based on configurable exit rules
  - Send Telegram notifications on every action
  - Persist positions and recent trades in DB

Position sizing (3 modes):
  - 'fixed_usd'    : qty = $usd_amount / entry_price          (default $100)
  - 'fixed_pct'    : qty = (balance * pct/100) / entry_price
  - 'risk_based'   : qty such that loss at SL = balance * 1%

Exit rules (all toggleable, evaluated per priority):
  1. Stop Loss          (fixed % or absolute)
  2. Take Profit        (fixed % or absolute)
  3. Reverse SMC signal (CHoCH only, A1)
  4. HTF trend flip     (when HTF filter active)
  5. Time stop          (close if open longer than X hours)
  6. Trailing Stop      (track high water, trail by Y%)
  7. Break-Even Move    (move SL to entry after +X%)
  8. BOS-N partial close (close X% at 2nd/3rd/4th BOS, then trailing)

This module is STATEFUL and SAFETY-CRITICAL. Default toggle = OFF.
"""

import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
# 🏷️ Канонічні мітки «Сигнал → Двигун» (єдине джерело — detection/signal_labels).
from detection.signal_labels import pretty_opened_by as _pretty_ob, signal_code_of as _ob_code

_XSH_CACHE: Dict = {}      # 🧪 модуль тіні виходів (завантажується без пакета)


def VARIANTS_TP1(xs, k: str) -> float:
    return float(xs.VARIANTS[k]['tp1'])


# ======== DB keys ========
DB_KEY_TM_SETTINGS = 'tm_settings'
DB_KEY_TM_POSITIONS = 'tm_positions'
DB_KEY_TM_CLOSED = 'tm_closed_trades'
DB_KEY_TM_SHADOW = 'tm_shadow_positions'   # paper-trading positions
DB_KEY_TM_SHADOW_CLOSED = 'tm_shadow_closed'

MONITOR_INTERVAL_SECS = 10
CLOSED_TRADES_LIMIT = 2_000   # IN-MEMORY / UI rolling cap only. EVERY closed
                            # trade is still kept FOREVER in the permanent DB
                            # archive (TradeArchive, archive_trades=True) — «всі
                            # зберігаємо». This cap just stops the in-RAM blob
                            # (each trade carries its chronology) from growing
                            # unbounded and OOM-killing the 512MB Render instance.
                            # Raise only with more RAM; full history lives in DB.
# 🚪 Розрахунок «Готовність виходу» (grade_exit) для КОЛОНКИ в таблицях
# відкритих угод. Він ВАЖКИЙ: повний SMC-грейд на КОЖНУ позицію на КОЖЕН тік
# монітора (деф. 4с). Колонку прибрано з UI на прохання користувача — отже й
# рахувати її не треба. Алгоритм НЕ видалено (`_ff_exit_grade`/`get_exit_grade`
# лишились): щоб повернути колонку — постав True і поверни <th>/<td> у шаблоні.
POSITIONS_EXIT_GRADE = False

STATE_CLOSED_LIMIT = 50      # /api/tm/state (щосекундний полінг) віддає ЛИШЕ
                            # стільки останніх закритих у ЖИВІЙ стрічці — щоб не
                            # серіалізувати тисячі рядків щополінгу (це гальмувало
                            # сторінку). ВСЯ історія — через «📚 За весь час (БД)».
INITIAL_DELAY_SECS = 20      # wait at startup before first tick
TRADE_LOG_MAX = 5000         # max per-trade time-series samples kept (safety cap)


def _lite_trade(d: Dict) -> Dict:
    """Copy a position/closed-trade dict WITHOUT the heavy per-trade history
    time-series (kept out of the /api/tm/state payload). Exposes only
    `hist_len` so the UI knows a chart is available; the full series is
    fetched on demand via /api/tm/trade-history."""
    h = d.get('history') or []
    out = {k: v for k, v in d.items()
           if k not in ('history', '_last_log_at', 'research', 'research_summary',
                        'professional_entry', 'xsh', 'xex')}
    out['hist_len'] = len(h)
    return out

# Reconcile interval is now user-tunable via DEFAULT_SETTINGS["reconcile_interval_secs"].
# At each monitor tick we read the setting and compute N_TICKS dynamically,
# so users can change it without restart. Min 5s (rounded to 10s), Max 300s.

# ⚡ Свіжість ціни для виходів (вимога 25.10, кейс XMRUSDT). Кеш сканера —
# закриття останнього бару на момент ОСТАННЬОГО скану монети; старший за цей
# поріг уже не «поточна ціна», і монітор питає біржу напряму.
SCANNER_PRICE_FRESH_SEC = 30.0
REST_PRICE_TTL_SEC = 3.0      # прямий запит ціни — не частіше, ніж раз на 3с


def level_hit(side, kind, level, lo, hi):
    """Чи торкнулась ціна рівня за діапазон [lo..hi] з моменту попереднього
    такту монітора — тобто разом із ҐНОТАМИ, а не лише в точці.

    kind 'tp' — рівень У БІК угоди (LONG: hi ≥ рівня · SHORT: lo ≤ рівня);
    kind 'sl' — ПРОТИ угоди (LONG: lo ≤ рівня · SHORT: hi ≥ рівня).
    Порожній / нульовий рівень не спрацьовує ніколи."""
    try:
        level = float(level)
    except (TypeError, ValueError):
        return False
    if level <= 0 or lo is None or hi is None:
        return False
    fav = (side == 'LONG') == (kind == 'tp')
    return (hi >= level) if fav else (lo <= level)


def paper_fill(side, kind, level, current):
    """Ціна виконання PAPER-закриття, коли рівень спрацював.

    Поточна ціна вже ЗА рівнем (ринок пройшов рівень) → виконуємось за
    поточною: для SL це гірше за рівень, і саме так виконалась би біржа.
    Рівень торкнули лише ґнотом, а ціна повернулась → виконання НА рівні, як
    у стоп/ліміт-ордера. Так paper не прикрашає SL і не губить TP."""
    try:
        level = float(level)
    except (TypeError, ValueError):
        return current
    if level <= 0 or not current:
        return current
    return current if level_hit(side, kind, level, current, current) else level


# 13.12: буфер беззбитку угоди 🔱 QM після TP-1: раунд-трип taker 2×0.055% +
# запас на проковзування ринкового виходу — щоб стоп у БЗ не дав мінус.
QM_BE_BUF_PCT = 0.2


def breakeven_with_fees(side, entry, buf_pct):
    """⚖️ Рівень БЕЗЗБИТКУ з запасом на біржові комісії.

    Стоп РІВНО на вході — це ще не беззбиток: раунд-трип комісії (на Bybit
    перпи ≈0.06% відкриття + 0.06% закриття) зробили б із нього маленький
    мінус. Тому рівень зсувається за вхід на `buf_pct`% У БІК ПРИБУТКУ:
    LONG → трохи вище входу, SHORT → трохи нижче.

    Повертає None, коли рахувати нема з чого (не вигадуємо рівень).
    """
    try:
        e, b = float(entry or 0.0), max(0.0, float(buf_pct or 0.0))
    except (TypeError, ValueError):
        return None
    if e <= 0 or side not in ('LONG', 'SHORT'):
        return None
    return e * (1.0 + b / 100.0) if side == 'LONG' else e * (1.0 - b / 100.0)


def _trade_usd(c) -> float:
    """$-результат закритої угоди: real — `pnl_usd` (closedPnl біржі або
    розрахунок бота); 🧪 paper — нетто з комісіями `paper_result.net_usd`."""
    v = c.get('pnl_usd')
    if v is None:
        v = (c.get('paper_result') or {}).get('net_usd')
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def _has_usd(c) -> bool:
    """Чи є в угоди $-результат (real `pnl_usd` / paper `net_usd`)."""
    if c.get('pnl_usd') is not None:
        return True
    return (c.get('paper_result') or {}).get('net_usd') is not None


def _trade_fees(c) -> float:
    """Комісії угоди: факт біржі (real) або оцінка paper (`paper_result`)."""
    ex = c.get('exchange') or {}
    v = ex.get('fees_usd') if ex else (c.get('paper_result') or {}).get('fees_usd')
    if v is None and not ex and c.get('partial'):
        v = c.get('fees_usd')                      # ✂️ частина реальної угоди (оцінка)
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def real_part_row(side, entry, qty, px, pct, fee_pct=None, reason='', t=None) -> Optional[Dict]:
    """✂️ 14.12 ЧИСТА: часткове закриття РЕАЛЬНОЇ угоди (TP-1 50%…) — реалізований
    результат частини: брутто = к-сть × (вихід − вхід), комісія виходу — оцінка
    taker (факт біржі потім замінює підсумок угоди closedPnl)."""
    try:
        e, x, q = float(entry), float(px), float(qty)
    except (TypeError, ValueError):
        return None
    if e <= 0 or x <= 0 or q <= 0:
        return None
    dm = 1.0 if side == 'LONG' else -1.0
    g = q * (x - e) * dm
    f = q * x * fee_pct_sane(FEE_PCT_BYBIT if fee_pct is None else fee_pct) / 100.0
    return {'t': float(t or time.time()), 'px': x, 'pct': round(float(pct or 0), 2),
            'coins': round(q, 10), 'gross_usd': round(g, 4), 'fee_usd': round(f, 4),
            'net_usd': round(g - f, 4), 'move_pct': round((x - e) / e * 100 * dm, 4),
            'reason': reason}


def merge_real_parts(closed: Dict, parts) -> Dict:
    """✂️ 14.12 ЧИСТА: фінальний запис реальної угоди з частковими виходами —
    $ і рух % УСІЄЇ угоди (частини + залишок), як closedPnl біржі. Рух залишку —
    у `exit_pnl_pct`. Без частин — запис без змін."""
    parts = [p for p in (parts or []) if isinstance(p, dict)]
    if not parts:
        return closed
    try:
        e = float(closed.get('entry_price') or 0)
        qty = float(closed.get('qty') or 0)
        rem = float(closed.get('remaining_qty_at_close') or 0)
        x = float(closed.get('exit_price') or 0)
    except (TypeError, ValueError):
        return closed
    dm = 1.0 if closed.get('side') == 'LONG' else -1.0
    pg = sum(float(p.get('gross_usd') or 0) for p in parts)
    rem_g = rem * (x - e) * dm
    out = dict(closed)
    out['real_parts'] = parts
    out['exit_pnl_pct'] = closed.get('pnl_pct')
    out['pnl_usd'] = round(pg + rem_g, 2)
    if e > 0 and qty > 0:
        out['pnl_pct'] = round((pg + rem_g) / (e * qty) * 100, 4)
    out['parts_n'] = len(parts)
    return out


_CR_MOD = None


def _close_reasons():
    """28.12: довідник причин закриття (сусідній файл; без пакетного імпорту)."""
    global _CR_MOD
    if _CR_MOD is None:
        try:
            from detection import close_reasons as m
        except Exception:
            import importlib.util as _u, os as _o
            sp = _u.spec_from_file_location('detection.close_reasons',
                                            _o.path.join(_o.path.dirname(__file__), 'close_reasons.py'))
            m = _u.module_from_spec(sp)
            sp.loader.exec_module(m)
        _CR_MOD = m
    return _CR_MOD


def sl_kind_of(pos: Dict) -> Optional[str]:
    """ЧИСТА (15.12): хто тримав Manual SL на момент закриття — щоб причина
    «Manual SL» не брехала: 'be' беззбиток (після TP-1) · 'trail' трейл
    (автопілот / QM-трейл) · 'auto' стоп виставив бот · 'user' — людина."""
    if not isinstance(pos, dict):
        return None
    by = str(pos.get('manual_sl_by') or '').lower()
    if pos.get('sl_breakeven') or 'беззбит' in by:
        return 'be'
    if 'трейл' in by or 'trail' in by or 'автопілот · структура' in by:
        return 'trail'
    src = pos.get('manual_sl_src')
    if src == 'auto':
        return 'auto'
    if src == 'user':
        return 'user'
    return None


def part_rows_of(positions: Dict, shadow: bool) -> List[Dict]:
    """✂️ 14.12 ЧИСТА: часткові виходи ще ВІДКРИТИХ угод — окремі рядки закритих
    угод (позначка ✂️, `partial: True`). Коли угода закриється повністю, частини
    входять у її фінальний запис, і ці рядки зникають — без подвійного рахунку."""
    out = []
    for sym, pos in (positions or {}).items():
        if not isinstance(pos, dict):
            continue
        parts = pos.get('paper_parts') if shadow else pos.get('real_parts')
        for i, p in enumerate(parts or []):
            if not isinstance(p, dict):
                continue
            try:
                e = float(pos.get('entry_price') or 0)
                x = float(p.get('px') or 0)
            except (TypeError, ValueError):
                continue
            mv = p.get('move_pct')
            if mv is None and e > 0 and x > 0:
                mv = (x - e) / e * 100 * (1.0 if pos.get('side') == 'LONG' else -1.0)
            row = {'symbol': sym, 'side': pos.get('side'), 'entry_price': e, 'exit_price': x,
                   'opened_at': pos.get('opened_at'), 'closed_at': float(p.get('t') or 0),
                   'pnl_pct': round(float(mv or 0), 4), 'reason': p.get('reason') or 'partial',
                   'opened_by': pos.get('opened_by', ''), 'partial': True, 'part_open': True,
                   'part_no': i + 1, 'part_pct': p.get('pct'), 'part': p,
                   'remaining_pct': round(float(pos.get('remaining_qty', 1.0) or 0) * 100, 1) if shadow else None}
            if shadow:
                row['paper_result'] = {'net_usd': p.get('net_usd'), 'fees_usd': p.get('fee_usd'),
                                       'gross_usd': p.get('gross_usd')}
            else:
                row['pnl_usd'] = round(float(p.get('net_usd') or 0), 2)
                row['fees_usd'] = p.get('fee_usd')
            out.append(row)
    out.sort(key=lambda r: r['closed_at'])
    return out


def _cs_base(trades) -> Dict:
    """ЧИСТА: підсумок закритих угод — ЄДИНЕ джерело для панелі статистики
    (весь час і будь-який період рахуються ОДНІЄЮ функцією). pnl_usd — для
    звірених із Bybit угод це closedPnl біржі (нетто з комісіями й фандингом)."""
    trades = list(trades or [])
    n = len(trades)
    pnls = [_trade_usd(c) for c in trades]
    pcts = [float(c.get('pnl_pct') or 0) for c in trades]
    # W / L — з ТОГО САМОГО числа, що й $-підсумок і Profit Factor (нетто з
    # комісіями); немає $ → рух ціни. Інакше угода «+0.02% руху, −$0.05 після
    # комісії» рахувалась у W, а 0% — ні в W, ні в L (44 ≠ 29 + 14).
    res = [(_trade_usd(c) if _has_usd(c) else p) for c, p in zip(trades, pcts)]
    wins = sum(1 for v in res if v > 0)
    losses = sum(1 for v in res if v < 0)
    win_usd = [v for v in pnls if v > 0]
    loss_usd = [v for v in pnls if v < 0]
    gp, gl = sum(win_usd), sum(loss_usd)
    fees = sum(_trade_fees(c) for c in trades)
    # 💸 10.12: фандинг paper-угод (real — уже всередині closedPnl біржі)
    funding = sum(float((c.get('paper_result') or {}).get('funding_usd') or 0) for c in trades)
    return {
        'total_funding_usd': round(funding, 4),
        'total_closed': n,
        'wins': wins,
        'losses': losses,
        'breakeven': n - wins - losses,
        'win_rate': round(wins / n * 100, 1) if n else 0,
        'total_pnl_usd': round(sum(pnls), 2),
        'gross_profit_usd': round(gp, 2),
        'gross_loss_usd': round(gl, 2),
        'profit_factor': (round(gp / abs(gl), 2) if gl < 0 else None),
        'avg_win_usd': round(gp / len(win_usd), 2) if win_usd else 0,
        'avg_loss_usd': round(gl / len(loss_usd), 2) if loss_usd else 0,
        'best_usd': round(max(pnls), 2) if pnls else 0,
        'worst_usd': round(min(pnls), 2) if pnls else 0,
        'avg_pnl_pct': round(sum(pcts) / n, 2) if n else 0,
        'not_exchange': sum(1 for c in trades if c.get('pnl_source') != 'exchange'),
        'total_fees_usd': round(fees, 4),
    }


def closed_stats(trades, partials=None) -> Dict:
    """ЧИСТА: підсумок закритих угод. ✂️ 14.12 `partials` — часткові виходи ще
    відкритих угод (TP-1 50%): реалізований $ і комісії входять у P&L, але угодою
    (N / W / L) вони не рахуються — угода ще не закрита."""
    st = _cs_base(trades)
    parts = [p for p in (partials or []) if isinstance(p, dict)]
    usd = [_trade_usd(p) for p in parts]
    fees = sum(_trade_fees(p) for p in parts)
    st['partial_n'] = len(parts)
    st['partial_usd'] = round(sum(usd), 2)
    if parts:
        st['total_pnl_usd'] = round(st['total_pnl_usd'] + sum(usd), 2)
        st['gross_profit_usd'] = round(st['gross_profit_usd'] + sum(v for v in usd if v > 0), 2)
        st['gross_loss_usd'] = round(st['gross_loss_usd'] + sum(v for v in usd if v < 0), 2)
        gp, gl = st['gross_profit_usd'], st['gross_loss_usd']
        st['profit_factor'] = round(gp / abs(gl), 2) if gl < 0 else None
        st['total_fees_usd'] = round(st['total_fees_usd'] + fees, 4)
    return st


def exchange_period_stats(records, bot_trades, skew_sec=60, tail_sec=180) -> Dict:
    """🏦 ЧИСТА: панель «P&L · закриті угоди» з ФАКТУ БІРЖІ (вимога 29.11).

    `records` — записи Bybit closed-pnl за період (усі монети); `bot_trades` —
    закриті РЕАЛЬНІ угоди бота (для групування). Bybit пише запис на КОЖНЕ
    закриття (TP-1 і фінальне закриття — два записи однієї угоди), тож записи
    групуються в угоди за ТИМ САМИМ правилом, що `exchange_close_summary`
    (монета · бік ордера закриття · час від відкриття до закриття + хвіст).
    Запис, що не належить жодній угоді бота (закрито вручну на біржі / угода
    поза ботом), — окрема угода (`outside`). Числа — сума closedPnl біржі
    (нетто з комісіями й фандингом); бот рахує лише похідні (W/L, PF, %)."""
    recs = [r for r in (records or []) if isinstance(r, dict)]

    def _ts(r):
        return int(r.get('updated_time') or r.get('created_time') or 0) / 1000.0

    used = set()
    groups = []
    matched_bot = 0
    for c in sorted(bot_trades or [], key=lambda x: float(x.get('closed_at') or 0)):
        side = c.get('side')
        if side not in ('LONG', 'SHORT'):
            continue
        sym = str(c.get('symbol') or '').upper()
        want = 'Sell' if side == 'LONG' else 'Buy'
        try:
            o = float(c.get('opened_at') or 0)
            cl = float(c.get('closed_at') or 0)
        except (TypeError, ValueError):
            continue
        lo = (o - skew_sec) if o > 0 else (cl - 86400)
        hi = cl + tail_sec
        g = [i for i, r in enumerate(recs)
             if i not in used and str(r.get('symbol') or '').upper() == sym
             and r.get('side') == want and lo <= _ts(r) <= hi]
        if g:
            used.update(g)
            matched_bot += 1
            groups.append(([recs[i] for i in g], side, sym, False))
    for i, r in enumerate(recs):
        if i not in used:
            side = 'LONG' if r.get('side') == 'Sell' else 'SHORT'
            groups.append(([r], side, str(r.get('symbol') or '').upper(), True))

    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    nets, pcts, fees = [], [], 0.0
    for rs, side, _sym, _out in groups:
        nets.append(sum(_f(r.get('closed_pnl')) or 0.0 for r in rs))
        for r in rs:
            fees += (_f(r.get('open_fee')) or 0.0) + (_f(r.get('close_fee')) or 0.0)
        ev = sum(_f(r.get('cum_entry_value')) or 0.0 for r in rs)
        xv = sum(_f(r.get('cum_exit_value')) or 0.0 for r in rs)
        if ev > 0 and xv > 0:
            pcts.append((xv - ev) / ev * 100.0 * (1 if side == 'LONG' else -1))
    n = len(nets)
    wins = sum(1 for v in nets if v > 0)
    losses = sum(1 for v in nets if v < 0)
    win_v = [v for v in nets if v > 0]
    loss_v = [v for v in nets if v < 0]
    gp, gl = sum(win_v), sum(loss_v)
    return {
        'source': 'exchange',
        'records': len(recs),
        'total_closed': n,
        'outside': sum(1 for g in groups if g[3]),
        'matched_bot': matched_bot,
        'wins': wins, 'losses': losses, 'breakeven': n - wins - losses,
        'win_rate': round(wins / n * 100, 1) if n else 0,
        'total_pnl_usd': round(sum(nets), 2),
        'gross_profit_usd': round(gp, 2),
        'gross_loss_usd': round(gl, 2),
        'profit_factor': (round(gp / abs(gl), 2) if gl < 0 else None),
        'avg_win_usd': round(gp / len(win_v), 2) if win_v else 0,
        'avg_loss_usd': round(gl / len(loss_v), 2) if loss_v else 0,
        'best_usd': round(max(nets), 2) if nets else 0,
        'worst_usd': round(min(nets), 2) if nets else 0,
        'avg_pnl_pct': round(sum(pcts) / len(pcts), 2) if pcts else 0,
        'not_exchange': 0,
        'total_fees_usd': round(fees, 4),
    }


def paper_margin_pct_of(settings):
    """🧪 ЧИСТА: % депозиту на угоду (маржа) — `paper_margin_pct`, 0.01…100,
    деф. 3."""
    try:
        v = float((settings or {}).get('paper_margin_pct', 3.0))
    except (TypeError, ValueError):
        v = 3.0
    if not (v > 0):
        v = 3.0
    return max(0.01, min(100.0, v))


def paper_base_of(settings, balance=None):
    """🧪 ЧИСТА: від чого рахуються % угоди — EQUITY тестового рахунку в момент
    відкриття (як на біржі, вимога 08.11); немає/некоректний → `paper_deposit`."""
    try:
        b = float(balance) if balance is not None else 0.0
    except (TypeError, ValueError):
        b = 0.0
    if b > 0:
        return max(1.0, b)
    return max(1.0, float((settings or {}).get('paper_deposit', 1000.0) or 1000.0))


# 📈 16.12 ТОРГОВА ПАНЕЛЬ ГРАФІКА (як у TradingView): розмір угоди задає ЛЮДИНА
# полем «Маржа USD». Перекриття живе в ПОТОЦІ виклику (threading.local), тож
# сусідні відкриття (сигнали, черги) його не бачать.
_SIZE_OVR = threading.local()


class size_override:
    """with size_override(margin_usd): … — усі відкриття в цьому потоці беруть
    маржу людини (real: qty = маржа × плече / ціна; paper: як режим fixed)."""

    def __init__(self, margin_usd, leverage=None):
        try:
            m = float(margin_usd or 0)
        except (TypeError, ValueError):
            m = 0.0
        self.m = m if m > 0 else None
        self.lev = lev_norm(leverage)

    def __enter__(self):
        self.prev = (getattr(_SIZE_OVR, 'margin', None), getattr(_SIZE_OVR, 'lev', None))
        _SIZE_OVR.margin = self.m
        _SIZE_OVR.lev = self.lev
        return self

    def __exit__(self, *a):
        _SIZE_OVR.margin, _SIZE_OVR.lev = self.prev
        return False


LEV_MAX = 100   # 📈 23.12: стеля плеча з торгової панелі (Bybit дає до 100× на мейджорах)


def lev_norm(v):
    """📈 ЧИСТА: плече з торгової панелі → ціле 1…LEV_MAX, або None (не задано)."""
    try:
        x = int(round(float(v)))
    except (TypeError, ValueError):
        return None
    return max(1, min(LEV_MAX, x)) if x >= 1 else None


def size_override_margin():
    return getattr(_SIZE_OVR, 'margin', None)


# ⚖ 28.12 РОЗМІР УГОДИ ПІД ШИРОКИЙ СТОП (угоди ШІ, real + paper). Стоп за
# структурою (OB 15m) буває 3-6% від входу; при тому самому розмірі такий стоп
# удвічі-утричі збільшував би збиток. Береться ЗВИЧАЙНИЙ розмір угоди (налаштування
# книги, напр. 5% депозиту × плече); стоп ширший за `ref` (2%) → розмір
# зменшується пропорційно (збиток на стопі = як у звичайної угоди зі стопом 2%),
# а плече знижується, якщо стоп зайшов би за ціну ліквідації.
LIQ_MMR_PCT = 0.5       # підтримуюча маржа Bybit на мейджорах ≈ 0.5% нотіоналу
LIQ_SHARE = 0.8         # стоп мусить стояти не далі 80% шляху до ліквідації


def liq_dist_pct(lev, mmr=LIQ_MMR_PCT) -> float:
    """⚖ ЧИСТА: відстань до ліквідації в % ціни при плечі `lev` (ізольована маржа,
    без комісій): 100/lev − підтримуюча маржа."""
    try:
        l = float(lev)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, 100.0 / l - float(mmr)) if l >= 1 else 0.0


def safe_leverage(stop_pct, want, share=LIQ_SHARE, mmr=LIQ_MMR_PCT):
    """⚖ ЧИСТА: найбільше ціле плече ≤ `want`, за якого стоп `stop_pct` лежить не
    далі `share` шляху до ліквідації. → int | None (навіть 1× небезпечне)."""
    try:
        d, w, sh = float(stop_pct), int(float(want)), float(share)
    except (TypeError, ValueError):
        return None
    if d <= 0 or w < 1 or sh <= 0:
        return None
    lim = 100.0 / (d / sh + float(mmr))
    lev = min(w, int(lim + 1e-9))
    return lev if lev >= 1 and d <= sh * liq_dist_pct(lev, mmr) + 1e-9 else None


def risk_scale(stop_pct, ref_pct) -> float:
    """⚖ ЧИСТА: у скільки разів зменшити ЗВИЧАЙНИЙ розмір угоди, щоб збиток на
    стопі `stop_pct` не перевищив збитку тієї самої угоди зі стопом `ref_pct`.
    Стоп ≤ ref → 1 (повний розмір, не збільшуємо)."""
    try:
        d, r = float(stop_pct), float(ref_pct)
    except (TypeError, ValueError):
        return 1.0
    if d <= 0 or r <= 0 or d <= r:
        return 1.0
    return r / d


class risk_override:
    """with risk_override(scale, stop, lev_cap): відкриття в цьому потоці беруть
    ЗВИЧАЙНИЙ розмір угоди (налаштування книги: % депозиту × плече), зменшений у
    `scale` разів (широкий стоп), а плече обох книг — не вище `lev_cap`
    (безпечне щодо ліквідації)."""

    def __init__(self, scale, stop, lev_cap=None):
        self.v = {'scale': max(0.0, min(1.0, float(scale))), 'stop': float(stop),
                  'lev_cap': int(lev_cap) if lev_cap else None}

    def __enter__(self):
        self.prev = getattr(_SIZE_OVR, 'risk', None)
        _SIZE_OVR.risk = self.v
        return self

    def __exit__(self, *a):
        _SIZE_OVR.risk = self.prev
        return False


def size_override_risk():
    return getattr(_SIZE_OVR, 'risk', None)


def size_override_lev():
    """📈 23.12: плече людини з торгової панелі (у потоці виклику) або None."""
    return getattr(_SIZE_OVR, 'lev', None)


# 🎯 29.12 ОДНАКОВИЙ ЗБИТОК НА КОЖНУ УГОДУ (вимога користувача: «будь-яка угода
# коштувала на стопі 3% депозиту»). Розмір рахується від відстані до стопу;
# комісія входу + виходу входить у відстань, тож збиток на стопі З КОМІСІЯМИ = N%.
FIXED_RISK_PCT = 3.0
FIXED_RISK_ROOM = 0.95     # real: маржа не більше 95% балансу (запас біржі)


def fixed_risk_size(deposit, risk_pct, entry, stop, lev_want, fee_pct=0.055, room=None):
    """🎯 ЧИСТА: розмір угоди, за якого збиток на стопі (разом із комісіями
    входу й виходу) = `risk_pct` % `deposit`.

    → {'ok': True, notional, margin, lev, qty, stop_pct, risk_usd, capped, why}
    або {'ok': False, 'why'}. Плече — найбільше ≤ `lev_want`, за якого стоп
    лежить не далі 80% шляху до ліквідації (`safe_leverage`); `room` — скільки
    коштів можна віддати під маржу (+ комісію входу): більше → розмір
    зменшується (`capped`), збиток тоді менший за ціль."""
    try:
        dep, rp, e, st = float(deposit), float(risk_pct), float(entry), float(stop)
        fee = max(0.0, float(fee_pct or 0))
    except (TypeError, ValueError):
        return {'ok': False, 'why': 'немає даних'}
    if dep <= 0 or rp <= 0 or e <= 0 or st <= 0 or st == e:
        return {'ok': False, 'why': 'немає стопу / депозиту'}
    d = abs(e - st) / e * 100.0
    lev = safe_leverage(d, max(1, int(float(lev_want or 1))))
    if not lev:
        return {'ok': False, 'why': f'стоп {d:.2f}% далі за ліквідацію навіть при 1×'}
    risk_usd = dep * rp / 100.0
    notional = risk_usd / ((d + 2.0 * fee) / 100.0)
    margin = notional / lev
    capped = False
    if room is not None:
        r = max(0.0, float(room or 0))
        need = margin * (1.0 + lev * fee / 100.0)
        if need > r + 1e-9:
            margin = r / (1.0 + lev * fee / 100.0)
            notional = margin * lev
            capped = True
    loss = notional * (d + 2.0 * fee) / 100.0
    return {'ok': True, 'notional': round(notional, 4), 'margin': round(margin, 4),
            'lev': int(lev), 'qty': notional / e, 'stop_pct': round(d, 4),
            'risk_pct': rp, 'risk_usd': round(loss, 4), 'target_usd': round(risk_usd, 4),
            'deposit': round(dep, 2), 'capped': capped,
            'why': ('маржу обмежено вільними коштами — збиток на стопі менший за ціль'
                    if capped else '')}


def fixed_risk_last():
    return getattr(_SIZE_OVR, 'fr_last', None)


PAPER_MIN_NOTIONAL = 5.0   # 🧪 мін. вартість ордера, як у Bybit USDT-перпах (5 USDT)


def paper_margin_usd_of(settings, balance=None, available=None):
    """🧪 ЧИСТА: маржа НАСТУПНОЇ угоди в $ — рівно та, що дасть `paper_size`
    (те саме правило й та сама стеля вільних коштів)."""
    z = paper_size(settings, 1.0, None, balance=balance, available=available)
    return float((z or {}).get('margin') or 0.0)


def paper_size(settings, entry, sl_price=None, balance=None, available=None):
    """🧪 ЧИСТА: розмір paper-угоди — ЯК НА БІРЖІ в момент відкриття.

    - `balance` — EQUITY рахунку ЗАРАЗ (гаманець + нереалізований PnL відкритих
      угод, вимога 08.11 «як ніби це на біржі»); без нього — `paper_deposit`;
    - `pct` (деф.): маржа = `paper_margin_pct` % equity, нотіонал = маржа × плече;
    - `fixed`: маржа = `paper_margin_usd`;
    - `risk`: втрата на SL = `paper_risk_pct` % equity (без SL → як `fixed`);
    - `available` — ВІЛЬНІ кошти (equity − маржа відкритих). Біржа не відкриє
      ордер, на який не вистачає вільних коштів: маржа + комісія входу не
      перевищує `available` (`capped`); нотіонал < `PAPER_MIN_NOTIONAL` →
      `insufficient` (ордер біржа відхилила б).
    Комісія `paper_fee_pct` %/сторону: вхід списується з гаманця при відкритті,
    вихід — при закритті."""
    s = settings or {}
    try:
        e = float(entry or 0)
    except (TypeError, ValueError):
        return None
    if e <= 0:
        return None
    dep = paper_base_of(s, balance)
    lev = max(1, int(float(s.get('paper_leverage', s.get('leverage', 10)) or 10)))
    fee = fee_pct_sane(s.get('paper_fee_pct', FEE_PCT_BYBIT))
    mode = s.get('paper_sizing_mode', 'pct')
    if mode not in ('pct', 'fixed', 'risk'):
        mode = 'pct'
    mpct = paper_margin_pct_of(s)
    d = None
    try:
        sl = float(sl_price) if sl_price else 0.0
        if sl > 0 and sl != e:
            d = abs(e - sl) / e
    except (TypeError, ValueError):
        sl = 0.0
    capped, fallback, cap_why = False, False, ''
    risk_pct = float(s.get('paper_risk_pct', 3.0) or 3.0)
    if mode == 'risk' and d:
        notional = dep * risk_pct / 100.0 / d
        margin = notional / lev
    elif mode == 'pct':
        margin = dep * mpct / 100.0
        notional = margin * lev
    else:
        fallback = mode == 'risk'
        margin = max(0.01, float(s.get('paper_margin_usd', 100.0) or 100.0))
        notional = margin * lev
    # 🏦 Стеля вільних коштів: маржа + комісія входу ≤ available.
    room = dep if available is None else max(0.0, float(available or 0))
    need = margin * (1.0 + lev * fee / 100.0)
    if need > room + 1e-9:
        margin = room / (1.0 + lev * fee / 100.0)
        notional = margin * lev
        capped, cap_why = True, ('вільних коштів' if available is not None else 'балансу')
    insufficient = notional < PAPER_MIN_NOTIONAL
    return {
        'mode': mode if not fallback else 'fixed', 'fallback': fallback,
        'margin_pct': mpct if (mode == 'pct' and not capped) else round(margin / dep * 100, 4),
        'cash': round(dep, 2), 'risk_pct': risk_pct, 'lev': lev, 'fee_pct': fee,
        'available': round(room, 2) if available is not None else None,
        'sl_price': round(sl, 10) if d else None,
        'sl_dist_pct': round(d * 100, 4) if d else None,
        'notional': round(notional, 4), 'margin': round(margin, 4),
        'fee_open_usd': round(notional * fee / 100.0, 4),
        'qty': notional / e, 'risk_at_sl': round(notional * d, 4) if d else None,
        'risk_usd': round(notional * d, 4) if d else None,
        'capped': capped, 'cap_why': cap_why, 'insufficient': insufficient,
    }


# 💸 07.12: стеля комісії «% на сторону». Bybit perp: taker 0.055%, maker
# 0.02% (VIP0 — найдорожчий тариф). Значення 0.6% (так стояло на установці)
# у 11× більше за реальне: при плечі ×20 комісія входу+виходу з'їдала 24%
# маржі, і угода +0.92% показувалась як ROI −5.8% (кейс BZUSDT).
FEE_PCT_MAX = 0.2
FEE_PCT_BYBIT = 0.055


def fee_pct_sane(v, default=FEE_PCT_BYBIT):
    """ЧИСТА: комісія % на сторону в межах [0, FEE_PCT_MAX]; більше — помилка
    вводу (0.6 замість 0.06) → тариф Bybit."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f or f < 0:
        return default
    return default if f > FEE_PCT_MAX else f


def paper_closed_fee_fix(c) -> bool:
    """🧪 ЧИСТА (07.12): закрита paper-угода, порахована з помилковою комісією
    (`paper_sizing.fee_pct` > FEE_PCT_MAX, напр. 0.6% замість 0.055%) →
    перерахувати `paper_result` за тарифом Bybit. Комісії лінійні за ставкою
    (вхід, часткові й фінальний вихід — однією ставкою), тож
    нові = старі × (Bybit / стара); брутто не змінюється. True — запис змінено."""
    if not isinstance(c, dict):
        return False
    sz = c.get('paper_sizing') or {}
    pr = c.get('paper_result') or {}
    try:
        old = float(sz.get('fee_pct'))
        fees = float(pr.get('fees_usd'))
        gross = float(pr.get('gross_usd'))
    except (TypeError, ValueError):
        return False
    if not (old > FEE_PCT_MAX) or fees <= 0:
        return False
    new = fee_pct_sane(old)
    nf = fees * new / old
    net = gross - nf
    pr = dict(pr)
    pr.update(fees_usd=round(nf, 4), net_usd=round(net, 4), fee_fixed_from=old)
    cash = float(sz.get('cash') or 0) or None
    margin = float(sz.get('margin') or 0) or None
    pr['net_pct_cash'] = round(net / cash * 100, 3) if cash else None
    pr['roi_margin_pct'] = round(net / margin * 100, 3) if margin else None
    c['paper_result'] = pr
    sz = dict(sz)
    sz['fee_pct'] = new
    try:
        sz['fee_open_usd'] = round(float(sz.get('notional') or 0) * new / 100.0, 4)
    except (TypeError, ValueError):
        pass
    c['paper_sizing'] = sz
    return True


def lot_floor(qty, step=0.0, min_qty=0.0) -> float:
    """ЧИСТА (10.12): кількість ДОНИЗУ до кроку лоту біржі (`qtyStep`), як Bybit
    приймає ордер; нижче `minOrderQty` → 0. Немає кроку → як є."""
    import math
    try:
        q, st, mn = float(qty or 0), float(step or 0), float(min_qty or 0)
    except (TypeError, ValueError):
        return 0.0
    if q <= 0:
        return 0.0
    if st > 0:
        q = math.floor((q + st * 1e-9) / st) * st
        dec = len(('%.10f' % st).rstrip('0').rstrip('.').partition('.')[2])
        q = round(q, dec)
    if mn > 0 and q < mn:
        return 0.0
    return q


def paper_part_split(total_coins, remaining, pct, step=0.0, min_qty=0.0) -> Dict:
    """ЧИСТА (10.12): часткове закриття ЯК НА БІРЖІ. Біржа закриває ЦІЛУ к-сть
    лотів: close = floor(залишок × pct, крок); < мінімуму ордера → частину
    закрити неможливо (`skip`); залишок після закриття < мінімуму → закривається
    ВЕСЬ залишок (`all`, інакше лишився б «пил», який біржа не дасть закрити).
    → {close_coins, close_frac (частка ВІД ПОЧАТКОВОЇ к-сті), rem_coins, all, skip}."""
    try:
        tot = float(total_coins or 0)
        rem = max(0.0, min(1.0, float(remaining if remaining is not None else 1.0)))
        pc = max(0.0, min(100.0, float(pct or 0)))
    except (TypeError, ValueError):
        return {'close_coins': 0.0, 'close_frac': 0.0, 'rem_coins': 0.0, 'all': False, 'skip': True}
    rem_c = tot * rem
    if tot <= 0 or rem_c <= 0 or pc <= 0:
        return {'close_coins': 0.0, 'close_frac': 0.0, 'rem_coins': rem_c, 'all': False, 'skip': True}
    want = rem_c * pc / 100.0
    cc = lot_floor(want, step, 0.0) if float(step or 0) > 0 else want
    left = rem_c - cc
    mn = float(min_qty or 0)
    if pc >= 100.0 or left <= max(1e-12, rem_c * 1e-6) or (mn > 0 and left < mn):
        return {'close_coins': rem_c, 'close_frac': rem, 'rem_coins': 0.0, 'all': True, 'skip': False}
    if cc <= 0 or (mn > 0 and cc < mn):
        return {'close_coins': 0.0, 'close_frac': 0.0, 'rem_coins': rem_c, 'all': False, 'skip': True}
    return {'close_coins': cc, 'close_frac': cc / tot, 'rem_coins': left, 'all': False, 'skip': False}


def paper_funding_step(st, rate, next_t, now, opened_at):
    """ЧИСТА (10.12): розрахунок фандингу paper-угоди як на Bybit. Біржа в момент
    `nextFundingTime` списує / нараховує фандинг за ставкою, що стояла ПЕРЕД цим
    моментом, для позицій, відкритих ДО нього. `st` = {next_t, rate} — що бачили
    минулого разу. → (rate_до_розрахунку | None, момент, новий st)."""
    st = dict(st or {})
    pn, pr = float(st.get('next_t') or 0), st.get('rate')
    done = float(st.get('done') or 0)          # 14.12: момент, уже розрахований
    settle = None
    try:
        now, oa = float(now), float(opened_at or 0)
    except (TypeError, ValueError):
        return None, 0.0, st
    if pn > 0 and pn > done and now >= pn and pr is not None and oa < pn:
        settle = float(pr)
        done = pn
    try:
        nt = float(next_t or 0)
    except (TypeError, ValueError):
        nt = 0.0
    # 🐞 14.12 (лог LTCUSDT 00:00:04 і 00:00:16 — фандинг ДВІЧІ): тікер біржі ще
    # кілька секунд віддає СТАРИЙ nextFundingTime → момент, що вже розраховано,
    # повертався в стан і списувався вдруге. Тепер розрахований момент `done`
    # пам'ятаємо, і моменти ≤ done вже ніколи не розраховуються.
    if nt > 0 and rate is not None:
        st = {'next_t': nt, 'rate': float(rate), 'done': done}
    elif settle is not None:
        st = {'done': done}
    elif done:
        st['done'] = done
    return settle, pn, st


def paper_funding_cost(side, coins, mark, rate) -> float:
    """ЧИСТА: фандинг одного розрахунку, $ ВИТРАТ (мінус = отримали). Bybit:
    сума = вартість позиції (к-сть × mark) × ставка; ставка > 0 — LONG платить,
    SHORT отримує; < 0 — навпаки."""
    try:
        v = float(coins or 0) * float(mark or 0) * float(rate or 0)
    except (TypeError, ValueError):
        return 0.0
    return v if side == 'LONG' else -v


def paper_position_now(side, entry, current, sz, remaining=1.0,
                       realized_usd=0.0, realized_fees=0.0, funding_usd=0.0):
    """🧪 ЧИСТА: відкрита paper-позиція ЗАРАЗ — так, як її бачить біржа.

    - `remaining` — частка, що лишилась після часткових закриттів (TP-1 тощо);
    - `realized_usd` / `realized_fees` — уже зафіксоване частковими закриттями
      (брутто частин і комісії їх виходу);
    - `upnl_usd` — нереалізований PnL залишку за поточною ціною БЕЗ комісії
      виходу (як `unrealisedPnl` Bybit — це він іде в equity);
    - `net_usd` — скільки дасть угода, якщо закрити ЗАРАЗ: частини + залишок −
      комісія входу (уся) − комісії виходів (частин і оцінка залишку);
    - `wallet_delta` — що вже змінилось у гаманці: частини − комісія входу;
    - `margin_usd` — маржа залишку (те, що зайнято в позиції)."""
    if not sz:
        return None
    try:
        e, c = float(entry or 0), float(current or 0)
        q = abs(float(sz.get('qty') or 0))
        lev = max(1.0, float(sz.get('lev') or 1))
        fee = fee_pct_sane(sz.get('fee_pct') or 0) / 100.0
        rem = max(0.0, min(1.0, float(remaining if remaining is not None else 1.0)))
        r_usd, r_fee = float(realized_usd or 0), float(realized_fees or 0)
        fund = float(funding_usd or 0)
    except (TypeError, ValueError):
        return None
    if e <= 0 or c <= 0 or q <= 0 or side not in ('LONG', 'SHORT'):
        return None
    dirmul = 1.0 if side == 'LONG' else -1.0
    qr = q * rem
    upnl = qr * (c - e) * dirmul
    fee_in = q * e * fee
    fee_out = qr * c * fee
    gross = r_usd + upnl
    fees = fee_in + r_fee + fee_out
    net = gross - fees - fund
    margin = qr * e / lev
    margin0 = q * e / lev
    return {
        'gross_usd': round(gross, 4), 'upnl_usd': round(upnl, 4),
        'realized_usd': round(r_usd - r_fee, 4),
        'fee_in_usd': round(fee_in, 4), 'fee_out_usd': round(fee_out + r_fee, 4),
        'fees_usd': round(fees, 4), 'net_usd': round(net, 4),
        'wallet_delta': round(r_usd - r_fee - fee_in - fund, 4),
        'funding_usd': round(fund, 4),
        'margin_usd': round(margin, 4),
        'roi_pct': round(net / margin0 * 100, 3) if margin0 > 0 else None,
        'move_pct': round((c - e) / e * 100 * dirmul, 3),
        'lev': round(lev, 2), 'fee_pct': round(fee * 100, 4), 'remaining': round(rem, 4),
    }


def paper_ledger(deposit, closed_net, open_views):
    """🧪 ЧИСТА: віртуальний рахунок ЯК НА БІРЖІ (Bybit UTA, крос-маржа).

    - гаманець = депозит + нетто закритих + Σ(часткові − комісія входу) відкритих;
    - equity = гаманець + Σ нереалізованого PnL відкритих (без комісії виходу);
    - у позиціях = Σ маржі залишків;
    - вільно = гаманець − у позиціях + нереалізований ЗБИТОК (вимога 11.11:
      «біржа не використовує кеш, який в угоді, і не рахує прибуток, що ще в
      угоді») — маржа відкритих угод зайнята, незафіксований прибуток не є
      коштами, а незафіксований збиток їх уже зменшує.
    `available` (= `base`) — від нього рахується % НАСТУПНОЇ угоди; `equity`
    лишається для картки «Тестовий баланс»."""
    dep = float(deposit or 0)
    views = [v for v in (open_views or []) if v]
    wallet = dep + float(closed_net or 0) + sum(float(v.get('wallet_delta') or 0) for v in views)
    upnl = sum(float(v.get('upnl_usd') or 0) for v in views)
    used = sum(float(v.get('margin_usd') or 0) for v in views)
    equity = wallet + upnl
    free = max(0.0, wallet - used + min(0.0, upnl))
    return {
        'deposit': round(dep, 2),
        'closed_balance': round(dep + float(closed_net or 0), 2),
        'wallet': round(wallet, 2), 'realized_usd': round(wallet - dep, 2),
        'unrealized_usd': round(upnl, 2), 'equity': round(equity, 2),
        'balance': round(equity, 2), 'margin_used': round(used, 2),
        'available': round(free, 2), 'base': round(free, 2), 'open_n': len(views),
    }


def real_pnl_net(side, entry, current, qty, leverage, fee_pct, gross_usd=None):
    """💰 PnL ВІДКРИТОЇ реальної угоди з урахуванням ПЛЕЧА і КОМІСІЙ.

    - `gross_usd` — брутто (Bybit `unrealisedPnl`, якщо є; інакше qty × рух);
    - комісії = вхід (уже сплачена) + вихід (оцінка за поточною ціною),
      `fee_pct` % на сторону від нотіоналу (Bybit taker ≈ 0.055%);
    - `net_usd` = брутто − обидві комісії — стільки лишиться, якщо закрити ЗАРАЗ;
    - `roi_pct` = нетто / маржа × 100, маржа = нотіонал входу / плече —
      це саме той % на вкладені гроші, який показує біржа (з плечем);
    - `move_pct` — сирий рух ціни (без плеча), для довідки.
    Немає з чого рахувати → None (не вигадуємо).
    """
    try:
        e, c, q = float(entry or 0), float(current or 0), abs(float(qty or 0))
        lev = max(1.0, float(leverage or 1))
        fee = fee_pct_sane(fee_pct or 0) / 100.0
    except (TypeError, ValueError):
        return None
    if e <= 0 or c <= 0 or q <= 0 or side not in ('LONG', 'SHORT'):
        return None
    dirmul = 1.0 if side == 'LONG' else -1.0
    gross = float(gross_usd) if gross_usd is not None else q * (c - e) * dirmul
    fee_in, fee_out = q * e * fee, q * c * fee
    net = gross - fee_in - fee_out
    margin = q * e / lev
    return {
        'gross_usd': round(gross, 4),
        'fee_in_usd': round(fee_in, 4), 'fee_out_usd': round(fee_out, 4),
        'fees_usd': round(fee_in + fee_out, 4),
        'net_usd': round(net, 4),
        'margin_usd': round(margin, 4),
        'roi_pct': round(net / margin * 100, 3) if margin > 0 else None,
        'move_pct': round((c - e) / e * 100 * dirmul, 3),
        'lev': round(lev, 2), 'fee_pct': round(fee * 100, 4),
    }


def exchange_close_summary(records, side, opened_at, closed_at,
                           skew_sec=60, tail_sec=180, expected_qty=None):
    """🏦 Підсумок ЗАКРИТОЇ реальної угоди ВИКЛЮЧНО з записів Bybit closed-pnl.

    Бере ВСІ записи цієї угоди: бік ордера закриття (Sell для LONG, Buy для
    SHORT), час — від відкриття угоди до закриття + `tail_sec` (часткові TP-1
    + фінальне закриття; запис ПОПЕРЕДНЬОЇ угоди по монеті — раніше відкриття,
    НАСТУПНОЇ — пізніше закриття, тож вони не підмішуються).
    Повертає None, поки біржа не віддала запис ФІНАЛЬНОГО закриття (не
    вигадуємо). Числа — факт біржі: сумарний closedPnl (уже за вирахуванням
    комісій і фандингу), кількість, вартість входу/виходу, комісії, плече.
    Бот рахує лише похідні: середні ціни = вартість / кількість, рух ціни %
    і ROI на маржу.
    """
    if side not in ('LONG', 'SHORT') or not records:
        return None
    try:
        o = float(opened_at or 0)
        c = float(closed_at or 0)
    except (TypeError, ValueError):
        return None
    if c <= 0:
        return None
    want = 'Sell' if side == 'LONG' else 'Buy'

    def _ts(r):
        return int(r.get('updated_time') or r.get('created_time') or 0) / 1000.0

    lo = (o - skew_sec) if o > 0 else (c - 86400)
    hi = c + tail_sec
    recs = [r for r in records
            if r.get('side') == want and float(r.get('avg_exit_price') or 0) > 0
            and float(r.get('qty') or 0) > 0 and lo <= _ts(r) <= hi]
    if not recs:
        return None
    qty = sum(float(r['qty']) for r in recs)
    # Угода ЗАВЕРШЕНА, якщо є запис біля моменту закриття АБО записи біржі вже
    # покривають усю кількість угоди. Друге потрібне для закриттів ПОЗА ботом:
    # там `closed_at` — момент, коли бот ПОМІТИВ зникнення позиції (після
    # підтвердження масового закриття — хвилини пізніше), а запис біржі старший,
    # тож перше правило не спрацьовувало НІКОЛИ (кейс 27.10: 7 угод «⏳» годинами).
    try:
        eq = float(expected_qty or 0)
    except (TypeError, ValueError):
        eq = 0.0
    full_qty = eq > 0 and qty >= eq * 0.995
    if not (full_qty or any(_ts(r) >= c - skew_sec for r in recs)):
        return None
    recs.sort(key=_ts)
    pnl = sum(float(r.get('closed_pnl') or 0) for r in recs)

    def _sum_all(key):
        vals = [r.get(key) for r in recs]
        return None if any(v is None for v in vals) else sum(float(v) for v in vals)

    ev, xv = _sum_all('cum_entry_value'), _sum_all('cum_exit_value')
    entry = (ev / qty) if ev else (
        sum(float(r.get('avg_entry_price') or 0) * float(r['qty']) for r in recs) / qty)
    exit_p = (xv / qty) if xv else (
        sum(float(r['avg_exit_price']) * float(r['qty']) for r in recs) / qty)
    of, cf = _sum_all('open_fee'), _sum_all('close_fee')
    lev = next((float(r['leverage']) for r in reversed(recs) if r.get('leverage')), None)
    move = ((exit_p - entry) / entry * 100 * (1 if side == 'LONG' else -1)) if entry > 0 else 0.0
    entry_value = ev if ev else entry * qty
    margin = (entry_value / lev) if (lev and lev > 0) else None
    return {
        'source': 'bybit closed-pnl',
        'parts': len(recs),
        'qty': qty,
        'entry_price': entry,
        'exit_price': exit_p,
        'pnl_usd': pnl,
        'pnl_pct': move,
        'entry_value': ev, 'exit_value': xv,
        'open_fee': of, 'close_fee': cf,
        'fees_usd': (of + cf) if (of is not None and cf is not None) else None,
        'gross_usd': (pnl + of + cf) if (of is not None and cf is not None) else None,
        'leverage': lev,
        'margin_usd': margin,
        'roi_pct': (pnl / margin * 100) if margin else None,
        'closed_ts': _ts(recs[-1]),
        'order_id': recs[-1].get('order_id'),
    }


def clamp_sl_distance(side, entry, sl, max_pct):
    """🛡 Стеля відстані стопа від ВХОДУ — ЄДИНЕ джерело для ВСІХ авто-SL.

    Навіщо: рівні від Order Block стоять там, де стоїть блок, а не там, де
    прийнятний ризик. На проді це давало розкид **1.40% … 15.56%** при
    однаковому розмірі позиції — тобто одна угода ризикувала в 11 разів
    більшим за іншу, і ціль часто виявлялась ближчою за власний стоп (R < 1).

    ⚠️ Функція лише ПІДТЯГУЄ задалекий рівень до стелі; ближчий стоп ніколи не
    відсувається далі. Вибір самого блоку не змінюється — змінюється тільки
    максимальна відстань.

    Повертає `(рівень, була_відстань_%)`; друге — None, якщо нічого не
    міняли (стеля вимкнена, немає даних або рівень уже в межах).
    """
    try:
        _max = float(max_pct or 0.0)
        e, lvl = float(entry or 0.0), float(sl or 0.0)
    except (TypeError, ValueError):
        return sl, None
    if _max <= 0 or e <= 0 or lvl <= 0 or side not in ('LONG', 'SHORT'):
        return sl, None
    dist = abs(lvl - e) / e * 100.0
    if dist <= _max:
        return sl, None
    capped = (e * (1.0 - _max / 100.0) if side == 'LONG'
              else e * (1.0 + _max / 100.0))
    return capped, dist


DEFAULT_SETTINGS = {
    # Master toggle — DEFAULT OFF for safety
    'enabled': False,
    
    # === Position Sizing ===
    'sizing_mode': 'fixed_usd',     # 'fixed_usd' | 'fixed_pct' | 'risk_based'
    'fixed_usd_amount': 100.0,       # USD per trade (mode = fixed_usd)
    'fixed_pct_balance': 2.0,        # % of balance (mode = fixed_pct)
    'risk_pct_balance': 1.0,         # max loss as % of balance (mode = risk_based)
    'leverage': 10,                  # 1-50 typically
    # 🎯 29.12: однаковий збиток на стопі = N% депозиту (обидві книги; розмір і
    # плече — від відстані до стопу; без стопу на вході — звичайний розмір).
    'fixed_risk_on': True,
    'fixed_risk_pct': FIXED_RISK_PCT,
    'max_open_positions': 10,        # max REAL positions; if exceeded → Test Mode (if on)

    # === 🧪 Paper (test) risk-based sizing + fees ===
    # For PAPER trades ONLY (real orders are sized/charged by the exchange). Size
    # each paper position so the loss at the strategic SL equals a fixed % of a
    # fixed cash base, using `leverage`; account for commissions so the close
    # shows the NET result. Margin is capped to the cash base (risk then < target).
    'paper_risk_enabled': True,      # use the risk model for paper (else unit qty)
    'paper_cash': 100.0,             # fixed cash base ($) risk is measured against
    'paper_risk_pct': 3.0,           # loss at SL as % of paper_cash (e.g. 3% = $3)
    'paper_fee_pct': 0.055,        # commission % PER SIDE (Bybit taker 0.055%)
    'fee_pct_migrated_v1': False,  # 07.12: збережене 0.6% (у 11× більше за Bybit) → 0.055%
    # 🧪 Віртуальний рахунок paper (вимога 08.11): тестовий депозит, сума на
    # угоду (МАРЖА) і власне плече paper. `fixed` — кожна угода = маржа ×
    # плече (працює й без SL); `risk` — старий ризик-сайзинг від депозиту
    # (`paper_risk_pct` на SL), без SL → фолбек на `fixed`.
    'paper_sizing_mode': 'pct',      # 'pct' | 'fixed' | 'risk'
    # 🧪 29.12: вихід ТЕСТОВИХ угод «БЗ → 50 % на TP1 → трейл під 6×15m»:
    # 'R' — одиниця = ризик (БЗ +1R, 50 % на +1.5R) · 'P' — одиниця 1 % ціни · 'off'.
    'paper_xexit': 'R',
    'paper_deposit': 1000.0,         # тестовий депозит, $
    'paper_margin_pct': 3.0,         # маржа на угоду, % депозиту (режим 'pct')
    'paper_margin_usd': 100.0,       # сума на угоду (маржа), $ (режим 'fixed')
    'paper_pct_migrated_v1': False,  # одноразовий перехід на 'pct' (08.11)
    'paper_leverage': 20,            # плече paper (1-125)
    # 🟰 Breakeven auto-close (🎯 БЗ, per-position toggle): round-trip fee buffer
    # so «breakeven» covers entry+exit commissions (default 0.12% ≈ 2×0.06%).
    'breakeven_fee_pct': 0.12,

    # === Exit Rules — each toggleable ===
    'use_sl': False,                  # Stop Loss
    'sl_pct': 2.0,                   # %
    
    # === SL strategy ===
    # Two modes determine WHERE the stop is placed when use_sl is on:
    #   'pct'           — classic % offset from entry price (sl_pct above).
    #   'volumized_ob'  — anchor SL to the Volumized OB block boundary:
    #                       LONG  → ob_bottom × (1 − sl_vob_buffer_pct/100)
    #                       SHORT → ob_top    × (1 + sl_vob_buffer_pct/100)
    #                     Available only when the SMC scanner has the
    #                     Volumized OB Trend filter ENABLED (use_volumized_ob)
    #                     — without that filter we don't maintain the OB-meta
    #                     cache so there's nothing to anchor against. Falls
    #                     back to 'pct' on any failure (filter off, missing
    #                     cached OB meta, OB direction mismatch, or computed
    #                     SL on the wrong side of entry).
    'sl_mode': 'pct',
    'sl_vob_buffer_pct': 0.2,        # % buffer beyond OB boundary
    
    'use_tp': False,                  # Take Profit
    'tp_pct': 5.0,                   # %

    # ── 🤖 Bot-side SOFT exit layer (independent of the exchange-native
    # SL/TP/Trailing above). The exchange orders stay as a hard backstop; this
    # layer has the BOT itself watch live PnL% per position and close on its own
    # rules — identically for REAL and PAPER (virtual) trades. ──
    'bot_exit_enabled': False,       # master toggle for the whole soft layer
    'bot_sl_enabled': False,         # soft Stop Loss (bot-monitored, fixed %)
    'bot_sl_pct': 0.8,               # close when pnl% <= -this
    'bot_tp_enabled': False,         # soft trailing Take Profit (ladder)
    'bot_tp_pct': 1.5,              # activation: start trailing once peak >= this
    'bot_tp_giveback_pct': 0.5,      # close when pnl retraces this % below peak

    'use_reverse_smc': False,         # Close on opposite CHoCH
    'use_reverse_signal': True,     # Flip position on opposite QUALIFIED signal (off by default)

    # === 🔄 CTR reversal-after-peak exit ===
    # Close a position once it TOPPED OUT and a reversal is confirmed by the
    # CTR + supporting readings (the same series shown on the trade chart):
    #   1. peak PnL reached ≥ ctr_reversal_min_peak_pct (there WAS a peak);
    #   2. CTR lean turned to the OPPOSITE extreme ≥ ctr_reversal_ctr_pct
    #      (LONG → SHORT-нахил, SHORT → LONG-нахил);
    #   3. ≥ ctr_reversal_confirmations of 3 confirm a real decline:
    #        (a) PnL gave back ≥ ctr_reversal_giveback_pct % of the peak,
    #        (b) exhaustion ≥ ctr_reversal_exh_pct,
    #        (c) ММ (fuel) turned against / went weak.
    # Fires on real AND paper. The open-positions table shows a live readiness %.
    'use_ctr_reversal_exit': False,
    'ctr_reversal_min_peak_pct': 1.0,
    'ctr_reversal_ctr_pct': 70,
    'ctr_reversal_giveback_pct': 30,
    'ctr_reversal_exh_pct': 66,
    'ctr_reversal_confirmations': 2,
    # Profit-lock floor: the reversal exit fires ONLY while current PnL ≥ this %
    # (default 0 = never close at a loss — that's the SL's job, not this rule).
    'ctr_reversal_min_lock_pct': 0.0,
    # Persistence guard (in BARS of the CTR timeframe): the reversal condition
    # must hold continuously for ≥ this many closed bars before the trade is
    # closed — so a tiny intrabar wobble can't exit and give back the potential.
    # 0 = react instantly (old behaviour). 2 ≈ two CTR bars of confirmation.
    'ctr_reversal_min_bars': 0,

    'use_htf_flip': False,            # Close when HTF trend flips against us
    
    'use_time_stop': False,          # Close after N hours regardless
    'time_stop_hours': 4,
    
    'use_trailing': False,            # Trailing stop
    'trailing_activate_pct': 1.0,    # activate after +X% profit
    'trailing_distance_pct': 0.5,    # trail by Y% from peak
    
    'use_be': False,                  # Break-Even Move
    'be_trigger_pct': 0.5,           # move SL to entry after +X% profit
    # === BE commission buffer ===
    # When BE fires, SL is normally placed exactly at entry. If the SL
    # then triggers, the trade closes at ~0 PnL but trading FEES (maker/
    # taker on Bybit, applied to both open and close orders) push the net
    # PnL slightly negative. Adding a small offset past entry compensates:
    #     LONG  SL → entry × (1 + buf/100)   ← slightly ABOVE entry
    #     SHORT SL → entry × (1 − buf/100)   ← slightly BELOW entry
    # Default 0.12% ≈ round-trip taker fee on Bybit Perpetual (0.06% × 2).
    # Range 0..1%. Set to 0 to disable buffer (legacy behavior).
    'be_commission_buffer_pct': 0.0,
    
    # === Forecast 1H Confluence Close exit ===
    # Closes position when both:
    #   1. Opposite CHoCH appears on LTF (after position open)
    #   2. Forecast 1H side is opposite to position
    # Either condition alone won't close — needs both (confluence).
    'use_forecast_1h_close': False,
    
    # === Opposite-OB exit (configurable timeframe) ===
    # Closes position when an OB with the OPPOSITE bias appears on the
    # configured timeframe. This is a faster mean-reversion exit than
    # HTF flip or Forecast — it triggers as soon as the LTF structure
    # produces a counter-direction OB, regardless of CHoCH/BOS tag.
    # Example: position LONG, then on the configured TF an OB with
    #          bias=BEARISH appears → close immediately.
    # Default OFF + 15m TF — opt-in for users who want the strict-bias-flip exit.
    'use_opposite_ob_exit': False,
    # 🤖 Автоконтроль пер-угодного 🧱 OB сигналом 🚨 VSV-SBR (з 29.10; до того VSV-Trend/VSV-Decision, вимога 23.10,
    # деф. ВИМК): вимкнено → автомат тумблер угоди не чіпає взагалі.
    'opp_ob_auto_enabled': False,
    'opposite_ob_exit_timeframe': '5m',  # 5m / 15m / 30m / 1h / 4h

    # === 🔮 Прогноз / 🧠 Decision як САМОСТІЙНІ правила виходу (усі дефолт OFF) ===
    # Кожне працює НЕЗАЛЕЖНО від інших і НЕ потребує CHoCH-підтвердження (на
    # відміну від `use_forecast_1h_close`, який є «конфлюенсом» і спрацьовує
    # ЛИШЕ разом із розворотом LTF). Тут інша логіка: щойно по монеті з'явився
    # ПРОТИЛЕЖНИЙ до відкритої угоди вердикт — закриваємо ОДРАЗУ.
    'use_forecast_1h_exit': False,   # Forecast 1H проти позиції → вихід
    'use_forecast_4h_exit': False,   # Forecast 4H проти позиції → вихід
    'use_decision_exit': False,      # Decision Center проти позиції → вихід
    # === 🧮 VSV LiQ БЕЗ НАПРЯМКУ → ВИХІД (вимога 15.09) ===
    # ⚠️ ОКРЕМЕ правило, воно НЕ бере участі в комбінуванні `signal_exit_mode`
    # нижче. Ті три — про ПРОТИЛЕЖНИЙ вердикт; це — про ВІДСУТНІСТЬ напрямку:
    # VSV, який тримав угоду, згас у ⚖ рівновагу. Змішати їх в один AND/OR
    # означало б, що «нейтраль ламає збіг» (правило тих трьох) і «нейтраль
    # закриває» (це правило) працюють одночасно — пряме протиріччя.
    'use_mm_flat_exit': False,
    # === 🔔 ПРОТИЛЕЖНИЙ СИГНАЛ VSV-SBR → ВИХІД (вимога 30.10, деф. OFF) ===
    # Самостійне правило: після входу на обраному TF (1H / 4H) зʼявився сигнал
    # Session Band Reversal ПРОТИ угоди → закриваємо. Сигнали ДО входу — не
    # подія. Джерело — той самий рушій `sbr_signals`, що малює блок 🔔 VSV-SBR.
    'use_sbr_exit': False,
    # 💥 Вихід, коли 🌀 Пружина монети «вистрілила» після входу (вимога 10.11).
    # dir: any = будь-який вистріл · with = у бік угоди · against = проти.
    'use_spring_fired_exit': False,
    'spring_fired_exit_dir': 'any',
    # 🎯 Вихід на КУЛЬМІНАЦІЇ (за «💥 Виснаженням», 10.11, деф. OFF): бар-сплеск
    # у бік угоди (Виснаження ≥ exh_exit_min) у плюсі → стоп від вершини на
    # exh_exit_atr·ATR(1h), не гірше входу + exh_exit_min_profit %.
    'use_exh_exit': True,
    'exh_exit_min': 75,
    'exh_exit_atr': 0.5,
    'exh_exit_min_profit': 0.3,
    # 🤖 ВИХІД З УГОДИ ШІ (вимога 17.11, деф. OFF): рішення — за ВЕРДИКТОМ
    # ⚠ аномалій обсягу (`ai_signals.exit_decide`), а не за порогом балу:
    # аномалії кажуть «закривати» + підтвердження ціною / прибутком.
    # `ai_exit_mode`: 'confirmed' (деф.) | 'all' (лише коли ВСІ групи за вихід).
    'use_ai_exit': False,
    'ai_exit_mode': 'confirmed',
    'sbr_exit_1h': True,
    'sbr_exit_4h': True,
    # 🔔⏳ ТРЕЙЛ замість миттєвого виходу (вимога 31.10, деф. OFF): протилежний
    # сигнал SBR лише «озброює» угоду — запамʼятовуємо ціну; ціна далі ПРОТИ
    # угоди (нижче/вище запамʼятованої) → закриваємо; ціна йде ЗА угодою →
    # ведемо, доки не почнеться відкат ≥ `sbr_trail_pct`, але стоп ніколи не
    # гірший за запамʼятовану ціну. 🌀 Поки «Заряд» на продовження ще є
    # (потенціал Пружини в бік угоди ≥ `sbr_trail_charge_min`) — відкат угоду
    # НЕ закриває, діє лише підлога (запамʼятована ціна). 0 = заряд не важить.
    'sbr_exit_trail': False,
    'sbr_trail_pct': 0.3,
    'sbr_trail_charge_min': 40,
    # 'flat'             — закривати ЛИШЕ на ⚖ рівновазі (дослівна вимога);
    # 'flat_or_against'  — і коли VSV розвернувся ПРОТИ угоди.
    'mm_flat_exit_mode': 'flat',
    # Скільки СЕКУНД стан має протриматись, перш ніж закривати. 0 = закривати на
    # першому ж такті (дослівна вимога). Поле існує, бо межа напрямку — це
    # |dir| ≤ 0.1, тобто сила ≈10%: біля неї показник може миготіти між
    # «рівновага» і «слабкий напрямок» і смикати угоду.
    'mm_flat_exit_confirm_sec': 0,
    # Скільки СЕКУНД мусить протриматись РОЗВОРОТ VSV ПРОТИ угоди (режим
    # 'flat_or_against'), перш ніж закривати. Вимога 20.09 дослівно: «потрібно
    # трішки витримки, бо секундна зміна і вибиває з угоди».
    # ⚠️ ОКРЕМЕ поле, а не спільне з ⚖ рівновагою: це різні події (там «тиску
    # немає», тут «тиск ПРОТИ»), і ціна очікування в них різна.
    # Дефолт 60с ≈ одне оновлення liq-map: розворот мусить пережити хоча б один
    # НОВИЙ розрахунок джерела, а не миттєве тремтіння ціни. 0 = одразу.
    'mm_against_exit_confirm_sec': 0,
    # Як КОМБІНУВАТИ увімкнені правила вище:
    #   'or'  (ДЕФОЛТ) — кожне САМОСТІЙНО: спрацювало будь-яке → вихід;
    #   'and'          — вихід лише коли ВСІ увімкнені одночасно проти позиції.
    # Одне увімкнене правило → різниці між режимами немає.
    'signal_exit_mode': 'or',
    # 🎯 Поріг «ЧІТКО ВИЗНАЧЕНОГО» вердикту, % впевненості. Бік із впевненістю
    # НИЖЧЕ порога вважається НЕ визначеним — угоду не чіпаємо, ЧЕКАЄМО, поки
    # вердикт визначиться чітко. 0 = будь-який явний LONG/SHORT вважається чітким
    # (нейтраль і «немає даних» усе одно НЕ спрацьовують — це не залежить від порога).
    'signal_exit_min_conf': 0,

    # === 🎯 АВТОПІЛОТ УГОДИ (detection/trade_pilot.py) — дефолт OFF ===
    # Супроводжує ВІДКРИТУ позицію по РЕАЛЬНИХ обʼєктах графіка: тягне стоп за
    # структурою (екстремум дилінг-діапазону) і фіксує результат на цілі —
    # найдальшому змістовному пулі ліквідності / свінгу / POC попереду руху.
    # Не таймер і не фіксований відсоток: рішення завжди можна звірити з тим,
    # що видно на графіку, а причина пишеться в 🧾 Лог людською мовою.
    'pilot_enabled': False,
    'pilot_swing_tf': '',            # порожньо = swing_hl_timeframe сканера
    'pilot_poc_hours': 72,
    'pilot_min_target_dist_pct': 0.30,
    'pilot_max_target_dist_pct': 15.0,
    'pilot_target_tol_pct': 0.05,
    'pilot_stop_buf_pct': 0.10,
    'pilot_be_at_r': 1.0,
    'pilot_be_lock_pct': 0.05,
    # 🎯 Автозаповнення TP-1/TP-2 з обʼєктів графіка. УВІМКНЕНО разом із самим
    # пілотом: пілот без TP — це половина роботи (він рахує ціль, але не
    # виставляє рівень, і поля лишаються порожні).
    #   TP-1 — найближча змістовна перепона: закриває `pilot_tp1_close_pct`% позиції.
    #   TP-2 — головна ціль: повний вихід.
    'pilot_autofill_tp': False,
    'pilot_tp1_close_pct': 50,
    # 🧲 TP-2 = НАЙБІЛЬШИЙ МАГНІТ драбини ліквідності (вимога користувача).
    # Магніт стає ЦІЛЛЮ УГОДИ, а не просто рівнем: інакше автопілот закрив би
    # позицію на СВОЇЙ (ближчій) цілі і TP-2 ніколи б не спрацював —
    # декоративний рівень. TP-1 лишається тим, що рахує автопілот
    # (найсильніший обʼєкт у вікні шляху між входом і TP-2).
    # Біржа/глибина історії беруться з налаштувань сканера
    # (`liq_filter_exchange`/`liq_filter_bars`) — одне місце налаштування.
    # Магніт недоступний/не годиться → мовчки лишається стара поведінка
    # (ціль автопілота), угода НЕ лишається без рівнів.
    'pilot_tp2_from_magnet': False,
    # ⚖️ Переводити SL у беззбиток (+ комісії) при спрацюванні TP-1.
    # ВИМКНЕНО за замовчуванням: рішення про ризик — за користувачем, а
    # беззбитковий стоп після часткової фіксації нерідко вибиває позицію
    # на звичайному відкаті до входу.
    'tp1_move_to_be': False,
    # 🔄 ПРОТИЛЕЖНИЙ СИГНАЛ ПРИ ВІДКРИТІЙ УГОДІ — ставити в чергу, а не губити.
    # Кейс ARBUSDT (31.08): о 15:02 прийшов LONG, який пройшов УСІ фільтри
    # (OB✓ · Прогноз 1H+4H✓ · Decision 82%✓), але бот тримав збитковий SHORT і
    # «Reverse on opposite signal» був вимкнений — сигнал просто ЗНИК. Бот
    # досидів у шорті до стопа −8.58%, а рух пішов у бік того LONG.
    # УВІМКНЕНО: такий сигнал іде в Чергу-4 і чекає закриття позиції.
    'queue_opposite_signal': True,
    'pilot_tp_min_gap_pct': 0.40,
    # 🎯 ДЕ ШУКАТИ TP-1 — вікно у % ШЛЯХУ від входу до TP-2 (не у % ціни!).
    # ⚠️ Ці три параметри ІСНУВАЛИ в алгоритмі (`trade_pilot.DEFAULTS`), але не
    # мали ключа в налаштуваннях — `cfg` збирається з `pilot_*`-ключів, яких тут
    # не було, тож вікно було ЗАМУРОВАНЕ на 30/75/50 і змінити його з UI було
    # неможливо. Кейс WIFUSDT (08.09): ціль +2.23%, вікно 30-75% = смуга шириною
    # ~1% — жоден обʼєкт графіка туди не потрапив, і TP-1 щоразу ставав
    # похідним «50% шляху». Тепер вікно і фолбек — налаштовні.
    'pilot_tp1_min_path_pct': 30.0,
    'pilot_tp1_max_path_pct': 75.0,
    # Похідний рівень, коли обʼєкта у вікні немає. 0 = НЕ ставити TP-1 узагалі
    # (працюємо одним TP-2) — це коректний стан, а не помилка.
    'pilot_tp1_fallback_path_pct': 50.0,
    # 💧 TP-1 З ДРАБИНИ ЛІКВІДНОСТІ (вимога 09.09): «🎯 Автопілот не підходить,
    # став значення із 💧 Ліквідність — щось із середину між 🧲 магнітом і
    # поточною ціною». УВІМК → TP-1 = сходинка драбини, найближча до середини
    # шляху; ВИМК → повертається попередній ланцюг (обʼєкт автопілота).
    # ⚠️ НОВИЙ ключ, тож `merged.update(stored)` віддає саме цей дефолт —
    # міграція (як `pilot_autofill_migrated_v1`) тут НЕ потрібна.
    'pilot_tp1_from_liquidity': False,
    'pilot_tp1_liq_mid_pct': 50.0,
    # Службова позначка одноразової міграції тумблера автозаповнення (див.
    # `_load_settings`). НЕ показується в UI, лише щоб міграція спрацювала раз.
    'pilot_autofill_migrated_v1': False,
    
    # === Test mode (paper trading for exit-rule validation) ===
    # When ON: signals create "shadow" positions tracked in memory only.
    # No Bybit orders. Exit rules still evaluate and send Telegram alerts
    # so the user can validate strategy behavior without real risk.
    # Real positions (when TM enabled=True) take precedence over shadow.
    'test_mode': False,
    # 🧪 ПАРАЛЕЛЬНІ КНИГИ (вимога 14.12): тестова угода відкривається ЗАВЖДИ (з
    # Test Mode), а коли доступна реальна — паралельно відкривається й вона.
    # Реальна — в ПРІОРИТЕТІ: відкривається першою, а її закриття закриває й
    # паперового «близнюка» з тією самою причиною.
    'paper_always': True,
    # ⚖ ГОЛОВНИЙ БАНЕР БЕЗ НАПРЯМКУ (вимога 16.12): УВІМК → поки спільний
    # банер VSV Forecast у «⚖ РІВНОВАГА» / «⚖ НАКОПИЧЕННЯ», жодна
    # автоматична угода не відкривається (✋ ручне — рішення людини).
    'banner_flat_block': False,   # 28.12: дефолт ВИМК; діє лише на угоди двох Пружин
    'banner_flat_off_v1': False,
    # 🧭 20.12: ворота «щонайменше N банерів за угодою» (8 банерів VSV + VSV Forecast
    # ×3 + Decision Center + прогноз 1H / 4H на момент відкриття). 0 = вимкнено —
    # поки лише статистика («🧭 Банери на відкритті угод», розклад за кількістю).
    'min_banners_with': 0,

    # === Global directional gates ===
    # Master toggles that gate ALL position opens — real and shadow alike —
    # regardless of signal source (SMC, manual UI, future webhooks).
    # Closures/exits/reverses still run normally; only the OPEN step is
    # blocked. Both default ON so behavior is unchanged after upgrade.
    # The UI exposes these as two prominent buttons at the top of Smart
    # Money so the operator can flip them quickly without scrolling
    # through settings.
    'allow_long_entries': True,
    'allow_short_entries': True,

    # === Per-trade time-series log ===
    # When ON, every open position (real + test) is sampled every
    # trade_log_interval_sec (price / PnL% / ММ / exhaustion). The series is
    # carried into the closed-trade record so its full history can be charted
    # by clicking the closed trade.
    'trade_log_enabled': False,
    # 20s (not 60s) → denser samples so the trade chart pinpoints the turn (CTR
    # crossover reset, price peak, profit↔loss flip) much more precisely. Monitor
    # cadence is 10s, so 20s is safe; TRADE_LOG_MAX (5000) still covers ~27h.
    'trade_log_interval_sec': 60,
    # Decision Center TRAJECTORY sampling cadence (heavier than a price sample →
    # coarser). Captured into the trade history so we can replay how the verdict
    # evolved. Min 60s enforced in code.
    'trade_log_decision_interval_sec': 180,

    # === Fuel Auto-Filter confirmation gate ===
    # When ON, a trade is only opened if the SAME coin with the SAME direction
    # is currently present in the ❤️ Fuel Auto-Filter table (i.e. its fuel has
    # held for the configured threshold). If the coin+direction is NOT in the
    # FF table, the open is IGNORED. This makes FF a mandatory confirmation
    # for every entry. Default ON.
    'require_fuel_confirm': False,

    # === Telegram notification toggles ===
    # Independently control Telegram alerts for real positions vs paper trades.
    # SMC scanner always sends its own signal alerts — these toggles control
    # the EXTRA alerts from Trade Manager about position lifecycle.
    'telegram_alerts': False,        # real position open/close/partial
    'test_telegram_alerts': False,   # paper [TEST] open/close
    
    # === Bybit Position Reconciliation Interval ===
    # How often (in seconds) to sync TM's view with actual Bybit positions:
    #   - Adopt positions opened manually on Bybit / leftover from prior runs
    #   - Detect external closes (manual close, Bybit-side SL/TP, liquidation)
    # Rounded internally to the nearest multiple of monitor tick (10s).
    # Recommended: 10-15s. Min 5s (rounded up to 10s), Max 300s.
    # Bybit rate limit on get_positions is 5-10 req/s on UID; at 10s interval
    # we use ~0.1 req/s, very safe.
    'reconcile_interval_secs': 10,
    # 🕒 Кулдаун повторного входу (хв): після закриття монети НЕ відкривати її
    #   знову протягом N хв — щоб не було re-entry churn (монета «перевідкривається»
    #   одразу після trail-TP і виглядає як «не закривається»). 0 = вимкнено.
    'reentry_cooldown_min': 10,

    # === Trade archive (ML training dataset) ===
    # When ON, every closed trade is also written to the long-term trade
    # archive (for ML training / analytics), in addition to the capped
    # Recent Closed list. Read in _finalize/close via settings['archive_trades'].
    # MUST live here so update_settings() whitelists it and it persists —
    # otherwise the /api/trade-archive/toggle write is silently dropped.
    # Default ON: keeps EVERY closed trade permanently in the DB archive so the
    # in-memory rolling list (CLOSED_TRADES_LIMIT) can stay small without losing
    # history — «всі зберігаємо», але без роздування RAM.
    'archive_trades': True,

    # === BOS-N partial closes (after CHoCH+BOS opening) ===
    # The opening trade counts the entry-BOS as #1.
    # Subsequent same-direction BOS events are #2, #3, #4...
    'use_bos_partials': False,
    'bos_2_close_pct': 0,           # close 70% on BOS-2
    'bos_3_close_pct': 0,            # close additional 0% on BOS-3 (off by default)
    'bos_4_close_pct': 0,
    'trailing_after_bos_2': False,    # auto-activate trailing after BOS-2 partial
    
    # === Position Health Score (advisory rule-based AI) ===
    # An expert system that aggregates HTF / Forecast 1H / CTR / LTF
    # structure / PnL momentum / time-decay into a single -100..+100 score.
    # The score is informational ONLY in this iteration — it is shown in the
    # UI and Telegram, but does NOT close positions automatically. Users
    # who want auto-close based on the score can wire that in later by
    # promoting `health_score_action` from 'advise' to 'close'.
    'health_score_enabled': True,
    'health_score_preset': 'balanced',     # 'aggressive' | 'balanced' | 'conservative'
    # Per-component weight overrides. Empty dict = use evaluator defaults.
    # Slider UI in Smart Money page populates these. Each value is a positive
    # number representing the maximum points that component can contribute.
    'health_score_weights': {
        'weight_htf_alignment': 25.0,
        'weight_forecast_1h': 14.0,
        'weight_forecast_4h': 18.0,
        'weight_ltf_choch': 25.0,
        'weight_ltf_bos': 12.0,
        'weight_ctr_alignment': 15.0,
        'weight_ctr_zone': 10.0,
        'weight_pnl_momentum': 10.0,
        'weight_time_decay': 10.0,
    },
    # If non-null, overrides the threshold from the preset. Used when the
    # user fine-tunes from the UI without picking a different preset.
    'health_score_threshold_override': None,
    
    # === Entry Score (advisory rule-based AI for position OPENING) ===
    # Mirror image of Health Score but for the "should we open this?"
    # decision. Score is in [-100, +100] like exit, but threshold is
    # POSITIVE (we want a signal good enough to act on, e.g. +30).
    # Like exit, this is ADVISORY in this iteration: shown in Telegram
    # OPEN messages and stored on the position so UI can show the snapshot.
    # Does NOT block opens — user explicitly chose advisory mode.
    'entry_score_enabled': True,
    'entry_score_preset': 'balanced',
    'entry_score_weights': {
        'weight_htf_alignment': 25.0,
        'weight_forecast_1h': 12.0,
        'weight_forecast_4h': 15.0,
        'weight_ctr_alignment': 15.0,
        'weight_ctr_zone': 10.0,
        'weight_choch_freshness': 12.0,
        'weight_pivot_proximity': 12.0,
        'weight_pd_zone': 15.0,
        'weight_volume_confirmation': 8.0,
        'weight_atr_health': 8.0,
    },
    'entry_score_threshold_override': None,
}


# Per-position state (in memory + persisted as dict)
def _new_position(symbol, side, entry_price, qty, sl_price, tp_price, order_id, opened_by):
    return {
        'symbol': symbol,
        'side': side,                    # 'LONG' | 'SHORT'
        'entry_price': float(entry_price),
        'qty': float(qty),
        'remaining_qty': float(qty),     # decreases on partial closes
        'sl_price': float(sl_price) if sl_price else None,
        'tp_price': float(tp_price) if tp_price else None,
        'opened_at': time.time(),
        'opened_by': opened_by,          # 'choch_bos' | 'choch'
        'order_id': order_id,
        # Tracking
        'be_moved': False,
        'trailing_active': False,
        'trailing_peak': float(entry_price),  # high-water mark for LONG; low for SHORT
        # Marker — set by on_bos_event when BOS-2 hook activates trailing.
        # _update_trailing checks this so that BOS-2 trailing works even
        # when the global use_trailing toggle is off. Default False means
        # legacy positions loaded before this field existed continue to
        # behave as if trailing is purely global-toggle controlled.
        'trailing_via_bos2': False,
        'partial_closes_done': [],       # ['bos_2', 'bos_3', ...]
        'bos_count_since_entry': 1,      # the opening BOS itself counts as #1
    }



_SL_TF_RE = None


def sl_tf_tag(label, tf=None) -> str:
    """🏷 Таймфрейм, з якого взято Manual SL, — для бейджа праворуч від поля.

    ЄДИНЕ правило (вимога 24.09). `tf` — явний TF від викликача (пріоритет);
    інакше TF шукається в людському підписі джерела («1H OB (1h)» → «1H»,
    «Volumized OB 15m» → «15M»). Рівень «% від входу» — не блок, а гарантія
    стопа, тож позначка «%». Нічого не знайшли → '' (TF не вигадуємо).
    """
    global _SL_TF_RE
    import re as _re
    if _SL_TF_RE is None:
        _SL_TF_RE = _re.compile(r'(?<![\w.])(\d{1,3})\s*([mhdw])(?![\w])', _re.I)
    if tf:
        m = _SL_TF_RE.search(str(tf))
        if m:
            return f"{m.group(1)}{m.group(2).upper()}"
    lbl = str(label or '')
    if 'від входу' in lbl:
        return '%'
    m = _SL_TF_RE.search(lbl)
    return f"{m.group(1)}{m.group(2).upper()}" if m else ''


def manual_objective(side, entry, level, label='Manual TP (вручну)'):
    """🎯 Ціль автопілота з РУЧНОГО рівня → dict або None. ЧИСТА функція.

    Форма та сама, що в обʼєктів графіка (`price`/`kind`/`label`/`dist_pct`),
    тож прогрес, R і колонка читають її без окремих гілок. Рівень мусить
    лежати ПОПЕРЕДУ входу в бік угоди, інакше ціллю він бути не може.
    """
    try:
        e = float(entry)
        lv = float(level)
    except (TypeError, ValueError):
        return None
    if e <= 0 or lv <= 0 or side not in ('LONG', 'SHORT'):
        return None
    if (side == 'LONG' and lv <= e) or (side == 'SHORT' and lv >= e):
        return None
    return {'price': lv, 'kind': 'manual', 'label': label,
            'dist_pct': round(abs(lv - e) / e * 100.0, 2)}


def forced_book(book) -> Optional[str]:
    """ЧИСТА: ✋ явний вибір книги людиною → 'real' | 'paper' | None (авто)."""
    b = str(book or '').lower().strip()
    return b if b in ('real', 'paper') else None


# 🧠 Причини професійного виходу ШІ (`professional_ai.manage_position`).
PRO_EXIT_REASON_UA = {
    'professional_invalidation': 'зламано стоп сценарію (ATR/структура на вході)',
    'professional_target': 'досягнуто ціль плану (2.2R)',
    'professional_reversal': 'підтверджений розворот 15m/1h',
    'professional_profit_giveback': 'віддача прибутку від піку',
    'professional_time_stop': 'сценарій не реалізувався за 8 год',
}


# 🤖 Фірмовий маркер ШІ в Telegram (22.11). Картинку в текст повідомлення
# Telegram не вставляє, тож угоди ШІ позначаються текстовим маркером.
AI_TG_MARK = '🤖 <b>VSV·AI</b>'


def ai_tg_line(pos) -> str:
    """Рядок-маркер для повідомлення про угоду ШІ, '' для решти угод."""
    try:
        if TradeManager._ai_owned(pos or {}):
            sc = (pos or {}).get('ai_scenario_name') or (pos or {}).get('ai_scenario') or ''
            cf = (pos or {}).get('ai_conf')
            return (AI_TG_MARK + (f' · {sc}' if sc else '')
                    + (f' · 🎯 впевненість {cf}%' if cf is not None else '') + '\n')
    except Exception:
        pass
    return ''


# 14.12: мінімальна вартість ордера Bybit linear (USDT), коли біржа не віддала
MIN_ORDER_USD = 5.0
LOT_FIT_MAX_OVER = 1.5   # підтягувати до мінімуму не більше ніж +50% від задуманого


def lot_fit_min(qty: float, price: float, step: float, min_qty: float = 0.0,
                min_notional: float = MIN_ORDER_USD,
                max_over: float = LOT_FIT_MAX_OVER):
    """ЧИСТА: кількість, кратна кроку лоту, що проходить мінімуми біржі.

    Округлення ВНИЗ (без перевищення суми); якщо результат < minOrderQty або
    вартість < minNotional — мінімальна кратна кількість, що проходить обидва
    мінімуми, але лише коли вона ≤ задуманого × max_over. Інакше (0, причина).
    """
    import math
    try:
        qty = float(qty); price = float(price); step = float(step)
    except (TypeError, ValueError):
        return 0.0, 'немає ціни / кроку лоту'
    if qty <= 0 or price <= 0 or step <= 0:
        return 0.0, 'немає ціни / кроку лоту'
    dec = len(('%.10f' % step).rstrip('0').rstrip('.').partition('.')[2])
    fl = round(math.floor((qty + step * 1e-9) / step) * step, dec)
    mn = float(min_notional or 0)
    mq = float(min_qty or 0)
    if fl > 0 and fl >= mq and fl * price >= mn - 1e-9:
        return fl, ''
    need = max(mq, (mn / price) if mn > 0 else 0.0, step)
    up = round(math.ceil((need - step * 1e-9) / step) * step, dec)
    if up * price <= qty * price * max_over + 1e-9:
        return up, ''
    return 0.0, (f'сума угоди ${qty * price:.2f} нижча за мінімум біржі '
                 f'(${max(mn, mq * price):.2f}) — збільште розмір угоди')

# ↩ 15.12: поля Manual TP, які зберігає «бот контролює» на випадок повернення тумблера
def hand_over_levels(pos: Dict, src: str) -> List[str]:
    """🤖 24.12: ЄДИНЕ правило передачі керування рівнями угоди (ЧИСТА над dict).
    src='auto' — бот контролює: позначки Manual SL / TP-1 / TP-2 → `auto`
    («🤖 передано боту»), знімаються заборони людини (`sl_cleared_by_user`,
    `pilot_tp_cleared`), тож автоматичні шляхи далі змінюють рівні.
    src='user' — назад до ручного: рівні, що стоять, знову позначені як людини.
    → список переданих рівнів."""
    moved = []
    for k, lbl in (('manual_sl', 'SL'), ('manual_tp1', 'TP-1'), ('manual_tp', 'TP-2')):
        if not pos.get(k):
            continue
        if pos.get(k + '_src') != src:
            moved.append(lbl)
        pos[k + '_src'] = src
        pos[k + '_by'] = ('🤖 передано боту' if src == 'auto' else '✏️ ручне керування')
    if src == 'auto':
        pos.pop('sl_cleared_by_user', None)
        pos.pop('pilot_tp_cleared', None)
    return moved


TP_SAVE_KEYS = ('manual_tp1', 'manual_tp', 'manual_tp1_src', 'manual_tp1_by',
                'manual_tp_src', 'manual_tp_by')



# ── 💱 Forex і метали (21.12, ЗАМІЩУЄ акції): лише тестова книга, лише сесія ринку ──
STOCK_LOT = (0.001, 0.001)        # дробові одиниці пари / унції металу (paper)


def _stock_mod():
    try:
        from detection import stock_market as m
    except Exception:
        try:
            import stock_market as m
        except Exception:
            return None
    return m


def stock_guard(symbol, book, need_open=True):
    """ЧИСТА-обгортка: причина, чому угоду по Forex / металу НЕ відкрити, або ''.
    Реальної біржі немає → лише paper; P&L рахується в доларах → лише пари з
    котируванням у USD; ринок закритий (вихідні, перерва металів, свято) → не
    відкриваємо за застиглою ціною. Стан — за РОЗКЛАДОМ сесій (`session_state`)."""
    m = _stock_mod()
    if m is None or not m.is_stock(symbol):
        return ''
    if book == 'real':
        return f'{symbol}: Forex / метали / індекси — лише тестові угоди (реальної біржі немає)'
    # 21.12 (ЗАМІЩУЄ «лише котирування в USD»): P&L у доларах для будь-якої
    # валюти котирування дає ТА САМА арифметика paper — кількість =
    # нотіонал $ / ціна, тож P&L $ = кількість × Δціни = нотіонал × Δ/ціна
    # (валютний курс за час угоди вважається сталим — похибка мала).
    if need_open:
        st = m.session_state(symbol)
        if st.get('state') == 'closed':
            _ex = st.get('kind') in ('xetra', 'lse', 'paris')
            why = ('свято' if st.get('holiday') else 'вихідні' if st.get('weekend')
                   else 'поза годинами біржі' if _ex
                   else 'щоденна перерва 17:00–18:00 Нью-Йорк')
            return f'{symbol}: ринок закритий ({why}) — угоду відкрити неможливо'
        q = m.quote(symbol)
        if q is None:
            return f'{symbol}: немає котирування ({m.quote_err(symbol) or m.SRC})'
    return ''

def lv_open_note(pos, now=None):
    """📌 ЧИСТА (30.12): ПЕРШІ рівні угоди — ті, з якими її відкрито / вперше
    поставлено (SL · TP-1 · TP-2). Пізніший трейл, беззбиток чи ручна зміна їх
    не перезаписують — графік угоди на інфосайті малює саме їх.
    → True, коли щось додано (змінений запис позиції)."""
    if not isinstance(pos, dict):
        return False
    lv = pos.get('lv_open')
    if not isinstance(lv, dict):
        lv = {}
    ch = False

    def _num(*keys):
        for k in keys:
            try:
                v = float(pos.get(k) or 0)
            except (TypeError, ValueError):
                v = 0.0
            if v > 0:
                return v
        return None
    for key, srcs in (('sl', ('manual_sl', 'sl_price')),
                      ('tp1', ('manual_tp1',)),
                      ('tp2', ('manual_tp', 'tp_price'))):
        if lv.get(key):
            continue
        v = _num(*srcs)
        if v is not None:
            lv[key] = v
            lv[key + '_t'] = float(now if now is not None else time.time())
            ch = True
    if ch:
        pos['lv_open'] = lv
    return ch


class TradeManager:

    # 👤 Власник екземпляра (вимога 24.11: «Trade Manager має працювати окремо
    # під кожного користувача»). None = Trade Manager БОТА (ключі адміністратора).
    # Екземпляр користувача — `detection/user_tm.UserTradeManager`: свої ключі,
    # свої налаштування, свої угоди, свій лог і свій Telegram; черг ❤️ Fuel
    # Filter, ШІ і спільного логу бота він НЕ чіпає.
    owner_uid = None
    _owner_tag = ''
    _log_sink = None

    def _mirror_emit(self, kind: str, rec: Dict, is_paper: bool) -> None:
        """🪞 Угода БОТА відкрилась / закрилась → особисті TM користувачів із
        увімкненим «дзеркалом» повторюють її на СВОЇХ рахунках (24.11). TM
        користувача сам нічого не транслює."""
        if self.owner_uid or not rec:
            return
        try:
            import sys
            m = sys.modules.get('detection.user_tm')
            if m is not None:
                m.mirror_event(kind, dict(rec), bool(is_paper))
        except Exception as e:
            print(f"[TM] mirror emit: {e}")

    def _scoped(self, fn):
        """Ціль потоку в лозі ВЛАСНИКА (бот — без змін)."""
        if self._log_sink is None:
            return fn
        from detection.activity_log import scoped
        return scoped(self._log_sink, fn)
    
    def __init__(self, db=None, notifier=None, bybit=None, scanner=None):
        self.db = db
        self.notifier = notifier
        self.bybit = bybit
        self.scanner = scanner   # SMC scanner reference (for tradeable list, HTF state)
        
        self._lock = threading.RLock()
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        # In-memory state
        self._settings = self._load_settings()
        self._positions: Dict[str, Dict] = {}     # symbol → position dict
        # 🔒 Монети, які бот ЗАРАЗ відкриває (ордер пішов, позиція ще не в книзі).
        # Звірка з біржею їх НЕ «адоптує» як зовнішні (кейс ORDIUSDT 29.10).
        self._opening: Dict[str, float] = {}
        self._closed_trades: List[Dict] = []

        # Live exchange-truth snapshot of open positions, keyed by symbol.
        # Populated from Bybit on every reconcile tick (and refreshed on-demand
        # by get_state when stale). Holds the EXACT exchange values — avgPrice,
        # markPrice, unrealisedPnl, size, leverage, liqPrice — so the UI shows
        # reality instead of our own approximation. {symbol: {...}} + timestamp.
        self._live_positions: Dict[str, Dict] = {}
        self._live_positions_at: float = 0.0
        # Throttle for on-demand refresh from get_state so frequent UI polls
        # don't hammer the Bybit API. Refresh at most once per this interval.
        self._live_refresh_min_interval: float = 3.0

        # Shadow (paper) positions — tracked when test_mode=True even if TM is
        # disabled. Used to validate exit rules without real Bybit orders.
        self._shadow_positions: Dict[str, Dict] = {}
        self._shadow_closed: List[Dict] = []
        # 🕒 {symbol: ts останнього закриття} — для кулдауну повторного входу.
        self._last_close_at: Dict[str, float] = {}
        
        # Per-position state for the Health Score evaluator. Keyed by symbol,
        # parallel to _positions / _shadow_positions. Tracks runtime stats
        # that are NOT persisted in the position dict itself (so we don't
        # bloat the canonical position record):
        #   peak_pnl_pct: highest PnL the position has reached
        #   bos_with_count / bos_against_count: BOS events since open
        #   last_choch_after_open: latest CHoCH event observed AFTER open
        # When a position closes, its entry is removed from these dicts.
        self._pos_state: Dict[str, Dict] = {}
        # 🧱 Opposite OB Exit: {symbol: {'key','bar_time'}} — який OB стояв на
        # ТФ виходу в момент ВІДКРИТТЯ угоди. Правило спрацьовує лише коли
        # з'явився НОВІШИЙ протилежний блок, а не на блоці, що вже там висів.
        self._opp_ob_base: Dict[str, Dict] = {}
        # 🔮/🧠/🧮 Анти-флуд перевірки правил виходу в моніторі: {SYMBOL|R|S: ts}.
        # ⚠️ Ключ несе КНИГУ (`_exit_key`), а не лише символ: по одній монеті
        # можуть одночасно стояти РЕАЛЬНА і ПАПЕРОВА позиції, і спільний ключ
        # означав би, що перевірку з'їдає та книга, чий монітор устиг першим, —
        # друга лишалась би без правил виходу (той самий клас помилки, що вже
        # ловили на `_pilot_at` у кейсі TRXUSDT).
        self._signal_exit_at: Dict[str, float] = {}
        # 🧮 «VSV LiQ без напрямку» — З ЯКОГО МОМЕНТУ стан тримається,
        # {SYMBOL: ts}. Ключ САМЕ символьний: VSV — показник монети, він
        # однаковий для обох книг. Потрібен для `mm_flat_exit_confirm_sec`.
        self._mm_flat_since: Dict[str, float] = {}
        # 🔄 «VSV LiQ РОЗВЕРНУВСЯ ПРОТИ» — свій, ОКРЕМИЙ відлік (20.09).
        # Спільний із ⚖ був би помилкою: перехід «рівновага → проти» скинув би
        # витримку одного стану в іншого, і закриття сталось би не тоді, коли
        # його чекають. Ключ теж символьний — VSV однаковий для обох книг.
        self._mm_against_since: Dict[str, float] = {}
        # 🎯 Автопілот угоди: тротл перевірки + останнє рішення (для UI).
        self._pilot_at: Dict[str, float] = {}
        # 🧬 Походження угоди, передане Fuel Filter-ом ПЕРЕД відкриттям.
        # Кладеться на позицію і друкується в тому самому рядку «Відкрито», щоб
        # відповідь «звідки взялась угода» не могла загубитись окремим записом.
        self._pending_origin: Dict[str, str] = {}
        # 🎯 Ціль, за якою гейт за R пропустив угоду (див. set_pending_objective).
        self._pending_objective: Dict[str, Dict] = {}
        self._pilot_state: Dict[str, Dict] = {}
        self._shadow_pos_state: Dict[str, Dict] = {}
        # SMC Hold-Confidence cache: {symbol: (ts, result)}. Recomputed at
        # most once per HOLD_SCORE_TTL to keep /api/tm/state (polled ~5s)
        # cheap, since each score runs a full SMC analysis on klines.
        self._hold_cache: Dict[str, tuple] = {}
        
        self._load_positions()
        self._load_closed_trades()
        self._load_shadow_positions()
        self._load_shadow_closed()
        
        # Initialize evaluator state for any positions we restored from DB.
        # CRITICAL: seed the peak_pnl_pct from what the trade already reached
        # BEFORE the restart — from the position's own persisted field and its
        # recorded history samples. Otherwise a restart (Render sleep/wake) would
        # reset the peak to 0, and the 🤖 soft trailing-TP would fail to
        # re-activate for a trade that had already peaked (it would then fall all
        # the way to the soft SL). This keeps the live trailing consistent with
        # the chart across restarts.
        for sym, pos in self._positions.items():
            st = self._fresh_pos_state()
            st['peak_pnl_pct'] = self._history_peak(pos)
            self._pos_state[sym] = st
        for sym, pos in self._shadow_positions.items():
            st = self._fresh_pos_state()
            st['peak_pnl_pct'] = self._history_peak(pos)
            self._shadow_pos_state[sym] = st
        
        # Stats
        self._tick_count = 0
        self._errors = 0
    
    # ============================================================
    # Persistence
    # ============================================================
    
    def _fresh_settings(self) -> Dict:
        """Дефолти для ЧИСТОЇ установки: мігрувати нічого, позначку одразу
        ставимо — інакше міграція нижче спрацювала б на другому старті й
        перекрила б вибір, який користувач уже встиг зробити."""
        cfg = DEFAULT_SETTINGS.copy()
        cfg['pilot_autofill_migrated_v1'] = True
        cfg['paper_pct_migrated_v1'] = True
        cfg['fee_pct_migrated_v1'] = True
        cfg['banner_flat_off_v1'] = True
        return cfg

    def _load_settings(self) -> Dict:
        if not self.db:
            return self._fresh_settings()
        try:
            stored = self.db.get_setting(DB_KEY_TM_SETTINGS, None)
            if isinstance(stored, dict):
                merged = DEFAULT_SETTINGS.copy()
                merged.update(stored)
                # ⚠️ ЗМІНА ДЕФОЛТУ САМА ПО СОБІ НІЧОГО НЕ РОБИТЬ: збережений
                # блоб перекриває його (`merged.update(stored)`). Сторінка
                # налаштувань шле УСІ ключі разом, тож `pilot_autofill_tp:false`
                # осів у БД ще з часів, коли тумблер був вимкнений дефолтом — і
                # автозаповнення TP лишалось мертвим попри новий дефолт.
                # ОДНОРАЗОВА міграція вмикає його один раз; далі поважаємо вибір
                # користувача. (Той самий прийом, що `interval_migrated_v2`.)
                # 🧪 Плече paper — новий ключ: переносимо РЕАЛЬНЕ плече, щоб
                # чинний розрахунок paper не змінився мовчки.
                if 'paper_leverage' not in stored and stored.get('leverage'):
                    merged['paper_leverage'] = stored.get('leverage')
                # 🧪 08.11: розмір paper — % депозиту (деф. 3%). Збережений
                # блоб тримає 'fixed' (сторінка шле всі ключі), тож разово
                # переводимо на 'pct'; 'risk' (свідомий вибір) не чіпаємо.
                if not merged.get('paper_pct_migrated_v1'):
                    if merged.get('paper_sizing_mode', 'fixed') == 'fixed':
                        merged['paper_sizing_mode'] = 'pct'
                    merged['paper_pct_migrated_v1'] = True
                    try:
                        self.db.set_setting(DB_KEY_TM_SETTINGS, merged)
                    except Exception:
                        pass
                # 💸 07.12: комісія 0.6% / сторону (у 11× більша за Bybit)
                # перетворювала прибуткову угоду на «збиток» у таблиці — разово
                # ставимо тариф Bybit; далі валідація не пускає > FEE_PCT_MAX.
                # 28.12: «⚖ банер без напрямку → без угод» — разово вимикаємо
                # (аналіз 13–27.12: банер на вході переваги не дав); далі вибір людини.
                if not merged.get('banner_flat_off_v1'):
                    merged['banner_flat_block'] = False
                    merged['banner_flat_off_v1'] = True
                    try:
                        self.db.set_setting(DB_KEY_TM_SETTINGS, merged)
                    except Exception:
                        pass
                if not merged.get('fee_pct_migrated_v1'):
                    try:
                        _f = float(merged.get('paper_fee_pct', FEE_PCT_BYBIT))
                    except (TypeError, ValueError):
                        _f = FEE_PCT_MAX + 1
                    if _f > FEE_PCT_MAX:
                        print(f"[TM] 💸 paper_fee_pct {merged.get('paper_fee_pct')} → {FEE_PCT_BYBIT} (тариф Bybit)")
                        merged['paper_fee_pct'] = FEE_PCT_BYBIT
                    merged['fee_pct_migrated_v1'] = True
                    try:
                        self.db.set_setting(DB_KEY_TM_SETTINGS, merged)
                    except Exception:
                        pass
                if not merged.get('pilot_autofill_migrated_v1'):
                    merged['pilot_autofill_tp'] = True
                    merged['pilot_autofill_migrated_v1'] = True
                    try:
                        self.db.set_setting(DB_KEY_TM_SETTINGS, merged)
                    except Exception:
                        pass
                return merged
        except:
            pass
        return self._fresh_settings()
    
    def _persist_settings(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TM_SETTINGS, self._settings)
            except Exception as e:
                print(f"[TM] Settings persist error: {e}")
    
    def _load_positions(self):
        if not self.db:
            return
        try:
            stored = self.db.get_setting(DB_KEY_TM_POSITIONS, {})
            if isinstance(stored, dict):
                self._positions = stored
                print(f"[TM] Loaded {len(self._positions)} open positions from DB")
        except Exception as e:
            print(f"[TM] Position load error: {e}")
    
    def _persist_positions(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TM_POSITIONS, self._positions)
            except Exception as e:
                print(f"[TM] Position persist error: {e}")
    
    def _load_closed_trades(self):
        if not self.db:
            return
        try:
            stored = self.db.get_setting(DB_KEY_TM_CLOSED, [])
            if isinstance(stored, list):
                self._closed_trades = stored[-CLOSED_TRADES_LIMIT:]
        except:
            pass
    
    def _persist_closed_trades(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TM_CLOSED,
                                     self._closed_trades[-CLOSED_TRADES_LIMIT:])
            except Exception as e:
                print(f"[TM] Closed-trades persist error: {e}")
    
    def export_closed_trades(self) -> Dict:
        """Full trade records (real + paper), CLOSED and currently-OPEN, WITH
        their per-trade history (chronology) — for the 🧾 activity-log analytical
        export, which links each log session to the trade it produced. Open trades
        are included so a freshly-opened position (still running) is linked too,
        not only after it closes. Deep-ish copies under the lock."""
        with self._lock:
            real = [dict(c) for c in self._closed_trades]
            shadow = [dict(c) for c in self._shadow_closed]
            open_real = [dict(p) for p in self._positions.values()]
            open_shadow = [dict(p) for p in self._shadow_positions.values()]
        return {'real': real, 'shadow': shadow,
                'open_real': open_real, 'open_shadow': open_shadow}

    def _load_shadow_positions(self):
        if not self.db:
            return
        try:
            stored = self.db.get_setting(DB_KEY_TM_SHADOW, {})
            if isinstance(stored, dict):
                self._shadow_positions = stored
                if stored:
                    print(f"[TM] Loaded {len(stored)} shadow positions from DB")
        except Exception as e:
            print(f"[TM] Shadow positions load error: {e}")
    
    def _persist_shadow_positions(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TM_SHADOW, self._shadow_positions)
            except Exception as e:
                print(f"[TM] Shadow positions persist error: {e}")
    
    def _load_shadow_closed(self):
        if not self.db:
            return
        try:
            stored = self.db.get_setting(DB_KEY_TM_SHADOW_CLOSED, [])
            if isinstance(stored, list):
                self._shadow_closed = stored[-CLOSED_TRADES_LIMIT:]
                # 💸 07.12: історія з помилковою комісією 0.6% → тариф Bybit.
                _fx = sum(1 for c in self._shadow_closed if paper_closed_fee_fix(c))
                if _fx:
                    print(f"[TM] paper closed: комісію перераховано в {_fx} угодах")
                    self.db.set_setting(DB_KEY_TM_SHADOW_CLOSED, self._shadow_closed)
        except:
            pass
    
    def _persist_shadow_closed(self):
        if self.db:
            try:
                self.db.set_setting(DB_KEY_TM_SHADOW_CLOSED,
                                     self._shadow_closed[-CLOSED_TRADES_LIMIT:])
            except Exception as e:
                print(f"[TM] Shadow closed persist error: {e}")

    # ============================================================
    # Settings API
    # ============================================================
    
    def get_settings(self) -> Dict:
        with self._lock:
            return dict(self._settings)
    
    def update_settings(self, new: Dict) -> Dict:
        with self._lock:
            allowed = list(DEFAULT_SETTINGS.keys())
            for k in allowed:
                if k in new:
                    self._settings[k] = new[k]
            
            # Type coercion / clamping
            self._settings['enabled'] = bool(self._settings.get('enabled', False))
            
            if self._settings.get('sizing_mode') not in ('fixed_usd', 'fixed_pct', 'risk_based'):
                self._settings['sizing_mode'] = 'fixed_usd'
            
            try:
                self._settings['leverage'] = max(1, min(50, int(self._settings.get('leverage', 10))))
            except:
                self._settings['leverage'] = 10

            try:                                   # 🎯 29.12
                self._settings['fixed_risk_pct'] = max(0.1, min(20.0, float(
                    self._settings.get('fixed_risk_pct', FIXED_RISK_PCT) or FIXED_RISK_PCT)))
            except (TypeError, ValueError):
                self._settings['fixed_risk_pct'] = FIXED_RISK_PCT
            # 🧪 Paper risk-based sizing + fees.
            self._settings['paper_risk_enabled'] = bool(self._settings.get('paper_risk_enabled', True))
            try:
                self._settings['paper_cash'] = max(1.0, float(self._settings.get('paper_cash', 100.0) or 100.0))
            except (TypeError, ValueError):
                self._settings['paper_cash'] = 100.0
            try:
                self._settings['paper_risk_pct'] = max(0.01, min(100.0, float(self._settings.get('paper_risk_pct', 3.0) or 3.0)))
            except (TypeError, ValueError):
                self._settings['paper_risk_pct'] = 3.0
            try:
                self._settings['paper_fee_pct'] = max(0.0, min(FEE_PCT_MAX, float(self._settings.get('paper_fee_pct', 0.055) or 0.0)))
            except (TypeError, ValueError):
                self._settings['paper_fee_pct'] = 0.055
            if self._settings.get('paper_sizing_mode') not in ('pct', 'fixed', 'risk'):
                self._settings['paper_sizing_mode'] = 'pct'
            if self._settings.get('paper_xexit') not in ('R', 'P', 'off'):
                self._settings['paper_xexit'] = 'R'
            self._settings['paper_margin_pct'] = paper_margin_pct_of(self._settings)
            try:
                self._settings['paper_deposit'] = max(1.0, min(1e9, float(self._settings.get('paper_deposit', 1000.0) or 1000.0)))
            except (TypeError, ValueError):
                self._settings['paper_deposit'] = 1000.0
            try:
                self._settings['paper_margin_usd'] = max(0.01, min(1e9, float(self._settings.get('paper_margin_usd', 100.0) or 100.0)))
            except (TypeError, ValueError):
                self._settings['paper_margin_usd'] = 100.0
            try:
                self._settings['paper_leverage'] = max(1, min(125, int(float(self._settings.get('paper_leverage', 10) or 10))))
            except (TypeError, ValueError):
                self._settings['paper_leverage'] = 10
            try:
                self._settings['breakeven_fee_pct'] = max(0.0, min(5.0, float(self._settings.get('breakeven_fee_pct', 0.12) or 0.0)))
            except (TypeError, ValueError):
                self._settings['breakeven_fee_pct'] = 0.12

            try:
                self._settings['max_open_positions'] = max(1, min(50, int(self._settings.get('max_open_positions', 10))))
            except:
                self._settings['max_open_positions'] = 10
            try:
                self._settings['min_banners_with'] = max(0, min(14, int(float(self._settings.get('min_banners_with', 0) or 0))))
            except (TypeError, ValueError):
                self._settings['min_banners_with'] = 0

            for k in ['fixed_usd_amount', 'fixed_pct_balance', 'risk_pct_balance',
                      'sl_pct', 'tp_pct', 'time_stop_hours',
                      'sl_vob_buffer_pct',
                      'trailing_activate_pct', 'trailing_distance_pct', 'be_trigger_pct',
                      'be_commission_buffer_pct',
                      'bot_sl_pct', 'bot_tp_pct', 'bot_tp_giveback_pct',
                      'bos_2_close_pct', 'bos_3_close_pct', 'bos_4_close_pct']:
                try:
                    self._settings[k] = float(self._settings.get(k, DEFAULT_SETTINGS.get(k, 0)))
                except:
                    self._settings[k] = float(DEFAULT_SETTINGS.get(k, 0))
            
            # sl_mode — validated string. Unknown → 'pct' (safe fallback).
            if self._settings.get('sl_mode') not in ('pct', 'volumized_ob'):
                self._settings['sl_mode'] = 'pct'
            # sl_vob_buffer_pct — clamp to a sane band. 0 = SL exactly at the
            # OB boundary (risky — slightest wick hits). 5 = a generous 5%
            # past the block. Default 0.2 mirrors the user's earlier ATR-buffer
            # convention used by the LuxAlgo PRO Engine SL output.
            self._settings['sl_vob_buffer_pct'] = max(0.0, min(5.0,
                float(self._settings.get('sl_vob_buffer_pct', 0.2))))
            
            # Reconcile interval — user-tunable Bybit sync cadence. Allowed
            # range [5, 300] seconds. Below 5 = wastes API quota for no benefit
            # (monitor tick is 10s anyway). Above 300 = reaction to manual
            # trades feels laggy. Default 10s = same as monitor tick = perfect
            # responsiveness with ~0.1 req/s API load. Coerced to int.
            try:
                ri = int(float(self._settings.get('reconcile_interval_secs', 10)))
            except (TypeError, ValueError):
                ri = 10
            self._settings['reconcile_interval_secs'] = max(5, min(300, ri))
            try:
                rc = float(self._settings.get('reentry_cooldown_min', 10))
            except (TypeError, ValueError):
                rc = 10.0
            self._settings['reentry_cooldown_min'] = max(0, min(1440, rc))
            # be_commission_buffer_pct — clamp to a sane band. 0 means no
            # buffer (legacy: SL exactly at entry). 1% is the upper bound;
            # anything bigger isn't "fee compensation" anymore, it's a
            # profit lock-in (use trailing for that).
            self._settings['be_commission_buffer_pct'] = max(0.0, min(1.0,
                float(self._settings.get('be_commission_buffer_pct', 0.12))))
            
            for k in ['use_sl', 'use_tp', 'use_reverse_smc', 'use_reverse_signal',
                      'use_htf_flip',
                      'use_time_stop', 'use_trailing', 'use_be',
                      'use_forecast_1h_close', 'use_opposite_ob_exit', 'opp_ob_auto_enabled',
                      'paper_always', 'banner_flat_block', 'fixed_risk_on',
                      'use_forecast_1h_exit', 'use_forecast_4h_exit',
                      'use_decision_exit', 'use_mm_flat_exit',
                      'use_sbr_exit', 'sbr_exit_1h', 'sbr_exit_4h', 'sbr_exit_trail',
                      'use_spring_fired_exit', 'use_exh_exit', 'use_ai_exit',
                      'pilot_enabled',
                      'pilot_autofill_tp', 'pilot_tp2_from_magnet',
                      'tp1_move_to_be',
                      'queue_opposite_signal',
                      'test_mode',
                      'allow_long_entries', 'allow_short_entries',
                      'require_fuel_confirm',
                      'telegram_alerts', 'test_telegram_alerts',
                      'use_bos_partials', 'trailing_after_bos_2',
                      'health_score_enabled',
                      'bot_exit_enabled', 'bot_sl_enabled', 'bot_tp_enabled',
                      'entry_score_enabled', 'use_ctr_reversal_exit']:
                self._settings[k] = bool(self._settings.get(k, False))
            
            try:
                self._settings['signal_exit_min_conf'] = max(
                    0, min(100, int(self._settings.get('signal_exit_min_conf', 0) or 0)))
            except (TypeError, ValueError):
                self._settings['signal_exit_min_conf'] = 0
            _pst = str(self._settings.get('pilot_swing_tf', '') or '').lower()
            self._settings['pilot_swing_tf'] = _pst if _pst in ('15m', '30m', '1h', '4h') else ''
            try:
                self._settings['pilot_tp1_close_pct'] = max(
                    1, min(100, int(self._settings.get('pilot_tp1_close_pct', 50) or 50)))
            except (TypeError, ValueError):
                self._settings['pilot_tp1_close_pct'] = 50
            try:
                self._settings['pilot_tp_min_gap_pct'] = max(
                    0.0, min(20.0, float(self._settings.get('pilot_tp_min_gap_pct', 0.4) or 0.4)))
            except (TypeError, ValueError):
                self._settings['pilot_tp_min_gap_pct'] = 0.4
            try:
                self._settings['pilot_poc_hours'] = max(
                    1, min(720, int(self._settings.get('pilot_poc_hours', 72) or 72)))
            except (TypeError, ValueError):
                self._settings['pilot_poc_hours'] = 72
            # 🎯 Вікно пошуку TP-1 (% ШЛЯХУ до TP-2) + похідний фолбек.
            # ⚠️ `max` не може бути меншим за `min` — інакше вікно порожнє і
            # TP-1 не знайдеться НІКОЛИ, мовчки (виглядало б як «алгоритм не
            # працює»). Зводимо до коректного порядку замість тихої поломки.
            for _k, _d, _hi in (('pilot_tp1_min_path_pct', 30.0, 100.0),
                                ('pilot_tp1_max_path_pct', 75.0, 100.0),
                                ('pilot_tp1_fallback_path_pct', 50.0, 99.0),
                                ('pilot_tp1_liq_mid_pct', 50.0, 100.0)):
                try:
                    self._settings[_k] = max(0.0, min(_hi, float(
                        self._settings.get(_k, _d) if self._settings.get(_k) is not None else _d)))
                except (TypeError, ValueError):
                    self._settings[_k] = _d
            if self._settings['pilot_tp1_max_path_pct'] < self._settings['pilot_tp1_min_path_pct']:
                self._settings['pilot_tp1_max_path_pct'] = self._settings['pilot_tp1_min_path_pct']
            self._settings['pilot_tp1_from_liquidity'] = bool(
                self._settings.get('pilot_tp1_from_liquidity', True))
            _sem = str(self._settings.get('signal_exit_mode', 'or') or 'or').lower()
            self._settings['signal_exit_mode'] = _sem if _sem in ('or', 'and') else 'or'
            _sfd = str(self._settings.get('spring_fired_exit_dir', 'any') or 'any').lower()
            self._settings['spring_fired_exit_dir'] = _sfd if _sfd in self.SPRING_FIRE_DIRS else 'any'
            # 🧮 Вихід по «VSV LiQ»: некоректний режим → дефолт 'flat'
            # (дослівна вимога), а не збій; підтвердження — секунди ≥ 0.
            _mfm = str(self._settings.get('mm_flat_exit_mode', 'flat')
                       or 'flat').lower()
            self._settings['mm_flat_exit_mode'] = (
                _mfm if _mfm in ('flat', 'flat_or_against') else 'flat')
            try:
                self._settings['mm_flat_exit_confirm_sec'] = max(
                    0, int(float(self._settings.get('mm_flat_exit_confirm_sec', 0) or 0)))
            except (TypeError, ValueError):
                self._settings['mm_flat_exit_confirm_sec'] = 0
            try:
                self._settings['mm_against_exit_confirm_sec'] = max(
                    0, int(float(self._settings.get('mm_against_exit_confirm_sec', 60) or 0)))
            except (TypeError, ValueError):
                self._settings['mm_against_exit_confirm_sec'] = 60
            try:
                self._settings['sbr_trail_pct'] = max(0.05, min(10.0, float(
                    self._settings.get('sbr_trail_pct', 0.3) or 0.3)))
            except (TypeError, ValueError):
                self._settings['sbr_trail_pct'] = 0.3
            try:
                self._settings['sbr_trail_charge_min'] = max(0.0, min(100.0, float(
                    self._settings.get('sbr_trail_charge_min', 40) or 0)))
            except (TypeError, ValueError):
                self._settings['sbr_trail_charge_min'] = 40
            for _k, _d, _lo, _hi in (('exh_exit_min', 75, 30.0, 100.0),
                                     ('exh_exit_atr', 0.5, 0.05, 5.0),
                                     ('exh_exit_min_profit', 0.3, 0.0, 10.0)):
                try:
                    self._settings[_k] = max(_lo, min(_hi, float(self._settings.get(_k, _d))))
                except (TypeError, ValueError):
                    self._settings[_k] = _d

            if self._settings.get('ai_exit_mode') not in ('confirmed', 'all'):
                self._settings['ai_exit_mode'] = 'confirmed'
            # opposite_ob_exit_timeframe — validated string, default '15m'
            ALLOWED_EXIT_TFS = ('5m', '15m', '30m', '1h', '4h')
            if self._settings.get('opposite_ob_exit_timeframe') not in ALLOWED_EXIT_TFS:
                self._settings['opposite_ob_exit_timeframe'] = '15m'
            
            # === Health Score validation ===
            preset = self._settings.get('health_score_preset', 'balanced')
            if preset not in ('aggressive', 'balanced', 'conservative'):
                self._settings['health_score_preset'] = 'balanced'
            
            # Threshold override: None or float
            tov = self._settings.get('health_score_threshold_override')
            if tov is None or tov == '':
                self._settings['health_score_threshold_override'] = None
            else:
                try:
                    self._settings['health_score_threshold_override'] = float(tov)
                except (TypeError, ValueError):
                    self._settings['health_score_threshold_override'] = None
            
            # Weights: dict of floats. Sanitize each value, falling back to
            # the default weight when the user supplied something invalid.
            weights = self._settings.get('health_score_weights')
            default_weights = DEFAULT_SETTINGS['health_score_weights']
            if not isinstance(weights, dict):
                weights = {}
            cleaned = {}
            for wkey, default_val in default_weights.items():
                try:
                    val = float(weights.get(wkey, default_val))
                    # Clamp to a reasonable range so a UI slider mishap can't
                    # drive scores into nonsense territory
                    cleaned[wkey] = max(0.0, min(100.0, val))
                except (TypeError, ValueError):
                    cleaned[wkey] = float(default_val)
            self._settings['health_score_weights'] = cleaned
            
            # === Entry Score validation (mirror of Health Score) ===
            preset = self._settings.get('entry_score_preset', 'balanced')
            if preset not in ('aggressive', 'balanced', 'conservative'):
                self._settings['entry_score_preset'] = 'balanced'
            
            tov = self._settings.get('entry_score_threshold_override')
            if tov is None or tov == '':
                self._settings['entry_score_threshold_override'] = None
            else:
                try:
                    self._settings['entry_score_threshold_override'] = float(tov)
                except (TypeError, ValueError):
                    self._settings['entry_score_threshold_override'] = None
            
            entry_weights = self._settings.get('entry_score_weights')
            default_entry_weights = DEFAULT_SETTINGS['entry_score_weights']
            if not isinstance(entry_weights, dict):
                entry_weights = {}
            cleaned_e = {}
            for wkey, default_val in default_entry_weights.items():
                try:
                    val = float(entry_weights.get(wkey, default_val))
                    cleaned_e[wkey] = max(0.0, min(100.0, val))
                except (TypeError, ValueError):
                    cleaned_e[wkey] = float(default_val)
            self._settings['entry_score_weights'] = cleaned_e
            
            self._persist_settings()
            
            # If toggle was just turned ON and not running — start
            if self._settings['enabled'] and not self._running:
                self.start()
            elif not self._settings['enabled'] and self._running:
                # Don't stop monitoring (positions still need management)
                # but new signals will be ignored
                pass
            
            return dict(self._settings)
    
    def is_enabled(self) -> bool:
        return self._settings.get('enabled', False)
    
    def _side_allowed(self, side: str) -> bool:
        """🚦 ГОЛОВНІ КНОПКИ напрямку (Trade Direction). False → цей напрямок
        вимкнено і НІЯКИХ нових входів по ньому немає.

        ⚠️ Читання і самі ключі — ЛИШЕ через `detection/direction_gate.py`
        (ЄДИНЕ джерело). Раніше ті самі два ключі набирались руками в чотирьох
        файлах, і кожне місце перевіряло їх по-своєму — саме так вийшло, що на
        робочій установці кнопки не діяли зовсім.
        """
        from detection import direction_gate as _dg
        return _dg.allows(self._settings, side)

    @staticmethod
    def banner_flat_reason(on: bool, lean, human: bool) -> str:
        """ЧИСТА: причина відмови «⚖ головний банер без напрямку» або ''.
        Діє лише коли тумблер увімкнено, банер має дані і показує FLAT
        (рівновага / накопичення), і відкриття не є ✋ ручним рішенням людини.
        Немає даних (None) → не блокуємо (fail-open)."""
        if not on or human or lean != 'FLAT':
            return ''
        return ('⚖ головний банер VSV Forecast без напрямку '
                '(рівновага / накопичення) — угоди не відкриваємо')

    @staticmethod
    def spring_trade(opened_by) -> bool:
        """ЧИСТА (28.12): угода двох Пружин — відкрив ШІ (сигнали лише з 🌀/🔭)
        або двигун таблиць SPR / XSPR."""
        ob = str(opened_by or '').strip()
        if not ob:
            return False
        if ob.split(' · ', 1)[0].split('→', 1)[0].strip().lower() == 'ai':
            return True
        eng = ob.split('→', 1)[1].strip().split(' ', 1)[0] if '→' in ob else ''
        return eng in ('SPR', 'XSPR')

    def _banner_flat_block(self, opened_by, by_hand: bool) -> str:
        """Вузол тумблера `banner_flat_block` для _open_position/_open_shadow.
        ✋ людина = by_hand і код сигналу 'manual' (термінал, групове, ✋ з
        черги); ШІ / QM, що теж відкривають з by_hand, — автоматика."""
        if not self._settings.get('banner_flat_block', False):
            return ''
        try:
            human = bool(by_hand) and _ob_code(opened_by or '') == 'manual'
        except Exception:
            human = bool(by_hand)
        if human:
            return ''
        # 28.12: лише угоди двох Пружин (ШІ, ✋ з таблиць 🌀/🔭) — решту не чіпаємо.
        if not self.spring_trade(opened_by):
            return ''
        try:
            from detection import spring_banner as _sbn
            lean = _sbn.lean_for('all')
        except Exception:
            lean = None
        return self.banner_flat_reason(True, lean, human)

    # ============================================================
    # Lifecycle
    # ============================================================
    
    def start(self):
        if self._running:
            return
        self._running = True
        self._monitor_thread = threading.Thread(target=self._scoped(self._loop), daemon=True,
                                                name="TradeManager" + (self._owner_tag or ''))
        self._monitor_thread.start()
        print(f"[TM] ✅ Started: enabled={self.is_enabled()}, "
              f"open_positions={len(self._positions)}")
        # Trigger an initial reconcile on a separate thread so start() returns
        # quickly. The first tick will run reconcile too (via the periodic
        # counter at startup → _tick_count == 1 % RECONCILE_EVERY_N_TICKS
        # won't fire on tick 1; but we don't want to wait), so we kick a
        # one-shot async call here.
        threading.Thread(target=self._scoped(self._reconcile_with_bybit),
                          daemon=True, name="TM-InitReconcile").start()
    
    def stop(self):
        self._running = False
    
    def _loop(self):
        print("[TM] 🧵 Monitor thread started")
        time.sleep(INITIAL_DELAY_SECS)
        while self._running:
            try:
                self._tick()
            except Exception as e:
                self._errors += 1
                if self._errors <= 5:
                    print(f"[TM] Tick error: {e}")
            for _ in range(MONITOR_INTERVAL_SECS):
                if not self._running:
                    return
                time.sleep(1)
    
    def _tick(self):
        """Monitor each open position for exit conditions."""
        self._tick_count += 1
        
        # Periodic reconciliation with Bybit so TM picks up positions opened
        # outside it (manual trades, leftover positions, etc.) and detects
        # external closes (manual close, Bybit-side SL/TP fill, liquidation).
        # Interval is user-tunable via settings. Effective N_TICKS is at
        # least 1 (one tick = 10s minimum due to monitor cadence).
        import math
        interval = self._settings.get('reconcile_interval_secs', 10)
        try:
            interval = float(interval)
            if not math.isfinite(interval):
                interval = 10
        except (TypeError, ValueError):
            interval = 10
        # Clamp to allowed range [5, 300] then round to nearest tick multiple
        interval = max(5, min(300, interval))
        n_ticks = max(1, round(interval / MONITOR_INTERVAL_SECS))
        if self._tick_count % n_ticks == 0:
            try:
                self._reconcile_with_bybit()
            except Exception as e:
                if self._errors <= 10:
                    print(f"[TM] Reconcile error: {e}")
                self._errors += 1
            # 🏦 Закриті угоди, по яких біржа ще не віддала запис — дотягуємо.
            self._resync_exchange_closes_bg()
        
        with self._lock:
            symbols = list(self._positions.keys())
            shadow_symbols = list(self._shadow_positions.keys())

        # ⚡ Стрічка цін стереже РІВНО відкриті угоди (обидві книги). Порожній
        # набір → стрічка біржу не смикає.
        try:
            _fd = self._feed()
            if _fd is not None:
                _ws = set(symbols) | set(shadow_symbols)
                _ws |= set(TradeManager._xsh_orph_syms(self))
                try:
                    _fd.watch(_ws, owner=self._owner_tag or 'bot')
                except TypeError:
                    _fd.watch(_ws)
        except Exception:
            pass

        for sym in symbols:
            try:
                self._monitor_position(sym)
            except Exception as e:
                if self._errors <= 10:
                    print(f"[TM] Monitor error {sym}: {e}")
                self._errors += 1
        
        # Shadow positions: only manual SL/TP is tick-driven (other exit
        # rules for shadows still fire from SMC scanner events as before).
        for sym in shadow_symbols:
            try:
                self._monitor_shadow_position(sym)
            except Exception as e:
                if self._errors <= 10:
                    print(f"[TM] Shadow monitor error {sym}: {e}")
                self._errors += 1

        # 🧪 29.12: тінь виходів — угоди, які бот уже закрив, ведемо далі за ціною.
        try:
            TradeManager._xsh_orph_tick(self)
        except Exception as e:
            if self._errors <= 10:
                print(f"[TM] exit-shadow error: {e}")
        # 🪤 30.12: тінь виносу стопу (у фоні — монітор не чекає мережі)
        try:
            _sws = TradeManager._swp_store(self)
            if (time.time() - _sws.get('tick_at', 0) >= TradeManager.SWP_TICK_SEC
                    and not getattr(self, '_swp_busy', False)):
                def _swr(tm=self):
                    try:
                        TradeManager._swp_tick(tm)
                    finally:
                        tm._swp_busy = False
                self._swp_busy = True
                threading.Thread(target=_swr, name='stop-sweep', daemon=True).start()
        except Exception as e:
            if self._errors <= 10:
                print(f"[TM] stop-sweep error: {e}")

        # Per-trade time-series log (optional).
        try:
            self._sample_trade_logs(time.time())
        except Exception as e:
            if self._errors <= 10:
                print(f"[TM] trade-log sample error: {e}")

    def _sample_trade_logs(self, now: float):
        """Зріз {t, price, pnl, manual_sl, manual_tp} кожної відкритої угоди раз
        на trade_log_interval_sec (тумблер `trade_log_enabled`). 16.11: аналітику
        (VSV, CTR, Decision, готовність виходу, ₿, режими) з хронології
        ПРИБРАНО на вимогу — модалка показує лише шапку і «Шлях монети»; ціна і
        PnL лишились для піку / просадки в шапці. Показники для калібровки
        виходів пише 🔬 `_research_tick` (див. detection/trade_research.py)."""
        s = self._settings
        if not s.get('trade_log_enabled', False):
            return
        try:
            interval = int(s.get('trade_log_interval_sec', 60) or 60)
        except (TypeError, ValueError):
            interval = 60
        interval = max(10, interval)
        with self._lock:
            items = list(self._positions.items()) + list(self._shadow_positions.items())
        changed = False
        for sym, pos in items:
            try:
                if (now - float(pos.get('_last_log_at', 0))) < interval:
                    continue
                price = self._get_current_price(sym)
                if not price:
                    continue
                entry = pos.get('entry_price')
                side = pos.get('side')
                if entry and side:
                    pnl = ((price - entry) / entry * 100.0) if side == 'LONG' \
                        else ((entry - price) / entry * 100.0)
                else:
                    pnl = 0.0
                try:
                    _msl = float(pos.get('manual_sl') or 0) or None
                except (TypeError, ValueError):
                    _msl = None
                sample = {'t': int(now), 'price': price, 'pnl': round(pnl, 4),
                          'manual_sl': _msl, 'manual_tp': pos.get('manual_tp')}
                with self._lock:
                    hist = pos.setdefault('history', [])
                    # Базова точка в мить відкриття (PnL=0, ціна=вхід).
                    if not hist and pos.get('opened_at') and entry:
                        hist.append({'t': int(pos['opened_at']), 'price': float(entry),
                                     'pnl': 0.0})
                    hist.append(sample)
                    if len(hist) > TRADE_LOG_MAX:
                        del hist[:len(hist) - TRADE_LOG_MAX]
                    pos['_last_log_at'] = now
                changed = True
            except Exception:
                continue
        if changed:
            self._persist_positions()
            self._persist_shadow_positions()

    def _trade_journey(self, symbol: str, opened_at=None, closed_at=None) -> list:
        """The coin's JOURNEY for the trade modal — the chronological (oldest→
        newest) activity-log events for `symbol` around the trade window: how it
        entered the queue, CTR/Decision checks, the 🎯 recommendation, the open,
        management and the close. Includes a lead-in BEFORE the open so the
        scan/queue phase is visible. Best-effort; [] on any failure."""
        try:
            from detection.activity_log import get_activity_log
            al = get_activity_log()
            rows = al.get(limit=500, symbol=symbol) if al else []   # newest-first
        except Exception:
            return []
        try:
            start = (float(opened_at) - 6 * 3600) if opened_at else 0.0
        except (TypeError, ValueError):
            start = 0.0
        try:
            end = (float(closed_at) + 120) if closed_at else time.time()
        except (TypeError, ValueError):
            end = time.time()
        out = []
        for e in rows:
            t = e.get('t') or 0
            if start and t < start:
                continue
            if t > end:
                continue
            out.append({'t': t, 'event': e.get('event'), 'detail': e.get('detail'),
                        'side': e.get('side'), 'source': e.get('source'),
                        'x': e.get('x')})
        out.reverse()          # oldest → newest for a top-down tree
        return out

    def _journey_full(self, symbol: str, rec: Dict, closed_at=None) -> list:
        """🌿 «Шлях монети» = лог бота + ⚠ аномалії обсягу (від 6 год до входу
        до закриття) + 🔬 події дослідження угоди (💥 вистріл, 🎯 кульмінація,
        рубежі цілі, трейли) + підсумок на закритті. Старі → нові."""
        oa = rec.get('opened_at')
        out = list(self._trade_journey(symbol, oa, closed_at))
        try:
            from detection import vol_anomaly as va
            t0 = (float(oa) - 6 * 3600) if oa else 0.0
            t1 = (float(closed_at) + 120) if closed_at else time.time()
            out += va.journey_events(self._trade_anomalies(symbol, t0, t1),
                                     rec.get('side'), rec.get('entry_price'))
        except Exception:
            pass
        try:
            from detection import quasimodo as _qmm
            out += _qmm.qm_journey(rec.get('qm'))
            if rec.get('qm_trail_at'):
                out.append({'t': float(rec['qm_trail_at']), 'event': 'qm', 'source': 'QM',
                            'side': rec.get('side'), 'detail': '🔱 QM: TP-1 відпрацьовано → трейлінг-стоп ШІ'})
        except Exception:
            pass
        try:
            from detection import trade_research as tr
            out += tr.journey_events(rec.get('research') or {})
            sm = rec.get('research_summary')
            if sm and closed_at:
                out.append({'t': float(closed_at) + 0.5, 'event': 'rsummary',
                            'detail': '', 'side': rec.get('side'), 'source': 'R&D',
                            'x': sm})
        except Exception:
            pass
        out.sort(key=lambda e: float(e.get('t') or 0))
        return out

    def get_trade_history(self, symbol: str, closed_at=None,
                          is_shadow: bool = False) -> Dict:
        """Return the recorded time-series for a trade. Matches a CLOSED trade
        by symbol (+ closed_at if given); falls back to the live OPEN position
        so an in-progress trade can be charted too."""
        symbol = (symbol or '').upper()
        src = self._shadow_closed if is_shadow else self._closed_trades
        with self._lock:
            rows = list(src)
            op = (self._shadow_positions if is_shadow
                  else self._positions).get(symbol)
        best = None
        for c in rows:
            if str(c.get('symbol', '')).upper() != symbol:
                continue
            if closed_at is not None:
                try:
                    if abs(float(c.get('closed_at', 0)) - float(closed_at)) > 2:
                        continue
                except (TypeError, ValueError):
                    continue
            best = c   # keep the last (most recent) match
        # ВІДКРИТА угода (без closed_at) із живою позицією → чартимо САМЕ її власну
        # історію, а не стару ЗАКРИТУ угоду тієї ж монети. Без цього хронологія
        # відкритої угоди «підтягувала» попередню закриту по тому ж символу.
        if closed_at is None and op:
            best = None
        if best is not None:
            _hist = list(best.get('history') or [])
            # Peak must never contradict the plotted samples. Derive it from the
            # SAME series the chart draws, so already-closed records with a stale
            # stored peak (0.00) display the true MFE. Max of stored / samples /
            # final PnL.
            _pcands = []
            _sp = best.get('peak_pnl_pct')
            if _sp is not None:
                _pcands.append(_sp)
            _fp = best.get('pnl_pct')
            if _fp is not None:
                _pcands.append(_fp)
            for _h in _hist:
                _hp = _h.get('pnl')
                if _hp is not None:
                    _pcands.append(_hp)
            _eff_peak = round(max(_pcands), 4) if _pcands else _sp
            # Pass the WHOLE closed record through (manual_sl_hist, paper_sizing,
            # was_manual, …) so the modal has everything, then override computed.
            out = dict(best)
            out.update({
                'ok': True, 'symbol': symbol, 'open': False,
                'peak_pnl_pct': _eff_peak,
                'entry_decision': best.get('entry_score'),
                # Why the trade was closed — lets the modal show whether the
                # 🤖 soft trailing-TP (bot_tp_trail) or something else exited.
                'exit_reason': best.get('reason'),
                'exit_reason_detail': best.get('reason_detail'),
                'history': _hist,
                # 🌿 the coin's journey (activity log + ⚠ аномалії + 🔬 дослідження).
                'journey': self._journey_full(symbol, best, best.get('closed_at')),
            })
            return out
        if op:
            out = dict(op)
            out.update({
                'ok': True, 'symbol': symbol, 'open': True,
                'peak_pnl_pct': self._peak_pnl(
                    symbol, op.get('pnl_pct') or 0.0, is_shadow=is_shadow),
                'entry_decision': op.get('entry_score'),
                'now_ts': time.time(),
                'history': list(op.get('history') or []),
                'journey': self._journey_full(symbol, op, None),
            })
            return out
        return {'ok': True, 'symbol': symbol, 'history': []}

    def _bot_soft_exit(self, pnl_pct: float, peak_pct) -> Optional[str]:
        """🤖 Bot-side SOFT exit layer — the bot watches live PnL% itself and
        decides to close, INDEPENDENTLY of the exchange-native SL/TP/Trailing
        (which stay as a hard backstop). Identical for REAL and PAPER trades.

        Rules (all off by default):
          • soft SL  — fixed: close when pnl% <= -bot_sl_pct.
          • soft TP  — trailing ladder: once the peak reaches bot_tp_pct, start
            trailing; close when pnl retraces bot_tp_giveback_pct below the peak
            (peak 1.5%→stop 1.0%; peak 2.5%→stop 2.0%; …).
        Returns a close reason ('bot_sl' | 'bot_tp_trail') or None."""
        s = self._settings
        if not s.get('bot_exit_enabled'):
            return None
        # Soft Stop Loss (fixed).
        if s.get('bot_sl_enabled'):
            try:
                slp = float(s.get('bot_sl_pct', 0) or 0)
            except (TypeError, ValueError):
                slp = 0.0
            if slp > 0 and pnl_pct <= -slp:
                return 'bot_sl'
        # Soft trailing Take Profit (ladder).
        if s.get('bot_tp_enabled') and peak_pct is not None:
            try:
                tpp = float(s.get('bot_tp_pct', 0) or 0)
                gb = float(s.get('bot_tp_giveback_pct', 0.5) or 0.5)
            except (TypeError, ValueError):
                tpp, gb = 0.0, 0.5
            # Trailing is active only once the peak has reached the activation.
            if tpp > 0 and peak_pct >= tpp and pnl_pct <= (peak_pct - gb):
                return 'bot_tp_trail'
        return None

    @staticmethod
    def _tf_to_seconds(tf) -> int:
        """Parse a timeframe string ('15m','1h','4h','1d') to seconds. 15m default."""
        try:
            t = str(tf).lower().strip()
            if t.endswith('m'):
                return max(60, int(t[:-1]) * 60)
            if t.endswith('h'):
                return int(t[:-1]) * 3600
            if t.endswith('d'):
                return int(t[:-1]) * 86400
        except Exception:
            pass
        return 900

    def _ctr_reversal_eval(self, symbol: str, side: str, pnl_pct, peak_pct):
        """🔄 CTR reversal-after-peak evaluator. Returns (rev_pct, hard_ok, tf_sec):
          • rev_pct  0..100 — live readiness to close (for the open-positions
            column): blends CTR opposite-lean, PnL give-back, exhaustion, ММ;
          • hard_ok — the HARD rule is TRUE right now: a real peak happened AND
            CTR is in the opposite extreme AND ≥N of 3 confirmations of a decline.
            (The caller adds a persistence-in-bars guard before closing.)
          • tf_sec — the CTR timeframe in seconds (for the bars persistence guard).
        Uses only cheap cached reads (forecast CTR + FF maps)."""
        s = self._settings
        try:
            min_peak = float(s.get('ctr_reversal_min_peak_pct', 1.0) or 0)
            ctr_need = float(s.get('ctr_reversal_ctr_pct', 70) or 0)
            gb_need = float(s.get('ctr_reversal_giveback_pct', 30) or 0)
            exh_need = float(s.get('ctr_reversal_exh_pct', 66) or 0)
            conf_need = int(s.get('ctr_reversal_confirmations', 2) or 2)
            min_lock = float(s.get('ctr_reversal_min_lock_pct', 0.0))
        except (TypeError, ValueError):
            min_peak, ctr_need, gb_need, exh_need, conf_need, min_lock = 1.0, 70.0, 30.0, 66.0, 2, 0.0
        opp = 'SHORT' if side == 'LONG' else 'LONG'
        # 1) CTR opposite-extreme strength (0..100).
        ctr_against = 0.0
        ctr = self._ctr_snapshot(symbol) or {}
        stc = ctr.get('stc')
        if stc is not None:
            try:
                stc = float(stc)
                lean = 'SHORT' if stc > 50 else ('LONG' if stc < 50 else None)
                if lean == opp:
                    ctr_against = abs(stc - 50.0) / 50.0 * 100.0
            except (TypeError, ValueError):
                pass
        # 2) Confirmations.
        conf = 0
        # (a) give-back from peak.
        gb_ratio = 0.0
        if peak_pct and peak_pct > 0 and pnl_pct is not None and gb_need > 0:
            given = peak_pct - pnl_pct
            gb_ratio = max(0.0, min(1.0, given / (peak_pct * gb_need / 100.0)))
            if given >= peak_pct * gb_need / 100.0:
                conf += 1
        # (b) exhaustion + (c) ММ against/weak — from the cheap FF maps.
        exh, mm = None, None
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff:
                exh = ff.get_exhaustion_map().get(symbol)
                mm = ff.get_fuel_strength_map().get(symbol)
        except Exception:
            pass
        if exh is not None and exh >= exh_need:
            conf += 1
        mm_against = 0.0
        if mm:
            if mm.get('dir') == opp:
                mm_against = 100.0
            elif mm.get('now') is not None and mm.get('now') < 20:
                mm_against = 60.0
            if mm_against >= 60:
                conf += 1
        # Readiness % (weighted) for the table.
        rev_pct = round(0.55 * ctr_against
                        + 0.20 * gb_ratio * 100.0
                        + 0.15 * (float(exh) if exh is not None else 0.0)
                        + 0.10 * mm_against)
        rev_pct = max(0, min(100, rev_pct))
        # 🔒 Profit-LOCK only: the reversal exit must NOT realise a loss (that is
        # the SL's job). If price already gave the whole move back into the red,
        # there's nothing to «lock» — closing then just sells the bottom (the
        # SLXUSDT case: closed −2.55% right before it recovered +3.6%). So require
        # the CURRENT PnL to still be ≥ min_lock (default 0 = never at a loss).
        _in_lock = (pnl_pct is not None and pnl_pct >= min_lock)
        hard_ok = bool(s.get('use_ctr_reversal_exit', True)
                       and peak_pct is not None and peak_pct >= min_peak
                       and ctr_against >= ctr_need
                       and conf >= conf_need
                       and _in_lock)
        tf_sec = self._tf_to_seconds(ctr.get('tf'))
        return rev_pct, hard_ok, tf_sec

    def _rev_persisted(self, pos: Dict, hard_ok: bool, tf_sec) -> bool:
        """Persistence-in-bars guard for the 🔄 reversal exit. Returns True only
        when `hard_ok` has held CONTINUOUSLY for ≥ ctr_reversal_min_bars bars of
        the CTR timeframe. Any drop resets the timer, so a brief intrabar wobble
        never accumulates toward a close (protects the trade's potential)."""
        if not hard_ok:
            pos.pop('_rev_ready_since', None)
            return False
        try:
            min_bars = int(self._settings.get('ctr_reversal_min_bars', 2) or 0)
        except (TypeError, ValueError):
            min_bars = 2
        now = time.time()
        since = pos.get('_rev_ready_since')
        if not since:
            pos['_rev_ready_since'] = now
            since = now
        if min_bars <= 0:
            return True
        return (now - since) >= min_bars * max(60, int(tf_sec or 900))

    def _monitor_position(self, symbol: str):
        with self._lock:
            pos = self._positions.get(symbol)
        if not pos:
            return
        try:                         # 📌 30.12: перші рівні угоди (для графіка)
            lv_open_note(pos)
        except Exception:
            pass
        # 📨 Відкладене «▶️ ВІДКРИТО» — чекало стопа від Fuel Filter.
        try:
            self._flush_open_notice(pos, is_test=False)
        except Exception:
            pass
        
        current_price = self._get_current_price(symbol)
        if current_price is None:
            return
        # 🏦 Легасі-угода зі SL/TP на біржі → знімаємо (рівні веде лише бот).
        try:
            self._strip_exchange_sltp(symbol, pos)
        except Exception:
            pass
        
        # Update Health Score evaluator state — peak PnL high-water mark.
        # This is independent of any trailing/BE logic and never decreases.
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            current_pnl_pct = (current_price - entry) / entry * 100
        else:
            current_pnl_pct = (entry - current_price) / entry * 100
        with self._lock:
            st = self._pos_state.get(symbol)
            if st is not None and current_pnl_pct > st.get('peak_pnl_pct', 0):
                st['peak_pnl_pct'] = current_pnl_pct
            # Mirror the peak onto the persisted position dict so it survives a
            # restart (the ephemeral _pos_state is rebuilt on load).
            if current_pnl_pct > pos.get('peak_pnl_pct', 0):
                pos['peak_pnl_pct'] = round(current_pnl_pct, 4)
            # MAE — max adverse excursion (worst drawdown), for SL/risk analytics.
            if current_pnl_pct < pos.get('mae_pnl_pct', 0):
                pos['mae_pnl_pct'] = round(current_pnl_pct, 4)

        # Backfill entry snapshots that were unavailable at the exact open moment
        # (CTR / Decision data can lag the open by a tick). Filled ONCE — so the
        # trade-history modal shows «на вході» for CTR and Decision Center on
        # EVERY trade, not only those opened when the data was already warm.
        if pos.get('spring_open') is None or 'spring_open_tgt' not in pos:
            self._spring_open_mark(symbol, pos)
        # 💥 Живий процес вистрілу (колонка угод + правило виходу) — один
        # запит 1h-барів на монету раз на SPRING_FIRE_TTL с.
        try:
            self._spring_fire_view(symbol)
        except Exception:
            pass
        self._research_tick(symbol, pos, current_price, False)
        if pos.get('ctr_open') is None:
            _c = self._ctr_snapshot(symbol)
            if _c:
                pos['ctr_open'] = _c
        if pos.get('entry_score') is None:
            _d = self.compute_decision(symbol, current_price)
            if _d:
                pos['entry_score'] = _d
                self._banners_dcc_backfill(pos, _d)

        # === Manual SL/TP (per-position overrides set via UI) ===
        # These are user-entered absolute price levels (separate from the
        # position's automatic sl_price/tp_price). They fire FIRST so a
        # manually-set tight stop takes precedence over the strategy's
        # original SL. Empty / 0 / None → not active for that field.
        # Auto-manage the Manual SL from the «Require OB Match» OB first (no-op
        # unless q2_auto_ob_sl is on) so the breach check below sees the latest.
        # 📌 Manual: автоматичні важелі (авто-SL, правила виходу за вердиктом,
        # автопілот) стоять ТУТ, ДО ручних рівнів — тож гейт мусить бути ТУТ,
        # а не лише нижче (кейс 24.09: 📌 угоди закривало «VSV LiQ ⚖ / ПРОТИ»).
        _manual = self._manual_locked(pos)
        # 🤖 Угода ШІ (22.11): її супроводжує ЛИШЕ сам ШІ — авто-SL, правила
        # виходу бота, автопілот, трейли й стратегічні SL/TP її не чіпають;
        # захист — стоп плану ШІ (Manual SL) і дії людини.
        _ai = (not _manual) and self._ai_owned(pos)
        _qm = (not _manual) and (not _ai) and self._qm_owned(pos)
        _sbk = (not _manual) and (not _ai) and (not _qm) and self._sbk_owned(pos)   # 🌀 29.12
        if _ai:
            if self._ai_exit_tick(symbol, pos, current_price, False):
                return
        elif not _manual and not _qm and not _sbk:
            self._auto_ob_manual_sl(symbol, pos, current_price)
            # 🔮/🧠 Самостійні правила виходу (Forecast 1H / 4H / Decision).
            # Стоять ПЕРЕД перевіркою Manual SL/TP: якщо вердикт розвернувся,
            # немає сенсу чекати, поки ціна дійде до стопа.
            if self._check_signal_exits(symbol, pos, current_price, False):
                return
            if self._pilot_tick(symbol, pos, current_price, False):
                return
        # 🎯 TP-1 — ЧАСТКОВА фіксація. Стоїть ПЕРЕД повним TP: інакше рівень
        # TP-2, який лежить далі, ніколи не дав би частковому спрацювати.
        _lo, _hi = self._px_range(symbol, False, current_price)
        TradeManager._xsh_tick(self, symbol, pos, current_price, False, _lo, _hi)
        if not _manual and not _ai and not _qm and not _sbk and self._sbr_trail_tick(symbol, pos, current_price, False, _lo, _hi):
            return
        # 📈 Трейл прибутку ШІ (07.12): тінь усіх варіантів + застосований мозком.
        if _ai and self._ai_trail_tick(symbol, pos, current_price, False, _lo, _hi):
            return
        # 🔒 Фіксація прибутку ШІ (15.12): пік ≥ N % → стоп на частці піку.
        if (_ai or (_sbk and self._sbk_lock(pos))) and self._ai_lock_tick(symbol, pos, current_price, False, _lo, _hi):
            return
        # 🔱 QM (13.12): до TP-1 — лише SL / TP-1; після TP-1 — трейл ШІ.
        if _qm and self._qm_trail_tick(symbol, pos, current_price, False, _lo, _hi):
            return
        # 🎯 Вихід на кульмінації: звичайні угоди — за `use_exh_exit`, угоди ШІ —
        # за налаштуванням ШІ `exh_exit` (24.11).
        if (not _manual and not _qm and not _sbk and (self._ai_exh_on() if _ai else True)
                and self._exh_exit_tick(symbol, pos, current_price, False, _lo, _hi, force=_ai)):
            return
        if _sbk and self._sbk_time_tick(symbol, pos, current_price, False):
            return
        self._check_manual_tp1(symbol, pos, current_price, False, _lo, _hi)
        manual_reason = self._check_manual_sl_tp(pos, current_price, _lo, _hi)
        if manual_reason:
            # Реальна книга закриває РИНКОМ — ціна запису = поточна.
            self._close_position(symbol, current_price, reason=manual_reason)
            return
        # 🟰 Breakeven auto-close (fires even in manual mode, like Manual SL/TP).
        if self._check_breakeven_close(pos, current_price):
            self._close_position(symbol, current_price, reason='breakeven_close')
            return

        # === Manual mode gate ===
        # When the user flipped this position into manual mode, ONLY the
        # manual SL/TP above and force-close from UI can close it. All
        # automatic exit logic and management actions below are bypassed.
        # The position lives or dies by the operator's hand.
        # 🤖 Угода ШІ — так само: решту автоматики бота пропускаємо (її веде ШІ).
        if pos.get('manual_mode') or _ai or _qm or _sbk:
            return

        # === 🤖 Bot-side SOFT exit (independent of exchange SL/TP) ===
        with self._lock:
            _st = self._pos_state.get(symbol)
            _peak = _st.get('peak_pnl_pct') if _st else None
        soft_reason = self._bot_soft_exit(current_pnl_pct, _peak)
        if soft_reason:
            self._close_position(symbol, current_price, reason=soft_reason)
            return

        # === 🔄 CTR reversal-after-peak: stamp readiness % + close if fired ===
        # Persistence-in-bars guard: the reversal must hold for ≥ N CTR bars
        # before closing, so a tiny wobble can't exit and give back the move.
        _rev_pct, _rev_hard, _tf_sec = self._ctr_reversal_eval(symbol, pos['side'], current_pnl_pct, _peak)
        pos['ctr_rev_pct'] = _rev_pct
        # 🚪 SMC «Готовність виходу» (РАДНИК — не закриває): жива оцінка для колонки +
        # фіксація того, що радник пропонував НА ПІКУ PnL (найкращий момент виходу),
        # щоб потім зіставити «на піку радник казав X% ↔ реальний результат».
        if POSITIONS_EXIT_GRADE:
            pos['exit_grade'] = self._ff_exit_grade(symbol)
        if POSITIONS_EXIT_GRADE and current_pnl_pct is not None and current_pnl_pct > (pos.get('ff_exit_peak_pnl') if pos.get('ff_exit_peak_pnl') is not None else -1e9):
            pos['ff_exit_peak_pnl'] = round(current_pnl_pct, 3)
            _exsnap = self._ff_exit_snapshot(symbol)
            if _exsnap:
                pos['ff_exit_at_peak'] = _exsnap
        if self._rev_persisted(pos, _rev_hard, _tf_sec):
            self._close_position(symbol, current_price, reason='ctr_reversal_after_peak')
            return

        # 1) Hard exits — Stop Loss / Take Profit
        s = self._settings
        if s.get('use_sl') and pos.get('sl_price'):
            if level_hit(pos['side'], 'sl', pos['sl_price'], _lo, _hi):
                self._close_position(symbol, current_price, reason='stop_loss')
                return
        
        if s.get('use_tp') and pos.get('tp_price'):
            if level_hit(pos['side'], 'tp', pos['tp_price'], _lo, _hi):
                # ✋ Оператор зняв Manual TP-2 → стратегічний TP теж не фіксує.
                # Інакше «видалив рівень» нічого не означало б: угода закрилась
                # би на 🎯 Take Profit від `tp_pct`, і в інтерфейсі це виглядало
                # б як «видалений TP усе одно спрацював».
                if self._tp2_cleared_by_user(pos):
                    self._log_tp_cleared_once(symbol, pos, False)
                else:
                    self._close_position(symbol, current_price, reason='take_profit')
                    return
        
        # 2) Time stop
        if s.get('use_time_stop'):
            elapsed_h = (time.time() - pos['opened_at']) / 3600
            if elapsed_h >= s.get('time_stop_hours', 4):
                self._close_position(symbol, current_price, reason='time_stop')
                return
        
        # 3) HTF flip
        if s.get('use_htf_flip') and self.scanner:
            try:
                htf_settings = self.scanner.get_htf_settings()
                if htf_settings.get('enabled'):
                    htf_bias = self.scanner._htf_cache.get(symbol, {}).get('bias', 'neutral')
                    pos_dir = 'bull' if pos['side'] == 'LONG' else 'bear'
                    opposite = 'bear' if pos_dir == 'bull' else 'bull'
                    if htf_bias == opposite:
                        self._close_position(symbol, current_price, reason='htf_flip')
                        return
            except:
                pass
        
        # === Position-management actions (no closes) ===
        self._update_trailing(pos, current_price)
        self._update_be(pos, current_price)
    
    def _check_manual_tp1(self, symbol: str, pos: Dict, current_price: float,
                          is_shadow: bool, lo: Optional[float] = None,
                          hi: Optional[float] = None) -> bool:
        """🎯 TP-1 — ЧАСТКОВА фіксація. True → частину закрито.

        Спрацьовує РІВНО ОДИН раз на угоду (`tp1_done`), інакше кожен наступний
        тік монітора різав би позицію далі. Після спрацювання рівень лишається
        видимим у таблиці (щоб було зрозуміло, де саме зафіксували), але вже не
        діє. Повний вихід далі веде TP-2 (`manual_tp`) або автопілот."""
        try:
            lvl = float(pos.get('manual_tp1') or 0)
        except (TypeError, ValueError):
            return False
        if lvl <= 0 or pos.get('tp1_done'):
            return False
        side = pos.get('side')
        # ⚡ Діапазон з попереднього такту (ґноти), а не лише точка.
        _lo = current_price if lo is None else min(lo, current_price)
        _hi = current_price if hi is None else max(hi, current_price)
        if not level_hit(side, 'tp', lvl, _lo, _hi):
            return False
        # Paper — виконання на рівні, якщо його торкнув лише ґніт; реальна
        # книга закриває ринком, тож для неї ціна лишається поточною.
        if is_shadow:
            current_price = paper_fill(side, 'tp', lvl, current_price)
        try:
            pct = float(self._settings.get('pilot_tp1_close_pct', 50) or 50)
        except (TypeError, ValueError):
            pct = 50.0
        pct = max(1.0, min(100.0, pct))
        pos['tp1_done'] = True
        pos['tp1_done_at'] = time.time()
        pos['tp1_done_price'] = current_price
        try:
            if is_shadow:
                self._partial_close_shadow(symbol, pct, current_price, 'manual_tp1')
            else:
                self._partial_close(symbol, pct, current_price, 'manual_tp1')
        except Exception as e:
            print(f"[TM] TP-1 partial close error {symbol}: {e}")
            return False
        try:
            from detection.activity_log import log_activity
            _e = float(pos.get('entry_price') or 0)
            _pnl = (((current_price - _e) / _e * 100.0) if side == 'LONG'
                    else ((_e - current_price) / _e * 100.0)) if _e > 0 else 0.0
            log_activity(symbol, 'closed',
                         f'🎯 TP-1: зафіксовано {pct:g}% позиції @ '
                         f'{self._fmt_price(current_price)} ({_pnl:+.2f}%) — '
                         + ('решта йде до TP-2' if pos.get('manual_tp')
                            else 'решту ведуть SL і трейл (TP-2 немає)'),
                         side=side, source='PILOT')
        except Exception:
            pass
        self._tp1_move_to_breakeven(symbol, pos, current_price, is_shadow)
        self._persist_shadow_positions() if is_shadow else self._persist_positions()
        return True

    def _tp1_move_to_breakeven(self, symbol: str, pos: Dict,
                               current_price: float, is_shadow: bool) -> None:
        """⚖️ Після TP-1 угода має стати БЕЗРИЗИКОВОЮ.

        Частину прибутку вже забрано, тож решту немає сенсу тримати під ризиком
        втрати: Manual SL переїжджає на вхід + запас на КОМІСІЇ
        (`be_commission_buffer_pct`, деф. 0.12% ≈ раунд-трип Bybit).

        Три правила:
          1. **НІКОЛИ не послаблюємо стоп.** Якщо чинний рівень уже кращий за
             беззбиток (автопілот встиг підтягнути), лишаємо його — інакше
             «захист» відсунув би стоп назад під збиток. Це стосується і
             рівня, введеного ОПЕРАТОРОМ: його теж лише покращуємо.
          2. Рівень мусить бути з безпечного боку від поточної ціни — це
             перевіряє сам `update_manual_sl_tp`, і його ВІДПОВІДЬ ми читаємо
             (у проєкті вже був дефект «лог каже, що поставив, а стопа немає»).
          3. Позначка `sl_breakeven` — щоб поле в таблиці стало ЗЕЛЕНИМ: угода
             більше не ризикує, і це має бути видно з першого погляду.
        """
        s = self._settings
        # 🔌 Тумблер (дефолт OFF). Вимкнено → стоп лишається там, де стояв:
        # часткова фіксація сама по собі стоп не рухає.
        # 13.12: угода 🔱 QM — беззбиток ЗАВЖДИ (TP-2 немає, решту веде ШІ трейлом).
        qm = self._qm_owned(pos)
        if not s.get('tp1_move_to_be') and not qm:
            return
        try:
            from detection import trade_pilot
        except Exception:
            return
        side = pos.get('side')
        try:
            buf = float(s.get('be_commission_buffer_pct', 0.12) or 0.0)
        except (TypeError, ValueError):
            buf = 0.12
        if qm:
            buf = max(buf, QM_BE_BUF_PCT)   # комісії + проковзування: БЗ не в мінус
        be = breakeven_with_fees(side, pos.get('entry_price'), buf)
        if be is None:
            return
        be = self._round_sltp_value(be)

        try:
            from detection.activity_log import log_activity
        except Exception:
            def log_activity(*_a, **_k):
                pass

        cur = pos.get('manual_sl')
        if cur and not trade_pilot.better_stop(side, be, cur):
            log_activity(symbol, 'sltp',
                         f'⚖️ TP-1: беззбиток {self._fmt_price(be)} НЕ потрібен — '
                         f'чинний SL {self._fmt_price(cur)} уже кращий',
                         side=side, source='PILOT')
            return

        r = self.update_manual_sl_tp(
            symbol, manual_sl=be, is_shadow=is_shadow,
            origin=self.SRC_AUTO,
            origin_label=(f'🔱 QM · беззбиток після TP-1 (+{buf:g}%)' if qm
                          else f'Беззбиток після TP-1 (+{buf:g}% комісії)')) or {}
        if r.get('ok'):
            pos['sl_breakeven'] = True
            # 🏷 Беззбиток — рівень від ВХОДУ, а не від блоку: TF-бейдж знімаємо
            # (вимога 24.09).
            pos.pop('manual_sl_tf', None)
            log_activity(symbol, 'sltp',
                         f'⚖️ TP-1 → БЕЗЗБИТОК: SL {self._fmt_price(be)} '
                         f'(вхід {self._fmt_price(pos.get("entry_price"))} '
                         f'+{buf:g}% на комісії) — решта позиції без ризику',
                         side=side, source='PILOT')
        else:
            log_activity(symbol, 'skipped',
                         f'⚖️ TP-1: беззбиток {self._fmt_price(be)} НЕ прийнято '
                         f'({r.get("reason", "—")}) — ціна вже повернулась '
                         f'до входу, стоп лишився де був',
                         side=side, source='PILOT')

    def _check_manual_sl_tp(self, pos: Dict,
                              current_price: float,
                              lo: Optional[float] = None,
                              hi: Optional[float] = None) -> Optional[str]:
        """Return 'manual_sl' / 'manual_tp' / None depending on whether the
        user-entered manual stop level has been breached. Works for both
        real and shadow positions — the only thing that matters is the
        position dict shape.
        
        Manual levels are absolute prices (not %). Empty / 0 / None / non-
        numeric values are treated as 'not set' and never trigger. This
        lets the UI represent 'no manual stop' by simply leaving the field
        blank, which is the most natural input pattern.
        
        Manual SL fires when price crosses the configured level AGAINST
        the position:
            LONG  · manual_sl: price ≤ level
            LONG  · manual_tp: price ≥ level
            SHORT · manual_sl: price ≥ level
            SHORT · manual_tp: price ≤ level
        """
        def _to_float(v):
            try:
                f = float(v)
                return f if f > 0 else None
            except (TypeError, ValueError):
                return None
        
        manual_sl = _to_float(pos.get('manual_sl'))
        manual_tp = _to_float(pos.get('manual_tp'))
        side = pos.get('side')
        # ⚡ [lo..hi] — ціна з попереднього такту разом із ґнотами
        # (`_px_range`); без діапазону — точка, як раніше.
        _lo = current_price if lo is None else min(lo, current_price)
        _hi = current_price if hi is None else max(hi, current_price)
        
        if manual_sl is not None and level_hit(side, 'sl', manual_sl, _lo, _hi):
            return 'manual_sl'
        
        if manual_tp is not None and level_hit(side, 'tp', manual_tp, _lo, _hi):
            return 'manual_tp'

        return None

    def _liq_deepen(self, symbol, side, level, price, label, bars=None):
        """Стоп за ліквідністю (`stop_sweep.liq_stop`): налаштування ШІ `stop_liq` /
        `stop_liq_atr` — один перемикач на всі авто-SL. → (рівень, підпис)."""
        try:
            from detection import ai_signals
            s_ = ai_signals.ai_settings_now()
        except Exception:
            s_ = {'stop_liq': True, 'stop_liq_atr': 0.3}
        k = float(s_.get('stop_liq_atr', 0.3) or 0)
        if not s_.get('stop_liq', True) or k <= 0:
            return level, label
        if bars is None:
            from detection.market_data import get_market_data
            bars = get_market_data().fetch_klines(symbol, limit=80, interval='15m') or []
            bars = [b for b in bars if (float(b.get('t') or 0) / (1000.0 if float(b.get('t') or 0) > 1e11 else 1.0))
                    + 900 <= time.time()]
        lq = TradeManager._swp_mod().liq_stop(side, level, price, list(bars), k)
        if lq.get('level') and lq['level'] != level:
            return lq['level'], f"{label} · за ліквідністю"
        return level, label

    def _auto_ob_manual_sl(self, symbol: str, pos: Dict, current_price: float) -> None:
        """Auto-manage this position's Manual SL from the nearest «Require OB
        Match» Order Block (FF setting `q2_auto_ob_sl`). Runs every tick BEFORE
        `_check_manual_sl_tp`, so once the level is written the existing manual-SL
        breach logic closes the trade.

            LONG  → SL = OB low  × (1 − buffer%)   sits BELOW price · ratchets UP
            SHORT → SL = OB high × (1 + buffer%)   sits ABOVE price · ratchets DOWN

        Rules:
          • SET ONCE — the auto SL is written a SINGLE time (the first valid OB
            level on the safe side of price). It is NEVER moved again afterwards
            (NO ratchet on newer OBs). If the FIRST attempt can't set a level
            yet, we KEEP RETRYING each tick until one valid level is placed.
          • The OB is the same «Require OB Match» row that gates entries
            (`get_smc_ob_state(symbol, ob_filter_timeframe)`), matching direction
            (LONG needs a BULLISH OB, SHORT a BEARISH one).
          • Respects a manual SL the operator typed by hand: we only overwrite a
            level we ourselves last wrote (tracked in `pos['_auto_ob_sl_val']`).
            If `manual_sl` differs from that, the user set it → we back off.

        Order of checks (per operator's rule):
          1. An auto SL already placed (`_auto_ob_sl_val` set) → do NOTHING
             (set once, no re-fire).
          2. No auto SL yet → try to determine one from the OB and set it.
          3. A record is written to the 🧾 log ONLY when, after all checks, the
             Manual SL field is STILL EMPTY (not a single level could be set) —
             then we log the reason. Any SL in place ⇒ silence."""
        if self._ai_owned(pos):
            return              # 🤖 угода ШІ: стоп ставить сам ШІ (план), не бот
        # 🎯 POC-сетап керує СВОЇМ Manual SL (межа OB старшого/меншого ТФ + буфер).
        # Не втручаємось цим (15m) авто-SL — інакше дублює/перетирає і засмічує лог
        # рядками «OB на 15M протилежний».
        try:
            if 'POC-сетап' in str(pos.get('opened_by') or ''):
                return
        except Exception:
            pass
        # ✋ Оператор ЗНЯВ SL руками → гарантія стопа НЕ повертає його назад
        # (вимога 12.10: «має бути ручне керування»). Без цього рядка поле
        # заповнювалось знову за ~4с — і видалити Manual SL було неможливо.
        if self._sl_cleared_by_user(pos):
            return
        try:
            from detection.fuel_filter import get_fuel_filter
            s = get_fuel_filter().get_settings()
        except Exception:
            return
        # 🐞 КЕЙС 28.09 (INJ/ASTER/BCH/PONS/XRP): УСІ ПРЯМІ відкриття (черги
        # вимкнені → 💧 VOB-сигнал → TM) лишались БЕЗ стопа. Цей метод — ЄДИНИЙ
        # авто-SL прямого шляху, а виходив ПЕРШИМ рядком на `q2_auto_ob_sl=False`
        # — тобто глобальне «🛑 SL з» і гарантія «% від входу» до прямих угод не
        # доходили ВЗАГАЛІ (угоди з черг/✋ групового ставить `_q4_set_vob_sl`,
        # тому там стоп був). Тепер вмикає ЛЮБИЙ із двох тумблерів:
        # «Авто Manual SL з OB» (як було) АБО «🛑 SL з» (`sl_source_enabled`).
        _q2_on = bool(s.get('q2_auto_ob_sl'))
        if not (_q2_on or s.get('sl_source_enabled', True)):
            return
        try:
            buf = float(s.get('q2_auto_ob_sl_buffer_pct', 0.2) or 0.0) / 100.0
        except (TypeError, ValueError):
            buf = 0.002
        buf = max(0.0, buf)

        side = pos.get('side')
        try:
            cur_sl = float(pos.get('manual_sl') or 0) or None
        except (TypeError, ValueError):
            cur_sl = None
        auto_val = pos.get('_auto_ob_sl_val')

        # A Manual SL the operator typed by hand → never touch, never log
        # (the field is NOT empty, so there is nothing to report).
        if cur_sl is not None and (auto_val is None or abs(cur_sl - float(auto_val)) > 1e-12):
            return

        # 🔒 SET ONCE: as soon as we've successfully placed an auto SL from an OB,
        # we never move it again (no ratchet on newer OBs). Retries continue ONLY
        # until the FIRST successful set — so a trade that couldn't get a level
        # yet still gets one when a valid OB finally appears.
        if auto_val is not None:
            return

        def _diag(reason: str):
            """Write a skip-reason to the 🧾 log ONLY when the Manual SL field is
            left EMPTY after all checks (no user SL, no auto SL could be set). If
            ANY level is already in place we make NO record — per the rule «запис
            лише коли лишили пусте поле Manual SL». Throttled to once per 5 min."""
            try:
                if pos.get('manual_sl'):      # field NOT empty → make no record
                    return
                nowt = time.time()
                # Throttle to once per 30 min/position — «OB не готовий» повторюється
                # щоскан і забивав 🧾 лог (особливо коли SMC-сканер ще рахує OB).
                if nowt - float(pos.get('_auto_ob_sl_diag_at') or 0) < 1800:
                    return
                pos['_auto_ob_sl_diag_at'] = nowt
                from detection.activity_log import log_activity
                log_activity(symbol, 'skipped', f"Авто-SL з OB: {reason}",
                             side=side, source='TM')
            except Exception:
                pass

        if side not in ('LONG', 'SHORT'):
            return

        # 🛡 ЛАНЦЮГ ДЖЕРЕЛ. Раніше джерело було ОДНЕ (OB на q2_auto_ob_sl_tf), і
        # при невдачі авто-SL просто «чекав» — угода висіла БЕЗ стопа скільки
        # завгодно. Реальний кейс MNTUSDT: 15m-OB виявився БИЧАЧИЙ при SHORT →
        # «чекаю BEARISH», хоча ★1H-OB був ВЕДМЕЖИЙ і чудово годився на стоп.
        # Тепер пробуємо по черзі, і останній крок — гарантія.
        skipped = []

        def _from_ob(tf: str, tag: str):
            """Межа OB зі стану сканера (`sob_smc_ob_state`) на заданому TF.
            Bias мусить ВІДПОВІДАТИ напрямку: LONG → BULLISH (беремо низ),
            SHORT → BEARISH (беремо верх). Протилежний блок лежить не з того
            боку ціни, тож стопом бути не може."""
            try:
                from storage.db_operations import get_db
                row = get_db().get_smc_ob_state(symbol, tf)
            except Exception:
                return None, f"{tag}: помилка читання"
            if not row or not row.get('bias'):
                return None, f"{tag}: немає готового OB (сканер ще не порахував)"
            bias = row.get('bias')
            want = 'BULLISH' if side == 'LONG' else 'BEARISH'
            if bias != want:
                return None, f"{tag}: блок протилежний ({bias})"
            try:
                edge = float(row.get('bar_low') if side == 'LONG' else row.get('bar_high'))
            except (TypeError, ValueError):
                return None, f"{tag}: немає меж блоку"
            if edge <= 0:
                return None, f"{tag}: немає меж блоку"
            lvl = edge * ((1.0 - buf) if side == 'LONG' else (1.0 + buf))
            return (lvl, f"OB {tag}"), None

        def _from_volumized(force_tf=None):
            """Volumized OB у бік угоди — за побудовою потрібного боку
            (`bullish_obs` для LONG / `bearish_obs` для SHORT), тому bias
            перевіряти не треба. Форма блоку — з налаштувань сканера, щоб рівень
            збігався з боксом на графіку. TF: за замовчуванням сканерний
            `volumized_timeframe`, але `force_tf` дозволяє прибити його до
            конкретного значення — коли в Черзі-4 обрано САМЕ «15m Volumized OB»,
            це має бути 15m, а не «який зараз стоїть у сканері»."""
            try:
                from detection.smc_scanner import get_smc_scanner
                sc = get_smc_scanner()
                ss = sc.get_settings() if sc else {}
                vtf = force_tf or ss.get('volumized_timeframe', '5m') or '5m'
                from detection.market_data import get_market_data
                md = get_market_data()
                kl = md.fetch_klines(symbol, limit=200, interval=vtf) if md else None
                if not kl or len(kl) < 20:
                    return None, 'Volumized OB: замало барів'
                from detection.volumized_ob import detect_volumized_obs
                res = detect_volumized_obs(
                    kl,
                    swing_length=int(ss.get('volumized_swing_length', 10) or 10),
                    ob_end_method=ss.get('volumized_ob_end_method', 'Wick') or 'Wick',
                    max_atr_mult=float(ss.get('volumized_max_atr_mult', 3.5) or 3.5),
                    zone_count=ss.get('volumized_zone_count', 'Low') or 'Low',
                    combine_obs=bool(ss.get('volumized_combine_obs', True)))
                obs = res.get('bullish_obs' if side == 'LONG' else 'bearish_obs') or []
                for o in obs:                      # newest first
                    if o.get('breaker'):
                        continue                   # знецінена зона — не орієнтир
                    edge = float(o.get('bottom' if side == 'LONG' else 'top') or 0)
                    if edge <= 0:
                        continue
                    lvl = edge * ((1.0 - buf) if side == 'LONG' else (1.0 + buf))
                    return (lvl, f"Volumized OB {vtf}"), None
                return None, 'Volumized OB: немає активного блоку в бік угоди'
            except Exception as e:
                return None, f'Volumized OB: {e}'

        def _from_pct():
            """🛡 ГАРАНТІЯ: відсоток від ВХОДУ. Спрацьовує лише коли жоден блок
            не дав придатного рівня — щоб угода не лишалась без стопа взагалі."""
            if not s.get('autosl_fallback_on', True):
                return None, 'відсотковий фолбек вимкнено'
            try:
                p = float(s.get('autosl_fallback_pct', 2.0) or 2.0)
            except (TypeError, ValueError):
                p = 2.0
            try:
                entry = float(pos.get('entry_price') or 0)
            except (TypeError, ValueError):
                entry = 0.0
            base = entry if entry > 0 else current_price
            if base <= 0:
                return None, 'фолбек: немає ціни входу'
            lvl = base * ((1.0 - p / 100.0) if side == 'LONG' else (1.0 + p / 100.0))
            return (lvl, f"{p:g}% від входу"), None

        # OB timeframe is Queue-2-specific (its own setting, default 15m — the
        # main scan TF, always computed). NOT the scanner's ob_filter_timeframe.
        ob_tf = str(s.get('q2_auto_ob_sl_tf', '15m') or '15m').lower()
        vol_tf = ''
        try:
            from detection.smc_scanner import get_smc_scanner
            _sc = get_smc_scanner()
            _ss = _sc.get_settings() if _sc else {}
            star_tf = str(_ss.get('ob_filter_timeframe', '1h') or '1h').lower()
            # TF Volumized сканера потрібен ЗАЗДАЛЕГІДЬ — щоб останній крок
            # ланцюга проходив через той самий дедуп, що й сходи фолбеку.
            vol_tf = str(_ss.get('volumized_timeframe', '') or '').lower()
        except Exception:
            star_tf = '1h'

        # 🎯 ДЖЕРЕЛО ЗА НАЛАШТУВАННЯМ УГОДИ, а не «як склалось».
        # Була розбіжність: у Черзі-4 стоїть «SL з 1H OB», а в лозі — «SL з OB 15M».
        # Причина: ДВА незалежні авто-SL зі СВОЇМИ таймфреймами. Черга-4 має
        # `queue4_sl_source`, а цей (TM) мав власний `q2_auto_ob_sl_tf` (деф. 15m)
        # і нічого не знав про вибір користувача. Коли SL ставив ВІН — виходив
        # 15m, попри налаштування Черги-4.
        # 🛑 ДЖЕРЕЛО — ГЛОБАЛЬНЕ, ДЛЯ КОЖНОЇ УГОДИ (виправлено 08.09).
        # РАНІШЕ вибір користувача застосовувався ЛИШЕ коли `opened_by` містив
        # 'Q4' — тобто на прямому відкритті (усі черги вимкнені) налаштування
        # «🛑 SL з» мовчки не діяло, і стоп брався з `q2_auto_ob_sl_tf` (деф.
        # 15m). Те саме поле давало РІЗНИЙ стоп залежно від того, яка черга
        # відкрила угоду. Тепер обране джерело йде ПЕРШИМ завжди; решта —
        # фолбек, і в лозі видно, чому обране не спрацювало.
        # 🛑 ТУМБЛЕР «SL з» (`sl_source_enabled`, деф. УВІМК). Вимкнено → вибір
        # НЕ нав'язується: працює звичайний ланцюг OB TF → ★TF → Volumized →
        # % від входу, тобто рівно та поведінка, що була до глобалізації вибору.
        _sl_src_on = bool(s.get('sl_source_enabled', True))
        _sl_src = str(s.get('queue4_sl_source', '1h') or '1h').lower()
        if _sl_src not in ('1h', '15m'):
            _sl_src = '1h'

        # 🛑 СХОДИ ФОЛБЕКУ — ТІ САМІ, що в Черзі-4 (`fuel_filter.SL_FALLBACK_TFS`).
        # Вимога користувача 22.09: «Якщо увімкнено "SL з" — 1Н OB і немає
        # можливості його отримати, то шукаємо на 15хв або на 5хв».
        # ⚠️ Список ІМПОРТУЄМО, а не переписуємо тут: два «однакових» ланцюги
        # розійшлися б, і стоп залежав би від того, ХТО його ставив — рівно та
        # розбіжність, через яку джерело колись і зробили глобальним.
        # ⚠️ `except Exception` — файли деплояться в різному порядку; зі
        # старішим `fuel_filter` працюємо як раніше (15m).
        try:
            from detection.fuel_filter import SL_FALLBACK_TFS as _SL_FB
        except Exception:
            _SL_FB = ('15m',)

        sources, _seen_tf, _seen_vtf = [], set(), set()

        def _add_ob(tf, tag):
            if tf and tf not in _seen_tf:
                _seen_tf.add(tf)
                sources.append(lambda: _from_ob(tf, tag))

        def _add_vob(tf):
            """Volumized-блок на КОНКРЕТНОМУ TF, без повторів. Дедуп потрібен,
            бо сканерний `volumized_timeframe` часто дорівнює одному зі сходів
            (у користувача 5m) — інакше той самий запит ішов би двічі й лог
            отримав би дубльовану причину пропуску."""
            if tf and tf not in _seen_vtf:
                _seen_vtf.add(tf)
                sources.append(lambda: _from_volumized(tf))

        if _sl_src_on:
            if _sl_src == '1h':
                # ⚠️ САМЕ 1h, а не `ob_filter_timeframe` (кейс STABLEUSDT 30.09:
                # ворота стояли на 15m, і «1H OB» брав ★15m-блок).
                _add_ob('1h', '1H (обране джерело: 1H OB)')
            else:
                # «15m Volumized OB» — саме 15m, як написано в налаштуванні.
                _add_vob('15m')
            for _tf in _SL_FB:            # 15m → 5m (спільні сходи)
                _add_vob(_tf)
        if _q2_on:
            # «OB TF» — власний TF тумблера «Авто Manual SL з OB»; вимкнений
            # тумблер свого TF у ланцюг не додає.
            _add_ob(ob_tf, ob_tf.upper())
        _add_ob(star_tf, f'★{star_tf.upper()}')

        if vol_tf:
            _add_vob(vol_tf)              # сканерний TF — теж через дедуп
        else:
            sources.append(_from_volumized)   # TF невідомий → хай вирішує сам
        sources.append(_from_pct)

        cand, label = None, ''
        for getter in sources:
            got, why = getter()
            if not got:
                skipped.append(why)
                continue
            lvl, lbl = got
            # Рівень мусить бути з БЕЗПЕЧНОГО боку від поточної ціни, інакше
            # наступний тік монітора закрив би угоду миттєво.
            safe = (lvl < current_price) if side == 'LONG' else (lvl > current_price)
            if not safe:
                skipped.append(f"{lbl}: рівень {self._fmt_price(lvl)} з "
                               f"неправильного боку (ціна {self._fmt_price(current_price)})")
                continue
            cand, label = lvl, lbl
            break

        if cand is None:
            _diag('; '.join(skipped) or 'не вдалося визначити рівень')
            return

        # 🪤 30.12 СТОП ЗА ЛІКВІДНІСТЮ: рівень блоку → за найближчий свінг біля нього
        # і ще на k·ATR 15m (той самий `stop_sweep.liq_stop`, що в угод ШІ). Гарантія
        # «% від входу» — без змін.
        if '%' not in str(label):
            try:
                cand, label = self._liq_deepen(symbol, side, cand, current_price, label)
            except Exception as e:
                print(f"[TM] liq stop {symbol}: {e}")

        # Стеля відстані (0 = вимкнено): дуже далекий блок робить ризик угоди
        # непорівнянним з рештою — підтягуємо рівень до стелі.
        try:
            base = float(pos.get('entry_price') or 0) or current_price
        except (TypeError, ValueError):
            base = current_price
        cand, _was = clamp_sl_distance(side, base, cand, s.get('autosl_max_pct'))
        clamped = (f" · підтягнуто до стелі {float(s.get('autosl_max_pct')):g}% "
                   f"(було {_was:.2f}%)") if _was else ''

        # First (and only) successful placement — set once, never ratcheted after.
        cand = self._round_sltp_value(cand)   # clean value (no float tail)
        pos['manual_sl'] = cand
        pos['_auto_ob_sl_val'] = cand
        # 🏷 Рівень поставив БОТ — щоб поле в таблиці мало «автоматичний» колір,
        # а не виглядало як введене руками.
        pos['manual_sl_src'] = self.SRC_AUTO
        pos['manual_sl_by'] = f'Авто-SL · {label}'
        pos['manual_sl_tf'] = sl_tf_tag(label)   # 🏷 бейдж TF біля поля
        self._record_manual_hist(pos, 'sl', cand)
        try:
            from detection.activity_log import log_activity
            _entry = pos.get('entry_price')
            _dist = ''
            try:
                if _entry:
                    _dist = f" · {abs(cand - float(_entry)) / float(_entry) * 100:.2f}% від входу"
            except (TypeError, ValueError, ZeroDivisionError):
                _dist = ''
            # Чому не спрацювали попередні джерела — видно одразу, без здогадок.
            _why = f" · пропущено: {'; '.join(skipped)}" if skipped else ''
            log_activity(symbol, 'autosl',
                         f"SL встановлено з {label} → {self._fmt_price(cand)}{_dist}"
                         f"{clamped} (буфер {s.get('q2_auto_ob_sl_buffer_pct', 0.2)}%, "
                         f"один раз){_why}",
                         side=side, source='TM')
        except Exception:
            pass

    def _monitor_shadow_position(self, symbol: str):
        """Per-tick monitor for shadow positions — currently only enforces
        manual SL/TP overrides. The strategy's automatic SL/TP and other
        exit rules (HTF flip, reverse SMC, etc.) for shadow positions are
        still driven by SMC scanner events, not by this tick — that's the
        existing design and we leave it alone. Manual levels are the only
        thing that NEEDS a tick because they have no scanner-event hook."""
        with self._lock:
            pos = self._shadow_positions.get(symbol)
        if not pos:
            return
        try:                         # 📌 30.12: перші рівні угоди (для графіка)
            lv_open_note(pos)
        except Exception:
            pass
        # 📨 Відкладене «▶️ ВІДКРИТО» — чекало стопа від Fuel Filter.
        try:
            self._flush_open_notice(pos, is_test=True)
        except Exception:
            pass
        
        current_price = self._get_current_price(symbol)
        if current_price is None:
            return
        try:
            self._paper_funding_tick(symbol, pos)      # 💸 10.12: фандинг як на біржі
        except Exception:
            pass

        # Peak PnL high-water mark for the shadow position (mirrors the real
        # path). Without this, paper trades never accumulated a peak and the
        # close detail could show a peak below the realised PnL.
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            cur_pnl = (current_price - entry) / entry * 100
        else:
            cur_pnl = (entry - current_price) / entry * 100
        with self._lock:
            sst = self._shadow_pos_state.get(symbol)
            if sst is not None and cur_pnl > sst.get('peak_pnl_pct', 0):
                sst['peak_pnl_pct'] = cur_pnl
            # Mirror onto the persisted shadow-position dict (survives restart).
            if cur_pnl > pos.get('peak_pnl_pct', 0):
                pos['peak_pnl_pct'] = round(cur_pnl, 4)
            # MAE — max adverse excursion (worst drawdown), for SL/risk analytics.
            if cur_pnl < pos.get('mae_pnl_pct', 0):
                pos['mae_pnl_pct'] = round(cur_pnl, 4)
            _peak = sst.get('peak_pnl_pct') if sst else None

        # Backfill entry snapshots that were unavailable at the exact open moment
        # (CTR / Decision data can lag the open by a tick) — filled ONCE so the
        # trade-history modal shows «на вході» for CTR + Decision on paper trades.
        if pos.get('spring_open') is None or 'spring_open_tgt' not in pos:
            self._spring_open_mark(symbol, pos)
        # 💥 Живий процес вистрілу (колонка угод + правило виходу) — один
        # запит 1h-барів на монету раз на SPRING_FIRE_TTL с.
        try:
            self._spring_fire_view(symbol)
        except Exception:
            pass
        self._research_tick(symbol, pos, current_price, True)
        if pos.get('ctr_open') is None:
            _c = self._ctr_snapshot(symbol)
            if _c:
                pos['ctr_open'] = _c
        if pos.get('entry_score') is None:
            _d = self.compute_decision(symbol, current_price)
            if _d:
                pos['entry_score'] = _d
                self._banners_dcc_backfill(pos, _d)

        # 📌 Manual — той самий гейт, що в реальній книзі (паперова ДЗЕРКАЛИТЬ).
        _manual = self._manual_locked(pos)
        # 🧪 29.12: тестова угода — вихід «БЗ → 50 % на TP1 → трейл 15m» (решта автоматики — ні)
        _xex = (not _manual) and TradeManager._xex_owned(self, pos)
        if _xex:
            _lo, _hi = self._px_range(symbol, True, current_price)
            TradeManager._xsh_tick(self, symbol, pos, current_price, True, _lo, _hi)
            if TradeManager._xex_tick(self, symbol, pos, current_price, _lo, _hi):
                return
            manual_reason = self._check_manual_sl_tp(pos, current_price, _lo, _hi)
            if manual_reason:
                _lvl = pos.get('manual_sl' if manual_reason == 'manual_sl' else 'manual_tp')
                _kind = 'sl' if manual_reason == 'manual_sl' else 'tp'
                self._close_shadow(symbol, paper_fill(pos['side'], _kind, _lvl, current_price),
                                   reason=manual_reason)
            return
        _ai = (not _manual) and self._ai_owned(pos)     # 🤖 угода ШІ — лише ШІ
        _qm = (not _manual) and (not _ai) and self._qm_owned(pos)
        _sbk = (not _manual) and (not _ai) and (not _qm) and self._sbk_owned(pos)   # 🌀 29.12   # 🔱 QM retest
        if _ai:
            if self._ai_exit_tick(symbol, pos, current_price, True):
                return
        elif not _manual and not _qm and not _sbk:
            self._auto_ob_manual_sl(symbol, pos, current_price)
            # 🔮/🧠 Самостійні правила виходу (Forecast 1H / 4H / Decision).
            if self._check_signal_exits(symbol, pos, current_price, True):
                return
            if self._pilot_tick(symbol, pos, current_price, True):
                return
        # 🎯 TP-1 — ЧАСТКОВА фіксація. Стоїть ПЕРЕД повним TP: інакше рівень
        # TP-2, який лежить далі, ніколи не дав би частковому спрацювати.
        _lo, _hi = self._px_range(symbol, True, current_price)
        TradeManager._xsh_tick(self, symbol, pos, current_price, True, _lo, _hi)
        if not _manual and not _ai and not _qm and not _sbk and self._sbr_trail_tick(symbol, pos, current_price, True, _lo, _hi):
            return
        if _ai and self._ai_trail_tick(symbol, pos, current_price, True, _lo, _hi):
            return
        # 🔒 Фіксація прибутку ШІ (15.12): пік ≥ N % → стоп на частці піку.
        if (_ai or (_sbk and self._sbk_lock(pos))) and self._ai_lock_tick(symbol, pos, current_price, True, _lo, _hi):
            return
        if _qm and self._qm_trail_tick(symbol, pos, current_price, True, _lo, _hi):
            return
        if (not _manual and not _qm and not _sbk and (self._ai_exh_on() if _ai else True)
                and self._exh_exit_tick(symbol, pos, current_price, True, _lo, _hi, force=_ai)):
            return
        if _sbk and self._sbk_time_tick(symbol, pos, current_price, True):
            return
        self._check_manual_tp1(symbol, pos, current_price, True, _lo, _hi)
        manual_reason = self._check_manual_sl_tp(pos, current_price, _lo, _hi)
        if manual_reason:
            _lvl = pos.get('manual_sl' if manual_reason == 'manual_sl' else 'manual_tp')
            _kind = 'sl' if manual_reason == 'manual_sl' else 'tp'
            self._close_shadow(symbol, paper_fill(pos['side'], _kind, _lvl, current_price),
                               reason=manual_reason)
            return
        # 🟰 Breakeven auto-close (fires even in manual mode, like Manual SL/TP).
        if self._check_breakeven_close(pos, current_price):
            self._close_shadow(symbol, current_price, reason='breakeven_close')
            return

        # === 🤖 Bot-side SOFT exit (same rules as real; paper computes PnL) ===
        if not pos.get('manual_mode') and not _ai and not _qm and not _sbk:
            soft_reason = self._bot_soft_exit(cur_pnl, _peak)
            if soft_reason:
                self._close_shadow(symbol, current_price, reason=soft_reason)
                return

        # === 🔄 CTR reversal-after-peak: stamp readiness % + close if fired ===
        _rev_pct, _rev_hard, _tf_sec = self._ctr_reversal_eval(symbol, pos['side'], cur_pnl, _peak)
        pos['ctr_rev_pct'] = _rev_pct
        # 🚪 SMC «Готовність виходу» (РАДНИК): жива оцінка + фіксація на піку PnL.
        if POSITIONS_EXIT_GRADE:
            pos['exit_grade'] = self._ff_exit_grade(symbol)
        if POSITIONS_EXIT_GRADE and cur_pnl is not None and cur_pnl > (pos.get('ff_exit_peak_pnl') if pos.get('ff_exit_peak_pnl') is not None else -1e9):
            pos['ff_exit_peak_pnl'] = round(cur_pnl, 3)
            _exsnap = self._ff_exit_snapshot(symbol)
            if _exsnap:
                pos['ff_exit_at_peak'] = _exsnap
        if not pos.get('manual_mode') and not _ai and not _qm and not _sbk and self._rev_persisted(pos, _rev_hard, _tf_sec):
            self._close_shadow(symbol, current_price, reason='ctr_reversal_after_peak')
            return

        # === Automatic exits — paper now MIRRORS the real book so paper PnL ===
        # === reflects what a live trade would actually do (SL/TP/trailing/BE/  ===
        # === time-stop/HTF-flip). Bypassed in manual mode, same as real.      ===
        if pos.get('manual_mode') or _ai or _qm or _sbk:
            return
        s = self._settings
        # 1) Hard Stop Loss / Take Profit.
        if s.get('use_sl') and pos.get('sl_price'):
            if level_hit(pos['side'], 'sl', pos['sl_price'], _lo, _hi):
                self._close_shadow(symbol, paper_fill(pos['side'], 'sl', pos['sl_price'], current_price),
                                   reason='stop_loss')
                return
        if s.get('use_tp') and pos.get('tp_price'):
            if level_hit(pos['side'], 'tp', pos['tp_price'], _lo, _hi):
                # ✋ Те саме правило, що в реальній книзі: знятий Manual TP-2
                # знімає й стратегічну фіксацію. Паперова книга ДЗЕРКАЛИТЬ
                # реальну — інакше та сама угода поводилась би по-різному.
                if self._tp2_cleared_by_user(pos):
                    self._log_tp_cleared_once(symbol, pos, True)
                else:
                    self._close_shadow(symbol, paper_fill(pos['side'], 'tp', pos['tp_price'], current_price),
                                       reason='take_profit')
                    return
        # 2) Time stop.
        if s.get('use_time_stop'):
            elapsed_h = (time.time() - pos['opened_at']) / 3600
            if elapsed_h >= s.get('time_stop_hours', 4):
                self._close_shadow(symbol, current_price, reason='time_stop')
                return
        # 3) HTF flip.
        if s.get('use_htf_flip') and self.scanner:
            try:
                htf_settings = self.scanner.get_htf_settings()
                if htf_settings.get('enabled'):
                    htf_bias = self.scanner._htf_cache.get(symbol, {}).get('bias', 'neutral')
                    pos_dir = 'bull' if pos['side'] == 'LONG' else 'bear'
                    opposite = 'bear' if pos_dir == 'bull' else 'bull'
                    if htf_bias == opposite:
                        self._close_shadow(symbol, current_price, reason='htf_flip')
                        return
            except Exception:
                pass
        # 4) Trailing stop + Break-even (paper-aware — no exchange calls).
        self._update_trailing(pos, current_price, is_shadow=True)
        self._update_be(pos, current_price, is_shadow=True)

    def _update_trailing(self, pos, current_price, is_shadow=False):
        s = self._settings
        _close = self._close_shadow if is_shadow else self._close_position
        # Two paths can activate trailing:
        #   (a) Global use_trailing=True with price reaching trailing_activate_pct
        #   (b) BOS-2 hook explicitly setting trailing_via_bos2=True
        # Path (b) must work even when use_trailing is OFF — that's the
        # explicit promise of the "Auto-activate Trailing after BOS-2"
        # toggle. Otherwise users who disable global trailing but enable
        # BOS-2 trailing would see no effect, which broke an entire
        # trade-management feature.
        global_trailing = s.get('use_trailing', False)
        bos2_trailing = pos.get('trailing_via_bos2', False) and pos.get('trailing_active', False)
        if not global_trailing and not bos2_trailing:
            return
        
        entry = pos['entry_price']
        side = pos['side']
        
        # Activation — only via the global path. The BOS-2 path activates
        # in on_bos_event by setting trailing_active and trailing_via_bos2.
        if not pos.get('trailing_active') and global_trailing:
            activate_pct = s.get('trailing_activate_pct', 1.0) / 100
            if side == 'LONG' and current_price >= entry * (1 + activate_pct):
                pos['trailing_active'] = True
                pos['trailing_peak'] = current_price
            elif side == 'SHORT' and current_price <= entry * (1 - activate_pct):
                pos['trailing_active'] = True
                pos['trailing_peak'] = current_price
        
        if not pos.get('trailing_active'):
            return
        
        # Track peak
        if side == 'LONG' and current_price > pos['trailing_peak']:
            pos['trailing_peak'] = current_price
        elif side == 'SHORT' and current_price < pos['trailing_peak']:
            pos['trailing_peak'] = current_price
        
        # Check if price retraced past trailing distance
        dist_pct = s.get('trailing_distance_pct', 0.5) / 100
        if side == 'LONG':
            trail_stop = pos['trailing_peak'] * (1 - dist_pct)
            if current_price <= trail_stop:
                _close(pos['symbol'], current_price, reason='trailing_stop')
        else:
            trail_stop = pos['trailing_peak'] * (1 + dist_pct)
            if current_price >= trail_stop:
                _close(pos['symbol'], current_price, reason='trailing_stop')
    
    def _update_be(self, pos, current_price, is_shadow=False):
        s = self._settings
        if not s.get('use_be') or pos.get('be_moved'):
            return

        trigger = s.get('be_trigger_pct', 0.5) / 100
        # Commission buffer — SL is placed slightly past entry so when it
        # triggers, the close covers round-trip trading fees instead of
        # leaving the user with a small loss. Default 0.12% ≈ Bybit Perp
        # round-trip taker (0.06% open + 0.06% close). Setting to 0 gives
        # the legacy behavior (SL exactly at entry).
        buf = s.get('be_commission_buffer_pct', 0.12) / 100
        entry = pos['entry_price']
        
        if pos['side'] == 'LONG' and current_price >= entry * (1 + trigger):
            new_sl = entry * (1 + buf)
            pos['sl_price'] = new_sl
            pos['be_moved'] = True
            if not is_shadow:
                self._update_exchange_sl(pos['symbol'], new_sl)
            buf_note = f" (+{buf*100:.2f}% buffer)" if buf > 0 else ""
            # 📨 У ГРУПОВИЙ ТОПІК: це подія ВІДКРИТОЇ УГОДИ, а приватний бот
            # зарезервований під службові повідомлення (вимога 21.09).
            self._notify(f"⚖️ BE{' [paper]' if is_shadow else ''}: SL → {self._fmt_price(new_sl)} for "
                          f"{pos['symbol']}{buf_note}", is_test=is_shadow, category='trades')
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()
        elif pos['side'] == 'SHORT' and current_price <= entry * (1 - trigger):
            new_sl = entry * (1 - buf)
            pos['sl_price'] = new_sl
            pos['be_moved'] = True
            if not is_shadow:
                self._update_exchange_sl(pos['symbol'], new_sl)
            buf_note = f" (−{buf*100:.2f}% buffer)" if buf > 0 else ""
            # 📨 У ГРУПОВИЙ ТОПІК: це подія ВІДКРИТОЇ УГОДИ, а приватний бот
            # зарезервований під службові повідомлення (вимога 21.09).
            self._notify(f"⚖️ BE{' [paper]' if is_shadow else ''}: SL → {self._fmt_price(new_sl)} for "
                          f"{pos['symbol']}{buf_note}", is_test=is_shadow, category='trades')
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()

    # ============================================================
    # Signal hooks (called from SMC scanner)
    # ============================================================
    
    def on_signal(self, symbol: str, side: str, entry_price: float, opened_by: str):
        """Called when SMC scanner fires a signal.
        side: 'LONG' or 'SHORT'
        opened_by: 'choch' or 'choch_bos'
        
        Behavior matrix:
          - No existing position: open (real if enabled, shadow if test_mode)
          - Same-direction position exists: ignore (dedup at signal level)
          - Opposite-direction position exists: REVERSE — close existing
            with reason='reverse_signal' first, then open the new one.
            This is distinct from on_choch_event Reverse SMC: that fires
            on EVERY CHoCH (no filters). reverse_signal fires only when
            the new signal has cleared ALL gates (dedup, HTF, OB filter,
            mode-specific recency) — i.e. it's a "qualified" reversal,
            same caliber as a fresh entry.
        
        The reverse path runs in BOTH real and shadow modes so paper-trading
        produces the same trade history as a live deployment would.

        Returns a status dict the SMC scanner uses to place the correct chart
        marker and surface the real reason (never None):
          {'real_opened': bool, 'shadow_opened': bool,
           'status': 'opened'|'rejected'|'duplicate',
           'reason': str, 'is_paper': bool}
        """
        s = self._settings
        enabled = self.is_enabled()
        test_mode = s.get('test_mode', True)
        # Auto-reverse on an opposite QUALIFIED entry signal (close + reopen the
        # other way). This is SEPARATE from the "Reverse SMC (CHoCH only)" exit
        # rule (use_reverse_smc), which only CLOSES on an opposite CHoCH. OFF by
        # default so disabling the Exit Rules actually holds the position instead
        # of flipping it on the next opposite signal.
        allow_reverse = bool(s.get('use_reverse_signal', False))

        try:
            from detection.activity_log import log_activity
        except Exception:
            log_activity = lambda *a, **k: None
        # NB: the 'signal' arrival event is logged EARLIER, in the scanner's
        # _send_alert (before its OB/PD/Forecast filters), so it isn't repeated
        # here. This method logs only the OUTCOME (queued/opened/skipped/…).

        with self._lock:
            existing_real = self._positions.get(symbol)
            existing_shadow = self._shadow_positions.get(symbol)

        # === Manual mode gate ===
        # If the user has locked this symbol into manual mode on EITHER
        # real or shadow track, ignore new signals entirely — no open, no
        # reverse. The operator wants to manage this trade by hand.
        if existing_real and existing_real.get('manual_mode'):
            print(f"[TM] {symbol} in manual mode (real) — signal ignored")
            log_activity(symbol, 'skipped', 'Ручний режим (real) — сигнал проігноровано', side=side, source='TM')
            return {'status': 'duplicate', 'reason': 'manual mode (real) — signal ignored'}
        if existing_shadow and existing_shadow.get('manual_mode'):
            print(f"[TM] {symbol} in manual mode (shadow) — signal ignored")
            log_activity(symbol, 'skipped', 'Ручний режим (paper) — сигнал проігноровано', side=side, source='TM')
            return {'status': 'duplicate', 'reason': 'manual mode (shadow) — signal ignored'}

        # === Fuel Auto-Filter interception ===
        # While FF is ON, every coin the main flow would open is QUEUED in the
        # ❤️ FF base instead of opening now. (FF's own opens use bypass_gates and
        # never reach here.)
        #
        # Routing rule:
        #   • no position                     → queue the signal.
        #   • OPPOSITE position + «реверс через Чергу-2» ON → queue it too, so the
        #     reversal is decided by Queue 2's FULL algorithm (SCORE+CTR). The Q2
        #     engine closes the opposite trade only when the signal is ready to
        #     open — NOT on the bare signal.
        #   • SAME-dir position               → NOT queued → handled as duplicate.
        # 🏦 TM має ПРІОРИТЕТ (вимога 27.10): коли сигнал піде в РЕАЛЬНУ книгу,
        # paper-угода по монеті не враховується — ні для черги, ні для дублю.
        _real_possible = self.real_open_possible(symbol)
        if _real_possible:
            existing_shadow_for_route = None
        else:
            existing_shadow_for_route = existing_shadow
        _pos = existing_real or existing_shadow_for_route
        _pos_side = _pos.get('side') if _pos else None
        _route_ff = (_pos is None)
        _opp_wait = False
        if _pos is not None and _pos_side and _pos_side != side:
            try:
                from detection.fuel_filter import get_fuel_filter
                _ffx = get_fuel_filter()
                if _ffx and _ffx.is_enabled():
                    _fs = _ffx.get_settings()
                    if _fs.get('queue2_enabled') and _fs.get('queue2_reverse_via_queue', True):
                        _route_ff = True   # opposite → let Queue 2 gate the reverse
                    # 🔄 ПРОТИЛЕЖНИЙ СИГНАЛ НЕ МАЄ ЗНИКАТИ. Раніше, коли реверс
                    # вимкнено, TM писав «тримаємо» — і сигнал губився назавжди
                    # (кейс ARBUSDT: ідеальний LONG о 15:02 випарувався, бот
                    # досидів у шорті до −8.58%). Тепер він СТАЄ В ЧЕРГУ і чекає
                    # закриття позиції; відкриє його двигун Черги-4.
                    elif self._settings.get('queue_opposite_signal', True):
                        _route_ff = True
                        _opp_wait = True
            except Exception:
                pass
        if _route_ff:
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff and ff.is_enabled():
                    _disp = ff.intercept(symbol, side, kind=opened_by,
                                         opp_wait=_opp_wait)
                    if _disp == 'queued':
                        if _opp_wait:
                            self._notify_opposite_queued(symbol, side, _pos_side, _pos)
                            return {'status': 'queued', 'is_paper': False,
                                    'reason': (f'ПРОТИЛЕЖНИЙ сигнал у Черзі-4 — '
                                               f'чекає закриття {_pos_side}')}
                        _rev = ' (реверс — коли пройде Чергу-2)' if _pos is not None else ''
                        return {'status': 'queued', 'is_paper': False,
                                'reason': f'у Черзі ❤️ Fuel Auto-Filter (чекає фільтр){_rev}'}
                    if _disp == 'blocked_dir':
                        # 🚦 ГОЛОВНА КНОПКА напрямку вимкнена — у чергу не взяли.
                        # ⚠️ Окремий рядок ОБОВ'ЯЗКОВИЙ: без нього значення
                        # провалилось би повз обидва `if` прямо у ПРЯМЕ
                        # ВІДКРИТТЯ нижче (там немає перевірки на '').
                        from detection import direction_gate as _dgm
                        return {'status': 'rejected', 'is_paper': False,
                                'reason': _dgm.live_reason(side) or
                                          f'Напрямок {side} вимкнено'}
                    if _disp == 'dropped':
                        # An enabled queue (Q2) OWNED but REJECTED it (CTR gate) —
                        # NOT queued, NOT opened (and NOT reversed). The marker must
                        # say so, not lie «queued». (Q1 off ≠ signal goes to Q1.)
                        return {'status': 'rejected', 'is_paper': False,
                                'reason': 'Черга-2 відкинула: CTR-нахил не в бік сигналу'}
                    # '' → both queues OFF → falls through to a direct open below.
                else:
                    log_activity(symbol, 'skipped', 'Fuel Auto-Filter вимкнено — сигнал іде повз черги', side=side, source='TM')
            except Exception as e:
                # An intercept EXCEPTION was the silent «signal disappears» bug —
                # now it's always recorded instead of vanishing.
                print(f"[TM] FF intercept error for {symbol}: {e}")
                log_activity(symbol, 'rejected', f'Помилка перехоплення Fuel-фільтром: {e}', side=side, source='TM')

        # === 📐 ГЛОБАЛЬНІ ВОРОТА РІВНІВ: Мін. R + ЦІЛЬ УГОДИ (=TP-2) ===
        # Сюди доходять ЛИШЕ прямі відкриття — сигнал, який не взяла жодна
        # черга (усі вимкнені / FF вимкнено). Раніше на цьому шляху не
        # рахувалось НІЧОГО: R не перевірявся, а 🧲 магніт не ставав ціллю
        # угоди — його потім, можливо, підхоплював `_pilot_tick`, і то лише
        # якщо автопілот увімкнений. Тобто «Мін. R» і «TP-2 з магніту»
        # фактично були налаштуваннями ОДНІЄЇ черги, а не бота.
        # ⚠️ Розрахунок ТОЙ САМИЙ (`ff.open_plan` → `_q4_expected_r`), другої
        # реалізації немає — інакше гейт і угода судились би різними числами.
        # ⚠️ Ціль кладемо ЗАВЖДИ (навіть коли поріг вимкнено): вибір цілі не
        # має залежати від того, чи судимо ми угоду за R.
        # ⚠️ Рахуємо, ЛИШЕ коли реально збираємось відкривати: якщо по монеті вже
        # стоїть позиція ТОГО САМОГО боку, нижче буде 'duplicate', і магніт із
        # контекстом цілей рахувались би даремно (це запит до біржі + важкий
        # `_pilot_context`).
        _held = (existing_real or existing_shadow_for_route) or None
        _same_side = bool(_held and _held.get('side') == side)
        try:
            from detection.fuel_filter import get_fuel_filter as _gff
            _ff2 = None if _same_side else _gff()
            if _ff2 is not None and hasattr(_ff2, 'open_plan'):
                _r, _rdet, _robj = _ff2.open_plan(symbol, side)
                _min_r = _ff2.min_open_r()
                if _min_r > 0 and _r is not None and _r < _min_r:
                    log_activity(symbol, 'skipped',
                                 f'📐 R замалий: {_rdet} — потрібно ≥{_min_r:g}R, '
                                 f'угоду не відкриваємо',
                                 side=side, source='TM')
                    return {'status': 'rejected', 'is_paper': False,
                            'reason': f'очікуваний R {_r} < порогу {_min_r:g}R'}
                if _robj:
                    self.set_pending_objective(symbol, _robj)
        except Exception as e:
            # Гейт НЕ блокує на своїй же помилці: вигаданої відмови не даємо.
            print(f"[TM] open-plan gate error for {symbol}: {e}")

        # === Real-money track ===
        # Runs whenever TM is enabled. Gated by the tradeable list AND max_open_positions.
        # If limit reached: signal goes to paper track instead (if test_mode on).
        real_opened = False
        real_reason = ''
        # 🔄 Реверс звільняє власне місце (одна угода закривається, одна
        # відкривається), тож стеля `max_open_positions` його не блокує.
        _reversing = bool(allow_reverse and existing_real
                          and existing_real.get('side') != side)
        at_limit = self._at_max_positions() and not _reversing

        if enabled and not at_limit:
            if existing_real:
                if existing_real['side'] == side:
                    # Same direction — already in this trend, no new trade.
                    log_activity(symbol, 'skipped', 'Вже в угоді (real, той самий напрямок) — сигнал ігнорується', side=side, source='TM')
                    return {'real_opened': False, 'status': 'duplicate',
                            'reason': f'already holding {side} (real) — no new trade'}
                else:
                    # OPPOSITE direction — flip only if auto-reverse is enabled.
                    if not allow_reverse:
                        print(f"[TM] {symbol}: opposite signal but reverse-on-signal "
                              f"OFF — holding {existing_real['side']}")
                        log_activity(symbol, 'skipped', f'Протилежний сигнал, але «Reverse on opposite signal» ВИМКНЕНО — тримаємо {existing_real["side"]} (real)', side=side, source='TM')
                        return {'status': 'duplicate', 'reason':
                                f'opposite signal, but "Reverse on opposite signal" '
                                f'is OFF — holding {existing_real["side"]} position'}
                    # 🔄 РЕВЕРС (вимога 30.10): сигнал пройшов усі ворота, а по
                    # монеті стоїть протилежна угода → спершу ПОВНІСТЮ закрити її
                    # НА БІРЖІ і дочекатись підтвердження, і лише потім відкривати
                    # нову. Без підтвердження нову НЕ відкриваємо: в one-way
                    # режимі Bybit зустрічний ордер не відкрив би угоду, а лише
                    # зменшив/перевернув стару.
                    _old = existing_real['side']
                    if not self._is_tradeable(symbol):
                        # Нова угода в реальну книгу однаково не піде (TRD
                        # вимкнено) — закривати реальну заради нічого не можна.
                        log_activity(symbol, 'skipped',
                                     f'🔄 Реверс {_old} → {side}: TRD вимкнено — реальну '
                                     f'{_old} не чіпаємо', side=side, source='TM')
                        return {'real_opened': False, 'status': 'rejected',
                                'reason': f'{symbol}: TRD вимкнено — реверс не виконано'}
                    print(f"[TM] 🔄 Reverse signal for {symbol}: "
                          f"closing {_old} on exchange → opening {side}")
                    log_activity(symbol, 'signal',
                                 f'🔄 Реверс: протилежний сигнал {side} — закриваю {_old} '
                                 f'на біржі, потім відкриваю {side}', side=side, source='TM')
                    _flat_ok, _flat_why = self._flatten_on_exchange(symbol)
                    if not _flat_ok:
                        log_activity(symbol, 'rejected',
                                     f'🔄 Реверс зупинено: {_old} на біржі НЕ закрилась '
                                     f'({_flat_why}) — {side} НЕ відкриваємо, угода лишається',
                                     side=side, source='TM')
                        self._notify(f"⚠️ 🔄 Реверс <b>#{symbol}</b> зупинено: {_old} на "
                                     f"біржі не закрилась ({_flat_why}). {side} не відкрито.",
                                     category='trades')
                        return {'real_opened': False, 'status': 'rejected',
                                'reason': f'reverse-close not confirmed: {_flat_why}'}
                    try:
                        _px = self._get_current_price(symbol) or entry_price
                        self._close_position(symbol, _px, reason='reverse_signal',
                                             exchange_done=True)
                    except Exception as e:
                        print(f"[TM] ❌ Reverse-close bookkeeping failed for {symbol}: {e}")
                        return {'real_opened': False, 'status': 'rejected',
                                'reason': f'reverse-close failed: {e}'}
                    res = self._open_position(symbol, side, entry_price, opened_by) or {}
                    if res.get('ok'):
                        real_opened = True
                    else:
                        real_reason = res.get('reason', 'reverse-open blocked')
                        log_activity(symbol, 'rejected',
                                     f'🔄 Реверс: {_old} закрито на біржі, але {side} не '
                                     f'відкрилась — {real_reason}', side=side, source='TM')
            else:
                # No existing real position
                if self._is_tradeable(symbol):
                    res = self._open_position(symbol, side, entry_price, opened_by) or {}
                    if res.get('ok'):
                        real_opened = True
                    else:
                        real_reason = res.get('reason', 'open blocked')
                else:
                    real_reason = f'{symbol} not in tradeable list (real)'
        elif enabled and at_limit:
            # Max positions reached — log it but don't block paper track
            real_reason = (f'max open positions '
                           f'({self._settings.get("max_open_positions", 10)}) reached')
            print(f"[TM] ℹ️ {real_reason}, {symbol} signal → Test Mode")

        if real_opened:
            _info = self._entry_info_text(symbol, is_paper=False)
            # Реальна позиція вже у книзі — покласти на неї походження ДО логу.
            try:
                _rp = self._positions.get(symbol)
                if _rp is not None and not _rp.get('origin_trace'):
                    _rp['origin_trace'] = self._take_origin_trace(symbol)
                    _obj0 = self._take_pending_objective(symbol)
                    if _obj0:
                        _rp['pilot_objective'] = _obj0
                pos = _rp or {}
            except Exception:
                pos = {}
            log_activity(symbol, 'opened',
                         f'Відкрито реальну позицію (TM) · {_pretty_ob(opened_by)}'
                         + (f' · {_info}' if _info else '')
                         + (f" · 🧬 {pos.get('origin_trace')}" if pos.get('origin_trace') else ''),
                         side=side, source='TM')
            # 🧪 14.12: паралельно — паперовий близнюк (реальна вже відкрита першою)
            _tw = self._paper_twin(symbol, side, entry_price, opened_by) if test_mode else {}
            return {'real_opened': True, 'status': 'opened', 'is_paper': False,
                    'paper_twin': bool((_tw or {}).get('ok'))}

        # === Paper (shadow) track ===
        # Independent of the real track. Runs on EVERY qualified signal
        # whenever test_mode is on — there is no tradeable gate here because
        # paper trades never touch real funds; the whole point is to measure
        # how the FULL strategy would have performed. The one exception: if
        # the real track just opened/holds this exact symbol, we skip the
        # shadow to avoid a redundant duplicate of a position we're already
        # tracking for real (the real trade is the source of truth for it).
        if test_mode and not real_opened:
            if existing_shadow:
                if existing_shadow['side'] == side:
                    log_activity(symbol, 'skipped', 'Вже в угоді (paper, той самий напрямок) — сигнал ігнорується', side=side, source='TM')
                    return {'status': 'duplicate',
                            'reason': f'already holding {side} (paper) — no new trade'}
                # OPPOSITE direction — flip only if auto-reverse is enabled.
                if not allow_reverse:
                    log_activity(symbol, 'skipped', f'Протилежний сигнал, але «Reverse on opposite signal» ВИМКНЕНО — тримаємо {existing_shadow["side"]} (paper)', side=side, source='TM')
                    return {'status': 'duplicate', 'reason':
                            f'opposite signal, but "Reverse on opposite signal" is '
                            f'OFF — holding {existing_shadow["side"]} paper position'}
                print(f"[TM] 🔄 [TEST] Reverse signal for {symbol}: "
                      f"closing {existing_shadow['side']} → opening {side}")
                try:
                    self._close_shadow(symbol, entry_price, reason='reverse_signal')
                except Exception as e:
                    print(f"[TM] ❌ [TEST] Reverse-close-shadow failed for {symbol}: {e}")
                    return {'status': 'rejected', 'reason': f'[TEST] reverse-close failed: {e}'}
                res = self._open_shadow(symbol, side, entry_price, opened_by) or {}
                if res.get('ok'):
                    _info = self._entry_info_text(symbol, is_paper=True)
                    log_activity(symbol, 'opened',
                                 f'Реверс (paper): {existing_shadow["side"]} → {side} · {_pretty_ob(opened_by)}' + (f' · {_info}' if _info else ''),
                                 side=side, source='TM')
                    return {'shadow_opened': True, 'status': 'opened', 'is_paper': True}
                log_activity(symbol, 'rejected', f'Реверс-відкриття (paper) відхилено: {res.get("reason", "blocked")}', side=side, source='TM')
                return {'shadow_opened': False, 'status': 'rejected', 'is_paper': True,
                        'reason': res.get('reason', 'shadow reverse-open blocked')}
            res = self._open_shadow(symbol, side, entry_price, opened_by) or {}
            if res.get('ok'):
                _info = self._entry_info_text(symbol, is_paper=True)
                log_activity(symbol, 'opened',
                             f'Пряме відкриття (paper) — черги не перехопили сигнал · {_pretty_ob(opened_by)}' + (f' · {_info}' if _info else ''),
                             side=side, source='TM')
                return {'shadow_opened': True, 'status': 'opened', 'is_paper': True}
            log_activity(symbol, 'rejected', f'Paper-відкриття відхилено: {res.get("reason", "shadow open blocked")}', side=side, source='TM')
            return {'shadow_opened': False, 'status': 'rejected', 'is_paper': True,
                    'reason': res.get('reason', 'shadow open blocked')}

        # Neither track acted — report why so the marker isn't "unknown".
        if not enabled and not test_mode:
            real_reason = real_reason or 'TM is disabled and Test Mode is off — nothing to open'
        log_activity(symbol, 'skipped', real_reason or 'сигнал не оброблено (жоден трек не активний)', side=side, source='TM')
        return {'real_opened': False, 'shadow_opened': False, 'status': 'rejected',
                'reason': real_reason or 'signal not actioned'}
    
    def on_choch_event(self, symbol: str, direction: str, level: float, bar_t):
        """Called by SMC scanner for EVERY CHoCH detected (regardless of dedup/HTF).
        
        Used to evaluate exit rules:
          - Reverse SMC (CHoCH only): close position when opposite CHoCH appears
          - Forecast 1H Confluence: close when opposite CHoCH AND Forecast 1H also opposite
        
        Both rules work on real (when TM enabled) and shadow (when test_mode on)
        positions. Telegram notifications are sent regardless.
        """
        s = self._settings
        with self._lock:
            real = self._positions.get(symbol)
            shadow = self._shadow_positions.get(symbol)
        
        # Pick whichever position exists (real takes precedence)
        pos = real or shadow
        if not pos:
            return
        
        # === Manual mode gate ===
        # CHoCH-driven exits (Reverse SMC, Forecast 1H Confluence) are
        # AUTOMATIC and therefore bypassed in manual mode. Manual SL/TP
        # and force-close remain the only ways out.
        # 🤖 Угоду ШІ CHoCH-виходи бота теж не чіпають (її веде лише ШІ).
        if pos.get('manual_mode') or self._ai_owned(pos):
            return
        
        # Record this CHoCH in the evaluator state (whether same-dir or opposite).
        # The evaluator scores opposite CHoCH as a strong negative and same-dir
        # as a small positive — it needs to see ALL CHoCH events after open.
        choch_record = {
            'dir': direction,
            't': float(bar_t) if bar_t else time.time(),
            'level': float(level) if level else None,
        }
        with self._lock:
            if real and symbol in self._pos_state:
                self._pos_state[symbol]['last_choch_after_open'] = choch_record
            if shadow and symbol in self._shadow_pos_state:
                self._shadow_pos_state[symbol]['last_choch_after_open'] = choch_record
        
        pos_dir = 'bull' if pos['side'] == 'LONG' else 'bear'
        if direction == pos_dir:
            return  # same-direction CHoCH — not a reversal

        # 🔄 «Реверс через Чергу-2»: when ON, a bare opposite CHoCH must NOT close
        # the position here — the reversal is owned by Queue 2, which closes the
        # opposite trade only AFTER the opposite signal fully passes its algorithm
        # (SCORE+CTR). Otherwise this raw-CHoCH close would bypass Queue 2.
        try:
            from detection.fuel_filter import get_fuel_filter
            _ffx = get_fuel_filter()
            if _ffx and _ffx.is_enabled():
                _fs = _ffx.get_settings()
                if _fs.get('queue2_enabled') and _fs.get('queue2_reverse_via_queue', True):
                    return
        except Exception:
            pass

        # === Forecast 1H Confluence Close ===
        # Highest priority: if both LTF reverse AND Forecast 1H opposite, close.
        if s.get('use_forecast_1h_close'):
            forecast = self._get_forecast_1h(symbol)
            if forecast and forecast.get('side') in (1, -1):
                forecast_dir = 'bull' if forecast['side'] == 1 else 'bear'
                if forecast_dir == direction:
                    # Confluence! Forecast and CHoCH both oppose position
                    current_price = self._get_current_price(symbol) or pos['entry_price']
                    if real:
                        self._close_position(symbol, current_price,
                                              reason='forecast_1h_confluence')
                    elif shadow:
                        self._close_shadow(symbol, current_price,
                                            reason='forecast_1h_confluence')
                    return  # closed; don't fall through to plain reverse

        # === Plain Reverse SMC (CHoCH only) ===
        if s.get('use_reverse_smc'):
            current_price = self._get_current_price(symbol) or pos['entry_price']
            if real:
                self._close_position(symbol, current_price, reason='reverse_smc')
            elif shadow:
                self._close_shadow(symbol, current_price, reason='reverse_smc')
    
    def on_main_ob_update(self, symbol: str, ob_data: Optional[Dict] = None):
        """Called by SMC scanner whenever any OB might have changed for `symbol`.
        
        TM reads its CONFIGURED `opposite_ob_exit_timeframe` from DB and
        evaluates the rule against that. The `ob_data` parameter is kept
        for backward compatibility but is no longer the source of truth —
        the configured TF may differ from whatever ob_data the scanner
        passes (e.g. user picked 1h exit but scanner passed 15m main-TF
        OB). DB read ensures we always check the right TF.
        
        Implements the "opposite-OB exit" rule: if a position is open and
        the OB on the configured TF has the OPPOSITE bias to the position's
        direction, close immediately. Triggered by bias-non-None — bias=None
        means "no valid OB right now" and is ignored (no signal to act on).
        
        Why hooked here vs in _tick: shadow positions aren't monitored on
        price ticks (they're event-driven), and the OB bias only changes
        when the scanner re-runs the detector. Calling this from inside
        the scanner's per-symbol pass means we react in the same pass
        that computed the new OB — no polling, no race window.
        
        Gate: the global `use_opposite_ob_exit` toggle (Off by default) OR the
        per-position `opp_ob_exit` flag (column «🧱 OB», manual or auto from
        the 🔔 VSV-SBR alert). Each book (real / paper) is checked apart.
        """
        s = self._settings
        glob = bool(s.get('use_opposite_ob_exit'))

        with self._lock:
            real = self._positions.get(symbol)
            shadow = self._shadow_positions.get(symbol)

        # 🧱 Правило діє ПО КОЖНІЙ КНИЗІ окремо (вимога 22.10): глобальний
        # тумблер Exit Rules АБО пер-угодний `opp_ob_exit` (колонка «🧱 OB»
        # у таблицях угод — вмикається вручну або автоматично сигналом
        # 🧠 VSV-Decision). Пер-угодний діє НЕЗАЛЕЖНО від глобального.
        books = []
        for is_sh, pos in ((False, real), (True, shadow)):
            if pos and (glob or pos.get('opp_ob_exit')):
                books.append((is_sh, pos))
        if not books:
            return

        # Read OB at the configured exit TF from DB.
        # We don't trust ob_data parameter — scanner may have passed a
        # different TF's OB. The DB row at our configured TF is authoritative.
        exit_tf = s.get('opposite_ob_exit_timeframe', '15m')
        try:
            from storage.db_operations import get_db
            row = get_db().get_smc_ob_state(symbol, exit_tf)
        except Exception as e:
            print(f"[TM] opposite_ob_exit DB read error for {symbol}@{exit_tf}: {e}")
            return

        if row is None or not row.get('bias'):
            # Either scanner never computed this TF, or no valid OB right now.
            # Don't treat absence as opposite signal; OBs come and go on every
            # mitigation, and we'd churn closes.
            return
        for is_sh, pos in books:
            # 📌 Manual / 🤖 угода ШІ — автоматичний вихід за Opposite OB не діє.
            if self._auto_locked(pos):
                continue
            self._opp_ob_check(symbol, pos, is_sh, exit_tf, row)

    def _opp_ob_check(self, symbol: str, pos: Dict, is_shadow: bool,
                      exit_tf: str, row: Dict) -> None:
        """🧱 Одна КНИГА правила Opposite OB Exit (рядок OB уже прочитано)."""
        ob_bias = row['bias']
        pos_long = pos['side'] == 'LONG'

        # 🧱 ЛИШЕ НОВИЙ БЛОК. Раніше тут перевірявся лише БІАС поточного рядка —
        # тобто СТАН, а не подія. Протилежний OB міг висіти на графіку ще ДО
        # відкриття угоди, і найближчий скан одразу її закривав. Саме це й
        # сталось із MNTUSDT: о 23:28:50 авто-SL писав «OB на 15M протилежний
        # (BULLISH)» — блок уже був там, — а о 23:41 це ж правило закрило шорт.
        # Правило користувача: закриваємо, коли протилежний OB САМЕ З'ЯВИВСЯ.
        # ⚠️ Для пер-угодного тумблера, увімкненого посеред угоди, база — блок
        # на момент ВМИКАННЯ: те, що вже висіло, подією не є.
        base = self._opp_ob_baseline(symbol, pos, exit_tf, row, is_shadow)
        if base is None:
            return    # базу щойно зафіксували — це стан на вході, не подія

        cur_bt = row.get('bar_time')
        is_new = bool(cur_bt) and (base.get('bar_time') is None
                                   or int(cur_bt) > int(base['bar_time']))
        if not is_new:
            return    # той самий (або старіший) блок, що вже був — не подія

        # OB is opposite when:
        #   position LONG  and OB BEARISH   → close
        #   position SHORT and OB BULLISH   → close
        is_opposite = ((pos_long and ob_bias == 'BEARISH')
                       or (not pos_long and ob_bias == 'BULLISH'))
        if not is_opposite:
            # Новий блок, але В НАШ бік — він підтримує позицію. Зсуваємо базу,
            # щоб наступний протилежний блок теж рахувався НОВИМ саме від нього.
            base['bar_time'] = int(cur_bt)
            self._persist_book(is_shadow)
            return

        # === Close ===
        current_price = self._get_current_price(symbol) or pos['entry_price']
        ob_tag = (row.get('created_by_tag') or '').upper()
        _via = (' · тумблер угоди'
                + (' (🧠 авто)' if pos.get('opp_ob_exit_by') == 'auto' else '')
                if pos.get('opp_ob_exit') and not self._settings.get('use_opposite_ob_exit')
                else '')
        # Diagnostic log so user can correlate exits with OB events
        print(f"[TM] 🔃 Opposite OB exit triggered for {symbol} "
              f"({pos['side']} → NEW opposite OB={ob_bias}/{ob_tag or '?'} "
              f"@ {exit_tf}, bar_time={cur_bt}){_via}")
        try:
            from detection.activity_log import log_activity
            _bt = time.strftime('%d.%m %H:%M', time.gmtime(int(cur_bt) / 1000.0))
            log_activity(symbol, 'closed',
                         f'🧱 НОВИЙ протилежний OB на {exit_tf.upper()} '
                         f'({ob_bias}{", " + ob_tag if ob_tag else ""}, '
                         f'утв. {_bt} UTC) → закриття {pos["side"]}{_via}',
                         side=pos['side'], source='TM')
        except Exception:
            pass

        if is_shadow:
            self._close_shadow(symbol, current_price,
                                reason='opposite_ob_exit')
        else:
            self._close_position(symbol, current_price,
                                  reason='opposite_ob_exit')

    # 🚨 Рівні сигнальної колонки 🔔 VSV-SBR, що означають «угода має
    # тенденцію до закриття» → авто-вмикання 🧱 Opposite OB Exit по угоді.
    # 🔔 З 29.10 🚨 живе на VSV-SBR: «тенденція до закриття» = ЛИШЕ протилежний
    # сигнал SBR, що зʼявився під час угоди ('against'). 'pre' (протилежний, але
    # ще до входу) і 'none' (сигналу немає) — запамʼятовуються, нічого не вмикають.
    MMD_CLOSE_LEVELS = ('against',)
    MMD_KNOWN_LEVELS = ('ok', 'against', 'pre', 'none')

    @classmethod
    def opp_ob_auto_action(cls, prev_lvl, lvl, on: bool, by: str):
        """ЧИСТА: що зробити з пер-угодним 🧱 тумблером при зміні рівня 🚨.

        → True (увімкнути) · False (вимкнути) · None (нічого).
        • ПЕРЕХІД у «тенденцію до закриття» (з ✓ OK або перший показ) і тумблер
          вимкнений → увімкнути;
        • ✓ OK і тумблер увімкнув САМЕ АВТОМАТ → вимкнути (за станом, не
          лише на переході — щоб пропущений перехід не «залипав»).
          ⚠️ Увімкнений ЛЮДИНОЮ автомат не вимикає — рішення людини сильніше.
        • Реагуємо лише на ПЕРЕХОДИ: якщо людина вимкнула тумблер посеред
          «поганого» стану, автомат не вмикає його знову до наступного переходу.
        """
        bad = lvl in cls.MMD_CLOSE_LEVELS
        prev_bad = prev_lvl in cls.MMD_CLOSE_LEVELS
        if bad and not prev_bad and not on:
            return True
        # ⚠️ Вимкнення — за СТАНОМ, а не за переходом: ✓ OK + тумблер увімкнув
        # автомат → вимикаємо завжди (інакше пропущений перехід — рестарт,
        # такт без даних — лишав 🧱 увімкненим назавжди, кейс 22.10).
        if lvl == 'ok' and on and by == 'auto':
            return False
        return None

    def apply_mmd_alert(self, symbol: str, is_shadow: bool,
                        alert: Optional[Dict]) -> Optional[bool]:
        """🚨→🧱 Застосувати рівень сигнальної колонки до пер-угодного тумблера.

        Кличе двигун FF (`_mm_capture`) на кожному такті для КОЖНОЇ відкритої
        позиції. Останній рівень живе НА ПОЗИЦІЇ (`mmd_alert_lvl`) і
        персиститься разом із нею — рестарт не створює «фальшивого переходу».
        📌 Manual-угоди автомат не чіпає (жодних автоматичних важелів)."""
        lvl = (alert or {}).get('level')
        if lvl not in self.MMD_KNOWN_LEVELS:
            return None
        store = self._shadow_positions if is_shadow else self._positions
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return None
            prev = pos.get('mmd_alert_lvl')
            changed = prev != lvl
            pos['mmd_alert_lvl'] = lvl
            on = bool(pos.get('opp_ob_exit'))
            by = pos.get('opp_ob_exit_by') or ''
            locked = self._auto_locked(pos)
            # 🤖 Автоконтроль вимкнено (деф.) → рівень лише запамʼятовуємо,
            # тумблер угоди не чіпаємо.
            auto_on = bool(self._settings.get('opp_ob_auto_enabled', False))
        act = None if (locked or not auto_on) else self.opp_ob_auto_action(prev, lvl, on, by)
        if act is None:
            if not changed:
                return None
            try:
                if is_shadow:
                    self._persist_shadow_positions()
                else:
                    self._persist_positions()
            except Exception:
                pass
            return None
        _ua = {'ok': '✓ за угодою', 'against': '⚠ ПРОТИ угоди',
               'pre': '⚑ проти ще до входу', 'none': '— сигналу немає'}
        self.update_opp_ob_exit(symbol, act, is_shadow=is_shadow, origin='auto',
                                reason=f'🚨 VSV-SBR: {_ua.get(lvl, lvl)}'
                                       + (f' · {alert.get("text")}' if alert.get('text') else ''))
        return act

    def update_opp_ob_exit(self, symbol: str, enabled: bool,
                           is_shadow: bool = False, origin: str = 'user',
                           reason: str = '') -> Dict:
        """🧱 Пер-угодний тумблер Opposite OB Exit (колонка «🧱 OB»).

        Діє НЕЗАЛЕЖНО від глобального `use_opposite_ob_exit`. `origin='auto'`
        — перемкнув сигнал 🚨 VSV-SBR (FF), `'user'` — людина. Позначка
        `opp_ob_exit_by` показує, хто ввімкнув. Вимкнення знімає і базу блоку
        цієї книги (повторне ввімкнення зафіксує нову)."""
        store = self._shadow_positions if is_shadow else self._positions
        kind = 'shadow' if is_shadow else 'real'
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return {'ok': False, 'reason': f'No open {kind} position for {symbol}'}
            was = bool(pos.get('opp_ob_exit'))
            if enabled:
                pos['opp_ob_exit'] = True
                pos['opp_ob_exit_by'] = 'auto' if origin == 'auto' else 'user'
            else:
                pos.pop('opp_ob_exit', None)
                pos.pop('opp_ob_exit_by', None)
                self._opp_ob_base.pop(self._exit_key(symbol, is_shadow), None)
            updated = dict(pos)
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception as e:
            print(f"[TM] opp-ob-exit persist warn for {symbol}: {e}")
        if was != bool(enabled):
            try:
                from detection.activity_log import log_activity
                who = '🤖 Бот (🔔 VSV-SBR)' if origin == 'auto' else '✏️ Користувач'
                log_activity(symbol, 'sltp',
                             f'{who}: 🧱 Opposite OB Exit по угоді '
                             f'{"УВІМКНЕНО" if enabled else "ВИМКНЕНО"}'
                             + (f' · {reason}' if reason else '')
                             + (' (paper)' if is_shadow else ''),
                             side=pos.get('side'),
                             source='TM' if origin == 'auto' else 'user',
                             extra={'origin': origin, 'is_shadow': is_shadow})
            except Exception:
                pass
        return {'ok': True, 'position': updated, 'opp_ob_exit': bool(enabled)}

    SBR_EXIT_TF_CHOICES = ('any', '1h', '4h')

    @staticmethod
    def pos_sbr_exit_tfs(pos: Dict) -> tuple:
        """TF пер-угодного 🔔 SBR-виходу: '1h' / '4h' / 'any' (будь-який)."""
        tf = str((pos or {}).get('sbr_exit_tf') or 'any').lower()
        return (tf,) if tf in ('1h', '4h') else ('1h', '4h')

    def update_sbr_exit(self, symbol: str, enabled: bool, tf: str = 'any',
                        is_shadow: bool = False) -> Dict:
        """🔔 Пер-угодний тумблер «VSV-SBR проти → вихід» (колонка «🔔 SBR»).

        Діє НЕЗАЛЕЖНО від глобального `use_sbr_exit`; TF сигналу — свій для
        угоди: '1h' / '4h' / 'any' (будь-який із двох). Алгоритм той самий
        (`_sbr_exit_reason`): закриває лише сигнал, що зʼявився ПІСЛЯ входу;
        увімкнений «🔔⏳ трейл» у Exit Rules діє і тут."""
        tf = str(tf or 'any').lower()
        if tf not in self.SBR_EXIT_TF_CHOICES:
            tf = 'any'
        store = self._shadow_positions if is_shadow else self._positions
        kind = 'shadow' if is_shadow else 'real'
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return {'ok': False, 'reason': f'No open {kind} position for {symbol}'}
            was = (bool(pos.get('sbr_exit_on')), pos.get('sbr_exit_tf'))
            if enabled:
                pos['sbr_exit_on'] = True
                pos['sbr_exit_tf'] = tf
            else:
                pos.pop('sbr_exit_on', None)
                pos.pop('sbr_exit_tf', None)
                # Трейл, озброєний цим тумблером, без правила не має сенсу.
                if not self._settings.get('use_sbr_exit'):
                    pos.pop('sbr_trail', None)
            now_ = (bool(pos.get('sbr_exit_on')), pos.get('sbr_exit_tf'))
            updated = dict(pos)
        self._persist_book(is_shadow)
        if was != now_:
            try:
                from detection.activity_log import log_activity
                lab = {'1h': '1H', '4h': '4H'}.get(tf, '1H або 4H')
                log_activity(symbol, 'sltp',
                             f'✏️ Користувач: 🔔 VSV-SBR проти → вихід по угоді '
                             + (f'УВІМКНЕНО (сигнал {lab})' if enabled else 'ВИМКНЕНО')
                             + (' (paper)' if is_shadow else ''),
                             side=updated.get('side'), source='user',
                             extra={'is_shadow': is_shadow, 'sbr_exit_tf': tf if enabled else None})
            except Exception:
                pass
        return {'ok': True, 'position': updated, 'sbr_exit_on': bool(enabled),
                'sbr_exit_tf': tf if enabled else None}

    # ------------------------------------------------------------------
    # 🔮 Forecast 1H / 4H та 🧠 Decision Center як САМОСТІЙНІ правила виходу
    # ------------------------------------------------------------------
    # Перевіряти прогноз/Decision на КОЖЕН тік монітора (деф. 4с) немає сенсу:
    # прогноз перераховується значно рідше, а Decision — важкий. Тому пер-монетний
    # throttle. 20с < будь-якого реального темпу зміни вердикту, тож реакція
    # лишається практично миттєвою.
    SIGNAL_EXIT_TTL = 20.0

    @staticmethod
    def _opposite_of(side: str) -> str:
        return 'SHORT' if side == 'LONG' else 'LONG'

    def _signal_exit_reason(self, symbol: str, pos: Dict) -> Optional[tuple]:
        """(reason_code, людський опис) якщо правила виходу кажуть «закривай»,
        інакше None.

        Три правила, кожне зі своїм тумблером (усі дефолт OFF):
          • `use_forecast_1h_exit` — Forecast 1H став ПРОТИЛЕЖНИЙ до позиції;
          • `use_forecast_4h_exit` — те саме для 4H;
          • `use_decision_exit`    — вердикт Decision Center протилежний.

        **Режим комбінування** — `signal_exit_mode`:
          • `'or'`  (ДЕФОЛТ) — КОЖНЕ працює САМОСТІЙНО: спрацювало будь-яке →
                     вихід. Це поведінка, яка була до появи режиму.
          • `'and'` — вихід ЛИШЕ коли ВСІ УВІМКНЕНІ правила одночасно проти
                     позиції. Одне увімкнене правило → 'and' збігається з 'or'.
                     Строгіший режим: менше передчасних виходів, але й довше
                     тримаємо угоду проти першого попередження.

        НЕ плутати з `use_forecast_1h_close` — той «конфлюенс», йому потрібен ще
        й розворот LTF. Тут достатньо самих вердиктів.
        ⚠️ Протилежним вважається ЛИШЕ явний зустрічний бік. Нейтраль / «немає
        даних» позицію НЕ закривають — інакше кожна пауза в прогнозі вибивала б
        з ринку. У режимі 'and' нейтраль ще й ЛАМАЄ збіг (це не «проти»)."""
        s = self._settings
        side = pos.get('side')
        if side not in ('LONG', 'SHORT'):
            return None
        opp = self._opposite_of(side)
        want_f1 = bool(s.get('use_forecast_1h_exit'))
        want_f4 = bool(s.get('use_forecast_4h_exit'))
        want_dc = bool(s.get('use_decision_exit'))
        if not (want_f1 or want_f4 or want_dc):
            return None
        mode = str(s.get('signal_exit_mode', 'or') or 'or').lower()
        if mode not in ('or', 'and'):
            mode = 'or'

        # 🎯 «ЧІТКО ВИЗНАЧЕНЕ» значення. Вердикт годиться для рішення ЛИШЕ коли
        # він однозначний: рівно LONG або SHORT. Нейтраль, «немає даних» і бік із
        # впевненістю НИЖЧЕ порога `signal_exit_min_conf` — це НЕ визначено, тож
        # ЧЕКАЄМО, поки визначиться чітко (а не трактуємо як згоду чи відмову).
        try:
            min_conf = float(s.get('signal_exit_min_conf', 0) or 0)
        except (TypeError, ValueError):
            min_conf = 0.0

        def _verdict(raw_side, conf, label):
            """(«проти?», «визначено?», опис) для одного вердикту."""
            _s = raw_side if raw_side in ('LONG', 'SHORT') else None
            try:
                _c = float(conf) if conf is not None else None
            except (TypeError, ValueError):
                _c = None
            if _s is None:
                return False, False, f'{label} нейтраль/немає'
            if min_conf > 0 and (_c is None or _c < min_conf):
                # Бік є, але впевненість нижче порога → вважаємо НЕвизначеним.
                return False, False, (f'{label} {_s} '
                                      f'{("%g%%" % _c) if _c is not None else "?"} '
                                      f'< поріг {min_conf:g}% — не чітко')
            return (_s == opp), True, (f'{label} {_s}'
                                       + (f' ({_c:g}%)' if _c is not None else ''))

        # Збираємо вердикти УВІМКНЕНИХ правил: (код, «проти?», «визначено?», опис).
        checks = []
        if want_f1 or want_f4:
            fc = self._get_forecast_both(symbol) or {}
            _side_of = lambda v: ('LONG' if v == 1 else ('SHORT' if v == -1 else None))
            if want_f1:
                _h, _d, _t = _verdict(_side_of(fc.get('f1_side')),
                                      fc.get('f1_conf'), 'Forecast 1H')
                checks.append(('forecast_1h_exit', _h, _d, _t))
            if want_f4:
                _h, _d, _t = _verdict(_side_of(fc.get('f4_side')),
                                      fc.get('f4_conf'), 'Forecast 4H')
                checks.append(('forecast_4h_exit', _h, _d, _t))
        if want_dc:
            try:
                px = self._get_current_price(symbol) or pos.get('entry_price')
                dc = self.compute_decision(symbol, px) or {}
            except Exception:
                dc = {}
            _h, _d, _t = _verdict(str(dc.get('recommended') or '').upper() or None,
                                  dc.get('confidence'), 'Decision')
            checks.append(('decision_exit', _h, _d, _t))

        if not checks:
            return None

        if mode == 'and':
            # ВСІ увімкнені мусять бути ЧІТКО ВИЗНАЧЕНІ і проти позиції.
            # Хоч один невизначений (нейтраль / слабка впевненість) → ЧЕКАЄМО.
            if not all(det for _c, _h, det, _d in checks):
                return None
            if not all(hit for _c, hit, _det, _d in checks):
                return None
            _all = ' + '.join(d for _c, _h, _det, d in checks)
            # Один увімкнений критерій — це не «комбінація»: лишаємо його ВЛАСНИЙ
            # код причини, щоб бейдж у таблиці закритих не збіднювався до
            # загального «AND».
            if len(checks) == 1:
                return (checks[0][0], f'{checks[0][3]} — проти {side}')
            return ('signal_exit_and',
                    f'AND: {_all} — усі проти {side}')

        # 'or' — перше ж ЧІТКО ВИЗНАЧЕНЕ спрацювання. Невизначений вердикт
        # (нейтраль / слабка впевненість) просто пропускаємо — чекаємо далі.
        for code, hit, det, desc in checks:
            if det and hit:
                return (code, f'{desc} — проти {side}')
        return None

    @staticmethod
    def _exit_key(symbol: str, is_shadow: bool) -> str:
        """Ключ тротлу правил виходу — СИМВОЛ + КНИГА.

        ⚠️ Раніше ключем був лише символ, і коли по монеті стояли ОБИДВІ
        позиції (реальна + паперова), перша ж перевірка «з'їдала» вікно
        `SIGNAL_EXIT_TTL`, а друга книга тихо лишалась БЕЗ правил виходу.
        Той самий дефект уже ловили на `_pilot_at` (кейс TRXUSDT).
        """
        return f"{symbol}|{'S' if is_shadow else 'R'}"

    def _mm_flat_drop_if_idle(self, symbol: str):
        """Зняти таймер «VSV без напрямку», якщо по монеті не лишилось позицій.

        ⚠️ Таймер СПІЛЬНИЙ для обох книг (VSV — показник монети), тож закриття
        ОДНІЄЇ позиції його знімати не має: друга книга ще в угоді, і після
        скидання їй довелося б заново набирати підтвердження.
        """
        try:
            with self._lock:
                alive = (symbol in (self._positions or {})
                         or symbol in (self._shadow_positions or {}))
        except Exception:
            alive = False
        if not alive:
            self._mm_flat_since.pop(str(symbol).upper(), None)
            self._mm_against_since.pop(str(symbol).upper(), None)

    def _mm_flat_exit_reason(self, symbol: str, pos: Dict) -> Optional[tuple]:
        """🧮 «VSV LiQ втратив напрямок» → (reason_code, опис) або None.

        Вимога користувача (15.09) дослівно: «Додай вихід із угоди по показнику
        "🧮 VSV LiQ" — якщо нейтраль, закриваємо угоду».

        ⚠️ **ДЖЕРЕЛО — ТОЙ САМИЙ ЗНІМОК**, що малює колонку «🧮 VSV LiQ» у
        таблиці відкритих угод і рядок 🧮 VSV-монітора: `ff.mm_snapshot_for`.
        Свого розрахунку тут НЕМАЄ і бути не може — інакше бот закривав би
        угоду за числом, якого на екрані не видно (урок PD-зони).

        ⚠️ **«НЕМАЄ ДАНИХ» — ЦЕ НЕ «НЕЙТРАЛЬ».** Знімка по монеті може не бути
        взагалі: бот щойно піднявся, liq-map ще не зібрала рівні, монета щойно
        додана. Якби порожній рядок читався як рівновага, КОЖЕН рестарт
        закривав би ВСІ відкриті позиції. Немає рядка → правило мовчить (і
        таймер підтвердження скидається — стан невідомий, а не «тримається»).

        ⚠️ Знімок будується для монет У ВІДКРИТІЙ УГОДІ навіть при вимкненому
        🧮 VSV-моніторі, тож правило НЕ залежить від того тумблера.

        ⚠️ **ДВІ ВИТРИМКИ, КОЖНА СВОЯ** (вимога 20.09 — див. нижче): ⚖ рівновага
        тримає `mm_flat_exit_confirm_sec`, розворот ПРОТИ —
        `mm_against_exit_confirm_sec`. Одне поле на обидві події не годиться:
        вони різні за природою і за ціною помилки.
        """
        s = self._settings
        if not s.get('use_mm_flat_exit'):
            return None
        side = pos.get('side')
        if side not in ('LONG', 'SHORT'):
            return None
        sym = str(symbol).upper()
        row = None
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff is not None and hasattr(ff, 'mm_snapshot_for'):
                row = (ff.mm_snapshot_for([sym]) or {}).get(sym)
        except Exception:
            row = None
        if not row:
            self._mm_flat_since.pop(sym, None)
            self._mm_against_since.pop(sym, None)
            return None
        mm = row.get('mm')
        strength = row.get('strength')
        flat = mm not in ('LONG', 'SHORT')
        against = (mm == self._opposite_of(side))
        mode = str(s.get('mm_flat_exit_mode', 'flat') or 'flat').lower()
        hit = flat or (against and mode == 'flat_or_against')
        if not hit:
            # Напрямок тримає угоду → ОБИДВА таймери підтвердження ОБНУЛЯЄМО,
            # інакше короткий провал «накопичувався» б між епізодами.
            self._mm_flat_since.pop(sym, None)
            self._mm_against_since.pop(sym, None)
            return None
        now = time.time()
        _st = f' (сила {int(strength)}%)' if strength is not None else ''
        # ⏱ ДВА РІЗНІ ТАЙМЕРИ, І ЦЕ НАВМИСНО.
        # • ⚖ РІВНОВАГА — витримка проти МИГОТІННЯ біля межі |dir| ≤ 0.1: там
        #   показник стрибає між «рівновага» і «слабкий напрямок».
        # • 🔄 РОЗВОРОТ ПРОТИ — витримка проти ОДНОГО ТАКТУ зустрічного тиску
        #   (вимога 20.09, дослівно: «потрібно трішки витримки, бо секундна
        #   зміна і вибиває з угоди»). ⚠️ ЦЕ СКАСОВУЄ правило 18.09
        #   («коли "проти" то закривати відразу») — вимога змінилась, і замок
        #   переписано, а не «полагоджено».
        # Спільним полем їх робити НЕ МОЖНА: рівновага це «тиску немає»
        # (чекати дешево), а розворот це «тиск ПРОТИ» (чекати дорого), тож
        # числа тут різні за змістом і за ціною помилки.
        if against:
            # Таймер рівноваги знімаємо: він міряє САМЕ ⚖, і лишати його «в
            # спадок» розвороту не можна (і навпаки — нижче).
            self._mm_flat_since.pop(sym, None)
            a_since = self._mm_against_since.setdefault(sym, now)
            a_need = float(s.get('mm_against_exit_confirm_sec') or 0)
            a_held = now - float(a_since)
            if a_need > 0 and a_held < a_need:
                # Тримаємо угоду й ЧЕКАЄМО: розворот мусить протриматись. Якщо
                # VSV повернеться — таймер зніме гілка «напрямок тримає».
                return None
            _ah = f' · тримається {int(a_held)}с' if a_need > 0 else ''
            # ⚠️ ОКРЕМИЙ КОД ПРИЧИНИ (скарга 18.09: «монета закрилась саме по
            # протилежному значенню, а не рівновага — потрібно точно розрізнити
            # причини закриття»). Раніше обидві гілки віддавали `mm_flat_exit`,
            # і бейдж у таблиці та рядок у 🧾 Лозі підписували РОЗВОРОТ як
            # «⚖ рівновага» — тобто показували не те, що сталось.
            return ('mm_against_exit',
                    f'🧮 VSV LiQ розвернувся у {mm}{_st} — проти {side}{_ah}')
        self._mm_against_since.pop(sym, None)
        since = self._mm_flat_since.setdefault(sym, now)
        need = float(s.get('mm_flat_exit_confirm_sec') or 0)
        held = now - float(since)
        if need > 0 and held < need:
            return None
        _held = f' · тримається {int(held)}с' if need > 0 else ''
        return ('mm_flat_exit',
                f'🧮 VSV LiQ втратив напрямок — ⚖ рівновага{_st}{_held}')

    @staticmethod
    def sbr_exit_tfs(s: Dict) -> tuple:
        """TF правила 🔔 SBR-виходу. Обидва зняті → обидва (як у банера)."""
        tfs = tuple(tf for tf, k in (('1h', 'sbr_exit_1h'), ('4h', 'sbr_exit_4h'))
                    if (s or {}).get(k, True))
        return tfs or ('1h', '4h')

    @staticmethod
    def sbr_exit_hit(side, opened_at, snaps, tfs) -> Optional[tuple]:
        """🔔 Протилежний сигнал SBR, що зʼявився ПІСЛЯ входу. ЧИСТА.

        `snaps` — {'1h': {tail:[…]}, '4h': …} рушія; `tfs` — дозволені TF.
        Повертає (tf, сигнал) найсвіжішого протилежного сигналу з `close_t` >
        `opened_at`, або None. Невідомий час входу / бік → None: закривати
        угоду, не знаючи, коли вона відкрилась, не можна (сигнал ДО входу —
        не подія)."""
        sd = str(side or '').upper()
        if sd not in ('LONG', 'SHORT'):
            return None
        try:
            oa = float(opened_at or 0)
        except (TypeError, ValueError):
            oa = 0.0
        if oa <= 0:
            return None
        opp = 'SHORT' if sd == 'LONG' else 'LONG'
        best = None
        for tf in tfs or ():
            sn = (snaps or {}).get(tf) or {}
            for sig in (sn.get('tail') or []):
                if not isinstance(sig, dict) or sig.get('side') != opp:
                    continue
                try:
                    ct = float(sig.get('close_t') or 0)
                except (TypeError, ValueError):
                    continue
                if ct > oa and (best is None or ct > best[2]):
                    best = (tf, sig, ct)
        return (best[0], best[1]) if best else None

    def _sbr_exit_reason(self, symbol: str, pos: Dict,
                         current_price: Optional[float] = None,
                         is_shadow: bool = False) -> Optional[tuple]:
        """🔔 Вихід по протилежному сигналу VSV-SBR 1H / 4H (вимога 30.10).
        Монети немає в рушії (поза WATCHLIST / ще не порахована) → правило
        мовчить: «немає даних» ≠ «сигнал проти»."""
        s = self._settings
        per = bool(pos.get('sbr_exit_on'))
        if not (s.get('use_sbr_exit') or per):
            return None
        try:
            from detection.sbr_signals import get_sbr_engine
            eng = get_sbr_engine()
        except Exception:
            eng = None
        if eng is None or not hasattr(eng, 'snaps'):
            return None
        # 🔔 Тумблер угоди сильніший: його TF замінює глобальні для ЦІЄЇ угоди.
        tfs = self.pos_sbr_exit_tfs(pos) if per else self.sbr_exit_tfs(s)
        hit = self.sbr_exit_hit(pos.get('side'), pos.get('opened_at'),
                                eng.snaps(symbol), tfs)
        if not hit:
            return None
        tf, sig = hit
        lab = {'1h': '1H', '4h': '4H'}.get(tf, tf)
        when = f" #{sig.get('n') or 1} {sig.get('time_kyiv')} Kyiv" if sig.get('time_kyiv') else ''
        sc = sig.get('score')
        sc = f' · Score {float(sc):.0f}' if sc is not None else ''
        if s.get('sbr_exit_trail'):
            # 🔔⏳ Не виходимо — «озброюємо» угоду. ПЕРШЕ озброєння фіксує
            # ціну назавжди: наступні протилежні сигнали підлогу не зсувають.
            if isinstance(pos.get('sbr_trail'), dict):
                return None
            try:
                px = float(current_price or 0)
            except (TypeError, ValueError):
                px = 0.0
            if px <= 0:
                return None
            rec = self._spring_rec(symbol) or {}
            pos['sbr_trail'] = {
                'armed_px': px, 'best_px': px, 'stop_px': px,
                'armed_at': time.time(), 'tf': lab, 'sig_side': sig.get('side'),
                'sig_t': sig.get('close_t'), 'sig_n': sig.get('n'),
                'sig_time': sig.get('time_kyiv'),
                'charge_open': rec.get('charge'),
            }
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp',
                             f"🔔⏳ VSV-SBR {lab}: протилежний сигнал {sig.get('side')}{when}{sc} "
                             f"— НЕ виходимо, запамʼятовано ціну {px:g}: далі проти угоди → "
                             f"закриття, за угодою → ведемо (стоп не гірший за {px:g})",
                             side=pos.get('side'), source='TM',
                             extra={'is_shadow': is_shadow, 'armed_px': px})
            except Exception:
                pass
            self._persist_book(is_shadow)
            return None
        return ('sbr_exit',
                f"🔔 VSV-SBR {lab}: протилежний сигнал {sig.get('side')}{when}{sc} "
                f"після входу — проти {str(pos.get('side') or '').upper()}")

    SPRING_FIRE_TTL = 10       # с — як часто дивимось живий 1h-бар по угоді
    # 👥 23.12: кеш живого бару — СПІЛЬНИЙ для всіх Trade Manager процесу (бот +
    # особисті TM користувачів): дані ринкові, однакові для всіх. Раніше кожен
    # TM тягнув ті самі 300 свічок 1h по своїй угоді → N користувачів з угодою
    # по BTC = N запитів раз на 10 с. Атрибут екземпляра (тести) — сильніший.
    _spring_fire_cache = {}
    _spring_bar_rec = {}
    _spring_fire_locks = {}
    SPRING_FIRE_DIRS = ('any', 'with', 'against')

    @staticmethod
    def spring_fire_hit(side, opened_at, fire, mode='any', base=None) -> Optional[str]:
        """💥 Чи є вистріл підставою закрити угоду. ЧИСТА.

        `fire` = {side, t (початок бару вистрілу, с), …}; повертає ключ
        вистрілу 'SIDE|t' або None. Вистріл рахується, лише коли його бар
        закінчується ПІСЛЯ входу (вистріл, що вже відбувся до угоди, — не
        подія) і він не є базою, зафіксованою на вході (`base`). `mode`:
        any — будь-який бік · with — у бік угоди · against — проти."""
        sd = str(side or '').upper()
        if sd not in ('LONG', 'SHORT') or not isinstance(fire, dict):
            return None
        fs = str(fire.get('side') or '').upper()
        if fs not in ('LONG', 'SHORT'):
            return None
        m = mode if mode in TradeManager.SPRING_FIRE_DIRS else 'any'
        if (m == 'with' and fs != sd) or (m == 'against' and fs == sd):
            return None
        try:
            oa = float(opened_at or 0)
            t = float(fire.get('t') or 0)
        except (TypeError, ValueError):
            return None
        if oa <= 0 or t <= 0 or t + 3600 <= oa:
            return None
        key = f'{fs}|{int(t)}'
        return None if key == base else key

    def _spring_fire_now(self, symbol: str) -> Optional[Dict]:
        """💥 Поточний вистріл монети (див. `_spring_fire_view`)."""
        vw = self._spring_fire_view(symbol) or {}
        return vw.get('fired')

    def _spring_fire_view(self, symbol: str, fetch: bool = True) -> Optional[Dict]:
        """💥 Живий ПРОЦЕС вистрілу монети: ЖИВИЙ 1h-бар (`live_fire_view`),
        кеш на монету SPRING_FIRE_TTL с — обидві книги, правило виходу і
        колонка угод беруть ОДИН запит. Немає вистрілу на живому барі →
        вистріл останніх закритих барів (`analyze`), інакше запис сканера.
        `fetch=False` — лише кеш (для `get_state` під локом)."""
        S = str(symbol or '').upper()
        cache = getattr(self, '_spring_fire_cache', None)
        if cache is None:
            cache = self._spring_fire_cache = {}
        now = time.time()
        hit = cache.get(S)
        if hit and (not fetch or now - hit[0] < self.SPRING_FIRE_TTL):
            return hit[1]
        if not fetch:
            return None
        # 👥 одночасні запити тієї самої монети від різних TM → один похід на біржу
        lk = self._spring_fire_locks.setdefault(S, threading.Lock())
        with lk:
            hit = cache.get(S)
            if hit and time.time() - hit[0] < self.SPRING_FIRE_TTL:
                return hit[1]
            return self._spring_fire_fetch(S, cache, now)

    def _spring_fire_fetch(self, S, cache, now):
        vw = None
        try:
            from detection import spring_coil
            from detection.market_data import get_market_data
            kl = get_market_data().fetch_klines(S, limit=300, interval='1h')
            if kl:
                vw = spring_coil.live_fire_view(kl)
                rec = spring_coil.analyze(kl[:-1]) if len(kl) > 1 else None
                if isinstance(rec, dict):
                    # 🌀 Запис Пружини з ТИХ САМИХ барів — фолбек для монети
                    # поза WATCHLIST і поза 🔭 скан-таблицею (`_spring_rec`).
                    br = getattr(self, '_spring_bar_rec', None)
                    if br is None:
                        br = self._spring_bar_rec = {}
                    br[S] = (now, rec)
                if vw is not None and not vw.get('fired') and rec is not None:
                    vw['fired'] = self._spring_rec_fire(rec)
        except Exception as e:
            print(f"[TM] spring live-fire {S}: {e}")
        if vw is None:
            f = self._spring_rec_fire(self._spring_rec(S))
            vw = {'fired': f, 'stale': True} if f else None
        if vw is not None:
            vw['ts'] = now
        cache[S] = (now, vw)
        return vw

    @staticmethod
    def _spring_rec_fire(rec) -> Optional[Dict]:
        """Вистріл із запису `analyze` (закриті бари) → {side, t, …}."""
        if not isinstance(rec, dict) or rec.get('state') != 'fired':
            return None
        f = rec.get('fired') or {}
        try:
            t = float(rec.get('bar_t') or 0) - 3600.0 * int(f.get('bars_ago') or 0)
        except (TypeError, ValueError):
            return None
        if t <= 0 or not f.get('side'):
            return None
        return dict(f, t=int(t), live=False)

    def _spring_fired_exit_reason(self, symbol: str, pos: Dict,
                                  is_shadow: bool = False) -> Optional[tuple]:
        """💥 Вихід «Пружина вистрілила» (вимога 10.11). Для відкритих угод
        вистріл дивимось на ЖИВОМУ 1h-барі (раз на SPRING_FIRE_TTL с), а не
        чекаємо закриття бару і скану. Вистріл, що вже стояв на вході, —
        база (`spring_fire_base`), закриває лише НОВИЙ."""
        s = self._settings
        if not s.get('use_spring_fired_exit'):
            return None
        tk = getattr(self, '_spring_fire_at', None)
        if tk is None:
            tk = self._spring_fire_at = {}
        k = self._exit_key(symbol, is_shadow)
        now = time.time()
        if now - float(tk.get(k) or 0) < self.SPRING_FIRE_TTL:
            return None
        tk[k] = now
        fire = self._spring_fire_now(symbol)
        if 'spring_fire_base' not in pos:
            # Перша перевірка угоди: вистріл, що вже є в перші 2 хв після
            # входу, — стан на вході, а не подія.
            try:
                oa = float(pos.get('opened_at') or 0)
            except (TypeError, ValueError):
                oa = 0.0
            key0 = None
            if fire and oa > 0 and now - oa <= 120:
                key0 = f"{str(fire.get('side')).upper()}|{int(float(fire.get('t') or 0))}"
            pos['spring_fire_base'] = key0
            self._persist_book(is_shadow)
            if key0:
                return None
        key = self.spring_fire_hit(pos.get('side'), pos.get('opened_at'), fire,
                                   s.get('spring_fired_exit_dir') or 'any',
                                   pos.get('spring_fire_base'))
        if not key:
            return None
        sd = str(pos.get('side') or '').upper()
        fs = str(fire.get('side')).upper()
        rel = 'у бік угоди' if fs == sd else 'ПРОТИ угоди'
        lvl = fire.get('level')
        lvl = f' · пробій {float(lvl):g}' if lvl else ''
        src = 'живий 1h-бар' if fire.get('live') else 'закритий 1h-бар'
        return ('spring_fired_exit',
                f"💥 Пружина вистрілила {'▲' if fs == 'LONG' else '▼'} {fs} "
                f"({rel}){lvl} · {src} · стиснення {fire.get('pre_sq')} бар.")

    def _rdy_open_mark(self, symbol: str, pos: Dict) -> None:
        """🧩 Знімок блоку «VSV-Готовність» на відкритті угоди (`rdy_open` =
        {on, dir банера, coin вкладка монети}) — для статистики «за / проти
        банера» (вимога 23.11). Лише читання готового знімка FF, без мережі."""
        if 'rdy_open' in pos:
            return
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            v = ff.mm_gate_view(symbol, book='rdy') if ff else None
        except Exception:
            v = None
        if isinstance(v, dict):
            pos['rdy_open'] = {'on': bool(v.get('on')), 'dir': v.get('dir'), 'coin': v.get('coin')}

    def _banners_open_mark(self, symbol: str, pos: Dict) -> None:
        """🧭 13.12: стан УСІХ банерів на відкритті угоди (`banners_open`) —
        для статистики «за якого банера / групи банерів угоди найуспішніші».
        Лише читання готових знімків (FF + VSV Forecast), без мережі; збій
        будь-якого джерела — його ключ просто None."""
        if isinstance(pos.get('banners_open'), dict):
            return
        pos['banners_open'] = TradeManager._banners_now(self, symbol, pos.get('entry_score'))

    def _banners_now(self, symbol: str, decision=None) -> Dict:
        """🧭 Знімок банерів ЗАРАЗ (лише читання): 8 банерів VSV + VSV Forecast +
        20.12: вердикт Decision Center (`dcc`) і прогноз 1H / 4H (`f1h` / `f4h`)."""
        snap: Dict = {}
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff is not None and hasattr(ff, 'banners_now'):
                snap.update(ff.banners_now() or {})
        except Exception:
            pass
        try:
            import sys as _sys
            sb = _sys.modules.get('detection.spring_banner')
            if sb is None:
                from detection import spring_banner as sb
            for key, k in (('smc', 'all'), ('smc_scan', 'scan'), ('smc_wl', 'wl')):
                try:
                    snap[key] = sb.lean_for(k)
                except Exception:
                    snap[key] = None
            try:               # ⚡ 29.12: READINESS банера на відкритті (аналітика)
                snap['rdns'] = sb.readiness_now()
            except Exception:
                snap['rdns'] = None
        except Exception:
            pass
        try:
            from detection import banner_stats as _bst
            snap['dcc'] = _bst.dec_dir(decision)
            fc = TradeManager._get_forecast_both(self, symbol) or {}
            snap['f1h'] = _bst.fc_dir(fc.get('f1_side')) if fc else None
            snap['f4h'] = _bst.fc_dir(fc.get('f4_side')) if fc else None
        except Exception:
            pass
        snap['t'] = time.time()
        return snap

    def _banners_dcc_backfill(self, pos: Dict, decision) -> None:
        """Вердикт Decision Center зʼявився пізніше відкриття (дані ще рахувались) —
        доповнюємо знімок, лише в перші 5 хв угоди."""
        bo = pos.get('banners_open')
        if not isinstance(bo, dict) or bo.get('dcc') is not None or not decision:
            return
        try:
            if time.time() - float(pos.get('opened_at') or 0) > 300:
                return
            from detection import banner_stats as _bst
            bo['dcc'] = _bst.dec_dir(decision)
        except Exception:
            pass

    def _banner_count_block(self, symbol: str, side: str, opened_by, by_hand: bool) -> str:
        """🧭 20.12: ворота «щонайменше N банерів за угодою» (`min_banners_with`,
        0 = вимкнено). ✋ людина — не блокуємо (те саме правило, що рівновага)."""
        try:
            n = int(self._settings.get('min_banners_with', 0) or 0)
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return ''
        try:
            human = bool(by_hand) and _ob_code(opened_by or '') == 'manual'
        except Exception:
            human = bool(by_hand)
        if human:
            return ''
        try:
            from detection import banner_stats as _bst
            dec = None
            try:
                px = self._get_current_price(symbol)
                dec = self.compute_decision(symbol, px) if px else None
            except Exception:
                dec = None
            return _bst.gate_reason(n, side, self._banners_now(symbol, dec))
        except Exception:
            return ''

    def banner_trades(self, book: str = 'all', days: float = 0) -> List[Dict]:
        """Закриті угоди (real / paper / усі) зі знімком банерів, за N діб."""
        with self._lock:
            rows = []
            if book in ('all', 'real'):
                rows += [dict(c, book='real') for c in self._closed_trades]
            if book in ('all', 'paper'):
                rows += [dict(c, book='paper') for c in self._shadow_closed]
        if days and days > 0:
            lo = time.time() - float(days) * 86400
            rows = [c for c in rows if float(c.get('closed_at') or 0) >= lo]
        return rows

    def banner_stats(self, book: str = 'all', days: float = 0) -> Dict:
        """📊 Статистика закритих угод за банерами на вході (`banner_stats.stats`)."""
        from detection import banner_stats as bs
        rows = self.banner_trades(book, days)
        out = bs.stats(rows)
        out['total_closed'] = len(rows)
        out['book'] = book
        out['days'] = days
        return out

    def rdy_stats(self) -> Dict:
        """📊 Закриті угоди (real + paper) за банером «VSV-Готовність» на вході."""
        from detection import ai_signals
        with self._lock:
            rows = [dict(c, book='real') for c in self._closed_trades] + \
                   [dict(c, book='paper') for c in self._shadow_closed]
        return ai_signals.rdy_trade_stats(rows)

    def _spring_open_mark(self, symbol: str, pos: Dict) -> None:
        """🌀 Запамʼятати «Заряд» і ЦІЛЬ «Ймовірного ходу» Пружини на відкритті
        угоди (`spring_open`, `spring_open_tgt`). Монета ще не порахована →
        пробуємо на наступних тіках; число, що прийшло пізніше ніж за 5 хв
        після входу, позначається `spring_open_late` / `spring_open_tgt_late`
        (це вже не «на вході», а перше відоме значення).
        Ціль береться в бік угоди і мусить лежати ПОПЕРЕДУ входу, інакше —
        None (ціль уже пройдена, міряти «виснаження» нема від чого)."""
        rec = self._spring_rec(symbol)
        if not rec:
            return
        try:
            oa = float(pos.get('opened_at') or 0)
        except (TypeError, ValueError):
            oa = 0.0
        late = oa > 0 and time.time() - oa > 300
        if pos.get('spring_open') is None and rec.get('charge') is not None:
            try:
                pos['spring_open'] = round(float(rec.get('charge')), 1)
                if late:
                    pos['spring_open_late'] = True
            except (TypeError, ValueError):
                pass
        if 'spring_open_tgt' not in pos:
            side = str(pos.get('side') or '').upper()
            tg = rec.get('tgt_long' if side == 'LONG' else 'tgt_short')
            try:
                tg = float(tg)
                en = float(pos.get('entry_price') or 0)
            except (TypeError, ValueError):
                return
            ok = en > 0 and ((side == 'LONG' and tg > en) or (side == 'SHORT' and 0 < tg < en))
            pos['spring_open_tgt'] = round(tg, 10) if ok else None
            if late:
                pos['spring_open_tgt_late'] = True

    @staticmethod
    def trade_exhaustion(side, entry, price, target, climax=None):
        """💥 «Виснаження» УГОДИ (калібровка 10.11). ЧИСТА.

        Скільки шляху руху вже пройдено: від ВХОДУ до цілі «Ймовірного ходу»
        Пружини, запамʼятованої на вході. На вході = 0%, ціль досягнута = 100%,
        ціна проти угоди = 0%. `climax` (бік бару-сплеску на живому 1h-барі) —
        окрема ознака кульмінації: сплеск у бік угоди теж означає, що енергію
        руху витрачено. Немає цілі → None («невідомо» ≠ «0%»).
        → {pct, done_pct, target, target_pct, climax}"""
        sd = str(side or '').upper()
        try:
            en = float(entry)
            px = float(price)
            tg = float(target)
        except (TypeError, ValueError):
            return None
        if sd not in ('LONG', 'SHORT') or en <= 0 or px <= 0 or tg <= 0:
            return None
        sign = 1.0 if sd == 'LONG' else -1.0
        tpct = sign * (tg - en) / en * 100.0
        if tpct <= 0:
            return None
        done = sign * (px - en) / en * 100.0
        prog = done / tpct * 100.0
        pct = max(0.0, min(100.0, prog))
        # `prog` — ЗНАКОВИЙ прогрес до цілі (колонка 🚨, вимога 11.11): ціна
        # проти угоди → від'ємний відсоток; понад ціль → >100.
        return {'pct': round(pct, 1), 'prog': round(max(-999.0, min(999.0, prog)), 1),
                'done_pct': round(done, 2), 'target': tg,
                'target_pct': round(tpct, 2), 'climax': climax == sd}

    def trade_exh_for(self, pos: Dict, view: Optional[Dict] = None,
                      price=None) -> Optional[Dict]:
        """💥 «Виснаження» угоди для показу І для правила виходу — ОДНЕ джерело.
        Ціна — `price` (24.12: таблиці передають ТУ САМУ поточну ціну, що й PnL,
        інакше «Ціль» і PnL розходились у знаку), далі живий 1h-бар
        (`view.price`), інакше поточна з кешу (без мережі)."""
        if not isinstance(pos, dict):
            return None
        vw = view if isinstance(view, dict) else {}
        try:
            px = float(price) if price else None
        except (TypeError, ValueError):
            px = None
        px = px or vw.get('price')
        if not px:
            try:
                px = self._get_current_price(pos.get('symbol'), cache_only=True)
            except Exception:
                px = None
        return self.trade_exhaustion(pos.get('side'), pos.get('entry_price'), px,
                                     pos.get('spring_open_tgt'), vw.get('climax'))

    def _spring_rec(self, symbol: str) -> Optional[Dict]:
        """🌀 Запис «Пружини» монети — лише памʼять сканера (той самий
        `spring_for`, що малює панель 🌀 і колонку «Заряд» угод).

        Монети поза WATCHLIST (угода з 🔭 скану, ✋ ручна) сканер не веде —
        тоді (вимога 11.11): рядок 🔭 скан-таблиці (той самий `analyze`),
        інакше запис `analyze` по 1h-барах, які TM уже тягне для колонки
        «💥 Виснаження» (`_spring_fire_view`, без додаткових запитів)."""
        S = str(symbol or '').upper()
        sc = getattr(self, 'scanner', None)
        if sc is not None and hasattr(sc, 'spring_for'):
            try:
                r = (sc.spring_for([S]) or {}).get(S)
                if r:
                    return r
            except Exception:
                pass
        try:
            import sys as _sys
            m = _sys.modules.get('detection.spring_scan')
            eng = m.get_spring_scan() if m and hasattr(m, 'get_spring_scan') else None
            r = eng.row_for(S) if eng is not None else None
            if r:
                return r
        except Exception:
            pass
        hit = (getattr(self, '_spring_bar_rec', None) or {}).get(S)
        if hit and time.time() - hit[0] < 3 * 3600:
            return hit[1]
        return None

    @staticmethod
    def sbr_trail_step(side, st, price, lo=None, hi=None, trail_pct=0.3,
                       charge_ok=False):
        """🔔⏳ Один крок трейлу після протилежного сигналу SBR. ЧИСТА.

        `st` = {armed_px, best_px}. Повертає (новий_стан, причина|None).
        • Стоп = запамʼятована ціна (підлога) — ціна пішла ПРОТИ угоди далі за
          неї → 'floor'.
        • Ціна йшла ЗА угодою → стоп підтягується до best ∓ trail_pct, але
          ніколи не гірший за підлогу; відкат до нього → 'trail'.
        • 🌀 `charge_ok` (заряд на продовження ще є) → відкат НЕ закриває,
          стоп тримається на підлозі.
        Стоп рахується від ПОПЕРЕДНЬОГО best, потім best оновлюється — інакше
        один бар із ґнотами в обидва боки закривав би сам себе."""
        sd = str(side or '').upper()
        try:
            px = float(price)
            armed = float(st.get('armed_px'))
            best = float(st.get('best_px') or armed)
        except (TypeError, ValueError, AttributeError):
            return st, None
        lo = px if lo is None else float(lo)
        hi = px if hi is None else float(hi)
        k = max(0.0, float(trail_pct or 0)) / 100.0
        out = dict(st)
        if sd == 'LONG':
            stop = armed if charge_ok else max(armed, best * (1 - k))
            why = None
            if lo < stop:
                why = 'floor' if stop <= armed else 'trail'
            best = max(best, hi)
            out['stop_px'] = armed if charge_ok else max(armed, best * (1 - k))
        elif sd == 'SHORT':
            stop = armed if charge_ok else min(armed, best * (1 + k))
            why = None
            if hi > stop:
                why = 'floor' if stop >= armed else 'trail'
            best = min(best, lo)
            out['stop_px'] = armed if charge_ok else min(armed, best * (1 + k))
        else:
            return st, None
        out['best_px'] = best
        out['charge_ok'] = bool(charge_ok)
        if why:
            out['hit_px'] = px
        return out, why

    def _sbr_trail_tick(self, symbol: str, pos: Dict, current_price: float,
                        is_shadow: bool, lo=None, hi=None) -> bool:
        """🔔⏳ Кожен тік монітора (дешево: арифметика + памʼять сканера).
        True → позицію ЗАКРИТО."""
        st = pos.get('sbr_trail')
        s = self._settings
        if not isinstance(st, dict) or not (
                (s.get('use_sbr_exit') or pos.get('sbr_exit_on')) and s.get('sbr_exit_trail')):
            return False
        side = str(pos.get('side') or '').upper()
        rec = self._spring_rec(symbol) or {}
        pot = rec.get('pot_long' if side == 'LONG' else 'pot_short')
        need = float(s.get('sbr_trail_charge_min', 40) or 0)
        try:
            charge_ok = bool(need > 0 and pot is not None and float(pot) >= need)
        except (TypeError, ValueError):
            charge_ok = False
        prev_best = st.get('best_px')
        new, why = self.sbr_trail_step(side, st, current_price, lo, hi,
                                       s.get('sbr_trail_pct', 0.3), charge_ok)
        new['pot'] = pot
        new['charge'] = rec.get('charge')
        st.clear()
        st.update(new)
        now = time.time()
        if new.get('best_px') != prev_best and now - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = now
            self._persist_book(is_shadow)
        if not why:
            return False
        armed = st.get('armed_px')
        txt = ('ціна пішла далі ПРОТИ угоди за запамʼятовану' if why == 'floor'
               else 'почався відкат від найкращої ціни')
        msg = (f"🔔⏳ VSV-SBR {st.get('tf') or ''}: {txt} (запамʼятовано {armed:g}, "
               f"стоп {float(st.get('stop_px') or armed):g}, зараз {float(current_price):g})")
        print(f"[TM] 🔻 sbr_trail_exit for {symbol}: {msg}")
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'closed', f'{msg} → закриття позиції',
                         side=pos.get('side'), source='TM')
        except Exception:
            pass
        px = current_price or pos.get('entry_price')
        if is_shadow:
            self._close_shadow(symbol, px, reason='sbr_trail_exit')
        else:
            self._close_position(symbol, px, reason='sbr_trail_exit')
        return True

    @staticmethod
    def exh_exit_step(side, entry, st, view, price, lo=None, hi=None,
                      min_pct=75.0, atr_k=0.5, min_profit_pct=0.3):
        """🎯 Вихід на КУЛЬМІНАЦІЇ руху (за «💥 Виснаженням», 10.11). ЧИСТА.

        Ідея: найвигідніший момент виходу — коли рух угоди вичерпано:
        «Виснаження» угоди (пройдено ≥ `min_pct` шляху від входу до цілі
        Пружини) АБО бар-сплеск У БІК угоди (`climax`: діапазон і обʼєм ≥
        порогів вистрілу, закриття за 24-год коробкою), поки угода в плюсі. Такий бар зазвичай і є вершиною руху:
        енергію витрачено. Вершину заздалегідь не знати, тому після сплеску
        ведемо стоп від найкращої ціни на `atr_k`·ATR(1h) і виходимо на першому
        відкаті; стоп не гірший за вхід + `min_profit_pct` (комісії).

        `st` None → лише перевірка озброєння. Повертає (стан|None, причина|None):
        причина 'trail' = відкат від вершини, 'floor' = повернулись до входу."""
        sd = str(side or '').upper()
        try:
            px = float(price)
            en = float(entry)
        except (TypeError, ValueError):
            return st, None
        if sd not in ('LONG', 'SHORT') or px <= 0 or en <= 0:
            return st, None
        lo = px if lo is None else float(lo)
        hi = px if hi is None else float(hi)
        mp = max(0.0, float(min_profit_pct or 0)) / 100.0
        floor = en * (1 + mp) if sd == 'LONG' else en * (1 - mp)
        if not isinstance(st, dict):
            vw = view if isinstance(view, dict) else {}
            try:
                pct = float(vw.get('pct') or 0)
                atr = float(vw.get('atr') or 0)
            except (TypeError, ValueError):
                return None, None
            in_profit = px >= floor if sd == 'LONG' else px <= floor
            if not ((pct >= float(min_pct) or vw.get('climax') == sd) and atr > 0 and in_profit):
                return None, None
            ext = vw.get('bar_hi') if sd == 'LONG' else vw.get('bar_lo')
            try:
                ext = float(ext)
            except (TypeError, ValueError):
                ext = px
            best = max(px, ext) if sd == 'LONG' else min(px, ext)
            k = max(0.0, float(atr_k or 0)) * atr
            stop = max(best - k, floor) if sd == 'LONG' else min(best + k, floor)
            return {'armed_px': px, 'best_px': best, 'atr': atr, 'stop_px': stop,
                    'floor_px': floor, 'pct': round(pct, 1), 't': vw.get('t'),
                    'armed_at': time.time()}, None
        try:
            best = float(st.get('best_px'))
            k = max(0.0, float(atr_k or 0)) * float(st.get('atr') or 0)
        except (TypeError, ValueError):
            return st, None
        out = dict(st)
        why = None
        if sd == 'LONG':
            stop = max(best - k, floor)
            if lo < stop:
                why = 'trail' if stop > floor else 'floor'
            best = max(best, hi)
            out['stop_px'] = max(best - k, floor)
        else:
            stop = min(best + k, floor)
            if hi > stop:
                why = 'trail' if stop < floor else 'floor'
            best = min(best, lo)
            out['stop_px'] = min(best + k, floor)
        out['best_px'] = best
        out['floor_px'] = floor
        if why:
            out['hit_px'] = px
        return out, why

    @staticmethod
    def _ai_exh_on() -> bool:
        """🎯 Чи веде угоди ШІ «Вихід на кульмінації» (налаштування ШІ
        `exh_exit`, деф. УВІМК). Немає рушія ШІ → дефолт."""
        try:
            from detection import ai_signals
            return bool(ai_signals.ai_settings_now().get('exh_exit', True))
        except Exception:
            return True

    def _exh_exit_tick(self, symbol: str, pos: Dict, current_price: float,
                       is_shadow: bool, lo=None, hi=None, force: bool = False) -> bool:
        """🎯 Кожен тік монітора: озброєння на кульмінації + трейл від вершини.
        Живий 1h-бар — з кешу `_spring_fire_view` (його вже тягне монітор).
        `force` — угода ШІ (24.11): правило вмикає налаштування ШІ, а не
        глобальний `use_exh_exit`; пороги ті самі (`exh_exit_*`).
        True → позицію ЗАКРИТО."""
        s = self._settings
        if not force and not s.get('use_exh_exit'):
            return False
        _who = '🤖 ШІ · ' if force else ''
        side = str(pos.get('side') or '').upper()
        st = pos.get('exh_trail')
        kw = dict(min_pct=s.get('exh_exit_min', 75), atr_k=s.get('exh_exit_atr', 0.5),
                  min_profit_pct=s.get('exh_exit_min_profit', 0.3))
        if not isinstance(st, dict):
            vw = dict(self._spring_fire_view(symbol, fetch=False) or {})
            ex = self.trade_exh_for(pos, vw) or {}
            vw['pct'] = ex.get('pct') or 0.0     # «Виснаження» УГОДИ, а не готовність вистрілу
            new, _ = self.exh_exit_step(side, pos.get('entry_price'), None, vw,
                                        current_price, lo, hi, **kw)
            if not new:
                return False
            pos['exh_trail'] = new
            self._persist_book(is_shadow)
            msg = (f"{_who}🎯 Озброєно вихід на відкаті від вершини: «Виснаження» угоди {new['pct']:g}%"
                   f"{' · сплеск у бік угоди' if vw.get('climax') == side else ''}, "
                   f"ціна {float(current_price):g} — ведемо стоп від вершини "
                   f"{float(new['best_px']):g} на {float(kw['atr_k'] or 0):g}·ATR "
                   f"(стоп {float(new['stop_px']):g})")
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', msg, side=pos.get('side'), source='TM')
            except Exception:
                pass
            return False
        prev_best = st.get('best_px')
        new, why = self.exh_exit_step(side, pos.get('entry_price'), st, None,
                                      current_price, lo, hi, **kw)
        st.clear()
        st.update(new)
        now = time.time()
        if new.get('best_px') != prev_best and now - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = now
            self._persist_book(is_shadow)
        if not why:
            return False
        txt = ('відкат від вершини після кульмінації' if why == 'trail'
               else 'ціна повернулась до входу після кульмінації')
        msg = (f"{_who}🎯 Виснаження: {txt} (вершина {float(st['best_px']):g}, "
               f"стоп {float(st['stop_px']):g}, зараз {float(current_price):g})")
        return self._signal_exit_close(symbol, pos, current_price, is_shadow,
                                       ('exh_exit', msg))

    # 🔒 20.12: контроль фіксації прибутку — що вона справді працює на сервері.
    LOCK_VERSION = '2012'

    def _lock_health_rec(self) -> Dict:
        h = getattr(self, '_lock_health', None)
        if not isinstance(h, dict):
            h = {'ticks': 0, 'armed': 0, 'closed': 0, 'since': time.time()}
            self._lock_health = h
        return h

    def lock_health(self) -> Dict:
        """🔒 Стан фіксації прибутку для панелі ШІ: скільки разів перевірялась,
        коли востаннє, скільки разів озброїлась / закрила, і угоди ШІ, що зараз
        під нею (лише памʼять)."""
        h = dict(self._lock_health_rec())
        h['version'] = self.LOCK_VERSION
        rows = []
        with self._lock:
            books = ((False, dict(self._positions)), (True, dict(self._shadow_positions)))
        for is_sh, store in books:
            for sym, pos in store.items():
                if not isinstance(pos, dict) or not self._ai_owned(pos):
                    continue
                lk = pos.get('ai_lock') if isinstance(pos.get('ai_lock'), dict) else {}
                rows.append({'symbol': sym, 'book': 'paper' if is_sh else 'real',
                             'armed': bool(lk.get('armed')), 'peak_pct': lk.get('peak_pct'),
                             'stop_pct': lk.get('stop_pct'), 't': lk.get('t')})
        h['open'] = rows
        h['open_n'] = len(rows)
        h['armed_now'] = sum(1 for r in rows if r['armed'])
        return h

    @staticmethod
    def lock_seed_peak(prev, peak_pct):
        """ЧИСТА: стан фіксації з піком не меншим за записаний на позиції."""
        st = dict(prev or {})
        try:
            pk = float(peak_pct)
        except (TypeError, ValueError):
            return st
        if pk > float(st.get('peak_pct') or 0):
            st['peak_pct'] = round(pk, 4)
        return st

    # ── 🧪 29.12: ВИХІД ТЕСТОВИХ УГОД «БЗ → 50 % на TP1 → трейл під 6×15m» ──
    def _xex_owned(self, pos) -> bool:
        """Паперова угода бота (не близнюк реальної, не 📌, не 👤 TM користувача)
        при `paper_xexit` R / P: її веде ЛИШЕ це правило + Manual SL / TP-2."""
        try:
            if not isinstance(pos, dict) or self.owner_uid or pos.get('manual_mode'):
                return False
            if pos.get('twin_real') or pos.get('is_shadow') is False:
                return False
            if pos.get('xex_off'):
                return False
            mode = (getattr(self, '_settings', None) or {}).get('paper_xexit', 'R')
            if mode not in ('R', 'P'):
                return False
            return pos is (getattr(self, '_shadow_positions', {}) or {}).get(
                str(pos.get('symbol') or '').upper()) or bool(pos.get('xex'))
        except Exception:
            return False

    def _xex_tick(self, symbol: str, pos: Dict, current_price, lo, hi) -> bool:
        """Крок правила: беззбиток → закрити 50 % на TP1 → трейл під 6 закритими
        15m (той самий розрахунок `exit_shadow`, що й тінь). Стоп угоди — Manual
        SL (стоп бота за OB 15m); рух стопу пишеться в Manual SL (видно в таблиці).
        → True, якщо угоду закрито."""
        xs = TradeManager._xsh_mod()
        mode = (self._settings or {}).get('paper_xexit', 'R')
        k = 'R' if mode == 'R' else 'P'
        now = time.time()
        st = pos.get('xex')
        if not isinstance(st, dict) or not st.get('v'):
            t0 = float(pos.get('opened_at') or now)
            stop = pos.get('manual_sl') or pos.get('sl_price')
            if not stop and now - t0 < xs.STOP_WAIT_SEC:
                return False
            st = xs.new(pos.get('side'), pos.get('entry_price'), stop, t0,
                        'sl' if stop else 'fallback', (pos.get('xsh_in') or {}).get('atr_pct'))
            if not st:
                pos['xex_off'] = True
                return False
            st['k'] = k
            pos['xex'] = st
            if st['stop_src'] == 'fallback':
                self._xex_set_sl(symbol, pos, st['stop0'], 'стоп 2 % (стопу не було)')
        v = st['v'].get(st.get('k') or k)
        if not v:
            return False
        if not st.get('atr_pct') and (pos.get('xsh_in') or {}).get('atr_pct'):
            st['atr_pct'] = pos['xsh_in']['atr_pct']
        prev = dict(v)
        xs.step(st, now, lo, hi, current_price)
        e, d = st['e'], (1 if st['side'] == 'LONG' else -1)
        if v['done']:
            why = v.get('why') or 'stop'
            code = {'stop': 'xex_stop', 'be': 'xex_be', 'trail': 'xex_trail', 'time': 'xex_time'}.get(why, 'xex_stop')
            px = current_price if why == 'time' else paper_fill(st['side'], 'sl', v['stop'], current_price)
            self._close_shadow(symbol, px, reason=code)
            return True
        if prev.get('part', 0) == 0 and v['part'] > 0:
            tp1 = e + d * VARIANTS_TP1(xs, st.get('k') or k) * v['u']
            try:
                self._partial_close_shadow(symbol, 50.0, tp1, 'xex_tp1')
            except Exception as ex:
                print(f"[TM] xex partial {symbol}: {ex}")
        if abs((v['stop'] - prev.get('stop', v['stop'])) / e) > 1e-9:
            lbl = 'беззбиток' if (v['be'] and not v.get('trailed')) else 'трейл 15m'
            self._xex_set_sl(symbol, pos, v['stop'], lbl)
        return False

    def _xex_set_sl(self, symbol: str, pos: Dict, level, label: str) -> None:
        try:
            self.update_manual_sl_tp(symbol, manual_sl=self._round_sltp_value(level), is_shadow=True,
                                     origin='auto', origin_label=f'Тест-вихід · {label}', quiet=True)
        except TypeError:
            try:
                self.update_manual_sl_tp(symbol, manual_sl=level, is_shadow=True, origin='auto')
            except Exception:
                pass
        except Exception as ex:
            print(f"[TM] xex SL {symbol}: {ex}")

    # ── 🧪 29.12: ТІНЬ ВИХОДІВ «БЗ → 50 % на TP1 → трейл під 15m» + тінь входу ──
    XSH_DB_KEY = 'exit_shadow_v1'
    XSH_ORPH_SEC = 20          # угоди, закриті ботом: ціна раз на 20с
    XSH_SAVE_SEC = 60

    @staticmethod
    def _xsh_mod():
        m = _XSH_CACHE.get('m')
        if m is None:
            import importlib.util as _iu, os as _os
            sp = _iu.spec_from_file_location(
                'detection.exit_shadow', _os.path.join(_os.path.dirname(__file__), 'exit_shadow.py'))
            m = _iu.module_from_spec(sp)
            sp.loader.exec_module(m)
            _XSH_CACHE['m'] = m
        return m

    # ── 🪤 30.12: ВИНОС СТОПУ — тінь повторного входу і стопу за закриттям 15m ──
    SWP_DB_KEY = 'stop_sweep_v1'
    SWP_TICK_SEC = 60

    @staticmethod
    def _swp_mod():
        m = _XSH_CACHE.get('swp')
        if m is None:
            import importlib.util as _iu, os as _os
            sp = _iu.spec_from_file_location(
                'detection.stop_sweep', _os.path.join(_os.path.dirname(__file__), 'stop_sweep.py'))
            m = _iu.module_from_spec(sp)
            sp.loader.exec_module(m)
            _XSH_CACHE['swp'] = m
        return m

    def _swp_store(self) -> Dict:
        st = getattr(self, '_swp', None)
        if st is None:
            st = {'journal': [], 'dirty': False, 'tick_at': 0.0}
            try:
                raw = self.db.get_setting(TradeManager.SWP_DB_KEY, None) if getattr(self, 'db', None) else None
                if isinstance(raw, dict):
                    st['journal'] = list(raw.get('journal') or [])[-TradeManager._swp_mod().JOURNAL_MAX:]
            except Exception:
                pass
            self._swp = st
        return st

    def _swp_save(self) -> None:
        st = TradeManager._swp_store(self)
        if not st.get('dirty'):
            return
        st['dirty'] = False
        try:
            if getattr(self, 'db', None):
                self.db.set_setting(TradeManager.SWP_DB_KEY, {
                    'journal': st['journal'][-TradeManager._swp_mod().JOURNAL_MAX:]})
        except Exception as e:
            print(f"[TM] stop-sweep save error: {e}")

    def _swp_close(self, closed: Dict, pos: Dict, is_paper: bool) -> None:
        """Угоду бота закрив стоп → запис тіні виносу (паперовий близнюк — ні)."""
        if self.owner_uid or not isinstance(pos, dict) or pos.get('twin_real'):
            return
        sw = TradeManager._swp_mod()
        if not sw.is_stop_close(closed):
            return
        stop = pos.get('manual_sl') or pos.get('sl_price') or closed.get('exit_price')
        lo = closed.get('lv_open') or pos.get('lv_open') or {}
        tgt = pos.get('manual_tp') or pos.get('tp_price') or lo.get('tp2') or lo.get('tp1')
        try:
            fact = float(closed.get('pnl_pct')) - sw.FEE_PCT
        except (TypeError, ValueError):
            fact = None
        rec = sw.new(closed.get('symbol') or pos.get('symbol'), closed.get('side') or pos.get('side'),
                     closed.get('entry_price') or pos.get('entry_price'), stop,
                     closed.get('exit_price'), closed.get('closed_at') or time.time(), tgt,
                     {'book': 'paper' if is_paper else 'real', 'fact': fact,
                      'reason': closed.get('reason'),
                      'src': _ob_code(closed.get('opened_by') or pos.get('opened_by')) or 'other',
                      'opened_by': closed.get('opened_by') or pos.get('opened_by'),
                      'ai': bool(self._ai_owned(pos))})
        if not rec:
            return
        store = TradeManager._swp_store(self)
        store['journal'].append(rec)
        store['journal'] = store['journal'][-sw.JOURNAL_MAX:]
        store['dirty'] = True
        TradeManager._swp_save(self)

    def _swp_tick(self, now: Optional[float] = None, fetch=None) -> None:
        """Раз на хвилину: відкриті записи, де закрилась нова 15m-свічка → 15m-свічки
        монети (один запит), перерахунок; свіжий повторний вхід → E4 ШІ."""
        if self.owner_uid:
            return
        now = now or time.time()
        store = TradeManager._swp_store(self)
        if now - store.get('tick_at', 0) < TradeManager.SWP_TICK_SEC:
            return
        store['tick_at'] = now
        sw = TradeManager._swp_mod()
        bar_end = int(now // sw.TF_SEC) * sw.TF_SEC
        for rec in store['journal']:
            if rec.get('done') or float(rec.get('checked') or 0) >= bar_end:
                continue
            try:
                if fetch is not None:
                    kl = fetch(rec['symbol'])
                else:
                    from detection.market_data import get_market_data
                    kl = get_market_data().fetch_klines(rec['symbol'], limit=150, interval='15m')
                if not kl:
                    continue
                sw.evaluate(rec, list(kl), now)
                store['dirty'] = True
            except Exception as e:
                if self._errors <= 10:
                    print(f"[TM] stop-sweep {rec.get('symbol')}: {e}")
                continue
            ev = sw.reclaim_event(rec, now)
            if ev:
                rec['e4'] = {'t': now, 'res': None}
                try:
                    from detection import ai_signals
                    eng = ai_signals.get_ai_engine() if hasattr(ai_signals, 'get_ai_engine') else None
                    r = eng.own_spring(ev, rec.get('meta') or {}) if eng is not None and hasattr(eng, 'own_spring') else None
                except Exception as e:
                    r = {'ok': False, 'reason': f'{type(e).__name__}: {e}'}
                rec['e4']['res'] = r
        TradeManager._swp_save(self)

    def stop_sweep_stats(self) -> Dict:
        return TradeManager._swp_mod().stats(TradeManager._swp_store(self)['journal'])

    def stop_sweep_rows(self) -> List[Dict]:
        return TradeManager._swp_mod().export_rows(TradeManager._swp_store(self)['journal'])

    def _xsh_store(self) -> Dict:
        st = getattr(self, '_xsh', None)
        if st is None:
            st = {'journal': [], 'orph': {}, 'dirty': False, 'saved': 0.0, 'orph_at': 0.0}
            try:
                raw = self.db.get_setting(TradeManager.XSH_DB_KEY, None) if getattr(self, 'db', None) else None
                if isinstance(raw, dict):
                    st['journal'] = list(raw.get('journal') or [])[-TradeManager._xsh_mod().JOURNAL_MAX:]
                    st['orph'] = {k: v for k, v in (raw.get('orph') or {}).items()
                                  if isinstance(v, (list, tuple)) and len(v) == 2}
            except Exception:
                pass
            self._xsh = st
        return st

    def _xsh_save(self, force: bool = False) -> None:
        st = TradeManager._xsh_store(self)
        now = time.time()
        if not st.get('dirty') or (not force and now - st.get('saved', 0) < TradeManager.XSH_SAVE_SEC):
            return
        st['saved'] = now
        st['dirty'] = False
        try:
            if getattr(self, 'db', None):
                self.db.set_setting(TradeManager.XSH_DB_KEY, {
                    'journal': st['journal'][-TradeManager._xsh_mod().JOURNAL_MAX:],
                    'orph': st['orph']})
        except Exception as e:
            print(f"[TM] exit-shadow save error: {e}")

    def _xsh_entry_kick(self, symbol: str, pos: Dict) -> None:
        """Тінь ВХОДУ: чи був на вході OB 15m у бік угоди і ширина стопу за ним
        відносно ATR 15m. Той самий детектор OB 15m, що стоп угод ШІ; бари — кеш
        рушія ШІ (один запит на монету). У фоні — монітор не чекає мережі."""
        if pos.get('xsh_in') is not None:
            return
        pos['xsh_in'] = {'pending': True}
        side = pos.get('side')
        try:
            px = float(pos.get('entry_price') or 0)
        except (TypeError, ValueError):
            px = 0.0

        def _run():
            out = {}
            try:
                from detection import ai_signals as _A
                eng = _A.get_ai_engine()
                if eng is None or px <= 0:
                    raise RuntimeError('рушій ШІ недоступний')
                lvl, _lbl = eng._ai_ob_stop(symbol, side, px, tfs=('15m',))
                rows = list(eng._pro_fetch_bars(symbol, '15m', time.time()) or [])
                tr = []
                for a, b in zip(rows, rows[1:]):
                    h, l, pc = float(b.get('h') or 0), float(b.get('l') or 0), float(a.get('p') or 0)
                    tr.append(max(h - l, abs(h - pc), abs(l - pc)))
                atr = sum(tr[-14:]) / len(tr[-14:]) if tr else 0.0
                atr_pct = atr / px * 100 if atr > 0 else None
                ob_pct = abs(px - lvl) / px * 100 if lvl else None
                out = {'ob15': lvl is not None, 'ob15_px': lvl, 'ob15_pct': ob_pct,
                       'atr_pct': atr_pct,
                       'stop_atr': (ob_pct / atr_pct) if (ob_pct and atr_pct) else None}
                try:
                    sl = float(pos.get('manual_sl') or pos.get('sl_price') or 0)
                    if sl > 0 and atr_pct:
                        out['sl_atr'] = abs(px - sl) / px * 100 / atr_pct
                except (TypeError, ValueError):
                    pass
            except Exception as e:
                out = {'err': str(e)[:120]}
            pos['xsh_in'] = out
            st = pos.get('xsh')
            if isinstance(st, dict) and out.get('atr_pct') and not st.get('atr_pct'):
                st['atr_pct'] = out['atr_pct']

        threading.Thread(target=_run, daemon=True, name='xsh-in').start()

    def _xsh_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool, lo, hi) -> None:
        """Крок тіні виходів на КОЖНОМУ тіку монітора (обидві книги). Нічого не
        закриває. Паперовий близнюк реальної угоди тінь не веде (дубль)."""
        if self.owner_uid or not isinstance(pos, dict) or pos.get('twin_real'):
            return
        try:
            xs = TradeManager._xsh_mod()
            now = time.time()
            if pos.get('xsh_in') is None:
                TradeManager._xsh_entry_kick(self, symbol, pos)
            st = pos.get('xsh')
            if st is None:
                t0 = float(pos.get('opened_at') or now)
                stop, src = pos.get('manual_sl') or pos.get('sl_price'), 'sl'
                if not stop:
                    ob = (pos.get('xsh_in') or {}).get('ob15_px')
                    if ob:
                        stop, src = ob, 'ob15'
                    elif now - t0 < xs.STOP_WAIT_SEC:
                        return
                st = xs.new(pos.get('side'), pos.get('entry_price'), stop, t0, src,
                            (pos.get('xsh_in') or {}).get('atr_pct'))
                pos['xsh'] = st if st else {'err': 'немає входу / боку'}
                if not st:
                    return
            if st.get('err'):
                return
            xs.step(st, now, lo, hi, current_price)
        except Exception as e:
            if self._errors <= 10:
                print(f"[TM] exit-shadow tick {symbol}: {e}")

    def _xsh_close(self, closed: Dict, pos: Dict, is_paper: bool) -> None:
        """Бот закрив угоду → факт у тінь; незавершені варіанти ведемо далі."""
        if self.owner_uid or not isinstance(pos, dict):
            return
        st = pos.get('xsh')
        if not isinstance(st, dict) or st.get('err') or not st.get('v'):
            return
        xs = TradeManager._xsh_mod()
        try:
            fact = float(closed.get('pnl_pct')) - xs.FEE_PCT
        except (TypeError, ValueError):
            return
        meta = {'symbol': closed.get('symbol') or pos.get('symbol'),
                'src': _ob_code(closed.get('opened_by') or pos.get('opened_by')) or 'other',
                'opened_by': closed.get('opened_by') or pos.get('opened_by'),
                'book': 'paper' if is_paper else 'real', 'fact': round(fact, 4),
                'reason': closed.get('reason'), 't_close': closed.get('closed_at') or time.time(),
                'entry_in': {k: v for k, v in (pos.get('xsh_in') or {}).items() if k != 'pending'}}
        store = TradeManager._xsh_store(self)
        if xs.finished(st):
            store['journal'].append(xs.record(st, meta))
            store['journal'] = store['journal'][-xs.JOURNAL_MAX:]
        else:
            store['orph'][f"{meta['symbol']}|{meta['book']}|{int(st['t0'])}"] = [st, meta]
        store['dirty'] = True
        TradeManager._xsh_save(self)

    def _xsh_orph_syms(self) -> List[str]:
        st = getattr(self, '_xsh', None)
        return [v[1].get('symbol') for v in (st or {}).get('orph', {}).values() if v[1].get('symbol')]

    def _xsh_orph_tick(self) -> None:
        if self.owner_uid:
            return
        store = TradeManager._xsh_store(self)
        now = time.time()
        if store['orph'] and now - store.get('orph_at', 0) >= TradeManager.XSH_ORPH_SEC:
            store['orph_at'] = now
            xs = TradeManager._xsh_mod()
            for k, (st, meta) in list(store['orph'].items()):
                try:
                    px = self._get_current_price(meta.get('symbol'))
                except Exception:
                    px = None
                if px:
                    xs.step(st, now, px, px, px)
                if now - st['t0'] >= xs.HOLD_SEC + 600 and not xs.finished(st):
                    xs.force_end(st, now, px)
                if xs.finished(st):
                    store['journal'].append(xs.record(st, meta))
                    store['orph'].pop(k, None)
                store['dirty'] = True
            store['journal'] = store['journal'][-xs.JOURNAL_MAX:]
        TradeManager._xsh_save(self)

    def exit_shadow_stats(self) -> Dict:
        xs = TradeManager._xsh_mod()
        store = TradeManager._xsh_store(self)
        out = xs.stats(store['journal'])
        with self._lock:
            live = sum(1 for p in list(self._positions.values()) + list(self._shadow_positions.values())
                       if isinstance(p.get('xsh'), dict) and p['xsh'].get('v'))
        out.update({'open': live, 'after_close': len(store['orph']),
                    'names': {k: v['name'] for k, v in xs.VARIANTS.items()}})
        return out

    def exit_shadow_rows(self) -> List[Dict]:
        return TradeManager._xsh_mod().export_rows(TradeManager._xsh_store(self)['journal'])

    def _ai_lock_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool,
                      lo=None, hi=None) -> bool:
        """🔒 Фіксація прибутку угоди ШІ (15.12, налаштування ШІ `profit_lock`).
        Пік угоди ≥ `lock_arm_pct` % → стоп = пік × `lock_keep`, не гірший за
        беззбиток + комісії; відкат до стопу → закриття (`ai_lock_exit`). Веде БОТ,
        на біржу нічого не ставиться. Без мережі. True → закрито."""
        try:
            from detection import ai_signals
            ai_s = ai_signals.ai_settings_now()
        except Exception:
            return False
        h = self._lock_health_rec()
        if not ai_s.get('profit_lock', True):
            h['off'] = True
            return False
        h['off'] = False
        side = str(pos.get('side') or '').upper()
        prev = pos.get('ai_lock') if isinstance(pos.get('ai_lock'), dict) else None
        # 20.12: пік угоди не губиться — якщо монітор пропустив тік (рестарт,
        # пауза), береться пік, що вже записаний на позиції.
        prev = self.lock_seed_peak(prev, pos.get('peak_pnl_pct'))
        try:
            st, hit = ai_signals.profit_lock_step(
                side, pos.get('entry_price'), prev, current_price, lo, hi,
                ai_s.get('lock_arm_pct', 1.0), ai_s.get('lock_keep', 0.5),
                be_at=((pos.get('ai_plan') or {}).get('be_at')
                       if isinstance(pos.get('ai_plan'), dict) else None))
        except Exception as e:
            h['err'] = f'{type(e).__name__}: {e}'[:160]
            return False
        h['ticks'] = int(h.get('ticks') or 0) + 1
        h['last_t'] = time.time()
        st['arm_pct'] = float(ai_s.get('lock_arm_pct', 1.0))
        st['keep'] = float(ai_s.get('lock_keep', 0.5))
        st['t'] = time.time()
        newly = bool(st.pop('armed_new', None))
        changed = (prev or {}).get('stop_pct') != st.get('stop_pct') or newly
        pos['ai_lock'] = st
        if newly:
            h['armed'] = int(h.get('armed') or 0) + 1
            h['last_armed'] = {'symbol': symbol, 't': time.time(),
                               'peak_pct': st.get('peak_pct'), 'stop_pct': st.get('stop_pct')}
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', f"{'🌀 Пробій' if pos.get('sbk') else '🤖 ШІ'} · 🔒 Фіксацію прибутку озброєно: пік угоди "
                             f"{float(st.get('peak_pct') or 0):+.2f}% ≥ {float(ai_s.get('lock_arm_pct', 1.0)):g}% → "
                             f"стоп {float(st.get('stop_pct') or 0):+.2f}% (частка піку "
                             f"{float(ai_s.get('lock_keep', 0.5)):g}, не гірше беззбитку з комісіями)",
                             side=pos.get('side'), source='AI')
            except Exception:
                pass
        if changed and time.time() - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = time.time()
            self._persist_book(is_shadow)
        if not hit:
            return False
        px = current_price
        if is_shadow and hit.get('stop_px'):
            px = paper_fill(side, 'sl', hit['stop_px'], current_price)
        h['closed'] = int(h.get('closed') or 0) + 1
        msg = (f"{'🌀 Пробій' if pos.get('sbk') else '🤖 ШІ'} · 🔒 Фіксація прибутку: пік {hit['peak_pct']:+.2f}% → відкат до стопу "
               f"{hit['stop_pct']:+.2f}% (ціна {hit['stop_px']:g})")
        self._persist_book(is_shadow)
        return self._signal_exit_close(symbol, pos, px, is_shadow, ('ai_lock_exit', msg))

    def _ai_trail_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool,
                       lo=None, hi=None, force: bool = False) -> bool:
        """📈 Трейл прибутку угоди ШІ (07.12). Кожен тік: тінь УСІХ варіантів
        (`ai_trail.track`, пише `pos['ai_trail']`), а варіант, обраний мозком
        (`AiEngine.trail_pick`: найкращий у тіні для сценарію / загалом, або
        з налаштувань у режимі «on»), закриває угоду, коли ціна відкотилась від
        піку на його відстань. Стоп ніколи не гірший за беззбиток із комісіями,
        тож у мінусі цей трейл угоду НЕ закриває. Без мережі. True → закрито."""
        try:
            from detection import ai_signals
            at = ai_signals._sib('ai_trail')
            ai_s = ai_signals.ai_settings_now()
            eng = ai_signals.get_ai_engine()
        except Exception:
            return False
        if at is None:
            return False
        side = str(pos.get('side') or '').upper()
        now = time.time()
        prev = pos.get('ai_trail') if isinstance(pos.get('ai_trail'), dict) else None
        try:
            st = at.track(prev, side, pos.get('entry_price'), at.risk_of(pos), current_price,
                          lo, hi, now, pos.get('opened_at'))
        except Exception:
            return False
        mode = ai_s.get('profit_trail') if ai_s.get('profit_trail') in at.MODES else 'learn'
        if force:
            mode = 'on'           # 🔱 QM після TP-1: трейл вмикається завжди (13.12)
        if 'applied' not in st:
            key, why = None, ''
            try:
                if eng is not None and hasattr(eng, 'trail_pick'):
                    key, why = eng.trail_pick(pos.get('ai_scenario') or ('QM' if force else ''), side, mode,
                                              ai_s.get('trail_variant'))
                else:
                    key, why = at.pick(None, '', side, mode, ai_s.get('trail_variant'))
            except Exception:
                key, why = None, ''
            st['applied'], st['applied_why'] = key or '', why
        key = st.get('applied') or ''
        changed = (prev is None or (prev or {}).get('peak_r') != st.get('peak_r')
                   or 'applied' not in (prev or {}))
        v_now = (st.get('v') or {}).get(key) or {}
        v_prev = ((prev or {}).get('v') or {}).get(key) or {}
        pos['ai_trail'] = st
        if key and mode != 'off' and v_now.get('on_t') and not v_prev.get('on_t'):
            changed = True
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', f"🤖 ШІ · 📈 Озброєно трейл прибутку {key}R: пік угоди "
                             f"{float(st.get('peak_r') or 0):+.2f}R, стоп {float(v_now.get('stop_r') or 0):+.2f}R "
                             f"(не гірший за беззбиток) · {st.get('applied_why') or ''}",
                             side=pos.get('side'), source='AI')
            except Exception:
                pass
        if changed and now - float(st.get('_saved', 0) or 0) > 30:
            st['_saved'] = now
            self._persist_book(is_shadow)
        if not key or mode == 'off':
            return False
        hit = at.live_hit(st, key)
        if not hit:
            return False
        rk = float(st.get('risk') or at.risk_of(pos))
        try:
            en = float(pos.get('entry_price') or 0)
            sgn = 1 if side == 'LONG' else -1
            stop_px = en * (1 + sgn * float(hit['stop_r']) * rk / 100.0)
        except (TypeError, ValueError):
            stop_px = None
        px = current_price
        if is_shadow and stop_px:
            px = paper_fill(side, 'sl', stop_px, current_price)
        msg = (f"🤖 ШІ · 📈 Трейл прибутку {key}R: пік {float(hit.get('peak_r') or 0):+.2f}R → "
               f"відкат до стопу {float(hit['stop_r']):+.2f}R"
               + (f" (ціна {stop_px:g})" if stop_px else '') + f" · {st.get('applied_why') or ''}")
        self._persist_book(is_shadow)
        return self._signal_exit_close(symbol, pos, px, is_shadow, ('ai_trail_exit', msg))

    def _check_signal_exits(self, symbol: str, pos: Dict,
                            current_price: float, is_shadow: bool) -> bool:
        """Прогнати самостійні правила виходу. True → позицію ЗАКРИТО."""
        s = self._settings
        # 💥 Пружина — ВЛАСНИЙ, коротший тротл (живий бар, реагуємо швидко).
        if s.get('use_spring_fired_exit'):
            try:
                hit = self._spring_fired_exit_reason(symbol, pos, is_shadow)
            except Exception as e:
                print(f"[TM] spring-fired check error {symbol}: {e}")
                hit = None
            if hit:
                return self._signal_exit_close(symbol, pos, current_price,
                                               is_shadow, hit)
        # 🤖 Вихід ШІ тут БІЛЬШЕ НЕ діє (22.11): ШІ супроводжує лише СВОЇ угоди
        # (`_ai_exit_tick` у моніторах), чужі угоди він не закриває.
        if not (s.get('use_forecast_1h_exit') or s.get('use_forecast_4h_exit')
                or s.get('use_decision_exit') or s.get('use_mm_flat_exit')
                or s.get('use_sbr_exit') or pos.get('sbr_exit_on')):
            return False
        now = time.time()
        _k = self._exit_key(symbol, is_shadow)
        if now - float(self._signal_exit_at.get(_k) or 0) < self.SIGNAL_EXIT_TTL:
            return False
        self._signal_exit_at[_k] = now
        try:
            # 🧮 VSV — ОКРЕМЕ правило, ПОЗА комбінуванням `signal_exit_mode`
            # (там нейтраль ЛАМАЄ збіг, тут вона і є підставою для виходу).
            # Перевіряємо його ПЕРШИМ: це читання готового знімка, тоді як
            # прогноз/Decision можуть коштувати помітно більше.
            hit = self._mm_flat_exit_reason(symbol, pos)
            if not hit:
                # 🔔 SBR — теж ОКРЕМЕ правило (подія «зʼявився протилежний
                # сигнал»), поза AND/OR вердиктів; читання памʼяті рушія.
                hit = self._sbr_exit_reason(symbol, pos, current_price, is_shadow)
            if not hit:
                hit = self._signal_exit_reason(symbol, pos)
        except Exception as e:
            print(f"[TM] signal-exit check error {symbol}: {e}")
            return False
        if not hit:
            return False
        return self._signal_exit_close(symbol, pos, current_price, is_shadow, hit)

    AI_EXIT_TTL = 20.0

    def _ai_exit_reason(self, symbol: str, pos: Dict, current_price,
                        is_shadow: bool = False) -> Optional[tuple]:
        """🤖 Вихід з угоди ШІ — ЄДИНИЙ МОЗОК (17.11): вердикт ⚠ аномалій
        (`ai_signals.exit_score`: живий 1h-бар із КЕШУ `_spring_fire_view`,
        аномалії від входу з БД, прогрес до цілі Пружини, віддача від піку) +
        супровід за ПЛАНОМ угоди мозку графіка (`professional_exit`: стоп плану,
        підтверджений розворот 15m/1h, віддача ≥ ½ піку, ціль, часовий стоп).
        Зводить їх `ai_brain.exit_merge`. Бари — ЛИШЕ кеш рушія ШІ (монітор у
        мережу не ходить). Знімок рішення — `pos['ai_exit']` (🚨 + 🔬)."""
        s = self._settings
        tk = getattr(self, '_ai_exit_at', None)
        if tk is None:
            tk = self._ai_exit_at = {}
        k = self._exit_key(symbol, is_shadow)
        now = time.time()
        if now - float(tk.get(k) or 0) < self.AI_EXIT_TTL:
            return None
        tk[k] = now
        from detection import ai_signals
        _ais = getattr(ai_signals, 'ai_settings_now', None)
        ai_s = _ais() if callable(_ais) else {'exit_enabled': s.get('use_ai_exit'),
                                              'exit_mode': s.get('ai_exit_mode')}
        if not ai_s.get('exit_enabled'):
            return None
        vw = self._spring_fire_view(symbol, fetch=False) or {}
        # ⚠ аномалії ВІД ВХОДУ (не давніші за EXIT_LOOK_MAX, не коротше 2 год):
        # вихід судить усю поведінку обсягу за час угоди, а не лише останні 2 год.
        try:
            opened = float(pos.get('opened_at') or 0) or None
        except (TypeError, ValueError):
            opened = None
        t0 = now - ai_signals.ANOM_LOOK_SEC
        if opened:
            t0 = max(now - ai_signals.EXIT_LOOK_MAX, min(t0, opened))
        anoms = self._trade_anomalies(symbol, t0, now)
        exh = self.trade_exh_for(pos, vw) or {}
        pnl = None
        try:
            en = float(pos.get('entry_price') or 0)
            px = float(current_price or 0)
            if en > 0 and px > 0:
                pnl = (px / en - 1) * 100 * (1 if str(pos.get('side')).upper() == 'LONG' else -1)
        except (TypeError, ValueError):
            pnl = None
        peak = ((pos.get('research') or {}).get('pk') or {}).get('pnl')
        if peak is None:
            peak = pos.get('peak_pnl_pct')
        mult = {}
        try:
            eng = ai_signals.get_ai_engine()
            mult = eng.calibration() if eng else {}
        except Exception:
            mult = {}
        lv, ch = ai_signals.scanner_context(getattr(self, 'scanner', None), symbol)
        try:
            r = ai_signals.exit_score(pos.get('side'), vw, anoms, now, exh, pnl, peak, mult,
                                      lv, ch, opened_at=opened, look=now - t0)
        except TypeError:                     # старіший ai_signals без opened_at/look
            r = ai_signals.exit_score(pos.get('side'), vw, anoms, now, exh, pnl, peak, mult, lv, ch)
        mode = ai_s.get('exit_mode') if ai_s.get('exit_mode') in ('confirmed', 'all') else 'confirmed'
        # 🌀 ЗАРЯД У БІК УГОДИ (вимога 22.11): «якщо монета все ще має хороший
        # заряд, то приймати рішення про вихід ще зарано, хіба що на це впливають
        # інші фактори» — потенціал Пружини в бік угоди зараз (той самий запис,
        # що колонка «Заряд»).
        charge = None
        try:
            _hp = float(ai_s.get('hold_pot') or 0)
            rec = self._spring_rec(symbol) if _hp > 0 else None
            if rec:
                _side = str(pos.get('side') or '').upper()
                charge = {'pot': rec.get('pot_long' if _side == 'LONG' else 'pot_short'),
                          'min': _hp, 'state': rec.get('state'), 'charge': rec.get('charge')}
        except Exception:
            charge = None
        # 🪤 Хибний старт (23.11): угода з E2, закрита після входу 1h-свічка
        # повернулась у коробку за межу пробою → вихід (захисний).
        fs = None
        _dsc = pos.get('ai_discharge') or {}
        if ai_s.get('false_start_exit', True) and _dsc.get('edge') and opened:
            try:
                eng0 = ai_signals.get_ai_engine()
                if eng0 is not None and hasattr(eng0, 'false_start_check'):
                    fs = eng0.false_start_check(symbol, pos.get('side'), _dsc['edge'], opened)
            except Exception:
                fs = None
        # 🧱 X6 «Structural Failure» (07.12): значущий свінг 15m пробито закриттям
        # і не повернуто — вихід навіть без аномалій обсягу (захисний).
        sf = None
        if opened:
            try:
                eng2 = ai_signals.get_ai_engine()
                if eng2 is not None and hasattr(eng2, 'structure_check'):
                    sf = eng2.structure_check(symbol, pos.get('side'), opened)
            except Exception:
                sf = None
        # 📦 Протилежний VOB 5m (07.12): самий останній блок графіка 5m проти угоди,
        # не зламаний і зʼявився ПІСЛЯ входу (кеш рушія, без мережі).
        ov = None
        if opened:
            try:
                eng3 = ai_signals.get_ai_engine()
                if eng3 is not None and hasattr(eng3, 'opp_vob_check'):
                    ov = eng3.opp_vob_check(symbol, pos.get('side'), opened)
            except Exception:
                ov = None
        # 🧠 супровід за планом мозку графіка (кеш барів; немає → HOLD)
        pro_d = self._ai_plan_follow(symbol, pos, current_price, ai_signals)
        _sibm = getattr(ai_signals, '_sib', None)
        if callable(_sibm):
            ai_brain = _sibm('ai_brain')
        else:                                 # старіший ai_signals без _sib
            from detection import ai_brain
        try:
            m = ai_brain.exit_merge(pos.get('side'), r, pro_d, mode, pos.get('ai_plan'),
                                    current_price, charge=charge, false_start=fs, structure=sf,
                                    opp_vob=ov)
        except TypeError:                     # старіший ai_brain без charge= / structure= / opp_vob=
            m = ai_brain.exit_merge(pos.get('side'), r, pro_d, mode, pos.get('ai_plan'), current_price)
        pos['ai_exit'] = {'score': r['score'], 'parts': r['parts'], 'ready': m['close'],
                          'hold': r.get('hold'), 'notes': ((r.get('flow_notes') or []) + m['notes'])[:8],
                          'verdict': m['verdict'], 'verdict_ua': m['verdict_ua'],
                          'groups': m['groups'], 'checklist': m['checklist'],
                          'scenario': r.get('scenario'), 'scenarios': r.get('scenarios'),
                          'anoms': len(anoms), 'ts': int(now), 'mode': mode,
                          'plan': m['plan'], 'r': m['r'], 'peak_r': m['peak_r'],
                          'data_ok': m['data_ok'], 'charge': m.get('charge'),
                          'plan_src': 'ai' if pos.get('ai_plan') else ('chart' if m['plan'] else None),
                          'opp_vob': ov}
        if ov:
            try:
                TradeManager._ai_note_opp_vob(self, symbol, pos, ov, m, current_price,
                                              ai_signals.get_ai_engine())
            except Exception:
                pass
        # 🎓 Самонавчання (24.11): причина виходу, яка в тіні частіше виявлялась
        # «зарано», сама угоду не закриває. Захисні — завжди.
        if m['close']:
            try:
                eng1 = ai_signals.get_ai_engine()
                if eng1 is not None and hasattr(eng1, 'exit_trust'):
                    try:                      # 🧠 пам'ять дивиться ще й R угоди
                        ok1, why1 = eng1.exit_trust(m['verdict'], m.get('r'))
                    except TypeError:
                        ok1, why1 = eng1.exit_trust(m['verdict'])
                else:
                    ok1, why1 = True, ''
            except Exception:
                ok1, why1 = True, ''
            if not ok1:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['learn_hold'] = why1
                pos['ai_exit']['notes'] = ([why1] + list(pos['ai_exit'].get('notes') or []))[:8]
        # 🛑 07.12: угода в МІНУСІ закривається лише жорсткими причинами
        # (ai_brain.LOSS_HARD: стоп плану, хибний старт, віддача прибутку — 28.12);
        # мʼякі вердикти чекають — тінь веде, що дало б закриття саме тут.
        if m['close']:
            try:
                _lg = getattr(ai_brain, 'loss_gate', None)
                _slo = bool(ai_s.get('loss_sl_only', False))
                try:
                    ok2, why2 = (_lg(m['verdict'], pnl, bool(ai_s.get('loss_hard_only', True)), _slo)
                                 if callable(_lg) else (True, ''))
                except TypeError:             # старіший ai_brain без sl_only=
                    ok2, why2 = _lg(m['verdict'], pnl, bool(ai_s.get('loss_hard_only', True)))
            except Exception:
                ok2, why2 = True, ''
                _slo = False
            if not ok2 and not _slo:          # 🧠 супер мозок: такий вихід у мінусі був вчасно?
                try:
                    _e4 = ai_signals.get_ai_engine()
                    ok3, why3 = (_e4.loss_close_ok(m['verdict'])
                                 if _e4 is not None and hasattr(_e4, 'loss_close_ok') else (False, ''))
                except Exception:
                    ok3, why3 = False, ''
                if ok3:
                    ok2 = True
                    pos['ai_exit']['notes'] = ([why3] + list(pos['ai_exit'].get('notes') or []))[:8]
            if not ok2:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['loss_hold'] = why2
                pos['ai_exit']['notes'] = ([why2] + list(pos['ai_exit'].get('notes') or []))[:8]
                try:
                    TradeManager._ai_note_loss_held(self, symbol, pos, m, pnl, current_price, why2)
                except Exception:
                    pass
        if m['close']:                        # 🔒 28.12: «close» у плюсі — лише після озброєння фіксації
            try:
                _eg = getattr(ai_brain, 'early_close_gate', None)
                ok4, why4 = (_eg(m['verdict'], pnl, pos.get('peak_pnl_pct'),
                                 ai_s.get('lock_arm_pct', 1.0), bool(ai_s.get('profit_lock', True)))
                             if callable(_eg) else (True, ''))
            except Exception:
                ok4, why4 = True, ''
            if not ok4:
                m = dict(m, close=False)
                pos['ai_exit']['ready'] = False
                pos['ai_exit']['early_hold'] = why4
                pos['ai_exit']['notes'] = ([why4] + list(pos['ai_exit'].get('notes') or []))[:8]
        if not m['close']:
            try:                              # ⏰ перше відкладене свідчення (для «запізно»)
                TradeManager._ai_note_held(self, pos, m, pos['ai_exit'])
            except Exception:
                pass
            return None
        _sct = r.get('scenario_text') if m['verdict'] == 'scenario' else ''
        pl = m['plan'] or {}
        return ('ai_exit', f"🤖 Вихід ШІ: {m['verdict_ua']}"
                           + (f" · 🧩 {_sct}" if _sct else '')
                           + f" · {ai_brain.exit_groups_text(m)}"
                           + (f" · R {m['r']} (пік {m['peak_r']}R)" if m['r'] is not None else '')
                           + (f" · план: стоп {pl.get('stop')} · ціль {pl.get('target')}" if pl else '')
                           + (f" · {'; '.join(m['notes'][:3])}" if m['notes'] else '')
                           + (f" · потік: {', '.join(r['flow_notes'][:3])}" if r.get('flow_notes') else ''))

    def _ai_note_opp_vob(self, symbol: str, pos: Dict, ov: Dict, m: Dict, price, eng) -> None:
        """📦 Момент «у відкритій угоді ШІ зʼявився протилежний VOB 5m» (07.12):
        ОДИН раз на блок — на позицію (`ai_opp_vob`, іде в закритий запис), у тінь
        рушія (чи мав блок рацію за 4 год і що дав би вихід саме тут) і в 🧾 Лог."""
        key = int(ov.get('seen_t') or ov.get('t') or 0)
        seen = pos.setdefault('ai_opp_vob', [])
        if not key or any(int(x.get('seen_t') or 0) == key for x in seen):
            return
        def _num(v):
            try:
                x = float(v)
                return x if x == x and x > 0 else None
            except (TypeError, ValueError):
                return None
        entry, sd = _num(pos.get('entry_price')), str(pos.get('side') or '').upper()
        pnl = None
        if entry and price:
            pnl = round((float(price) - entry) / entry * 100.0 * (1 if sd == 'LONG' else -1), 3)
        rec = {'seen_t': key, 't': ov.get('t'), 'side': ov.get('side'), 'top': ov.get('top'),
               'bottom': ov.get('bottom'), 'vol_pct': ov.get('vol_pct'), 'px': _num(price),
               'r': m.get('r'), 'pnl': pnl, 'at': int(time.time()),
               'closed': m.get('verdict') == 'opp_vob' and bool(m.get('close'))}
        seen.append(rec)
        del seen[:-12]
        if eng is not None and hasattr(eng, 'ovob_note'):
            try:
                eng.ovob_note(symbol, sd, ov, price, (pos.get('ai_plan') or {}).get('risk_pct'),
                              m.get('r'), pnl, pos.get('opened_at'))
            except Exception:
                pass
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'ai_exit_note',
                         f"🤖 ШІ · 📦 зʼявився протилежний VOB 5m ({ov.get('side')}) "
                         f"{ov.get('bottom')}–{ov.get('top')}"
                         + (f" · обсяг {ov.get('vol_pct')}%" if ov.get('vol_pct') else '')
                         + (f" · угода {pnl:+.2f}%" if pnl is not None else '')
                         + (f" ({m.get('r')}R)" if m.get('r') is not None else '')
                         + (' → ВИХІД' if rec['closed'] else ' → лише інформація для статистики (вихід не рахує), тримаємо'),
                         side=sd, source='AI', extra={'opp_vob': rec})
        except Exception:
            pass

    @staticmethod
    def ai_held_reason(m: Dict, snap: Optional[Dict] = None) -> Optional[Dict]:
        """⏰ Чи було свідчення за вихід, яке НЕ закрило угоду, і чому (07.12).
        → {verdict, why} | None. ЧИСТА. Свідчення = вердикт, що відкладено
        (🌀 заряд, ⚡ продовження, 🎓 навчання), або ціна / прибуток уже за вихід."""
        m, snap = m or {}, snap or {}
        v = m.get('verdict')
        g = m.get('groups') or {}
        if snap.get('learn_hold'):
            return {'verdict': v, 'why': '🎓 ' + str(snap['learn_hold'])[:140]}
        if v == 'charged':
            ch = m.get('charge') or {}
            return {'verdict': v, 'why': f"🌀 заряд Пружини в бік угоди {ch.get('pot')} ≥ {ch.get('min')}"}
        if v == 'hold':
            return {'verdict': v, 'why': '⚡ свіже продовження за угодою тримало'}
        if v == 'watch':
            return {'verdict': v, 'why': '👁 аномалії проти без підтвердження ціною / прибутком'}
        if v == 'wait' and (g.get('price') or g.get('profit')):
            return {'verdict': v, 'why': '⏳ ціна / прибуток за вихід, але без аномалій обсягу'}
        return None

    def _ai_note_loss_held(self, symbol: str, pos: Dict, m: Dict, pnl, price, why: str) -> None:
        """🛑 Мʼякий вихід, відкладений, бо угода в мінусі (07.12): ПЕРШИЙ момент
        (ціна, PnL, вердикт) і лічильник → `pos['ai_loss_held']` (іде в закритий
        запис і тінь «утримання в мінусі»). У 🧾 Лог — один рядок на вердикт."""
        cur = pos.get('ai_loss_held')
        v = m.get('verdict')
        if cur:
            cur['n'] = int(cur.get('n') or 1) + 1
            cur['last_t'] = int(time.time())
            if v in (cur.get('verdicts') or []):
                return
            cur.setdefault('verdicts', []).append(v)
        else:
            try:
                p = round(float(pnl), 3)
            except (TypeError, ValueError):
                p = None
            pos['ai_loss_held'] = {'t': int(time.time()), 'pnl': p, 'r': m.get('r'),
                                   'px': price, 'verdict': v, 'verdicts': [v], 'n': 1}
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'ai_exit_note', f"🤖 ШІ · {why}", side=pos.get('side'),
                         source='AI', extra={'verdict': v, 'pnl': pnl})
        except Exception:
            pass

    def _ai_note_held(self, pos: Dict, m: Dict, snap: Optional[Dict]) -> None:
        """Запамʼятати ПЕРШЕ відкладене свідчення за вихід (і лічильник) — щоб
        після закриття самонавчання знало, ЧОМУ вихід запізнився."""
        h = TradeManager.ai_held_reason(m, snap)
        try:                                  # важить лише свідчення, поки угода в ПЛЮСІ
            in_profit = m.get('r') is not None and float(m.get('r')) > 0
        except (TypeError, ValueError):
            in_profit = False
        if not h or not in_profit:
            return
        cur = pos.get('ai_exit_held')
        if cur:
            cur['n'] = int(cur.get('n') or 1) + 1
            cur['last_t'] = int(time.time())
            return
        pos['ai_exit_held'] = {'t': int(time.time()), 'r': m.get('r'), 'verdict': h['verdict'],
                               'verdict_ua': m.get('verdict_ua'), 'why': h['why'], 'n': 1}

    def _ai_plan_follow(self, symbol: str, pos: Dict, current_price,
                        ai_signals=None) -> Optional[Dict]:
        """🧠 Супровід угоди за ПЛАНОМ мозку графіка (частина «🤖 Вихід з угоди
        ШІ», 17.11): закриті 15m/1h/4h бари з КЕШУ рушія ШІ — стоп від ATR /
        структури на вході, підтверджений розворот 15m/1h, віддача прибутку,
        часовий стоп. Немає даних / рушія → None (вихід не вигадуємо: працюють
        аномалії і стоп плану угоди). Знімок — `pos['ai_pro']` (стисло)."""
        if ai_signals is None:
            from detection import ai_signals
        eng = ai_signals.get_ai_engine()
        if eng is None or not hasattr(eng, 'professional_exit'):
            return None
        side = str(pos.get('side') or '').upper()
        try:
            opened = float(pos.get('opened_at') or 0)
            entry = float(pos.get('entry_price') or 0)
        except (TypeError, ValueError):
            return None
        if side not in ('LONG', 'SHORT') or entry <= 0 or opened <= 0:
            return None
        peak = ((pos.get('research') or {}).get('pk') or {}).get('pnl')
        if peak is None:
            peak = pos.get('peak_pnl_pct')
        peak_price = None
        try:
            if peak is not None:
                peak_price = entry * (1.0 + float(peak) / 100.0 * (1.0 if side == 'LONG' else -1.0))
        except (TypeError, ValueError):
            peak_price = None
        d = eng.professional_exit(symbol, side, entry, opened,
                                  current_price=current_price, peak_price=peak_price)
        slim = getattr(eng, '_pro_exit_slim', None)
        pos['ai_pro'] = dict(slim(d) if callable(slim) else
                             {k: d.get(k) for k in ('action', 'close', 'reason', 'explanation')})
        return d

    def _signal_exit_close(self, symbol: str, pos: Dict, current_price: float,
                           is_shadow: bool, hit: tuple) -> bool:
        reason, why = hit
        print(f"[TM] 🔻 {reason} for {symbol}: {why}")
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'closed', f'{why} → закриття позиції',
                         side=pos.get('side'), source='TM')
        except Exception:
            pass
        px = current_price or pos.get('entry_price')
        try:
            pos['_exit_why'] = str(why or '')[:300]   # 28.12: правда в описі причини
        except Exception:
            pass
        if is_shadow:
            self._close_shadow(symbol, px, reason=reason)
        else:
            self._close_position(symbol, px, reason=reason)
        return True

    def _opp_ob_baseline(self, symbol: str, pos: Dict, exit_tf: str,
                         row: Dict, is_shadow: bool = False) -> Optional[Dict]:
        """База «який OB стояв на момент відкриття угоди» для правила
        🧱 Opposite OB Exit.

        Повертає dict бази, або None якщо базу ЩОЙНО зафіксовано (тоді викликач
        нічого не робить — це стан на вході, а не подія «з'явився новий блок»).

        База перезаписується, коли змінюється сама позиція (інший бік або інший
        час відкриття) чи обраний TF — тож нова угода завжди починає з чистого
        аркуша, а перемикання TF у налаштуваннях не тягне стару базу."""
        key = f"{pos.get('side')}|{pos.get('opened_at')}|{exit_tf}"
        # ⚠️ База — своя на КОЖНУ книгу (real/paper можуть мати різні угоди).
        bk = self._exit_key(symbol, is_shadow)
        cur = self._opp_ob_base.get(bk)
        if cur and cur.get('key') == key:
            return cur
        # 💾 База живе й НА ПОЗИЦІЇ (`opp_ob_base`), яка персиститься: після
        # рестарту відновлюємо її, а не фіксуємо заново з поточного блоку —
        # інакше протилежний OB, що зʼявився під час простою, став би «базою»
        # і правило його проґавило. Памʼять і позиція тримають ОДИН обʼєкт,
        # тож зсув бази (`base['bar_time'] = …`) потрапляє в обидва місця.
        saved = pos.get('opp_ob_base')
        if isinstance(saved, dict) and saved.get('key') == key:
            self._opp_ob_base[bk] = saved
            return saved
        base = {
            'key': key,
            # `bar_time` блоку, що вже стояв на вході. None → блоку не було
            # зовсім, тоді БУДЬ-ЯКИЙ протилежний блок далі буде новим.
            'bar_time': (int(row['bar_time']) if row.get('bar_time') else None),
        }
        self._opp_ob_base[bk] = base
        pos['opp_ob_base'] = base
        self._persist_book(is_shadow)
        return None

    def _persist_book(self, is_shadow: bool) -> None:
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception:
            pass
    
    def _get_forecast_1h(self, symbol: str) -> Optional[Dict]:
        """Read the latest Forecast 1H for the symbol from forecast_engine cache."""
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if not fe:
                return None
            cached = fe.get(symbol)
            if not cached:
                return None
            return cached.get('forecast_1h')
        except Exception:
            return None
    
    def _get_forecast_both(self, symbol: str) -> Optional[Dict]:
        """Read both 1H and 4H forecasts, returned in the dual-TF shape
        {f1_side, f1_conf, f4_side, f4_conf} consumed by the evaluator's
        two independent forecast levers. Also carries legacy 'side'/'confidence'
        (= 1H) so any older reader keeps working."""
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if not fe:
                return None
            cached = fe.get(symbol)
            if not cached:
                return None
            f1 = cached.get('forecast_1h') or {}
            f4 = cached.get('forecast_4h') or {}
            return {
                'f1_side': f1.get('side', 0), 'f1_conf': f1.get('confidence', 0),
                'f4_side': f4.get('side', 0), 'f4_conf': f4.get('confidence', 0),
                # legacy 1H fields for backward compat
                'side': f1.get('side', 0), 'confidence': f1.get('confidence', 0),
            }
        except Exception:
            return None
    
    # ------------------------------------------------------------------
    # 🎯 АВТОПІЛОТ УГОДИ — супровід по ГРАФІКУ (detection/trade_pilot.py)
    # ------------------------------------------------------------------
    # Перевіряти графік на кожен тік монітора (деф. 4с) немає сенсу: свінги й
    # пули ліквідності так швидко не змінюються, а збір контексту не безкоштовний.
    PILOT_TTL = 20.0

    def _pilot_context(self, symbol: str, side: str) -> Dict:
        """Зібрати ОБ'ЄКТИ ГРАФІКА для автопілота. ЄДИНЕ місце з I/O — далі
        працюють чисті функції `trade_pilot`.

        Джерела ті самі, що малюють графік і живлять фільтри — тож рішення
        автопілота завжди можна звірити очима з тим, що видно на екрані:
          • swing high/low — `_swing_hl_for_tf` (той самий дилінг-діапазон, що
            дає PD-зону й лінії Strong/Weak на графіку);
          • runway — пули ліквідації попереду руху з VSV-моделі (liq-map);
          • POC — `compute_poc` з тими самими параметрами, що й бейдж чарту.
        """
        ctx = {'swing': None, 'runway': None, 'poc': None,
               'vah': None, 'val': None,
               'swing_tf': None, 'poc_hours': None}
        s = self._settings
        try:
            sc = self.scanner
        except Exception:
            sc = None
        # 1) Дилінг-діапазон (swing high/low).
        try:
            if sc is not None:
                tf = str(s.get('pilot_swing_tf', '') or ''
                         ) or sc.get_settings().get('swing_hl_timeframe', '1h') or '1h'
                ctx['swing'] = sc._swing_hl_for_tf(symbol, tf)
                ctx['swing_tf'] = tf
        except Exception as e:
            print(f"[TM-Pilot] swing ctx warn {symbol}: {e}")
        # 2) Пули ліквідності попереду руху — з тієї самої VSV-моделі.
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if ff:
                fd = ff._fuel_dir_smoothed(symbol) or {}
                rw = fd.get('runway') or {}
                # `runway` рахується у бік VSV. Для автопілота потрібен бік
                # НАШОЇ угоди — беремо його, лише якщо напрямки збігаються,
                # інакше «ціль» вказувала б у протилежний бік.
                ctx['runway'] = rw if rw.get('dir') == side else None
        except Exception as e:
            print(f"[TM-Pilot] runway ctx warn {symbol}: {e}")
        # 3) POC — той самий розрахунок, що й бейдж на графіку (має свій кеш).
        try:
            from detection.volume_profile import compute_poc
            ctx['poc_hours'] = int(s.get('pilot_poc_hours', 72) or 72)
            _p = compute_poc(symbol,
                             hours=ctx['poc_hours'],
                             market=str(s.get('poc_filter_market', 'FUTURES') or 'FUTURES'))
            ctx['poc'] = (_p or {}).get('poc') if isinstance(_p, dict) else _p
            # VAH/VAL приходять ТИМ САМИМ викликом — беремо їх як додаткові
            # цілі безкоштовно (жодного зайвого запиту до біржі).
            if isinstance(_p, dict):
                ctx['vah'], ctx['val'] = _p.get('vah'), _p.get('val')
        except Exception as e:
            print(f"[TM-Pilot] poc ctx warn {symbol}: {e}")
        return ctx

    @staticmethod
    def _pilot_key(symbol: str, is_shadow: bool) -> str:
        """Ключ стану автопілота — символ **І КНИГА**.

        🐞 Кейс TRXUSDT (03.09). `_pilot_state` і `_pilot_at` були ключовані
        ЛИШЕ символом, а по одній монеті можуть одночасно стояти РЕАЛЬНА і
        ПАПЕРОВА позиції з РІЗНИМИ входом, стопом і ціллю. Наслідки:
          • `/api/tm/state` підмішував ОДИН знімок в ОБИДВІ таблиці — у
            paper-рядку показувалось R реальної угоди (на скріні «114.38R»
            при фактичних 3.72R: у другої позиції стоп стояв майже в
            беззбитку);
          • спільний троттл `_pilot_at` означав, що монітор, який встиг
            першим, БЛОКУЄ пілот другої книги на цілий `PILOT_TTL` — одна з
            позицій фактично лишалась без супроводу;
          • закриття реальної позиції стирало стан паперової.
        """
        return f"{(symbol or '').upper()}|{'S' if is_shadow else 'R'}"

    def _magnet_objective(self, symbol: str, side: str, entry) -> Optional[Dict]:
        """🧲 ЦІЛЬ УГОДИ З НАЙБІЛЬШОГО МАГНІТУ драбини ліквідності.

        Повертає обʼєкт у форматі цілі автопілота (`{price,dist_pct,kind,label}`)
        або None із причиною в лозі.

        ⚠️ **БЕРЕМО БЛИЖНЮ МЕЖУ сходинки, а не її підпис.** Магніт — це СМУГА
        `[price .. price_hi]`, і ціна доходить до неї з одного боку: LONG
        зустрічає НИЖНЮ межу, SHORT — ВЕРХНЮ. Виходити треба на першому дотику
        до кластера, а не сподіватись, що ціна прошиє його наскрізь. Для LONG
        це збігається з підписом у банері (там показується `price`), для SHORT
        — ні, і це навмисно.

        ⚠️ **МАГНІТ ПИТАЄМО ЗА НАПРЯМКОМ УГОДИ** (`side` + `price_ref`), а не
        «найбільший узагалі». Драбина симетрична навколо ціни, тож найтовща
        сходинка часто лежить ПОЗАДУ входу — і раніше ми в такому разі
        відмовлялись від магніту ЗОВСІМ, хоча попереду стояли інші кластери.
        Реальний кейс: маса зверху 66.2% (💧 фільтр саме тому й пускав LONG),
        а найбільша ОКРЕМА сходинка 14.2% — знизу; LONG лишався без магнітного
        TP-2 у напрямку, який ліквідність підтримує. Ті самі дані давали
        протилежні висновки у двох місцях — та сама помилка, що з PD-зоною.
        Тепер сканер віддає найбільшу сходинку ПОПЕРЕДУ, а «магніт банера»
        приходить окремо (`global_row`) — щоб у лозі було видно розбіжність.

        ⚠️ Три перевірки, без яких рівень безглуздий:
          1. магніт мусить бути ПОПЕРЕДУ ВХОДУ — вибір це вже гарантує, але
             перевірка лишається: вона страхує старіший сканер (фолбек нижче)
             і робить правило видимим у ЦЬОМУ файлі;
          2. відстань ≥ `tp_min_gap_pct` — інакше комісія зʼїсть вихід;
          3. дані взагалі є (біржа могла не відповісти).
        """
        # ⚠️ ДВА РІЗНІ «ні»: (а) біржа не відповіла — треба спробувати ще;
        # (б) відповіла, але магніт не годиться — питати вдруге немає сенсу.
        # Розрізняємо ПРАПОРЦЕМ, а не текстом причини: розбирати рядок, щоб
        # ухвалити рішення, — саме той спосіб, який тихо ламається від однієї
        # правки формулювання.
        self._magnet_data_ok = False
        try:
            e = float(entry)
        except (TypeError, ValueError):
            return None
        if not e or e <= 0 or side not in ('LONG', 'SHORT'):
            return None
        try:
            from detection.smc_scanner import get_smc_scanner
            sc = get_smc_scanner()
            if sc is None:
                mg = None
            else:
                try:
                    mg = sc.get_liq_magnet(symbol, side=side, price_ref=e)
                except TypeError:
                    # Старіший сканер без вибору за напрямком (файли можуть
                    # оновлюватись у різному порядку) — беремо глобальний
                    # магніт, перевірка «попереду входу» нижче його відсіє.
                    mg = sc.get_liq_magnet(symbol)
        except Exception as ex:
            self._magnet_skip = f'збій запиту: {str(ex)[:60]}'
            return None
        if not mg or not mg.get('ok'):
            self._magnet_skip = (mg or {}).get('reason') or 'немає даних'
            return None
        self._magnet_data_ok = True      # відповідь є — далі рішення остаточне
        row = mg.get('row') or {}
        try:
            lo = float(row.get('price'))
            hi = float(row.get('price_hi', lo))
        except (TypeError, ValueError):
            self._magnet_skip = 'сходинка без цін'
            return None
        edge = lo if side == 'LONG' else hi
        if edge <= 0:
            self._magnet_skip = 'нульова ціна магніту'
            return None
        ahead = (edge > e) if side == 'LONG' else (edge < e)
        if not ahead:
            self._magnet_skip = (f'магніт {self._fmt_price(edge)} ПОЗАДУ входу '
                                 f'{self._fmt_price(e)} — ціллю бути не може')
            return None
        _note = mg.get('note') or ''
        dist = abs(edge - e) / e * 100.0
        try:
            gap = float(self._settings.get('pilot_tp_min_gap_pct', 0) or 0)
        except (TypeError, ValueError):
            gap = 0.0
        if gap > 0 and dist < gap:
            self._magnet_skip = (f'магніт лише за {dist:.2f}% від входу '
                                 f'(мін. зазор {gap}%)')
            return None
        self._magnet_skip = ''
        _pct = mg.get('pct') or ''
        return {'price': edge, 'dist_pct': round(dist, 3), 'kind': 'magnet',
                'label': f'магніт ліквідності {_pct}'.strip(),
                'magnet_lo': lo, 'magnet_hi': hi, 'note': _note,
                'exchange': mg.get('exchange')}

    def _liq_ladder_levels(self, symbol: str, side: str) -> list:
        """💧 Сходинки драбини ліквідності як рівні-кандидати для Manual TP-1.

        Вимога користувача (09.09): «Став автоматично значення із 💧
        Ліквідність щось із середню шкалу між 🧲 найбільший магніт і поточна
        ціна». Тобто TP-1 більше НЕ обʼєкт автопілота, а СХОДИНКА драбини.

        ⚠️ **ТОЙ САМИЙ ЗРІЗ, ЩО ДАВ МАГНІТ.** `get_liq_magnet` віддає і
        `row` (магніт → TP-2), і `rows` (уся драбина → кандидати TP-1) з
        ОДНОГО кешованого знімка. Тому: (а) мережі це не коштує НІЧОГО —
        `_liq_snapshot` уже в кеші після вибору магніту; (б) обидва рівні
        угоди рахуються з ОДНИХ даних, і «TP-1 з однієї драбини, TP-2 з
        іншої» структурно неможливо (урок PD-зони).

        ⚠️ **Ближню межу смуги рахує `ladder.magnet_edge`** — ТА САМА функція,
        що для магніту (LONG зустрічає нижню межу, SHORT — верхню). Своєї
        копії правила тут НЕ заводимо.
        """
        if side not in ('LONG', 'SHORT'):
            return []
        try:
            from detection.smc_scanner import get_smc_scanner
            sc = get_smc_scanner()
            if sc is None:
                return []
            try:
                mg = sc.get_liq_magnet(symbol, side=side)
            except TypeError:
                mg = sc.get_liq_magnet(symbol)   # старіший сканер
        except Exception:
            return []
        rows = (mg or {}).get('rows') or []
        if not rows:
            return []
        try:
            from detection.liquidation_map import ladder as _lad
        except Exception:
            return []
        out = []
        for r in rows:
            try:
                edge = _lad.magnet_edge(r, side)
            except Exception:
                edge = None
            if not edge or edge <= 0:
                continue
            try:
                lo, hi = float(r.get('price')), float(r.get('price_hi', r.get('price')))
                lbl = _lad.fmt_band_ua(lo, hi)
            except Exception:
                lbl = 'сходинка ліквідності'
            out.append({'price': edge, 'pct': r.get('pct'), 'label': lbl})
        return out

    def _pilot_tick(self, symbol: str, pos: Dict, current_price: float,
                    is_shadow: bool) -> bool:
        """Один такт автопілота. True → позицію ЗАКРИТО (ціль досягнуто)."""
        s = self._settings
        if not s.get('pilot_enabled'):
            return False
        # 🧮 ПРАВИЛО «VSV LiQ ⚖ → вихід» ВИМИКАЄ АВТОМАТИКУ АВТОПІЛОТА.
        # Вимога користувача (17.09): «якщо увімкнено 🧮 VSV LiQ ⚖ → вихід,
        # потрібно автоматично вимкнути все, що стосується автоматичного
        # 🎯 Автопілота; якщо Manual TP-1 або TP-2 виставлені вручну, бот має
        # реагувати на ручні дані».
        # Вихід із угоди тоді веде ОДИН господар — 🧮 показник; автопілот не має
        # ні закривати на своїй цілі, ні вести стоп, ні підставляти свої рівні.
        # ⚠️ ОДИН гейт на ВЕСЬ такт, а не сім окремих: усе автоматичне
        # (вибір цілі, 🧲 магніт, трейл, `take`, автозаповнення TP, якір R)
        # живе САМЕ тут, тож вимкнути його можна рівно в одному місці.
        # ⚠️ РУЧНІ рівні НЕ зачеплені: `_check_manual_tp1` і `_check_manual_sl_tp`
        # стоять у моніторі ОКРЕМО від автопілота, а ⚖️ «TP-1 → беззбиток»
        # викликається з `_check_manual_tp1` — тест-замок стереже обидва.
        # ⚠️ ОДНА здатність лишається — 🧲 магніт у Manual TP-1 (вимога 17.09).
        # Вона живе в ОКРЕМОМУ редукованому такті і НІЧОГО не закриває, тож
        # гейт тут і далі стоїть найпершим: повний план сюди не доходить.
        if self._pilot_auto_off(s):
            self._pilot_magnet_tp1(symbol, pos, current_price, is_shadow)
            return False
        side = pos.get('side')
        if side not in ('LONG', 'SHORT'):
            return False
        now = time.time()
        pkey = self._pilot_key(symbol, is_shadow)
        if now - float(self._pilot_at.get(pkey) or 0) < self.PILOT_TTL:
            return False
        self._pilot_at[pkey] = now

        try:
            from detection import trade_pilot
        except Exception as e:
            print(f"[TM-Pilot] module import error: {e}")
            return False
        try:
            ctx = self._pilot_context(symbol, side)
            cfg = {k[6:]: s[k] for k in s
                   if k.startswith('pilot_') and k[6:] in trade_pilot.DEFAULTS}
            # 🧲 ЦІЛЬ УГОДИ З МАГНІТУ ЛІКВІДНОСТІ (вимога користувача).
            # Пробуємо РІВНО ОДИН раз на угоду і ДО `plan()`, щоб магніт став
            # `objective_lock` — тоді ВСЕ узгоджено з нього: ціль у колонці, R,
            # автозакриття `take` і Manual TP-2. Якби ми поставили лише рівень
            # TP-2, автопілот закрив би позицію на СВОЇЙ ближчій цілі і TP-2
            # не спрацював би ніколи.
            # ⚠️ Позначку ставимо, лише коли біржа ВІДПОВІЛА: інакше угода,
            # відкрита під час недоступності біржі, назавжди лишилась би без
            # магніту. Повтор дешевий — зріз кешується на `liq_filter_ttl_sec`.
            if (s.get('pilot_tp2_from_magnet') and not pos.get('pilot_magnet_done')
                    and not pos.get('pilot_objective')):
                self._magnet_skip = ''
                _mag = self._magnet_objective(symbol, side, pos.get('entry_price'))
                if _mag:
                    pos['pilot_magnet_done'] = True
                    pos['pilot_objective'] = dict(_mag)
                    try:
                        from detection.activity_log import log_activity as _la
                        _la(symbol, 'event',
                            f"🧲 Ціль угоди — МАГНІТ ліквідності "
                            f"{self._fmt_price(_mag['price'])} "
                            f"({_mag.get('label')}, +{_mag['dist_pct']:.2f}% від "
                            f"входу) · смуга {self._fmt_price(_mag['magnet_lo'])}"
                            f"–{self._fmt_price(_mag['magnet_hi'])} · "
                            f"{str(_mag.get('exchange') or '').upper()} → Manual TP-2"
                            + (f" · ⚠️ {_mag['note']}" if _mag.get('note') else ''),
                            side=side, source='PILOT')
                    except Exception:
                        pass
                elif getattr(self, '_magnet_data_ok', False):
                    # Відповідь БУЛА, але магніт не годиться → більше не питаємо.
                    # Біржа не відповіла → позначку НЕ ставимо, спробуємо ще
                    # (зріз кешується, тож повтор нічого не коштує).
                    pos['pilot_magnet_done'] = True
                    try:
                        from detection.activity_log import log_activity as _la
                        _la(symbol, 'skipped',
                            f"🧲 Магніт ліквідності не став ціллю: "
                            f"{self._magnet_skip} — ціль рахує автопілот",
                            side=side, source='PILOT')
                    except Exception:
                        pass
            # 🔒 Ціль фіксується ОДИН раз на угоду і повертається в план
            # наступного тіку — інакше вона «тікала б» щоразу, коли ціна до неї
            # підходить (рухомі ворота: фіксація не настала б ніколи).
            res = trade_pilot.plan(side, pos.get('entry_price'), current_price,
                                   swing=ctx['swing'], runway=ctx['runway'],
                                   poc=ctx['poc'],
                                   vah=ctx.get('vah'), val=ctx.get('val'),
                                   prev_stop=pos.get('manual_sl'),
                                   objective_lock=pos.get('pilot_objective'),
                                   cfg=cfg)
            # 🎯 АВТОЗАПОВНЕННЯ TP-1 / TP-2 з обʼєктів графіка. Рахуємо ОДИН
            # раз на угоду: рівні мають бути прибиті до плану входу, а не
            # «пливти» за ціною. Не чіпаємо, якщо оператор уже вписав своє.
            if (s.get('pilot_autofill_tp') and not self._pilot_tp_done(pos)
                    and (res.get('targets') or res.get('objective'))):
                try:
                    # 💧 Сходинки драбини питаємо ЛИШЕ коли режим увімкнено
                    # (інакше зайвий похід у сканер на кожній новій угоді).
                    _ladder = (self._liq_ladder_levels(symbol, side)
                               if cfg.get('tp1_from_liquidity') else None)
                    _args = (side, pos.get('entry_price'), current_price,
                             res.get('targets') or [])
                    _kw = dict(objective=res.get('objective'),
                               stop=pos.get('manual_sl'), cfg=cfg)
                    try:
                        _tps = trade_pilot.plan_targets(*_args, ladder=_ladder, **_kw)
                    except TypeError:
                        # ⚠️ ФОЛБЕК НА СТАРІШИЙ `trade_pilot` — той самий прийом,
                        # що з `get_liq_magnet(side=…)` і `_signal_allowed(skip_liq=)`.
                        # Файли розпаковуються/деплояться в РІЗНОМУ порядку, і
                        # новий kwarg `ladder=` у ще не оновленому модулі кидав
                        # TypeError на КОЖНОМУ такті: угода лишалась БЕЗ обох TP,
                        # і ніде про це не було сказано (кейс NEOUSDT 09.09).
                        _tps = trade_pilot.plan_targets(*_args, **_kw)
                    self._pilot_apply_tp(symbol, pos, _tps, is_shadow)
                    pos.pop('pilot_tp_err', None)
                except Exception as e:
                    # ⚠️ ЗБІЙ НЕ МАЄ БУТИ НЕВИДИМИМ. Раніше тут стояв ЛИШЕ
                    # `print` у stdout — на проді його не видно, тож порожні
                    # поля Manual TP читались як «бот просто не працює».
                    # Той самий урок, що «Черга-4 ⚠️ збій після відкриття».
                    # Анти-флуд: незмінна причина пишеться ОДИН раз, а не
                    # щотіку (такт 20с — за годину було б 180 рядків).
                    _err = f'{type(e).__name__}: {e}'
                    print(f"[TM-Pilot] TP autofill error {symbol}: {e}")
                    if pos.get('pilot_tp_err') != _err:
                        pos['pilot_tp_err'] = _err
                        try:
                            from detection.activity_log import log_activity as _la
                            _la(symbol, 'skipped',
                                f'🎯 Автопілот: ⚠️ збій автозаповнення TP — '
                                f'{_err} · рівні НЕ виставлено',
                                side=side, source='PILOT')
                        except Exception:
                            pass
                        if is_shadow:
                            try:
                                self._persist_shadow_positions()
                            except Exception:
                                pass

            _obj = res.get('objective')
            if _obj and not pos.get('pilot_objective'):
                pos['pilot_objective'] = dict(_obj)
                try:
                    from detection.activity_log import log_activity as _la
                    _la(symbol, 'event',
                        f"🎯 Автопілот: ціль угоди — {_obj.get('label')} "
                        f"@ {self._fmt_price(_obj.get('price'))} "
                        f"(+{_obj.get('dist_pct', 0):.2f}% від ціни)",
                        side=side, source='PILOT')
                except Exception:
                    pass
        except Exception as e:
            print(f"[TM-Pilot] plan error {symbol}: {e}")
            return False

        try:
            from detection.activity_log import log_activity
        except Exception:
            def log_activity(*_a, **_k):
                pass

        act = res.get('action')
        _why = ' · '.join(res.get('reasons') or []) or '—'

        # 📊 СТАН ДЛЯ ТАБЛИЦІ. Пишемо на КОЖНОМУ такті (не лише на 'hold'), щоб
        # у колонці «🎯 Автопілот» було видно, що саме відбувається з угодою
        # ПРОТЯГОМ усього її життя, а не лише в момент дії.
        try:
            _prog = trade_pilot.progress(side, pos.get('entry_price'),
                                         current_price, res.get('objective'))
        except Exception:
            _prog = None
        # 📐 R угоди = (вхід→ціль) / (вхід→ПОЧАТКОВИЙ стоп).
        #
        # 🐞 КЕЙС VIRTUALUSDT (05.09) — «168.53R». Число було арифметично
        # ПРАВИЛЬНЕ і при цьому беззмістовне: вхід 0.67160, ціль 0.72890, а
        # стоп після спрацювання TP-1 переїхав у БЕЗЗБИТОК (0.67194, тобто на
        # 0.05% ВИЩЕ входу). Знаменник став 0.00034 → R вибухнув.
        # У таблиці це читається як «геніальний сетап», хоча насправді
        # означає протилежне: ризику вже НЕМАЄ, угода веде хвіст.
        #
        # **R міряємо від ПОЧАТКОВОГО стопа** — це і є канонічне значення R
        # («1R = скільки я ризикнув на вході»). Якір `pilot_r_stop`
        # ставиться ОДИН раз, щойно в угоді зʼявився стоп, і НЕ переписується
        # ні трейлом, ні беззбитком, ні рукою оператора — інакше показник
        # знову «поплив би» разом зі стопом.
        # ⚠️ Стоп ще не стоїть → якоря немає → R немає (не вигадуємо).
        _sl_now = pos.get('manual_sl')
        try:
            _rfree = trade_pilot.is_risk_free(side, pos.get('entry_price'), _sl_now)
        except Exception:
            _rfree = False
        # ⚠️ Якір ставимо ЛИШЕ на стоп, у якому ще Є ризик. Угода, відкрита ДО
        # появи цього якоря, приходить сюди вже з беззбитковим стопом — і
        # записати ЙОГО як «початковий» означало б зберегти той самий
        # роздутий R назавжди. Початковий ризик відновити нізвідки: чесно
        # лишаємось без R (у тултипі сказано чому), а не малюємо 168.53R.
        # На новій угоді стоп при відкритті ризик-фрі бути НЕ може (TM вимагає
        # рівень із правильного боку ціни), тож якір ставиться першим же тіком.
        if not pos.get('pilot_r_stop') and _sl_now and not _rfree:
            pos['pilot_r_stop'] = _sl_now
        try:
            _rr = trade_pilot.risk_reward(pos.get('entry_price'),
                                          pos.get('pilot_r_stop'),
                                          res.get('objective'))
        except Exception:
            _rr = None
        _st = self._pilot_state.get(pkey) or {}
        self._pilot_state[pkey] = {
            'at': now,
            'action': act,
            'is_shadow': bool(is_shadow),
            'r': _rr,
            # Стоп, від якого рахується R (для тултипа — щоб число можна було
            # звірити руками), і чи ризик уже прибрано.
            'r_stop': pos.get('pilot_r_stop'),
            'risk_free': bool(_rfree),
            # ⚠️ ЧОТИРИ ПРИЧИНИ ПОРОЖНІХ ПОЛІВ Manual TP — КОЖНА МУСИТЬ
            # ГОВОРИТИ. Кейс NEOUSDT (09.09): «Де Manual TP-1 / TP-2? Що
            # сталось?» — обидва поля порожні, у 🧾 Лозі жодного слова, у
            # тултипі теж. При цьому РОЗРАХУНОК був правильний (ціль 🧲 $2.0000
            # дала б TP-2 = 2.0000, 1.59R), тобто проблема стояла НЕ в
            # арифметиці, а в тому, що про причину ніде не сказано. Тепер
            # кожен зі станів видно в тултипі колонки «🎯 Автопілот».
            'tp_skip': pos.get('pilot_tp_skip') or '',     # рівня немає де взяти
            'tp_err': pos.get('pilot_tp_err') or '',       # збій розрахунку
            'tp_off': not bool(s.get('pilot_autofill_tp')),  # тумблер вимкнено
            # Рівень ЗНЯВ оператор → автопілот свідомо не відновлює (правило
            # «людина має приоритет»), але тепер це видно, а не «зникло».
            'tp_locked': bool(pos.get('pilot_tp_cleared')
                              and not pos.get('manual_tp')
                              and not pos.get('manual_tp1')),
            'objective': res.get('objective'),
            'next': res.get('next_obstacle'),
            'targets': res.get('targets') or [],
            'progress': _prog,
            'why': _why,
            'swing_tf': ctx.get('swing_tf'),
            'poc_hours': ctx.get('poc_hours'),
            # Скільки разів РЕАЛЬНО підтягнули стоп і коли востаннє.
            # 🐞 Кейс TRXUSDT (03.09): лічильник рахувався ТУТ, за наміром
            # плану (`act == 'trail'`), а сам трейл нижче міг не застосуватись
            # — операторський замок або відмова `update_manual_sl_tp`. На
            # проді це дало «🛡432» (2.4 год × такт 20с) при стопі, який не
            # зрушив ЖОДНОГО разу, і тултип «Стоп підтягнуто 432 раз(и)».
            # Тепер приріст робить САМ трейл — за фактом успіху.
            'trails': int(_st.get('trails') or 0),
            'last_trail_at': _st.get('last_trail_at'),
            'last_stop': _st.get('last_stop'),
            # Чому трейл не застосовано (для чесної іконки в таблиці).
            # Порожньо = або трейлу не було, або він пройшов.
            'trail_block': '',
            # Чому НЕ зафіксували результат на цілі (порожньо = не було приводу).
            'take_block': '',
        }

        # ✋ ОПЕРАТОР ЗНЯВ Manual TP-2 → автопілот на цілі НЕ ЗАКРИВАЄ.
        # TP-2 і Є ціль автопілота (🧲 магніт), тож без цього гейта видалення
        # рівня нічого не змінювало: угода закривалась на тій самій ціні, лише
        # з причиною «🎯 Автопілот (ціль)» замість «Manual TP». Той самий
        # принцип, що вже діє для SL (`_pilot_sl_user_lock`): рішення людини
        # має пріоритет. Стоп автопілот веде далі — захист лишається.
        if act == 'take' and self._tp2_cleared_by_user(pos):
            self._pilot_mark(pkey, take_block='оператор зняв Manual TP-2')
            if not pos.get('_pilot_take_user_lock'):
                pos['_pilot_take_user_lock'] = True
                log_activity(symbol, 'skipped',
                             f'🎯 Автопілот: ціль досягнута, але Manual TP-2 '
                             f'ЗНЯТО ОПЕРАТОРОМ — угоду НЕ фіксуємо, ведемо '
                             f'далі (стоп працює). Впишіть Manual TP-2, щоб '
                             f'повернути автоматичну фіксацію.',
                             side=side, source='PILOT')
            return False

        if act == 'take':
            log_activity(symbol, 'closed',
                         f'🎯 Автопілот: {_why} → фіксуємо результат',
                         side=side, source='PILOT')
            px = current_price or pos.get('entry_price')
            if is_shadow:
                self._close_shadow(symbol, px, reason='pilot_target')
            else:
                self._close_position(symbol, px, reason='pilot_target')
            return True

        if act == 'trail' and res.get('stop'):
            # ✏️ РІВЕНЬ, ВСТАВЛЕНИЙ РУКАМИ, АВТОПІЛОТ НЕ ЧІПАЄ.
            # 🐞 Кейс SOLUSDT (01.09): користувач тричі ставив Manual SL
            # $96.82, і щоразу через ~20с (PILOT_TTL) трейл перезаписував його
            # на $99.9094. Причина: `plan()` отримує ручний рівень просто як
            # `prev_stop`, ратчет бачить структурний стоп «кращим» (для LONG
            # вище = ближче до прибутку) і застосовує його. Виглядало так,
            # ніби ручний SL «не зберігається», хоча він зберігався і його
            # одразу затирали.
            # Для Manual TP таке правило вже діяло — тепер SL поводиться так
            # само. Скинути замок: очистити поле SL, тоді автопілот знову веде
            # стоп сам.
            # ✋ ОПЕРАТОР ЗНЯВ SL РУКАМИ (вимога 12.10: «я не можу видалити
            # Manual SL — має бути ручне керування»). Раніше очищене поле
            # «повертало стоп автопілоту», і трейл ставив рівень назад через
            # ~20с. Тепер порожнє поле — теж РІШЕННЯ людини.
            if self._sl_cleared_by_user(pos):
                self._pilot_mark(pkey, trail_block='оператор зняв SL вручну')
                if not pos.get('_pilot_sl_user_lock'):
                    pos['_pilot_sl_user_lock'] = True
                    log_activity(symbol, 'skipped',
                                 f'🎯 Автопілот: Manual SL ЗНЯТО ОПЕРАТОРОМ — '
                                 f'структурний трейл '
                                 f'{self._fmt_price(res["stop"])} не застосовано. '
                                 f'Впишіть рівень руками, щоб знову мати стоп.',
                                 side=side, source='PILOT')
                return False
            if pos.get('manual_sl_src') == self.SRC_USER:
                # Стан каже ПРАВДУ: план хотів трейл, але його заблоковано.
                # Без цього в таблиці світився 🛡 «стоп підтягнуто» щотакту.
                self._pilot_mark(pkey, trail_block='оператор веде SL сам')
                if not pos.get('_pilot_sl_user_lock'):
                    pos['_pilot_sl_user_lock'] = True
                    log_activity(symbol, 'skipped',
                                 f'🎯 Автопілот: SL веде ОПЕРАТОР '
                                 f'({self._fmt_price(pos.get("manual_sl"))}) — '
                                 f'структурний трейл '
                                 f'{self._fmt_price(res["stop"])} не застосовано. '
                                 f'Очистіть поле SL, щоб повернути автопілоту.',
                                 side=side, source='PILOT')
                return False
            lvl = self._round_sltp_value(res['stop'])
            # 🐞 СПАМ ОДНИМ І ТИМ САМИМ РІВНЕМ (кейс ETHUSDT 09.09) — не зламати!
            #
            # У лозі щотакту (20-35с) стояли ДВА однакові рядки:
            #   «🤖 Бот (Автопілот · структура): Manual SL → $2543.63»
            #   «🎯 Автопілот: SL → $2,543.63 · стоп підтягнуто: структура…»
            # і так годинами, хоча стоп НЕ РУХАВСЯ.
            #
            # Корінь — РАТЧЕТ ПОРІВНЮВАВ СИРЕ ЧИСЛО З ОКРУГЛЕНИМ. `plan()`
            # рахує кандидата з повною точністю (swing×(1+buf) = 2543.62973),
            # а на позиції лежить УЖЕ ОКРУГЛЕНИЙ рівень (2543.63). Для SHORT
            # «краще» = нижче, і 2543.62973 < 2543.63 → `better_stop` каже
            # ТАК → пишемо… те саме 2543.63. Наступний тік — знову те саме.
            # Вічний цикл на дві сотих цента. (Для LONG дзеркально.)
            #
            # ⚠️ Фікс саме ТУТ, а не в `trade_pilot`: округлення — вузол TM
            # (`_sltp_dp` знає точність рівня), чиста функція про нього не
            # знає й знати не мусить. Порівнюємо ТЕ, ЩО РЕАЛЬНО ЗАПИШЕМО, з
            # тим, ЩО ВЖЕ СТОЇТЬ — і це закриває будь-яке інше джерело
            # мікрошуму, а не лише це.
            _cur = self._round_sltp_value(pos.get('manual_sl'))
            if _cur is not None and lvl is not None and _cur == lvl:
                # Нічого не змінюється → це НЕ подія: ні запису, ні рядка в
                # лозі, ні приросту 🛡. Стан у колонці лишається як був.
                return False
            r = self.update_manual_sl_tp(
                symbol, manual_sl=lvl, is_shadow=is_shadow,
                origin=self.SRC_AUTO, origin_label='Автопілот · структура',
                origin_tf=(ctx or {}).get('swing_tf'),
                # ⬇️ ОДИН РЯДОК = ОДНА ПОДІЯ: нижче автопілот пише СВІЙ,
                # змістовніший рядок (із причиною і ціллю). Дублювати той
                # самий факт двома записами — той самий флуд, лише вдвічі.
                quiet=True) or {}
            if r.get('ok'):
                # ⬆️ Лічильник росте САМЕ ТУТ — стоп реально переїхав.
                _prev = (self._pilot_state.get(pkey) or {})
                self._pilot_mark(pkey,
                                 trails=int(_prev.get('trails') or 0) + 1,
                                 last_trail_at=now, last_stop=lvl)
                # `extra` дублює поля, які раніше нікуди не дівались із рядка
                # TM — інакше після `quiet=True` CSV-експорт втратив би їх.
                log_activity(symbol, 'sltp',
                             f'🎯 Автопілот: SL → {self._fmt_price(lvl)} · {_why}',
                             side=side, source='PILOT',
                             extra={'manual_sl': lvl,
                                    'origin': self.SRC_AUTO,
                                    'is_shadow': bool(is_shadow)})
            else:
                self._pilot_mark(
                    pkey, trail_block=f'не прийнято: {r.get("reason", "—")}')
                log_activity(symbol, 'skipped',
                             f'🎯 Автопілот: SL {self._fmt_price(lvl)} не прийнято '
                             f'({r.get("reason", "—")}) · {_why}',
                             side=side, source='PILOT')
            return False

        # 'hold' — рішення ТРИМАТИ. У 🧾 Лог не пишемо (це стан, а не подія):
        # він уже відображений у колонці «🎯 Автопілот» таблиці угод.
        return False

    @staticmethod
    def _sl_cleared_by_user(pos: Dict) -> bool:
        """✋ ОПЕРАТОР ЗНЯВ Manual SL — ЄДИНЕ ДЖЕРЕЛО правила (вимога 12.10).

        Порожнє поле SL, яке очистила ЛЮДИНА, ніхто з бота не заповнює:
        ні гарантія «🛡 Стоп ЗАВЖДИ» (`_auto_ob_manual_sl`), ні трейл
        автопілота, ні беззбиток, ні Черга-4/Q3-VOB/POC (усі ботові рівні
        ідуть через `update_manual_sl_tp(origin='auto')`, і там стоїть цей
        гейт). Замок знімається, щойно оператор ВПИШЕ рівень знову."""
        return bool(pos and pos.get('sl_cleared_by_user')
                    and not pos.get('manual_sl'))

    @staticmethod
    def _tp2_cleared_by_user(pos: Dict) -> bool:
        """✋ ОПЕРАТОР ЗНЯВ ПОВНИЙ ВИХІД (Manual TP-2) — ЄДИНЕ ДЖЕРЕЛО правила.

        Скарга дослівно: «Чому, коли я вручну видаляю Manual TP-1 Manual TP-2,
        вони все одно спрацьовують?» Поле справді очищалось правильно, але
        угода закривалась на ТОМУ САМОМУ рівні ДВОМА іншими шляхами:
          • 🎯 стратегічний TP (`use_tp` + `tp_pct`) — `tp_price`, порахований
            при відкритті; у REAL-книзі він ще й стоїть НА БІРЖІ;
          • 🎯 автопілот — TP-2 і Є його ЦІЛЛЮ (🧲 магніт), тож `act='take'`
            фіксував результат на тій самій ціні, лише з іншою причиною.
        Тобто «видалив рівень» нічого не означало, і це читалось як брехня
        інтерфейсу: поле порожнє, а вихід працює.

        ПРАВИЛО: знятий TP-2 = знятої АВТОМАТИЧНОЇ ФІКСАЦІЇ ПРИБУТКУ по цій
        угоді. Виходи, що ЗАХИЩАЮТЬ (SL, беззбиток, правила виходу за
        вердиктом, Opposite OB, час) НЕ чіпаються — ризик не знімаємо ніколи.

        ⚠️ Міряємо САМЕ TP-2 (`manual_tp`), а не «обидва поля порожні»: TP-1 —
        ЧАСТКОВА фіксація, і зняти її, лишивши повний вихід, — нормальний
        сценарій. Знято TP-2, а TP-1 лишився → повного авто-виходу немає,
        частковий працює.
        ⚠️ Замок НЕ вічний: вписали будь-який Manual TP-2 → правило знімається
        само (умова перестає виконуватись), нічого «розблоковувати» не треба.
        ⚠️ `pilot_tp_cleared` ставиться ЛИШЕ на `origin='user'` — рівень, який
        не виставив автопілот (порожнє поле з самого початку), сюди не
        потрапляє: це не рішення оператора, а ще не порахований рівень.
        """
        return bool(pos.get('pilot_tp_cleared') and not pos.get('manual_tp'))

    @staticmethod
    def _manual_locked(pos) -> bool:
        """📌 Manual на угоді = ЖОДЕН автоматичний важіль її не чіпає (24.09).

        ЄДИНЕ правило для всіх вузлів: правила виходу за вердиктом (🧮 VSV LiQ,
        Forecast, Decision), 🎯 автопілот, авто-SL, Opposite OB, автоматичні
        закриття Fuel Filter і БУДЬ-ЯКА зміна рівнів ботом. Лишаються ЛИШЕ дії
        людини: ручні Manual SL / TP-1 / TP-2, озброєний вручну 🟰 беззбиток і
        кнопка «Закрити».
        """
        try:
            return bool(pos and pos.get('manual_mode'))
        except Exception:
            return False

    @staticmethod
    def _ai_owned(pos) -> bool:
        """🤖 Угода ШІ (22.11): відкрита сигналом ШІ → її супроводжує ЛИШЕ ШІ
        (решта автоматики бота її не чіпає). 📌 Manual — сильніший (людина)."""
        try:
            if not pos or pos.get('manual_mode'):
                return False
            if pos.get('ai_owned') or pos.get('ai_escort'):
                return True          # 🤖 21.12: «бот контролює» = супровід ШІ
            ob = str(pos.get('opened_by') or '').strip().lower()
            return ob.split('→')[0].strip() == 'ai'
        except Exception:
            return False

    @staticmethod
    def _qm_owned(pos) -> bool:
        """🔱 Угода QM режиму «retest» (13.12): до TP-1 її НЕ супроводжує ні ШІ, ні
        решта автоматики бота — лише Manual SL / TP-1 / TP-2; після TP-1 — трейл ШІ.
        Ознака — контекст патерну на позиції (`pos['qm']['mode'] == 'retest'`),
        тож старі угоди QM поводяться як раніше. 📌 Manual — сильніший."""
        try:
            if not pos or pos.get('manual_mode'):
                return False
            q = pos.get('qm')
            return isinstance(q, dict) and q.get('mode') == 'retest'
        except Exception:
            return False

    def set_qm_context(self, symbol: str, is_shadow: bool, ctx: Dict) -> bool:
        """🔱 13.12: усе про патерн QM → на позицію (хронологія угоди, карта графіка)."""
        sym = (symbol or '').upper()
        with self._lock:
            pos = (self._shadow_positions if is_shadow else self._positions).get(sym)
            if not pos or not isinstance(ctx, dict):
                return False
            pos['qm'] = dict(ctx)
        self._persist_book(is_shadow)
        return True

    @staticmethod
    def qm_trail_risk(pos) -> Optional[float]:
        """Одиниця трейлу QM після TP-1 (ЧИСТА): відстань вхід → TP-1 у % (пройдений
        рух). Варіант трейлу «1/0.5» озброюється рівно на TP-1 і тримає стоп на
        ½ цієї відстані від піку, не гірший за беззбиток із комісіями."""
        try:
            en = float(pos.get('entry_price') or 0)
            t1 = pos.get('manual_tp1') or (pos.get('qm') or {}).get('tp1')
            t1 = float(t1)
        except (TypeError, ValueError):
            return None
        if en <= 0 or t1 <= 0:
            return None
        return round(max(0.21, abs(t1 / en - 1) * 100.0), 4)

    def _qm_trail_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool, lo=None, hi=None) -> bool:
        """🔱 Після TP-1 угода QM переходить під трейл ШІ (одиниця = рух до TP-1)."""
        if not pos.get('tp1_done'):
            return False
        ap = pos.get('ai_plan') if isinstance(pos.get('ai_plan'), dict) else {}
        if ap.get('src') != 'qm_tp1':
            rk = self.qm_trail_risk(pos)
            if rk is None:
                return False
            pos['ai_plan'] = {'risk_pct': rk, 'src': 'qm_tp1'}
            pos.pop('ai_trail', None)
            pos['qm_trail_at'] = time.time()
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'sltp', f"🔱 QM: TP-1 відпрацьовано → супровід ШІ, трейлінг-стоп "
                             f"(одиниця {rk:.2f}% = рух до TP-1)", side=pos.get('side'), source='QM')
            except Exception:
                pass
            self._persist_book(is_shadow)
        return self._ai_trail_tick(symbol, pos, current_price, is_shadow, lo, hi, force=True)

    def _auto_locked(self, pos) -> bool:
        """Чужа автоматика (Opposite OB, 🧱-автомат, закриття Fuel Filter) угоду
        не чіпає: 📌 Manual АБО 🤖 угода ШІ АБО 🔱 угода QM (retest)."""
        return (self._manual_locked(pos) or self._ai_owned(pos) or self._qm_owned(pos)
                or self._sbk_owned(pos) or TradeManager._xex_owned(self, pos))

    @staticmethod
    def _sbk_owned(pos) -> bool:
        """🌀 Угода сценарію «пробій із накопичення» (29.12): веде ЛИШЕ свій супровід —
        Manual SL сигналу, 🔒 фіксація прибутку, вихід через `hold_h` год. 📌 сильніший."""
        try:
            return bool(pos) and not pos.get('manual_mode') and isinstance(pos.get('sbk'), dict)
        except Exception:
            return False

    @staticmethod
    def _sbk_lock(pos) -> bool:
        """🌀 29.12: 🔒 фіксація для «пробою з накопичення» — лише якщо увімкнена при вході
        (за історією бірж вона з'їдала перевагу: +1.29 % → +0.13 %). Старі угоди без поля — як було."""
        try:
            return bool((pos.get('sbk') or {}).get('lock', True))
        except Exception:
            return True

    def _sbk_time_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool) -> bool:
        """🌀 Вихід за часом угоди «пробій із накопичення» (як у перевірці: 24 год)."""
        try:
            hold = float((pos.get('sbk') or {}).get('hold_h') or 24) * 3600.0
            if time.time() - float(pos.get('opened_at') or 0) < hold:
                return False
        except (TypeError, ValueError):
            return False
        why = f"🌀 Пробій із накопичення: минуло {hold / 3600:g} год — вихід за часом"
        return self._signal_exit_close(symbol, pos, current_price, is_shadow, ('time_stop', why))

    def is_auto_locked(self, symbol: str, is_shadow: bool = False) -> bool:
        sym = (symbol or '').upper()
        with self._lock:
            store = self._shadow_positions if is_shadow else self._positions
            return self._auto_locked(store.get(sym))

    def ai_open_positions(self) -> List:
        """[(символ, is_shadow)] відкритих угод ШІ (обидві книги)."""
        with self._lock:
            out = [(S, False) for S, p in self._positions.items() if self._ai_owned(p)]
            out += [(S, True) for S, p in self._shadow_positions.items() if self._ai_owned(p)]
        return out

    @staticmethod
    def ai_stop_level(side: str, price: float, plan: Optional[Dict],
                      fallback_pct: float = 2.0):
        """Стоп угоди ШІ: стоп ПЛАНУ, якщо він з правильного боку від ціни;
        інакше % від ціни. → (рівень, підпис). ЧИСТА."""
        sd = str(side).upper()
        try:
            px = float(price)
        except (TypeError, ValueError):
            return None, ''
        try:
            st = float((plan or {}).get('stop'))
        except (TypeError, ValueError):
            st = None
        if st and ((sd == 'LONG' and st < px) or (sd == 'SHORT' and st > px)):
            lbl = str((plan or {}).get('stop_label') or '').strip()
            return st, 'ШІ · ' + (lbl or 'стоп плану')
        f = max(0.2, float(fallback_pct or 2.0)) / 100.0
        return (px * (1 - f) if sd == 'LONG' else px * (1 + f)), f'ШІ · {fallback_pct}% від входу'

    def ai_open(self, symbol: str, side: str, plan: Optional[Dict] = None,
                book: str = 'auto', sl_fallback_pct=2.0, feat: Optional[Dict] = None,
                scenario: Optional[str] = None, scenario_name: Optional[str] = None,
                context: Optional[Dict] = None, entry: Optional[Dict] = None,
                place_sl: bool = True, risk: Optional[Dict] = None) -> Dict:
        """🤖 ВІДКРИТТЯ УГОДИ ШІ (22.11) — власний шлях ШІ: ворота бота, кнопки
        напрямку й черги FF НЕ діють (`by_hand`-шлях `manual_open`), книга — з
        налаштувань ШІ ('auto' = правило TRD · TM · Test Mode). Стоп плану одразу
        стає Manual SL (🤖 бот · «ШІ · стоп плану»); угоду далі веде лише ШІ."""
        sym = (symbol or '').upper().strip()
        sd = (side or '').upper().strip()
        if sd not in ('LONG', 'SHORT') or not sym:
            return {'ok': False, 'reason': 'невірні параметри'}
        px = self._get_current_price(sym)
        if not px:
            return {'ok': False, 'reason': f'{sym}: немає ціни'}
        strict = (plan or {}).get('stop_src') == 'ob15'
        if strict:
            # 🛑 23.12: SL — ЛИШЕ останній OB 15m; ціна вже за рівнем → не відкриваємо
            try:
                st = float((plan or {}).get('stop'))
            except (TypeError, ValueError):
                st = 0.0
            if not st or not ((sd == 'LONG' and st < px) or (sd == 'SHORT' and st > px)):
                return {'ok': False, 'reason': f'{sym}: ціна вже за рівнем OB 15m — угоду не відкриваємо'}
            stop, slbl = st, 'ШІ · ' + str((plan or {}).get('stop_label') or 'OB 15m + буфер')
        else:
            stop, slbl = self.ai_stop_level(sd, px, plan, sl_fallback_pct)
        if not place_sl and not strict:          # 🛑 «SL з» ШІ вимкнено (23.11): Manual SL не ставимо
            stop, slbl = None, ''
        forced = book if book in ('real', 'paper') else None
        # ⚖ 28.12: розмір від ризику + плече, безпечне щодо ліквідації (обидві книги)
        rk_cm = None
        if risk and stop:
            d_pct = abs(px - float(stop)) / px * 100.0
            want = max(int(float(self._settings.get('leverage', 10) or 10)),
                       int(float(self._settings.get('paper_leverage', 10) or 10)))
            lev_cap = safe_leverage(d_pct, want, float(risk.get('liq_share') or LIQ_SHARE))
            if lev_cap is None:
                return {'ok': False, 'reason': f'{sym}: стоп −{d_pct:.2f}% зайшов би за ціну '
                                               f'ліквідації навіть при 1× — угоду не відкриваємо'}
            rk_cm = risk_override(risk_scale(d_pct, float(risk.get('ref_pct') or 2.0)),
                                  float(stop), lev_cap)
        if rk_cm:
            with rk_cm:
                res = self.manual_open(sym, sd, bypass_gates=True, opened_by='ai',
                                       manual_sl=stop, by_hand=True, book=forced)
        else:
            res = self.manual_open(sym, sd, bypass_gates=True, opened_by='ai',
                                   manual_sl=stop, by_hand=True, book=forced)
        if not (res or {}).get('ok') or res.get('queued'):
            return res or {'ok': False, 'reason': 'невідома відмова'}
        is_shadow = res.get('mode') == 'test'
        with self._lock:
            store = self._shadow_positions if is_shadow else self._positions
            pos = store.get(sym)
            if pos:
                pos['ai_owned'] = True
                if isinstance(plan, dict) and plan.get('stop') and plan.get('target'):
                    pos['ai_plan'] = dict(plan)
                if feat:
                    pos['ai_feat'] = dict(feat)
                pos['ai_scenario'] = scenario
                pos['ai_scenario_name'] = scenario_name
                if context:
                    pos['professional_entry'] = context
                if not place_sl:
                    pos['ai_sl_off'] = True
                ds = (entry or {}).get('discharge') or {}
                if scenario == 'E2' and ds.get('edge'):
                    # 🪤 межа пробою коробки — за нею вихід «хибний старт»
                    pos['ai_discharge'] = {'edge': ds.get('edge'), 't': ds.get('t'),
                                           'state': ds.get('state')}
                if entry:
                    pos['ai_entry'] = entry      # 📸 момент входу → у базу еталонів
                    if entry.get('src') in ('wl', 'scan'):
                        pos['ai_src'] = entry.get('src')   # 🌀/🔭 з якої Пружини (28.12)
                    try:
                        pos['ai_conf'] = int((entry.get('brain') or {}).get('confidence'))
                    except (TypeError, ValueError):
                        pass
                if pos.get('manual_sl'):
                    pos['manual_sl_src'] = self.SRC_AUTO
                    pos['manual_sl_by'] = slbl
                    if strict:
                        pos['ai_sl_ob15'] = float(stop)
                    # 🏷 09.12: TF джерела стопу (VOB 15m → 15M, OB 1H → 1H, % → %)
                    pos['manual_sl_tf'] = sl_tf_tag(slbl)
        try:
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()
        except Exception:
            pass
        return res

    AI_SL_GUARD_GAP = 300.0

    @staticmethod
    def ai_sl_ob15_ok(pos: Dict) -> bool:
        """🛑 23.12: чи стоп угоди ШІ — саме з OB 15m (або вже зсунутий у беззбиток /
        поставлений людиною). ЧИСТА."""
        if not pos.get('manual_sl'):
            return False
        if pos.get('sl_breakeven') or pos.get('manual_sl_src') == TradeManager.SRC_USER:
            return True
        by = str(pos.get('manual_sl_by') or '')
        return 'OB 15m' in by or 'під виносом' in by       # 🪤 30.12: E4 — стоп під виносом

    def _ai_sl_ob15_guard(self, symbol, pos, current_price, is_shadow, ai_signals) -> None:
        """🛑 23.12 (вимога): «щоб в угоді SL був саме визначений із останнього OB
        15m, і ніяким іншим варіантом». Немає стопу або стоп бота з іншого джерела →
        ставимо рівень останнього OB 15m у бік угоди (від поточної ціни — інакше
        він не захищає). OB 15m немає → НІЧОГО не вигадуємо (рядок у лозі раз на
        причину), повтор раз на 5 хв. Людський рівень і беззбиток не чіпаємо."""
        if self.ai_sl_ob15_ok(pos):
            return
        k = self._exit_key(symbol, is_shadow)
        g = getattr(self, '_ai_sl_guard_at', None)
        if g is None:
            g = self._ai_sl_guard_at = {}
        now = time.time()
        if now - float(g.get(k) or 0) < self.AI_SL_GUARD_GAP:
            return
        g[k] = now
        side = str(pos.get('side') or '').upper()
        try:
            px = float(current_price or 0)
        except (TypeError, ValueError):
            return
        if side not in ('LONG', 'SHORT') or px <= 0:
            return
        lvl = None
        try:
            eng = ai_signals.get_ai_engine()
            if eng is not None and hasattr(eng, '_ai_ob_stop'):
                lvl, _ = eng._ai_ob_stop(symbol, side, px, tfs=('15m',))
        except Exception:
            lvl = None
        old, old_by = pos.get('manual_sl'), pos.get('manual_sl_by')
        if not lvl:
            why = 'немає OB 15m у бік угоди'
            if pos.get('ai_sl_ob15_miss') != why:
                pos['ai_sl_ob15_miss'] = why
                try:
                    from detection.activity_log import log_activity
                    log_activity(symbol, 'ai_exit_note', f"🛑 ШІ: SL за OB 15m не поставлено — {why}"
                                 + (f" (стоїть {pos.get('manual_sl_by')})" if old else '') + ' · повтор раз на 5 хв',
                                 side=side, source='AI')
                except Exception:
                    pass
            return
        r = self.update_manual_sl_tp(symbol, manual_sl=float(lvl), is_shadow=is_shadow, origin='auto',
                                     origin_label='ШІ · OB 15m + буфер')
        if (r or {}).get('ok'):
            pos.pop('ai_sl_off', None)
            pos.pop('ai_sl_ob15_miss', None)
            pos['ai_sl_ob15'] = float(lvl)
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'ai_exit_note',
                             f"🛑 ШІ: SL → останній OB 15m {float(lvl):.6g}"
                             + (f" (замість «{old_by or 'іншого джерела'}» {old})" if old else ' (угода була без SL)'),
                             side=side, source='AI')
            except Exception:
                pass

    def _ai_sl_guard(self, symbol: str, pos: Dict, current_price, is_shadow: bool) -> None:
        """🛑 21.12: «у мінусі — лише SL» → угода ШІ МУСИТЬ мати Manual SL. Немає
        (стара угода, SL ШІ вимикали) → ставимо: OB 15m → 5m (той самий
        `_ai_ob_stop`, що при сигналі), далі стоп плану, далі % від входу. Рівень,
        знятий людиною, не повертаємо. Спроба — не частіше раз на 5 хв."""
        if self._sl_cleared_by_user(pos):
            return
        try:
            from detection import ai_signals
            ai_s = ai_signals.ai_settings_now() or {}
        except Exception:
            return
        if ai_s.get('sl_ob15_only', True):
            return self._ai_sl_ob15_guard(symbol, pos, current_price, is_shadow, ai_signals)
        if pos.get('manual_sl'):
            return
        if not ai_s.get('loss_sl_only', False):
            return
        k = self._exit_key(symbol, is_shadow)
        g = getattr(self, '_ai_sl_guard_at', None)
        if g is None:
            g = self._ai_sl_guard_at = {}
        now = time.time()
        if now - float(g.get(k) or 0) < self.AI_SL_GUARD_GAP:
            return
        g[k] = now
        side = str(pos.get('side') or '').upper()
        try:
            entry = float(pos.get('entry_price') or 0)
            px = float(current_price or 0)
        except (TypeError, ValueError):
            return
        if side not in ('LONG', 'SHORT') or entry <= 0 or px <= 0:
            return
        sg = 1 if side == 'LONG' else -1
        lvl, lbl = None, ''
        try:
            eng = ai_signals.get_ai_engine()
            if eng is not None and hasattr(eng, '_ai_ob_stop'):
                lvl, lbl = eng._ai_ob_stop(symbol, side, entry)
                lbl = (lbl or 'OB') + ' + буфер'
        except Exception:
            lvl = None
        plan = pos.get('ai_plan') or {}
        if not lvl and plan.get('stop') and not plan.get('stop_off'):
            lvl, lbl = plan.get('stop'), plan.get('stop_label') or 'стоп плану'
        try:
            lvl = float(lvl) if lvl else None
        except (TypeError, ValueError):
            lvl = None
        if lvl and sg * (px - lvl) <= 0:
            lvl = None                         # ціна вже за рівнем — він не захищає
        if lvl:
            dist = abs(entry - lvl) / entry * 100.0
            lo = float(ai_s.get('sl_min_pct') or 0)
            hi = 0.0 if ai_s.get('risk_sizing') else float(ai_s.get('sl_max_pct') or 0)
            if (lo > 0 and dist < lo) or (hi > 0 and dist > hi):
                dist = min(max(dist, lo or dist), hi or dist)
                lvl = entry * (1 - sg * dist / 100.0)
                if sg * (px - lvl) <= 0:
                    lvl = None
        if not lvl:
            f = max(0.2, float(ai_s.get('sl_fallback_pct') or 2.0))
            base = entry if sg * (px - entry * (1 - sg * f / 100.0)) > 0 else px
            lvl, lbl = base * (1 - sg * f / 100.0), f'{f}% від ' + ('входу' if base == entry else 'ціни')
        r = self.update_manual_sl_tp(symbol, manual_sl=lvl, is_shadow=is_shadow, origin='auto',
                                     origin_label='ШІ · ' + lbl)
        if (r or {}).get('ok'):
            pos.pop('ai_sl_off', None)
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'ai_exit_note', f"🛑 ШІ: угода без SL — поставлено {lbl} → {lvl:.6g} "
                             f"(у мінусі угоду закриває лише SL)", side=side, source='AI')
            except Exception:
                pass

    def _ai_exit_tick(self, symbol: str, pos: Dict, current_price, is_shadow: bool) -> bool:
        """🤖 Супровід УГОДИ ШІ самим ШІ. True → закрито."""
        try:
            self._ai_sl_guard(symbol, pos, current_price, is_shadow)
        except Exception as e:
            print(f"[TM] ai-sl-guard {symbol}: {e}")
        try:
            hit = self._ai_exit_reason(symbol, pos, current_price, is_shadow)
        except Exception as e:
            print(f"[TM] ai-exit check error {symbol}: {e}")
            hit = None
        if not hit:
            return False
        return self._signal_exit_close(symbol, pos, current_price, is_shadow, hit)

    def is_manual_locked(self, symbol: str, is_shadow: bool = False) -> bool:
        """Публічний читач для інших модулів (Fuel Filter) — щоб не лізти в
        чужі `_positions`."""
        store = self._shadow_positions if is_shadow else self._positions
        with self._lock:
            return self._manual_locked(store.get(symbol))

    @staticmethod
    def _pilot_auto_off(s: Dict) -> bool:
        """Чи вимкнено АВТОМАТИКУ 🎯 Автопілота правилом 🧮 «VSV LiQ ⚖».

        ЄДИНЕ джерело умови — щоб «вимкнено» означало те саме і в логіці, і в
        інтерфейсі (сторінка гасить ті самі контроли тим самим правилом).
        ⚠️ Це НЕ вимикає сам тумблер `pilot_enabled` у налаштуваннях: вимкнувши
        🧮-правило, користувач отримує автопілот назад рівно таким, яким його
        налаштував. Мовчки переписувати чужий тумблер у БД не можна.
        """
        return bool(s.get('use_mm_flat_exit'))

    def _pilot_after_manual(self, symbol: str, pos: Dict, is_shadow: bool,
                            sl_op, tp_op, tp1_op) -> None:
        """🔄 Ручна зміна Manual SL / TP-1 / TP-2 → автопілот рахує ЗАНОВО.

        **Вимога (30.09), дослівно:** «Після внесення ручних змін (Manual SL,
        TP-1, TP-2) перераховуй і перемальовуй Автопілот і всі дані.»

        1. **Ціль колонки = ваш рівень.** Звичайний режим → Manual TP-2, режим
           🧮 «VSV LiQ ⚖ → вихід» → Manual TP-1 (там автопілот веде саме TP-1).
           Рівень вписано → `pilot_objective` = цей рівень (`kind='manual'`),
           тож прогрес, залишок і R рахуються від нього. Рівень знято → ручна
           ціль прибирається, і автопілот обирає ціль знову сам (🧲 магніт
           перепитується; `pilot_tp_cleared` і далі не дає вписати рівень).
        2. **Тротл знято** (`_pilot_at`) → повний перерахунок на найближчому
           такті монітора (≤ `monitor_interval_secs`), а не через 20с.
        3. **Знімок колонки оновлюється ОДРАЗУ** (`_pilot_redraw`) — сторінка
           перемальовується з новими числами вже на відповіді збереження.
        ⚠️ Якір ПЛАНОВОГО R (`pilot_r_stop`) НЕ переписуємо: R міряється від
        початкового стопа (кейс VIRTUALUSDT) — ручний SL це правило не скасовує.
        ⚠️ Викликається під `self._lock` з `update_manual_sl_tp` — тут лише
        мутації `pos` і памʼяті, жодного I/O.
        """
        side = pos.get('side')
        magnet_mode = False
        try:
            magnet_mode = bool(self._pilot_auto_off(getattr(self, '_settings', {}) or {}))
        except Exception:
            pass
        key_field, op = (('manual_tp1', tp1_op) if magnet_mode
                         else ('manual_tp', tp_op))
        label = 'Manual TP-1 (вручну)' if magnet_mode else 'Manual TP-2 (вручну)'
        if op[0] == 'set' and pos.get(key_field):
            obj = manual_objective(side, pos.get('entry_price'),
                                   pos.get(key_field), label)
            if obj:
                pos['pilot_objective'] = obj
        elif op[0] == 'clear':
            _o = pos.get('pilot_objective') or {}
            if _o.get('kind') == 'manual':
                pos.pop('pilot_objective', None)
                pos.pop('pilot_magnet_done', None)
        pkey = self._pilot_key(symbol, is_shadow)
        _at = getattr(self, '_pilot_at', None)
        if isinstance(_at, dict):
            _at.pop(pkey, None)
        try:
            self._pilot_redraw(pkey, pos)
        except Exception as e:
            print(f"[TM-Pilot] redraw error {symbol}: {e}")

    def _pilot_redraw(self, pkey: str, pos: Dict) -> None:
        """Оновити знімок колонки «🎯 Автопілот» з поточних полів позиції.

        Лише ПОКАЗ (ціль, прогрес, R, рівні): рішення автопілота ухвалює
        повний такт, який іде слідом. Ціна — остання відома (кеш сканера), без
        запиту до біржі.
        """
        _st = getattr(self, '_pilot_state', None)
        if not isinstance(_st, dict):
            return
        snap = dict(_st.get(pkey) or {})
        if not snap:
            return
        from detection import trade_pilot
        side = pos.get('side')
        entry = pos.get('entry_price')
        obj = pos.get('pilot_objective') or None
        snap['objective'] = obj
        # Лише кеш сканера — без запиту до біржі (ми під `self._lock`).
        price = None
        try:
            _sc = getattr(self, 'scanner', None)
            if _sc:
                price = _sc._get_live_price(pkey.split('|')[0])
        except Exception:
            price = None
        if obj and price:
            try:
                snap['progress'] = trade_pilot.progress(side, entry, price, obj)
            except Exception:
                pass
        elif not obj:
            snap['progress'] = None
        try:
            snap['risk_free'] = bool(trade_pilot.is_risk_free(
                side, entry, pos.get('manual_sl')))
        except Exception:
            pass
        snap['r_stop'] = pos.get('pilot_r_stop')
        try:
            snap['r'] = (trade_pilot.risk_reward(entry, pos.get('pilot_r_stop'), obj)
                         if obj else None)
        except Exception:
            pass
        snap['tp1'] = pos.get('manual_tp1')
        snap['manual'] = True
        snap['at'] = time.time()
        self._pilot_state[pkey] = snap

    def _pilot_magnet_tp1(self, symbol: str, pos: Dict, current_price: float,
                          is_shadow: bool) -> None:
        """🧲 РЕДУКОВАНИЙ такт при увімкненому 🧮 «VSV LiQ ⚖ → вихід».

        **Вимога користувача (17.09), дослівно:** «при виборі 🧮 VSV LiQ ⚖ →
        вихід із 🎯 Автопілота беремо "🧲 найбільший магніт" і ставимо в
        Manual TP-1. І таким чином щоб не було пустим поле 🎯 Автопілот у
        таблицях відкритих угод — підраховуй дані для Manual TP-1.»

        Тобто правило гасить РІШЕННЯ автопілота (вибір цілі, трейл стопа,
        `take`, автозаповнення TP-2, план поділу), але ОДНУ його здатність
        лишає: знайти найбільший магніт ліквідності ПОПЕРЕДУ входу і віддати
        цей рівень оператору як ЧАСТКОВУ фіксацію.

        ⚠️ **МАГНІТ ЙДЕ САМЕ В TP-1, а не в TP-2** — так просив користувач.
        Наслідок, про який треба знати: TP-1 закриває лише
        `pilot_tp1_close_pct`% позиції (деф. 50), решту веде 🧮 правило і стоп.
        ⚠️ **ЦЕ ТОЙ САМИЙ МАГНІТ**, що живить TP-2 у звичайному режимі
        (`_magnet_objective` → `get_liq_magnet` за напрямком, ближня межа
        смуги): другого розрахунку не заводимо, інакше два місця показували б
        різні рівні (урок PD-зони).
        ⚠️ **Питаємо РІВНО ОДИН раз на угоду** (`pilot_magnet_done`), і лише
        коли біржа ВІДПОВІЛА; мовчання біржі позначку не ставить — повтор
        безкоштовний, зріз кешується.
        ⚠️ **Рівень пише ТОЙ САМИЙ `_pilot_apply_tp`**, що й повний шлях: там
        уже живуть правила «оператора не чіпаємо», позначка 🤖 бота і рядок у
        🧾 Лозі. Своєї копії запису TP-1 не робимо.
        ⚠️ Колонка «🎯 Автопілот» заповнюється ЗАВЖДИ — ціль, смужка прогресу
        від входу і плановий R (від ТОГО САМОГО якоря `pilot_r_stop`). Немає
        магніту → у тултипі стоїть ПРИЧИНА, а не порожнеча.
        """
        s = self._settings
        side = pos.get('side')
        now = time.time()
        pkey = self._pilot_key(symbol, is_shadow)
        # Той самий тротл, що в повному такті: монітор тікає раз на 4с, а
        # писати знімок щоразу означало б смикати таблицю на кожному поллі.
        if now - float(self._pilot_at.get(pkey) or 0) < self.PILOT_TTL:
            return
        self._pilot_at[pkey] = now
        _prev = self._pilot_state.get(pkey) or {}
        snap = {
            'at': now, 'is_shadow': bool(is_shadow), 'action': 'hold',
            'auto_off': '🧮 VSV LiQ ⚖ → вихід',
            'objective': None, 'progress': None, 'next': None, 'targets': [],
            'r': None, 'r_stop': None, 'risk_free': False,
            'tp_off': not bool(s.get('pilot_autofill_tp')),
            'tp_skip': '', 'tp_err': '', 'tp_locked': False,
            'trails': int(_prev.get('trails') or 0),
            'last_trail_at': _prev.get('last_trail_at'),
            'last_stop': _prev.get('last_stop'),
            'trail_block': '', 'take_block': '', 'why': '',
        }
        if side not in ('LONG', 'SHORT'):
            snap['why'] = 'напрямок угоди невідомий'
            self._pilot_state[pkey] = snap
            return
        try:
            from detection import trade_pilot
        except Exception as e:
            snap['why'] = f'модуль автопілота недоступний: {e}'
            self._pilot_state[pkey] = snap
            return

        entry = pos.get('entry_price')
        obj = pos.get('pilot_objective') or None
        if not obj and not pos.get('pilot_magnet_done'):
            if not s.get('pilot_tp2_from_magnet', True):
                # Тумблер джерела вимкнено → біржу НЕ питаємо взагалі
                # (те саме правило, що в повному шляху: зайвого запиту немає).
                pos['pilot_magnet_note'] = ('🧲 джерело вимкнено тумблером '
                                            '«TP-2 з магніту»')
                pos['pilot_magnet_done'] = True
            else:
                try:
                    _mag = self._magnet_objective(symbol, side, entry)
                except Exception as e:
                    _mag = None
                    snap['tp_err'] = f'{type(e).__name__}: {e}'
                if _mag:
                    pos['pilot_magnet_done'] = True
                    pos['pilot_objective'] = dict(_mag)
                    pos.pop('pilot_magnet_note', None)
                    obj = pos['pilot_objective']
                elif snap['tp_err']:
                    pass                      # збій — позначку не ставимо
                elif getattr(self, '_magnet_data_ok', False):
                    # Відповідь БУЛА, магніт не годиться → більше не питаємо.
                    pos['pilot_magnet_done'] = True
                    pos['pilot_magnet_note'] = (getattr(self, '_magnet_skip', '')
                                                or 'магніт не підійшов як рівень')
                else:
                    pos['pilot_magnet_note'] = 'біржа не відповіла — спробуємо ще'

        if not obj:
            snap['tp_skip'] = (snap['tp_err'] and ''
                               or pos.get('pilot_magnet_note')
                               or 'магніт ще не порахований')
            snap['why'] = '🧲 магніту немає — Manual TP-1 не виставлено'
            self._pilot_state[pkey] = snap
            return

        snap['objective'] = obj
        try:
            snap['progress'] = trade_pilot.progress(side, entry, current_price, obj)
        except Exception:
            pass
        # 📐 R — ПЛАНОВИЙ, від ПОЧАТКОВОГО стопа. Якір той самий, що в повному
        # такті, і ставиться ОДИН раз — інакше трейл/беззбиток його роздували б
        # (кейс VIRTUALUSDT «168.53R»).
        _sl = pos.get('manual_sl')
        try:
            _rfree = trade_pilot.is_risk_free(side, entry, _sl)
        except Exception:
            _rfree = False
        if not pos.get('pilot_r_stop') and _sl and not _rfree:
            pos['pilot_r_stop'] = _sl
        snap['risk_free'] = bool(_rfree)
        snap['r_stop'] = pos.get('pilot_r_stop')
        try:
            snap['r'] = trade_pilot.risk_reward(entry, pos.get('pilot_r_stop'), obj)
        except Exception:
            pass

        if pos.get('pilot_tp_cleared') and not pos.get('manual_tp1'):
            # Рівень зняв ОПЕРАТОР → не відновлюємо (людина має пріоритет).
            snap['tp_locked'] = True
        elif s.get('pilot_autofill_tp') and not self._pilot_tp_done(pos):
            _d = obj.get('dist_pct')
            if _d is None:
                try:
                    _d = abs(float(obj['price']) - float(entry)) / float(entry) * 100.0
                except (TypeError, ValueError, ZeroDivisionError):
                    _d = 0.0
            self._pilot_apply_tp(symbol, pos, {
                'tp1': {'price': obj.get('price'),
                        'label': obj.get('label') or '🧲 магніт ліквідності',
                        'from_entry_pct': float(_d), 'r': snap['r']},
                'tp2': None,
                'reasons': ['🧮 правило «VSV LiQ ⚖ → вихід»: автопілот '
                            'віддає лише 🧲 магніт у Manual TP-1'],
            }, is_shadow)
        snap['tp1'] = pos.get('manual_tp1')
        snap['why'] = ('🧲 магніт ' + self._fmt_price(obj.get('price'))
                       + ' → Manual TP-1'
                       + (' (виставлено)' if pos.get('manual_tp1') else ''))
        self._pilot_state[pkey] = snap

    def _log_tp_cleared_once(self, symbol: str, pos: Dict,
                             is_shadow: bool) -> None:
        """Сказати В ЛОЗІ, що стратегічний TP не спрацював через знятий рівень.

        ⚠️ Мовчання тут було б гірше за сам дефект: ціна СТОЇТЬ на рівні
        стратегічного TP, монітор тікає раз на 4с — і без цього рядка
        виглядало б, ніби бот просто «завис» і не бачить власного тейка.
        ⚠️ Анти-флуд ОБОВʼЯЗКОВИЙ: ціна може триматись вище TP годинами, тож
        пишемо ОДИН раз на угоду. Позначка знімається, щойно оператор вписав
        Manual TP-2 назад (`update_manual_sl_tp`), — щоб пояснення зʼявилось і
        для наступного разу."""
        if pos.get('_tp_cleared_logged'):
            return
        pos['_tp_cleared_logged'] = True
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'skipped',
                         f'🎯 Стратегічний TP {self._fmt_price(pos.get("tp_price"))} '
                         f'досягнуто, але Manual TP-2 ЗНЯТО ОПЕРАТОРОМ — '
                         f'не фіксуємо'
                         + (' (🧪 paper)' if is_shadow else '')
                         + '. Впишіть Manual TP-2, щоб повернути автофіксацію.',
                         side=pos.get('side'), source='TM')
        except Exception:
            pass

    @staticmethod
    def _pilot_tp_done(pos: Dict) -> bool:
        """Чи вже відпрацював автопілот по TP для ЦІЄЇ угоди.

        Позначка `pilot_tp_set` сама по собі не є доказом: попередня версія
        ставила її БЕЗУМОВНО, навіть коли не виставила жодного рівня, — і такі
        угоди лишались без TP до самого кінця, бо повторний розрахунок більше
        не запускався. Тому вважаємо роботу зробленою, ЛИШЕ коли рівень
        реально стоїть (або TP-1 уже спрацював).

        ⚠️ Виняток — `pilot_tp_cleared`: якщо рівень зняв ОПЕРАТОР, автопілот
        його не відновлює. Рішення людини має пріоритет над самолікуванням.
        """
        if not pos.get('pilot_tp_set'):
            return False
        if pos.get('manual_tp') or pos.get('manual_tp1') or pos.get('tp1_done'):
            return True
        return bool(pos.get('pilot_tp_cleared'))

    def _pilot_apply_tp(self, symbol: str, pos: Dict, tps: Dict,
                        is_shadow: bool) -> None:
        """Виставити TP-1/TP-2, які порахував автопілот.

        ⚠️ Три правила, без яких автозаповнення шкодило б:
          1. рівень, ВЖЕ введений оператором вручну, не чіпаємо взагалі —
             автопілот не має перекривати рішення людини;
          2. TP-2 йде через `update_manual_sl_tp`, тобто проходить ту саму
             валідацію боку, що й будь-який інший рівень (і логується як 🤖 бот);
          3. позначка `pilot_tp_set` ставиться, ЛИШЕ коли рівень справді
             виставлено — тоді він прибитий до плану входу і більше не
             «пливе». Якщо ж не виставлено НІЧОГО (напр. ціль не окупає стоп),
             позначку НЕ ставимо: щойно пілот підтягне стоп, ризик зменшиться,
             R зросте — і рівень зʼявиться сам. Інакше угода лишилась би без
             TP до самого кінця через один невдалий перший розрахунок.
        """
        tp1, tp2 = (tps or {}).get('tp1'), (tps or {}).get('tp2')
        try:
            from detection.activity_log import log_activity
        except Exception:
            def log_activity(*_a, **_k):
                pass
        _why = ' · '.join((tps or {}).get('reasons') or []) or '—'

        # Нічого виставляти — пишемо ЧОМУ (один раз на кожну нову причину,
        # а не щотіку), лишаємо позицію відкритою для наступного розрахунку.
        if not tp1 and not tp2:
            if pos.get('pilot_tp_skip') != _why:
                pos['pilot_tp_skip'] = _why
                log_activity(symbol, 'skipped',
                             f'🎯 Автопілот: TP не виставлено — {_why}',
                             side=pos.get('side'), source='PILOT')
                if is_shadow:
                    self._persist_shadow_positions()
            return
        pos['pilot_tp_set'] = True
        pos.pop('pilot_tp_skip', None)

        # TP-1 — частковий. Живе прямо на позиції (окремий від manual_tp рівень).
        if tp1 and not pos.get('manual_tp1'):
            pos['manual_tp1'] = self._round_sltp_value(tp1['price'])
            pos['manual_tp1_src'] = self.SRC_AUTO
            pos['manual_tp1_by'] = f"Автопілот · {tp1.get('label')}"
            try:
                _pct = float(self._settings.get('pilot_tp1_close_pct', 50) or 50)
            except (TypeError, ValueError):
                _pct = 50.0
            log_activity(symbol, 'sltp',
                         f"🎯 Автопілот: TP-1 → {self._fmt_price(pos['manual_tp1'])} "
                         f"(закриє {_pct:g}% позиції) · {tp1.get('label')} "
                         f"+{tp1.get('from_entry_pct'):.2f}% від входу"
                         + (f" · {tp1.get('r')}R" if tp1.get('r') else ''),
                         side=pos.get('side'), source='PILOT')

        # TP-2 — повний вихід, через звичайний шлях (валідація + позначка бота).
        if tp2 and not pos.get('manual_tp'):
            r = self.update_manual_sl_tp(
                symbol, manual_tp=self._round_sltp_value(tp2['price']),
                is_shadow=is_shadow, origin=self.SRC_AUTO,
                origin_label=f"Автопілот · {tp2.get('label')}",
                # Той самий принцип, що у трейлі SL: автопілот пише СВІЙ
                # рядок нижче (з рівнем, міткою, % і R) — другий, бідніший,
                # лише дублював би подію.
                quiet=True) or {}
            if r.get('ok'):
                log_activity(symbol, 'sltp',
                             f"🎯 Автопілот: TP-2 → {self._fmt_price(tp2['price'])} "
                             f"(повний вихід) · {tp2.get('label')} "
                             f"+{tp2.get('from_entry_pct'):.2f}% від входу"
                             + (f" · {tp2.get('r')}R" if tp2.get('r') else ''),
                             side=pos.get('side'), source='PILOT')
            else:
                log_activity(symbol, 'skipped',
                             f"🎯 Автопілот: TP-2 {self._fmt_price(tp2['price'])} "
                             f"не прийнято ({r.get('reason', '—')}) · {_why}",
                             side=pos.get('side'), source='PILOT')
        # 📨 Рівні реально стали — повідомляємо в Telegram (в момент відкриття
        # їх ще не було, там стояло «⏳ рахується»).
        if pos.get('manual_tp1') or pos.get('manual_tp'):
            try:
                self._notify_pilot_levels(symbol, pos, is_shadow)
            except Exception as e:
                print(f"[TM-Pilot] TP notify warn {symbol}: {e}")
        if is_shadow:
            self._persist_shadow_positions()
        else:
            self._persist_positions()

    def _pilot_mark(self, pkey: str, **fields) -> None:
        """Дописати результат дії у ВЖЕ записаний знімок стану.

        Знімок пишеться ДО виконання дії (щоб колонка не «замерзала», навіть
        якщо дія впаде), а факт її виконання відомий лише ПІСЛЯ. Тому
        `trails`/`trail_block` доповнюються тут, а не вгадуються наперед."""
        st = self._pilot_state.get(pkey)
        if isinstance(st, dict):
            st.update(fields)

    def get_pilot_state(self, symbol: str,
                        is_shadow: bool = False) -> Optional[Dict]:
        """Останнє рішення автопілота по монеті (для UI/діагностики).

        ⚠️ `is_shadow` ОБОВʼЯЗКОВИЙ за змістом: реальна й паперова позиції по
        одній монеті ведуться незалежно й мають РІЗНІ вхід, стоп, ціль і R.
        Дефолт `False` лишено, щоб старі виклики не падали, але вони отримають
        саме РЕАЛЬНУ книгу — не «якусь»."""
        return self._pilot_state.get(self._pilot_key(symbol, is_shadow))

    def has_open_position(self, symbol: str) -> bool:
        """Чи є ВІДКРИТА угода по монеті — у БУДЬ-ЯКІЙ книзі (real або 🧪 paper).

        ПУБЛІЧНА відповідь на питання «угода вже існує?»: інакше кожен новий
        шлях сигналу заглядав би у приватні `_positions`/`_shadow_positions`
        сам (той самий принцип, через який зʼявились `volumized_on()` і
        `last_tick_at()`). Обидві книги разом — бо в 🧪 режимі «відкрита угода»
        це саме паперова позиція.
        """
        sym = (symbol or '').upper().strip()
        if not sym:
            return False
        try:
            return bool(sym in (self._positions or {})
                        or sym in (self._shadow_positions or {}))
        except Exception:
            return False

    def set_origin_trace(self, symbol: str, text: str) -> None:
        """Fuel Filter кладе сюди ланцюг походження ПЕРЕД відкриттям; позиція
        забирає його при створенні. Одноразово — щоб не «прилипло» до наступної."""
        sym = (symbol or '').upper()
        if sym and text:
            self._pending_origin[sym] = str(text)[:500]

    def _take_origin_trace(self, symbol: str) -> Optional[str]:
        return self._pending_origin.pop((symbol or '').upper(), None)

    def set_ai_professional_context(self, symbol: str, side: str, context: Dict,
                                    plan: Optional[Dict] = None) -> bool:
        """Зафіксувати знімок ШІ лише на вже відкритій угоді того самого боку.
        `plan` (17.11, єдиний мозок) — план угоди сигналу ШІ (стоп / ціль / R);
        лягає в `pos['ai_plan']`, і за ним «🤖 Вихід з угоди ШІ» судить стоп і
        ціль. Лише на СВІЖІЙ угоді (≤ 5 хв) без уже зафіксованого плану: чужа
        давня позиція того самого боку чужий план не отримує.

        Для відкладеної черги повертає False: застарілий контекст не переноситься
        на майбутній ордер. Сам сигнал уже має знімок у закритому AI-епізоді.
        """
        sym = (symbol or '').upper()
        side = str(side or '').upper()
        if not sym or side not in ('LONG', 'SHORT') or not isinstance(context, dict):
            return False
        attached = False
        with self._lock:
            for book in (self._positions, self._shadow_positions):
                pos = (book or {}).get(sym)
                if pos and str(pos.get('side') or '').upper() == side:
                    try:
                        fresh = time.time() - float(pos.get('opened_at') or 0) <= 300
                    except (TypeError, ValueError):
                        fresh = False
                    if not fresh or pos.get('ai_plan') or pos.get('professional_entry'):
                        continue
                    if context:
                        pos['professional_entry'] = context
                        rp = ((context.get('sides') or {}).get(side) or {}).get('risk_plan')
                        if rp:
                            pos['ai_professional_plan'] = rp
                    if isinstance(plan, dict) and plan.get('stop') and plan.get('target'):
                        pos['ai_plan'] = dict(plan)
                    attached = True
        return attached

    def set_pending_objective(self, symbol: str, obj: Optional[Dict]) -> None:
        """🎯 ЦІЛЬ, ЗА ЯКОЮ ГЕЙТ ЗА R ПРОПУСТИВ УГОДУ — передається сюди ПЕРЕД
        відкриттям і стає зафіксованою ціллю автопілота.

        ⚠️ НАВІЩО (кейс VETUSDT 01.09, знайдено в лозі). Гейт пропустив шорт із
        вердиктом «1.0R · ціль головний пул ліквідності +2.75%», а через 90
        секунд автопілот обрав ІНШУ ціль — Strong Low +1.25% — і та сама угода
        стала **0.43R**. Причина: ціль спирається на `runway`, який береться
        лише коли напрямок VSV збігається з боком угоди; VSV фліпнув — пул
        зник із контексту, і найдальшою стала інша ціль. Тобто число, ЗА ЯКИМ
        пропустили, не було числом, яке потім реально стоїть в угоді.

        Фіксуємо ціль у момент рішення — тоді R у колонці «🎯 Автопілот»
        дорівнює R, за яким гейт пропустив. Одноразово, як `origin_trace`.
        """
        sym = (symbol or '').upper()
        if sym and isinstance(obj, dict) and obj.get('price'):
            self._pending_objective[sym] = dict(obj)

    def _take_pending_objective(self, symbol: str) -> Optional[Dict]:
        return self._pending_objective.pop((symbol or '').upper(), None)

    def _get_ctr(self, symbol: str) -> Optional[Dict]:
        """Read the latest CTR (STC) for the symbol from forecast_engine cache."""
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if not fe:
                return None
            cached = fe.get(symbol)
            if not cached:
                return None
            return cached.get('ctr')
        except Exception:
            return None
    
    def _format_opened_by(self, opened_by: str, symbol: str,
                          entry_score: Optional[Dict] = None) -> str:
        """Build a compact opened_by label.
        
        Format: '<base> · 🤪 LONG 78% (good)'
        
        Previously this surfaced Forecast/CTR/Entry as three separate
        chunks but the user feedback was that it was hard to read. Now
        we delegate the whole verdict to the Decision Center headline,
        which is one phrase humans actually parse at a glance. The base
        opened_by tag (e.g. 'choch_bos', 'choch') is preserved as the
        prefix so existing logic that inspects it keeps working.
        
        Falls back to '<base>' alone when no decision is available.
        """
        parts = [opened_by]
        # FF auto-engine trades label "Opened by" with their own tag (🔥 entry
        # exhaustion, or legacy 🕯️) — keep it as-is, no 🤪 verdict suffix.
        if opened_by and (str(opened_by).startswith('🔥')
                          or str(opened_by).startswith('🕯️')):
            return opened_by
        if entry_score:
            headline = entry_score.get('headline')
            verdict = self._verdict_ua(entry_score.get('verdict', ''))
            if headline:
                parts.append(f"🤪 {headline} ({verdict})" if verdict else f"🤪 {headline}")
            else:
                # Legacy entry_score shape — score+verdict only
                score = entry_score.get('score')
                if score is not None:
                    sign = '+' if score >= 0 else ''
                    if verdict:
                        parts.append(f"🤪 {sign}{score:.0f} ({verdict})")
                    else:
                        parts.append(f"🤪 {sign}{score:.0f}")
        return ' · '.join(parts)
    
    def _base_opened_by(self, opened_by: str) -> str:
        """Strip the contextual suffix added by _format_opened_by.
        Returns just the base tag ('choch_bos', 'choch', or 'manual').
        Used for any logic that needs to compare opened_by tags.
        """
        if not opened_by:
            return ''
        return opened_by.split(' · ', 1)[0].strip()
    
    @staticmethod
    def _fresh_pos_state() -> Dict:
        """Build a blank evaluator-state record. One per open position."""
        return {
            'peak_pnl_pct': 0.0,
            'bos_with_count': 0,
            'bos_against_count': 0,
            'last_choch_after_open': None,  # {dir, t, level} or None
        }

    @staticmethod
    def _history_peak(pos: Dict) -> float:
        """Best PnL% the trade already reached, recovered from the position's
        persisted field + recorded history samples. Used to seed peak_pnl_pct on
        restart so the soft trailing-TP survives a bot restart (Render sleep)."""
        cands = [0.0]
        pp = (pos or {}).get('peak_pnl_pct')
        if pp is not None:
            try:
                cands.append(float(pp))
            except (TypeError, ValueError):
                pass
        for h in (pos or {}).get('history') or []:
            hp = h.get('pnl')
            if hp is not None:
                try:
                    cands.append(float(hp))
                except (TypeError, ValueError):
                    pass
        return round(max(cands), 4)
    
    def _build_eval_config(self):
        """Construct an EvaluationConfig from current settings.
        
        Resolution order for threshold:
          1) explicit override field health_score_threshold_override
          2) value from selected preset
          3) default (Balanced)
        Weights come from settings.health_score_weights, with any missing
        fields backed by the EvaluationConfig defaults.
        """
        from detection.position_evaluator import EvaluationConfig, PRESETS
        s = self._settings
        weights = dict(s.get('health_score_weights') or {})
        
        # Resolve threshold
        override = s.get('health_score_threshold_override')
        if override is not None:
            try:
                threshold = float(override)
            except Exception:
                threshold = None
        else:
            threshold = None
        if threshold is None:
            preset = s.get('health_score_preset', 'balanced')
            preset_cfg = PRESETS.get(preset, PRESETS['balanced'])
            threshold = preset_cfg.get('threshold', -40.0)
        
        weights['threshold'] = float(threshold)
        return EvaluationConfig.from_dict(weights)
    
    def _build_entry_eval_config(self):
        """Mirror of _build_eval_config for the Entry Score side."""
        from detection.position_evaluator import EntryEvaluationConfig, ENTRY_PRESETS
        s = self._settings
        weights = dict(s.get('entry_score_weights') or {})
        
        override = s.get('entry_score_threshold_override')
        if override is not None:
            try:
                threshold = float(override)
            except Exception:
                threshold = None
        else:
            threshold = None
        if threshold is None:
            preset = s.get('entry_score_preset', 'balanced')
            preset_cfg = ENTRY_PRESETS.get(preset, ENTRY_PRESETS['balanced'])
            threshold = preset_cfg.get('threshold', 30.0)
        
        weights['threshold'] = float(threshold)
        return EntryEvaluationConfig.from_dict(weights)
    
    def _gather_entry_context(self, symbol: str, side: str,
                               entry_price: float) -> Dict:
        """Pull every datum the entry evaluator needs from scanner caches.
        
        This is intentionally best-effort — any field that fails to resolve
        is left as None and the corresponding scorer returns 0. The evaluator
        gracefully degrades; we don't want a missing ATR to crash the open.
        
        Returns a dict of kwargs ready to pass to evaluate_entry().
        """
        ctx = {
            'side': side,
            'entry_price': entry_price,
            'htf_bias': 'neutral',
            'forecast': None, 'ctr': None,
            'choch_age_bars': None,
            'strong_low': None, 'weak_high': None,
            'range_high': None, 'range_low': None,
            'pd_pct': None, 'pd_premium_min': None, 'pd_discount_max': None,
            'atr': None,
            'signal_volume': None, 'avg_volume': None,
        }
        
        if not self.scanner:
            return ctx
        
        # HTF bias
        try:
            ctx['htf_bias'] = self.scanner._htf_cache.get(symbol, {}).get('bias', 'neutral')
        except Exception:
            pass
        
        # Forecast 1H + CTR (already cached by forecast_engine)
        ctx['forecast'] = self._get_forecast_both(symbol)
        ctx['ctr'] = self._get_ctr(symbol)
        
        # Klines cache for ATR / volume / pivot extraction
        try:
            with self.scanner._lock:
                cached = dict(self.scanner._cache.get(symbol) or {})
        except Exception:
            cached = {}
        
        klines = cached.get('klines') or []
        analysis = cached.get('analysis') or {}
        
        # ---- ATR (period 14, latest bar) ----
        if klines and len(klines) >= 15:
            try:
                from detection.forecast_engine import _atr
                atr_series = _atr(klines, 14)
                if atr_series:
                    ctx['atr'] = atr_series[-1]
            except Exception:
                pass
        
        # ---- Volume confirmation ----
        if klines and len(klines) >= 21:
            try:
                # Signal bar: the most recent CLOSED bar (klines[-2] is safer
                # than klines[-1] which may still be in-progress, but we want
                # the bar that triggered the signal — typically the last
                # closed bar i.e. klines[-2]).
                signal_bar = klines[-2] if len(klines) >= 2 else klines[-1]
                ctx['signal_volume'] = float(signal_bar.get('v', 0) or 0)
                # Average volume — prior 20 closed bars, excluding the signal bar
                avg_window = klines[-22:-2] if len(klines) >= 22 else klines[:-2]
                vols = [float(k.get('v', 0) or 0) for k in avg_window]
                vols = [v for v in vols if v > 0]
                if vols:
                    ctx['avg_volume'] = sum(vols) / len(vols)
            except Exception:
                pass
        
        # ---- CHoCH age + Strong Low / Weak High + range bounds ----
        # The analysis dict comes from detect_smc_structure which exposes
        # 'pivots' (list with idx, price, type ∈ HH/HL/LH/LL),
        # 'last_choch' (most recent CHoCH event with idx).
        try:
            pivots = analysis.get('pivots') or []
            last_choch = analysis.get('last_choch')
            
            # CHoCH age in bars (klines length minus event index)
            if last_choch and 'idx' in last_choch and klines:
                ctx['choch_age_bars'] = max(0, len(klines) - 1 - int(last_choch['idx']))
            
            # Strong Low = most recent HL (in bullish context)
            # Weak High = most recent LH (in bearish context)
            # We walk pivots backward to find each
            for p in reversed(pivots):
                if ctx['strong_low'] is None and p.get('type') == 'HL':
                    ctx['strong_low'] = float(p.get('price', 0))
                if ctx['weak_high'] is None and p.get('type') == 'LH':
                    ctx['weak_high'] = float(p.get('price', 0))
                if ctx['strong_low'] is not None and ctx['weak_high'] is not None:
                    break
            
            # Range — high/low of last 20 bars, kept ONLY as a last-resort
            # fallback for the PD score when the authoritative dealing-range %
            # (below) is unavailable. This short window is NOT the SMC dealing
            # range and must never be the primary reading.
            if klines and len(klines) >= 20:
                window = klines[-20:]
                ctx['range_high'] = max(float(k.get('h', k.get('p', 0))) for k in window)
                ctx['range_low'] = min(float(k.get('l', k.get('p', 0))) for k in window)
        except Exception:
            pass

        # ---- PD Zone — authoritative Premium/Discount % (SINGLE SOURCE OF
        # TRUTH). Reuse the SMC scanner's cached position on the configured
        # pd_zone_timeframe (default 1H) — the SAME value the chart badge and
        # the PD-zone filter show. This is what stops the banner from ever
        # saying "Premium" while the badge says "Discount": both now read one
        # dealing range instead of the banner recomputing from a 20-bar 15m
        # window. Falls back to range_high/range_low only when uncached.
        try:
            if hasattr(self.scanner, 'get_pd_pct'):
                pd_pct = self.scanner.get_pd_pct(symbol)
                if pd_pct is not None:
                    ctx['pd_pct'] = float(pd_pct)
            if hasattr(self.scanner, 'get_pd_thresholds'):
                prem_min, disc_max = self.scanner.get_pd_thresholds()
                ctx['pd_premium_min'] = float(prem_min)
                ctx['pd_discount_max'] = float(disc_max)
        except Exception:
            pass

        return ctx
    
    def _compute_entry_score(self, symbol: str, side: str,
                              entry_price: float) -> Optional[Dict]:
        """Compute the Entry Score for a fresh signal. Best-effort, never
        raises. Returns None when the feature is disabled or evaluation fails.
        """
        if not self._settings.get('entry_score_enabled', True):
            return None
        try:
            from detection.position_evaluator import evaluate_entry
        except Exception:
            return None
        
        try:
            ctx = self._gather_entry_context(symbol, side, entry_price)
            cfg = self._build_entry_eval_config()
            return evaluate_entry(config=cfg, **ctx)
        except Exception as e:
            print(f"[TM] Entry score error for {symbol}: {e}")
            return None
    
    def compute_decision(self, symbol: str,
                          current_price: float, force: bool = False) -> Optional[Dict]:
        """The single source of truth for "what does the bot think about
        this symbol right now?". Returns a Decision Center verdict ready
        to render in UI / quote in Telegram / log to history.
        
        This replaces the older split between compute_directional_bias()
        (Entry-side) and chart_health snapshots (Health-side). The frontend
        renders one block from this output.
        
        Returns None when the feature is disabled. Never raises.
        """
        # `force` — книга 🧠 VSV-Decision: її власний тумблер і є рішенням
        # людини, тож «Enable Decision Center» (entry_score_enabled) її НЕ
        # гасить (01.12: блок стояв порожній «0 з 58» без жодного пояснення).
        if not force and not self._settings.get('entry_score_enabled', True):
            self._decision_err = 'Enable Decision Center вимкнено'
            return None
        
        try:
            from detection.position_evaluator import evaluate_entry
            from detection import decision_center
        except Exception as e:
            self._decision_err = f'модуль Decision недоступний: {e}'
            return None
        
        try:
            cfg = self._build_entry_eval_config()
            ctx_long = self._gather_entry_context(symbol, 'LONG', current_price)
            ctx_short = self._gather_entry_context(symbol, 'SHORT', current_price)
            res_long = evaluate_entry(config=cfg, **ctx_long)
            res_short = evaluate_entry(config=cfg, **ctx_short)
        except Exception as e:
            print(f"[TM] compute_decision evaluator error for {symbol}: {e}")
            self._decision_err = f'помилка оцінювача ({symbol}): {type(e).__name__}: {e}'
            return None
        
        # Position context — provide health/PnL if a position exists on this
        # symbol. Real takes precedence over shadow.
        position = None
        try:
            with self._lock:
                real_pos = dict(self._positions.get(symbol) or {})
                shadow_pos = dict(self._shadow_positions.get(symbol) or {})
            
            for pos, kind, is_shadow in [
                (real_pos, 'real', False),
                (shadow_pos, 'shadow', True),
            ]:
                if not pos:
                    continue
                # Compute live PnL
                entry = pos.get('entry_price', 0)
                pnl_pct = 0.0
                if entry > 0:
                    if pos['side'] == 'LONG':
                        pnl_pct = (current_price - entry) / entry * 100
                    else:
                        pnl_pct = (entry - current_price) / entry * 100
                health = self._compute_health(pos, is_shadow=is_shadow)
                position = {
                    'kind': kind,
                    'side': pos['side'],
                    'entry_price': entry,
                    'pnl_pct': round(pnl_pct, 3),
                    'health': health,
                }
                break  # real first, only one position per symbol expected
        except Exception:
            pass
        
        # Pull market state from contexts (already gathered)
        return decision_center.build_decision(
            long_eval=res_long,
            short_eval=res_short,
            htf_bias=ctx_long.get('htf_bias'),
            forecast=ctx_long.get('forecast'),
            ctr=ctx_long.get('ctr'),
            position=position,
        )
    
    # Legacy alias kept for backward-compat — the older chart_data response
    # exposed `directional_bias`. Frontends gradually migrate to `decision`.
    def compute_directional_bias(self, symbol: str,
                                  current_price: float) -> Optional[Dict]:
        return self.compute_decision(symbol, current_price)
    
    def _compute_health(self, pos: Dict, is_shadow: bool) -> Optional[Dict]:
        """Run the position evaluator for a single open position. Pulls
        fresh values from the SMC scanner's HTF cache and the forecast
        engine, plus the per-position state we maintain in _pos_state.
        
        Returns the evaluator's result dict, or None if Health Score is
        disabled / not enough data to compute meaningfully.
        """
        if not self._settings.get('health_score_enabled', True):
            return None
        try:
            from detection.position_evaluator import evaluate_position
        except Exception:
            return None
        
        symbol = pos.get('symbol')
        if not symbol:
            return None
        
        # Pull market state
        htf_bias = 'neutral'
        if self.scanner:
            try:
                htf_bias = self.scanner._htf_cache.get(symbol, {}).get('bias', 'neutral')
            except Exception:
                pass
        
        forecast = self._get_forecast_1h(symbol)
        ctr = self._get_ctr(symbol)
        
        # Per-position state (keyed by symbol in the right dict)
        state_dict = self._shadow_pos_state if is_shadow else self._pos_state
        state = state_dict.get(symbol) or self._fresh_pos_state()
        
        # Current PnL
        current = self._get_current_price(symbol) or pos['entry_price']
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (current - entry) / entry * 100
        else:
            pnl_pct = (entry - current) / entry * 100
        
        # Update peak inline (so the evaluator always sees latest peak even
        # if the monitor loop hasn't ticked since the last price move)
        if pnl_pct > state.get('peak_pnl_pct', 0):
            state['peak_pnl_pct'] = pnl_pct
        
        try:
            cfg = self._build_eval_config()
            return evaluate_position(
                side=pos['side'],
                pnl_pct=pnl_pct,
                opened_at=pos.get('opened_at', time.time()),
                htf_bias=htf_bias,
                forecast=forecast,
                ctr=ctr,
                recent_choch=state.get('last_choch_after_open'),
                bos_count_with=state.get('bos_with_count', 0),
                bos_count_against=state.get('bos_against_count', 0),
                peak_pnl_pct=state.get('peak_pnl_pct'),
                config=cfg,
            )
        except Exception as e:
            print(f"[TM] Health eval error for {symbol}: {e}")
            return None
    
    def on_bos_event(self, symbol: str, direction: str, level: float, bar_t: int):
        """Called by SMC scanner when a BOS event is detected.
        
        Three responsibilities:
          1) Update Health Score evaluator state (BOS counts in BOTH directions)
             for real AND shadow positions, always — regardless of TM enabled.
          2) Maintain `bos_count_since_entry` on positions so we can
             reference "BOS #2", "BOS #3", etc. The opening BOS (when
             opened_by=choch_bos) counts as #1; opening on `choch` mode
             starts the same way because the user explicitly mapped both
             modes to BOS-2 = first BOS after entry.
          3) Trigger BOS-N partial closes — for both REAL (via Bybit API)
             and SHADOW (paper trading book-keeping) positions, gated by
             use_bos_partials.
        
        Idempotency: scanner may emit the same BOS event multiple times
        across re-scans of the same bar, especially around re-deploys or
        cache invalidations. We dedupe on (symbol, position-instance, bar_t)
        so a single physical BOS bar increments the counter exactly once
        per position. Position-instance is implicit: when a new position
        opens we reset `last_bos_bar_t` to None.
        
        Diagnostic logging is intentionally verbose so production logs
        on Render show exactly what happened on every BOS — without it,
        debugging "BOS-2 didn't fire" is essentially blind.
        """
        s = self._settings
        with self._lock:
            real = self._positions.get(symbol)
            shadow = self._shadow_positions.get(symbol)
            
            # === Evaluator-state updates (always, both kinds) ===
            # These also need bar_t-based dedup so health scores aren't
            # inflated when scanner re-emits the same event.
            for pos, state_dict, kind_label in (
                (real, self._pos_state, 'real'),
                (shadow, self._shadow_pos_state, 'shadow'),
            ):
                if not pos or symbol not in state_dict:
                    continue
                # Per-position last-seen BOS timestamp — separate from the
                # per-position partial counter so evaluator state is updated
                # even if partial close was already done at this bar.
                last_t = state_dict[symbol].get('last_bos_bar_t')
                if last_t is not None and bar_t and last_t >= bar_t:
                    # Same or older bar — already counted, skip
                    continue
                state_dict[symbol]['last_bos_bar_t'] = bar_t
                
                pos_dir = 'bull' if pos['side'] == 'LONG' else 'bear'
                if direction == pos_dir:
                    state_dict[symbol]['bos_with_count'] = (
                        state_dict[symbol].get('bos_with_count', 0) + 1)
                else:
                    state_dict[symbol]['bos_against_count'] = (
                        state_dict[symbol].get('bos_against_count', 0) + 1)
        
        # === Partial-close logic ===
        # Two independent code paths (both gated by use_bos_partials only):
        #   1) Real positions — operate on _positions, call Bybit via _partial_close
        #   2) Shadow positions — operate on _shadow_positions, no Bybit calls.
        # Neither is gated by the enabled toggle: the toggle only blocks NEW
        # entries. An already-open position is always worked through.
        # Both paths run on every BOS event so a symbol with both a real
        # AND a shadow position would partial-close both. In practice
        # users only have one of the two at a time but the code is robust
        # to either configuration.

        if not s.get('use_bos_partials'):
            # User explicitly disabled the feature — log once and skip both paths.
            print(f"[TM] BOS {symbol} {direction} ignored: use_bos_partials=False")
            return

        # ----- REAL position path -----
        if real:
            # Manual mode skips auto partial-closes; evaluator state above
            # still updated so reverting manual mode works seamlessly.
            if real.get('manual_mode'):
                print(f"[TM] BOS {symbol} {direction} for real {symbol}: "
                      f"partial-close skipped (manual mode)")
            else:
                self._process_bos_real(symbol, direction, level, bar_t, real)

        # ----- SHADOW position path -----
        # Always runs when a shadow position exists. test_mode by design
        # operates while TM master toggle is off.
        if shadow:
            if shadow.get('manual_mode'):
                print(f"[TM] BOS {symbol} {direction} for shadow {symbol}: "
                      f"partial-close skipped (manual mode)")
            else:
                self._process_bos_shadow(symbol, direction, level, bar_t)
        elif not real:
            # Neither real nor shadow — nothing to do. Don't log to avoid
            # noise from BOS events on watched symbols without trades.
            pass
    
    def _process_bos_real(self, symbol: str, direction: str, level: float,
                          bar_t: int, real: Dict):
        """BOS-N partial close handler for the REAL position on `symbol`.
        Extracted from on_bos_event so the two code paths (real vs shadow)
        stay readable at the top level.
        
        Idempotent on bar_t — the same physical BOS bar will not increment
        the counter twice even if scanner re-emits.
        """
        s = self._settings
        
        # Same direction as our position?
        bos_side = 'LONG' if direction == 'bull' else 'SHORT'
        if bos_side != real['side']:
            print(f"[TM] BOS {symbol} {direction} ignored: opposite to position {real['side']}")
            return
        
        # bar_t-based dedup. If we've already processed a BOS at this bar
        # for this position, skip silently. Different bar_t (newer BOS) is
        # always processed.
        last_t = real.get('last_bos_bar_t')
        if last_t is not None and bar_t and last_t >= bar_t:
            return
        real['last_bos_bar_t'] = bar_t
        
        # Increment BOS counter. The starting value of 1 (set in
        # _new_position) means the FIRST post-entry BOS becomes #2 — which
        # the user has confirmed matches their settings layout where
        # bos_2_close_pct = "first BOS after entry" for both alert modes.
        prev_n = real.get('bos_count_since_entry', 1)
        real['bos_count_since_entry'] = prev_n + 1
        n = real['bos_count_since_entry']
        
        # Look up the configured percentage for this BOS number
        partial_pct = s.get(f'bos_{n}_close_pct', 0)
        marker_key = f'bos_{n}'
        already_done = marker_key in real.get('partial_closes_done', [])
        
        print(f"[TM] BOS-{n} for {symbol} {real['side']}: "
              f"pct={partial_pct}%, done={already_done}, "
              f"opened_by={self._base_opened_by(real.get('opened_by', ''))}")
        
        if partial_pct <= 0:
            # User has BOS-N partial disabled (e.g. bos_3_close_pct=0)
            return
        if already_done:
            # Idempotency guard — same BOS event delivered twice shouldn't
            # double-close. Can happen on scanner restarts or duplicate hooks.
            return
        
        current_price = self._get_current_price(symbol) or level
        try:
            self._partial_close(symbol, partial_pct, current_price,
                                reason=f'bos_{n}_partial')
            real.setdefault('partial_closes_done', []).append(marker_key)
            print(f"[TM] ✂️ BOS-{n} partial close executed: "
                  f"{symbol} {real['side']} {partial_pct}% @ {self._fmt_price(current_price)}")
        except Exception as e:
            print(f"[TM] ❌ BOS-{n} partial close FAILED for {symbol}: {e}")
            return
        
        # Auto-activate trailing after BOS-2 — this works even when the
        # global use_trailing toggle is OFF, because the user explicitly
        # opted into "trailing after BOS-2" as a separate gate. Note that
        # _update_trailing checks use_trailing before tracking — so we
        # also need to bypass that gate at update time. See _update_trailing
        # for the matching logic that respects the BOS-activated state.
        if n == 2 and s.get('trailing_after_bos_2'):
            real['trailing_active'] = True
            real['trailing_peak'] = current_price
            real['trailing_via_bos2'] = True  # marker — bypass use_trailing gate
            self._notify(f"📈 Trailing активовано після BOS-2: {symbol}",
                         category='trades')
            print(f"[TM] 📈 Trailing activated for {symbol} via BOS-2 hook "
                  f"(use_trailing={s.get('use_trailing')})")
        
        self._persist_positions()
    
    def _process_bos_shadow(self, symbol: str, direction: str, level: float, bar_t: int):
        """Mirror of the BOS-N partial-close logic for SHADOW (paper) positions.
        
        Called from on_bos_event right after the real-position handling.
        Same gates (use_bos_partials), same counter logic (first BOS after
        entry → bos_2_close_pct), same trailing-after-BOS-2 wiring. The only
        differences:
          - Calls _partial_close_shadow (no Bybit API)
          - Doesn't require TM master toggle to be enabled (test mode is
            specifically designed to run while the master toggle is OFF)
          - Idempotency uses partial_closes_done list inside the shadow pos
        
        This is what makes "BOS-N partials in test mode" actually work.
        Without it, BOS events were tracked in evaluator state but never
        triggered any shadow-side partial closes.
        """
        s = self._settings
        if not s.get('use_bos_partials'):
            return  # logged once at the top-level on_bos_event
        
        with self._lock:
            shadow = self._shadow_positions.get(symbol)
        if not shadow:
            return
        
        # Same direction as our position?
        bos_side = 'LONG' if direction == 'bull' else 'SHORT'
        if bos_side != shadow['side']:
            print(f"[TM] [TEST] BOS {symbol} {direction} ignored: "
                  f"opposite to shadow position {shadow['side']}")
            return
        
        # bar_t-based dedup so re-emitted BOS for the same bar doesn't
        # over-increment the counter. Mirrors the real-side guard.
        last_t = shadow.get('last_bos_bar_t')
        if last_t is not None and bar_t and last_t >= bar_t:
            return
        shadow['last_bos_bar_t'] = bar_t
        
        # Increment counter (mirrors real-side semantics)
        prev_n = shadow.get('bos_count_since_entry', 1)
        shadow['bos_count_since_entry'] = prev_n + 1
        n = shadow['bos_count_since_entry']
        
        partial_pct = s.get(f'bos_{n}_close_pct', 0)
        marker_key = f'bos_{n}'
        already_done = marker_key in shadow.get('partial_closes_done', [])
        
        print(f"[TM] [TEST] BOS-{n} for {symbol} {shadow['side']} (shadow): "
              f"pct={partial_pct}%, done={already_done}")
        
        if partial_pct <= 0:
            return
        if already_done:
            return
        
        current_price = self._get_current_price(symbol) or level
        try:
            self._partial_close_shadow(symbol, partial_pct, current_price,
                                        reason=f'bos_{n}_partial')
            # Note: _partial_close_shadow may have already removed the
            # shadow position if remaining qty hit zero. Re-fetch before
            # marking partial_closes_done.
            with self._lock:
                still_open = self._shadow_positions.get(symbol)
            if still_open:
                still_open.setdefault('partial_closes_done', []).append(marker_key)
                self._persist_shadow_positions()
        except Exception as e:
            print(f"[TM] ❌ [TEST] BOS-{n} shadow partial FAILED for {symbol}: {e}")
            return
        
        # Auto-activate trailing for shadow on BOS-2 (same logic as real).
        # Note: shadow positions don't go through _update_trailing yet —
        # there's no shadow monitor loop. We set the markers anyway so that
        # if a future shadow monitor is added, the state is already there.
        if n == 2 and s.get('trailing_after_bos_2'):
            with self._lock:
                still_open = self._shadow_positions.get(symbol)
            if still_open:
                still_open['trailing_active'] = True
                still_open['trailing_peak'] = current_price
                still_open['trailing_via_bos2'] = True
                self._persist_shadow_positions()
                self._notify(
                    f"📈 [TEST] Trailing активовано після BOS-2: {symbol}",
                    is_test=True, category='trades',
                )
                print(f"[TM] [TEST] 📈 Shadow trailing activated for {symbol} via BOS-2 hook")
    
    # ============================================================
    # Position open / close / partial
    # ============================================================
    
    # ── 🔬 ДОСЛІДЖЕННЯ УГОДИ (16.11): 💥 вистріл · 🎯 кульмінація · ⚠ аномалії ──
    def _research_tick(self, symbol: str, pos: Dict, price, is_shadow: bool) -> None:
        """Зріз показників + події угоди (`detection.trade_research`). Лише
        памʼять (кеш живого 1h-бару, без мережі); ніколи не ламає монітор."""
        try:
            from detection import trade_research as tr
            vw = self._spring_fire_view(symbol, fetch=False) or {}
            ex = self.trade_exh_for(pos, vw) or {}
            rs = pos.setdefault('research', {})
            snap = tr.snap_of(pos, price, vw, ex)
            n0 = len(rs.get('s') or [])
            new = tr.step(rs, pos.get('side'), time.time(), snap, bar_t=vw.get('t'))
            # Персист — лише коли є що зберегти (подія / новий зріз раз на 5 хв),
            # щоб рестарт не губив дослідження угоди.
            if new or len(rs.get('s') or []) != n0:
                self._persist_book(is_shadow)
        except Exception as e:
            if self._errors <= 10:
                print(f"[TM] research tick {symbol}: {e}")

    def _trade_anomalies(self, symbol: str, t0, t1) -> List[Dict]:
        """⚠ Аномалії обсягу монети у вікні [t0, t1] (таблиця sob_vol_anomaly)."""
        if not self.db or not hasattr(self.db, 'get_vol_anomalies'):
            return []
        try:
            rows = self.db.get_vol_anomalies(symbol=symbol, since=float(t0 or 0),
                                             until=float(t1 or time.time()), limit=400) or []
            rows.reverse()                    # старі → нові
            return rows
        except Exception:
            return []

    def _research_attach(self, closed: Dict, pos: Dict) -> None:
        """Підсумок дослідження в закритий запис (події + підсумок; зрізи —
        лише в архіві БД, щоб не роздувати блоб закритих угод)."""
        try:
            from detection import trade_research as tr
            rs = pos.get('research') or {}
            an = self._trade_anomalies(closed.get('symbol'), closed.get('opened_at'),
                                       closed.get('closed_at'))
            closed['research'] = {'ev': list(rs.get('ev') or []),
                                  'pk': rs.get('pk'), 'tr': rs.get('tr')}
            closed['research_summary'] = tr.summary(
                closed.get('side'), closed.get('entry_price'), closed.get('exit_price'),
                closed.get('pnl_pct'), rs, an)
        except Exception as e:
            print(f"[TM] research attach: {e}")

    def _research_archive(self, closed: Dict, pos: Dict, is_paper: bool) -> None:
        """🔬 ПОВНИЙ архів дослідження угоди в `sob_trade_research` (ніколи не
        чиститься): контекст входу, усі події й зрізи, аномалії від 6 год до
        входу до закриття, підсумок «що дав би вихід»."""
        if not self.db or not hasattr(self.db, 'archive_research'):
            return
        from detection import trade_research as tr
        rs = pos.get('research') or {}
        oa = closed.get('opened_at') or 0
        an = self._trade_anomalies(closed.get('symbol'), float(oa or 0) - 6 * 3600,
                                   closed.get('closed_at'))
        es = pos.get('entry_score') if isinstance(pos.get('entry_score'), dict) else {}
        ctx = {
            'spring_open': pos.get('spring_open'), 'spring_open_tgt': pos.get('spring_open_tgt'),
            'spring_open_late': pos.get('spring_open_late'),
            'entry_snapshot': pos.get('entry_snapshot'),
            'professional': pos.get('professional_entry'),
            'decision': {k: es.get(k) for k in ('verdict', 'recommended', 'prob_long',
                                                 'prob_short', 'headline')} if es else None,
            'ctr_open': pos.get('ctr_open'), 'ff_kind': pos.get('ff_kind'),
            'rdy_open': pos.get('rdy_open'), 'banners_open': pos.get('banners_open'), 'lv_open': pos.get('lv_open'), 'ai_src': pos.get('ai_src'), 'qm': pos.get('qm'), 'qm_trail_at': pos.get('qm_trail_at'),
            'ob4h_open': pos.get('ob4h_open'), 'manual_sl': pos.get('manual_sl'),
            'manual_tp': pos.get('manual_tp'), 'manual_tp1': pos.get('manual_tp1'),
            'manual_sl_hist': pos.get('manual_sl_hist'), 'leverage': pos.get('leverage'),
            'was_manual': bool(pos.get('was_manual')), 'origin_trace': pos.get('origin_trace'),
            'settings': {k: self._settings.get(k) for k in (
                'use_spring_fired_exit', 'spring_fired_exit_dir', 'use_exh_exit',
                'exh_exit_min', 'exh_exit_atr', 'exh_exit_min_profit',
                'use_sbr_exit', 'sbr_exit_trail', 'use_ai_exit', 'ai_exit_mode')},
            'ai_plan': pos.get('ai_plan'),
            'ai_opp_vob': pos.get('ai_opp_vob'), 'ai_exit_held': pos.get('ai_exit_held'),
            'ai_loss_held': pos.get('ai_loss_held'),
        }
        in_trade = [a for a in an if float(a.get('ts') or 0) >= float(oa or 0)]
        self.db.archive_research({
            'symbol': closed.get('symbol'), 'side': closed.get('side'),
            'opened_by': closed.get('opened_by'), 'opened_at': oa,
            'closed_at': closed.get('closed_at'), 'entry_price': closed.get('entry_price'),
            'exit_price': closed.get('exit_price'), 'pnl_pct': closed.get('pnl_pct'),
            'peak_pnl_pct': closed.get('peak_pnl_pct'), 'mae_pnl_pct': pos.get('mae_pnl_pct'),
            'reason': closed.get('reason'), 'entry_ctx': ctx,
            'events': list(rs.get('ev') or []), 'samples': tr.samples_dicts(rs),
            'anomalies': an,
            'summary': closed.get('research_summary') or tr.summary(
                closed.get('side'), closed.get('entry_price'), closed.get('exit_price'),
                closed.get('pnl_pct'), rs, in_trade),
        }, is_paper=is_paper)

    def _archive_closed(self, closed: Dict, pos: Dict, is_paper: bool):
        """Append a closed trade to the permanent DB archive (never trimmed).
        Carries the pre-trade snapshot captured at open. Guarded so it can
        never disrupt the close flow. Only archives if the archive toggle is ON."""
        self._mirror_emit('close', closed, is_paper)
        try:
            TradeManager._xsh_close(self, closed, pos, is_paper)
        except Exception as e:
            print(f"[TM] exit-shadow close error: {e}")
        try:
            TradeManager._swp_close(self, closed, pos, is_paper)
        except Exception as e:
            print(f"[TM] stop-sweep close error: {e}")
        if not self.db:
            return
        # БЕЗУМОВНО (гейт по прихованому archive_trades прибрано) — «пиши ВСІ
        # дані в базу»: таблиця «за весь час (БД)» читає повну історію звідси.
        try:
            snap = pos.get('entry_snapshot')
            self.db.archive_trade(closed, entry_snapshot=snap, is_paper=is_paper)
        except Exception as e:
            print(f"[TM] archive_closed error: {e}")
        # 🏆 Угода ШІ закрилась → кандидат у ЕТАЛОН відмінних угод (22.11)
        if not self.owner_uid and (self._ai_owned(pos) or
                                   str(closed.get('opened_by') or '').lower().startswith('ai')):
            try:
                from detection import ai_signals as _ais
                _cb = getattr(_ais, 'on_ai_trade_closed', None)
                if callable(_cb):
                    _cb({**closed, 'ai_feat': pos.get('ai_feat'), 'ai_plan': pos.get('ai_plan'),
                         'ai_scenario': pos.get('ai_scenario'), 'ai_entry': pos.get('ai_entry'),
                         'ai_exit': pos.get('ai_exit'), 'ai_exit_held': pos.get('ai_exit_held'),
                         'ai_opp_vob': pos.get('ai_opp_vob'),
                         'ai_loss_held': pos.get('ai_loss_held'),
                         'ai_trail': pos.get('ai_trail'),
                         'spring_open': pos.get('spring_open'),
                         'mae_pnl_pct': closed.get('mae_pnl_pct', pos.get('mae_pnl_pct')),
                         'is_paper': bool(is_paper)})
            except Exception as e:
                print(f"[TM] etalon hook error: {e}")
        try:
            self._research_archive(closed, pos, is_paper)
        except Exception as e:
            print(f"[TM] research archive error: {e}")

    def _capture_entry_snapshot(self, symbol: str, side: str,
                                entry_price: float, decision) -> Dict:
        """Snapshot the full pre-trade analysis at OPEN time. This is the
        feature set for backtesting entry quality later. Pure capture —
        never affects whether the trade opens."""
        snap = {
            'ts': time.time(),
            'side': side,
            'entry_price': entry_price,
        }
        # Entry decision (directional conviction) — compact form
        if decision:
            snap['decision'] = {
                'verdict': decision.get('verdict'),
                'recommended': decision.get('recommended'),
                'confidence': decision.get('confidence'),
                'prob_long': decision.get('prob_long'),
                'prob_short': decision.get('prob_short'),
                'headline': decision.get('headline'),
            }
        # Move potential (ATR / runway / exhaustion)
        try:
            from detection.move_potential import analyze_move_potential
            klines = None
            if self.scanner is not None:
                getc = getattr(self.scanner, '_get_cached_klines', None)
                if callable(getc):
                    klines = getc(symbol)
            if klines and len(klines) >= 20:
                mv = analyze_move_potential(side=side, klines=klines)
                if mv.get('ok'):
                    snap['move'] = {
                        'atr_pct': mv.get('atr_pct'),
                        'stretch_atr': mv.get('stretch_atr'),
                        'runway_pct': mv.get('runway_pct'),
                        'runway_atr': mv.get('runway_atr'),
                        'adr_used_pct': mv.get('adr_used_pct'),
                        'exhaustion': mv.get('exhaustion'),
                        'verdict': mv.get('verdict'),
                    }
        except Exception as e:
            print(f"[TM] snapshot move error: {e}")
        # Hold score at open
        try:
            hold = self._compute_hold_score({'symbol': symbol, 'side': side,
                                             'entry_price': entry_price,
                                             'current_price': entry_price})
            if hold and hold.get('ok'):
                snap['hold'] = {'score': hold.get('score'),
                                'verdict': hold.get('verdict')}
        except Exception as e:
            print(f"[TM] snapshot hold error: {e}")
        return snap

    def _open_position(self, symbol: str, side: str, entry_price: float, opened_by: str, bypass_gates: bool = False,
                       manual_sl=None, manual_tp=None, by_hand: bool = False):
        """Open a real position. Returns a structured result so callers can
        surface the EXACT reason instead of a generic "order failed":
          {'ok': True}                      — position opened
          {'ok': False, 'reason': <str>}    — blocked/failed, with why

        Signal-flow callers ignore the return; manual_open relays the reason
        to the UI so the user sees what actually happened (gate vs sizing vs
        exchange rejection) rather than "check logs".
        """
        s = self._settings

        # === 🚦 ГОЛОВНІ КНОПКИ напрямку — НЕ ОБХОДЯТЬСЯ (виправлено 08.09) ===
        # Вимкнули LONG (або SHORT) → ЖОДНОГО реального входу в цей бік, ким би
        # виклик не був: SMC-сигнал, черга Fuel Filter, ручне відкриття, вебхук.
        # Закриття й реверси існуючих позицій працюють як завжди — блокується
        # ЛИШЕ крок відкриття.
        #
        # ⚠️ РАНІШЕ ТУТ СТОЯЛО `if not bypass_gates and ...` — і саме це робило
        # кнопки декоративними: Fuel Filter відкриває через
        # `manual_open(..., bypass_gates=True)`, тобто КОЖНА угода з будь-якої
        # черги проходила повз головний вимикач. `bypass_gates` лишається для
        # решти воріт (FF-підтвердження тощо), але ГОЛОВНІ КНОПКИ він більше
        # НЕ знімає — вони головні саме тому, що їх не обходить ніхто.
        # ✋ `by_hand` (ручне відкриття людиною) — ЄДИНИЙ виняток (вимога 12.10).
        if not by_hand and not self._side_allowed(side):
            print(f"[TM] 🚫 REAL {side} entries disabled — {symbol} not opened")
            return {'ok': False, 'reason':
                    f'{side} entries are disabled (master {side} toggle is OFF). '
                    f'Enable {side} to open this trade.'}

        _bf = self._banner_flat_block(opened_by, by_hand)
        if _bf:
            print(f"[TM] 🚫 {symbol} REAL: {_bf}")
            return {'ok': False, 'reason': _bf}
        _bn = self._banner_count_block(symbol, side, opened_by, by_hand)
        if _bn:
            print(f"[TM] 🚫 {symbol} REAL: {_bn}")
            return {'ok': False, 'reason': _bn}

        # NOTE: the old "Fuel Auto-Filter confirmation gate" (require_fuel_confirm)
        # is retired — the new strategy INTERCEPTS opens up front (on_signal /
        # manual_open queue the coin in FF), so by the time we reach here the
        # open is either FF's own (bypass_gates) or FF is disabled. No pull-gate.

        # Calculate size (🎯 29.12: стоп для розміру — Manual SL входу → стратегічний
        # SL → стоп широкого плану ШІ / пробою; без стопу — звичайний розмір)
        _sl_pre = self._calc_sl_price(side, entry_price, symbol) if s.get('use_sl') else None
        _rk0 = size_override_risk()
        _stop_sz = (manual_sl if (manual_sl and float(manual_sl or 0) > 0)
                    else (_sl_pre or ((_rk0 or {}).get('stop'))))
        try:
            qty = self._calculate_qty(symbol, entry_price, stop=_stop_sz)
        except Exception as e:
            self._notify(f"❌ Sizing error for {symbol}: {e}")
            return {'ok': False, 'reason': f'Position sizing error: {e}'}

        if qty <= 0:
            print(f"[TM] {symbol}: zero quantity calculated, skipping")
            _why = getattr(self, '_size_err', '') or ''
            return {'ok': False, 'reason':
                    (f'розмір угоди по {symbol} = 0: {_why}' if _why else
                     f'Calculated quantity is 0 for {symbol}. Check Position '
                     f'Sizing (USD amount / leverage) — it may be below the '
                     f'minimum order size for this symbol.')}

        # Calculate SL / TP prices
        sl_price = _sl_pre
        tp_price = self._calc_tp_price(side, entry_price) if s.get('use_tp') else None

        # Set leverage on Bybit
        # 📈 23.12: плече людини з торгової панелі. Його біржа МУСИТЬ прийняти —
        # інакше кількість (маржа × плече) порахована під одне плече, а позиція
        # відкрилась би з іншим, і маржа на біржі була б не та, що обрала людина.
        _lev_ov = size_override_lev()
        _rk = size_override_risk()
        _fr = fixed_risk_last()
        if _fr and _fr.get('ok'):
            # 🎯 29.12: плече під стоп (безпечне щодо ліквідації) — біржа МУСИТЬ прийняти
            _lev_ov = int(_fr['lev'])
        elif not _lev_ov and _rk and _rk.get('lev_cap'):
            # ⚖ 28.12: плече не вище безпечного щодо ліквідації — біржа МУСИТЬ прийняти
            _lev_ov = min(int(float(s.get('leverage', 10) or 10)), int(_rk['lev_cap']))
        leverage = _lev_ov or s.get('leverage', 10)
        _lev_ok = True
        try:
            _lev_ok = self.bybit.set_leverage(symbol, leverage) is not False
        except Exception as e:
            _lev_ok = False
            print(f"[TM] Leverage set warn for {symbol}: {e}")
        if _lev_ov and not _lev_ok:
            return {'ok': False, 'reason': f'біржа не прийняла плече ×{leverage} для {symbol} '
                                           f'(перевищує максимум монети або відкрита позиція / заявка)'}

        # Place order
        bybit_side = 'Buy' if side == 'LONG' else 'Sell'
        # 🔒 Позначка «відкриваємо» ДО ордера: між ордером і записом у книгу
        # ідуть Decision/POC/знімок (секунди), і звірка з біржею встигала
        # побачити позицію й «адоптувати» її як зовнішню (кейс ORDIUSDT 29.10).
        self._opening[symbol] = time.time()
        try:
            return self._open_position_placed(
                symbol, side, entry_price, opened_by, qty, sl_price, tp_price,
                bybit_side, manual_sl, manual_tp)
        finally:
            self._opening.pop(symbol, None)

    # Скільки секунд позначка «відкриваємо» ще захищає від адопції, якщо
    # потік відкриття впав посередині (щоб монета не лишилась невидимою назавжди).
    OPENING_GUARD_SEC = 120.0

    def _is_opening(self, symbol: str) -> bool:
        """ЧИСТА щодо біржі: бот саме відкриває цю монету (ордер пішов, позиції
        ще немає в книзі) → звірка не має брати її за зовнішню."""
        t = (getattr(self, '_opening', None) or {}).get(symbol)
        return bool(t) and (time.time() - t) < self.OPENING_GUARD_SEC

    def _open_position_placed(self, symbol, side, entry_price, opened_by, qty,
                              sl_price, tp_price, bybit_side, manual_sl, manual_tp):
        try:
            result = self.bybit.place_order(
                symbol=symbol,
                side=bybit_side,
                qty=qty,
                order_type='Market',
                # 🏦 SL/TP НА БІРЖУ НЕ ШЛЕМО (вимога 12.10): «на біржі має бути
                # лише відкрита угода, а ці поля мають контролюватись ботом».
                # sl_price/tp_price лишаються на позиції — їх, як і Manual
                # SL/TP-1/TP-2, виконує МОНІТОР бота (`_monitor_position`).
            )
        except Exception as e:
            self._notify(f"❌ Failed to open {side} {symbol}: {e}")
            return {'ok': False, 'reason': f'Bybit order error: {e}'}

        if not result:
            # Surface the exchange's actual rejection reason when available.
            exch_err = getattr(self.bybit, '_last_order_error', None)
            self._notify(f"❌ Order rejected for {symbol} {side}: {exch_err or 'unknown'}")
            return {'ok': False, 'reason':
                    (f'Bybit rejected the {side} order for {symbol} (qty={qty}): '
                     f'{exch_err}') if exch_err else
                    (f'Bybit rejected the {side} order for {symbol} (qty={qty}). '
                     f'Check API key permissions, margin/balance, and that the '
                     f'symbol is tradeable. See Telegram/logs.')}
        
        order_id = result.get('order_id', '')
        # Compute the unified Decision Center verdict — the same object
        # the chart panel and Telegram messages display. Stored on the
        # position so closed-trade analytics can correlate decision quality
        # with actual outcome.
        decision = None
        try:
            decision = self.compute_decision(symbol, entry_price)
        except Exception as e:
            print(f"[TM] decision compute error on open: {e}")
        opened_by_full = self._format_opened_by(opened_by, symbol,
                                                 entry_score=decision)
        position = _new_position(symbol, side, entry_price, qty,
                                   sl_price, tp_price, order_id, opened_by_full)
        position['exchange_sltp'] = False   # 🏦 біржа рівнів не тримає
        if size_override_lev():
            position['leverage'] = size_override_lev()
        _rk = size_override_risk()
        _fr = fixed_risk_last()
        if _fr and _fr.get('ok'):                # 🎯 29.12
            position['leverage'] = int(_fr['lev'])
            position['fixed_risk'] = dict(_fr)
        elif _rk and not size_override_lev():
            if _rk.get('lev_cap'):
                position['leverage'] = min(int(float(self._settings.get('leverage', 10) or 10)),
                                           int(_rk['lev_cap']))
            position['risk_size'] = dict(getattr(self, '_risk_last', None) or {})
        if decision is not None:
            # Stored under entry_score key for backward-compat with the UI
            # column and legacy load_positions code; the dict shape is the
            # Decision Center verdict (headline, recommended, verdict, etc.).
            position['entry_score'] = decision

        # FF SCORE verdict + Exhaustion at open — kept for analytics/back-compat.
        position['ff_score_open'] = self._ff_score_snapshot(symbol)
        position['ff_setup_open'] = self._ff_setup_snapshot(symbol)   # 🎯 SMC-готовність на вході
        position['ff_exh_open'] = self._ff_exhaustion(symbol, side)
        # ММ (fuel) value at open — shown in the Reason detail.
        position['ff_mm_open'] = self._ff_mm_snapshot(symbol)
        # ⚡ CTR entry-gate reading at open (for the хронологія modal).
        position['ctr_open'] = self._ctr_snapshot(symbol)
        self._spring_open_mark(symbol, position)
        self._rdy_open_mark(symbol, position)
        self._banners_open_mark(symbol, position)
        # ⚪ POC (Volume Profile) знімок на вході — фіксуємо як на панелі.
        position['entry_poc'] = self._poc_snapshot(symbol, side, entry_price)

        # Full pre-trade snapshot for the entry-quality backtest dataset.
        # Captured ONCE at open — decision + move-potential + hold score —
        # so we can later test which signals predicted good vs bad trades.
        try:
            position['entry_snapshot'] = self._capture_entry_snapshot(
                symbol, side, entry_price, decision)
        except Exception as e:
            print(f"[TM] entry snapshot error: {e}")

        with self._lock:
            self._positions[symbol] = position
            # Init evaluator state alongside the position
            self._pos_state[symbol] = self._fresh_pos_state()
        self._persist_positions()

        # 🎯 Авто-SL з OB: виставити SL із Order Block ОДРАЗУ при відкритті (та
        # сама логіка, що й на моніторингових тіках), щоб повідомлення показало
        # реальний рівень із OB, а не порожнє поле/null. No-op, якщо
        # q2_auto_ob_sl вимкнено або валідного OB ще немає.
        try:
            self._auto_ob_manual_sl(symbol, position, entry_price)
        except Exception:
            pass

        # 🎯 Явні Manual SL/TP, передані відкривачем (напр. POC-сетап): виставити
        # ПЕРЕД повідомленням, щоб TG показав рівні, а не null.
        self._set_open_manual_levels(position, side, entry_price, manual_sl, manual_tp)

        self._notify_open(position)
        self._mirror_emit('open', position, False)
        return {'ok': True}

    def _close_externally(self, symbol: str, exit_price: float, reason: str = 'external_close'):
        """Bookkeeping-only close for positions that vanished from Bybit
        without TM's involvement (closed manually, hit a Bybit-side SL/TP,
        or got liquidated). Does NOT call bybit.close_position — the
        position is already gone on the exchange, calling close would error.
        
        Everything else (PnL calc, closed_trades append, persist, notify) is
        the same shape as _close_position so the closed trade looks identical
        to a TM-closed one in stats and the UI.
        """
        with self._lock:
            pos = self._positions.get(symbol)
        if not pos:
            return
        
        qty = pos.get('remaining_qty', pos['qty'])
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        pnl_usd = (exit_price - entry) * qty * (1 if pos['side'] == 'LONG' else -1)
        
        closed = {
            'symbol': symbol, 'side': pos['side'],
            'entry_price': entry, 'exit_price': exit_price,
            'qty': pos['qty'],
            'remaining_qty_at_close': qty,
            'opened_at': pos['opened_at'],
            'closed_at': time.time(),
            'pnl_pct': round(pnl_pct, 4),
            'pnl_usd': round(pnl_usd, 2),
            'reason': reason,
            'reason_detail': self._build_reason_detail(
                symbol, pos, reason, round(pnl_pct, 4), is_shadow=False),
            'peak_pnl_pct': self._peak_pnl(symbol, round(pnl_pct, 4), is_shadow=False),
            'exit_decision': self._decision_snapshot(symbol),
            'ctr_open': pos.get('ctr_open'), 'rdy_open': pos.get('rdy_open'),
            'banners_open': pos.get('banners_open'), 'lv_open': pos.get('lv_open'), 'ai_src': pos.get('ai_src'), 'qm': pos.get('qm'), 'qm_trail_at': pos.get('qm_trail_at'),
            'ctr_close': self._ctr_snapshot(symbol),
            # All Manual SL/TP levels that applied during the trade (+ final) —
            # shown in the trade-history modal.
            'manual_sl_hist': list(pos.get('manual_sl_hist') or []),
            'manual_tp_hist': list(pos.get('manual_tp_hist') or []),
            'manual_sl': pos.get('manual_sl'),
            'manual_tp': pos.get('manual_tp'),
            'was_manual': bool(pos.get('was_manual')),   # trade was hand-managed
            # 15.12: хто тримав Manual SL / TP — причина «Manual SL» показує правду
            'sl_kind': sl_kind_of(pos), 'tp_src': pos.get('manual_tp_src'),
            'cab_avg_n': int(pos.get('cab_avg_n') or 0) or None,   # ➕ усереднення
            'cab_tranches': pos.get('cab_tranches') or None,
            'opened_by': pos.get('opened_by', ''),
            'partial_closes_done': pos.get('partial_closes_done', []),
            'entry_score': pos.get('entry_score'),
        }
        
        closed = merge_real_parts(closed, pos.get('real_parts'))   # ✂️ 14.12: TP-1 у підсумку угоди
        self._research_attach(closed, pos)   # 🔬 до локу: читає БД аномалій
        with self._lock:
            self._positions.pop(symbol, None)
            self._pos_state.pop(symbol, None)
            self._last_close_at[symbol] = time.time()
            closed['history'] = list(pos.get('history') or [])
            self._closed_trades.append(closed)
            if len(self._closed_trades) > CLOSED_TRADES_LIMIT:
                self._closed_trades = self._closed_trades[-CLOSED_TRADES_LIMIT:]
        self._persist_positions()
        self._persist_closed_trades()
        # Finalize in the background: fetch the exchange's real avg exit price +
        # realized PnL (net of fees), archive, then notify with the corrected
        # numbers. External closes are the worst offenders for stale prices, so
        # the notify is intentionally sent AFTER the truth fetch.
        _side = pos['side']
        def _ext_notify(c):
            _sign = '+' if c.get('pnl_pct', 0) >= 0 else ''
            print(f"[TM] 🔄 External close detected for {symbol}: "
                  f"{_sign}{c.get('pnl_pct', 0):.2f}% (gone from Bybit, reason={reason})")
            self._notify(
                # «External» стосується ЛИШЕ закриття: угоду закрито на біржі
                # (руками / ліквідація), а не ботом. Відкривав її бот.
                f"🔄 ЗАКРИТО НА БІРЖІ (не ботом): #{symbol} {_side}\n"
                f"Вхід: {self._fmt_price(c.get('entry_price'))} → "
                f"Вихід: {self._fmt_price(c.get('exit_price'))}\n"
                # 💵 Сум прибутку/збитку в Telegram НЕ пишемо (вимога 30.10) —
                # лише відсоток руху.
                f"PnL: {_sign}{c.get('pnl_pct', 0):.2f}%",
                category='trades'
            )
        self._finalize_close_async(symbol, closed, _side, pos,
                                   notify_fn=_ext_notify)
        # 🏦 14.12: реальну закрили на біржі → закриваємо й паперового близнюка
        self._close_paper_twin(symbol, exit_price, reason)
    
    def _finalize_close_async(self, symbol: str, closed: Dict, side: str,
                              pos: Dict, notify_fn=None):
        """Run the post-close bookkeeping in a BACKGROUND thread so it never
        delays the actual close (the reduce-only order was already sent) nor
        blocks the monitor loop from checking other positions' SL/TP while we
        wait for Bybit to settle the closed-PnL record.

        Order in the worker: fetch real PnL → archive → notify. The Recent
        Closed Trades table already shows the approximation instantly; this
        updates it to exchange-truth a few seconds later.
        """
        def _run():
            try:
                self._apply_exchange_close_truth(symbol, closed, side)
            except Exception as e:
                print(f"[TM] close-truth async error {symbol}: {e}")
            try:
                self._archive_closed(closed, pos, is_paper=False)
            except Exception as e:
                print(f"[TM] archive async error {symbol}: {e}")
            if notify_fn:
                try:
                    notify_fn(closed)
                except Exception as e:
                    print(f"[TM] close-notify async error {symbol}: {e}")
        threading.Thread(target=self._scoped(_run), daemon=True,
                         name=f"close-finalize-{symbol}").start()

    def _apply_exchange_close_truth(self, symbol: str, closed: Dict,
                                    side: str, attempts: int = 5) -> bool:
        """Overwrite a just-recorded closed trade with the REAL figures from
        Bybit's closed-PnL endpoint: actual avg entry/exit price and realized
        PnL (already net of trading fees + funding). Replaces our own
        last-price-based approximation so the UI/stats match the exchange exactly.

        `closed` is the dict already appended to self._closed_trades — we mutate
        it in place and re-persist. Returns True if real data was applied.

        Bybit settles the closed-PnL record a beat after the reduce-only fill,
        so we retry a few times with a short backoff. On total failure we keep
        our approximation (clearly better than nothing) and flag it.
        """
        if not self.bybit or not hasattr(self.bybit, 'get_closed_pnl'):
            closed['pnl_source'] = 'approx'
            return False

        # ВСІ записи біржі по ЦІЙ угоді (часткові закриття TP-1 + фінальне), а не
        # один «найближчий за кількістю»: інакше результат часткових виходів
        # губився і в таблиці стояв PnL лише останнього шматка.
        summary = None
        for attempt in range(attempts):  # ~0.6 + 1.2 + 1.8 + 2.4 ≈ 6s worst case
            recs = self.bybit.get_closed_pnl(symbol, limit=50)
            summary = exchange_close_summary(
                recs, side, closed.get('opened_at'), closed.get('closed_at'),
                expected_qty=closed.get('qty'))
            if summary:
                break
            if attempt < attempts - 1:
                time.sleep(0.6 * (attempt + 1))

        if not summary:
            # Запис біржі ще не зʼявився — чесно «очікуємо», а НЕ мовчки
            # лишаємо розрахунок бота як остаточний: фоновий ресинк дотягне.
            with self._lock:
                closed['pnl_source'] = 'pending'
                closed['exch_tries'] = int(closed.get('exch_tries') or 0) + 1
                closed['exch_try_at'] = time.time()
            self._persist_closed_trades()
            _n = closed['exch_tries']
            if _n <= 2 or _n % 30 == 0:   # без флуду: ресинк іде щохвилини
                print(f"[TM] ⏳ closed-PnL not yet on Bybit for {symbol} "
                      f"(спроба {_n}, отримано записів: {len(recs or [])}); will resync")
            return False

        with self._lock:
            closed['entry_price'] = summary['entry_price']
            closed['exit_price'] = summary['exit_price']
            closed['qty'] = summary['qty']
            closed['pnl_usd'] = round(summary['pnl_usd'], 4)
            closed['pnl_pct'] = round(summary['pnl_pct'], 4)
            closed['pnl_source'] = 'exchange'
            closed['exchange'] = summary
            closed['exchange_order_id'] = summary.get('order_id')
            closed.pop('exch_try_at', None)
        self._persist_closed_trades()
        print(f"[TM] ✅ Exchange truth for {symbol}: entry={summary['entry_price']} "
              f"exit={summary['exit_price']} realizedPnL=${summary['pnl_usd']:.4f} "
              f"({summary['pnl_pct']:+.2f}%, записів {summary['parts']})")
        return True

    EXCH_RESYNC_MAX_AGE = 3 * 86400   # дотягуємо запис біржі до 3 діб
    EXCH_RESYNC_GAP = 60.0            # одна спроба на угоду раз на хвилину

    def _resync_exchange_closes_bg(self):
        """Фоново дотягнути факт біржі для закритих угод у стані 'pending' /
        'approx' (Bybit ще не віддав запис або фетч падав). Окремий потік —
        монітор виходів мережею не блокуємо; одночасно лише один прохід."""
        if getattr(self, '_exch_resync_busy', False):
            return
        now = time.time()
        with self._lock:
            # Будь-яка НЕ звірена угода: 'pending'/'approx' І записи БЕЗ поля
            # (стара версія ставила 'approx' лише в памʼяті й не персистила →
            # після рестарту поле зникало; UI показував ⏳, а ресинк їх не брав).
            todo = [c for c in self._closed_trades
                    if c.get('pnl_source') != 'exchange'
                    and now - float(c.get('closed_at') or 0) <= self.EXCH_RESYNC_MAX_AGE
                    and now - float(c.get('exch_try_at') or 0) >= self.EXCH_RESYNC_GAP]
            # Найсвіжіші першими: старі незвірені не мають блокувати нові.
            todo.sort(key=lambda c: -float(c.get('closed_at') or 0))
        if not todo:
            return
        self._exch_resync_busy = True

        def _run():
            try:
                for c in todo[:10]:
                    try:
                        if self._apply_exchange_close_truth(
                                c['symbol'], c, c.get('side'), attempts=1):
                            self._archive_update(c)
                    except Exception as e:
                        print(f"[TM] exchange resync {c.get('symbol')}: {e}")
            finally:
                self._exch_resync_busy = False
        threading.Thread(target=self._scoped(_run), daemon=True, name='exch-close-resync').start()

    def _archive_update(self, closed: Dict):
        """Переписати в постійному архіві рядок угоди фактом біржі (ресинк
        приходить ПІСЛЯ того, як рядок уже записано розрахунком бота)."""
        if not self.db or not hasattr(self.db, 'update_archive_trade'):
            return
        try:
            self.db.update_archive_trade(closed, is_paper=False)
        except Exception as e:
            print(f"[TM] archive update error: {e}")

    def _adopt_external_position(self, bybit_pos: Dict) -> bool:
        """Adopt a position that exists on Bybit but not in TM's view.

        Happens in three scenarios:
          1. User opened a position MANUALLY on Bybit while TM is running
          2. Position pre-existed from before TM was activated
          3. TM was restarted/redeployed; DB lost the position dict but
             the actual exchange position survived
        
        We treat the live exchange state as the source of truth. The
        adopted position dict mirrors _new_position's shape so all monitor
        logic (HTF flip, Reverse SMC, BOS partials, trailing, BE, manual
        SL/TP, force close) works the same.
        
        IMPORTANT: we DON'T auto-set strategy SL/TP on Bybit for adopted
        positions. The user opened it themselves; their SL/TP (if any)
        is preserved. TM monitors whatever levels Bybit returns. If user
        wants TM-managed SL/TP, they can flip the position into manual
        mode and set Manual SL/Manual TP via the UI.
        
        Returns True if adopted, False if rejected (validation failure).
        """
        symbol = bybit_pos.get('symbol')
        if not symbol:
            return False
        # Bybit returns side as 'Buy'/'Sell'; TM internally uses LONG/SHORT
        bybit_side = bybit_pos.get('side', '')
        if bybit_side == 'Buy':
            side = 'LONG'
        elif bybit_side == 'Sell':
            side = 'SHORT'
        else:
            print(f"[TM] adopt skipped for {symbol}: unknown side '{bybit_side}'")
            return False
        
        entry_price = float(bybit_pos.get('entry_price') or 0)
        qty = float(bybit_pos.get('size') or 0)
        if entry_price <= 0 or qty <= 0:
            print(f"[TM] adopt skipped for {symbol}: invalid entry/qty "
                  f"({entry_price}, {qty})")
            return False
        
        sl_price = bybit_pos.get('stop_loss') or None
        tp_price = bybit_pos.get('take_profit') or None
        # Bybit returns 0.0 for unset SL/TP — normalize to None
        if sl_price is not None and float(sl_price) <= 0:
            sl_price = None
        if tp_price is not None and float(tp_price) <= 0:
            tp_price = None
        
        # Build position dict with opened_by='external' marker.
        # opened_at = now: we don't have real open-time from Bybit's
        # current-positions API. Time-stop will count from adoption, which
        # is the safest behavior (avoids accidental immediate exit).
        pos = _new_position(
            symbol=symbol, side=side,
            entry_price=entry_price, qty=qty,
            sl_price=sl_price, tp_price=tp_price,
            order_id='',                # we don't have the original order id
            opened_by='external',
        )
        # Mark as adopted so UI can show a badge and analytics can
        # distinguish this trade's outcome from TM-initiated trades.
        pos['external'] = True
        pos['ff_score_open'] = self._ff_score_snapshot(symbol)
        pos['ff_setup_open'] = self._ff_setup_snapshot(symbol)   # 🎯 SMC-готовність на вході
        pos['ff_mm_open'] = self._ff_mm_snapshot(symbol)
        pos['ctr_open'] = self._ctr_snapshot(symbol)

        with self._lock:
            self._positions[symbol] = pos
            self._pos_state[symbol] = self._fresh_pos_state()
        self._persist_positions()
        
        sl_disp = f"SL=${sl_price}" if sl_price else "no SL"
        tp_disp = f"TP=${tp_price}" if tp_price else "no TP"
        print(f"[TM] 🔄 Adopted external position {symbol} {side} "
              f"@ ${entry_price} qty={qty} ({sl_disp}, {tp_disp})")
        try:
            self._notify(
                f"🔄 Позицію відкрито НЕ ботом — взято під облік\n"
                f"#{symbol} {side} @ {self._fmt_price(entry_price)}\n"
                f"qty: {qty} · {sl_disp} · {tp_disp}\n"
                f"Далі виходами керує бот.",
                category='trades'
            )
        except Exception:
            pass
        return True
    
    # 🛡 Масове зникнення позицій закриваємо лише після N чистих фетчів поспіль
    # і не раніше ніж за T секунд від першого (кейс 27.10).
    MASS_CLOSE_CONFIRM_FETCHES = 3
    MASS_CLOSE_CONFIRM_SEC = 20.0

    @classmethod
    def mass_close_confirmed(cls, streaks, now) -> bool:
        """ЧИСТА: чи підтверджено масове зникнення. `streaks` — для кожного
        зниклого символу (к-сть чистих фетчів поспіль, час першого) або None.
        Підтверджено, коли КОЖЕН символ зник ≥ N фетчів і ≥ T секунд."""
        if not streaks:
            return False
        for st in streaks:
            if not st:
                return False
            c, t0 = st
            if c < cls.MASS_CLOSE_CONFIRM_FETCHES or (now - t0) < cls.MASS_CLOSE_CONFIRM_SEC:
                return False
        return True

    def _reconcile_with_bybit(self) -> Dict:
        """Sync TM's view of open positions with what actually exists on
        Bybit. Two-way reconciliation:
        
          - For each Bybit position not in self._positions → ADOPT it
            (call _adopt_external_position). TM starts managing it.
          - For each self._positions entry not on Bybit → it was closed
            externally; call _close_externally to update bookkeeping.
        
        Runs regardless of the enabled toggle. The toggle only controls
        whether NEW trades are accepted (see on_signal / _open_position).
        Existing positions must always be loaded, synced and managed — when
        disabled we simply stop opening new trades, everything else works as
        usual. Runs only if bybit connector is configured with API key.

        Returns a summary dict for logging/diagnostics.
        """
        if not self.bybit:
            return {'skipped': True, 'reason': 'no bybit connector'}
        try:
            # Use the checked variant so we can tell a real "no positions"
            # apart from an API error / partial page. On error we must NOT
            # treat missing symbols as external closes.
            if hasattr(self.bybit, 'get_positions_checked'):
                live, ok = self.bybit.get_positions_checked()
            else:
                live, ok = (self.bybit.get_positions() or []), True
        except Exception as e:
            print(f"[TM] Reconcile fetch error: {e}")
            return {'error': str(e)}

        if not ok:
            # Exchange returned an error/partial response. Adopting is safe
            # (only adds), but closing on a bad fetch is what caused the
            # phantom external_close storm. Skip the close pass entirely.
            print("[TM] Reconcile: skipped close pass (Bybit fetch not ok)")
        
        live_by_symbol = {p['symbol']: p for p in live if p.get('symbol')}

        # Cache the exchange-truth snapshot so get_state() can render the open
        # positions exactly as they are on Bybit (only when the fetch was clean
        # — a partial page must not wipe the cache to empty).
        if ok:
            self._live_positions = live_by_symbol
            self._live_positions_at = time.time()

        with self._lock:
            tm_symbols = set(self._positions.keys())
        live_symbols = set(live_by_symbol.keys())
        
        adopted = []
        closed_externally = []
        
        # 1. Adopt positions present on Bybit but not in TM
        for sym in live_symbols - tm_symbols:
            # 🔒 Бот сам щойно відкрив цю монету (ордер пішов, запис у книгу ще
            # не встиг) — це НЕ зовнішня позиція (кейс ORDIUSDT 29.10).
            if self._is_opening(sym):
                continue
            if self._adopt_external_position(live_by_symbol[sym]):
                adopted.append(sym)
        
        # 2. Detect external closes: in TM but not on Bybit.
        #    ONLY when the fetch was clean — a partial/error page must never
        #    trigger closes (root cause of the phantom-close storm).
        to_close = tm_symbols - live_symbols
        # 🛡 МАСОВЕ зникнення (≥5 і ≥50% книги) — або поганий фетч, або людина
        # закрила все на біржі (кейс 27.10). РАНІШЕ такий тік просто
        # пропускався — і НАЗАВЖДИ, бо наступні чисті фетчі давали ту саму
        # картину: угоди, закриті на біржі, бот відслідковував вічно. Тепер
        # закриваємо, коли зникнення ПІДТВЕРДИЛИ кілька чистих фетчів поспіль
        # (`mass_close_confirmed`); поганий фетч до цього не доживає.
        if ok:
            streak = getattr(self, '_missing_streak', None)
            if streak is None:
                streak = self._missing_streak = {}
            now = time.time()
            for sym in list(streak):
                if sym not in to_close:
                    streak.pop(sym, None)
            for sym in to_close:
                c, t0 = streak.get(sym, (0, now))
                streak[sym] = (c + 1, t0)
        if ok and to_close and tm_symbols:
            share = len(to_close) / len(tm_symbols)
            if len(to_close) >= 5 and share >= 0.5:
                if self.mass_close_confirmed(
                        [self._missing_streak.get(s) for s in to_close],
                        time.time()):
                    print(f"[TM] Reconcile: масове закриття {len(to_close)}/"
                          f"{len(tm_symbols)} ПІДТВЕРДЖЕНО — закриваємо")
                    try:
                        from detection.activity_log import log_activity
                        log_activity('—', 'closed',
                                     f'🔄 Bybit: {len(to_close)} з {len(tm_symbols)} '
                                     f'реальних позицій закрито на біржі — '
                                     f'підтверджено {self.MASS_CLOSE_CONFIRM_FETCHES} '
                                     f'чистими відповідями поспіль, знімаємо з обліку: '
                                     f'{", ".join(sorted(to_close))}', source='TM')
                    except Exception:
                        pass
                else:
                    print(f"[TM] Reconcile: масове зникнення {len(to_close)}/"
                          f"{len(tm_symbols)} ({share:.0%}) — чекаю підтвердження. "
                          f"Symbols: {sorted(to_close)}")
                    ok = False  # suppress the close pass this tick
        if ok:
            for sym in to_close:
                # Use current price as the best-available exit price. Bybit
                # doesn't expose historical fill price for already-closed
                # positions via REST in a stable way.
                exit_price = self._get_current_price(sym)
                if exit_price is None:
                    # Fall back to the position's entry price so PnL=0 rather
                    # than a wild number. Better to be conservative.
                    with self._lock:
                        pos = self._positions.get(sym)
                    exit_price = pos['entry_price'] if pos else 0
                if exit_price > 0:
                    self._close_externally(sym, exit_price, reason='external_close')
                    closed_externally.append(sym)
        
        if adopted or closed_externally:
            print(f"[TM] Reconcile: adopted={adopted}, "
                  f"closed_externally={closed_externally}")
        return {
            'adopted': adopted,
            'closed_externally': closed_externally,
            'tm_count': len(tm_symbols),
            'live_count': len(live_symbols),
        }
    
    @staticmethod
    def _ff_score_snapshot(symbol: str) -> Optional[str]:
        """Fetch the Fuel Auto-Filter SCORE verdict string for `symbol` right
        now (e.g. 'STRONG HOLD 🟢▲ 79'), or None. Used to stamp a position at
        open and at close so the close recap can show the SCORE journey."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.score_snapshot(symbol) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_setup_snapshot(symbol: str) -> Optional[str]:
        """SMC-«Готовність сетапу» рядок для `symbol` ЗАРАЗ (grade_setup). Штампуємо
        на позицію при відкритті, щоб закрита угода несла «Готовність на вході» —
        для валідації грейдера (готовність ↔ результат)."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.setup_snapshot(symbol) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_exit_grade(symbol: str):
        """🚪 SMC «Готовність виходу» dict ЗАРАЗ (grade_exit) — для живої колонки."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.get_exit_grade(symbol) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_exit_snapshot(symbol: str) -> Optional[str]:
        """🚪 Компактний рядок «Готовності виходу» ЗАРАЗ — штамп на піку / закритті."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.exit_snapshot(symbol) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_exhaustion(symbol: str, side: str) -> Optional[float]:
        """Move-exhaustion % for `symbol`/`side` from the Fuel Auto-Filter
        (same value the panel shows). Used to stamp a position at open and at
        close so the close recap can show the Exhaust journey."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff._exhaustion(symbol, side) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_score_dict(symbol: str) -> Optional[Dict]:
        """Live Fuel Auto-Filter SCORE verdict dict ({score,label,color,dir,
        conflict}) for `symbol` — same shape the ⏱️ Active Timers rows carry, so
        the open-positions tables render the IDENTICAL badge."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            return ff.score_dict(symbol) if ff else None
        except Exception:
            return None

    @staticmethod
    def _ff_mm_snapshot(symbol: str) -> Optional[Dict]:
        """ММ (fuel) strength+direction snapshot for `symbol` right now:
        {'dir': 'LONG'|'SHORT'|None, 'str': int 0..100}. Stamped at open so the
        reason detail can show the ММ value at the moment the trade opened."""
        try:
            from detection.fuel_filter import get_fuel_filter
            ff = get_fuel_filter()
            if not ff:
                return None
            m = ff.get_fuel_strength_map().get(symbol.upper())
            if not m:
                return None
            return {'dir': m.get('dir'), 'str': m.get('now')}
        except Exception:
            return None

    def _poc_snapshot(self, symbol: str, side: Optional[str],
                      price: Optional[float]) -> Optional[Dict]:
        """⚪ POC (Volume Profile) знімок НА МОМЕНТ ВХОДУ — те саме, що показує
        панель POC: рівень POC, різниця ціна↔POC (%), доцільний напрямок,
        межі зони вартості, джерело. Фіксоване вікно 3д, TF 1H, ринок SPOT
        (авто-фолбек на Bybit). Стамп на позицію → зберігається в архів угоди."""
        try:
            from detection.volume_profile import compute_poc, price_vs_poc
            r = compute_poc(symbol, hours=72, bins=150, interval='1h', market='spot')
            if not r or not r.get('ok') or r.get('poc') is None:
                return None
            poc = float(r['poc'])
            px = float(price) if price else None
            v = price_vs_poc(poc, px, side) if px else {}
            fav = None
            if px:
                fav = 'LONG' if px < poc else ('SHORT' if px > poc else None)
            return {
                'poc': poc, 'vah': r.get('vah'), 'val': r.get('val'),
                'price': px, 'dist_pct': v.get('dist_pct'), 'fav_dir': fav,
                'ok_for_side': (v.get('ok') if side else None),
                'exchange': r.get('exchange'), 'market': r.get('market'),
                'tf': '1h', 'window_days': 3,
                'price_low': r.get('price_low'), 'price_high': r.get('price_high'),
            }
        except Exception as e:
            print(f"[TM] POC snapshot error {symbol}: {e}")
            return None

    @staticmethod
    def _decision_text(decision: Optional[Dict]) -> str:
        """«SHORT 74% сильний» — компактний текст вердикту Decision Center
        (той самий показник, що на панелі/скріні). Порожньо, якщо немає даних."""
        if not decision:
            return ''
        rec = decision.get('recommended')
        vw = {'good': 'сильний', 'marginal': 'помірний', 'poor': 'слабкий'}
        word = vw.get(decision.get('verdict'), '')
        try:
            if rec == 'LONG':
                pct = round(float(decision.get('prob_long') or 0) * 100)
            elif rec == 'SHORT':
                pct = round(float(decision.get('prob_short') or 0) * 100)
            else:
                pct = round(max(float(decision.get('prob_long') or 0),
                                float(decision.get('prob_short') or 0)) * 100)
        except (TypeError, ValueError):
            pct = 0
        icon = '🟢' if rec == 'LONG' else ('🔴' if rec == 'SHORT' else '⚖️')
        rec_txt = rec if rec in ('LONG', 'SHORT') else 'WAIT'
        return f"🧠 {icon} {rec_txt} {pct}%{(' ' + word) if word else ''}".strip()

    def _poc_text(self, p: Optional[Dict]) -> str:
        """«⚪ POC 0.69122 · ціна↔POC −2.33% → краще LONG» — компактний текст
        знімка POC для хронології. Порожньо, якщо немає даних."""
        if not p or p.get('poc') is None:
            return ''
        try:
            poc_s = self._fmt_price(float(p['poc']))
        except Exception:
            poc_s = f"{p['poc']}"
        dist = p.get('dist_pct')
        if dist is not None:
            dtxt = f"{'+' if dist >= 0 else '−'}{abs(dist):.2f}%"
        else:
            dtxt = '—'
        fav = p.get('fav_dir')
        favtxt = f" → краще {fav}" if fav in ('LONG', 'SHORT') else ''
        ex = 'Bybit' if p.get('exchange') == 'bybit' else 'Binance'
        return f"⚪ POC {poc_s} · ціна↔POC {dtxt}{favtxt} ({ex})"

    def _entry_info_text(self, symbol: str, is_paper: bool = False) -> str:
        """Зведений рядок «показників на вході» для ХРОНОЛОГІЇ (activity_log):
        вердикт напрямку (Decision Center) + знімок POC. Читає вже застампленої
        позиції (entry_score + entry_poc). Повертає '' якщо нема чого показати."""
        try:
            book = self._shadow_positions if is_paper else self._positions
            with self._lock:
                pos = dict(book.get(symbol) or {})
            parts = []
            dt = self._decision_text(pos.get('entry_score'))
            if dt:
                parts.append(dt)
            pt = self._poc_text(pos.get('entry_poc'))
            if pt:
                parts.append(pt)
            return ' · '.join(parts)
        except Exception:
            return ''

    @staticmethod
    def _ctr_snapshot(symbol: str) -> Optional[Dict]:
        """⚡ CTR state snapshot for `symbol` right now: {'stc','last_dir',
        'age_bars','zone'}. Stamped at OPEN and at CLOSE so the trade-history
        modal can show the CTR entry-gate reading at both moments."""
        try:
            from detection.forecast_engine import get_forecast_engine
            fe = get_forecast_engine()
            if not fe:
                return None
            c = (fe.get(symbol.upper()) or {}).get('ctr') or {}
            stc = c.get('stc')
            if stc is None:
                return None
            zone = 'OB' if stc >= 75 else ('OS' if stc <= 25 else 'MID')
            _age = c.get('last_signal_age_bars')
            return {'stc': stc, 'last_dir': c.get('last_dir'),
                    # both keys so the modal (last_signal_age_bars, like the chart
                    # badge / queue cell) and legacy readers (age_bars) both work.
                    'age_bars': _age, 'last_signal_age_bars': _age,
                    'tf': c.get('tf'), 'zone': zone}
        except Exception:
            return None

    def _decision_snapshot(self, symbol: str):
        """Decision-Center snapshot dict for `symbol` right now (headline,
        recommended, verdict…). Stamped at close (exit_decision) and computed
        live when viewing an open trade. Uses the SAME compute_decision as the
        ENTRY snapshot (entry_score) so вхід/вихід read identically — the old
        compute_bias(...)['decision'] path returned nothing (no such key), which
        left the «на виході» line blank. Heavy — call ONCE per close / per view,
        never in a loop."""
        try:
            price = self._get_current_price(symbol)
            if not price:
                return None
            return self.compute_decision(symbol, price)
        except Exception:
            return None

    @staticmethod
    def _mm_band_word(strength) -> str:
        """ММ market-maker-pressure band label (same bands as the UI): 0–10
        рівновага, 10–30 легкий, 30–60 помірний, 60–85 сильний, 85+ потужний
        тиск."""
        try:
            s = float(strength)
        except (TypeError, ValueError):
            return ''
        if s < 10:
            return 'рівновага'
        if s < 30:
            return 'легкий тиск'
        if s < 60:
            return 'помірний тиск'
        if s < 85:
            return 'сильний тиск'
        return 'потужний тиск'

    def _build_reason_detail(self, symbol: str, pos: Dict, reason: str,
                             pnl_pct: float, is_shadow: bool = False) -> str:
        """Compose a human-readable, information-rich close reason.

        Keeps the short `reason` code intact for stats/grouping; this is a
        separate descriptive string for the UI. Includes: a plain-language
        detail of WHY it closed, trade duration, peak/MFE (best unrealised
        PnL reached), and the SMC context (bias/zone + hold score) at close.
        """
        parts = []

        # 1. Plain-language detail of the trigger
        detail_map = {
            'stop_loss': 'Спрацював стоп-лосс',
            'take_profit': 'Досягнуто тейк-профіт',
            'trailing_stop': 'Трейлінг-стоп від піку',
            'bot_sl': '🤖 Бот-софт стоп-лосс (−%)',
            'bot_tp_trail': '🤖 Бот-софт трейлінг тейк-профіт (відкат від піку)',
            'time_stop': 'Закрито за часом (time-stop)',
            'htf_flip': 'HTF bias розвернувся проти позиції',
            'reverse_smc': 'SMC-структура розвернулась (CHoCH проти)',
            'ctr_reversal_after_peak': '🔄 Розворот після піку (CTR + підтвердження)',
            'reverse_signal': 'Протилежний сигнал входу',
            'mirror_close': '🪞 Дзеркало: бот закрив угоду',
            'forecast_1h_confluence': '1H прогноз проти позиції',
            'opposite_ob_exit': "З'явився НОВИЙ протилежний Order Block "
                                "(новіший за той, що був на вході)",
            'external_close': 'Закрито поза ботом (на біржі)',
            'auto_gate_wait': 'Закрито авто-гейтом по WAIT (немає вирівнювання ТФ)',
            'mm_below_min': 'ММ впало нижче порога закриття',
            'btc_flip': 'Банер ₿ BTCUSDT розвернувся проти позиції',
            'fuel_flipped': 'ММ розвернулось у протилежний бік',
            'fuel_faded': 'ММ згасло (втратило напрямок)',
            'potential_reached': 'Досягнуто виснаженість руху',
            'wait_verdict': 'Перехід у WAIT',
            'manual': 'Закрито вручну',
            'forecast_1h_exit': '🔮 Forecast 1H розвернувся проти позиції',
            'forecast_4h_exit': '🔮 Forecast 4H розвернувся проти позиції',
            'decision_exit': '🧠 Decision Center рекомендує протилежне',
            'mm_flat_exit': '🧮 VSV LiQ втратив напрямок (⚖ рівновага)',
            # ⚠️ РОЗВОРОТ — ОКРЕМА причина, а не «рівновага»: це різні події і
            # різні рішення (миготіння біля нуля проти зустрічного тиску).
            'mm_against_exit': '🧮 VSV LiQ РОЗВЕРНУВСЯ ПРОТИ позиції',
            'sbr_exit': '🔔 Протилежний сигнал VSV-SBR після входу',
            'sbr_trail_exit': '🔔⏳ VSV-SBR проти: ціна не продовжила угоду (трейл від ціни сигналу)',
            'spring_fired_exit': '💥 Пружина монети вистрілила після входу',
            'exh_exit': '🎯 Відкат від вершини: вихід на відкаті після сплеску «Виснаження» (угода закрита в плюсі або на підлозі прибутку)',
            'ai_trail_exit': '📈 Трейл прибутку ШІ: ціна відкотилась від піку угоди на відстань трейлу (стоп не гірший за беззбиток)',
            'ai_lock_exit': '🔒 Фіксація прибутку ШІ: після піку угоди ціна відкотилась до зафіксованої частки прибутку',
            'qm_time': '🔱 QM: вихід за часом — угода не дала ≥0.5R за відведену кількість свічок',
            'ai_exit': '🤖 Вихід ШІ: почались зворотні процеси (кілька незалежних свідчень)',
            'ai_pro_exit': '🧠 Професійний вихід ШІ: стоп/ціль плану, розворот 15m/1h, віддача прибутку або часовий стоп',
            'signal_exit_and': '🔗 AND: усі увімкнені вердикти проти позиції',
            'pilot_target': '🎯 Автопілот: ціль на графіку досягнута',
        }
        # 28.12: ЩО САМЕ спрацювало (вердикт ШІ, TF сигналу…) — передає
        # правило виходу; інакше опис коду з ЄДИНОГО довідника.
        why = str((pos or {}).get('_exit_why') or '').strip()
        base = why or _close_reasons().detail(reason) or detail_map.get(reason)
        parts.append(base or reason)

        # NB: duration / peak / ММ-at-open were removed from this text — that
        # recap now lives in the 📈 trade-history chart modal. Reason column
        # stays short: just WHY it closed.
        return ' · '.join(str(p) for p in parts if p)

    def _peak_pnl(self, symbol: str, pnl_pct: float, is_shadow: bool = False):
        """Best unrealised PnL% the trade reached (MFE), clamped to at least
        the final PnL so it never contradicts the result. Stored on close so
        the trade-history modal can show peak / give-back.

        Robust source: takes the MAX of the tracked peak, the recorded history
        samples (the SAME series the chart plots) and the final PnL. The tracked
        peak alone could drift to 0 (state reset on reconcile/restart) while the
        chart clearly showed a higher peak — deriving from samples keeps the
        header consistent with the plotted line."""
        state = (self._shadow_pos_state if is_shadow else self._pos_state).get(symbol, {})
        pos = (self._shadow_positions if is_shadow else self._positions).get(symbol) or {}
        cands = [pnl_pct]
        peak = state.get('peak_pnl_pct')
        if peak is not None:
            cands.append(peak)
        for h in (pos.get('history') or []):
            hp = h.get('pnl')
            if hp is not None:
                cands.append(hp)
        return round(max(cands), 4)

    # 🔄 Реверс: скільки разів перевіряємо біржу, що стара позиція закрилась,
    # і пауза між перевірками (разом ≈ 3с — далі нову угоду НЕ відкриваємо).
    REVERSE_FLAT_TRIES = 6
    REVERSE_FLAT_WAIT_SEC = 0.5

    @staticmethod
    def reverse_flat_state(positions, symbol: str):
        """ЧИСТА: що лишилось на біржі по монеті → [(bybit_side, size)].
        Порожній список = позицію закрито повністю."""
        S = (symbol or '').upper()
        out = []
        for p in positions or []:
            try:
                if str(p.get('symbol') or '').upper() == S and float(p.get('size') or 0) > 0:
                    out.append((p.get('side'), float(p.get('size'))))
            except (TypeError, ValueError, AttributeError):
                continue
        return out

    def _flatten_on_exchange(self, symbol: str):
        """🔄 Закрити ВСЕ, що стоїть на біржі по монеті, і ДОЧЕКАТИСЬ, поки
        біржа підтвердить нуль. → (ok, причина).

        Кількість береться з БІРЖІ, а не з книги бота (часткові закриття,
        округлення, зовнішні зміни): закриваємо рівно те, що там є.
        Біржа не відповіла / позиція лишилась → ok=False, і нову угоду
        відкривати НЕ можна: в one-way режимі зустрічний ордер не відкрив би
        нову позицію, а лише зменшив би чи перевернув стару."""
        if not getattr(self, 'bybit', None) or not hasattr(self.bybit, 'get_positions_checked'):
            return False, 'немає зʼєднання з біржею'
        last = ''
        for i in range(max(1, int(self.REVERSE_FLAT_TRIES))):
            try:
                positions, ok = self.bybit.get_positions_checked(symbol)
            except Exception as e:
                positions, ok, last = [], False, f'помилка запиту позицій: {e}'
            if ok:
                left = self.reverse_flat_state(positions, symbol)
                if not left:
                    return True, ''
                for bside, size in left:
                    try:
                        self.bybit.close_position(symbol=symbol, side=bside, qty=size)
                    except Exception as e:
                        last = f'помилка ордера закриття: {e}'
                last = last or f'на біржі ще {sum(s for _, s in left):g} шт.'
            else:
                last = last or 'біржа не віддала позиції'
            if i + 1 < self.REVERSE_FLAT_TRIES:
                time.sleep(self.REVERSE_FLAT_WAIT_SEC)
        return False, last or 'позиція на біржі не закрилась'

    def _close_position(self, symbol: str, exit_price: float, reason: str,
                        exchange_done: bool = False):
        """exchange_done=True — позицію на біржі вже закрито й ПІДТВЕРДЖЕНО
        (`_flatten_on_exchange`), тож ордер закриття вдруге не шлемо — лише
        облік угоди в боті."""
        with self._lock:
            pos = self._positions.get(symbol)
        if not pos:
            return

        # 🧬 Позначити Fuel Filter, що по монеті ЗАКРИЛАСЬ угода. Це РИСКА в часі:
        # усе, що було сигналом ДО неї, вважається відпрацьованим, і наступна
        # угода вимагатиме НОВОЇ ситуації (див. `_is_new_situation`). Ручне
        # закриття додатково чистить черги — стоячий там запис відкрив би угоду
        # наступним тіком, і це виглядало б як «угода з повітря».
        try:
            from detection.fuel_filter import get_fuel_filter
            _ff = None if self.owner_uid else get_fuel_filter()
            if _ff:
                _ff.note_trade_closed(symbol)
                if str(reason or '') == 'manual':
                    _ff.note_manual_close(symbol)
        except Exception as _e:
            print(f"[TM] fuel-filter close notify warn for {symbol}: {_e}")
        # 🧱 База Opposite OB Exit прив'язана до КОНКРЕТНОЇ угоди — після
        # закриття вона більше не діє (нова угода зафіксує свою).
        self._opp_ob_base.pop(self._exit_key(symbol, False), None)
        # ⚠️ Тротл правил виходу — ключ КНИГИ: паперова позиція по цій монеті
        # може лишатись відкритою, і її вікно перевірок стирати не можна.
        self._signal_exit_at.pop(self._exit_key(symbol, False), None)
        # 🧮 Таймер «VSV без напрямку» — символьний і СПІЛЬНИЙ для обох книг,
        # тож знімаємо його лише коли по монеті не лишилось ЖОДНОЇ позиції.
        self._mm_flat_drop_if_idle(symbol)
        # ⚠️ Чистимо стан САМЕ СВОЄЇ книги: паперова позиція по цій монеті
        # може лишатись відкритою, і її супровід стирати не можна.
        self._pilot_at.pop(self._pilot_key(symbol, False), None)
        self._pilot_state.pop(self._pilot_key(symbol, False), None)
        try:
            _fd = self._feed()
            if _fd is not None:
                _fd.forget(self._pilot_key(symbol, False))
        except Exception:
            pass
        
        bybit_side = 'Buy' if pos['side'] == 'LONG' else 'Sell'
        qty = pos.get('remaining_qty', pos['qty'])
        
        if not exchange_done and pos.get('cab_avg_n'):
            # ➕ Усереднена угода (кілька ордерів): закриваємо РІВНО те, що стоїть
            # на БІРЖІ, і чекаємо нуля — щоб по монеті нічого не лишилось
            # (округлення кількості кожного ордера книга бота не знає).
            ok_f, why_f = self._flatten_on_exchange(symbol)
            if ok_f:
                exchange_done = True
            else:
                self._notify(f"⚠️ #{symbol}: усереднену позицію не підтверджено закритою "
                             f"({why_f}) — шлю ордер закриття за книгою бота",
                             category='trades')
        if not exchange_done:
            try:
                self.bybit.close_position(symbol=symbol, side=bybit_side, qty=qty)
            except Exception as e:
                self._notify(f"⚠️ Close API error for {symbol}: {e}")

        # Calculate PnL
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        # Approximate USD PnL (qty is in coin units)
        pnl_usd = (exit_price - entry) * qty * (1 if pos['side'] == 'LONG' else -1)
        try:
            from detection.activity_log import log_activity
            _mh = self._fmt_manual_hist(pos)
            _obl = _pretty_ob(pos.get('opened_by') or '')
            log_activity(symbol, 'closed',
                         f'{self._close_label(reason, pos)} · PnL {pnl_pct:+.2f}%'
                         + (f' · {_obl}' if _obl else '')
                         + (f' · {_mh}' if _mh else ''),
                         side=pos['side'], source='TM',
                         extra={'manual_sl_hist': list(pos.get('manual_sl_hist') or []),
                                'manual_tp_hist': list(pos.get('manual_tp_hist') or [])})
        except Exception:
            pass

        closed = {
            'symbol': symbol,
            'side': pos['side'],
            'entry_price': entry,
            'exit_price': exit_price,
            'qty': pos['qty'],
            'remaining_qty_at_close': qty,
            'opened_at': pos['opened_at'],
            'closed_at': time.time(),
            'pnl_pct': round(pnl_pct, 4),
            'pnl_usd': round(pnl_usd, 2),
            'reason': reason,
            'reason_detail': self._build_reason_detail(
                symbol, pos, reason, round(pnl_pct, 4), is_shadow=False),
            'peak_pnl_pct': self._peak_pnl(symbol, round(pnl_pct, 4), is_shadow=False),
            'exit_decision': self._decision_snapshot(symbol),
            'ctr_open': pos.get('ctr_open'), 'rdy_open': pos.get('rdy_open'),
            'banners_open': pos.get('banners_open'), 'lv_open': pos.get('lv_open'), 'ai_src': pos.get('ai_src'), 'qm': pos.get('qm'), 'qm_trail_at': pos.get('qm_trail_at'),
            'ctr_close': self._ctr_snapshot(symbol),
            # All Manual SL/TP levels that applied during the trade (+ final) —
            # shown in the trade-history modal.
            'manual_sl_hist': list(pos.get('manual_sl_hist') or []),
            'manual_tp_hist': list(pos.get('manual_tp_hist') or []),
            'manual_sl': pos.get('manual_sl'),
            'manual_tp': pos.get('manual_tp'),
            'was_manual': bool(pos.get('was_manual')),   # trade was hand-managed
            # 15.12: хто тримав Manual SL / TP — причина «Manual SL» показує правду
            'sl_kind': sl_kind_of(pos), 'tp_src': pos.get('manual_tp_src'),
            'cab_avg_n': int(pos.get('cab_avg_n') or 0) or None,   # ➕ усереднення
            'cab_tranches': pos.get('cab_tranches') or None,
            'opened_by': pos.get('opened_by', ''),
            'partial_closes_done': pos.get('partial_closes_done', []),
            # Carry the entry-side advisory snapshot into the closed record
            # so we can correlate "what the bot thought at open" with
            # "how the trade actually went". Critical for tuning weights
            # and validating whether Entry Score has predictive value.
            'entry_score': pos.get('entry_score'),
            # 🔬 Calibration fields (from the FF Q2 engine + monitors).
            'mae_pnl_pct': pos.get('mae_pnl_pct'),
            'ff_entry_score': pos.get('ff_entry_score'),
            'ff_queue_wait_sec': pos.get('ff_queue_wait_sec'),
            'ff_ctr_at_signal': pos.get('ff_ctr_at_signal'),
            'ff_ctr_at_open': pos.get('ff_ctr_at_open'),
            'ff_kind': pos.get('ff_kind'),
            # Mature Decision Center at open (for the entry-model comparison).
            'ff_dec_score': pos.get('ff_dec_score'),
            'ff_dec_reco': pos.get('ff_dec_reco'),
            'ff_dec_verdict': pos.get('ff_dec_verdict'),
            # Multi-TF CTR confluence at open (record-only, for validation).
            'ff_ctr_mtf_align': pos.get('ff_ctr_mtf_align'),
            'ff_ctr_mtf_trend': pos.get('ff_ctr_mtf_trend'),
            'ff_ctr_mtf_timing': pos.get('ff_ctr_mtf_timing'),
            # ₿ session at open — to validate opening during a ₿ pause.
            'ff_btc_at_open': pos.get('ff_btc_at_open'),
            'ff_btc_paused_at_open': pos.get('ff_btc_paused_at_open'),
            # 🎯 SMC entry «Готовність» at open + 🚪 exit «Готовність виходу»: at the
            # PnL PEAK (що радник пропонував у найкращий момент виходу) і at close.
            # Для діагностики: «на піку радник казав X% ↔ реальний результат».
            'ff_setup_open': pos.get('ff_setup_open'),
            'ff_exit_at_peak': pos.get('ff_exit_at_peak'),
            'ff_exit_peak_pnl': pos.get('ff_exit_peak_pnl'),
            'ff_exit_close': self._ff_exit_snapshot(symbol),
        }

        closed = merge_real_parts(closed, pos.get('real_parts'))   # ✂️ 14.12: TP-1 у підсумку угоди
        self._research_attach(closed, pos)   # 🔬 до локу: читає БД аномалій
        with self._lock:
            self._positions.pop(symbol, None)
            self._pos_state.pop(symbol, None)
            self._last_close_at[symbol] = time.time()
            closed['history'] = list(pos.get('history') or [])
            self._closed_trades.append(closed)
            if len(self._closed_trades) > CLOSED_TRADES_LIMIT:
                self._closed_trades = self._closed_trades[-CLOSED_TRADES_LIMIT:]
        self._persist_positions()
        self._persist_closed_trades()
        # The reduce-only close order already went out above — finalize in the
        # background (real-PnL fetch + archive + notify) so it NEVER delays the
        # close or stalls the monitor loop. The table shows the approximation
        # instantly, then updates to exchange-truth when the record settles.
        self._finalize_close_async(symbol, closed, pos['side'], pos,
                                   notify_fn=self._notify_close)
        # 🏦 14.12: реальна закрилась → закриваємо й паперового близнюка
        self._close_paper_twin(symbol, exit_price, reason)

    def _partial_close(self, symbol: str, pct: float, exit_price: float, reason: str):
        """Close a percentage of remaining qty."""
        with self._lock:
            pos = self._positions.get(symbol)
        if not pos:
            return
        
        remaining = pos.get('remaining_qty', pos['qty'])
        # 10.12: біржа приймає лише цілу к-сть лотів (qtyStep) — інакше «Qty invalid»
        # і часткового закриття НЕ буде; залишок < мінімуму → закриваємо весь.
        _step, _mn = self._paper_lot(symbol)
        sp = paper_part_split(float(remaining or 0), 1.0, pct, _step, _mn)
        if sp['skip']:
            print(f"[TM] Partial close {symbol}: {pct:g}% < min lot — skipped")
            return
        if sp['all']:
            self._close_position(symbol, exit_price, reason=reason)
            return
        close_qty = sp['close_coins']
        if close_qty <= 0:
            return

        bybit_side = 'Buy' if pos['side'] == 'LONG' else 'Sell'
        try:
            self.bybit.close_position(symbol=symbol, side=bybit_side, qty=close_qty)
        except Exception as e:
            print(f"[TM] Partial close error for {symbol}: {e}")
            return
        
        new_remaining = remaining - close_qty
        _rp = real_part_row(pos['side'], pos['entry_price'], close_qty, exit_price, pct, reason=reason)
        with self._lock:
            pos['remaining_qty'] = new_remaining
            if _rp:
                pos.setdefault('real_parts', []).append(_rp)   # ✂️ 14.12: у закриті угоди і P&L
        self._persist_positions()
        if _rp:
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'closed',
                             f'✂️ частина {pct:g}% ({_rp["coins"]:g} монет) @ {self._fmt_price(exit_price)} · '
                             f'рух {_rp["move_pct"]:+.2f}% · реалізовано ≈{_rp["net_usd"]:+.2f}$ '
                             f'(брутто {_rp["gross_usd"]:+.2f}$ − комісія ≈{_rp["fee_usd"]:.2f}$) · '
                             f'залишок {new_remaining:g}', side=pos['side'], source='TM',
                             extra={'reason': reason, 'part': _rp})
            except Exception:
                pass
        
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        
        side_icon = '🟢' if pos['side'] == 'LONG' else '🔴'
        # 📨 У ГРУПОВИЙ ТОПІК, а не в особистий бот: без `category` `_notify`
        # шле адміну в приват, який зарезервований під службові повідомлення.
        # І КОРОТКО — це рутинна подія, розписувати її на шість рядків нема за що.
        self._notify(
            f"✂️ {side_icon} <b>#{symbol}</b> −{pct:.0f}% · "
            f"{self._fmt_price(exit_price)} · {pnl_pct:+.2f}%",
            category='trades')
    
    def _partial_close_shadow(self, symbol: str, pct: float,
                              exit_price: float, reason: str):
        """Paper-trading mirror of _partial_close. No Bybit calls — purely
        book-keeping so shadow positions go through the same BOS-N partial
        lifecycle as real ones.
        
        Behaviour:
          - Reduces shadow_position.remaining_qty by `pct`%
          - Logs a `[TEST] Partial close` Telegram message
          - Does NOT create a separate closed_trade entry (that only happens
            when remaining_qty hits 0; mirrors real-side behavior).
          - When remaining_qty drops below 0.001 (effectively 0), we treat
            the position as fully closed via _close_shadow with the same reason.
        """
        with self._lock:
            pos = self._shadow_positions.get(symbol)
        if not pos:
            return
        
        remaining = float(pos.get('remaining_qty', 1.0) or 0)   # частка ВІД ПОЧАТКОВОЇ к-сті
        _psz = self._paper_size_of(pos)
        # 10.12: ЯК НА БІРЖІ — закривається ціла к-сть лотів; дрібна частина, яку
        # біржа не прийняла б, не закривається; залишок < мінімуму → закривається весь.
        try:
            _tot = float((_psz or {}).get('qty') or 0)
        except (TypeError, ValueError):
            _tot = 0.0
        if _tot > 0:
            step, mn = self._paper_lot(symbol)
            sp = paper_part_split(_tot, remaining, pct, step, mn)
        else:
            cf = remaining * (pct / 100.0)
            sp = {'close_frac': cf, 'close_coins': 0.0, 'all': remaining - cf < 0.001, 'skip': cf <= 0}
        if sp['skip']:
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'closed',
                             f'🧪 часткове закриття {pct:g}% НЕ виконано: к-сть менша за мінімальний '
                             f'ордер біржі (лот) — позиція лишається цілою', side=pos.get('side'),
                             source='TM', extra={'is_shadow': True, 'reason': reason})
            except Exception:
                pass
            return
        if sp['all']:
            # Ця «частина» насправді закриває весь залишок
            self._close_shadow(symbol, exit_price, reason=reason)
            return
        close_qty = sp['close_frac']
        new_remaining = remaining - close_qty

        # 🧪 Як на біржі: частина фіксує брутто й платить комісію виходу саме зараз.
        part = None
        with self._lock:
            if _psz:
                try:
                    _q = float(_psz.get('qty') or 0) * close_qty
                    _e = float(pos['entry_price']); _x = float(exit_price)
                    _dm = 1.0 if pos['side'] == 'LONG' else -1.0
                    _g = _q * (_x - _e) * _dm
                    _f = _q * _x * fee_pct_sane(_psz.get('fee_pct') or 0) / 100.0
                    pos['paper_part_usd'] = float(pos.get('paper_part_usd') or 0) + _g
                    pos['paper_part_fees'] = float(pos.get('paper_part_fees') or 0) + _f
                    part = {'t': time.time(), 'px': _x, 'pct': round(pct, 2),
                            'frac': round(close_qty, 6), 'coins': round(_q, 10),
                            'gross_usd': round(_g, 4), 'fee_usd': round(_f, 4),
                            'net_usd': round(_g - _f, 4), 'reason': reason,
                            'margin_free_usd': round(_q * _e / max(1.0, float(_psz.get('lev') or 1)), 4)}
                    pos.setdefault('paper_parts', []).append(part)
                except (TypeError, ValueError, KeyError):
                    part = None
            pos['remaining_qty'] = new_remaining
        self._persist_shadow_positions()

        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        # 🧾 Лог: рівно те, що зробила б біржа — скільки закрито (лоти), реалізований
        # PnL частини (брутто − комісія виходу), скільки маржі звільнено, що лишилось.
        if part:
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'closed',
                             f'🧪 ✂️ частина {pct:g}% ({part["coins"]:g} монет) @ {self._fmt_price(exit_price)} · '
                             f'рух {pnl_pct:+.2f}% · реалізовано {part["net_usd"]:+.2f}$ '
                             f'(брутто {part["gross_usd"]:+.2f}$ − комісія {part["fee_usd"]:.2f}$) · '
                             f'маржа звільнено {part["margin_free_usd"]:.2f}$ · залишок {new_remaining * 100:.0f}%',
                             side=pos['side'], source='TM',
                             extra={'is_shadow': True, 'reason': reason, 'part': part})
            except Exception:
                pass

        side_icon = '🟢' if pos['side'] == 'LONG' else '🔴'
        # Так само: груповий топік + один рядок (мітка 🧪 замість цілого рядка
        # «Paper trade (no real close)»). Сум у Telegram НЕ шлемо (рішення 30.10).
        self._notify(
            f"✂️ {side_icon} <b>#{symbol}</b> 🧪 −{pct:.0f}% · "
            f"{self._fmt_price(exit_price)} · {pnl_pct:+.2f}%",
            is_test=True, category='trades')
        print(f"[TM] [TEST] Shadow partial close: {symbol} {pos['side']} "
              f"{pct:.0f}% → remaining {new_remaining * 100:.0f}%")

    def _paper_funding_tick(self, symbol: str, pos: Dict) -> None:
        """💸 10.12: фандинг paper-угоди ЯК НА BYBIT — у момент `nextFundingTime`
        позиція (залишок × mark) платить / отримує за ставкою, що діяла перед ним.
        Дані — той самий bulk-запит тікерів стрічки цін (без нових звернень)."""
        try:
            from detection.price_feed import funding_of
        except Exception:
            return
        f = funding_of(symbol)
        if not f:
            return
        rate, nxt, mark = f
        now = time.time()
        with self._lock:
            settle, at, st = paper_funding_step(pos.get('paper_fund_st'), rate, nxt, now,
                                                pos.get('opened_at'))
            pos['paper_fund_st'] = st
            if settle is None:
                return
            sz = self._paper_size_of(pos)
            if not sz:
                return
            coins = float(sz.get('qty') or 0) * float(pos.get('remaining_qty', 1.0) or 0)
            cost = paper_funding_cost(pos.get('side'), coins, mark, settle)
            pos['paper_funding_usd'] = round(float(pos.get('paper_funding_usd') or 0) + cost, 6)
            pos.setdefault('paper_fundings', []).append(
                {'t': at, 'rate': settle, 'mark': mark, 'coins': round(coins, 10), 'usd': round(cost, 6)})
        self._persist_shadow_positions()
        try:
            from detection.activity_log import log_activity
            log_activity(symbol, 'sltp',
                         f'🧪 💸 фандинг {settle * 100:+.4f}% · '
                         + (f'сплачено {cost:.4f}$' if cost >= 0 else f'отримано {-cost:.4f}$')
                         + f' (позиція {coins:g} × mark {self._fmt_price(mark)})',
                         side=pos.get('side'), source='TM', extra={'is_shadow': True, 'funding': cost})
        except Exception:
            pass

    # ============================================================
    # Shadow (paper) positions — for test_mode
    # ============================================================
    
    def _open_shadow(self, symbol: str, side: str, entry_price: float, opened_by: str, bypass_gates: bool = False,
                     manual_sl=None, manual_tp=None, by_hand: bool = False):
        """Open a paper-trading position. No Bybit calls.

        bypass_gates: If True, ignore LONG/SHORT entry gates (used by Fuel Auto-Filter).

        Returns a structured result like _open_position:
          {'ok': True}                    — shadow opened
          {'ok': False, 'reason': <str>}  — blocked, with why
        so on_signal can surface the real reason to the chart marker.
        """
        # === 🚦 ГОЛОВНІ КНОПКИ напрямку — НЕ ОБХОДЯТЬСЯ (виправлено 08.09) ===
        # Paper тримає ТОЙ САМИЙ головний вимикач, що й real: інакше тестова
        # книга показувала б угоди, яких реальний бот НЕ зробив би, і порівняти
        # їх було б неможливо. `bypass_gates` тут теж більше не знімає кнопки
        # (див. розгорнуте пояснення в `_open_position`).
        if not by_hand and not self._side_allowed(side):
            print(f"[TM] 🚫 SHADOW {side} entries disabled — {symbol} not opened")
            return {'ok': False, 'reason':
                    f'{side} entries are disabled (master {side} toggle OFF)'}

        _bf = self._banner_flat_block(opened_by, by_hand)
        if _bf:
            print(f"[TM] 🚫 {symbol} SHADOW: {_bf}")
            return {'ok': False, 'reason': _bf}
        _bn = self._banner_count_block(symbol, side, opened_by, by_hand)
        if _bn:
            print(f"[TM] 🚫 {symbol} SHADOW: {_bn}")
            return {'ok': False, 'reason': _bn}

        # === Fuel Auto-Filter confirmation gate (same as real) ===
        # Paper trades must pass the same FF-table confirmation so the test view
        # mirrors what a real deployment would do.
        if (not bypass_gates and not by_hand
                and self._settings.get('require_fuel_confirm', True)):
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff is None or not ff.is_in_table(symbol, side):
                    print(f"[TM] 🚫 Fuel-confirm gate: {symbol} {side} not in "
                          f"❤️ Fuel Auto-Filter table — SHADOW open ignored")
                    return {'ok': False, 'reason':
                            f'{symbol} {side} is not in the ❤️ Fuel Auto-Filter '
                            f'table yet (paper). Wait for it, or turn off '
                            f'"❤️ Підтвердження від Fuel Auto-Filter".'}
            except Exception as e:
                print(f"[TM] Fuel-confirm gate error (shadow) for {symbol}: {e} — open ignored")
                return {'ok': False, 'reason': f'Fuel-confirm gate error: {e}'}

        # Compute unified Decision Center verdict — same shape as real open
        decision = None
        try:
            decision = self.compute_decision(symbol, entry_price)
        except Exception as e:
            print(f"[TM] decision compute error on shadow open: {e}")
        opened_by_full = self._format_opened_by(opened_by, symbol,
                                                 entry_score=decision)
        # SL/TP levels — same calc as the real book — so the paper monitor's
        # hard SL/TP (now mirrored) actually has levels to check against.
        s = self._settings
        _sl = self._calc_sl_price(side, float(entry_price), symbol) if s.get('use_sl') else None
        _tp = self._calc_tp_price(side, float(entry_price)) if s.get('use_tp') else None
        # 🧪 Risk-based paper sizing (needs the SL) — loss at SL == paper_risk_pct%
        # of paper_cash, using leverage; commissions applied at close. None when
        # disabled or no usable SL (then the unit model + %-only PnL stays).
        _sl_sz = manual_sl if (manual_sl and float(manual_sl or 0) > 0) else _sl
        _sz = self._paper_sizing(float(entry_price), _sl_sz, symbol)
        if _sz and _sz.get('insufficient'):
            # 🏦 Як на біржі: на ордер не вистачає вільних коштів — його не буде.
            _why = (f"🧪 недостатньо вільних коштів на тестовому рахунку: вільно "
                    f"${_sz.get('available') or 0:.2f}, мін. ордер ${PAPER_MIN_NOTIONAL:.0f} "
                    f"(маржа × плече {_sz.get('lev')}x)")
            print(f"[TM] [TEST] 🚫 {symbol} {side}: {_why}")
            try:
                from detection.activity_log import log_activity
                log_activity(symbol, 'rejected', _why, side=side, source='TM')
            except Exception:
                pass
            return {'ok': False, 'reason': _why}
        if _sz:
            _cap = (f" · ⚠️ маржу обмежено вільними коштами ${_sz.get('available')}"
                    if _sz.get('capped') else '')
            _risk = (f" · ризик на SL ${_sz['risk_at_sl']:.2f}" if _sz.get('risk_at_sl') else '')
            print(f"[TM] [TEST] 🧪 sizing {symbol} {side} [{_sz.get('mode')}]: notional ${_sz['notional']:.2f} "
                  f"(qty {_sz['qty']:.6g}) · маржа ${_sz['margin']:.2f} · плече {_sz['lev']}x · "
                  f"баланс ${_sz['cash']}{_risk}{_cap}")
        pos = {
            'symbol': symbol,
            'side': side,
            'entry_price': float(entry_price),
            'opened_at': time.time(),
            'opened_by': opened_by_full,
            'sl_price': float(_sl) if _sl else None,
            'tp_price': float(_tp) if _tp else None,
            'sz': _sz,          # 🧪 paper risk-sizing snapshot (None → unit model)
            'fixed_risk': (_sz or {}).get('fixed_risk'),   # 🎯 29.12
            'be_moved': False,
            'shadow': True,
            # === Fields needed for BOS-N partial closes on shadow positions ===
            # We track qty as a unit (1.0) and remaining_qty as a fraction,
            # so a "70% partial close" reduces remaining_qty from 1.0 to 0.3.
            # This is purely book-keeping — no Bybit calls — but it lets
            # shadow trades go through the same partial-close lifecycle as
            # real trades for accurate paper-trading data.
            'qty': 1.0,
            'remaining_qty': 1.0,
            'partial_closes_done': [],       # ['bos_2', 'bos_3', ...]
            'bos_count_since_entry': 1,      # opening BOS counts as #1 (matches real)
            'trailing_active': False,
            'trailing_peak': float(entry_price),
            'trailing_via_bos2': False,
        }
        if decision is not None:
            pos['entry_score'] = decision
        # FF SCORE + Exhaustion at open (kept for analytics); ММ at open for Reason.
        pos['ff_score_open'] = self._ff_score_snapshot(symbol)
        pos['ff_setup_open'] = self._ff_setup_snapshot(symbol)   # 🎯 SMC-готовність на вході
        pos['ff_exh_open'] = self._ff_exhaustion(symbol, side)
        pos['ff_mm_open'] = self._ff_mm_snapshot(symbol)
        pos['ctr_open'] = self._ctr_snapshot(symbol)
        self._spring_open_mark(symbol, pos)
        self._rdy_open_mark(symbol, pos)
        self._banners_open_mark(symbol, pos)
        # ⚪ POC (Volume Profile) знімок на вході (paper) — як на панелі.
        pos['entry_poc'] = self._poc_snapshot(symbol, side, entry_price)
        pos['origin_trace'] = self._take_origin_trace(symbol)
        # 🎯 Ціль, зафіксована гейтом за R — автопілот бере саме її.
        _obj0 = self._take_pending_objective(symbol)
        if _obj0:
            pos['pilot_objective'] = _obj0
        with self._lock:
            self._shadow_positions[symbol] = pos
            self._shadow_pos_state[symbol] = self._fresh_pos_state()
        self._persist_shadow_positions()
        # 🧾 Хронологія: FF відкриває paper НАПРЯМУ через _open_shadow (повз
        # manual_open), тож саме тут пишемо рядок «показники на вході» для цього
        # шляху (bypass_gates=True = виклик Fuel Auto-Filter). Для manual_open
        # (bypass_gates=False) рядок пише сам manual_open — без дублювання.
        if bypass_gates:
            try:
                from detection.activity_log import log_activity as _la
                _info = self._entry_info_text(symbol, is_paper=True)
                # 🧬 ПОХОДЖЕННЯ — у ТОМУ САМОМУ рядку. Раніше Черга-4 писала
                # його ОКРЕМИМ записом, і той рядок міг не дійти до логу; тепер
                # відповідь «звідки взялась угода» їде разом із самим фактом
                # відкриття, тобто не може загубитись.
                _org = str(pos.get('origin_trace') or '')
                _la(symbol, 'opened',
                    f'Відкрито paper · {_pretty_ob(opened_by_full)}'
                    + (f' · {_info}' if _info else '')
                    + (f' · 🧬 {_org}' if _org else ''),
                    side=side, source='FF')
            except Exception:
                pass

        # 🎯 Авто-SL з OB одразу при відкритті (див. реальний шлях) — щоб SL у
        # повідомленні брався з Order Block, а не був порожнім/null.
        try:
            self._auto_ob_manual_sl(symbol, pos, float(entry_price))
        except Exception:
            pass

        # 🎯 Явні Manual SL/TP від відкривача (POC-сетап) — ПЕРЕД повідомленням.
        self._set_open_manual_levels(pos, side, float(entry_price), manual_sl, manual_tp)

        # Use colored circle for direction (instead of 📊)
        icon = '🟢' if side == 'LONG' else '🔴'
        # Single-line decision summary instead of multi-line breakdown
        es_block = self._format_entry_score_telegram(decision)
        # Order Block info — informational for now. Computed on demand from
        # the scanner's klines cache. Failure to compute is non-fatal — we
        # just skip the OB line in the message.
        ob_line = self._format_last_ob_telegram(symbol)
        self._notify_open(pos, is_test=True)
        self._mirror_emit('open', pos, True)
        print(f"[TM] [TEST] Shadow open: {symbol} {side} @ {self._fmt_price(entry_price)}")
        return {'ok': True}

    def _format_last_ob_telegram(self, symbol: str) -> str:
        """Render a one-line Order Block status for Telegram OPEN messages.
        
        Reads from DB cache (same source the OB Filter signal gate uses),
        falling back to inline scanner-cache compute only when DB row is
        absent. Format:
        
            🎯 OB Confirm: 🟢 LONG (1H) — when filter is on and OB matched
            🎯 OB: 🟢 LONG (1H) zone 103,400—103,520 — info-only mode
        
        Returns empty string when no OB exists. Non-fatal — designed so
        callers can splice the result into a message without conditionals.
        
        For OPEN messages this implicitly tells the user "the gate let
        this through" because if filter were on and OB didn't match, the
        signal would never have reached _open_*() in the first place.
        """
        if not self.scanner:
            return ''
        
        # Read OB from DB — same row that gated the signal
        try:
            from storage.db_operations import get_db
            ob_tf = self.scanner._settings.get('ob_filter_timeframe', '1h')
            filter_on = bool(self.scanner._settings.get('ob_filter_enabled', False))
            row = get_db().get_smc_ob_state(symbol, ob_tf)
        except Exception as e:
            print(f"[TM] OB DB lookup error for {symbol}: {e}")
            return ''
        
        # If DB row is missing, try the inline path (scanner just started)
        if row is None or not row.get('bias'):
            try:
                from detection.ob_detector import detect_last_order_block
                with self.scanner._lock:
                    cached = dict(self.scanner._cache.get(symbol) or {})
                klines = cached.get('klines') or []
                analysis = cached.get('analysis') or {}
                if klines:
                    internal = analysis.get('internal') or {}
                    klines_closed = klines[:-1] if len(klines) >= 2 else klines
                    ob = detect_last_order_block(
                        klines=klines_closed,
                        pivots=internal.get('pivots', []),
                        events=internal.get('events', []),
                    )
                    if ob:
                        row = {
                            'bias': ob['bias'],
                            'bar_high': ob['bar_high'],
                            'bar_low': ob['bar_low'],
                            'bar_time': ob['bar_time'],
                        }
            except Exception:
                pass
        
        if not row or not row.get('bias'):
            return ''
        
        bias = row['bias']
        bias_label = 'LONG' if bias == 'BULLISH' else 'SHORT'
        bias_icon = '🟢' if bias == 'BULLISH' else '🔴'
        tf_label = ob_tf.upper()
        
        # Age — bar_time is ms epoch
        bar_time_ms = row.get('bar_time') or 0
        age_str = ''
        if bar_time_ms:
            try:
                age_secs = max(0, time.time() - (bar_time_ms / 1000))
                if age_secs < 3600:
                    age_str = f" (~{int(age_secs / 60)}m ago)"
                elif age_secs < 86400:
                    age_str = f" (~{int(age_secs / 3600)}h ago)"
                else:
                    age_str = f" (~{int(age_secs / 86400)}d ago)"
            except Exception:
                pass
        
        # Indicate freshness (CHoCH-created = ★ fresh trend reversal,
        # the only case the strict gate allows when filter is on).
        created_by = (row.get('created_by_tag') or '').upper()
        if created_by == 'CHOCH':
            fresh_mark = ' ★ fresh CHoCH'
        elif created_by == 'BOS':
            fresh_mark = ' (BOS continuation)'
        else:
            fresh_mark = ''
        
        if filter_on:
            # Filter mode: short confirmation line — the gate already
            # validated direction match AND CHoCH creation, so we just
            # affirm both for the user. Filter wouldn't have let this
            # signal through if the OB wasn't fresh.
            return (f"🎯 OB Confirm: {bias_icon} {bias_label} "
                    f"({tf_label}){fresh_mark}{age_str}\n")
        else:
            # Info-only mode: also show the zone bounds for context
            zone = (f"{self._fmt_price(row['bar_low'])}—"
                    f"{self._fmt_price(row['bar_high'])}")
            return (f"🎯 OB: {bias_icon} {bias_label} ({tf_label}) "
                    f"zone {zone}{fresh_mark}{age_str}\n")
    
    def _format_entry_score_telegram(self, entry_score: Optional[Dict]) -> str:
        """Single-line Decision Center summary for Telegram OPEN messages.
        
        Was previously a multi-line breakdown — replaced with a compact
        one-liner per user feedback that the verbose form was confusing.
        Produces output like:
        
            🤪 Decision: LONG 78% (good)
            
        Empty string when entry_score is missing/disabled. Despite the
        legacy method name, this now reads from the Decision Center
        verdict shape (which extends entry_score with headline/verdict).
        """
        if not entry_score:
            return ''
        headline = entry_score.get('headline')
        verdict = self._verdict_ua(entry_score.get('verdict', '?'))
        if headline:
            return f"🤪 Рішення: {headline} ({verdict})\n"
        score = entry_score.get('score', 0)
        sign = '+' if score >= 0 else ''
        return f"🤪 Рішення: {sign}{score:.0f} ({verdict})\n"
    
    def _format_entry_score_recap(self, entry_score: Optional[Dict]) -> str:
        """Compact one-line recap of the Decision Center verdict for
        Telegram CLOSE messages. Format:
        
            🤪 Was: LONG 78% (good)
        """
        if not entry_score:
            return ''
        headline = entry_score.get('headline')
        verdict = self._verdict_ua(entry_score.get('verdict', '?'))
        if headline:
            return f"🤪 Було: {headline} ({verdict})\n"
        score = entry_score.get('score', 0)
        sign = '+' if score >= 0 else ''
        return f"🤪 Було: {sign}{score:.0f} ({verdict})\n"

    @staticmethod
    def _verdict_ua(v):
        return {'good': 'сильний', 'marginal': 'середній',
                'poor': 'слабкий'}.get(str(v or '').lower(), v or '')
    
    def _close_shadow(self, symbol: str, exit_price: float, reason: str):
        """Close a paper position. No Bybit calls — Telegram only."""
        with self._lock:
            pos = self._shadow_positions.get(symbol)
        if not pos:
            return

        # 🧬 Позначити Fuel Filter, що по монеті ЗАКРИЛАСЬ угода. Це РИСКА в часі:
        # усе, що було сигналом ДО неї, вважається відпрацьованим, і наступна
        # угода вимагатиме НОВОЇ ситуації (див. `_is_new_situation`). Ручне
        # закриття додатково чистить черги — стоячий там запис відкрив би угоду
        # наступним тіком, і це виглядало б як «угода з повітря».
        try:
            from detection.fuel_filter import get_fuel_filter
            _ff = None if self.owner_uid else get_fuel_filter()
            if _ff:
                _ff.note_trade_closed(symbol)
                if str(reason or '') == 'manual':
                    _ff.note_manual_close(symbol)
        except Exception as _e:
            print(f"[TM] fuel-filter close notify warn for {symbol}: {_e}")
        # 🧱 База Opposite OB Exit прив'язана до КОНКРЕТНОЇ угоди — після
        # закриття вона більше не діє (нова угода зафіксує свою).
        self._opp_ob_base.pop(self._exit_key(symbol, True), None)
        self._signal_exit_at.pop(self._exit_key(symbol, True), None)
        self._mm_flat_drop_if_idle(symbol)
        # ⚠️ Лише ПАПЕРОВА книга — реальна позиція по цій монеті живе далі.
        self._pilot_at.pop(self._pilot_key(symbol, True), None)
        self._pilot_state.pop(self._pilot_key(symbol, True), None)
        try:
            _fd = self._feed()
            if _fd is not None:
                _fd.forget(self._pilot_key(symbol, True))
        except Exception:
            pass
        
        entry = pos['entry_price']
        if pos['side'] == 'LONG':
            pnl_pct = (exit_price - entry) / entry * 100
        else:
            pnl_pct = (entry - exit_price) / entry * 100
        # 🧪 Net paper result WITH commissions (from the open-time risk sizing).
        _psz = self._paper_size_of(pos)
        _pp = self._paper_pnl(_psz, entry, exit_price, pos['side'],
                              remaining=pos.get('remaining_qty', 1.0),
                              part_usd=pos.get('paper_part_usd', 0.0),
                              part_fees=pos.get('paper_part_fees', 0.0),
                              funding_usd=pos.get('paper_funding_usd', 0.0))
        # 10.12: був частковий вихід (TP-1) → «PnL %» угоди = рух ВСІЄЇ позиції
        # (частини + залишок), як closedPnl біржі; рух останнього виходу — окремо.
        exit_pnl_pct = pnl_pct
        _parts = list(pos.get('paper_parts') or [])
        exit_avg = None
        if _parts and _pp and _pp.get('move_pct') is not None:
            pnl_pct = float(_pp['move_pct'])
            try:
                _rem = float(pos.get('remaining_qty', 1.0) or 0)
                _fr = sum(float(x.get('frac') or 0) for x in _parts)
                _den = _fr + _rem
                if _den > 0:
                    exit_avg = (sum(float(x['px']) * float(x.get('frac') or 0) for x in _parts)
                                + float(exit_price) * _rem) / _den
            except (TypeError, ValueError, KeyError):
                exit_avg = None
        try:
            from detection.activity_log import log_activity
            _mh = self._fmt_manual_hist(pos)
            _obl = _pretty_ob(pos.get('opened_by') or '')
            # 10.12: як closedPnl біржі — нетто всієї угоди (частини + залишок −
            # усі комісії − фандинг) і розклад; рух останнього виходу окремо.
            _pr = ''
            if _pp:
                _pr = (f' · нетто {_pp["net_usd"]:+.2f}$ (брутто {_pp["gross_usd"]:+.2f}$ − '
                       f'комісії {_pp["fees_usd"]:.2f}$'
                       + (f' − фандинг {_pp["funding_usd"]:.2f}$' if _pp.get('funding_usd') else '')
                       + ')')
            _pt = (f' · з них ✂️ {len(_parts)} частк. вихід(и), останній вихід {exit_pnl_pct:+.2f}%'
                   if _parts else '')
            log_activity(symbol, 'closed',
                         f'{self._close_label(reason, pos)} · PnL {pnl_pct:+.2f}% (paper)' + _pr + _pt
                         + (f' · {_obl}' if _obl else '')
                         + (f' · {_mh}' if _mh else ''),
                         side=pos['side'], source='TM',
                         extra={'manual_sl_hist': list(pos.get('manual_sl_hist') or []),
                                'manual_tp_hist': list(pos.get('manual_tp_hist') or []),
                                'paper_result': _pp, 'paper_parts': _parts or None})
        except Exception:
            pass
        closed = {
            'symbol': symbol,
            'side': pos['side'],
            'entry_price': entry,
            'exit_price': float(exit_price),
            'opened_at': pos['opened_at'],
            'closed_at': time.time(),
            'pnl_pct': round(pnl_pct, 4),
            'reason': reason,
            'reason_detail': self._build_reason_detail(
                symbol, pos, reason, round(pnl_pct, 4), is_shadow=True),
            'peak_pnl_pct': self._peak_pnl(symbol, round(pnl_pct, 4), is_shadow=True),
            'exit_decision': self._decision_snapshot(symbol),
            'ctr_open': pos.get('ctr_open'), 'rdy_open': pos.get('rdy_open'),
            'banners_open': pos.get('banners_open'), 'lv_open': pos.get('lv_open'), 'ai_src': pos.get('ai_src'), 'qm': pos.get('qm'), 'qm_trail_at': pos.get('qm_trail_at'),
            'ctr_close': self._ctr_snapshot(symbol),
            # 🧪 Risk-sizing snapshot (at open) + net $ result (with commissions).
            'paper_sizing': _psz,
            'paper_result': _pp,
            'paper_parts': _parts or None,                       # ✂️ часткові виходи (TP-1…)
            'paper_fundings': list(pos.get('paper_fundings') or []) or None,
            'exit_pnl_pct': round(exit_pnl_pct, 4) if _parts else None,
            'exit_avg_price': round(exit_avg, 10) if exit_avg else None,
            # All Manual SL/TP levels that applied during the trade (+ final) —
            # shown in the trade-history modal.
            'manual_sl_hist': list(pos.get('manual_sl_hist') or []),
            'manual_tp_hist': list(pos.get('manual_tp_hist') or []),
            'manual_sl': pos.get('manual_sl'),
            'manual_tp': pos.get('manual_tp'),
            'was_manual': bool(pos.get('was_manual')),   # trade was hand-managed
            # 15.12: хто тримав Manual SL / TP — причина «Manual SL» показує правду
            'sl_kind': sl_kind_of(pos), 'tp_src': pos.get('manual_tp_src'),
            'cab_avg_n': int(pos.get('cab_avg_n') or 0) or None,   # ➕ усереднення
            'cab_tranches': pos.get('cab_tranches') or None,
            'opened_by': pos.get('opened_by', ''),
            'shadow': True,
            # Same as real-position close — preserve the entry snapshot for
            # post-mortem analysis (was the entry score predictive?)
            'entry_score': pos.get('entry_score'),
            # 🔬 Calibration fields (from the FF Q2 engine + monitors).
            'mae_pnl_pct': pos.get('mae_pnl_pct'),
            'ff_entry_score': pos.get('ff_entry_score'),
            'ff_queue_wait_sec': pos.get('ff_queue_wait_sec'),
            'ff_ctr_at_signal': pos.get('ff_ctr_at_signal'),
            'ff_ctr_at_open': pos.get('ff_ctr_at_open'),
            'ff_kind': pos.get('ff_kind'),
            # Mature Decision Center at open (for the entry-model comparison).
            'ff_dec_score': pos.get('ff_dec_score'),
            'ff_dec_reco': pos.get('ff_dec_reco'),
            'ff_dec_verdict': pos.get('ff_dec_verdict'),
            # Multi-TF CTR confluence at open (record-only, for validation).
            'ff_ctr_mtf_align': pos.get('ff_ctr_mtf_align'),
            'ff_ctr_mtf_trend': pos.get('ff_ctr_mtf_trend'),
            'ff_ctr_mtf_timing': pos.get('ff_ctr_mtf_timing'),
            # ₿ session at open — to validate opening during a ₿ pause.
            'ff_btc_at_open': pos.get('ff_btc_at_open'),
            'ff_btc_paused_at_open': pos.get('ff_btc_paused_at_open'),
            # 🎯/🚪 SMC «Готовність» входу + виходу (на піку PnL і на закритті).
            'ff_setup_open': pos.get('ff_setup_open'),
            'ff_exit_at_peak': pos.get('ff_exit_at_peak'),
            'ff_exit_peak_pnl': pos.get('ff_exit_peak_pnl'),
            'ff_exit_close': self._ff_exit_snapshot(symbol),
        }

        self._research_attach(closed, pos)   # 🔬 до локу: читає БД аномалій
        with self._lock:
            self._shadow_positions.pop(symbol, None)
            self._shadow_pos_state.pop(symbol, None)
            self._last_close_at[symbol] = time.time()
            closed['history'] = list(pos.get('history') or [])
            self._shadow_closed.append(closed)
            if len(self._shadow_closed) > CLOSED_TRADES_LIMIT:
                self._shadow_closed = self._shadow_closed[-CLOSED_TRADES_LIMIT:]
        self._persist_shadow_positions()
        self._persist_shadow_closed()
        self._archive_closed(closed, pos, is_paper=True)
        
        is_win = pnl_pct > 0
        icon = '✅' if is_win else '❌'
        # Recap the entry score so the user sees how the bot's pre-trade
        # assessment correlates with the actual outcome. This is what makes
        # post-mortem analysis useful — "I closed at -2%, but Entry Score was
        # 'good +50' — should I trust this score or down-weight it?"
        dot = self._dir_dot(pos['side'])
        peak_line = self._fmt_peak_line(closed)
        msg = ai_tg_line(pos) + (
            f"{icon} ⏹ ЗАКРИТО {dot}<b>{pos['side']}</b> <b>{pnl_pct:+.2f}%</b>\n"
            f"<b>#{symbol}</b>   🧪 ТЕСТ\n"
            f"📍 Вихід: <b>{self._fmt_price(exit_price)}</b>\n"
            f"🔖 Причина: {self._close_label(reason, pos)}\n"
            f"{peak_line}"
        ).rstrip()
        if self._paper_close_tg_on():        # 👤 21.12: вибір користувача (деф. так)
            self._notify(msg, is_test=True, category='trades')
        print(f"[TM] [TEST] Shadow close: {symbol} {pos['side']} @ {self._fmt_price(exit_price)} "
              f"({pnl_pct:+.2f}% reason={reason})")
    
    # ============================================================
    # Position sizing
    # ============================================================

    def _paper_sizing(self, entry: float, sl_price, symbol: Optional[str] = None) -> Optional[Dict]:
        """🧪 Розмір paper-позиції ЯК НА БІРЖІ в цю мить (`paper_size`, ЧИСТА):
        % рахується від ВІЛЬНИХ коштів (без маржі відкритих угод і без їхнього
        незафіксованого прибутку, вимога 11.11), маржа ними ж і обмежена.
        10.12: к-сть ДОНИЗУ до кроку лоту монети (як ордер на біржі) — маржа,
        нотіонал і комісія входу перераховуються від округленої к-сті."""
        led = self._paper_ledger_now()
        _st = self._settings
        _ov = size_override_margin()
        if _ov:                                 # 📈 маржа з торгової панелі графіка
            _st = dict(_st, paper_sizing_mode='fixed', paper_margin_usd=_ov)
        if size_override_lev():                 # 📈 23.12: плече з торгової панелі
            _st = dict(_st, paper_leverage=size_override_lev())
        _rk = size_override_risk()
        _fr = None
        if (not _ov and sl_price and self._settings.get('fixed_risk_on', True)):
            # 🎯 29.12: збиток на стопі = N% депозиту (гаманець тестового рахунку)
            _pl = max(1, int(float(_st.get('paper_leverage', _st.get('leverage', 10)) or 10)))
            if size_override_lev():
                _pl = int(size_override_lev())
            if _rk and _rk.get('lev_cap'):
                _pl = min(_pl, int(_rk['lev_cap']))
            _fr = fixed_risk_size(led.get('wallet') or _st.get('paper_deposit') or 1000.0,
                                  self._settings.get('fixed_risk_pct', FIXED_RISK_PCT),
                                  entry, sl_price, _pl,
                                  fee_pct_sane(_st.get('paper_fee_pct', FEE_PCT_BYBIT)),
                                  room=led.get('available'))
            if _fr.get('ok'):
                _st = dict(_st, paper_sizing_mode='fixed', paper_leverage=_fr['lev'],
                           paper_margin_usd=max(0.01, _fr['margin']))
                _rk = None
        if _rk and not _ov:                     # ⚖ 28.12: звичайний розмір × scale, плече ≤ безпечного
            z0 = paper_size(_st, entry, sl_price,
                            balance=led.get('available'), available=led.get('available'))
            n0 = float((z0 or {}).get('notional') or 0)
            if n0 > 0:
                _pl = max(1, int(float(_st.get('paper_leverage', _st.get('leverage', 10)) or 10)))
                if _rk.get('lev_cap'):
                    _pl = min(_pl, int(_rk['lev_cap']))
                _st = dict(_st, paper_sizing_mode='fixed', paper_leverage=_pl,
                           paper_margin_usd=n0 * float(_rk['scale']) / _pl)
        sz = paper_size(_st, entry, sl_price,
                        balance=led.get('available'), available=led.get('available'))
        if sz and symbol:
            step, mn = self._paper_lot(symbol)
            if step > 0:
                q = lot_floor(sz.get('qty'), step, mn)
                try:
                    e, lev = float(entry), max(1.0, float(sz.get('lev') or 1))
                    fee = fee_pct_sane(sz.get('fee_pct') or 0)
                except (TypeError, ValueError):
                    return sz
                n = q * e
                sz = dict(sz, qty=q, notional=round(n, 4), margin=round(n / lev, 4),
                          fee_open_usd=round(n * fee / 100.0, 4), lot_step=step, lot_min=mn,
                          insufficient=bool(sz.get('insufficient')) or q <= 0
                          or n < PAPER_MIN_NOTIONAL)
                if sz.get('risk_at_sl') is not None and sz.get('sl_dist_pct'):
                    r = round(n * float(sz['sl_dist_pct']) / 100.0, 4)
                    sz.update(risk_at_sl=r, risk_usd=r)
        if sz and _fr is not None:
            sz = dict(sz, fixed_risk=_fr)
        return sz

    def _paper_lot(self, symbol: str):
        """(qtyStep, minOrderQty) монети з інструментів Bybit (кеш конектора);
        немає даних → (0, 0) — к-сть не округлюється."""
        _sm = _stock_mod()
        if _sm is not None and _sm.is_stock(symbol):
            return STOCK_LOT
        try:
            lot = self.bybit.get_lot_size(symbol) if (self.bybit and hasattr(self.bybit, 'get_lot_size')) else None
            if lot:
                return float(lot.get('qty_step') or 0), float(lot.get('min_qty') or 0)
        except Exception:
            pass
        return 0.0, 0.0

    def _paper_view(self, sym: str, pos: Dict, current=None) -> Optional[Dict]:
        """🧪 Стан відкритої paper-позиції зараз (`paper_position_now`)."""
        sz = self._paper_size_of(pos)
        if not sz:
            return None
        cur = current or self._get_current_price(sym, cache_only=True) or pos.get('entry_price')
        return paper_position_now(pos.get('side'), pos.get('entry_price'), cur, sz,
                                  remaining=pos.get('remaining_qty', 1.0),
                                  realized_usd=pos.get('paper_part_usd', 0.0),
                                  realized_fees=pos.get('paper_part_fees', 0.0),
                                  funding_usd=pos.get('paper_funding_usd', 0.0))

    def _paper_ledger_now(self, views=None) -> Dict:
        """🧪 Віртуальний рахунок ЗАРАЗ (`paper_ledger`, ЧИСТА) — ЄДИНЕ джерело
        для розміру нової угоди й для картки «Тестовий баланс»."""
        dep = float(self._settings.get('paper_deposit', 1000.0) or 1000.0)
        with self._lock:
            try:
                closed_net = sum(_trade_usd(c) for c in list(self._shadow_closed))
            except Exception:
                closed_net = 0.0
            if views is None:
                views = [self._paper_view(sym, p) for sym, p in list(self._shadow_positions.items())]
        return paper_ledger(dep, closed_net, views)

    def _paper_balance(self) -> float:
        """🧪 EQUITY тестового рахунку ЗАРАЗ — база % наступної угоди."""
        try:
            return float(self._paper_ledger_now().get('equity') or 0)
        except Exception:
            return float(self._settings.get('paper_deposit', 1000.0) or 1000.0)

    def _paper_size_of(self, pos: Dict) -> Optional[Dict]:
        """Розмір відкритої paper-позиції: знімок із відкриття, а для старих
        угод без нього — за поточними налаштуваннями від стартового депозиту на
        ціні входу (`late`; без equity — інакше розмір «плив» би разом з ним)."""
        sz = pos.get('sz')
        if sz:
            return sz
        sz = paper_size(self._settings, pos.get('entry_price'), None)
        if sz:
            sz = dict(sz, late=True)
        return sz

    def paper_account(self) -> Dict:
        """🧪 Віртуальний рахунок paper (публічний)."""
        return self._paper_account_locked(None)

    def _paper_account_locked(self, rows=None) -> Dict:
        """🧪 Рахунок ЯК НА БІРЖІ: гаманець · equity · у позиціях · вільно +
        маржа НАСТУПНОЇ угоди (та сама `paper_size`, що відкриє угоду).
        `rows` не використовуються (лишено для сумісності виклику)."""
        s = self._settings
        led = self._paper_ledger_now()
        nxt = paper_size(s, 1.0, None, balance=led['available'], available=led['available']) or {}
        return dict(
            led,
            mode=s.get('paper_sizing_mode', 'pct'),
            pnl_pct=round((led['equity'] - led['deposit']) / led['deposit'] * 100, 3) if led['deposit'] else None,
            margin_usd=round(float(nxt.get('margin') or 0), 2),
            margin_pct=(paper_margin_pct_of(s) if s.get('paper_sizing_mode', 'pct') == 'pct'
                        else round(float(nxt.get('margin') or 0) / max(1.0, led['available']) * 100, 2)),
            next_capped=bool(nxt.get('capped')), next_insufficient=bool(nxt.get('insufficient')),
            leverage=int(s.get('paper_leverage', 10) or 10),
            fee_pct=fee_pct_sane(s.get('paper_fee_pct', FEE_PCT_BYBIT)),
        )

    @staticmethod
    def _paper_pnl(sz: Optional[Dict], entry, exit_price, side: str, remaining=1.0,
                   part_usd=0.0, part_fees=0.0, funding_usd=0.0) -> Optional[Dict]:
        """🧪 Нетто paper-угоди ЯК НА БІРЖІ: брутто часткових закриттів + брутто
        залишку − комісія входу (уся позиція) − комісії всіх виходів.
        Returns {gross_usd, fees_usd, net_usd, net_pct_cash, roi_margin_pct} or None."""
        if not sz:
            return None
        try:
            qty = float(sz['qty']); e = float(entry); x = float(exit_price)
            rem = max(0.0, min(1.0, float(remaining if remaining is not None else 1.0)))
            pu, pf = float(part_usd or 0), float(part_fees or 0)
            fund = float(funding_usd or 0)
        except (TypeError, ValueError, KeyError):
            return None
        dirmul = 1.0 if side == 'LONG' else -1.0
        fee = fee_pct_sane(sz.get('fee_pct', 0.0)) / 100.0
        gross = qty * rem * (x - e) * dirmul + pu
        fees = qty * e * fee + qty * rem * x * fee + pf
        net = gross - fees - fund
        cash = float(sz.get('cash') or 0) or None
        margin = float(sz.get('margin') or 0) or None
        notional = qty * e
        return {
            'gross_usd': round(gross, 4), 'fees_usd': round(fees, 4),
            'funding_usd': round(fund, 4),
            'net_usd': round(net, 4),
            # 10.12: рух ціни ВСІЄЇ позиції (частини + залишок), як closedPnl біржі
            'move_pct': round(gross / notional * 100, 4) if notional > 0 else None,
            'net_pct_cash': round(net / cash * 100, 3) if cash else None,
            'roi_margin_pct': round(net / margin * 100, 3) if margin else None,
        }

    def _calculate_qty(self, symbol: str, entry_price: float, stop=None) -> float:
        s = self._settings
        mode = s.get('sizing_mode', 'fixed_usd')
        _ov = size_override_margin()
        
        _rk = size_override_risk()
        _SIZE_OVR.fr_last = None
        _fr = None
        if (not _ov and stop and s.get('fixed_risk_on', True)):
            # 🎯 29.12: збиток на стопі = N% балансу біржі (комісії враховано)
            _bal = self._get_balance()
            _lw = int(size_override_lev() or float(s.get('leverage', 10) or 10))
            if _rk and _rk.get('lev_cap'):
                _lw = min(_lw, int(_rk['lev_cap']))
            _fr = fixed_risk_size(_bal, s.get('fixed_risk_pct', FIXED_RISK_PCT),
                                  entry_price, stop, _lw, FEE_PCT_BYBIT,
                                  room=_bal * FIXED_RISK_ROOM if _bal else None)
            if not _fr.get('ok'):
                _fr = None
        if _fr:
            _SIZE_OVR.fr_last = _fr
            qty = float(_fr['qty'])
            _rk = None
        elif _ov:                                 # 📈 маржа з торгової панелі × плече
            qty = _ov * float(size_override_lev() or max(1.0, float(s.get('leverage', 10) or 10))) / entry_price
        elif mode == 'fixed_usd':
            usd = float(s.get('fixed_usd_amount', 100))
            qty = usd / entry_price
        elif mode == 'fixed_pct':
            balance = self._get_balance()
            pct = float(s.get('fixed_pct_balance', 2.0))
            usd = balance * (pct / 100)
            qty = usd / entry_price
        elif mode == 'risk_based':
            balance = self._get_balance()
            risk_pct = float(s.get('risk_pct_balance', 1.0)) / 100
            sl_pct = float(s.get('sl_pct', 2.0)) / 100
            if sl_pct <= 0:
                return 0
            # Risk USD = balance * risk_pct
            # Loss per coin at SL = entry * sl_pct
            # qty = risk_usd / loss_per_coin
            risk_usd = balance * risk_pct
            qty = risk_usd / (entry_price * sl_pct)
        else:
            qty = 0
        
        if qty <= 0:
            return 0
        if _rk and not _ov and not _fr:         # ⚖ 28.12: звичайний розмір × scale (широкий стоп)
            q0 = qty
            qty = qty * float(_rk['scale'])
            self._risk_last = {'qty0': round(q0, 8), 'qty': round(qty, 8),
                               'scale': round(float(_rk['scale']), 4),
                               'stop_pct': round(abs(entry_price - float(_rk['stop'])) / entry_price * 100, 3),
                               'lev_cap': _rk.get('lev_cap')}
        
        # === Round qty to the instrument's lot size ===
        # Bybit rejects orders whose qty doesn't match the symbol's qtyStep
        # with "Qty invalid" (ErrCode 10001). E.g. ENAUSDT requires integer
        # qty, so 188.84 fails — must be 188. We round DOWN to the nearest
        # step (never risk over-sizing) and enforce minOrderQty.
        intended = qty
        qty = self._round_qty_to_lot(symbol, qty)
        # 14.12 (лог: AERO qty 8.0 · XRP 3.8 «Order does not meet minimum
        # order value 5USDT», LTC «qty 0»): округлення ВНИЗ до кроку лоту
        # опускало суму ~$5 нижче мінімуму біржі. Підтягуємо до мінімуму
        # (кількість і вартість), якщо це не більше ніж +50% від задуманого;
        # інакше — 0 з чесною причиною в _size_err.
        self._size_err = ''
        try:
            lot = (self.bybit.get_lot_size(symbol)
                   if self.bybit and hasattr(self.bybit, 'get_lot_size') else None)
        except Exception:
            lot = None
        if lot and lot.get('qty_step', 0) > 0:
            fit, why = lot_fit_min(intended, entry_price, lot.get('qty_step'),
                                   lot.get('min_qty', 0),
                                   lot.get('min_notional') or MIN_ORDER_USD)
            if fit > qty:
                qty = fit
            self._size_err = why
        return max(0, qty)
    
    def _round_qty_to_lot(self, symbol: str, qty: float) -> float:
        """Round an order quantity DOWN to the symbol's qtyStep and enforce
        minOrderQty. Falls back to coarse decimal rounding if instrument
        info is unavailable (keeps old behavior as a safety net).
        """
        import math
        lot = None
        try:
            if self.bybit and hasattr(self.bybit, 'get_lot_size'):
                lot = self.bybit.get_lot_size(symbol)
        except Exception as e:
            print(f"[TM] get_lot_size warn for {symbol}: {e}")
        
        if lot and lot.get('qty_step', 0) > 0:
            step = lot['qty_step']
            min_qty = lot.get('min_qty', 0)
            # Floor to step. Add tiny epsilon before floor to avoid float
            # artifacts (e.g. 188.9999999 from 1889 * 0.1).
            steps = math.floor((qty + step * 1e-9) / step)
            rounded = steps * step
            # Determine decimal places from the step so we don't reintroduce
            # float noise (e.g. 0.1 * 1888 = 188.8000000002).
            step_str = ('%.10f' % step).rstrip('0').rstrip('.')
            decimals = len(step_str.split('.')[1]) if '.' in step_str else 0
            rounded = round(rounded, decimals)
            # Enforce minimum order qty — if below min, the trade can't open
            # at this size. Return 0 so caller treats it as a sizing failure.
            if min_qty > 0 and rounded < min_qty:
                print(f"[TM] {symbol} qty {rounded} below minOrderQty "
                      f"{min_qty} — cannot open at this size")
                return 0
            return rounded
        
        # Fallback (no instrument info) — old coarse rounding
        if qty < 1:
            return round(qty, 6)
        return round(qty, 3)
    
    
    def _calc_sl_price(self, side: str, entry: float,
                         symbol: Optional[str] = None) -> float:
        """Compute SL price using the configured strategy. Falls back to
        percentage mode on any failure so the trade still opens with a
        sane stop instead of being blocked or sent without protection."""
        sl_mode = self._settings.get('sl_mode', 'pct')
        
        if sl_mode == 'volumized_ob' and symbol:
            sl = self._calc_sl_from_volumized_ob(side, entry, symbol)
            if sl is not None:
                return sl
            # Fall through with logging done inside the helper
        
        # Default: percentage offset from entry
        sl_pct = self._settings.get('sl_pct', 2.0) / 100
        if side == 'LONG':
            return entry * (1 - sl_pct)
        return entry * (1 + sl_pct)
    
    def _read_volumized_meta_from_cache(self, symbol: str) -> Optional[Dict]:
        """Pull pre-computed Volumized OB meta from the scanner's cache.
        Returns the meta dict (with ob_type/top/bottom) or None when:
          - Scanner has no entry for this symbol
          - Scanner's Volumized filter has been off long enough that the
            cache is stale or missing
          - Meta lacks required keys (corrupt or pre-init state)
        Cheap (just a dict lookup); used as the fast path before falling
        through to on-demand recompute."""
        if not self.scanner:
            return None
        try:
            vol_cache = self.scanner._volumized_trend_cache.get(symbol, {})
        except Exception:
            return None
        meta = vol_cache.get('meta') or {}
        # Treat half-populated meta as "no meta" so the on-demand path
        # gets a chance to compute fresh data.
        if not all(k in meta for k in ('ob_type', 'top', 'bottom')):
            return None
        return meta
    
    def _compute_volumized_meta_on_demand(self, symbol: str) -> Optional[Dict]:
        """Compute Volumized OB meta from klines RIGHT NOW, independent of
        the scanner's Vol-OB filter setting. This makes the SL Vol-OB
        feature usable even when the user has the Volumized OB Trend
        filter turned off in SMC settings.
        
        Steps:
          1. Pull klines on volumized_timeframe (default 1h) from scanner's
             cache for this symbol (no extra API call when the scanner has
             already fetched them).
          2. If scanner doesn't have klines for this TF, return None — we
             refuse to do a fresh HTTP fetch here because this runs on the
             trade-open hot path and an extra network round-trip would
             delay order placement. The pct fallback is acceptable.
          3. Run `get_latest_ob_trend()` with the same parameters the
             scanner would use, so the OB matches what's displayed on the
             chart's Vol OB badge.
        
        Returns the trend_meta dict (with ob_type/top/bottom) or None on
        any failure."""
        if not self.scanner:
            return None
        try:
            scn_settings = self.scanner._settings or {}
        except Exception:
            scn_settings = {}
        vol_tf = scn_settings.get('volumized_timeframe', '1h')
        
        # Grab klines from the scanner's per-TF cache. The scanner's main
        # loop populates this whenever it scans the symbol on any TF, so
        # we usually have something to work with.
        try:
            tf_cache = self.scanner._tf_klines_cache.get(symbol, {}) \
                if hasattr(self.scanner, '_tf_klines_cache') else {}
        except Exception:
            tf_cache = {}
        klines = (tf_cache.get(vol_tf, {}) or {}).get('klines')
        
        # Secondary source: if main TF happens to match vol_tf, the symbol
        # cache might have klines directly (scanner._cache[symbol]).
        if not klines:
            try:
                main_cache = self.scanner._cache.get(symbol, {}) \
                    if hasattr(self.scanner, '_cache') else {}
                main_tf = scn_settings.get('timeframe', '15m')
                if main_tf == vol_tf:
                    klines = main_cache.get('klines')
            except Exception:
                pass
        
        if not klines or len(klines) < 60:
            return None  # Not enough history — abandon to pct fallback
        
        try:
            from detection.volumized_ob import get_latest_ob_trend
            vol_result = get_latest_ob_trend(
                klines,
                swing_length=int(scn_settings.get('volumized_swing_length', 10)),
                ob_end_method=scn_settings.get('volumized_ob_end_method', 'Wick'),
                max_atr_mult=float(scn_settings.get('volumized_max_atr_mult', 3.5)),
                zone_count=scn_settings.get('volumized_zone_count', 'Low'),
                combine_obs=bool(scn_settings.get('volumized_combine_obs', True)),
            )
        except Exception as e:
            print(f"[TM] {symbol}: on-demand Vol-OB compute error: {e}")
            return None
        
        meta = vol_result.get('trend_meta') or {}
        if not all(k in meta for k in ('ob_type', 'top', 'bottom')):
            return None
        print(f"[TM] {symbol}: Vol-OB meta computed on-demand "
              f"({meta.get('ob_type')} {meta.get('bottom'):.6f}–{meta.get('top'):.6f})")
        return meta
    
    def _calc_sl_from_volumized_ob(self, side: str, entry: float,
                                     symbol: str) -> Optional[float]:
        """Compute SL from the Volumized OB block boundary.
        
            LONG  → ob_bottom × (1 − buffer_pct/100)
            SHORT → ob_top    × (1 + buffer_pct/100)
        
        Source of the OB: prefer the SMC scanner's `_volumized_trend_cache`
        (fast path — already computed during the scan tick). When that cache
        isn't populated — e.g., the scanner's Volumized OB Trend filter is
        OFF, or this symbol hasn't been scanned yet — we compute the OB
        on-the-fly here using the scanner's klines cache and the same
        `get_latest_ob_trend()` function. This makes the SL mode a
        standalone, self-sufficient feature: works regardless of the
        scanner's filter setting, just like the user expects.
        
        Returns None — and the caller falls back to pct mode — if:
          - Scanner reference unavailable (TM started without scanner)
          - On-demand compute also fails (no klines available, ATR warmup
            not done, no swings detected, etc.)
          - Latest OB direction doesn't match the trade direction (LONG
            signal but latest OB is Bear — rare race where Vol direction
            flipped between signal fire and position open)
          - Computed SL would be on the WRONG side of entry (would close
            instantly on market open — sanity guard)
        """
        if not self.scanner:
            print(f"[TM] {symbol}: SL=Vol-OB but scanner ref unavailable "
                  f"— falling back to pct")
            return None
        
        # ---- Fast path: read pre-computed cache (filter was on during scan) ----
        meta = self._read_volumized_meta_from_cache(symbol)
        
        # ---- Slow path: cache empty → compute on-demand from klines ----
        if not meta:
            meta = self._compute_volumized_meta_on_demand(symbol)
        
        if not meta:
            print(f"[TM] {symbol}: SL=Vol-OB no OB meta available "
                  f"(cache + on-demand both failed) — falling back to pct")
            return None
        
        ob_type = meta.get('ob_type')           # 'Bull' / 'Bear'
        ob_top = meta.get('top')
        ob_bottom = meta.get('bottom')
        
        if ob_top is None or ob_bottom is None or ob_type is None:
            print(f"[TM] {symbol}: SL=Vol-OB meta incomplete — falling back to pct")
            return None
        
        # Direction sanity: LONG trades anchor on Bull OB, SHORT on Bear OB.
        # Mismatch typically means the Volumized trend flipped between
        # signal fire and position open.
        expected_type = 'Bull' if side == 'LONG' else 'Bear'
        if ob_type != expected_type:
            print(f"[TM] {symbol}: SL=Vol-OB but latest OB is {ob_type} "
                  f"and trade is {side} — direction mismatch, falling "
                  f"back to pct")
            return None
        
        buffer_pct = self._settings.get('sl_vob_buffer_pct', 0.2) / 100
        
        if side == 'LONG':
            sl = ob_bottom * (1 - buffer_pct)
            # SL must be BELOW entry for LONG. If the OB bottom (with
            # buffer) sits at or above entry, it can't function as a
            # stop — would close instantly. Fall back to pct.
            if sl >= entry:
                print(f"[TM] {symbol} LONG: SL=Vol-OB ({sl:.6f}) ≥ entry "
                      f"({entry:.6f}); OB bottom above entry, fallback to pct")
                return None
        else:  # SHORT
            sl = ob_top * (1 + buffer_pct)
            if sl <= entry:
                print(f"[TM] {symbol} SHORT: SL=Vol-OB ({sl:.6f}) ≤ entry "
                      f"({entry:.6f}); OB top below entry, fallback to pct")
                return None
        
        print(f"[TM] {symbol} {side}: SL=Vol-OB → {sl:.6f} "
              f"(OB {ob_type} {ob_bottom:.6f}–{ob_top:.6f}, "
              f"buffer {buffer_pct*100:.2f}%)")
        return sl
    
    def _calc_tp_price(self, side: str, entry: float) -> float:
        tp_pct = self._settings.get('tp_pct', 5.0) / 100
        if side == 'LONG':
            return entry * (1 + tp_pct)
        return entry * (1 - tp_pct)
    
    # ============================================================
    # Bybit helpers
    # ============================================================
    
    def _get_balance(self) -> float:
        try:
            return self.bybit.get_wallet_balance() or 0
        except Exception as e:
            print(f"[TM] balance fetch error: {e}")
            return 0
    
    def _feed(self):
        """⚡ Швидка стрічка цін (`detection/price_feed.py`) або None.

        Лише для справжнього конектора Bybit (є `session`): стаби тестів і
        старі конфігурації просто працюють без неї, як раніше."""
        bb = getattr(self, 'bybit', None)
        if bb is None or getattr(bb, 'session', None) is None:
            return None
        try:
            from detection.price_feed import get_price_feed
            # 👤 TM користувача стрічку НЕ створює (вона спільна й публічна) —
            # лише користується тією, що підняв бот.
            return get_price_feed(None if self.owner_uid else bb)
        except Exception:
            return None

    def _px_note(self, symbol: str, src: str, ts: float) -> None:
        d = self.__dict__.setdefault('_px_meta', {})
        d[symbol] = (src, float(ts or 0))

    def price_meta(self, symbol: str) -> Optional[Dict]:
        """Звідки і якої давності остання ціна монети: {src, age}.
        Для колонки «Current» — щоб застаріла ціна була видна одразу."""
        v = self.__dict__.get('_px_meta', {}).get(symbol)
        if not v:
            return None
        return {'src': v[0], 'age': round(max(0.0, time.time() - v[1]), 1)}

    def _get_current_price(self, symbol: str,
                           cache_only: bool = False) -> Optional[float]:
        """Поточна ціна монети — ЄДИНА точка для виходів і показу.

        Порядок (вимога 25.10, кейс XMRUSDT — ціна з кешу сканера бувала
        старшою на хвилини, бо скан проходить ~230 монет послідовно):
          1. ⚡ стрічка цін, свіжіша за `STALE_SEC` (усі відкриті угоди);
          2. кеш сканера, свіжіший за `SCANNER_PRICE_FRESH_SEC`;
          3. прямий запит Bybit (не частіше `REST_PRICE_TTL_SEC` на монету);
          4. останнім — кеш сканера будь-якої давності (краще, ніж нічого).
        `cache_only=True` — без мережі (виклики під `self._lock`, напр.
        `get_state`): тоді кеш сканера береться будь-якої давності."""
        now = time.time()
        _sm = _stock_mod()
        if _sm is not None and _sm.is_stock(symbol):        # 📈 21.12: акція
            if cache_only:
                q = _sm._quotes.get(_sm.yahoo_ticker(symbol))
                return (q[1] or {}).get('price') if q and q[1] else None
            p = _sm.last_price(symbol)
            if p:
                self._px_note(symbol, 'stock', now)
            return p
        fd = self._feed()
        if fd is not None:
            v = fd.price(symbol, now)
            if v:
                self._px_note(symbol, 'feed', v[1])
                return v[0]
        sc_p, sc_ts = None, None
        if self.scanner:
            try:
                sc_p = self.scanner._get_live_price(symbol)
            except Exception:
                sc_p = None
            try:
                sc_ts = float(((getattr(self.scanner, '_cache', None) or {})
                               .get(symbol) or {}).get('updated_at') or 0) or None
            except Exception:
                sc_ts = None
        if sc_p and (sc_ts is None or now - sc_ts <= SCANNER_PRICE_FRESH_SEC):
            self._px_note(symbol, 'scanner', sc_ts or now)
            return sc_p
        rc = self.__dict__.setdefault('_rest_px', {})
        hit = rc.get(symbol)
        if cache_only:
            # Без мережі — найсвіжіше з того, що вже є в памʼяті.
            if hit and (not sc_p or hit[1] >= (sc_ts or 0)):
                self._px_note(symbol, 'rest', hit[1])
                return hit[0]
        else:
            if hit and now - hit[1] <= REST_PRICE_TTL_SEC:
                self._px_note(symbol, 'rest', hit[1])
                return hit[0]
            try:
                p = self.bybit.get_price(symbol)
                if p and p > 0:
                    rc[symbol] = (float(p), now)
                    self._px_note(symbol, 'rest', now)
                    return float(p)
            except Exception:
                pass
        if sc_p:
            self._px_note(symbol, 'scanner', sc_ts or now)
            return sc_p
        return None

    def _px_range(self, symbol: str, is_shadow: bool,
                  current: float) -> Tuple[float, float]:
        """(мін, макс) ціни з попереднього такту монітора цієї КНИГИ —
        з ґнотами, які монітор між тактами не бачив би. Без стрічки — точка."""
        lo = hi = current
        fd = self._feed()
        if fd is not None and current:
            try:
                r = fd.take_range(self._owner_tag + self._pilot_key(symbol, is_shadow), symbol)
            except Exception:
                r = None
            if r:
                lo, hi = min(lo, r[0]), max(hi, r[1])
        return lo, hi

    def price_feed_health(self) -> Optional[Dict]:
        fd = self._feed()
        return fd.health() if fd is not None else None
    
    def _update_exchange_sl(self, symbol: str, sl_price: float):
        """🏦 НІЧОГО НЕ ШЛЕ НА БІРЖУ (вимога 12.10). Рівні угоди живуть ЛИШЕ
        в боті — біржа тримає тільки саму позицію. Новий SL уже записано в
        `pos['sl_price']`, і його виконує монітор бота."""
        return None

    def _exchange_sl_sync(self, symbol: str, pos: Dict) -> bool:
        """🏦 23.12: поставити на Bybit стоп = Manual SL угоди (немає SL → зняти).
        Результат ЧИТАЄМО: відмова → рядок у 🧾 Лог і `exchange_sl_err` на
        позиції (лінія на графіку показує, що біржа стоп НЕ тримає)."""
        if not getattr(self, 'bybit', None):
            pos['exchange_sl_err'] = 'немає конектора біржі'
            return False
        try:
            want = float(pos.get('manual_sl') or 0)
        except (TypeError, ValueError):
            want = 0.0
        ok = False
        try:
            ok = bool(self.bybit.set_trading_stop(symbol=symbol, stop_loss=want if want > 0 else 0))
        except Exception as e:
            print(f"[TM] exchange SL sync error for {symbol}: {e}")
        try:
            from detection.activity_log import log_activity
            if ok:
                pos['exchange_sl'] = want if want > 0 else None
                pos.pop('exchange_sl_err', None)
                log_activity(symbol, 'sltp',
                             (f'🏦 SL на біржі → {want:g}' if want > 0 else '🏦 SL на біржі знято'),
                             side=pos.get('side'), source='TM')
            else:
                pos['exchange_sl_err'] = 'біржа не прийняла стоп'
                log_activity(symbol, 'skipped',
                             '🏦 ⚠️ біржа НЕ прийняла SL — стоп тримає лише бот',
                             side=pos.get('side'), source='TM')
        except Exception:
            pass
        return ok

    def set_exchange_sl(self, symbol: str, on: bool) -> Dict:
        """🏦 23.12: увімкнути / вимкнути «SL на біржі» для РЕАЛЬНОЇ угоди."""
        with self._lock:
            pos = self._positions.get(symbol)
            if not pos:
                return {'ok': False, 'reason': f'{symbol}: реальної угоди немає'}
            pos['exchange_sl_on'] = bool(on)
        if on:
            ok = self._exchange_sl_sync(symbol, pos)
        else:
            ok = True
            if pos.get('exchange_sl'):
                try:
                    ok = bool(self.bybit.set_trading_stop(symbol=symbol, stop_loss=0))
                except Exception:
                    ok = False
                if ok:
                    pos['exchange_sl'] = None
                    pos.pop('exchange_sl_err', None)
        try:
            self._persist_positions()
        except Exception:
            pass
        return {'ok': ok, 'reason': '' if ok else 'біржа не прийняла зміну стопу',
                'exchange_sl': pos.get('exchange_sl')}

    def _strip_exchange_sltp(self, symbol: str, pos: Dict) -> None:
        """🏦 Знімає з біржі SL/TP, поставлені ДО вимоги 12.10 (тоді
        `place_order` слав їх разом з ордером). Один раз на позицію: успіх →
        `exchange_sltp=False`; відмова → один рядок у 🧾 Лог і повтор не
        частіше ніж раз на 5 хв. Зовнішні (✋ відкриті на біржі руками)
        позиції НЕ чіпаємо — там рівні ставила людина на самій біржі."""
        if pos.get('exchange_sltp') is False:
            return
        if 'external' in str(pos.get('opened_by') or '').lower():
            return
        if not (pos.get('sl_price') or pos.get('tp_price')):
            pos['exchange_sltp'] = False
            return
        now = time.time()
        if now - float(pos.get('_strip_sltp_at') or 0) < 300:
            return
        pos['_strip_sltp_at'] = now
        ok = False
        try:
            ok = bool(self.bybit.set_trading_stop(symbol=symbol,
                                                  stop_loss=0, take_profit=0))
        except Exception as e:
            print(f"[TM] strip exchange SL/TP error for {symbol}: {e}")
        try:
            from detection.activity_log import log_activity
            if ok:
                pos['exchange_sltp'] = False
                log_activity(symbol, 'sltp',
                             '🏦 SL/TP знято з біржі — рівні угоди тепер '
                             'контролює лише бот', side=pos.get('side'),
                             source='TM')
            elif not pos.get('_strip_sltp_warned'):
                pos['_strip_sltp_warned'] = True
                log_activity(symbol, 'skipped',
                             '🏦 ⚠️ НЕ вдалось зняти SL/TP з біржі — вони ще '
                             'стоять на Bybit (повтор раз на 5 хв)',
                             side=pos.get('side'), source='TM')
        except Exception:
            pass
        try:
            self._persist_positions()
        except Exception:
            pass
    
    # ============================================================
    # Tradeable list (mirrored from scanner watchlist)
    # ============================================================
    
    def _is_tradeable(self, symbol: str) -> bool:
        """Check if symbol is in scanner's tradeable list."""
        if not getattr(self, 'scanner', None):
            return False
        try:
            tradeable = self.scanner.get_tradeable_symbols()
            return symbol in tradeable
        except:
            return False

    def _at_max_positions(self) -> bool:
        """Check if we've reached the max_open_positions limit for REAL trades.
        Returns True if limit reached, False otherwise."""
        max_pos = self._settings.get('max_open_positions', 10)
        with self._lock:
            current_count = len(self._positions)
        return current_count >= max_pos

    def real_open_possible(self, symbol: str) -> bool:
        """📒 Чи піде НОВЕ відкриття цієї монети в РЕАЛЬНУ книгу — те саме
        правило, що `route_book` у `manual_open`: TM увімкнено · TRD ✓ ·
        стеля `max_open_positions` не вичерпана."""
        try:
            return bool(self.is_enabled() and self._is_tradeable(symbol)
                        and not self._at_max_positions())
        except Exception:
            return False

    def blocks_new_open(self, symbol: str, book: Optional[str] = None) -> bool:
        """🏦 Trade Manager має ПРІОРИТЕТ (вимога 27.10): paper-угода Test Mode
        НЕ блокує реальну. Нове відкриття блокує:
          • реальна позиція по монеті — завжди;
          • paper-позиція — ЛИШЕ коли реальна книга недоступна (тоді нове
            відкриття теж пішло б у paper, а друга paper по тій самій монеті
            неможлива)."""
        with self._lock:
            has_real = symbol in self._positions
            has_paper = symbol in self._shadow_positions
        fb = forced_book(book)
        if fb == 'real':      # ✋ явно обрана книга — блокує лише своя позиція
            return has_real
        if fb == 'paper':
            return has_paper
        if has_real:
            return True
        if has_paper:
            return not self.real_open_possible(symbol)
        return False

    # ============================================================
    # State / queries
    # ============================================================
    
    def _compute_hold_score(self, pos: Dict) -> Optional[Dict]:
        """SMC Hold-Confidence for one open position. Cached per-symbol for
        HOLD_SCORE_TTL seconds. Returns the analyzer dict or None on failure
        (UI then simply shows no badge). Pure analysis — never acts."""
        HOLD_SCORE_TTL = 45
        sym = pos.get('symbol')
        if not sym:
            return None
        now = time.time()
        cached = self._hold_cache.get(sym)
        if cached and (now - cached[0]) < HOLD_SCORE_TTL:
            return cached[1]
        try:
            from detection.hold_analyzer import analyze_hold
            # LTF klines from the scanner cache (the TF the bot trades).
            ltf = None
            htf = None
            if self.scanner is not None:
                getc = getattr(self.scanner, '_get_cached_klines', None)
                if callable(getc):
                    ltf = getc(sym)
                else:
                    # fall back to raw cache structure used elsewhere
                    cache = getattr(self.scanner, '_cache', {})
                    entry = cache.get(sym) or {}
                    ltf = entry.get('klines')
                gethtf = getattr(self.scanner, '_get_cached_htf_klines', None)
                if callable(gethtf):
                    htf = gethtf(sym)
            if not ltf:
                return None
            result = analyze_hold(pos, ltf, htf)
            if not result.get('ok'):
                self._hold_cache[sym] = (now, None)
                return None
            self._hold_cache[sym] = (now, result)
            return result
        except Exception as e:
            print(f"[TM] hold-score error for {sym}: {e}")
            return None

    def _refresh_live_positions(self, force: bool = False):
        """Pull a fresh exchange-truth snapshot of open positions from Bybit,
        throttled so frequent UI polls don't hammer the API. The reconcile loop
        also refreshes this cache on its own cadence; this keeps it current
        between reconcile ticks so the UI never shows stale exchange numbers.
        """
        if not self.bybit or not self._positions:
            return
        now = time.time()
        if not force and (now - self._live_positions_at) < self._live_refresh_min_interval:
            return
        try:
            if hasattr(self.bybit, 'get_positions_checked'):
                live, ok = self.bybit.get_positions_checked()
            else:
                live, ok = (self.bybit.get_positions() or []), True
            if ok:
                self._live_positions = {p['symbol']: p for p in live
                                        if p.get('symbol')}
                self._live_positions_at = now
        except Exception as e:
            print(f"[TM] live positions refresh error: {e}")

    def get_state(self) -> Dict:
        # Refresh the exchange-truth snapshot (throttled) BEFORE taking the lock
        # so open-position figures match Bybit exactly, not our approximation.
        self._refresh_live_positions()
        with self._lock:
            positions = []
            for sym, pos in self._positions.items():
                live = self._live_positions.get(sym)
                # Exchange truth wins: entry = Bybit avgPrice, qty = Bybit size,
                # current = Bybit markPrice, PnL = Bybit unrealisedPnl. We only
                # fall back to our own values when the live snapshot is missing
                # (e.g. API down) — never invent numbers.
                if live and live.get('entry_price', 0) > 0:
                    entry = live['entry_price']
                    live_qty = live.get('size') or pos.get('qty')
                    mark = live.get('mark_price') or 0
                    current = mark if mark > 0 else (
                        self._get_current_price(sym, cache_only=True) or entry)
                    unreal = live.get('unrealized_pnl')
                else:
                    entry = pos['entry_price']
                    live_qty = pos.get('qty')
                    current = self._get_current_price(sym, cache_only=True) or entry
                    unreal = None
                if pos['side'] == 'LONG':
                    pnl_pct = (current - entry) / entry * 100
                else:
                    pnl_pct = (entry - current) / entry * 100
                synced = bool(live and live.get('entry_price', 0) > 0)
                pos_dict = {
                    **pos,
                    'entry_price': entry,
                    'qty': live_qty,
                    'current_price': current,
                    'pnl_pct': round(pnl_pct, 3),
                    # Source flag the UI reads to show a ⇄ "synced with Bybit"
                    # marker. 'bybit' = exchange-truth, 'approx' = our fallback.
                    'pnl_source': 'bybit' if synced else 'approx',
                    # ⚡ Вік / джерело ціни, за якою монітор судить виходи.
                    'px': self.price_meta(sym),
                }
                if unreal is not None:
                    pos_dict['pnl_usd'] = round(unreal, 4)
                if synced:
                    # Exchange size is the truth for the displayed qty too —
                    # the UI prefers remaining_qty, so keep it in sync.
                    pos_dict['remaining_qty'] = live_qty
                if live:
                    pos_dict['mark_price'] = live.get('mark_price')
                    pos_dict['liq_price'] = live.get('liq_price')
                    pos_dict['leverage'] = live.get('leverage')
                    pos_dict['position_value'] = live.get('position_value')
                # 💰 Нетто з плечем і комісіями (плече — з Bybit, інакше з
                # налаштувань; комісія — `paper_fee_pct`, той самий taker-тариф).
                _lev = (live or {}).get('leverage') or self._settings.get('leverage', 10)
                pos_dict['pnl_net'] = real_pnl_net(
                    pos['side'], entry, current, live_qty, _lev,
                    self._settings.get('paper_fee_pct', 0.055), unreal)
                # Attach Health Score (None when feature disabled)
                health = self._compute_health(pos, is_shadow=False)
                if health is not None:
                    pos_dict['health'] = health
                # Attach SMC Hold-Confidence (None on failure → no badge)
                hold = self._compute_hold_score(pos_dict)
                if hold is not None:
                    pos_dict['hold'] = hold
                positions.append(_lite_trade(pos_dict))
            
            # ⚡ Жива стрічка = ЛИШЕ останні STATE_CLOSED_LIMIT записів (легкий
            # полінг). ВСЮ історію (total_closed) показує кнопка «📚 За весь час
            # (БД)» окремим запитом /api/trade-archive/export — щоб щосекундний
            # /api/tm/state НЕ серіалізував тисячі рядків (це й гальмувало сторінку).
            closed = [_lite_trade(c) for c in self._closed_trades[-STATE_CLOSED_LIMIT:]]

            # Stats — real (ТА САМА closed_stats, що й статистика за період)
            # ✂️ 14.12: часткові виходи ще відкритих угод — окремі рядки + у P&L
            real_parts = part_rows_of(self._positions, False)
            real_stats = closed_stats(self._closed_trades, real_parts)
            
            # Shadow positions snapshot
            shadow_positions = []
            for sym, pos in self._shadow_positions.items():
                current = self._get_current_price(sym, cache_only=True) or pos['entry_price']
                entry = pos['entry_price']
                if pos['side'] == 'LONG':
                    pnl_pct = (current - entry) / entry * 100
                else:
                    pnl_pct = (entry - current) / entry * 100
                pos_dict = {
                    **pos,
                    'current_price': current,
                    'pnl_pct': round(pnl_pct, 3),
                    'px': self.price_meta(sym),
                }
                # 🧪 Віртуальний $: нетто з плечем і комісіями (розмір paper).
                _psz = self._paper_size_of(pos)
                if _psz:
                    pos_dict['paper_size'] = {k: _psz.get(k) for k in
                                              ('margin', 'notional', 'lev', 'qty', 'mode', 'late')}
                    pos_dict['pnl_net'] = self._paper_view(sym, pos, current)
                health = self._compute_health(pos, is_shadow=True)
                if health is not None:
                    pos_dict['health'] = health
                hold = self._compute_hold_score(pos_dict)
                if hold is not None:
                    pos_dict['hold'] = hold
                shadow_positions.append(_lite_trade(pos_dict))
            shadow_closed = [_lite_trade(c) for c in self._shadow_closed[-STATE_CLOSED_LIMIT:]]  # жива стрічка — останні N
            
            # Stats — shadow: ТА САМА closed_stats, що й для реальних (панель
            # 🧪 P&L paper малює ті самі картки; $ = нетто paper з комісіями).
            sh_parts = part_rows_of(self._shadow_positions, True)
            sh_stats = closed_stats(self._shadow_closed, sh_parts)
            
            # Entry Score validation stats — break down win rate by verdict
            # so the user can see whether the scorer's "good" predictions
            # actually outperform "marginal" / "poor" picks. This is the
            # core feedback loop for tuning weights and threshold.
            entry_stats = self._compute_entry_score_stats(self._closed_trades)
            entry_stats_shadow = self._compute_entry_score_stats(self._shadow_closed)
            
            return {
                'enabled': self.is_enabled(),
                'running': self._running,
                'tick_count': self._tick_count,
                'errors': self._errors,
                'positions': positions,
                'closed_trades': closed,
                'closed_parts': real_parts,
                'shadow_closed_parts': sh_parts,
                'stats': {**real_stats, 'entry_score_breakdown': entry_stats},
                'shadow_positions': shadow_positions,
                'price_feed': self.price_feed_health(),
                'shadow_closed': shadow_closed,
                'shadow_stats': {**sh_stats, 'entry_score_breakdown': entry_stats_shadow},
                'paper_account': self._paper_account_locked(shadow_positions),
                'settings': dict(self._settings),
            }
    
    @staticmethod
    def _compute_entry_score_stats(closed_trades: List[Dict]) -> Dict:
        """For each verdict bucket (good / marginal / poor / unknown),
        compute count, win rate, average PnL%. The 'unknown' bucket
        catches trades that closed before Entry Score existed (or while
        the feature was disabled), so older history doesn't skew totals.
        """
        buckets = {'good': [], 'marginal': [], 'poor': [], 'unknown': []}
        for c in closed_trades:
            es = c.get('entry_score') or {}
            v = es.get('verdict') if isinstance(es, dict) else None
            bucket = v if v in ('good', 'marginal', 'poor') else 'unknown'
            buckets[bucket].append(c)
        
        result = {}
        for name, trades in buckets.items():
            n = len(trades)
            if n == 0:
                result[name] = {'count': 0, 'win_rate': None, 'avg_pnl_pct': None}
                continue
            wins = sum(1 for t in trades if (t.get('pnl_pct') or 0) > 0)
            avg = sum((t.get('pnl_pct') or 0) for t in trades) / n
            result[name] = {
                'count': n,
                'win_rate': round(wins / n * 100, 1),
                'avg_pnl_pct': round(avg, 2),
            }
        return result
    
    def closed_all(self, shadow: bool = False):
        """28.12: копія ПОВНОЇ історії закритих угод книги (та сама, що
        stats_for_period) — для видів угод і «Останніх закритих» інфосайту."""
        with self._lock:
            return list(self._shadow_closed if shadow else self._closed_trades)

    def stats_for_period(self, t_from=None, t_to=None, shadow: bool = False, keep=None) -> Dict:
        """Статистика закритих угод за період [t_from, t_to) (epoch-секунди за
        closed_at; None = без межі). Джерело — ті самі записи й та сама
        closed_stats, що панель «за весь час». `keep` (28.12) — предикат
        запису: фільтр P&L за видами угод (усе, і база «% депозиту» теж)."""
        with self._lock:
            src = list(self._shadow_closed if shadow else self._closed_trades)
            parts = part_rows_of(getattr(self, '_shadow_positions' if shadow else '_positions', None) or {}, shadow)
        all_src, all_parts = src, parts     # база «% депозиту» — увесь рахунок
        if keep is not None:
            src = [c for c in src if keep(c)]
            parts = [c for c in parts if keep(c)]
        lo = float(t_from) if t_from not in (None, '') else None
        hi = float(t_to) if t_to not in (None, '') else None
        sel = [c for c in src
               if (lo is None or float(c.get('closed_at') or 0) >= lo)
               and (hi is None or float(c.get('closed_at') or 0) < hi)]
        psel = [c for c in parts
                if (lo is None or float(c.get('closed_at') or 0) >= lo)
                and (hi is None or float(c.get('closed_at') or 0) < hi)]
        st = closed_stats(sel, psel)
        st['entry_score_breakdown'] = self._compute_entry_score_stats(sel)
        st['from'], st['to'] = lo, hi
        st['oldest_at'] = float(all_src[0].get('closed_at') or 0) if all_src else None
        # 💰 База «% депозиту»: баланс на ПОЧАТОК періоду = поточний баланс
        # мінус усе, що закрилось ВІДТОДІ (і в періоді, і після нього).
        st['pnl_since_from_usd'] = round(sum(
            _trade_usd(c) for c in list(all_src) + list(all_parts)
            if lo is None or float(c.get('closed_at') or 0) >= lo), 2)
        return st

    EXCH_STATS_TTL_SEC = 60.0
    EXCH_STATS_MAX_DAYS = 180

    def exchange_stats_for_period(self, t_from=None, t_to=None) -> Dict:
        """🏦 Панель P&L реальної книги з ФАКТУ Bybit за [t_from, t_to) + звірка з
        ботом (вимога 29.11). Кеш EXCH_STATS_TTL_SEC на період; без меж →
        від найстарішої закритої угоди бота (≤ EXCH_STATS_MAX_DAYS діб)."""
        now = time.time()
        with self._lock:
            src = list(self._closed_trades)
        hi = float(t_to) if t_to not in (None, '') else now
        hi = min(hi, now)
        if t_from not in (None, ''):
            lo = float(t_from)
        else:
            olds = [float(c.get('opened_at') or c.get('closed_at') or 0) for c in src]
            olds = [x for x in olds if x > 0]
            lo = (min(olds) - 3600) if olds else (now - 30 * 86400)
        lo = max(lo, now - self.EXCH_STATS_MAX_DAYS * 86400)
        key = (int(lo // 60), int(hi // 60))
        cache = getattr(self, '_exch_stats_cache', None)
        if cache is None:
            cache = self._exch_stats_cache = {}
        hit = cache.get(key)
        if hit and now - hit[0] < self.EXCH_STATS_TTL_SEC:
            return hit[1]
        bot_in = [c for c in src if lo <= float(c.get('closed_at') or 0) < hi]
        bot = closed_stats(bot_in)
        fn = getattr(self.bybit, 'get_closed_pnl_range', None) if self.bybit else None
        if not callable(fn):
            out = {'ok': False, 'reason': 'Bybit недоступний', 'bot': bot}
        else:
            recs, err = fn(lo, hi)
            if err:
                out = {'ok': False, 'reason': err, 'bot': bot}
                if hit:                      # біржа лягла — останній відомий факт
                    out = dict(hit[1], stale=True)
            else:
                recs = [r for r in recs
                        if lo <= int(r.get('updated_time') or r.get('created_time') or 0) / 1000.0 < hi]
                ex = exchange_period_stats(recs, src)
                out = {'ok': True, 'stats': ex, 'bot': bot,
                       'delta_usd': round(ex['total_pnl_usd'] - bot['total_pnl_usd'], 2),
                       'from': lo, 'to': hi, 'at': now}
        if out.get('ok') and not out.get('stale'):
            cache[key] = (now, out)
            if len(cache) > 32:
                for k in sorted(cache, key=lambda k: cache[k][0])[:len(cache) - 32]:
                    cache.pop(k, None)
        return out

    def trade_days(self, shadow: bool = False):
        """📅 Закриті угоди для календаря: [[closed_at, $ нетто, рух %]] —
        ті самі записи, що статистика за період. День рахує СТОРІНКА за
        годинником ПК (як межі періоду), тож тут лише час закриття."""
        with self._lock:
            src = list(self._shadow_closed if shadow else self._closed_trades)
        out = []
        for c in src:
            try:
                t = float(c.get('closed_at') or 0)
            except (TypeError, ValueError):
                continue
            if t > 0:
                out.append([round(t, 1), round(_trade_usd(c), 4),
                            round(float(c.get('pnl_pct') or 0), 4)])
        return out

    WALLET_TTL_SEC = 30.0

    def wallet_info(self, max_age: float = None) -> Dict:
        """💰 Баланс на біржі (USDT, UNIFIED) з кешем WALLET_TTL_SEC — сторінка
        питає раз на 30с, біржу не смикаємо частіше. Невдача НЕ кешується як
        «$0»: віддаємо попередній знімок (позначка stale) або ok=False.
        📈 23.12: `max_age` — свіжіший знімок для торгової панелі (доступна маржа)."""
        now = time.time()
        c = getattr(self, '_wallet_cache', None)
        ttl = self.WALLET_TTL_SEC if max_age is None else float(max_age)
        if c and now - c['at'] < ttl:
            return dict(c, cached=True)
        info = None
        try:
            fn = getattr(self.bybit, 'get_wallet_info', None)
            info = fn() if fn else None
        except Exception as e:
            print(f"[TM] wallet_info error: {e}")
        if info:
            self._wallet_cache = dict(info, ok=True, at=now)
            return dict(self._wallet_cache)
        if c:
            return dict(c, stale=True)
        return {'ok': False, 'at': now,
                'reason': 'біржа не віддала баланс (немає API-ключа або помилка запиту)'}

    def manual_close(self, symbol: str, reason: str = 'manual') -> Dict:
        """Close a real position. Default reason 'manual' (UI button); callers
        like the WAIT-gate pass their own reason so the close is labelled
        correctly instead of always showing 'Manual'."""
        with self._lock:
            pos = self._positions.get(symbol)
        if not pos:
            return {'ok': False, 'reason': 'No open position for symbol'}
        current = self._get_current_price(symbol) or pos['entry_price']
        self._close_position(symbol, current, reason=reason)
        return {'ok': True}
    
    def manual_close_shadow(self, symbol: str, reason: str = 'manual') -> Dict:
        """Close a paper position. See manual_close re: reason."""
        with self._lock:
            pos = self._shadow_positions.get(symbol)
        if not pos:
            return {'ok': False, 'reason': 'No open paper position for symbol'}
        current = self._get_current_price(symbol) or pos['entry_price']
        self._close_shadow(symbol, current, reason=reason)
        return {'ok': True}

    def manual_close_all_shadow(self, reason: str = 'manual') -> Dict:
        """✋ Закрити ВСІ paper-позиції однією дією (кнопка над таблицею
        «Open Paper Positions»). Реальні угоди НЕ чіпаються. Кожна позиція
        проходить звичайний `manual_close_shadow`, тож архів, лог і
        чистка черг (`note_manual_close`) — як при поштучному закритті."""
        with self._lock:
            syms = list(self._shadow_positions.keys())
        closed, failed = [], []
        for sym in syms:
            try:
                r = self.manual_close_shadow(sym, reason=reason)
                if r.get('ok'):
                    closed.append(sym)
                else:
                    failed.append({'symbol': sym, 'reason': r.get('reason', 'unknown')})
            except Exception as e:
                failed.append({'symbol': sym, 'reason': str(e)})
        return {'ok': True, 'closed': closed, 'failed': failed}

    def close_all_with_queue(self, reason: str = 'auto_gate_wait',
                              throttle_secs: float = 0.4) -> Dict:
        """Close EVERY open position — real (💼 Trade Manager) and paper
        (🧪 Test Mode) — one at a time through a throttled queue.

        Why a queue (2026-06-14): firing N close orders at the exchange
        simultaneously risks rate-limit rejections and partially-filled
        closes, which can leave a position half-open on Bybit. Closing
        sequentially with a small gap lets each reduce-only order confirm
        before the next, so the exchange isn't overwhelmed and every
        position fully closes. Paper positions don't hit the exchange but
        go through the same queue for consistent ordering/logging.

        Returns {ok, closed_real, closed_shadow, failed}.
        """
        import time as _t
        # Snapshot the symbol lists under lock, then release so each close
        # (which re-acquires the lock) doesn't deadlock.
        with self._lock:
            real_syms = list(self._positions.keys())
            shadow_syms = list(self._shadow_positions.keys())
        closed_real, closed_shadow, failed = [], [], []

        for sym in real_syms:
            try:
                r = self.manual_close(sym, reason=reason)
                if r.get('ok'):
                    closed_real.append(sym)
                else:
                    failed.append({'symbol': sym, 'kind': 'real',
                                   'reason': r.get('reason', 'unknown')})
            except Exception as e:
                failed.append({'symbol': sym, 'kind': 'real', 'reason': str(e)})
            _t.sleep(throttle_secs)     # let the exchange confirm before next

        for sym in shadow_syms:
            try:
                r = self.manual_close_shadow(sym, reason=reason)
                if r.get('ok'):
                    closed_shadow.append(sym)
                else:
                    failed.append({'symbol': sym, 'kind': 'shadow',
                                   'reason': r.get('reason', 'unknown')})
            except Exception as e:
                failed.append({'symbol': sym, 'kind': 'shadow', 'reason': str(e)})
            _t.sleep(throttle_secs)

        if closed_real or closed_shadow:
            print(f"[TM] close_all_with_queue ({reason}): "
                  f"real={len(closed_real)} shadow={len(closed_shadow)} "
                  f"failed={len(failed)}")
        return {'ok': True, 'closed_real': closed_real,
                'closed_shadow': closed_shadow, 'failed': failed,
                'reason': reason}
    
    @staticmethod
    def _record_manual_hist(pos: Dict, field: str, value):
        """Append a Manual SL/TP level to the position's change-history so the
        chronology can show ALL levels that ever applied during the trade
        (not just the last one). field='sl'|'tp'. Only real set-values are kept
        (clears are simply not appended); consecutive duplicates are skipped."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if v <= 0:
            return
        key = 'manual_sl_hist' if field == 'sl' else 'manual_tp_hist'
        hist = pos.get(key)
        if not isinstance(hist, list):
            hist = []
            pos[key] = hist
        v = round(v, 10)
        if not hist or hist[-1] != v:
            hist.append(v)

    def _fmt_manual_hist(self, pos: Dict) -> str:
        """Compact «Manual SL: a → b · Manual TP: c» summary of ALL levels that
        applied during the trade — for the close chronology entry. Ensures the
        CURRENT value is included even if a setter path missed the history."""
        def _seq(histkey, curkey):
            seq = list(pos.get(histkey) or [])
            cur = pos.get(curkey)
            try:
                cur = float(cur) if cur is not None else None
            except (TypeError, ValueError):
                cur = None
            if cur and cur > 0:
                cur = round(cur, 10)
                if not seq or seq[-1] != cur:
                    seq.append(cur)
            return seq
        parts = []
        sls = _seq('manual_sl_hist', 'manual_sl')
        tps = _seq('manual_tp_hist', 'manual_tp')
        if sls:
            _tf = str(pos.get('manual_sl_tf') or '').strip()
            parts.append('Manual SL: ' + ' → '.join(self._fmt_sltp(v) for v in sls)
                         + (f' ({_tf})' if _tf else ''))
        if tps:
            parts.append('Manual TP: ' + ' → '.join(self._fmt_sltp(v) for v in tps))
        return ' · '.join(parts)

    # 🏷 Походження рівня Manual SL/TP. Пишеться в `manual_sl_src`/`manual_tp_src`
    # на позиції, щоб і UI (колір поля), і 🧾 Лог розрізняли «поставив БОТ» від
    # «змінив КОРИСТУВАЧ». Раніше цього не було зовсім: `update_manual_sl_tp`
    # ЗАВЖДИ логував «Користувач: Manual SL → …», навіть коли рівень виставив
    # двигун Черги-4 чи авто-SL — і в таблиці два різні за природою рівні
    # виглядали однаково.
    SRC_AUTO = 'auto'
    SRC_USER = 'user'

    def update_manual_sl_tp(self, symbol: str, manual_sl=None,
                              manual_tp=None, is_shadow: bool = False,
                              origin: str = 'user',
                              origin_label: str = None,
                              manual_tp1=None, quiet: bool = False,
                              origin_tf: str = None) -> Dict:
        """Set or clear the per-position manual SL/TP override.

        `origin` — ХТО ставить рівень: 'user' (руками з UI, дефолт — щоб усі
        наявні виклики поводились як раніше) або 'auto' (двигун бота).
        `origin_label` — людський підпис джерела для логу («Черга-4 · 1H OB»,
        «Авто-SL з OB», «Q3-VOB»…). Записується в `manual_sl_src`/`manual_tp_src`
        та `manual_sl_by`/`manual_tp_by` на позиції.

        `manual_sl` / `manual_tp` semantics:
          - None  → leave field unchanged (this is how the UI can update
                    one without touching the other)
          - 0 / '' → CLEAR the field (no manual stop on that side)
          - >0  → set to that absolute price level
        
        VALIDATION (added 2026-06-08, fix for XAGUSDT premature close):
        For 'set' operations, the level must be on the correct side of
        the CURRENT market price for the position's direction. Otherwise
        the next monitor tick would trigger an instant exit because the
        "trigger condition" is already true.
        
            LONG  · manual_sl must be < current_price (stop fires on drop)
            LONG  · manual_tp must be > current_price (take fires on rise)
            SHORT · manual_sl must be > current_price (stop fires on rise)
            SHORT · manual_tp must be < current_price (take fires on drop)
        
        We validate against CURRENT price, not entry, because the user may
        want to lock in profit after the position has moved favorably (e.g.
        SHORT opened at 75, price now at 67 — SL=70 is valid: it's above
        current 67, below entry 75, locking partial profit if price rises).
        
        On validation failure, returns {ok: false, reason: '...',
        validation: true}, and NOTHING is mutated. The frontend uses
        `validation: true` to alert the user (vs the benign "position
        already closed" reason which is silent).
        
        Returns ok plus the updated position dict (with normalized fields).
        Persists immediately so a server restart preserves the override.
        """
        def _parse(v):
            """Returns ('skip',), ('clear',) or ('set', float)."""
            if v is None:
                return ('skip',)
            try:
                f = float(v)
            except (TypeError, ValueError):
                return ('skip',)
            if f <= 0:
                return ('clear',)
            return ('set', f)
        
        sl_op = _parse(manual_sl)
        tp_op = _parse(manual_tp)
        # 🎯 TP-1 — ЧАСТКОВА фіксація. Той самий бік, що й TP-2 (обидва «в
        # прибуток»), тож і валідація та сама; різниця лише в тому, ЩО робить
        # спрацювання: TP-1 ріже частину, TP-2 закриває повністю.
        tp1_op = _parse(manual_tp1)
        
        store = self._shadow_positions if is_shadow else self._positions
        kind = 'shadow' if is_shadow else 'real'
        
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return {'ok': False,
                        'reason': f'No open {kind} position for {symbol}'}
            # 📌 Manual: рівні веде ЛЮДИНА. Бот (трейл автопілота, TP-2 з
            # магніту, беззбиток, Q3-VOB, Черга-4, POC) їх не змінює —
            # це ЄДИНИЙ вузол, через який ідуть усі ці шляхи.
            if origin == self.SRC_AUTO and self._manual_locked(pos):
                return {'ok': False, 'manual_lock': True,
                        'reason': '📌 Manual — рівні веде оператор, бот їх не змінює'}
            # ✋ SL, ЗНЯТИЙ ОПЕРАТОРОМ, бот не повертає (вимога 12.10). Решта
            # полів того самого виклику (TP) застосовується як звичайно.
            if (origin == self.SRC_AUTO and sl_op[0] == 'set'
                    and self._sl_cleared_by_user(pos)):
                sl_op = ('skip',)
                if tp_op[0] == 'skip' and tp1_op[0] == 'skip':
                    return {'ok': False, 'sl_user_cleared': True,
                            'reason': '✋ Manual SL знято оператором — бот '
                                      'його не повертає'}
            
            # ✏️ 23.12 (вимога): «SL якщо виставлений вручну або змінений — то його
            # вже не потрібно автоматично змінювати». Рівень від ЛЮДИНИ жоден
            # автоматичний шлях (OB 15m-нагляд ШІ, беззбиток, трейли, Черга-4, QM)
            # не переписує і не знімає. TP того самого виклику — як звичайно.
            if (origin == self.SRC_AUTO and sl_op[0] in ('set', 'clear')
                    and pos.get('manual_sl') and pos.get('manual_sl_src') == self.SRC_USER):
                sl_op = ('skip',)
                if tp_op[0] == 'skip' and tp1_op[0] == 'skip':
                    return {'ok': False, 'sl_user_set': True,
                            'reason': '✏️ Manual SL виставлено вручну — бот його не змінює'}

            # === Directional validation ===
            # Only kicks in when at least one operation is 'set'. Skip and
            # clear operations are always safe. We snapshot the side and
            # entry price under the lock, then release the lock before
            # the price lookup (which may hit the network in the worst
            # case — we don't want to block other position monitors).
            side = pos.get('side')
            entry_price = pos.get('entry_price') or 0.0
        
        need_validation = (sl_op[0] == 'set') or (tp_op[0] == 'set') or (tp1_op[0] == 'set')
        if need_validation:
            # Use the live monitor's price source; fall back to entry if
            # market data isn't available right this instant. Falling back
            # to entry is a reasonable degraded mode — the user's level
            # will still be sane vs entry even if not vs current.
            current_price = self._get_current_price(symbol) or entry_price
            if current_price <= 0:
                return {'ok': False,
                        'reason': f'Cannot validate: no price available for {symbol}',
                        'validation': True}
            
            errors = []
            if sl_op[0] == 'set':
                level = sl_op[1]
                if side == 'LONG' and not (level < current_price):
                    errors.append(
                        f"SL ${level} must be BELOW current price ${current_price:.6g} "
                        f"for LONG (stop fires when price drops)")
                elif side == 'SHORT' and not (level > current_price):
                    errors.append(
                        f"SL ${level} must be ABOVE current price ${current_price:.6g} "
                        f"for SHORT (stop fires when price rises)")
            if tp_op[0] == 'set':
                level = tp_op[1]
                if side == 'LONG' and not (level > current_price):
                    errors.append(
                        f"TP ${level} must be ABOVE current price ${current_price:.6g} "
                        f"for LONG (take fires when price rises)")
                elif side == 'SHORT' and not (level < current_price):
                    errors.append(
                        f"TP ${level} must be BELOW current price ${current_price:.6g} "
                        f"for SHORT (take fires when price drops)")
            
            if tp1_op[0] == 'set':
                level = tp1_op[1]
                if side == 'LONG' and not (level > current_price):
                    errors.append(
                        f"TP-1 ${level} must be ABOVE current price "
                        f"${current_price:.6g} for LONG")
                elif side == 'SHORT' and not (level < current_price):
                    errors.append(
                        f"TP-1 ${level} must be BELOW current price "
                        f"${current_price:.6g} for SHORT")
            if errors:
                # Reject atomically — nothing gets applied. User must
                # correct the input. This is the fix that prevents the
                # XAGUSDT-style premature close.
                msg = 'Invalid SL/TP for ' + side + ' ' + symbol + ': ' + '; '.join(errors)
                print(f"[TM] 🚫 Manual SL/TP rejected for {symbol} ({kind}): {msg}")
                return {'ok': False, 'reason': msg, 'validation': True}
        
        # All validations passed (or none were needed) — apply now.
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                # Position closed between our checks and now. Edge race
                # but possible. Bail out with benign reason.
                return {'ok': False,
                        'reason': f'No open {kind} position for {symbol}'}
            
            _src = self.SRC_AUTO if origin == self.SRC_AUTO else self.SRC_USER
            if sl_op[0] == 'set':
                _sv = self._round_sltp_value(sl_op[1])
                pos['manual_sl'] = _sv
                pos['manual_sl_src'] = _src
                pos['manual_sl_by'] = origin_label or ''
                if _src == self.SRC_USER:
                    pos.pop('sl_cleared_by_user', None)
                self._record_manual_hist(pos, 'sl', _sv)
                # Нове значення — знімаємо позначку «про замок уже сказано»,
                # щоб пояснення зʼявилось у лозі й для цього рівня.
                pos.pop('_pilot_sl_user_lock', None)
                # 🏷 TF джерела — ЛИШЕ для рівня, поставленого БОТОМ. Ручний
                # рівень позначку СТИРАЄ (вимога 24.09): таймфрейму в нього немає.
                _tft = (sl_tf_tag(origin_label, origin_tf)
                        if _src == self.SRC_AUTO else '')
                if _tft:
                    pos['manual_sl_tf'] = _tft
                else:
                    pos.pop('manual_sl_tf', None)
            elif sl_op[0] == 'clear':
                pos.pop('manual_sl', None)
                pos.pop('manual_sl_src', None)
                pos.pop('manual_sl_by', None)
                pos.pop('manual_sl_tf', None)
                pos.pop('_pilot_sl_user_lock', None)
                # ✋ Поле очистила ЛЮДИНА → воно лишається порожнім: жоден
                # авто-шлях бота стоп назад не ставить (вимога 12.10).
                if _src == self.SRC_USER:
                    pos['sl_cleared_by_user'] = True
            # ⚖️ Позначка «стоп у беззбитку» належить рівню, а не угоді: щойно
            # ОПЕРАТОР вписав/зняв свій SL, зелений колір більше не чесний.
            # Автоматичний трейл позначку зберігає — угода й далі без ризику.
            if sl_op[0] in ('set', 'clear') and _src == self.SRC_USER:
                pos.pop('sl_breakeven', None)

            if tp1_op[0] == 'set':
                _t1 = self._round_sltp_value(tp1_op[1])
                pos['manual_tp1'] = _t1
                pos['manual_tp1_src'] = _src
                pos['manual_tp1_by'] = origin_label or ''
                # Новий рівень TP-1 знімає позначку «вже спрацював»: оператор
                # свідомо ставить наступну ціль часткової фіксації.
                pos.pop('tp1_done', None)
            elif tp1_op[0] == 'clear':
                for _k in ('manual_tp1', 'manual_tp1_src', 'manual_tp1_by', 'tp1_done'):
                    pos.pop(_k, None)

            if tp_op[0] == 'set':
                _tv = self._round_sltp_value(tp_op[1])
                pos['manual_tp'] = _tv
                pos['manual_tp_src'] = _src
                pos['manual_tp_by'] = origin_label or ''
                self._record_manual_hist(pos, 'tp', _tv)
                # ✋ Рівень ПОВЕРНУВСЯ → знімаємо замок «оператор зняв TP-2»
                # і позначки «про це вже сказано», щоб пояснення зʼявилось
                # знову, якщо рівень знімуть удруге.
                if _src == self.SRC_USER:
                    pos.pop('pilot_tp_cleared', None)
                pos.pop('_pilot_take_user_lock', None)
                pos.pop('_tp_cleared_logged', None)
            elif tp_op[0] == 'clear':
                pos.pop('manual_tp', None)
                pos.pop('manual_tp_src', None)
                pos.pop('manual_tp_by', None)

            # ✏️ Оператор ЗНЯВ рівень руками → автопілот більше не має його
            # відновлювати. Без цієї позначки самолікування нижче
            # (`_pilot_tp_done`) прийняло б порожнє поле за «старий блоб» і
            # виставило рівень назад — тобто сперечалося б із людиною.
            if _src == self.SRC_USER and (tp_op[0] == 'clear' or tp1_op[0] == 'clear'):
                pos['pilot_tp_cleared'] = True

            # 🔄 РУЧНА ЗМІНА → АВТОПІЛОТ ПЕРЕРАХОВУЄТЬСЯ (вимога 30.09).
            if _src == self.SRC_USER and any(
                    op[0] in ('set', 'clear') for op in (sl_op, tp_op, tp1_op)):
                self._pilot_after_manual(symbol, pos, is_shadow,
                                         sl_op, tp_op, tp1_op)

            updated = dict(pos)
        
        # Persist outside the lock — DB call can be slow on Render with
        # PostgreSQL backend, no need to block monitors.
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception as e:
            print(f"[TM] manual SL/TP persist warn for {symbol}: {e}")

        # 🏦 23.12: «SL на біржі» (тумблер вікна заявки) — Manual SL дзеркалиться
        # на Bybit при КОЖНІЙ зміні (людина, трейл бота, беззбиток).
        if (not is_shadow and sl_op[0] in ('set', 'clear')
                and updated.get('exchange_sl_on')):
            self._exchange_sl_sync(symbol, self._positions.get(symbol) or updated)

        # 🏦 РЕАЛЬНА КНИГА: знятий TP-2 знімаємо Й НА БІРЖІ.
        # ⚠️ Без цього гейти всередині бота нічого не вартували: тейк, який
        # `place_order(take_profit=…)` поставив при відкритті, лишався на
        # Bybit, і біржа закривала позицію САМА — повз усю нашу логіку. Поле в
        # інтерфейсі порожнє, а на біржі тейк стоїть: рівно та розбіжність
        # «одне число у двох місцях», яку проєкт не допускає.
        # ⚠️ Скасувати можна лише явним `takeProfit="0"` — саме тому в
        # `bybit_connector.set_trading_stop` перевірка стала `is not None`.
        # ⚠️ Результат ЧИТАЄМО: відмова біржі означає, що тейк ТАМ ЛИШИВСЯ, і
        # мовчати про це не можна — оператор має знати, що угоду все одно
        # можуть закрити.
        if (not is_shadow and tp_op[0] == 'clear'
                and origin != self.SRC_AUTO
                and updated.get('exchange_sltp') is not False
                and updated.get('tp_price') and getattr(self, 'bybit', None)):
            _exok = False
            try:
                _exok = bool(self.bybit.set_trading_stop(symbol=symbol,
                                                         take_profit=0))
            except Exception as e:
                print(f"[TM] cancel exchange TP error for {symbol}: {e}")
            try:
                from detection.activity_log import log_activity
                if _exok:
                    log_activity(symbol, 'sltp',
                                 f'🏦 Біржовий тейк-профіт СКАСОВАНО разом із '
                                 f'Manual TP-2 (був '
                                 f'{self._fmt_price(updated.get("tp_price"))})',
                                 side=updated.get('side'), source='TM')
                else:
                    log_activity(symbol, 'skipped',
                                 f'🏦 ⚠️ НЕ вдалось скасувати біржовий '
                                 f'тейк-профіт '
                                 f'{self._fmt_price(updated.get("tp_price"))} — '
                                 f'він ЛИШИВСЯ на Bybit і може закрити позицію',
                                 side=updated.get('side'), source='TM')
            except Exception:
                pass

        # Log the change so operator can correlate with later closes.
        sl_disp = f"{updated.get('manual_sl')}" if 'manual_sl' in updated else '—'
        tp_disp = f"{updated.get('manual_tp')}" if 'manual_tp' in updated else '—'
        print(f"[TM] Manual SL/TP updated for {symbol} ({kind}): "
              f"SL={sl_disp} TP={tp_disp}")
        # 🧾 Activity log — ХТО поставив рівень видно з першого слова рядка.
        # Раніше тут ЗАВЖДИ стояло «Користувач:», навіть коли рівень виставив
        # двигун (Черга-4 / Q3-VOB / POC-сетап) — і лог вводив в оману.
        try:
            parts = []
            if sl_op[0] == 'set':
                parts.append(f"Manual SL → {self._fmt_sltp(updated.get('manual_sl'))}")
            elif sl_op[0] == 'clear':
                parts.append("Manual SL знято")
            if tp1_op[0] == 'set':
                parts.append(f"Manual TP-1 → {self._fmt_sltp(updated.get('manual_tp1'))}")
            elif tp1_op[0] == 'clear':
                parts.append("Manual TP-1 знято")
            if tp_op[0] == 'set':
                parts.append(f"Manual TP-2 → {self._fmt_sltp(updated.get('manual_tp'))}")
            elif tp_op[0] == 'clear':
                parts.append("Manual TP-2 знято")
            # `quiet=True` — виклик, який САМ пише змістовніший рядок
            # (автопілот). Позначку 🏷 походження і сам рівень це НЕ чіпає —
            # гаситься РІВНО дублювання в 🧾 Лозі («один рядок = одна подія»).
            if parts and not quiet:
                from detection.activity_log import log_activity
                _auto = (origin == self.SRC_AUTO)
                _who = (f"🤖 Бот{f' ({origin_label})' if origin_label else ''}"
                        if _auto else "✏️ Користувач")
                log_activity(symbol, 'sltp',
                             f'{_who}: ' + ' · '.join(parts)
                             + (' (paper)' if is_shadow else ''),
                             side=updated.get('side'),
                             source=('TM' if _auto else 'user'),
                             extra={'manual_sl': updated.get('manual_sl'),
                                    'manual_tp': updated.get('manual_tp'),
                                    'origin': (self.SRC_AUTO if _auto else self.SRC_USER)})
        except Exception:
            pass
        return {'ok': True, 'position': updated}
    
    def clear_manual_tps(self, symbol: str, is_shadow: bool = False) -> List[str]:
        """🤖 15.12: «бот контролює угоду» → поля Manual TP-1 / TP-2 очищаються,
        щоб цілі вела логіка бота, а не залишені рівні людини. НЕ як ручне
        зняття (`pilot_tp_cleared` не ставимо — інакше бот вважав би, що людина
        заборонила автоматичну фіксацію). Повертає перелік очищених полів."""
        store = self._shadow_positions if is_shadow else self._positions
        done = []
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return done
            saved = {k: pos.get(k) for k in TP_SAVE_KEYS}
            for k, lbl in (('manual_tp1', 'TP-1'), ('manual_tp', 'TP-2')):
                v = pos.get(k)
                try:
                    has = v is not None and float(v) > 0
                except (TypeError, ValueError):
                    has = bool(v)
                if has:
                    pos.pop(k, None)
                    done.append(lbl)
            if done:
                # ↩ 15.12: копія рівнів людини — повертаємо, якщо тумблер вимкнуть назад
                pos['bot_tp_saved'] = {k: saved[k] for k in saved if saved[k] is not None}
                for k in ('manual_tp_src', 'manual_tp_by', 'manual_tp1_src', 'manual_tp1_by',
                          'pilot_tp_cleared', 'pilot_tp_set', '_tp_cleared_logged'):
                    pos.pop(k, None)
        if done:
            try:
                if is_shadow:
                    self._persist_shadow_positions()
                else:
                    self._persist_positions()
            except Exception as e:
                print(f"[TM] clear_manual_tps persist error: {e}")
        return done

    def restore_manual_tps(self, symbol: str, is_shadow: bool = False) -> List[str]:
        """↩ 15.12: людина вимкнула «бот контролює» назад → повертаємо Manual TP-1 /
        TP-2, очищені `clear_manual_tps`. Рівень, що з'явився за цей час (бот або
        людина вже вписали інше), НЕ перезаписуємо; TP-1, що вже виконався, —
        не повертаємо. Копія знімається."""
        store = self._shadow_positions if is_shadow else self._positions
        done = []
        with self._lock:
            pos = store.get(symbol)
            sv = (pos or {}).get('bot_tp_saved')
            if not pos or not isinstance(sv, dict):
                return done
            pos.pop('bot_tp_saved', None)
            for k, lbl, extra in (('manual_tp1', 'TP-1', ('manual_tp1_src', 'manual_tp1_by')),
                                  ('manual_tp', 'TP-2', ('manual_tp_src', 'manual_tp_by'))):
                v = sv.get(k)
                try:
                    v = float(v) if v is not None else 0.0
                except (TypeError, ValueError):
                    v = 0.0
                cur = pos.get(k)
                try:
                    busy = cur is not None and float(cur) > 0
                except (TypeError, ValueError):
                    busy = bool(cur)
                if v <= 0 or busy or (k == 'manual_tp1' and pos.get('tp1_done')):
                    continue
                pos[k] = v
                for e in extra:
                    if sv.get(e) is not None:
                        pos[e] = sv[e]
                done.append(lbl)
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception as e:
            print(f"[TM] restore_manual_tps persist error: {e}")
        return done

    def set_ai_escort(self, symbol: str, on: bool, is_shadow: bool = False) -> bool:
        """🤖 21.12: угоду супроводжує ШІ бота (`_ai_owned` → вихід ШІ, фіксація
        прибутку, трейл, кульмінація). Вмикає тумблер «бот контролює угоду»
        в таблиці відкритих угод інфосайту. → чи змінено."""
        store = self._shadow_positions if is_shadow else self._positions
        with self._lock:
            pos = store.get(str(symbol or '').upper())
            if not pos:
                return False
            if on:
                pos['ai_escort'] = True
                pos.setdefault('ai_escort_at', time.time())
                # 🤖 24.12 (вимога): «бот контролює» = керування рівнями ПЕРЕХОДИТЬ
                # до бота. Рівні людини стають рівнями бота (позначка `auto`),
                # заборони «людина зняла SL / TP» знімаються — далі SL / TP
                # бот змінює сам (трейл, беззбиток, фіксація, OB-нагляд).
                hand_over_levels(pos, self.SRC_AUTO)
            else:
                pos.pop('ai_escort', None)
                pos.pop('ai_escort_at', None)
                # ✋ назад до ручного керування: рівні, що стоять, — знову рівні людини
                hand_over_levels(pos, self.SRC_USER)
        try:
            (self._persist_shadow_positions if is_shadow else self._persist_positions)()
        except Exception:
            pass
        return True

    def update_manual_mode(self, symbol: str, enabled: bool,
                            is_shadow: bool = False) -> Dict:
        """Toggle per-position MANUAL MODE.
        
        When manual_mode=True for a position:
          - Automatic exits (SL, TP, time stop, HTF flip, Reverse SMC,
            CHoCH/BOS triggers, trailing updates, BE updates) are
            BYPASSED. The only things that can close the position are:
              1. Manual SL / Manual TP per-position price levels
              2. The user clicking "Close" in the UI (force close)
          - New SMC signals on this symbol are IGNORED — no new open,
            no reverse. The user has taken full control of this trade.
        
        When manual_mode=False (default), all automatic logic runs as
        usual — current strategy behavior is unchanged. This is purely
        an opt-in escape hatch for trades the user wants to manage by
        hand without disabling TM globally.
        
        Works for both real and shadow positions — only `is_shadow`
        selects which store.
        """
        store = self._shadow_positions if is_shadow else self._positions
        kind = 'shadow' if is_shadow else 'real'
        
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return {'ok': False,
                        'reason': f'No open {kind} position for {symbol}'}
            pos['manual_mode'] = bool(enabled)
            if enabled:
                pos['was_manual'] = True   # sticky — mark the CLOSED trade as hand-managed
            updated = dict(pos)
        
        # Persist outside the lock
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception as e:
            print(f"[TM] manual mode persist warn for {symbol}: {e}")
        
        state = 'ON' if enabled else 'OFF'
        print(f"[TM] Manual mode {state} for {symbol} ({kind}): "
              f"new signals/auto-exits {'ignored' if enabled else 'active'}")
        return {'ok': True, 'position': updated, 'manual_mode': bool(enabled)}

    def update_breakeven_close(self, symbol: str, enabled: bool,
                                is_shadow: bool = False) -> Dict:
        """🟰 Arm/disarm per-position breakeven auto-close («🎯 БЗ»).

        The breakeven LINE = entry ± the round-trip fee buffer (breakeven_fee_pct).
        We remember which SIDE of that line the trade is on when armed, and close
        it the moment price REACHES the line from that side — so the result is
        never a loss («хоча б не в мінус»):
          • armed while IN LOSS  → exit as soon as price recovers to breakeven.
          • armed while IN PROFIT → floor: exit if price falls back to breakeven.
        Can be armed in ANY PnL state (unlike a classic SL-at-entry, which a
        losing trade can't accept). Fires even in manual mode."""
        store = self._shadow_positions if is_shadow else self._positions
        kind = 'shadow' if is_shadow else 'real'
        with self._lock:
            pos = store.get(symbol)
            if not pos:
                return {'ok': False, 'reason': f'No open {kind} position for {symbol}'}
            if enabled:
                try:
                    entry = float(pos.get('entry_price') or 0)
                except (TypeError, ValueError):
                    entry = 0.0
                if entry <= 0:
                    return {'ok': False, 'reason': 'no entry price'}
                fee = float(self._settings.get('breakeven_fee_pct', 0.12) or 0.0) / 100.0
                is_long = pos.get('side') == 'LONG'
                be = entry * (1 + fee) if is_long else entry * (1 - fee)
                cp = self._live_price(symbol) or entry
                # profit side: LONG price ≥ be, SHORT price ≤ be.
                in_profit = (cp >= be) if is_long else (cp <= be)
                pos['breakeven_close'] = True
                pos['be_close_price'] = round(be, 10)
                pos['be_close_side'] = 'profit' if in_profit else 'loss'
            else:
                pos.pop('breakeven_close', None)
                pos.pop('be_close_price', None)
                pos.pop('be_close_side', None)
            updated = dict(pos)
        try:
            if is_shadow:
                self._persist_shadow_positions()
            else:
                self._persist_positions()
        except Exception as e:
            print(f"[TM] breakeven-close persist warn for {symbol}: {e}")
        if enabled:
            print(f"[TM] Breakeven-close ON {symbol} ({kind}): line "
                  f"{self._fmt_price(updated.get('be_close_price'))} "
                  f"(armed {updated.get('be_close_side')})")
        else:
            print(f"[TM] Breakeven-close OFF {symbol} ({kind})")
        return {'ok': True, 'position': updated, 'breakeven_close': bool(enabled)}

    def _check_breakeven_close(self, pos: Dict, current_price) -> bool:
        """True when an armed breakeven line is reached from the side it was armed
        on (see update_breakeven_close). No-op when not armed / no data."""
        if not pos.get('breakeven_close'):
            return False
        try:
            be = float(pos.get('be_close_price') or 0)
            cp = float(current_price or 0)
        except (TypeError, ValueError):
            return False
        if be <= 0 or cp <= 0:
            return False
        is_long = pos.get('side') == 'LONG'
        if pos.get('be_close_side') == 'loss':
            # below breakeven when armed → exit on recovery TO breakeven.
            return cp >= be if is_long else cp <= be
        # armed in profit → floor: exit if price falls BACK to breakeven.
        return cp <= be if is_long else cp >= be

    def _live_price(self, symbol: str):
        """Best-effort current price (market_data ticker). None on failure."""
        try:
            from detection.market_data import get_market_data
            md = get_market_data()
            if md:
                tk = md.get_ticker(symbol)
                return tk.get('last') if tk else None
        except Exception:
            pass
        return None

    def _reentry_blocked(self, symbol: str) -> bool:
        """True, якщо монета закрилась нещодавно (у межах reentry_cooldown_min) —
        щоб не перевідкривати її одразу (re-entry churn)."""
        try:
            cd = float(self._settings.get('reentry_cooldown_min', 10) or 0)
        except (TypeError, ValueError):
            cd = 10.0
        if cd <= 0:
            return False
        t0 = self._last_close_at.get((symbol or '').upper())
        return bool(t0 and (time.time() - t0) < cd * 60.0)

    @staticmethod
    def cab_trade_action(cur_side: Optional[str], side: str, avg_ok: bool = False) -> str:
        """ЧИСТА (вимога 24.11): що робити з сигналом при наявній угоді В ТІЙ
        САМІЙ книзі. Угоди немає → 'open'; той самий бік → 'average', коли
        `avg_ok` (кращу точку входу перевіряє `cab_avg_check`), інакше 'hold'
        (нічого не робимо); протилежний → 'reverse' (закрити поточну, відкрити нову)."""
        c = str(cur_side or '').upper()
        if c not in ('LONG', 'SHORT'):
            return 'open'
        if c == str(side or '').upper():
            return 'average' if avg_ok else 'hold'
        return 'reverse'

    # ➕ УСЕРЕДНЕННЯ угод за ⚠ сигналами аномалій (вимога 24.11).
    CAB_AVG_MIN_PCT = 0.3     # нова точка мусить бути кращою мінімум на стільки %
    CAB_AVG_MAX_ADDS = 3      # стеля докуповувань на одну угоду

    @staticmethod
    def cab_best_entry(pos: Optional[Dict]) -> Optional[float]:
        """ЧИСТА: найкраща з УСІХ точок входу угоди (LONG — найнижча, SHORT —
        найвища). Без докуповувань — ціна входу."""
        if not pos:
            return None
        pxs = []
        for t in (pos.get('cab_tranches') or []):
            try:
                v = float((t or {}).get('px') or 0)
            except (TypeError, ValueError):
                v = 0.0
            if v > 0:
                pxs.append(v)
        if not pxs:
            try:
                v = float(pos.get('entry_price') or 0)
            except (TypeError, ValueError):
                v = 0.0
            return v if v > 0 else None
        return min(pxs) if str(pos.get('side')).upper() == 'LONG' else max(pxs)

    @classmethod
    def cab_avg_check(cls, pos: Optional[Dict], side: str, price) -> tuple:
        """ЧИСТА: чи докидати маржу в наявну угоду того самого боку.
        → (ok, причина). «Краща точка» = ціна краща за КОЖНУ попередню точку
        входу (LONG — нижча, SHORT — вища) мінімум на `CAB_AVG_MIN_PCT` %.
        Лише угоди, відкриті ⚠ сигналом аномалій; угоди ШІ, 📌 Manual і стеля
        докуповувань — ні."""
        sd = str(side or '').upper()
        if not pos or str(pos.get('side')).upper() != sd:
            return False, 'угоди цього боку немає'
        try:
            from detection.signal_labels import signal_code_of
            code = signal_code_of(pos.get('opened_by'))
        except Exception:
            code = str(pos.get('opened_by') or '').split(' ', 1)[0]
        if code != 'anom':
            return False, 'угоду відкрито не ⚠ сигналом аномалій'
        if pos.get('ai_owned'):
            return False, 'угоду веде ШІ'
        if pos.get('manual_mode'):
            return False, '📌 Manual — бот угоду не чіпає'
        n = int(pos.get('cab_avg_n') or 0)
        if n >= cls.CAB_AVG_MAX_ADDS:
            return False, f'уже {n} усереднень (стеля {cls.CAB_AVG_MAX_ADDS})'
        best = cls.cab_best_entry(pos)
        try:
            px = float(price or 0)
        except (TypeError, ValueError):
            px = 0.0
        if not best or px <= 0:
            return False, 'немає ціни'
        gain = (best - px) / best * 100 if sd == 'LONG' else (px - best) / best * 100
        if gain < cls.CAB_AVG_MIN_PCT:
            return False, (f'точка не краща: {px:g} проти найкращого входу {best:g} '
                           f'({gain:+.2f}% < {cls.CAB_AVG_MIN_PCT}%)')
        return True, f'краща точка на {gain:.2f}% (найкращий вхід {best:g})'

    @staticmethod
    def cab_avg_merge_real(pos: Dict, add_qty: float, price: float, now: float) -> Dict:
        """ЧИСТА: реальна позиція після докуповування (кількість — у монетах).
        Середній вхід — зважений по ЗАЛИШКУ (як рахує біржа)."""
        rem = float(pos.get('remaining_qty', pos.get('qty')) or 0)
        e = float(pos.get('entry_price') or 0)
        q, px = float(add_qty), float(price)
        tot = rem + q
        tr = list(pos.get('cab_tranches') or [])
        if not tr:
            tr.append({'t': pos.get('opened_at'), 'px': e, 'qty': rem})
        tr.append({'t': now, 'px': px, 'qty': q})
        out = dict(pos)
        out.update(entry_price=(rem * e + q * px) / tot if tot > 0 else px,
                   qty=float(pos.get('qty') or 0) + q, remaining_qty=tot,
                   cab_tranches=tr, cab_avg_n=int(pos.get('cab_avg_n') or 0) + 1,
                   cab_avg_at=now)
        return out

    @staticmethod
    def cab_avg_merge_paper(pos: Dict, sz_old: Dict, sz_new: Dict, price: float,
                            now: float) -> Dict:
        """ЧИСТА: paper-позиція після докуповування. У paper `remaining_qty` —
        ЧАСТКА від `sz['qty']`, тож розмір зливається, частка перераховується,
        а комісія входу лишається ТОЧНОЮ (поправка — у `paper_part_fees`)."""
        q_old = float(sz_old.get('qty') or 0)
        r = max(0.0, min(1.0, float(pos.get('remaining_qty', 1.0) or 0)))
        e = float(pos.get('entry_price') or 0)
        qn, px = float(sz_new.get('qty') or 0), float(price)
        q_open = q_old * r
        q_tot = q_old + qn
        e_new = (q_open * e + qn * px) / (q_open + qn) if (q_open + qn) > 0 else px
        f_old = fee_pct_sane(sz_old.get('fee_pct') or 0) / 100.0
        f_new = fee_pct_sane(sz_new.get('fee_pct', sz_old.get('fee_pct')) or 0) / 100.0
        # Формула _paper_pnl бере комісію входу як qty·entry·fee — після злиття
        # вона дала б інше число, ніж реально сплачене: різницю — у часткові.
        adj = (q_old * e * f_old + qn * px * f_new) - q_tot * e_new * f_old
        sz = dict(sz_old)
        for k in ('notional', 'margin', 'fee_open_usd'):
            sz[k] = round(float(sz_old.get(k) or 0) + float(sz_new.get(k) or 0), 4)
        sz['qty'] = q_tot
        sz['adds'] = int(sz_old.get('adds') or 0) + 1
        tr = list(pos.get('cab_tranches') or [])
        if not tr:
            tr.append({'t': pos.get('opened_at'), 'px': e, 'qty': q_open,
                       'margin': float(sz_old.get('margin') or 0)})
        tr.append({'t': now, 'px': px, 'qty': qn, 'margin': float(sz_new.get('margin') or 0)})
        out = dict(pos)
        out.update(sz=sz, entry_price=e_new,
                   remaining_qty=(q_open + qn) / q_tot if q_tot > 0 else 1.0,
                   paper_part_fees=float(pos.get('paper_part_fees') or 0) + adj,
                   cab_tranches=tr, cab_avg_n=int(pos.get('cab_avg_n') or 0) + 1,
                   cab_avg_at=now)
        return out

    def _cab_average(self, S: str, sd: str, is_shadow: bool, price: float) -> Dict:
        """➕ Докинути маржу в наявну угоду (розмір — як у нової угоди)."""
        now = time.time()
        if is_shadow:
            sz_new = self._paper_sizing(price, None, S)
            if not sz_new or sz_new.get('insufficient'):
                return {'ok': False, 'reason': 'недостатньо вільних коштів (paper)'}
            with self._lock:
                pos = self._shadow_positions.get(S)
                if not pos:
                    return {'ok': False, 'reason': 'угода вже закрита'}
                sz_old = dict(self._paper_size_of(pos) or {})
                if not sz_old.get('qty'):
                    return {'ok': False, 'reason': 'немає розміру paper-угоди'}
                new = self.cab_avg_merge_paper(pos, sz_old, sz_new, price, now)
                pos.clear(); pos.update(new)
            self._persist_shadow_positions()
            return {'ok': True, 'pos': pos, 'margin': sz_new.get('margin')}
        qty = self._calculate_qty(S, price)
        if not qty or qty <= 0:
            return {'ok': False, 'reason': 'розмір докуповування = 0'}
        with self._lock:
            pos = self._positions.get(S)
        if not pos:
            return {'ok': False, 'reason': 'угода вже закрита'}
        bybit_side = 'Buy' if sd == 'LONG' else 'Sell'
        self._opening[S] = now     # звірка не має прийняти зміну за зовнішню
        try:
            res = self.bybit.place_order(symbol=S, side=bybit_side, qty=qty, order_type='Market')
        except Exception as e:
            res, err = None, str(e)
        else:
            err = getattr(self.bybit, '_last_order_error', None) or 'біржа відхилила ордер'
        finally:
            self._opening.pop(S, None)
        if not res:
            return {'ok': False, 'reason': f'ордер докуповування не пройшов: {err}'}
        with self._lock:
            pos = self._positions.get(S)
            if pos:
                new = self.cab_avg_merge_real(pos, qty, price, now)
                pos.clear(); pos.update(new)
        self._persist_positions()
        return {'ok': True, 'pos': pos, 'qty': qty}

    def cab_signal_trade(self, symbol: str, side: str, book: str,
                         opened_by: str = 'anom', note: str = '') -> Dict:
        """🤖 Торгівля з особистого кабінету за сигналом (вимога 24.11).

        Книгу обрала людина в кабінеті (`real` / `paper`) — правило TRD тут не
        діє (як у кожного ✋ явного вибору книги), ворота бота теж (це рішення
        власника кабінету). Правило користувача:
          • угоди в цій книзі немає → відкриваємо;
          • угода в той самий бік → НІЧОГО не робимо;
          • угода в протилежний бік → закриваємо поточну і відкриваємо нову.
        Реальна книга: стару спершу закриваємо НА БІРЖІ й чекаємо підтвердження
        (`_flatten_on_exchange`) — без нього нову не відкриваємо (one-way режим
        Bybit інакше лише зменшив би стару). Далі угоду ведуть звичайні правила
        Trade Manager (авто-SL, виходи, автопілот).
        → {ok, status: opened|reversed|hold|rejected, reason, mode}."""
        from detection.activity_log import log_activity
        S = (symbol or '').upper().strip()
        sd = (side or '').upper().strip()
        bk = forced_book(book)
        if not S or sd not in ('LONG', 'SHORT') or not bk:
            return {'ok': False, 'status': 'rejected', 'reason': 'невірні параметри'}
        _sg = stock_guard(S, bk)
        if _sg:
            return {'ok': False, 'status': 'rejected', 'mode': bk, 'reason': _sg}
        is_shadow = bk == 'paper'
        tag = '🧪 paper' if is_shadow else '🏦 реальна'
        with self._lock:
            cur = (self._shadow_positions if is_shadow else self._positions).get(S)
            cur_side = (cur or {}).get('side')
            cur_snap = dict(cur) if cur else None
        sfx = f' · {note}' if note else ''
        px_now = None
        avg_ok, avg_why = False, ''
        if cur_snap and str(cur_side).upper() == sd:
            try:
                px_now = self._get_current_price(S)
            except Exception:
                px_now = None
            avg_ok, avg_why = self.cab_avg_check(cur_snap, sd, px_now)
        act = self.cab_trade_action(cur_side, sd, avg_ok=avg_ok)
        if act == 'average':
            r = self._cab_average(S, sd, is_shadow, float(px_now))
            if not r.get('ok'):
                log_activity(S, 'rejected', f'🤖 Кабінет: ➕ усереднення {sd} ({tag}) не '
                             f'вдалось — {r.get("reason")}{sfx}', side=sd, source='CAB')
                return {'ok': False, 'status': 'rejected', 'mode': bk,
                        'reason': f'{S}: усереднення не вдалось — {r.get("reason")}'}
            p = r.get('pos') or {}
            n = int(p.get('cab_avg_n') or 0)
            avg_e = p.get('entry_price')
            log_activity(S, 'opened', f'🤖 Кабінет: ➕ усереднення #{n} {sd} ({tag}) · '
                         f'докуплено по {self._fmt_price(px_now)} · середній вхід '
                         f'{self._fmt_price(avg_e)} · {avg_why}{sfx}', side=sd, source='CAB',
                         extra={'cab_avg_n': n, 'price': px_now, 'avg_entry': avg_e,
                                'is_shadow': is_shadow})
            icon = '🟢' if sd == 'LONG' else '🔴'
            self._notify(f"➕ {icon} <b>#{S}</b>{' 🧪' if is_shadow else ''} усереднення #{n} · "
                         f"{self._fmt_price(px_now)} · сер. вхід {self._fmt_price(avg_e)}",
                         is_test=is_shadow, category='trades')
            return {'ok': True, 'status': 'averaged', 'mode': bk, 'avg_n': n,
                    'reason': f'{S}: ➕ усереднення #{n}, середній вхід {self._fmt_price(avg_e)}'}
        if act == 'hold':
            log_activity(S, 'skipped', f'🤖 Кабінет: сигнал {sd} — угода {sd} ({tag}) вже '
                         f'відкрита, нічого не робимо'
                         + (f' ({avg_why})' if avg_why else '') + sfx,
                         side=sd, source='CAB')
            return {'ok': True, 'status': 'hold', 'mode': bk,
                    'reason': f'{S}: угода {sd} уже відкрита'
                              + (f' — {avg_why}' if avg_why else '')}
        if act == 'reverse':
            log_activity(S, 'signal', f'🤖 Кабінет: протилежний сигнал {sd} — закриваю '
                         f'{cur_side} ({tag}) і відкриваю {sd}{sfx}', side=sd, source='CAB')
            if is_shadow:
                try:
                    px = self._get_current_price(S) or cur.get('entry_price')
                    self._close_shadow(S, px, reason='reverse_signal')
                except Exception as e:
                    return {'ok': False, 'status': 'rejected', 'mode': bk,
                            'reason': f'{S}: paper {cur_side} не закрилась — {e}'}
            else:
                ok, why = self._flatten_on_exchange(S)
                if not ok:
                    log_activity(S, 'rejected', f'🤖 Кабінет: реверс зупинено — {cur_side} на '
                                 f'біржі НЕ закрилась ({why}), {sd} НЕ відкриваємо',
                                 side=sd, source='CAB')
                    self._notify(f"⚠️ 🤖 Реверс з кабінету <b>#{S}</b> зупинено: {cur_side} на "
                                 f"біржі не закрилась ({why}). {sd} не відкрито.",
                                 category='trades')
                    return {'ok': False, 'status': 'rejected', 'mode': bk,
                            'reason': f'{S}: {cur_side} на біржі не закрилась — {why}'}
                try:
                    px = self._get_current_price(S) or cur.get('entry_price')
                    self._close_position(S, px, reason='reverse_signal', exchange_done=True)
                except Exception as e:
                    return {'ok': False, 'status': 'rejected', 'mode': bk,
                            'reason': f'{S}: облік закриття {cur_side} не вдався — {e}'}
        res = self.manual_open(S, sd, bypass_gates=True, opened_by=opened_by,
                               by_hand=True, book=bk) or {}
        if not res.get('ok') or res.get('queued'):
            why = res.get('reason') or 'невідома відмова'
            log_activity(S, 'rejected', f'🤖 Кабінет: {sd} ({tag}) не відкрито — {why}{sfx}',
                         side=sd, source='CAB')
            return {'ok': False, 'status': 'rejected', 'mode': bk, 'reason': why}
        st = 'reversed' if act == 'reverse' else 'opened'
        log_activity(S, 'opened', f'🤖 Кабінет: відкрито {sd} ({tag})'
                     + (f' після закриття {cur_side}' if st == 'reversed' else '') + sfx,
                     side=sd, source='CAB')
        return {'ok': True, 'status': st, 'mode': bk,
                'reason': f'{S}: {sd} відкрито ({tag})'}

    def manual_open(self, symbol: str, side: str, bypass_gates: bool = False,
                    opened_by: Optional[str] = None,
                    manual_sl=None, manual_tp=None, by_hand: bool = False,
                    book: Optional[str] = None) -> Dict:
        """User-initiated position open from the Decision Center panel.

        book: ✋ ЯВНИЙ вибір книги людиною (вимога 11.11) — 'real' | 'paper'
        (лише з by_hand). 'real' не питає TRD (монети 🔭 скану поза WATCHLIST
        його не мають), але потребує увімкненого TM і ліміту позицій;
        'paper' потребує Test Mode. None — звичайне правило `route_book`.

        Uses Position Sizing settings from TM (sizing_mode, fixed_usd_amount,
        leverage, use_sl, use_tp, sl_pct, tp_pct etc.) — exactly the same
        path as auto-opened positions, but triggered by an explicit user
        click rather than an SMC signal.

        bypass_gates: If True, ignore LONG/SHORT entry gates (used by Fuel Auto-Filter).

        Validations before placing the order:
          - TM must be enabled (master toggle ON)
          - Symbol must not already have an open position (real or shadow)
            in TM — would cause confusing state
          - side ∈ {'LONG', 'SHORT'}
          - Bybit must be configured (API key)
          - Current price must be available (market_data lookup)

        Returns:
          { ok: bool, reason?: str, position?: {...} }
        """
        symbol = (symbol or '').upper().strip()
        if not symbol:
            return {'ok': False, 'reason': 'symbol required'}
        side = (side or '').upper().strip()
        if side not in ('LONG', 'SHORT'):
            return {'ok': False, 'reason': f"side must be LONG or SHORT, got {side!r}"}
        # 🕒 Кулдаун повторного входу — лише для АВТО-відкриттів FF (bypass_gates):
        # не перевідкривати монету одразу після закриття (re-entry churn).
        # ✋ by_hand (людина) кулдаун не чекає.
        if bypass_gates and not by_hand and self._reentry_blocked(symbol):
            return {'ok': False, 'reason': f'{symbol}: кулдаун повторного входу'}

        # === Fuel Auto-Filter interception ===
        # A manual LONG/SHORT click is also queued in the ❤️ FF base while FF is
        # on (bypass_gates=True means this IS FF opening — don't re-intercept).
        # ✋ by_hand (людина, вимога 25.10) — НЕ в чергу: відкриваємо одразу.
        if not bypass_gates and not by_hand:
            try:
                from detection.fuel_filter import get_fuel_filter
                ff = get_fuel_filter()
                if ff and ff.is_enabled():
                    _disp = ff.intercept(symbol, side)
                    if _disp == 'queued':
                        return {'ok': True, 'queued': True,
                                'reason': f'{symbol} {side} → черга ❤️ Fuel Auto-Filter '
                                          f'(чекає фільтр черги)'}
                    if _disp == 'blocked_dir':
                        from detection import direction_gate as _dgm
                        return {'ok': False,
                                'reason': _dgm.live_reason(side) or
                                          f'Напрямок {side} вимкнено'}
                    if _disp == 'dropped':
                        return {'ok': False,
                                'reason': f'{symbol} {side} відкинуто Чергою-2 '
                                          f'(CTR-нахил не в бік сигналу)'}
                    # '' → both queues off → open directly below.
            except Exception as e:
                print(f"[TM] FF intercept error (manual) for {symbol}: {e}")

        test_mode = self._settings.get('test_mode', True)

        # 📒 Вибір книги — ЄДИНЕ правило `route_book` (вимога 27.10), для ВСІХ
        # шляхів, ✋ ручних теж: real = TRD ✓ + TM ✓ + стеля дозволяє; інакше
        # paper (якщо Test Mode), інакше відмова з причиною.
        at_limit = self._at_max_positions()
        forced = forced_book(book) if by_hand else None
        if forced == 'real':
            _miss = [x for x, bad in (('Trade Manager вимкнено', not self.is_enabled()),
                                      (f"ліміт реальних угод ({self._settings.get('max_open_positions', 10)}) "
                                       'вичерпано', at_limit)) if bad]
            book, book_why = ((None, ' · '.join(_miss) + ' — реальну угоду не відкрити')
                              if _miss else ('real', 'обрано реальну угоду'))
        elif forced == 'paper':
            book, book_why = (('paper', 'обрано paper (Test Mode)') if test_mode
                              else (None, 'Test Mode вимкнено — paper-угоду не відкрити'))
        else:
            book, book_why = self.route_book(self.is_enabled(),
                                             self._is_tradeable(symbol),
                                             at_limit, test_mode,
                                             self._settings.get('max_open_positions', 10))
        _sg = stock_guard(symbol, 'real' if book == 'real' else 'paper')
        if _sg and book == 'real' and not forced:
            # авто-маршрут дав реальну — для акції лише paper
            book = 'paper' if test_mode else None
            _sg = stock_guard(symbol, 'paper') if book else _sg
        if _sg:
            return {'ok': False, 'reason': _sg}
        if book is None:
            return {'ok': False, 'reason': f'{symbol}: {book_why}'}

        with self._lock:
            # ⚠️ Книги TM ключовані СИМВОЛОМ (одна позиція на монету), а
            # Bybit працює в one-way режимі (positionIdx 0): зустрічний ордер
            # не відкрив би хедж, а ЗАКРИВ би наявну позицію. Тому друга угода
            # по тій самій монеті поки неможлива — і для ручного теж.
            # 🏦 Книги НЕЗАЛЕЖНІ (вимога 27.10): paper-угода не блокує
            # реальну — блокує лише позиція В ТІЙ САМІЙ книзі.
            if book == 'real' and symbol in self._positions:
                return {'ok': False, 'reason':
                        f'По {symbol} вже є реальна позиція '
                        f'({self._positions[symbol].get("side")}). Хедж (друга '
                        f'угода по тій самій монеті) ще не підтримується.'}
            if book == 'paper' and symbol in self._shadow_positions:
                return {'ok': False, 'reason':
                        f'По {symbol} вже є paper-позиція '
                        f'({self._shadow_positions[symbol].get("side")}). Хедж '
                        f'(друга угода по тій самій монеті) ще не підтримується.'}

        # Fetch fresh price
        entry_price = self._get_current_price(symbol)
        if not entry_price or entry_price <= 0:
            return {'ok': False, 'reason':
                    f'Could not fetch current price for {symbol}'}

        # Decision: real or paper?
        # If TM enabled AND not at limit: open real.
        # Otherwise if test_mode on: open shadow.
        # NOTE: bypass_gates does NOT bypass max_open_positions — the limit is
        # a hard ceiling for REAL positions. bypass_gates only affects the
        # LONG/SHORT entry gates inside _open_position (quality/trend checks).
        open_real = (book == 'real')
        if open_real and (not self.bybit or not getattr(self.bybit, 'api_key', None)):
            return {'ok': False, 'reason': 'Bybit not configured (no API key)'}

        if open_real:
            try:
                res = self._open_position(symbol, side, entry_price,
                                          opened_by=(opened_by or 'manual_ui'),
                                          bypass_gates=bypass_gates,
                                          manual_sl=manual_sl, manual_tp=manual_tp,
                                          by_hand=by_hand)
            except Exception as e:
                return {'ok': False, 'reason': f'Open error: {e}'}
            with self._lock:
                pos = self._positions.get(symbol)
            _dual = (forced is None and test_mode
                     and self._settings.get('paper_always', True))
            if not pos:
                # Surface the EXACT reason _open_position reported (gate /
                # sizing / exchange rejection) instead of a generic message.
                reason = (res or {}).get('reason') if isinstance(res, dict) else None
                reason = reason or 'Order placement failed — check Telegram/logs for details'
                if not _dual:
                    return {'ok': False, 'reason': reason}
                # 🧪 14.12: тестова відкривається ЗАВЖДИ — реальна не вдалась →
                # лишається паперова (причину реальної кажемо вголос).
                book, book_why = 'paper', f'реальна не відкрилась ({reason}) → paper'
                open_real = False
            else:
                _tw = (self._paper_twin(symbol, side, entry_price,
                                        opened_by=(opened_by or 'manual_ui'),
                                        bypass_gates=bypass_gates, manual_sl=manual_sl,
                                        manual_tp=manual_tp, by_hand=by_hand)
                       if _dual else {'ok': False})
                return {'ok': True, 'position': dict(pos), 'entry_price': entry_price,
                        'mode': 'real', 'paper_twin': bool(_tw.get('ok'))}
        if open_real:
            pass
        if book == 'paper':
            with self._lock:
                _sp_have = self._shadow_positions.get(symbol)
            if _sp_have:
                return {'ok': False, 'reason':
                        f'{symbol}: {book_why} · paper-позиція вже є ({_sp_have.get("side")})'}
            # 📒 Реальна книга недоступна (TRD / TM / стеля) → paper.
            # Pass bypass_gates so FF force-opens (and any explicit manual
            # bypass) skip the directional + fuel-confirm gates on the paper
            # path too, matching the real path above.
            try:
                self._open_shadow(symbol, side, entry_price,
                                  opened_by=(opened_by or 'manual_ui_overflow'),
                                  bypass_gates=bypass_gates,
                                  manual_sl=manual_sl, manual_tp=manual_tp,
                                  by_hand=by_hand)
            except Exception as e:
                return {'ok': False, 'reason': f'Shadow open error: {e}'}
            with self._lock:
                pos = self._shadow_positions.get(symbol)
            if not pos:
                return {'ok': False, 'reason': 'Shadow position creation failed'}
            _why = f'{symbol}: {book_why}'
            print(f"[TM] ℹ️ {_why}")
            return {'ok': True, 'position': dict(pos), 'entry_price': entry_price,
                    'mode': 'test', 'reason': _why}
        return {'ok': False, 'reason': f'{symbol}: {book_why}'}

    def _paper_twin(self, symbol: str, side: str, entry_price: float, opened_by: str,
                    bypass_gates: bool = False, manual_sl=None, manual_tp=None,
                    by_hand: bool = False) -> Dict:
        """🧪 Паперовий «близнюк» щойно відкритої РЕАЛЬНОЇ угоди (14.12).
        Не відкриваємо, коли paper-позиція по монеті вже є (будь-який бік)."""
        s = self._settings
        if not (s.get('test_mode') and s.get('paper_always', True)):
            return {'ok': False, 'reason': 'paper_always вимкнено'}
        with self._lock:
            if symbol in self._shadow_positions:
                return {'ok': False, 'reason': 'paper-позиція вже є'}
        try:
            res = self._open_shadow(symbol, side, entry_price, opened_by=opened_by,
                                    bypass_gates=True, manual_sl=manual_sl,
                                    manual_tp=manual_tp, by_hand=by_hand) or {}
        except Exception as e:
            return {'ok': False, 'reason': f'paper twin: {e}'}
        with self._lock:
            sp = self._shadow_positions.get(symbol)
            if sp is not None:
                sp['twin_real'] = True
        if sp is not None:
            try:
                self._persist_shadow_positions()
            except Exception as e:
                print(f"[TM] paper twin persist warn {symbol}: {e}")
            return {'ok': True}
        return {'ok': False, 'reason': (res or {}).get('reason') or 'paper twin failed'}

    def _close_paper_twin(self, symbol: str, exit_price: float, reason: str) -> bool:
        """🏦 Пріоритет реальної на ЗАКРИТТІ (14.12): реальна закрилась → закриваємо
        й паперового близнюка з тією самою причиною (лише позначений `twin_real`)."""
        with self._lock:
            sp = self._shadow_positions.get(symbol)
            twin = bool(sp and sp.get('twin_real'))
        if not twin:
            return False
        try:
            self._close_shadow(symbol, exit_price, reason=reason)
            return True
        except Exception as e:
            print(f"[TM] paper twin close error {symbol}: {e}")
            return False

    @staticmethod
    def route_book(tm_on: bool, trd_on: bool, at_limit: bool, test_mode: bool,
                   max_pos=10):
        """📒 ЄДИНЕ правило вибору книги (вимога 27.10, дослівно: «якщо
        увімкнена кнопка TRD і увімкнений Trade Manager (і дозволяє показник
        кількості) — відкриваємо реальну угоду. Інакше все іде в Test Mode (при
        увімкненому тумблері)»). Діє для ВСІХ відкриттів, ✋ ручних теж.
        → ('real'|'paper'|None, причина). ЧИСТА функція."""
        miss = []
        if not tm_on:
            miss.append('Trade Manager вимкнено')
        if not trd_on:
            miss.append('TRD вимкнено')
        if at_limit:
            miss.append(f'ліміт реальних угод ({max_pos}) вичерпано')
        if not miss:
            return 'real', 'реальна угода'
        why = ' · '.join(miss)
        if test_mode:
            return 'paper', f'{why} → paper (Test Mode)'
        return None, f'{why}, а Test Mode вимкнено — угоду не відкрито'
    
    @staticmethod
    def _pop_closed_match(lst: list, match: Dict):
        """Remove ONE record matching (symbol, closed_at, exit_price),
        searching from the end (newest first). Returns the record or None.
        
        Why match-based (2026-06-12): get_state() ships only the LAST 50
        closes to the UI, while index-based deletion popped from the FULL
        list — with >50 records the indexes diverged and deletes hit the
        wrong (hidden, old) entry, so visible rows "refused to delete".
        A (symbol, closed_at, exit_price) triple identifies a close
        unambiguously regardless of list length or slicing.
        """
        sym = match.get('symbol')
        cat = match.get('closed_at')
        xp = match.get('exit_price')
        for i in range(len(lst) - 1, -1, -1):
            c = lst[i]
            if (c.get('symbol') == sym
                    and c.get('closed_at') == cat
                    and (xp is None or c.get('exit_price') == xp)):
                return lst.pop(i)
        return None
    
    def delete_closed_trade(self, idx=None, match: Dict = None) -> Dict:
        """Permanently remove a closed real trade — by match (preferred,
        see _pop_closed_match) or legacy index. Stats are recomputed on
        the fly inside get_state(), so removing the entry from the list
        is enough — the next state poll will show updated PnL/win rate
        as if the trade never happened.
        """
        with self._lock:
            if match:
                removed = self._pop_closed_match(self._closed_trades, match)
                if removed is None:
                    return {'ok': False, 'reason': 'record not found'}
            else:
                try:
                    idx = int(idx)
                except Exception:
                    return {'ok': False, 'reason': 'invalid index'}
                if idx < 0 or idx >= len(self._closed_trades):
                    return {'ok': False, 'reason': 'index out of range'}
                removed = self._closed_trades.pop(idx)
        self._persist_closed_trades()
        return {'ok': True, 'removed': removed.get('symbol', '')}
    
    def delete_shadow_closed_trade(self, idx=None, match: Dict = None) -> Dict:
        """Permanently remove a closed paper trade — by match (preferred)
        or legacy index (see _pop_closed_match for the why)."""
        with self._lock:
            if match:
                removed = self._pop_closed_match(self._shadow_closed, match)
                if removed is None:
                    return {'ok': False, 'reason': 'record not found'}
            else:
                try:
                    idx = int(idx)
                except Exception:
                    return {'ok': False, 'reason': 'invalid index'}
                if idx < 0 or idx >= len(self._shadow_closed):
                    return {'ok': False, 'reason': 'index out of range'}
                removed = self._shadow_closed.pop(idx)
        self._persist_shadow_closed()
        return {'ok': True, 'removed': removed.get('symbol', '')}
    
    def clear_shadow_closed(self) -> Dict:
        """Wipe the entire Recent Paper Closes history. Stats recompute
        from the (now empty) list on the next state poll."""
        with self._lock:
            n = len(self._shadow_closed)
            self._shadow_closed = []
        self._persist_shadow_closed()
        return {'ok': True, 'cleared': n}

    def clear_closed(self) -> Dict:
        """Wipe the entire Recent Closed Trades (real) history. Stats
        recompute from the (now empty) list on the next state poll."""
        with self._lock:
            n = len(self._closed_trades)
            self._closed_trades = []
        self._persist_closed_trades()
        return {'ok': True, 'cleared': n}
    
    # ============================================================
    # Notifications
    # ============================================================
    
    # Group category → the per-USER opt-in pref that gates the private copy.
    _CATEGORY_PREF = {'trades': 'notify_trades'}

    def _paper_close_tg_on(self) -> bool:
        """🧪 Чи шле повідомлення про закриття тестової угоди. Бот — так завжди
        (тумблер теми); 👤 TM користувача перекриває своїм вибором у кабінеті."""
        return True

    def _notify(self, msg: str, is_test: bool = False, category: Optional[str] = None):
        """Send a Telegram notification — professionally routed, NO duplication.

        Routing:
          • 'trades' + REAL trade (not is_test) → ONLY the owner's private
            chat from the main bot (`_real_notify`, 25.11) — never the group;
          • category set (a GROUP category, e.g. 'trades' for paper) → the shared
            GROUP TOPIC only (notify_category). Market info is NEVER duplicated into the
            private bot — the private bot is reserved for administrative messages.
          • no category → a SERVICE / admin-only message → the admin's private
            chat via self.notifier.

        Gated by the master toggle: is_test → test_telegram_alerts, else
        telegram_alerts. Best-effort; never blocks the trading path.

        👤 TM КОРИСТУВАЧА: усе йде ЛИШЕ йому особисто (`_personal_notify`) —
        ні в групу, ні адміну бота."""
        # Master gate — off ⇒ nothing goes out at all.
        if is_test:
            if not self._settings.get('test_telegram_alerts', True):
                return
        else:
            if not self._settings.get('telegram_alerts', True):
                return

        if self.owner_uid:
            fn = getattr(self, '_personal_notify', None)
            if callable(fn):
                try:
                    fn(msg)
                except Exception as e:
                    print(f"[TM{self._owner_tag}] notify error: {e}")
            return

        # 🏦 РЕАЛЬНА УГОДА → ЛИШЕ ОСОБИСТО ВЛАСНИКУ через головного TG-бота
        # (вимога 25.11): відкриття / закриття / рівні / BE / реверс реальних
        # угод — це гроші власника, у спільну групу вони НЕ йдуть. Paper
        # (is_test=True) — як і раніше в тему «📈 Угоди».
        if category == 'trades' and not is_test:
            self._real_notify(msg)
            return

        if category:
            # Market categories (trades/funding/…) go to the GROUP topic ONLY —
            # never duplicated into the private bot. The private bot is reserved
            # for administrative notifications.
            try:
                from web.tg_bot import notify_category
                notify_category(category, msg)
            except Exception as e:
                print(f"[TM] category notify error: {e}")
            return

        # No category → SERVICE / admin-only → admin's private chat.
        if not self.notifier:
            return
        try:
            self.notifier.send_message(msg)
        except Exception as e:
            print(f"[TM] Notify error: {e}")
    
    def _real_notify(self, msg: str) -> bool:
        """🏦 Подія РЕАЛЬНОЇ угоди бота → особистий чат власника (адміна,
        `TELEGRAM_CHAT_ID`) від ГОЛОВНОГО бота (`tg_bot.tg_send`). Головний бот
        недоступний → резервний приватний `notifier` (теж лише адміну).
        У групу — НІКОЛИ (тест-замок)."""
        try:
            from web.tg_bot import tg_send, _admin_chat
            chat = _admin_chat()
            if chat and tg_send(chat, msg):
                return True
        except Exception as e:
            print(f"[TM] real-trade notify error: {e}")
        if self.notifier:
            try:
                return bool(self.notifier.send_message(msg))
            except Exception as e:
                print(f"[TM] Notify error: {e}")
        return False

    @staticmethod
    def _dir_dot(side):
        """🟢/🔴 direction indicator (Telegram has NO text colour — emoji is the
        only way to «colour» LONG/SHORT)."""
        return '🟢' if side == 'LONG' else ('🔴' if side == 'SHORT' else '⚪')

    def _set_open_manual_levels(self, position, side, entry_price,
                                 manual_sl=None, manual_tp=None):
        """Виставити Manual SL/TP на позицію ОДРАЗУ при відкритті (валідація за
        напрямком проти entry_price), щоб TG-повідомлення про відкриття показало
        реальні рівні замість null. Записує історію як звичайне ручне виставлення.
        Викликається з _open_position/_open_shadow ПЕРЕД _notify_open.
        Невалідне/порожнє значення тихо ігнорується (кожне поле окремо — не
        атомарно, щоб коректний SL не «падав» через невалідний TP)."""
        try:
            ep = float(entry_price or 0)
        except (TypeError, ValueError):
            return
        if ep <= 0:
            return

        def _valid(kind, level):
            if side == 'LONG':
                return level < ep if kind == 'sl' else level > ep
            return level > ep if kind == 'sl' else level < ep

        for kind, val in (('sl', manual_sl), ('tp', manual_tp)):
            if val is None:
                continue
            try:
                f = float(val)
            except (TypeError, ValueError):
                continue
            if f <= 0 or not _valid(kind, f):
                continue
            rv = self._round_sltp_value(f)
            position['manual_' + kind] = rv
            try:
                self._record_manual_hist(position, kind, rv)
            except Exception:
                pass

    def _sltp_display(self, pos, field):
        """SL/TP value for a Telegram message: the MANUAL override if set, else
        the strategy level (sl_price/tp_price). Writes 'null' when neither is
        present (instead of an empty field)."""
        man = pos.get('manual_sl' if field == 'sl' else 'manual_tp')
        strat = pos.get('sl_price' if field == 'sl' else 'tp_price')
        try:
            if man is not None and float(man) > 0:
                return self._fmt_price(man)
            if strat is not None and float(strat) > 0:
                return self._fmt_price(strat)
        except (TypeError, ValueError):
            pass
        return 'null'

    def _tp_lines(self, pos) -> str:
        """Рядки рівнів фіксації для Telegram: TP-1 (частковий) + TP-2 (повний).

        ⚠️ Рівнів ЩЕ немає (автопілот рахує з монітора, за секунди після
        відкриття) → повертаємо ПОРОЖНІЙ рядок і не пишемо про них ЖОДНОГО
        слова. Повідомлення про відкриття має лишатись коротким; числа
        прилітають окремим `_notify_pilot_levels`, коли реально стануть.
        """
        try:
            e = float(pos.get('entry_price') or 0)
        except (TypeError, ValueError):
            e = 0.0
        side = pos.get('side')

        def _one(v, label):
            try:
                v = float(v or 0)
            except (TypeError, ValueError):
                return None
            if v <= 0:
                return None
            d = ''
            if e > 0:
                _p = ((v - e) / e * 100.0) if side == 'LONG' else ((e - v) / e * 100.0)
                d = f" ({_p:+.2f}%)"
            return f"🎯 {label}: <b>{self._fmt_price(v)}</b>{d}"

        tp2 = pos.get('manual_tp')
        if not tp2 or float(tp2 or 0) <= 0:
            _st = pos.get('tp_price')
            tp2 = _st if (_st and float(_st) > 0) else None
        # ⚠️ Без «(50%)» і «(повний)» — користувач попросив прибрати: частку
        # він і так знає з налаштувань, а в повідомленні це зайвий шум.
        lines = [x for x in (_one(pos.get('manual_tp1'), 'TP-1'),
                             _one(tp2, 'TP-2')) if x]
        return '\n'.join(lines)

    def _notify_opposite_queued(self, symbol: str, side: str,
                                held_side: str, pos: Dict):
        """📨 ПРОТИЛЕЖНИЙ СИГНАЛ при відкритій угоді — окреме сповіщення.

        Це момент, який раніше проходив НЕПОМІЧЕНИМ: сигнал зникав, а оператор
        дізнавався про це вже з логу постфактум. Тепер бот одразу каже: «є
        сигнал проти твоєї позиції, він у черзі». Далі рішення за людиною —
        закрити руками зараз чи дати боту відкрити після закриття.
        """
        try:
            e = float((pos or {}).get('entry_price') or 0)
        except (TypeError, ValueError):
            e = 0.0
        cur = self._get_current_price(symbol) or e
        pnl = ''
        if e > 0 and cur > 0:
            _p = ((cur - e) / e * 100.0) if held_side == 'LONG' else ((e - cur) / e * 100.0)
            pnl = f" ({_p:+.2f}%)"
        dot_new, dot_old = self._dir_dot(side), self._dir_dot(held_side)
        is_shadow = symbol not in self._positions
        self._notify(
            f"🔄 ПРОТИЛЕЖНИЙ СИГНАЛ · <b>#{symbol}</b>"
            + ('   🧪 ТЕСТ' if is_shadow else '') + "\n"
            f"У позиції {dot_old}<b>{held_side}</b> @ "
            f"{self._fmt_price(e)}{pnl}\n"
            f"Новий сигнал {dot_new}<b>{side}</b> — поставлено в 🎯 Чергу-4, "
            f"чекає закриття поточної\n"
            f"<i>автореверс вимкнено — позицію не перевертаємо</i>",
            is_test=is_shadow, category='trades')

    # 📨 Скільки чекати на стоп перед повідомленням про відкриття. Угоди з черг
    # і з ✋ групового відкриття отримують SL від Fuel Filter (`_q4_set_vob_sl`)
    # уже ПІСЛЯ `_open` — за 1-3 с. Без очікування TG щоразу писав «SL: null»
    # (кейс DASHUSDT 25.09: відкрито 13:25:30, стоп 1H OB — о 13:25:32).
    OPEN_NOTICE_WAIT_SEC = 20

    @staticmethod
    def _has_sl(pos) -> bool:
        for k in ('manual_sl', 'sl_price'):
            try:
                if pos.get(k) is not None and float(pos.get(k)) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        return False

    def _open_notice_text(self, pos, is_test: bool = False) -> str:
        """Текст «▶️ ВІДКРИТО» — ОДИН на обидві книги (real + 🧪 paper).
        Біля SL — таймфрейм джерела (`manual_sl_tf`, те саме поле, що підпис
        праворуч від поля в таблиці), щоб число можна було звірити з графіком."""
        side = pos['side']
        dot = self._dir_dot(side)
        sl_str = self._sltp_display(pos, 'sl')
        if sl_str == 'null':
            sl_str = 'не виставлено'
        else:
            _tf = ''
            try:
                man = pos.get('manual_sl')
                if man is not None and float(man) > 0:
                    _tf = str(pos.get('manual_sl_tf') or '')
            except (TypeError, ValueError):
                _tf = ''
            if _tf == '%':
                sl_str += ' · % від входу'
            elif _tf:
                sl_str += f' · {_tf}'
        msg = ai_tg_line(pos) + (
            f"▶️ ВІДКРИТО {dot}<b>{side}</b>\n"
            f"<b>#{pos['symbol']}</b>" + ("   🧪 ТЕСТ" if is_test else "") + "\n"
            f"📍 Вхід: <b>{self._fmt_price(pos['entry_price'])}</b>\n"
            f"🛡 SL: <b>{sl_str}</b>"
        )
        _tp = self._tp_lines(pos)
        if _tp:
            msg += "\n" + _tp
        return msg

    def _notify_open(self, pos, is_test: bool = False, now: Optional[float] = None):
        """Стоп уже є → шлемо одразу. Немає → ВІДКЛАДАЄМО: повідомлення піде
        з монітора (`_flush_open_notice`), щойно стоп зʼявиться, або через
        `OPEN_NOTICE_WAIT_SEC` без нього («не виставлено» — чесно, а не null)."""
        if self._has_sl(pos):
            self._notify(self._open_notice_text(pos, is_test), is_test=is_test,
                         category='trades')
            return True
        pos['_open_notice_at'] = float(now if now is not None else time.time())
        return False

    def _flush_open_notice(self, pos, is_test: bool = False,
                           now: Optional[float] = None) -> bool:
        at = pos.get('_open_notice_at')
        if not at:
            return False
        t = float(now if now is not None else time.time())
        if not self._has_sl(pos) and (t - float(at)) < self.OPEN_NOTICE_WAIT_SEC:
            return False
        pos.pop('_open_notice_at', None)
        self._notify(self._open_notice_text(pos, is_test), is_test=is_test,
                     category='trades')
        return True

    def _notify_pilot_levels(self, symbol: str, pos: Dict,
                             is_shadow: bool = False):
        """🎯 Рівні виставлено — окреме коротке повідомлення.

        Потрібне саме тому, що при ВІДКРИТТІ рівнів ще немає: без цього про
        них у Telegram не було б ЖОДНОЇ згадки. Формат мінімальний — самі
        рівні з відсотком від входу біля кожного, без службових рядків."""
        body = self._tp_lines(pos)
        if not body:
            return
        self._notify(
            f"🎯 Рівні фіксації · <b>#{symbol}</b>"
            + ('   🧪 ТЕСТ' if is_shadow else '') + "\n" + body,
            is_test=is_shadow, category='trades')

    def _notify_close(self, closed):
        side = closed['side']
        pnl_pct = closed['pnl_pct']
        pnl_usd = closed['pnl_usd']
        is_win = pnl_pct > 0
        icon = '✅' if is_win else '❌'
        # Show what the entry score said when we opened — useful for
        # weight-tuning and spotting when the predictor was wrong.
        dot = self._dir_dot(side)
        peak_line = self._fmt_peak_line(closed)
        msg = ai_tg_line(closed) + (
            f"{icon} ⏹ ЗАКРИТО {dot}<b>{side}</b> <b>{pnl_pct:+.2f}%</b>\n"
            f"<b>#{closed['symbol']}</b>\n"
            f"📍 Вихід: <b>{self._fmt_price(closed['exit_price'])}</b>\n"
            f"🔖 Причина: {self._close_label(closed['reason'], closed)}\n"
            f"{peak_line}"
        ).rstrip()
        self._notify(msg, category='trades')

    def _fmt_peak_line(self, closed) -> str:
        """📈 «Пік» line for a close notification — the max favourable value the
        trade reached (peak PnL % + the price at that peak). '' when unknown."""
        peak = closed.get('peak_pnl_pct')
        if not isinstance(peak, (int, float)):
            return ''
        pps = ''
        try:
            ep = float(closed.get('entry_price') or 0)
            if ep > 0:
                pp = ep * (1 + peak / 100.0) if closed.get('side') == 'LONG' \
                    else ep * (1 - peak / 100.0)
                pps = f" (@ <b>{self._fmt_price(pp)}</b>)"
        except Exception:
            pps = ''
        return f"📈 Пік: <b>{peak:+.2f}%</b>{pps}\n"

    def _fmt_paper_sizing_line(self, sz) -> str:
        """🧪 One-line risk-sizing summary for the paper OPEN notification."""
        if not sz:
            return ''
        try:
            cap = ' ⚠️(маржу обмежено кешем)' if sz.get('capped') else ''
            return (f"💵 Розмір: notional ${float(sz.get('notional', 0)):.2f} · "
                    f"маржа ${float(sz.get('margin', 0)):.2f} · плече {sz.get('lev')}x · "
                    f"ризик на SL ${float(sz.get('risk_at_sl') or 0):.2f} "
                    f"({sz.get('risk_pct')}% від ${sz.get('cash')}) · "
                    f"SL {self._fmt_sltp(sz.get('sl_price'))} (dist {sz.get('sl_dist_pct')}%){cap}\n")
        except Exception:
            return ''

    def _fmt_paper_result_line(self, sz, pp) -> str:
        """🧪 Two-line paper sizing + net-with-commissions block for the paper
        close notification. '' when there is no risk-sizing snapshot."""
        if not sz or not pp:
            return ''
        try:
            cap = ' ⚠️(маржу обмежено кешем)' if sz.get('capped') else ''
            extra = ''
            if pp.get('net_pct_cash') is not None:
                extra = f" ({pp['net_pct_cash']:+.2f}% кешу"
                if pp.get('roi_margin_pct') is not None:
                    extra += f" · ROI {pp['roi_margin_pct']:+.1f}%"
                extra += ")"
            return (f"💵 Кеш ${sz.get('cash')} · плече {sz.get('lev')}x · "
                    f"маржа ${float(sz.get('margin', 0)):.2f} · "
                    f"notional ${float(sz.get('notional', 0)):.2f}{cap}\n"
                    f"🧮 Валово {pp['gross_usd']:+.2f}$ · комісії −{abs(pp['fees_usd']):.2f}$ → "
                    f"чисто <b>{pp['net_usd']:+.2f}$</b>{extra}\n")
        except Exception:
            return ''

    @staticmethod
    def _close_label(reason: str, rec: Optional[Dict] = None) -> str:
        """28.12: підпис причини з урахуванням, ХТО тримав рівень (позиція або
        закритий запис) — те саме правило, що таблиці бота й інфосайту."""
        rec = rec if isinstance(rec, dict) else {}
        c = {'reason': reason,
             'sl_kind': rec.get('sl_kind') if 'sl_kind' in rec else sl_kind_of(rec),
             'tp_src': rec.get('tp_src') if 'tp_src' in rec else rec.get('manual_tp_src')}
        return _close_reasons().close_label(c, icon=True)

    @staticmethod
    def _reason_label(reason: str) -> str:
        # 28.12: ЄДИНИЙ довідник причин — detection/close_reasons.py
        return _close_reasons().label(reason, icon=True)
    
    @staticmethod
    def _fmt_price(price: float) -> str:
        if price <= 0:
            return '$0'
        if price < 0.0001:
            return f"${price:.8f}"
        if price < 0.01:
            return f"${price:.6f}"
        if price < 1:
            return f"${price:.5f}"
        if price < 100:
            return f"${price:.4f}"
        return f"${price:,.2f}"

    @classmethod
    def _fmt_sltp(cls, price) -> str:
        """Manual SL/TP price formatter: magnitude-based precision (keeps 2.0804
        on a ~$2 coin, 2dp on ≥$100), float tails killed, trailing zeros stripped."""
        try:
            n = float(price)
        except (TypeError, ValueError):
            return '—'
        if n <= 0:
            return '—'
        dp = cls._sltp_dp(n)
        return '$' + (f"%.{dp}f" % n).rstrip('0').rstrip('.')

    @staticmethod
    def _sltp_dp(n: float) -> int:
        """Decimal places for a Manual SL/TP price by magnitude — enough to keep
        real precision (e.g. a ~$2 coin needs 4dp for 2.0804) while killing float
        tails. Mirrors fmtPrice's tiers: ≥100→2, ≥1→4, <1→5/6/8."""
        if n < 0.0001:
            return 8
        if n < 0.01:
            return 6
        if n < 1:
            return 5
        if n < 100:
            return 4
        return 2

    @classmethod
    def _round_sltp_value(cls, price):
        """Round a Manual SL/TP price to its magnitude-based precision — kills
        float tails (190.0836…02) at the SOURCE so every consumer sees a clean
        value, WITHOUT truncating legitimate precision (2.0804 stays 2.0804).
        Returns the input unchanged on bad input."""
        try:
            n = float(price)
        except (TypeError, ValueError):
            return price
        if n <= 0:
            return n
        return round(n, cls._sltp_dp(n))


# Singleton
_instance: Optional[TradeManager] = None


def get_trade_manager() -> Optional[TradeManager]:
    return _instance


def init_trade_manager(db=None, notifier=None, bybit=None, scanner=None) -> TradeManager:
    global _instance
    if _instance is not None:
        _instance.stop()
    _instance = TradeManager(db=db, notifier=notifier, bybit=bybit, scanner=scanner)
    return _instance
