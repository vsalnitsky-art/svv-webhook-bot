"""📈 ТОРГОВА ПАНЕЛЬ ГРАФІКА (вимога 16.12 — «як у TradingView»).

Заявки Ринок / Ліміт / Стоп з графіка кабінету, лінії позиції й рівнів,
часткове закриття. Відкладені заявки (Ліміт / Стоп) тримає БОТ — так само, як
і решту рівнів угоди (рішення 12.10: на біржі лише відкрита позиція). Коли ціна
дійшла до рівня, бот відкриває угоду ринком у тій самій книзі.

Власник заявок: 'bot' — адміністратор (Trade Manager бота) · 'u<uid>' —
користувач (його особистий Trade Manager). Ключі ніколи не змішуються:
`resolve(owner)` віддає Trade Manager САМЕ цього власника.
"""
import threading
import time
import uuid
from typing import Dict, List, Optional

KINDS = ('limit', 'stop')
BOOKS = ('paper', 'real')
SIDES = ('LONG', 'SHORT')
DB_KEY = 'term_orders_v1'
TICK_SEC = 2.0
MAX_PER_OWNER = 40
OPENED_BY = 'manual → TERM'
KIND_UA = {'limit': 'лімітна', 'stop': 'стоп'}


def _f(x) -> Optional[float]:
    try:
        v = float(x)
        return v if v > 0 and v == v else None
    except (TypeError, ValueError):
        return None


def order_check(kind, side, price, cur) -> str:
    """ЧИСТА: чи має заявка сенс відносно поточної ціни (як біржа).
    Ліміт LONG — нижче ціни, ліміт SHORT — вище; стоп LONG — вище ціни,
    стоп SHORT — нижче. Інакше вона виконалась би одразу → '' лише коли все гаразд."""
    k, sd, px, c = str(kind or ''), str(side or '').upper(), _f(price), _f(cur)
    if k not in KINDS:
        return 'тип заявки: ліміт або стоп'
    if sd not in SIDES:
        return 'напрямок: LONG або SHORT'
    if not px:
        return 'ціна заявки не задана'
    if not c:
        return 'немає поточної ціни'
    below = px < c
    if k == 'limit' and sd == 'LONG' and not below:
        return 'лімітна заявка на купівлю має бути НИЖЧЕ поточної ціни'
    if k == 'limit' and sd == 'SHORT' and below:
        return 'лімітна заявка на продаж має бути ВИЩЕ поточної ціни'
    if k == 'stop' and sd == 'LONG' and below:
        return 'стоп-заявка на купівлю має бути ВИЩЕ поточної ціни'
    if k == 'stop' and sd == 'SHORT' and not below:
        return 'стоп-заявка на продаж має бути НИЖЧЕ поточної ціни'
    return ''


def order_hit(kind, side, price, lo, hi) -> bool:
    """ЧИСТА: ціна за інтервал [lo..hi] (від попереднього такту до поточного)
    дійшла до рівня заявки."""
    px, lo, hi = _f(price), _f(lo), _f(hi)
    if not px or not lo or not hi:
        return False
    sd = str(side or '').upper()
    if (kind == 'limit' and sd == 'LONG') or (kind == 'stop' and sd == 'SHORT'):
        return lo <= px
    return hi >= px


def levels_check(side, ref, sl=None, tp=None) -> str:
    """ЧИСТА: SL / TP відносно ціни входу (ref) — стоп з боку збитку, ціль з боку
    прибутку. '' — гаразд."""
    sd, r, s, t = str(side or '').upper(), _f(ref), _f(sl), _f(tp)
    if not r:
        return ''
    if s and ((sd == 'LONG' and s >= r) or (sd == 'SHORT' and s <= r)):
        return 'стоп-лосс має бути з боку збитку від ціни входу'
    if t and ((sd == 'LONG' and t <= r) or (sd == 'SHORT' and t >= r)):
        return 'тейк-профіт має бути з боку прибутку від ціни входу'
    return ''


def close_pct(remaining, qty) -> Optional[float]:
    """ЧИСТА: скільки % залишку закрити, коли людина ввела КІЛЬКІСТЬ (монети).
    ≥ залишку → 100; ≤ 0 → None."""
    rem, q = _f(remaining), _f(qty)
    if not rem or not q:
        return None
    return 100.0 if q >= rem * 0.9999 else round(q / rem * 100.0, 6)


def norm_order(d: Dict) -> Optional[Dict]:
    """Нова заявка з запиту → запис (або None, якщо поля невірні)."""
    d = d or {}
    S = str(d.get('symbol') or '').upper().strip()
    kind, sd, bk = d.get('kind'), str(d.get('side') or '').upper(), d.get('book')
    px = _f(d.get('price'))
    if not S or kind not in KINDS or sd not in SIDES or bk not in BOOKS or not px:
        return None
    return {'id': uuid.uuid4().hex[:12], 'symbol': S, 'kind': kind, 'side': sd, 'book': bk,
            'price': px, 'margin_usd': _f(d.get('margin_usd')), 'sl': _f(d.get('sl')),
            'tp': _f(d.get('tp')), 'created': time.time(),
            'leverage': _lev(d.get('leverage')),
            'sl_exchange': bool(d.get('sl_exchange')) and bk == 'real'}


def _lev(v):
    from detection.trade_manager import lev_norm
    return lev_norm(v)


def _pf(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def bot_stops(p: Dict, trail_on: bool = True) -> List[Dict]:
    """ЧИСТА (21.12): стопи, які веде БОТ (не Manual SL) — щоб на графіку було
    видно, де угоду закриють: 🔒 фіксація прибутку ШІ, 📈 трейл прибутку ШІ
    (застосований варіант), 🔔 трейл SBR, 🎯 кульмінація. Лише озброєні.
    → [{'kind', 'label', 'price'}]."""
    out: List[Dict] = []
    p = p or {}
    side = str(p.get('side') or '').upper()
    en = _pf(p.get('entry_price'))
    sg = 1.0 if side == 'LONG' else -1.0
    lk = p.get('ai_lock') if isinstance(p.get('ai_lock'), dict) else None
    if lk and lk.get('armed') and en and lk.get('stop_pct') is not None:
        try:
            out.append({'kind': 'lock', 'label': 'Фіксація ШІ',
                        'price': en * (1 + sg * float(lk['stop_pct']) / 100.0)})
        except (TypeError, ValueError):
            pass
    tr = p.get('ai_trail') if isinstance(p.get('ai_trail'), dict) else None
    if trail_on and tr and tr.get('applied') and en:
        v = ((tr.get('v') or {}).get(tr['applied']) or {})
        try:
            from detection import ai_trail as _at
            rk = _at.risk_of(p)
        except Exception:
            rk = None
        if v.get('on_t') and v.get('stop_r') is not None and rk:
            try:
                out.append({'kind': 'trail', 'label': 'Трейл ШІ',
                            'price': en * (1 + sg * float(v['stop_r']) * rk / 100.0)})
            except (TypeError, ValueError):
                pass
    for key, lbl in (('sbr_trail', 'Трейл SBR'), ('exh_trail', 'Кульмінація')):
        st = p.get(key) if isinstance(p.get(key), dict) else None
        px = _pf((st or {}).get('stop_px'))
        if px:
            out.append({'kind': key, 'label': lbl, 'price': px})
    return out


# 🎨 24.12: джерело рівня → колір у таблицях (бот і інфосайт — однаково).
LVL_SRC = ('user', 'auto', 'be', 'lock', 'trail', 'sbr_trail', 'exh_trail', 'strategy')


def levels_view(p: Dict, trail_on: bool = True) -> Dict:
    """ЧИСТА (24.12): рівні угоди для колонок Manual SL / TP-1 / TP-2.
    `sl` / `tp1` / `tp2` = {px, src, by, tf}; `stop` — ДІЮЧИЙ стоп, коли бот
    тримає тісніший за Manual SL (🔒 фіксація, 📈 трейл, 🔔 SBR, 🎯 кульмінація):
    {px, src, label, pct} (pct — у % від входу, + = у прибутку)."""
    p = p or {}
    out: Dict = {}
    side = str(p.get('side') or '').upper()
    sg = 1.0 if side == 'LONG' else -1.0
    en = _pf(p.get('entry_price'))
    msl = _pf(p.get('manual_sl'))
    if msl:
        src = 'be' if p.get('sl_breakeven') else (
            'auto' if p.get('manual_sl_src') == 'auto' else 'user' if p.get('manual_sl_src') == 'user' else '')
        out['sl'] = {'px': msl, 'src': src, 'by': p.get('manual_sl_by') or '',
                     'tf': p.get('manual_sl_tf') or ''}
    elif _pf(p.get('sl_price')):
        out['sl'] = {'px': _pf(p.get('sl_price')), 'src': 'strategy', 'by': 'Стратегічний SL', 'tf': ''}
    for key, fld, sfld, bfld in (('tp1', 'manual_tp1', 'manual_tp1_src', 'manual_tp1_by'),
                                 ('tp2', 'manual_tp', 'manual_tp_src', 'manual_tp_by')):
        v = _pf(p.get(fld))
        if v:
            out[key] = {'px': v, 'src': p.get(sfld) if p.get(sfld) in ('auto', 'user') else '',
                        'by': p.get(bfld) or ''}
    if 'tp2' not in out and not out.get('tp1') and _pf(p.get('tp_price')):
        out['tp2'] = {'px': _pf(p.get('tp_price')), 'src': 'strategy', 'by': 'Стратегічний TP', 'tf': ''}
    best = None
    for st in bot_stops(p, trail_on):
        px = _pf(st.get('price'))
        if not px:
            continue
        if best is None or sg * (px - best['px']) > 0:
            best = {'px': px, 'src': st.get('kind') or '', 'label': st.get('label') or ''}
    cur_sl = (out.get('sl') or {}).get('px')
    if best and (not cur_sl or sg * (best['px'] - cur_sl) > 0):
        if en:
            best['pct'] = round(sg * (best['px'] - en) / en * 100.0, 3)
        out['stop'] = best
    return out


def pos_view(tm, symbol: str, book: str) -> Optional[Dict]:
    """Відкрита угода монети в книзі — для ліній на графіку."""
    shadow = book == 'paper'
    with tm._lock:
        p = (tm._shadow_positions if shadow else tm._positions).get(symbol)
        p = dict(p) if p else None
    if not p:
        return None
    try:
        entry = float(p.get('entry_price') or 0)
    except (TypeError, ValueError):
        entry = 0.0
    coins = None
    lev = None
    if shadow:
        try:
            sz = tm._paper_size_of(p) or {}
            coins = float(sz.get('qty') or 0) * float(p.get('remaining_qty', 1.0) or 0)
            lev = sz.get('lev')
        except Exception:
            coins = None
    else:
        try:
            coins = float(p.get('remaining_qty', p.get('qty')) or 0)
        except (TypeError, ValueError):
            coins = None
        lev = p.get('leverage') or (tm._settings or {}).get('leverage')
    # 21.12: Manual SL / TP — основні; немає їх → стратегічні SL / TP угоди
    # (`sl_price` / `tp_price`, їх теж виконує бот) — на графіку видно, де угоду закриють
    sl, tp2 = _pf(p.get('manual_sl')), _pf(p.get('manual_tp'))
    sl_src = 'manual' if sl else ''
    tp2_src = 'manual' if tp2 else ''
    if not sl and _pf(p.get('sl_price')):
        sl, sl_src = _pf(p.get('sl_price')), 'strategy'
    if not tp2 and _pf(p.get('tp_price')):
        tp2, tp2_src = _pf(p.get('tp_price')), 'strategy'
    try:
        from detection import ai_signals as _ais
        trail_on = (_ais.ai_settings_now() or {}).get('profit_trail') != 'off'
    except Exception:
        trail_on = True
    return {'book': book, 'symbol': symbol, 'side': p.get('side'), 'entry': entry,
            'coins': coins, 'lev': lev, 'opened_at': p.get('opened_at'),
            'sl': sl, 'sl_src': sl_src, 'tp1': _pf(p.get('manual_tp1')),
            'tp2': tp2, 'tp2_src': tp2_src, 'tp1_done': bool(p.get('tp1_done')),
            'stops': bot_stops(p, trail_on),
            'liq': p.get('liq_price') or None, 'manual': bool(p.get('manual_mode')),
            # 🏦 23.12: стоп на біржі (лише real)
            'ex_sl_on': bool(p.get('exchange_sl_on')) and not shadow,
            'ex_sl': _pf(p.get('exchange_sl')) if not shadow else None,
            'ex_sl_err': (p.get('exchange_sl_err') or '') if not shadow else ''}


WALLET_PANEL_AGE = 5.0   # 📈 23.12: доступна маржа реального рахунку — не старша за 5 с


def account_view(tm, book: str) -> Dict:
    """Вільна маржа і плече книги — для поля «Маржа USD», повзунка % і плеча.

    📈 23.12: «доступно» ЗАВЖДИ за вирахуванням відкритих угод:
    - paper — книга бота (`_paper_ledger_now`: гаманець − маржа відкритих угод
      + їхній незафіксований ЗБИТОК, прибуток не рахується — як на біржі);
    - real — біржа (`totalAvailableBalance` UTA: маржа позицій і заявок уже
      вирахувана), знімок не старший за WALLET_PANEL_AGE."""
    from detection.trade_manager import LEV_MAX
    s = tm._settings or {}
    if book == 'paper':
        try:
            led = tm._paper_ledger_now() or {}
        except Exception:
            led = {}
        from detection.trade_manager import fee_pct_sane, FEE_PCT_BYBIT
        n_open = 0
        try:
            with tm._lock:
                n_open = len(tm._shadow_positions)
        except Exception:
            pass
        return {'available': led.get('available'), 'equity': led.get('equity'),
                'wallet': led.get('wallet'), 'margin_used': led.get('margin_used'),
                'deposit': led.get('deposit'), 'open_n': n_open, 'src': 'paper',
                'lev': int(float(s.get('paper_leverage', s.get('leverage', 10)) or 10)),
                'lev_max': LEV_MAX, 'ok': bool(led),
                'fee_pct': fee_pct_sane(s.get('paper_fee_pct', FEE_PCT_BYBIT))}
    w = {}
    try:
        try:
            w = tm.wallet_info(max_age=WALLET_PANEL_AGE) or {}
        except TypeError:                       # старіший TM без max_age
            w = tm.wallet_info() or {}
    except Exception:
        w = {}
    n_open = 0
    try:
        with tm._lock:
            n_open = len(tm._positions)
    except Exception:
        pass
    am = w.get('avail_margin')
    return {'available': am if am is not None else w.get('available'),
            'equity': w.get('equity'), 'wallet': w.get('wallet'),
            'margin_used': w.get('im_used'), 'upnl': w.get('upnl'),
            'open_n': n_open, 'src': 'exchange', 'at': w.get('at'),
            'stale': bool(w.get('stale')),
            'lev': int(float(s.get('leverage', 10) or 10)), 'lev_max': LEV_MAX,
            'ok': bool(w.get('ok')), 'reason': w.get('reason') or ''}


def set_levels(tm, symbol, book, sl=None, tp=None, tp1=None, log_sink=None) -> Dict:
    """✏️ Перетягнули SL / TP на графіку. None — не чіпати, 0 — зняти."""
    from detection.activity_log import owner_scope
    kw = {}
    if sl is not None:
        kw['manual_sl'] = sl
    if tp is not None:
        kw['manual_tp'] = tp
    if tp1 is not None:
        kw['manual_tp1'] = tp1
    if not kw:
        return {'ok': False, 'reason': 'рівні не змінено'}
    with owner_scope(log_sink):
        try:
            r = tm.update_manual_sl_tp(symbol, is_shadow=(book == 'paper'), origin='user', **kw) or {}
        except Exception as e:
            return {'ok': False, 'reason': str(e)[:200]}
    if not r.get('ok'):
        return {'ok': False, 'reason': r.get('reason') or r.get('error') or 'не прийнято'}
    return {'ok': True}


def close_position(tm, symbol, book, pct=None, qty=None, log_sink=None) -> Dict:
    """✕ Закрити позицію: повністю або частково (кількість монет / %)."""
    from detection.activity_log import owner_scope
    v = pos_view(tm, symbol, book)
    if not v:
        return {'ok': False, 'reason': f'{symbol}: угоди в цій книзі немає'}
    p = _f(pct)
    if p is None and qty is not None:
        p = close_pct(v.get('coins'), qty)
    if p is None:
        p = 100.0
    p = min(100.0, p)
    shadow = book == 'paper'
    with owner_scope(log_sink):
        try:
            if p >= 99.9999:
                r = (tm.manual_close_shadow(symbol) if shadow else tm.manual_close(symbol)) or {}
                return {'ok': bool(r.get('ok', True)), 'reason': r.get('reason') or '', 'pct': 100.0}
            px = tm._get_current_price(symbol)
            if not px:
                return {'ok': False, 'reason': f'{symbol}: немає ціни'}
            before = v.get('coins')
            (tm._partial_close_shadow if shadow else tm._partial_close)(symbol, p, float(px), 'manual')
        except Exception as e:
            return {'ok': False, 'reason': str(e)[:200]}
    after = pos_view(tm, symbol, book)
    if after and before and after.get('coins') and abs(float(after['coins']) - float(before)) < 1e-12:
        return {'ok': False, 'reason': 'кількість менша за мінімальний ордер біржі — позицію не змінено'}
    return {'ok': True, 'pct': p, 'closed_all': after is None}


class TermOrders:
    """Відкладені заявки всіх власників + потік, що їх виконує."""

    def __init__(self, db=None, resolve=None, tick_sec: float = TICK_SEC):
        self.db = db
        self.resolve = resolve          # owner → (tm, log_sink) | (None, None)
        self.tick_sec = tick_sec
        self._lock = threading.RLock()
        self._orders: Dict[str, List[Dict]] = {}
        self._px: Dict[str, float] = {}
        self._th = None
        self._stop = False
        self.events: List[Dict] = []
        self._load()

    # ── сховище ──
    def _load(self):
        try:
            d = self.db.get_setting(DB_KEY, {}) if self.db is not None else {}
        except Exception:
            d = {}
        if isinstance(d, dict):
            self._orders = {k: [o for o in v if isinstance(o, dict)] for k, v in d.items()
                            if isinstance(v, list)}

    def _save(self):
        if self.db is None:
            return
        try:
            self.db.set_setting(DB_KEY, {k: v for k, v in self._orders.items() if v})
        except Exception as e:
            print(f'[TERM] save: {e}')

    # ── API ──
    def list(self, owner: str, symbol: Optional[str] = None) -> List[Dict]:
        S = str(symbol or '').upper()
        with self._lock:
            return [dict(o) for o in self._orders.get(owner, []) if not S or o.get('symbol') == S]

    def place(self, owner: str, d: Dict, tm=None) -> Dict:
        o = norm_order(d)
        if not o:
            return {'ok': False, 'reason': 'невірні параметри заявки'}
        if tm is None and self.resolve:
            tm, _ = self.resolve(owner)
        cur = None
        try:
            cur = tm._get_current_price(o['symbol']) if tm is not None else None
        except Exception:
            cur = None
        why = order_check(o['kind'], o['side'], o['price'], cur)
        if not why:
            why = levels_check(o['side'], o['price'], o.get('sl'), o.get('tp'))
        if why:
            return {'ok': False, 'reason': why}
        with self._lock:
            lst = self._orders.setdefault(owner, [])
            if len(lst) >= MAX_PER_OWNER:
                return {'ok': False, 'reason': f'забагато відкладених заявок (≤{MAX_PER_OWNER})'}
            lst.append(o)
            self._save()
        return {'ok': True, 'order': dict(o)}

    def cancel(self, owner: str, oid: str) -> Dict:
        with self._lock:
            lst = self._orders.get(owner, [])
            n = len(lst)
            self._orders[owner] = [o for o in lst if o.get('id') != oid]
            ok = len(self._orders[owner]) < n
            if ok:
                self._save()
        return {'ok': ok, 'reason': '' if ok else 'заявку не знайдено'}

    def modify(self, owner: str, oid: str, tm=None, **kw) -> Dict:
        """Перетягнули заявку (price) або її SL / TP на графіку."""
        with self._lock:
            o = next((x for x in self._orders.get(owner, []) if x.get('id') == oid), None)
            if not o:
                return {'ok': False, 'reason': 'заявку не знайдено'}
            new = dict(o)
        for k in ('price', 'sl', 'tp'):
            if k in kw and kw[k] is not None:
                v = _f(kw[k])
                if k == 'price' and not v:
                    return {'ok': False, 'reason': 'невірна ціна'}
                new[k] = v
        if tm is None and self.resolve:
            tm, _ = self.resolve(owner)
        cur = None
        try:
            cur = tm._get_current_price(new['symbol']) if tm is not None else None
        except Exception:
            cur = None
        why = order_check(new['kind'], new['side'], new['price'], cur) or \
            levels_check(new['side'], new['price'], new.get('sl'), new.get('tp'))
        if why:
            return {'ok': False, 'reason': why}
        with self._lock:
            lst = self._orders.get(owner, [])
            for i, x in enumerate(lst):
                if x.get('id') == oid:
                    lst[i] = new
            self._save()
        return {'ok': True, 'order': dict(new)}

    # ── виконання ──
    def tick(self) -> int:
        with self._lock:
            owners = {k: [dict(o) for o in v] for k, v in self._orders.items() if v}
        done = 0
        for owner, lst in owners.items():
            tm, sink = (self.resolve(owner) if self.resolve else (None, None))
            if tm is None:
                continue
            for o in lst:
                S = o['symbol']
                try:
                    cur = tm._get_current_price(S)
                except Exception:
                    cur = None
                cur = _f(cur)
                if not cur:
                    continue
                key = owner + '|' + o['id']
                prev = self._px.get(key, cur)
                self._px[key] = cur
                if order_hit(o['kind'], o['side'], o['price'], min(prev, cur), max(prev, cur)):
                    self._fill(owner, o, tm, sink, cur)
                    done += 1
        return done

    def _fill(self, owner, o, tm, sink, cur):
        from detection import user_tm
        self.cancel(owner, o['id'])
        self._px.pop(owner + '|' + o['id'], None)
        r = user_tm.terminal_open(tm, o['symbol'], o['side'], o['book'], o.get('sl'), o.get('tp'),
                                  log_sink=sink, margin_usd=o.get('margin_usd'),
                                  opened_by=OPENED_BY, leverage=o.get('leverage'),
                                  sl_exchange=bool(o.get('sl_exchange'))) or {}
        txt = (f"📌 {KIND_UA.get(o['kind'], o['kind'])} заявка {o['side']} "
               f"{o['symbol']} по {o['price']:g} — ціна дійшла ({cur:g}) → "
               + ('угоду відкрито' if r.get('ok') else 'НЕ відкрито: ' + str(r.get('reason') or '')))
        ev = {'t': time.time(), 'owner': owner, 'order': o, 'ok': bool(r.get('ok')),
              'reason': r.get('reason') or '', 'text': txt}
        with self._lock:
            self.events = (self.events + [ev])[-200:]
        try:
            from detection.activity_log import owner_scope
            with owner_scope(sink):
                tm.log(o['symbol'], 'opened' if r.get('ok') else 'rejected', txt, side=o['side'])
        except Exception:
            try:
                from detection.activity_log import log_activity
                log_activity(o['symbol'], 'opened' if r.get('ok') else 'rejected', txt,
                             side=o['side'], source='TERM')
            except Exception:
                pass
        return r

    def events_for(self, owner: str, since: float = 0.0) -> List[Dict]:
        with self._lock:
            return [dict(e) for e in self.events if e['owner'] == owner and e['t'] > since]

    def start(self):
        if self._th is not None:
            return
        self._stop = False

        def run():
            while not self._stop:
                try:
                    self.tick()
                except Exception as e:
                    print(f'[TERM] tick: {e}')
                time.sleep(self.tick_sec)

        self._th = threading.Thread(target=run, name='term-orders', daemon=True)
        self._th.start()


_eng: Optional[TermOrders] = None


def init_term_orders(db, resolve) -> TermOrders:
    global _eng
    if _eng is None:
        _eng = TermOrders(db, resolve)
        _eng.start()
    return _eng


def get_term_orders() -> Optional[TermOrders]:
    return _eng
