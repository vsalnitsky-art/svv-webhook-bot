"""🚀 «Пробій із накопичення» — сценарій тестових угод на монетах Пружин (29.12).

Перевірка на 1h-свічках 28.10–28.12 (57 монет WATCHLIST + 110 монет «скану»,
стоп 2 %, 🔒 фіксація 1.0 / 0.5, 24 год, комісія 0.11 %):
  • 🌀 WATCHLIST: монета перейшла «😴 без заряду → ⏳ заряджається», стиснення
    6–23 свічки, перше закриття 1h за 24-год коробкою В БІК нахилу Пружини →
    +0.42 % на угоду, 76 % у плюсі, обидві половини даних у плюсі;
  • 🔭 скан біржі: монета стала «🌀 заряджена», стиснення < 24 свічок, перше
    закриття 1h за коробкою (будь-який бік) → +0.22 %, обидві половини в плюсі.

Правила (ЧИСТІ функції нижче, рушій лише збирає дані):
  подія → «чекаємо пробій» (≤ `win_h` год) → перше закриття 1h-свічки за межею
  коробки 24 закритих 1h-свічок ДО події → вхід за поточною ціною.
  Коробка = ті самі 24 свічки, що бачив `spring_coil.analyze` у момент події.
  WATCHLIST — пробій мусить бути в бік нахилу, інакше подію знято.

Книга: за замовчуванням ЛИШЕ paper (рішення користувача 29.12). Перемикач `real`
(деф. ВИМК) пускає той самий сигнал звичайним шляхом Trade Manager: реальна угода
за правилами TRD / TM / ліміту позицій (`route_book`) + тестовий «близнюк»;
TM вимкнено чи TRD немає → лише paper. Код вмикати не треба — лише перемикач.
Супровід TM (`pos['sbk']`): Manual SL = ОСТАННІЙ OB 15m у бік угоди + буфер
(той самий `AiEngine._ai_ob_stop`, що в угод ШІ; без стелі; немає OB → угоди немає;
розмір і плече — від стопу, правило ШІ `risk_sizing`),
🔒 фіксація прибутку (параметри ШІ), вихід через `hold_h` год. Решта автоматики
бота угоду не чіпає.
"""
import json
import threading
import time
from typing import Dict, List, Optional, Tuple

DB_SET = 'spring_break_settings'
DB_STATE = 'spring_break_v1'
OPENED_BY = 'sbk'
DEFAULTS = {'enabled': True, 'real': False, 'wl': True, 'scan': True, 'hold_h': 24,
            'dur_min': 6, 'dur_max': 23, 'win_h': 24,
            # 29.12 (історія бірж, 136 монет, 180 днів): пробій + OI за 4 год > +2 % →
            # +1.29 % на угоду, 6 з 6 відрізків часу в плюсі; 🔒 фіксація з'їдала це до +0.13 %
            'oi_min_pct': 2.0, 'lock': False}
OI_URL = 'https://api.bybit.com/v5/market/open-interest'
TICK_SEC = 30
SETTLE_SEC = 60          # після закриття 1h-бару — щоб біржа віддала закриту свічку
BOX = 24
LOG_MAX = 80
KIND_UA = {'wl': '🌀 WATCHLIST · ⏳ заряджається', 'scan': '🔭 скан · 🌀 заряджена'}


# ─────────────────────────── ЧИСТІ функції ───────────────────────────
def settings_norm(raw) -> Dict:
    s = dict(DEFAULTS)
    if isinstance(raw, dict):
        for k in ('enabled', 'real', 'wl', 'scan', 'lock'):
            if k in raw:
                s[k] = bool(raw[k])
        for k, lo, hi in (('hold_h', 1, 168), ('dur_min', 0, 100),
                          ('dur_max', 1, 200), ('win_h', 1, 72)):
            try:
                v = float(raw[k])
                s[k] = max(lo, min(hi, v))
            except (KeyError, TypeError, ValueError):
                pass
        try:
            if 'oi_min_pct' in raw:
                s['oi_min_pct'] = round(max(0.0, min(50.0, float(raw['oi_min_pct']))), 2)
        except (TypeError, ValueError):
            pass
        for k in ('hold_h', 'dur_min', 'dur_max', 'win_h'):
            s[k] = int(s[k])
    if s['dur_max'] < s['dur_min']:
        s['dur_max'] = s['dur_min']
    return s


def event_of(kind: str, prev: Optional[Dict], rec: Dict) -> bool:
    """Подія етапу Пружини на новому закритому барі.
    wl: «😴 без заряду» → «⏳ заряджається»; scan: стала «🌀 заряджена»."""
    st = (rec or {}).get('state')
    ps = (prev or {}).get('state')
    if prev is None:
        return False                     # перший показ монети — тиха база
    if kind == 'wl':
        return ps == 'flat' and st == 'building'
    return st == 'charged' and ps != 'charged'


def arm(kind: str, S: str, rec: Dict, s: Dict, now: float) -> Tuple[Optional[Dict], str]:
    """Подія → запис «чекаємо пробій» або причина, чому ні."""
    try:
        dur = int(rec.get('squeeze_bars') or 0)
        bt = int(float(rec.get('bar_t')))
    except (TypeError, ValueError):
        return None, 'немає часу бару'
    lean = rec.get('lean') if rec.get('lean') in ('LONG', 'SHORT') else None
    if kind == 'wl':
        if lean is None:
            return None, 'нахил Пружини не визначений'
        if not (s['dur_min'] <= dur <= s['dur_max']):
            return None, f"стиснення {dur} св. поза {s['dur_min']}–{s['dur_max']}"
    elif dur > s['dur_max']:
        return None, f"стиснення {dur} св. > {s['dur_max']}"
    return {'S': S, 'kind': kind, 't0': bt, 'lean': lean, 'dur': dur,
            'charge': rec.get('charge'), 'at': now,
            'until': bt + 3600 + int(s['win_h']) * 3600, 'chk': bt}, ''


def box_of(bars: List[Dict], t0: int) -> Optional[Tuple[float, float]]:
    """Коробка = 24 закриті 1h-свічки до події включно (бар `t0` — останній закритий)."""
    pre = [b for b in bars if int(b['t']) <= t0][-BOX:]
    if len(pre) < BOX:
        return None
    return max(float(b['h']) for b in pre), min(float(b['l']) for b in pre)


def breakout(pend: Dict, bars: List[Dict], now: float) -> Optional[Dict]:
    """Перше ЗАКРИТТЯ 1h-свічки за коробкою після події → {side, t, close} | None."""
    bx = box_of(bars, int(pend['t0']))
    if not bx:
        return None
    hi, lo = bx
    for b in bars:
        t = int(b['t'])
        if t <= int(pend['t0']) or t + 3600 > now or t + 3600 > int(pend['until']):
            continue
        c = float(b['p'])
        if c > hi:
            return {'side': 'LONG', 't': t, 'close': c, 'box': [hi, lo]}
        if c < lo:
            return {'side': 'SHORT', 't': t, 'close': c, 'box': [hi, lo]}
    return None


def decide(pend: Dict, side: str) -> Tuple[bool, str]:
    if pend.get('kind') == 'wl' and side != pend.get('lean'):
        return False, f"пробій {side} проти нахилу Пружини {pend.get('lean')}"
    return True, ''


def oi_change(rows, t: float, hours: float = 4.0) -> Optional[float]:
    """Зміна OI у % за `hours` год до моменту `t`: rows [(t_sec, oi)] (будь-який порядок)."""
    try:
        pts = sorted((float(a), float(b)) for a, b in rows or [] if b)
    except (TypeError, ValueError):
        return None
    now_v = [v for ts, v in pts if ts <= t]
    old_v = [v for ts, v in pts if ts <= t - hours * 3600]
    if not now_v or not old_v or old_v[-1] <= 0:
        return None
    return (now_v[-1] / old_v[-1] - 1.0) * 100.0


def oi_gate(oi4, min_pct: float) -> Tuple[bool, str]:
    """OI за 4 год має зрости > min_pct (у будь-який бік пробою). 0 = вимкнено."""
    if not min_pct or min_pct <= 0:
        return True, ''
    if oi4 is None:
        return False, 'немає даних OI — пробій без підтвердження OI не беремо'
    if oi4 <= min_pct:
        return False, f'OI за 4 год {oi4:+.2f}% ≤ +{min_pct:g}% — пробій без притоку позицій'
    return True, ''


def stop_ok(side: str, price: float, lvl) -> bool:
    """Стоп з правильного боку від ціни: LONG — нижче, SHORT — вище."""
    try:
        lvl = float(lvl)
    except (TypeError, ValueError):
        return False
    return lvl > 0 and ((side == 'LONG' and lvl < price) or (side == 'SHORT' and lvl > price))


def norm_bars(rows) -> List[Dict]:
    out = []
    for b in rows or []:
        try:
            t = int(float(b.get('t')))
            t = t // 1000 if t > 10 ** 12 else t
            out.append({'t': t, 'h': float(b.get('h', b.get('high'))),
                        'l': float(b.get('l', b.get('low'))),
                        'p': float(b.get('p', b.get('c', b.get('close'))))})
        except (TypeError, ValueError, AttributeError):
            continue
    out.sort(key=lambda x: x['t'])
    return out


# ─────────────────────────── рушій ───────────────────────────
def _default_wl() -> Dict:
    try:
        from detection.smc_scanner import get_smc_scanner
        sc = get_smc_scanner()
        return (sc.spring_for() if sc is not None else {}) or {}
    except Exception:
        return {}


def _default_scan() -> Dict:
    import sys
    m = sys.modules.get('detection.spring_scan')
    eng = m.get_spring_scan() if m is not None else None
    if eng is None:
        return {}
    try:
        return {r['symbol']: r for r in eng.rows() if r.get('bybit') is not False}
    except Exception:
        return {}


def _default_bars(S: str) -> List[Dict]:
    from detection.market_data import get_market_data
    return get_market_data().fetch_klines(S, 40, '1h') or []


def _default_oi(S: str):
    """OI 1h з Bybit (один запит на пробій) → [(t_sec, oi)]."""
    import requests
    r = requests.get(OI_URL, params={'category': 'linear', 'symbol': S, 'intervalTime': '1h',
                                     'limit': 8}, timeout=8)
    rows = ((r.json() or {}).get('result') or {}).get('list') or []
    return [(int(x['timestamp']) // 1000, float(x['openInterest'])) for x in rows if x.get('openInterest')]


def _default_stop(S: str, side: str, price: float):
    """🛑 Стоп = останній OB 15m у бік угоди + буфер — ТА САМА функція, що в угод ШІ."""
    import sys
    m = sys.modules.get('detection.ai_signals')
    eng = m.get_ai_engine() if m is not None else None
    if eng is None:
        return None, 'рушій ШІ недоступний'
    return eng._ai_ob_stop(S, side, price, tfs=('15m',))


def _risk_cfg() -> Dict:
    import sys
    m = sys.modules.get('detection.ai_signals')
    try:
        return m.ai_settings_now() if m is not None else {}
    except Exception:
        return {}


def _default_tm():
    from detection.trade_manager import get_trade_manager
    return get_trade_manager()


class SpringBreak:
    def __init__(self, db=None, wl=None, scan=None, bars=None, tm=None, now=None, stop=None, risk=None, oi=None):
        self.db = db
        self._wl = wl or _default_wl
        self._scan = scan or _default_scan
        self._bars = bars or _default_bars
        self._tm = tm or _default_tm
        self._stop = stop or _default_stop
        self._risk = risk or _risk_cfg
        self._oi = oi or _default_oi
        self._now = now or time.time
        self._lock = threading.Lock()
        self._last: Dict[str, Dict] = {}      # 'kind|S' → {state, bar_t}
        self._seen_kind: set = set()
        self._pend: Dict[str, Dict] = {}
        self._log: List[Dict] = []
        self._stats = {'events': 0, 'armed': 0, 'skipped': 0, 'expired': 0, 'against': 0,
                       'opened': 0, 'rejected': 0, 'oi_low': 0}
        self._settings = dict(DEFAULTS)
        self._running = False
        self._load()

    # ---- БД ----
    def _get(self, k):
        if self.db is None:
            return None
        try:
            v = self.db.get_setting(k, None)
            return json.loads(v) if isinstance(v, str) else v
        except Exception:
            return None

    def _set(self, k, v):
        if self.db is None:
            return
        try:
            self.db.set_setting(k, v)
        except Exception:
            pass

    def _load(self):
        self._settings = settings_norm(self._get(DB_SET) or {})
        st = self._get(DB_STATE) or {}
        if isinstance(st, dict):
            self._pend = {k: v for k, v in (st.get('pend') or {}).items() if isinstance(v, dict)}
            self._log = list(st.get('log') or [])[-LOG_MAX:]
            self._stats.update({k: int(v) for k, v in (st.get('stats') or {}).items()
                                if k in self._stats})

    def _persist(self):
        self._set(DB_STATE, {'pend': self._pend, 'log': self._log[-LOG_MAX:], 'stats': self._stats})

    def settings(self) -> Dict:
        return dict(self._settings)

    def update_settings(self, raw: Dict) -> Dict:
        with self._lock:
            self._settings = settings_norm(dict(self._settings, **(raw or {})))
            self._set(DB_SET, self._settings)
            return dict(self._settings)

    def _note(self, S, kind, ev, text, now):
        self._log.append({'t': now, 'S': S, 'kind': kind, 'ev': ev, 'text': text})
        self._log = self._log[-LOG_MAX:]
        if ev in ('opened', 'rejected', 'against'):
            try:
                from detection.activity_log import log_activity
                log_activity(S, 'signal' if ev == 'opened' else 'rejected',
                             f'🚀 Пробій із накопичення ({KIND_UA.get(kind, kind)}): {text}',
                             source='SBK')
            except Exception:
                pass

    # ---- такт ----
    def tick(self):
        s = self._settings
        now = float(self._now())
        if not s['enabled']:
            return
        srcs = []
        if s['wl']:
            srcs.append(('wl', self._wl() or {}))
        if s['scan']:
            srcs.append(('scan', self._scan() or {}))
        changed = False
        for kind, recs in srcs:
            first = kind not in self._seen_kind
            for S, rec in recs.items():
                S = str(S).upper()
                key = f'{kind}|{S}'
                try:
                    bt = int(float(rec.get('bar_t')))
                except (TypeError, ValueError):
                    continue
                prev = self._last.get(key)
                if prev and prev.get('bar_t') == bt:
                    continue
                if prev is None and kind == 'scan' and not first:
                    prev = {'state': 'none'}        # монета щойно зʼявилась у таблиці скану
                self._last[key] = {'state': rec.get('state'), 'bar_t': bt}
                if not event_of(kind, prev, rec) or S in self._pend:
                    continue
                self._stats['events'] += 1
                p, why = arm(kind, S, rec, s, now)
                if p is None:
                    self._stats['skipped'] += 1
                    self._note(S, kind, 'skip', why, now)
                else:
                    self._stats['armed'] += 1
                    self._pend[S] = p
                    self._note(S, kind, 'armed',
                               f"чекаємо пробій коробки ≤ {s['win_h']} год (нахил {p.get('lean') or '—'}, "
                               f"стиснення {p['dur']} св.)", now)
                changed = True
            self._seen_kind.add(kind)
        changed = self._check_pending(now) or changed
        if changed:
            self._persist()

    def _check_pending(self, now: float) -> bool:
        hour = int(now // 3600) * 3600
        if now - hour < SETTLE_SEC:
            return False
        changed = False
        for S, p in list(self._pend.items()):
            if int(p.get('chk') or 0) >= hour:
                continue
            p['chk'] = hour
            changed = True
            try:
                bars = norm_bars(self._bars(S))
            except Exception:
                bars = []
            bo = breakout(p, bars, now) if bars else None
            if bo is None:
                if now > int(p['until']) + SETTLE_SEC:
                    self._pend.pop(S, None)
                    self._stats['expired'] += 1
                    self._note(S, p['kind'], 'expired', f"пробою за {self._settings['win_h']} год не було", now)
                continue
            self._pend.pop(S, None)
            ok, why = decide(p, bo['side'])
            if not ok:
                self._stats['against'] += 1
                self._note(S, p['kind'], 'against', why, now)
                continue
            mn = float(self._settings.get('oi_min_pct') or 0)
            oi4 = None
            if mn > 0:
                try:
                    oi4 = oi_change(self._oi(S), int(bo['t']) + 3600)
                except Exception:
                    oi4 = None
            ok, why = oi_gate(oi4, mn)
            if not ok:
                self._stats['oi_low'] += 1
                self._note(S, p['kind'], 'oi_low', why, now)
                continue
            bo['oi4'] = None if oi4 is None else round(oi4, 2)
            self._enter(S, bo['side'], p, bo, now)
        return changed

    def _enter(self, S, side, p, bo, now):
        s = self._settings
        tm = self._tm()
        if tm is None:
            self._stats['rejected'] += 1
            self._note(S, p['kind'], 'rejected', 'Trade Manager недоступний', now)
            return
        real = bool(s.get('real'))
        try:
            busy = (tm._shadow_positions or {}).get(S) if not real else (
                (tm._positions or {}).get(S) or (tm._shadow_positions or {}).get(S))
        except Exception:
            busy = None
        if busy:
            self._stats['rejected'] += 1
            self._note(S, p['kind'], 'rejected', 'по монеті вже є угода', now)
            return
        try:
            px = float(tm._get_current_price(S) or bo['close'])
        except Exception:
            px = float(bo['close'])
        try:
            sl, slbl = self._stop(S, side, px)
        except Exception as e:
            sl, slbl = None, f'{type(e).__name__}: {e}'[:80]
        if not stop_ok(side, px, sl):
            self._stats['rejected'] += 1
            self._note(S, p['kind'], 'rejected', f"немає OB 15m у бік {side} — SL ставимо лише за ним, "
                                                 f"угоду не відкриваємо{(' (' + slbl + ')') if slbl and not sl else ''}", now)
            return
        sl = float(sl)
        d_pct = abs(px - sl) / px * 100.0
        kw = dict(bypass_gates=True, opened_by=OPENED_BY, manual_sl=sl)
        if not real:  # 🧪 лише тестова книга
            kw.update(by_hand=True, book='paper')
        # ⚖ розмір і плече від стопу — те саме правило, що в угод ШІ (`risk_sizing`)
        cm, rc = None, self._risk() or {}
        if rc.get('risk_sizing', True):
            try:
                import sys
                tmm = sys.modules.get('detection.trade_manager') or sys.modules.get(type(tm).__module__)
                want = max(int(float(tm._settings.get('leverage', 10) or 10)),
                           int(float(tm._settings.get('paper_leverage', 10) or 10)))
                cap = tmm.safe_leverage(d_pct, want, float(rc.get('liq_share') or 0.8))
                if cap is None:
                    self._stats['rejected'] += 1
                    self._note(S, p['kind'], 'rejected', f"стоп −{d_pct:.2f}% зайшов би за ліквідацію "
                                                         f"навіть при 1× — угоду не відкриваємо", now)
                    return
                cm = tmm.risk_override(tmm.risk_scale(d_pct, float(rc.get('risk_ref_pct') or 2.0)), sl, cap)
            except Exception:
                cm = None
        if cm is not None:
            with cm:
                r = tm.manual_open(S, side, **kw) or {}
        else:
            r = tm.manual_open(S, side, **kw) or {}
        if not r.get('ok'):
            self._stats['rejected'] += 1
            self._note(S, p['kind'], 'rejected', f"не відкрито: {r.get('reason') or r.get('error') or '?'}", now)
            return
        books = []
        try:
            with tm._lock:
                for nm, book in (('real', getattr(tm, '_positions', None) or {}),
                                 ('paper', tm._shadow_positions or {})):
                    pos = book.get(S)
                    if pos is None or str(pos.get('opened_by') or OPENED_BY).split('→')[0].strip() != OPENED_BY:
                        continue
                    books.append(nm)
                    if not pos.get('manual_sl'):
                        pos['manual_sl'] = sl
                    pos['manual_sl_src'], pos['manual_sl_by'] = 'auto', '🚀 Пробій · OB 15m + буфер'
                    pos['manual_sl_tf'] = '15M'
                    pos['sbk'] = {'kind': p['kind'], 'hold_h': s['hold_h'], 'stop_pct': round(d_pct, 3),
                                  'lean': p.get('lean'), 'dur': p.get('dur'), 'charge': p.get('charge'),
                                  'box': bo.get('box'), 'bo_t': bo.get('t'), 'oi4': bo.get('oi4'),
                                  'lock': bool(s.get('lock'))}
            tm._persist_shadow_positions()
            if 'real' in books and hasattr(tm, '_persist_book'):
                tm._persist_book(False)
        except Exception:
            pass
        self._stats['opened'] += 1
        _oi_txt = '' if bo.get('oi4') is None else f" · OI 4 год {bo['oi4']:+.2f}%"
        self._note(S, p['kind'], 'opened',
                   f"пробій {side} (закриття {bo['close']:g} за коробкою) → "
                   f"{' + '.join({'real': '🏦 реальна', 'paper': '🧪 тестова'}[b] for b in books) or 'угода'} {side} "
                   f"@ {px:g} · SL {sl:g} за OB 15m + буфер (−{d_pct:.2f} %)"
                   f"{_oi_txt}"
                   f" · {'🔒 фіксація · ' if s.get('lock') else ''}вихід ≤ {s['hold_h']} год", now)

    # ---- показ ----
    def state(self) -> Dict:
        with self._lock:
            return {'ok': True, 'settings': dict(self._settings), 'stats': dict(self._stats),
                    'pending': sorted(self._pend.values(), key=lambda x: -float(x.get('at') or 0)),
                    'log': list(reversed(self._log[-30:])), 'server_now': time.time()}

    def run_forever(self):
        self._running = True
        while self._running:
            try:
                with self._lock:
                    self.tick()
            except Exception as e:
                print(f'[SBK] tick error: {e}')
            time.sleep(TICK_SEC)


_engine: Optional[SpringBreak] = None


def init_spring_break(db=None, start_loop: bool = True) -> SpringBreak:
    global _engine
    if _engine is None:
        _engine = SpringBreak(db=db)
        if start_loop:
            threading.Thread(target=_engine.run_forever, name='spring-break', daemon=True).start()
    return _engine


def get_spring_break() -> Optional[SpringBreak]:
    return _engine
