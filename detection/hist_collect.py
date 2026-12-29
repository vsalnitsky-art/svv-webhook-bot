"""📥 Історичний збір даних Binance / Bybit для навчання ШІ (29.12).

Вимога користувача: «Завантажимо за допомогою бота максимум, що можна зібрати
(без шкоди) із бірж Binance і Bybit, вивантажимо, а ти проженеш всі можливі
сценарії і ситуації… і потім завантажимо в ШІ всю цю інформацію».

Що збираємо (публічні дані, без ключів):
- свічки 5m / 15m / 1h — Binance (там є обсяг покупців-тейкерів `tb`),
  монети, яких немає на Binance, — Bybit; 4h аналіз будує з 1h;
- історія фандінгу, відкритий інтерес 1h, Long/Short 1h — Bybit (біржа бота).

⚠️ БЕЗ ШКОДИ ДЛЯ ТОРГІВЛІ (та сама IP-адреса, що й бот):
- кожна біржа — свій потік і свій обмежувач частоти (Binance ≤ `BINANCE_RPS`,
  Bybit ≤ `BYBIT_RPS` запитів на секунду — ≈ 25 % ліміту біржі);
- Binance: заголовок `X-MBX-USED-WEIGHT-1M` > `BINANCE_WEIGHT_SOFT` → пауза до
  кінця хвилини (вагу рахує вся IP, тож враховано й запити самого бота);
- 418 / 429 / 403 / 451 / Bybit retCode 10006 → біржа на паузі `PAUSE_SEC`,
  після `MAX_PAUSES` пауз — біржа зупиняється з причиною;
- НЕ через `scan_queue`: збір триває години, а черга — для коротких сканів.
- Продовжується з місця зупинки: готові файли не перезавантажуються.

Дані лежать на ДИСКУ (`HIST_DIR`, деф. `<проєкт>/data/hist`), не в БД:
`<ex>/<kind>/<SYM>_<tf>.csv.gz`. Вивантаження — ZIP частинами ≤ `PART_MB`
+ `manifest.json`.

Рушій НІЧОГО не відкриває і не торгує (тест-замок) — лише збирає.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import shutil
import threading
import time
import zipfile
from typing import Callable, Dict, List, Optional

VERSION = 1
TF_SEC = {'5m': 300, '15m': 900, '1h': 3600, '4h': 14400}
DEFAULT_DAYS = {'1h': 365, '15m': 180, '5m': 90}
DAYS_MAX = 730
DEFAULT_COINS = 150
COINS_MAX = 300
BINANCE_RPS = 2.0
BYBIT_RPS = 4.0
BINANCE_WEIGHT_SOFT = 1200        # із 2400 / хв — половина
PAUSE_SEC = 600
MAX_PAUSES = 4
PART_MB = 90
MIN_FREE_GB = 2.0
COIN_PAUSE_SEC = 1.0             # пауза після кожного завдання — рівний, непомітний потік
PAGE = 1000
STATE_FILE = 'state.json'
BLOCK_CODES = (403, 418, 429, 451)
BN = 'https://fapi.binance.com'
BY = 'https://api.bybit.com'
UA = {'User-Agent': 'Mozilla/5.0'}

KL_COLS_BN = ['t', 'o', 'h', 'l', 'c', 'v', 'q', 'n', 'tb']
KL_COLS_BY = ['t', 'o', 'h', 'l', 'c', 'v', 'q']


def _project_dir() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def hist_dir() -> str:
    return os.environ.get('HIST_DIR') or os.path.join(_project_dir(), 'data', 'hist')


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


class Blocked(Exception):
    """Біржа відмовила як «забагато / заборонено» — пауза біржі."""


# ───────────────────────────── чисті функції ─────────────────────────────
def norm_days(d) -> Dict[str, int]:
    out = dict(DEFAULT_DAYS)
    for tf in DEFAULT_DAYS:
        try:
            v = int((d or {}).get(tf, out[tf]))
        except (TypeError, ValueError, AttributeError):
            v = out[tf]
        out[tf] = max(0, min(DAYS_MAX, v))
    return out


def norm_coins(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = DEFAULT_COINS
    return max(1, min(COINS_MAX, n))


def pick_coins(watchlist, scan, mcap_bases, binance: set, bybit: set,
               cap: int = DEFAULT_COINS, exclude=()) -> List[str]:
    """ЧИСТА: монети для збору за пріоритетом WATCHLIST → скан → топ капіталізації.

    Монета береться, якщо вона є хоча б на одній біржі. Для бази з капіталізації
    пробуємо `BASE`USDT і помножені контракти (`1000PEPE`). Стейбли / обгортки
    (`exclude`, бази) — геть.
    """
    allx = set(binance or ()) | set(bybit or ())
    excl = {str(x).upper() for x in (exclude or ())}
    out, seen = [], set()

    def add(S):
        S = str(S or '').upper().strip()
        if not S or S in seen or S not in allx:
            return
        base = S[:-4] if S.endswith('USDT') else S
        if base in excl:
            return
        seen.add(S)
        out.append(S)

    for S in list(watchlist or []) + list(scan or []):
        if len(out) >= cap:
            break
        add(S)
    for b in (mcap_bases or []):
        if len(out) >= cap:
            break
        b = str(b or '').upper()
        for v in (b, '1000' + b, '1000000' + b, '1M' + b):
            if v + 'USDT' in allx:
                add(v + 'USDT')
                break
    return out[:cap]


def plan_jobs(coins: List[str], binance: set, bybit: set,
              days: Dict[str, int]) -> List[Dict]:
    """ЧИСТА: перелік завдань {ex, kind, sym, tf, days}.

    Свічки — з Binance, коли монета там є (обсяг тейкерів), інакше Bybit.
    Фандінг / OI / Long-Short — Bybit (лише якщо монета на Bybit), глибина = 1h.
    """
    jobs = []
    d1h = int((days or {}).get('1h', 0) or 0)
    for S in coins:
        ex = 'binance' if S in (binance or ()) else 'bybit'
        for tf in ('1h', '15m', '5m'):
            n = int((days or {}).get(tf, 0) or 0)
            if n > 0:
                jobs.append({'ex': ex, 'kind': 'kl', 'sym': S, 'tf': tf, 'days': n})
        if S in (bybit or ()) and d1h > 0:
            for kind in ('fund', 'oi', 'ls'):
                jobs.append({'ex': 'bybit', 'kind': kind, 'sym': S,
                             'tf': '1h', 'days': d1h})
    return jobs


def job_path(base: str, j: Dict) -> str:
    return os.path.join(base, j['ex'], j['kind'], f"{j['sym']}_{j['tf']}.csv.gz")


def closed_only(rows: List[Dict], tf: str, now: float) -> List[Dict]:
    """ЧИСТА: лише ЗАКРИТІ свічки (t + TF ≤ now), без дублів, за часом."""
    sec = TF_SEC.get(tf, 0) * 1000
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r['t']):
        if r['t'] in seen or (sec and r['t'] + sec > now * 1000):
            continue
        seen.add(r['t'])
        out.append(r)
    return out


def est_requests(jobs: List[Dict]) -> Dict[str, int]:
    """ЧИСТА: оцінка кількості запитів на біржу (для показу часу)."""
    out = {'binance': 0, 'bybit': 0}
    for j in jobs:
        if j['kind'] == 'kl':
            bars = j['days'] * 86400 // TF_SEC[j['tf']]
            n = bars // PAGE + 1
        elif j['kind'] == 'fund':
            n = j['days'] * 3 // 200 + 1
        elif j['kind'] == 'oi':
            n = j['days'] * 24 // 200 + 1
        else:
            n = j['days'] * 24 // 500 + 1
        out[j['ex']] = out.get(j['ex'], 0) + n
    return out


# ───────────────────────────── мережа ─────────────────────────────
class _Limiter:
    def __init__(self, rps: float):
        self.gap = 1.0 / max(0.1, rps)
        self.rps = rps
        self.at = 0.0
        self.n = 0              # 👁 скільки запитів зроблено (прогрес)
        self.ok_at = 0.0        # час останньої успішної відповіді

    def wait(self):
        d = self.at + self.gap - time.time()
        if d > 0:
            time.sleep(d)
        self.at = time.time()
        self.n += 1


def _get(sess, ex: str, url: str, params: Dict, lim: _Limiter):
    lim.wait()
    r = sess.get(url, params=params, timeout=15, headers=UA)
    if r.status_code in BLOCK_CODES:
        raise Blocked(f'HTTP {r.status_code}')
    if ex == 'binance':
        try:
            w = int(r.headers.get('X-MBX-USED-WEIGHT-1M') or 0)
        except ValueError:
            w = 0
        if w > BINANCE_WEIGHT_SOFT:
            time.sleep(max(1.0, 61 - time.time() % 60))
    r.raise_for_status()
    js = r.json()
    lim.ok_at = time.time()
    if ex == 'bybit':
        rc = (js or {}).get('retCode', 0)
        if rc == 10006:
            raise Blocked('retCode 10006')
        if rc not in (0, None):
            raise RuntimeError(f"retCode {rc}: {(js or {}).get('retMsg')}")
    return js


def fetch_klines_binance(sess, sym, tf, start_ms, end_ms, lim) -> List[Dict]:
    out, t = [], start_ms
    while t < end_ms:
        js = _get(sess, 'binance', BN + '/fapi/v1/klines',
                  {'symbol': sym, 'interval': tf, 'startTime': t,
                   'endTime': end_ms, 'limit': PAGE}, lim) or []
        if not js:
            break
        for x in js:
            out.append({'t': int(x[0]), 'o': _f(x[1]), 'h': _f(x[2]), 'l': _f(x[3]),
                        'c': _f(x[4]), 'v': _f(x[5]), 'q': _f(x[7]),
                        'n': int(_f(x[8])), 'tb': _f(x[9])})
        nt = int(js[-1][0]) + TF_SEC[tf] * 1000
        if nt <= t or len(js) < PAGE:
            break
        t = nt
    return out


_BY_IV = {'5m': '5', '15m': '15', '1h': '60', '4h': '240'}


def fetch_klines_bybit(sess, sym, tf, start_ms, end_ms, lim) -> List[Dict]:
    out, e = [], end_ms
    while e > start_ms:
        js = _get(sess, 'bybit', BY + '/v5/market/kline',
                  {'category': 'linear', 'symbol': sym, 'interval': _BY_IV[tf],
                   'start': start_ms, 'end': e, 'limit': PAGE}, lim)
        lst = ((js or {}).get('result') or {}).get('list') or []
        if not lst:
            break
        for x in lst:
            out.append({'t': int(_f(x[0])), 'o': _f(x[1]), 'h': _f(x[2]),
                        'l': _f(x[3]), 'c': _f(x[4]), 'v': _f(x[5]),
                        'q': _f(x[6]) if len(x) > 6 else 0.0})
        oldest = min(int(_f(x[0])) for x in lst)
        if oldest >= e or len(lst) < PAGE:
            break
        e = oldest - 1
    return out


def fetch_funding_bybit(sess, sym, start_ms, end_ms, lim) -> List[Dict]:
    out, e = [], end_ms
    while e > start_ms:
        js = _get(sess, 'bybit', BY + '/v5/market/funding/history',
                  {'category': 'linear', 'symbol': sym, 'startTime': start_ms,
                   'endTime': e, 'limit': 200}, lim)
        lst = ((js or {}).get('result') or {}).get('list') or []
        if not lst:
            break
        for x in lst:
            out.append({'t': int(_f(x.get('fundingRateTimestamp'))),
                        'rate': _f(x.get('fundingRate'))})
        oldest = min(int(_f(x.get('fundingRateTimestamp'))) for x in lst)
        if oldest >= e or len(lst) < 200:
            break
        e = oldest - 1
    return out


def _cursor_series(sess, url, params, key_t, key_v, lim, start_ms, limit):
    out, cur = [], None
    for _ in range(400):
        p = dict(params, limit=limit)
        if cur:
            p['cursor'] = cur
        js = _get(sess, 'bybit', url, p, lim)
        res = (js or {}).get('result') or {}
        lst = res.get('list') or []
        for x in lst:
            out.append({'t': int(_f(x.get(key_t))),
                        **{k: _f(x.get(src)) for k, src in key_v.items()}})
        cur = res.get('nextPageCursor')
        if not lst or not cur or min(int(_f(x.get(key_t))) for x in lst) <= start_ms:
            break
    return [r for r in out if r['t'] >= start_ms]


def fetch_oi_bybit(sess, sym, start_ms, end_ms, lim) -> List[Dict]:
    return _cursor_series(sess, BY + '/v5/market/open-interest',
                          {'category': 'linear', 'symbol': sym, 'intervalTime': '1h',
                           'startTime': start_ms, 'endTime': end_ms},
                          'timestamp', {'oi': 'openInterest'}, lim, start_ms, 200)


def fetch_ls_bybit(sess, sym, start_ms, end_ms, lim) -> List[Dict]:
    return _cursor_series(sess, BY + '/v5/market/account-ratio',
                          {'category': 'linear', 'symbol': sym, 'period': '1h',
                           'startTime': start_ms, 'endTime': end_ms},
                          'timestamp', {'buy': 'buyRatio', 'sell': 'sellRatio'},
                          lim, start_ms, 500)


def list_binance(sess, lim) -> set:
    js = _get(sess, 'binance', BN + '/fapi/v1/exchangeInfo', {}, lim) or {}
    return {s['symbol'] for s in js.get('symbols') or []
            if s.get('contractType') == 'PERPETUAL' and s.get('quoteAsset') == 'USDT'
            and s.get('status') == 'TRADING'}


def list_bybit(sess, lim) -> set:
    out, cur = set(), None
    for _ in range(20):
        p = {'category': 'linear', 'limit': 1000}
        if cur:
            p['cursor'] = cur
        res = (_get(sess, 'bybit', BY + '/v5/market/instruments-info', p, lim) or {}
               ).get('result') or {}
        for s in res.get('list') or []:
            if (s.get('quoteCoin') == 'USDT' and s.get('status') == 'Trading'
                    and s.get('contractType') == 'LinearPerpetual'):
                out.add(s['symbol'])
        cur = res.get('nextPageCursor')
        if not cur:
            break
    return out


def write_rows(path: str, rows: List[Dict], cols: List[str]):
    """Атомарний запис gzip-CSV (тимчасовий файл → rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    with gzip.open(tmp, 'wt', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, '') for c in cols])
    os.replace(tmp, path)


# ───────────────────────────── рушій ─────────────────────────────
class HistCollector:
    def __init__(self, base: Optional[str] = None, sources: Optional[Callable] = None,
                 session_factory: Optional[Callable] = None,
                 rps: Optional[Dict[str, float]] = None, pause: float = COIN_PAUSE_SEC):
        self.base = base or hist_dir()
        self._sources = sources or _default_sources
        self._sess = session_factory or _default_session
        self.rps = rps or {'binance': BINANCE_RPS, 'bybit': BYBIT_RPS}
        self.pause = pause
        self._lock = threading.Lock()
        self._threads: List[threading.Thread] = []
        self._stop = threading.Event()
        self._lims: Dict[str, _Limiter] = {}
        self._pack_t: Optional[threading.Thread] = None
        self.st = self._load()

    # стан ------------------------------------------------------------
    def _load(self) -> Dict:
        try:
            with open(os.path.join(self.base, STATE_FILE), encoding='utf-8') as fh:
                st = json.load(fh)
            if isinstance(st, dict):
                st['running'] = bool(st.get('running'))
                return st
        except Exception:
            pass
        return {'running': False, 'jobs': [], 'ex': {}, 'parts': []}

    def _save(self):
        try:
            os.makedirs(self.base, exist_ok=True)
            p = os.path.join(self.base, STATE_FILE)
            with open(p + '.tmp', 'w', encoding='utf-8') as fh:
                json.dump(self.st, fh, ensure_ascii=False)
            os.replace(p + '.tmp', p)
        except Exception as e:
            print(f'[HIST] state save: {e}')

    def state(self) -> Dict:
        with self._lock:
            st = json.loads(json.dumps(self.st))
        jobs = st.pop('jobs', [])
        cnt: Dict[str, Dict[str, int]] = {}
        for j in jobs:
            c = cnt.setdefault(j['ex'], {'total': 0, 'done': 0, 'err': 0, 'rows': 0})
            c['total'] += 1
            if j.get('status') == 'done':
                c['done'] += 1
                c['rows'] += int(j.get('rows') or 0)
            elif j.get('status') == 'err':
                c['err'] += 1
        st['counts'] = cnt
        st['total'] = len(jobs)
        st['done'] = sum(1 for j in jobs if j.get('status') == 'done')
        st['errors'] = [{'sym': j['sym'], 'kind': j['kind'], 'tf': j['tf'],
                         'why': j.get('why')} for j in jobs if j.get('status') == 'err'][-20:]
        now = time.time()
        live = {}
        for ex, lim in self._lims.items():
            left = est_requests([j for j in jobs if j['ex'] == ex
                                 and j.get('status') in ('wait', 'run')]).get(ex, 0)
            es = st.get('ex', {}).get(ex, {})
            run = max(1.0, now - float(es.get('t0') or now))
            rate = lim.n / run
            live[ex] = {'req': lim.n, 'ok_ago': round(now - lim.ok_at, 1) if lim.ok_at else None,
                        'rate': round(rate, 2), 'left_req': left,
                        'eta_sec': int(left / max(0.05, min(rate or lim.rps, lim.rps)))}
        st['live'] = live
        st['now'] = now
        st['alive'] = any(t.is_alive() for t in self._threads)
        st['packing'] = bool(self._pack_t and self._pack_t.is_alive())
        st['bytes'] = _dir_bytes(self.base)
        st['dir'] = self.base
        return st

    # керування -------------------------------------------------------
    def start(self, coins: int = DEFAULT_COINS, days=None) -> Dict:
        with self._lock:
            if any(t.is_alive() for t in self._threads):
                return {'ok': False, 'reason': 'збір уже йде'}
        try:
            free = shutil.disk_usage(os.path.dirname(self.base) if os.path.exists(
                os.path.dirname(self.base)) else '/').free / 1e9
        except Exception:
            free = 99.0
        if free < MIN_FREE_GB:
            return {'ok': False, 'reason': f'на диску вільно {free:.1f} ГБ < {MIN_FREE_GB} ГБ'}
        try:
            src = self._sources(self._sess())
        except Exception as e:
            return {'ok': False, 'reason': f'список монет не отримано: {e}'}
        days = norm_days(days)
        coins_l = pick_coins(src.get('watchlist'), src.get('scan'), src.get('mcap'),
                             src.get('binance') or set(), src.get('bybit') or set(),
                             norm_coins(coins), src.get('exclude') or ())
        if not coins_l:
            return {'ok': False, 'reason': 'немає монет для збору'}
        jobs = plan_jobs(coins_l, src.get('binance') or set(), src.get('bybit') or set(), days)
        old = {(j['ex'], j['kind'], j['sym'], j['tf'], j['days']): j
               for j in self.st.get('jobs') or [] if j.get('status') == 'done'}
        for j in jobs:
            k = (j['ex'], j['kind'], j['sym'], j['tf'], j['days'])
            if k in old and os.path.exists(job_path(self.base, j)):
                j.update(status='done', rows=old[k].get('rows'), at=old[k].get('at'))
            else:
                j['status'] = 'wait'
        with self._lock:
            self.st = {'running': True, 'jobs': jobs, 'coins': coins_l, 'days': days,
                       'started_at': time.time(), 'ex': {}, 'parts': self.st.get('parts') or [],
                       'est': est_requests([j for j in jobs if j['status'] != 'done']),
                       'version': VERSION}
            self._save()
        self._spawn()
        return {'ok': True, 'coins': len(coins_l), 'jobs': len(jobs), 'est': self.st['est']}

    def resume(self):
        """На старті бота: незавершений збір продовжується сам."""
        if self.st.get('running') and not any(t.is_alive() for t in self._threads):
            self._spawn()

    def stop(self) -> Dict:
        self._stop.set()
        with self._lock:
            self.st['running'] = False
            self._save()
        return {'ok': True}

    def _spawn(self):
        self._stop.clear()
        self._threads = []
        for ex in ('binance', 'bybit'):
            t = threading.Thread(target=self._run_ex, args=(ex,), daemon=True,
                                 name=f'hist-{ex}')
            t.start()
            self._threads.append(t)

    # робота однієї біржі ----------------------------------------------
    def _exst(self, ex) -> Dict:
        return self.st.setdefault('ex', {}).setdefault(ex, {'pauses': 0})

    def _run_ex(self, ex: str):
        sess = self._sess()
        lim = _Limiter(self.rps.get(ex, 1.0))
        self._lims[ex] = lim
        with self._lock:
            self._exst(ex)['t0'] = time.time()
        while not self._stop.is_set():
            with self._lock:
                es = self._exst(ex)
                if es.get('stopped'):
                    break
                if es.get('pause_until', 0) > time.time():
                    j = None
                else:
                    j = next((x for x in self.st.get('jobs') or []
                              if x['ex'] == ex and x.get('status') == 'wait'), None)
                    if j is None:
                        es['finished'] = time.time()
                        break
                    j['status'] = 'run'
                    es['cur'] = f"{j['sym']} {j['kind']} {j['tf']}"
                    es['cur_at'] = time.time()
            if j is None:
                self._stop.wait(5)
                continue
            try:
                n = self._do(sess, lim, j)
                with self._lock:
                    j.update(status='done', rows=n, at=time.time())
                    self._exst(ex)['last_ok'] = time.time()
            except Blocked as e:
                with self._lock:
                    j['status'] = 'wait'
                    es = self._exst(ex)
                    es['pauses'] = es.get('pauses', 0) + 1
                    es['pause_until'] = time.time() + PAUSE_SEC
                    es['why'] = f'біржа відмовила ({e}) — пауза {PAUSE_SEC // 60} хв'
                    if es['pauses'] >= MAX_PAUSES:
                        es['stopped'] = True
                        es['why'] = f'зупинено: {MAX_PAUSES} відмови біржі ({e})'
            except Exception as e:
                with self._lock:
                    j.update(status='err', why=str(e)[:160])
            with self._lock:
                self._save()
            if self.pause:
                self._stop.wait(self.pause)
        with self._lock:
            self._exst(ex).pop('cur', None)
            if all(t is threading.current_thread() or not t.is_alive() for t in self._threads):
                if not any(x.get('status') in ('wait', 'run') for x in self.st.get('jobs') or []):
                    self.st['running'] = False
                    self.st['finished_at'] = time.time()
            self._save()

    def _do(self, sess, lim, j) -> int:
        now = time.time()
        end = int(now * 1000)
        start = end - int(j['days']) * 86400 * 1000
        S, tf, kind = j['sym'], j['tf'], j['kind']
        if kind == 'kl':
            if j['ex'] == 'binance':
                rows, cols = fetch_klines_binance(sess, S, tf, start, end, lim), KL_COLS_BN
            else:
                rows, cols = fetch_klines_bybit(sess, S, tf, start, end, lim), KL_COLS_BY
            rows = closed_only(rows, tf, now)
        elif kind == 'fund':
            rows, cols = fetch_funding_bybit(sess, S, start, end, lim), ['t', 'rate']
        elif kind == 'oi':
            rows, cols = fetch_oi_bybit(sess, S, start, end, lim), ['t', 'oi']
        else:
            rows, cols = fetch_ls_bybit(sess, S, start, end, lim), ['t', 'buy', 'sell']
        if kind != 'kl':
            rows = sorted({r['t']: r for r in rows}.values(), key=lambda r: r['t'])
        write_rows(job_path(self.base, j), rows, cols)
        return len(rows)

    # вивантаження ------------------------------------------------------
    def pack(self, part_mb: int = PART_MB) -> Dict:
        """ZIP частинами ≤ part_mb + manifest.json у першій частині."""
        with self._lock:
            jobs = [dict(j) for j in self.st.get('jobs') or [] if j.get('status') == 'done']
            meta = {k: self.st.get(k) for k in ('coins', 'days', 'started_at',
                                                'finished_at', 'version')}
        files = [(job_path(self.base, j), j) for j in jobs]
        files = [(p, j) for p, j in files if os.path.exists(p)]
        if not files:
            return {'ok': False, 'reason': 'немає зібраних даних'}
        with self._lock:
            self.st['pack'] = {'phase': 'run', 'done': 0, 'total': len(files),
                               't0': time.time(), 'cur': ''}
        out_dir = os.path.join(self.base, 'export')
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)
        cap = max(5, int(part_mb)) * 1024 * 1024
        parts, cur, size, n = [], None, 0, 0
        manifest = dict(meta, created_at=time.time(), files=[
            {'path': os.path.relpath(p, self.base), 'ex': j['ex'], 'kind': j['kind'],
             'sym': j['sym'], 'tf': j['tf'], 'rows': j.get('rows')} for p, j in files])
        for p, j in files:
            sz = os.path.getsize(p)
            if cur is None or size + sz > cap:
                if cur is not None:
                    cur.close()
                n += 1
                name = os.path.join(out_dir, f'hist_part_{n:02d}.zip')
                cur = zipfile.ZipFile(name, 'w', zipfile.ZIP_STORED)
                parts.append(name)
                size = 0
                if n == 1:
                    cur.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
            cur.write(p, os.path.relpath(p, self.base))
            size += sz
            with self._lock:
                pk = self.st.get('pack') or {}
                pk['done'] = pk.get('done', 0) + 1
                pk['cur'] = f"{j['sym']} {j['kind']} {j['tf']}"
                pk['part'] = n
        if cur is not None:
            cur.close()
        info = [{'n': i + 1, 'name': os.path.basename(p), 'mb': round(os.path.getsize(p) / 1e6, 1)}
                for i, p in enumerate(parts)]
        with self._lock:
            self.st['parts'] = info
            self.st['packed_at'] = time.time()
            self.st['pack'] = {'phase': 'done', 'done': len(files), 'total': len(files),
                               'parts': len(info)}
            self._save()
        return {'ok': True, 'parts': info, 'files': len(files)}

    def pack_start(self, part_mb: int = PART_MB) -> Dict:
        """Пакування у фоні (кнопка не чекає хвилинами), прогрес — у state()['pack']."""
        if self._pack_t and self._pack_t.is_alive():
            return {'ok': False, 'reason': 'пакування вже йде'}

        def run():
            try:
                r = self.pack(part_mb)
                if not r.get('ok'):
                    with self._lock:
                        self.st['pack'] = {'phase': 'error', 'why': r.get('reason')}
            except Exception as e:
                with self._lock:
                    self.st['pack'] = {'phase': 'error', 'why': str(e)[:160]}
        self._pack_t = threading.Thread(target=run, daemon=True, name='hist-pack')
        self._pack_t.start()
        return {'ok': True}

    def clear(self) -> Dict:
        """🗑 Видалити ВСІ зібрані дані і ZIP (після завершення аналізу)."""
        if any(t.is_alive() for t in self._threads) or (self._pack_t and self._pack_t.is_alive()):
            return {'ok': False, 'reason': 'спершу зупиніть збір / дочекайтесь пакування'}
        freed = _dir_bytes(self.base) + _dir_bytes(os.path.join(self.base, 'export'), True)
        shutil.rmtree(self.base, ignore_errors=True)
        with self._lock:
            self.st = {'running': False, 'jobs': [], 'ex': {}, 'parts': []}
            self._lims = {}
        return {'ok': True, 'freed_mb': round(freed / 1e6, 1)}

    def part_path(self, n: int) -> Optional[str]:
        p = os.path.join(self.base, 'export', f'hist_part_{int(n):02d}.zip')
        return p if os.path.exists(p) else None


def _dir_bytes(base: str, with_export: bool = False) -> int:
    tot = 0
    for root, _d, files in os.walk(base):
        if not with_export and os.sep + 'export' in root:
            continue
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def _default_session():
    import requests
    return requests.Session()


def _default_sources(sess) -> Dict:
    """Монети: WATCHLIST + рядки 🔭 скану + топ-250 капіталізації; списки бірж."""
    import sys
    out = {'watchlist': [], 'scan': [], 'mcap': [], 'exclude': ()}
    lim_bn, lim_by = _Limiter(BINANCE_RPS), _Limiter(BYBIT_RPS)
    try:
        out['binance'] = list_binance(sess, lim_bn)
    except Exception as e:
        print(f'[HIST] binance list: {e}')
        out['binance'] = set()
    try:
        out['bybit'] = list_bybit(sess, lim_by)
    except Exception as e:
        print(f'[HIST] bybit list: {e}')
        out['bybit'] = set()
    m = sys.modules.get('detection.smc_scanner')
    try:
        sc = m.get_smc_scanner() if m is not None else None
        out['watchlist'] = list(sc.get_watchlist() or []) if sc is not None else []
    except Exception:
        pass
    m = sys.modules.get('detection.spring_scan')
    try:
        eng = m.get_spring_scan() if m is not None else None
        out['scan'] = [r.get('symbol') for r in (eng.rows() if eng is not None else []) or []]
    except Exception:
        pass
    try:
        from detection import tickr_core
        mc = tickr_core.top_mcap_map(250) or {}
        out['mcap'] = [b for b, _v in sorted(mc.items(), key=lambda kv: kv[1].get('rank', 9999))]
        out['exclude'] = tuple(getattr(tickr_core, 'WL_LIKE_EXCLUDE', ()) or ())
    except Exception:
        pass
    return out


_engine: Optional[HistCollector] = None


def get_hist_collector() -> HistCollector:
    global _engine
    if _engine is None:
        _engine = HistCollector()
    return _engine


def init_hist_collector() -> HistCollector:
    eng = get_hist_collector()
    eng.resume()
    return eng
