"""✏️ Малюнки на графіку кабінету — ОКРЕМО для кожного користувача і кожної монети
його WATCHLIST (вимога 01.12).

Дослівно: «Зроби запоминання малювання об'єктів на графіку по монеті із Watchlist,
а коли монета видаляється то відповідно вся збережена інформація також
видаляється. Це має працювати для кожного користувача індивідуально.»

- Запис — ``user_draw_v1_<uid>`` у ``bot_settings`` = {SYM: [об'єкти]}. НЕ у
  ``prefs``: їх маршрут watchlist обрізає до 20 000 символів (обрізаний JSON
  зламав би ВСІ налаштування користувача), а олівець легко дає десятки КБ.
- Зберігаються ЛИШЕ монети, що є в WATCHLIST користувача; прибрали монету →
  ``prune`` видаляє її малюнки (і на сервері, і на сторінці).
- ЧИСТІ ``norm_items`` / ``prune``: дані з браузера — недовірені; лишаються лише
  відомі типи, скінченні числа, колір #rrggbb, обмежені розміри.
"""
from __future__ import annotations

import math
import re

TYPES = ('trend', 'hline', 'rect', 'fib', 'pencil', 'measure', 'text', 'arc',   # 02.12: + Дуга
         'path')                                                          # 13.12: + Траєкторія
POINT_TYPES = ('pencil', 'path')
_LINE_STYLES = ('solid', 'dashed', 'dotted')
_VIS_KEYS = ('all', 'seconds', 'minutes', 'hours', 'days', 'weeks', 'months')
MAX_FIB_LEVELS = 30
TEXT_MAX = 120             # ✍️ текст на графіку / підпис об'єкта (01.12)
MAX_PER_COIN = 60          # обʼєктів на монету
MAX_POINTS = 600           # точок олівця на обʼєкт (довший — проріджуємо)
MAX_COIN_BYTES = 120_000   # стеля JSON однієї монети
NUM_KEYS = ('t1', 'p1', 't2', 'p2', 'l1', 'l2', 't3', 'p3', 'l3')
_COLOR = re.compile(r'^#[0-9a-fA-F]{6}$')
_ID = re.compile(r'^[A-Za-z0-9_-]{1,40}$')
_SYM = re.compile(r'^(?:[A-Z0-9]{2,30}|[A-Z0-9]{3,8}\.FX)$')   # 💱 21.12: + Forex / метали / індекси (EURUSD.FX, NAS100.FX)


def db_key(uid) -> str:
    return f'user_draw_v1_{int(uid)}'


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _points(pts):
    out = []
    for q in pts if isinstance(pts, list) else []:
        if not isinstance(q, dict):
            continue
        p = _num(q.get('p'))
        if p is None:
            continue
        item = {'p': p}
        for k in ('l', 't'):
            v = _num(q.get(k))
            if v is not None:
                item[k] = v
        if 'l' not in item and 't' not in item:
            continue
        out.append(item)
    if len(out) > MAX_POINTS:      # рівномірне проріджування, кінці лишаються
        step = (len(out) - 1) / (MAX_POINTS - 1)
        out = [out[round(i * step)] for i in range(MAX_POINTS)]
    return out


def _txt(v) -> str:
    """ЧИСТА: рядок без керівних символів, обрізаний до TEXT_MAX."""
    if not isinstance(v, str):
        return ''
    v = ''.join(ch for ch in v if ch >= ' ' and ch != '\x7f')
    return v.strip()[:TEXT_MAX]


def _clamp(v, lo, hi):
    f = _num(v)
    return None if f is None else max(lo, min(hi, f))


def _vis(v):
    """ЧИСТА: видимість на таймфреймах — лише відомі ключі й булеві значення."""
    if not isinstance(v, dict):
        return None
    out = {k: v[k] for k in _VIS_KEYS if isinstance(v.get(k), bool)}
    return out or None


def _style(d, out):
    """13.12: налаштування стилю з діалогу інфосайту (товщина, стиль лінії,
    шрифт, заливка, видимість на TF) — лише білий список, обмежені значення."""
    for k, lo, hi in (('width', 1, 8), ('fontSize', 6, 48), ('fontWeight', 100, 900),
                      ('fillOpacity', 0, 1)):
        v = _clamp(d.get(k), lo, hi)
        if v is not None:
            out[k] = v
    for k in ('upColor', 'dnColor', 'fillColor'):
        c = d.get(k)
        if isinstance(c, str) and _COLOR.match(c):
            out[k] = c.lower()
    if d.get('lineStyle') in _LINE_STYLES:
        out['lineStyle'] = d['lineStyle']
    for k in ('extendLeft', 'extendRight', 'showPriceLabel', 'background'):
        if isinstance(d.get(k), bool):
            out[k] = d[k]
    vis = _vis(d.get('visibility'))
    if vis:
        out['visibility'] = vis


def _fib(f):
    """ЧИСТА: налаштування Фібоначчі (рівні, кольори, підписи, видимість)."""
    if not isinstance(f, dict):
        return None
    out = {}
    for k in ('extendLeft', 'extendRight', 'reverse', 'log', 'background', 'showLevels', 'showPrices'):
        if isinstance(f.get(k), bool):
            out[k] = f[k]
    if f.get('labels') in ('left', 'center', 'right'):
        out['labels'] = f['labels']
    for k, lo, hi in (('fontSize', 8, 24), ('lineWidth', 1, 4), ('transparency', 0, 100)):
        v = _clamp(f.get(k), lo, hi)
        if v is not None:
            out[k] = v
    tl = f.get('trendline')
    if isinstance(tl, dict):
        t = {}
        if isinstance(tl.get('visible'), bool):
            t['visible'] = tl['visible']
        if isinstance(tl.get('color'), str) and _COLOR.match(tl['color']):
            t['color'] = tl['color'].lower()
        w = _clamp(tl.get('width'), 1, 4)
        if w is not None:
            t['width'] = w
        if tl.get('style') in _LINE_STYLES:
            t['style'] = tl['style']
        out['trendline'] = t
    lv = []
    for l in (f.get('levels') if isinstance(f.get('levels'), list) else [])[:MAX_FIB_LEVELS]:
        if not isinstance(l, dict):
            continue
        val = _clamp(l.get('value'), -100, 100)
        if val is None:
            continue
        x = {'value': val, 'visible': l.get('visible') is not False}
        if isinstance(l.get('color'), str) and _COLOR.match(l['color']):
            x['color'] = l['color'].lower()
        lv.append(x)
    if lv:
        out['levels'] = lv
    vis = _vis(f.get('visibility'))
    if vis:
        out['visibility'] = vis
    return out or None


def norm_item(d, symbol):
    """ЧИСТА: один обʼєкт з браузера → безпечний запис або None."""
    if not isinstance(d, dict) or d.get('type') not in TYPES:
        return None
    did = str(d.get('id') or '')
    if not _ID.match(did):
        return None
    out = {'id': did, 'type': d['type'], 'symbol': symbol}
    c = d.get('color')
    if isinstance(c, str) and _COLOR.match(c):
        out['color'] = c.lower()
    lab = _txt(d.get('label'))
    if lab and d['type'] != 'text':
        out['label'] = lab
    if d['type'] == 'text':
        t = _txt(d.get('text'))
        if not t:
            return None
        out['text'] = t
    _style(d, out)
    if d['type'] == 'fib':
        fb = _fib(d.get('fib'))
        if fb:
            out['fib'] = fb
    if d['type'] in POINT_TYPES:
        pts = _points(d.get('points'))
        if len(pts) < 2:
            return None
        out['points'] = pts
        return out
    for k in NUM_KEYS:
        v = _num(d.get(k))
        if v is not None:
            out[k] = v
    if out.get('p1') is None or out.get('t1') is None:
        return None
    if d['type'] == 'text':
        out.setdefault('t2', out['t1'])
        out.setdefault('p2', out['p1'])
        return out
    if d['type'] != 'hline' and (out.get('p2') is None or out.get('t2') is None):
        return None
    if d['type'] == 'arc' and (out.get('p3') is None or out.get('t3') is None):
        out['t3'], out['p3'] = (out['t1'] + out['t2']) / 2.0, (out['p1'] + out['p2']) / 2.0   # без вигину
    return out


def norm_items(items, symbol):
    """ЧИСТА: список обʼєктів однієї монети (дублі id відкидаються, стеля розміру)."""
    import json
    out, seen = [], set()
    for d in items if isinstance(items, list) else []:
        it = norm_item(d, symbol)
        if it is None or it['id'] in seen:
            continue
        seen.add(it['id'])
        out.append(it)
    out = out[-MAX_PER_COIN:]
    while out and len(json.dumps(out)) > MAX_COIN_BYTES:
        out.pop(0)                 # найстаріші йдуть першими
    return out


def norm_symbol(s) -> str:
    s = str(s or '').upper().strip()
    return s if _SYM.match(s) else ''


def prune(store, wl):
    """ЧИСТА: лише монети WATCHLIST і лише непорожні списки."""
    keep = {str(x).upper() for x in (wl or [])}
    return {s: v for s, v in (store or {}).items()
            if s in keep and isinstance(v, list) and v}


def _db():
    from storage.db_operations import get_db
    return get_db()


def load(uid) -> dict:
    try:
        d = _db().get_setting(db_key(uid), {})
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}


def save(uid, store) -> bool:
    try:
        _db().set_setting(db_key(uid), store or {})
        return True
    except Exception:
        return False


def set_coin(uid, symbol, items, wl):
    """Записати малюнки монети. Монети немає у WATCHLIST → відмова."""
    s = norm_symbol(symbol)
    if not s:
        return False, 'некоректна монета', {}
    if s not in {str(x).upper() for x in (wl or [])}:
        return False, 'монети немає у вашому WATCHLIST — малюнок не збережено', {}
    store = prune(load(uid), wl)
    clean = norm_items(items, s)
    if clean:
        store[s] = clean
    else:
        store.pop(s, None)
    if not save(uid, store):
        return False, 'не вдалося записати в БД', store
    return True, '', store


def sync_watchlist(uid, wl) -> None:
    """Після зміни WATCHLIST: малюнки прибраних монет видаляються."""
    cur = load(uid)
    pr = prune(cur, wl)
    if pr != cur:
        save(uid, pr)


def purge(uid) -> None:
    """Видалення користувача → його малюнки теж."""
    save(uid, {})
