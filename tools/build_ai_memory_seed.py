"""🧠 Посівний файл супер мозку ШІ з уже зібраних даних бота (06.12).

Експорти бота (CSV: епізоди «Пружини», дослідження угод, аномалії обсягу) →
випадки пам'яті тими САМИМИ правилами, що й перенос на сервері
(`detection/ai_memory.backfill_cases` / `anom_case`) → storage/ai_memory_seed.json.gz.
При першому запуску рушій ШІ кладе їх у таблицю `sob_ai_memory` (дублі за ключем
не пишуться двічі).

Запуск:  python3 -I tools/build_ai_memory_seed.py OUT.json.gz FILE.csv [FILE.csv …]
Тип файлу визначається за колонками.
"""
import csv
import gzip
import importlib.util
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mem():
    spec = importlib.util.spec_from_file_location('ai_memory', os.path.join(_ROOT, 'detection', 'ai_memory.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rows(path):
    csv.field_size_limit(10 ** 9)
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        return float(v) if v not in (None, '') else None
    except ValueError:
        return None


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    out, files = argv[1], argv[2:]
    m = _mem()
    eps, res, anoms = {}, {}, {}
    for p in files:
        rows = _rows(p)
        if not rows:
            continue
        cols = set(rows[0].keys())
        if 'charge0' in cols:
            for r in rows:
                eps[(r.get('symbol'), r.get('started_at'))] = r
        elif 'opened_by' in cols:
            for r in rows:
                res[(r.get('symbol'), r.get('closed_at'))] = r
        elif 'kind' in cols and 'bar_t' in cols:
            for r in rows:
                anoms[(r.get('symbol'), r.get('tf'), r.get('bar_t'), r.get('kind'))] = r
    prices = {}
    for a in anoms.values():
        t, p = _num(a.get('ts')), _num(a.get('price'))
        if a.get('symbol') and t and p:
            prices.setdefault(a['symbol'], []).append((t, p))
    for v in prices.values():
        v.sort()
    ep_list = []
    for r in eps.values():
        d = dict(r)
        for k in ('started_at', 'ended_at', 'charge0', 'charge_max', 'prob0', 'move_pct',
                  'max_up_pct', 'max_dn_pct'):
            d[k] = _num(d.get(k))
        try:
            d['events'] = json.loads(d.get('events') or '[]')
        except ValueError:
            d['events'] = []
        ep_list.append(d)
    rs_list = []
    for r in res.values():
        d = dict(r)
        for k in ('closed_at', 'opened_at', 'pnl_pct', 'peak_pnl_pct', 'mae_pnl_pct'):
            d[k] = _num(d.get(k))
        for k in ('events', 'anomalies'):
            try:
                d[k] = json.loads(d.get(k) or 'null')
            except ValueError:
                d[k] = None
        d['summary'] = {k: _num(v) for k, v in r.items() if k.startswith('ifx_') or k.startswith('peak_')}
        rs_list.append(d)
    cases = m.backfill_cases(ep_list, prices, rs_list)
    for a in anoms.values():
        d = dict(a)
        for k in ('ts', 'bar_t', 'rv', 'buy_share', 'vol', 'med', 'price', 'bar_chg', 'pre_chg',
                  'o1', 'o4', 'o8', 'hi', 'lo'):
            d[k] = _num(d.get(k))
        c = m.anom_case(d)
        if c:
            cases.append(c)
    uniq = m.unique_cases(cases)          # без дублів: ключ + одна точка на годину
    with gzip.open(out, 'wt', encoding='utf-8') as f:
        json.dump({'v': 1, 'cases': uniq}, f, ensure_ascii=False, separators=(',', ':'), default=str)
    kinds = {}
    for c in uniq:
        kinds[c['kind']] = kinds.get(c['kind'], 0) + 1
    print(f'епізодів {len(ep_list)} · досліджень {len(rs_list)} · аномалій {len(anoms)} → '
          f'випадків {len(uniq)} {kinds} · {os.path.getsize(out) / 1048576:.2f} МБ (gzip)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
