"""📥 29.12: файл історичних випадків пам'яті ШІ з прогону свічок бірж.

Вхід — каталог JSON-файлів прогону сценаріїв ШІ (по файлу на монету: список
точок входу з `feat`, `sh_res`, `sh_r`…). Вихід — storage/ai_memory_hist.json.gz
({'meta': …, 'cases': [...]}), який бот разово завантажує в пам'ять
(`AiEngine._mem_hist_kick`) з вагою `ai_memory.HIST_W`.

Запуск:  python3 -I tools/build_ai_memory_hist.py OUT.json.gz DIR
"""
import gzip
import importlib.util
import json
import os
import sys
import time


def _mem():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'detection', 'ai_memory.py')
    s = importlib.util.spec_from_file_location('ai_memory_tool', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def build(src_dir):
    m = _mem()
    cases, seen = [], set()
    for fn in sorted(os.listdir(src_dir)):
        if not fn.endswith('.json'):
            continue
        with open(os.path.join(src_dir, fn), encoding='utf-8') as f:
            rows = json.load(f)
        for r in rows if isinstance(rows, list) else []:
            c = m.hist_case(r)
            if c and c['key'] not in seen:
                seen.add(c['key'])
                cases.append(c)
    cases.sort(key=lambda c: c['t'])
    return cases


def main(out, src_dir):
    cases = build(src_dir)
    meta = {'built_at': int(time.time()), 'n': len(cases), 'src': 'hist',
            't0': cases[0]['t'] if cases else None, 't1': cases[-1]['t'] if cases else None}
    with gzip.open(out, 'wt', encoding='utf-8') as f:
        json.dump({'meta': meta, 'cases': cases}, f, ensure_ascii=False, separators=(',', ':'))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
