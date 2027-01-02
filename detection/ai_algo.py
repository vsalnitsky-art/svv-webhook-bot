"""🧠 Версії алгоритму ШІ (02.01.2027).

«Алгоритм 1.0» — ЗАМОРОЖЕНА копія модулів ШІ в detection/ai_v1/ (стан на
02.01.2027). Поки обрано «1.0», на старті процесу ці файли встановлюються
під ЗВИЧАЙНИМИ іменами (`detection.ai_signals` тощо), тож увесь бот —
рушій ШІ, Trade Manager, маршрути — працює рівно на них, а нові правки
основних файлів на нього не впливають. «new» — основні файли detection/.

⚠️ Вибір діє ПІСЛЯ ПЕРЕЗАПУСКУ бота: модулі ставляться один раз, до першого
імпорту ШІ (create_app). Гаряча заміна рушія з його станом — ризик.
⚠️ Частина логіки ШІ живе поза цими файлами (trade_manager: вихід ШІ,
фіксація, стоп). Нова правка такої логіки мусить перевіряти `is_v1()`.
⚠️ Модуль без пакетних імпортів (detection/__init__ тягне pybit).
"""
import importlib.util
import os
import sys

ALGOS = ('1.0', 'new')
DEFAULT = '1.0'
DB_KEY = 'ai_algo_v1'
FROZEN_DIR = {'1.0': 'ai_v1'}
LABELS = {'1.0': 'Алгоритм 1.0', 'new': 'Новий (у розробці)'}
# порядок: спершу ті, кого інші беруть на імпорті (professional_learning → professional_ai)
MODULES = ('anomaly_scenarios', 'professional_ai', 'professional_learning', 'ai_trail',
           'ai_brain', 'ai_memory', 'ai_selflearn', 'ai_signals')

_HERE = os.path.dirname(os.path.abspath(__file__))
_active = None          # що реально встановлено в цьому процесі
_chosen = None          # що обрано в налаштуваннях на момент старту


def algo_norm(v):
    v = str(v or '').strip()
    return v if v in ALGOS else DEFAULT


def read(db) -> str:
    try:
        raw = db.get_setting(DB_KEY, None) if db is not None else None
    except Exception:
        raw = None
    if isinstance(raw, dict):
        raw = raw.get('algo')
    return algo_norm(raw)


def save(db, algo) -> str:
    a = algo_norm(algo)
    db.set_setting(DB_KEY, {'algo': a})
    return a


def frozen_path(algo, name):
    d = FROZEN_DIR.get(algo)
    return os.path.join(_HERE, d, f'{name}.py') if d else None


def install(algo, modules=None):
    """Ставить заморожені модули версії `algo` під іменами detection.<name>.
    Модуль, уже імпортований раніше, НЕ підміняється (його код уже працює) —
    тоді повертаємо 'new' і причину. Returns (active, note)."""
    global _active, _chosen
    a = algo_norm(algo)
    _chosen = a
    mods = modules if modules is not None else sys.modules
    if a not in FROZEN_DIR:
        _active = 'new'
        return _active, ''
    busy = [n for n in MODULES if f'detection.{n}' in mods]
    if busy:
        _active = 'new'
        return _active, 'уже імпортовано: ' + ', '.join(busy)
    pkg = mods.get('detection')
    for n in MODULES:
        p = frozen_path(a, n)
        if not os.path.exists(p):
            continue
        full = f'detection.{n}'
        sp = importlib.util.spec_from_file_location(full, p)
        m = importlib.util.module_from_spec(sp)
        # шляхи даних (storage/…) рахуються від __file__ — як в основного файлу
        m.__file__ = os.path.join(_HERE, f'{n}.py')
        m.__ai_algo__ = a
        mods[full] = m
        sp.loader.exec_module(m)
        if pkg is not None:
            try:
                setattr(pkg, n, m)
            except Exception:
                pass
    _active = a
    return _active, ''


def active() -> str:
    return _active or 'new'


def is_v1() -> bool:
    return active() == '1.0'


def state(db=None) -> dict:
    ch = read(db) if db is not None else (_chosen or DEFAULT)
    act = active()
    return {'active': act, 'chosen': ch, 'restart': ch != act,
            'algos': [{'key': k, 'label': LABELS[k]} for k in ALGOS],
            'active_label': LABELS.get(act, act), 'frozen': sorted(FROZEN_DIR),
            'tm_methods': len(_tm_patched)}


# ── 02.01.2027: методи ШІ з trade_manager (вихід, фіксація, трейл, стоп, ai_open) ──
TM_FROZEN = {'1.0': 'tm_ai_1_0.py'}
_tm_patched = []


def patch_tm(tm_module, algo=None):
    """«1.0» → методи TradeManager з ai_v1/tm_ai_1_0.py (виконуються в просторі
    імен trade_manager, тож константи й хелпери — ті самі). Returns кількість."""
    global _tm_patched
    a = algo_norm(algo) if algo is not None else active()
    f = TM_FROZEN.get(a)
    if not f or tm_module is None:
        return 0
    p = os.path.join(_HERE, FROZEN_DIR[a], f)
    src = open(p, encoding='utf-8').read()
    ns = {}
    exec(compile(src, p, 'exec'), tm_module.__dict__, ns)
    cls = tm_module.TradeManager
    done = []
    for name in ns.get('FROZEN_METHODS', ()):
        if name in ns['TMAI10'].__dict__:
            setattr(cls, name, ns['TMAI10'].__dict__[name])
            done.append(name)
    _tm_patched = done
    return len(done)


def tm_patched():
    return list(_tm_patched)
