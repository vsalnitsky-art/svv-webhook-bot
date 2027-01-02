"""🧠 02.01.2027: «Алгоритм 1.0» — заморожена копія ШІ + перемикач."""
import importlib.util, os, sys, types, filecmp
R = os.path.dirname(os.path.abspath(__file__))
def _algo():
    sp = importlib.util.spec_from_file_location('ai_algo_t', os.path.join(R, 'detection', 'ai_algo.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def test_frozen_copy_is_complete():
    A = _algo()
    for n in A.MODULES:
        assert os.path.exists(A.frozen_path('1.0', n)), n
    assert os.path.exists(os.path.join(R, 'detection', 'ai_v1', 'README.md'))
    assert os.path.exists(os.path.join(R, 'detection', 'ai_v1', 'ai_defaults_1_0.json'))

def test_install_uses_frozen_code_under_normal_names():
    A = _algo()
    keep = {k: sys.modules.pop(k) for k in list(sys.modules) if k == 'detection' or k.startswith('detection.')}
    sys.modules['detection'] = types.ModuleType('detection'); mods = sys.modules
    try:
        _check(A)
    finally:
        for k in [k for k in sys.modules if k == 'detection' or k.startswith('detection.')]: sys.modules.pop(k)
        sys.modules.update(keep)

def _check(A):
    mods = sys.modules
    act, note = A.install('1.0')
    assert act == '1.0' and note == ''
    m = mods['detection.ai_signals']
    assert m.__ai_algo__ == '1.0' and 'ai_v1' in m.__spec__.origin
    # шляхи даних — як в основного файлу
    assert m.MEM_HIST_PATH == os.path.join(R, 'storage', 'ai_memory_hist.json.gz')
    assert mods['detection'].ai_signals is m
    assert mods['detection.professional_learning']._P is mods['detection.professional_ai']

def test_already_imported_is_not_replaced_and_new_is_plain():
    A = _algo()
    act, note = A.install('1.0', modules={'detection.ai_signals': object()})
    assert act == 'new' and 'ai_signals' in note
    A2 = _algo(); mods = {}
    assert A2.install('new', modules=mods)[0] == 'new' and not mods

def test_settings_and_state():
    A = _algo()
    class DB:
        d = {}
        def get_setting(self, k, dfl=None): return self.d.get(k, dfl)
        def set_setting(self, k, v): self.d[k] = v
    db = DB()
    assert A.read(db) == '1.0' and A.read(None) == '1.0'   # дефолт — 1.0
    assert A.save(db, 'new') == 'new' and A.read(db) == 'new'
    assert A.save(db, 'сміття') == '1.0'
    st = A.state(db); assert st['chosen'] == '1.0' and {a['key'] for a in st['algos']} == {'1.0', 'new'}

def test_hook_route_and_ui():
    fa = open(os.path.join(R, 'web', 'flask_app.py'), encoding='utf-8').read()
    i = fa.index('def create_app'); assert fa.index('_aia.install', i) < fa.index('init_ai_engine', i)
    assert "/api/ai/algo" in fa
    h = open(os.path.join(R, 'templates', 'smart_money.html'), encoding='utf-8').read()
    for k in ('aip-algo-seg', 'aipAlgoSet', 'aipAlgoLoad', '/api/ai/algo'): assert k in h

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('ok', k)
