"""🧠 02.01.2027: «Алгоритм 1.0» заморожує й методи ШІ Trade Manager."""
import ast, importlib.util, os, types, typing

R = os.path.dirname(os.path.abspath(__file__))


def _aa():
    sp = importlib.util.spec_from_file_location('ai_algo_t', os.path.join(R, 'detection/ai_algo.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def test_frozen_tm_methods_cover_the_ai_exit():
    src = open(os.path.join(R, 'detection/ai_v1/tm_ai_1_0.py'), encoding='utf-8').read()
    t = ast.parse(src)
    cls = [n for n in t.body if isinstance(n, ast.ClassDef) and n.name == 'TMAI10'][0]
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    for need in ('_ai_exit_reason', '_ai_exit_tick', '_ai_lock_tick', '_ai_trail_tick',
                 '_exh_exit_tick', 'exh_exit_step', '_ai_sl_guard', '_ai_sl_ob15_guard',
                 'ai_open', '_ai_plan_follow', 'set_ai_escort', '_ai_owned'):
        assert need in names, need
    # кожен заморожений метод існує і в основному TradeManager (ім'я не загублено)
    tm = ast.parse(open(os.path.join(R, 'detection/trade_manager.py'), encoding='utf-8').read())
    tmc = [n for n in tm.body if isinstance(n, ast.ClassDef) and n.name == 'TradeManager'][0]
    assert names <= {n.name for n in tmc.body if isinstance(n, ast.FunctionDef)}


def test_patch_sets_methods_on_tradamanager_in_its_namespace():
    aa = _aa()
    m = types.ModuleType('tm_fake')
    m.__dict__.update(Dict=typing.Dict, Optional=typing.Optional, List=typing.List,
                      Tuple=typing.Tuple, Any=typing.Any, SENTINEL=41)

    class TradeManager:
        pass
    m.TradeManager = TradeManager
    n = aa.patch_tm(m, '1.0')
    assert n >= 25 and hasattr(TradeManager, '_ai_exit_reason')
    f = TradeManager.__dict__['_ai_exit_tick']
    assert f.__globals__ is m.__dict__          # константи/хелпери — з trade_manager
    assert aa.patch_tm(m, 'new') == 0            # «новий» — нічого не чіпає


def test_hook_patches_after_install():
    s = open(os.path.join(R, 'web/flask_app.py'), encoding='utf-8').read()
    i = s.index('_aia.install(')
    j = s.index('_aia.patch_tm(')
    assert i < j < s.index('app = Flask(')


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
