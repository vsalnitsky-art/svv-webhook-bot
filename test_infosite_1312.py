"""13.12: нова версія інфосайту (дизайн) — налаштування малюнків (товщина, стиль,
видимість на TF, Фібоначчі) і траєкторія зберігаються на сервері."""
import importlib.util, os
ROOT = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location('ud', os.path.join(ROOT, 'web', 'user_drawings.py'))
U = importlib.util.module_from_spec(_s); _s.loader.exec_module(U)


def test_style_survives_the_server():
    d = U.norm_item({'id': 'a', 'type': 'trend', 't1': 1, 'p1': 2, 't2': 3, 'p2': 4,
                     'width': 3, 'lineStyle': 'dashed', 'extendRight': True, 'fontSize': 14,
                     'fillColor': '#AABBCC', 'fillOpacity': 0.4, 'background': False,
                     'visibility': {'hours': False, 'evil': True}}, 'BTCUSDT')
    assert d['width'] == 3 and d['lineStyle'] == 'dashed' and d['extendRight'] is True
    assert d['fillColor'] == '#aabbcc' and d['fillOpacity'] == 0.4 and d['background'] is False
    assert d['visibility'] == {'hours': False}


def test_untrusted_values_are_clamped_or_dropped():
    d = U.norm_item({'id': 'a', 'type': 'hline', 't1': 1, 'p1': 2, 'width': 99, 'lineStyle': 'x',
                     'fillColor': 'red;', 'showPriceLabel': 'yes'}, 'BTCUSDT')
    assert d['width'] == 8 and 'lineStyle' not in d and 'fillColor' not in d and 'showPriceLabel' not in d


def test_fib_and_path():
    f = U.norm_item({'id': 'f', 'type': 'fib', 't1': 1, 'p1': 2, 't2': 3, 'p2': 4,
                     'fib': {'labels': 'right', 'reverse': True, 'fontSize': 99,
                             'levels': [{'value': 0.618, 'color': '#FF0000', 'visible': False},
                                        {'value': 'x'}] * 40,
                             'trendline': {'style': 'dotted', 'width': 2}}}, 'BTCUSDT')
    assert f['fib']['labels'] == 'right' and f['fib']['reverse'] is True and f['fib']['fontSize'] == 24
    assert len(f['fib']['levels']) <= U.MAX_FIB_LEVELS and f['fib']['levels'][0]['color'] == '#ff0000'
    p = U.norm_item({'id': 'p', 'type': 'path', 'points': [{'t': 1, 'p': 2}, {'t': 3, 'p': 4}], 'color': '#2962ff'}, 'BTCUSDT')
    assert p['type'] == 'path' and len(p['points']) == 2


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('✓', n)
