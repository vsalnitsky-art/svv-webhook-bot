"""02.12: Long/Short і Дуга йдуть за графіком як у TradingView."""
import re
def _rd(p): return open(p, encoding='utf-8').read()

def test_map_signature_and_frame_watch():
    app = _rd('infosite/js/app.js')
    assert 'function sig(iw)' in app and 'sig: sig' in app
    tools, pro = _rd('infosite/js/chart-tools.js'), _rd('infosite/js/chart-pro.js')
    assert 'requestAnimationFrame(tick)' in tools and 'VSV_TIME.sig(iw)' in tools
    assert 'requestAnimationFrame(tick)' in pro and 'VSV_TIME.sig(iw)' in pro

def test_arc_is_quadratic_through_vertex():
    tools = _rd('infosite/js/chart-tools.js')
    assert '" Q"+cx' in tools and 'cx=2*ax-mx' in tools
    assert '" A"+(L/2)' not in tools

def test_position_edges_are_times():
    pro = _rd('infosite/js/chart-pro.js')
    assert 'time2:' in pro and 'pos.time2 = t' in pro
    assert 'pos.width = Math.max' not in pro      # ширина більше не px

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('ok', k)
