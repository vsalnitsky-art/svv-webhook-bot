"""🏦 Реальні угоди ШІ — з якої Пружини дозволено (07.12)."""
import importlib.util, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('ai_sig_t', 'detection/ai_signals.py')
A = importlib.util.module_from_spec(_spec)
sys.modules.setdefault('detection', types.ModuleType('detection'))
_spec.loader.exec_module(A)


def test_defaults_allow_both():
    d = A.ai_settings_norm({})
    assert d['real_from_wl'] is True and d['real_from_scan'] is True
    assert A.ai_book_for_src(d, 'scan') == ('auto', '')


def test_blocked_source_goes_to_paper_only():
    s = A.ai_settings_norm({'real_from_scan': False, 'book': 'auto'})
    b, why = A.ai_book_for_src(s, 'scan')
    assert b == 'paper' and 'скан' in why
    assert A.ai_book_for_src(s, 'wl') == ('auto', '')
    s2 = A.ai_settings_norm({'real_from_wl': False, 'book': 'real'})
    assert A.ai_book_for_src(s2, 'wl')[0] == 'paper'


def test_paper_book_untouched_and_unknown_src():
    s = A.ai_settings_norm({'real_from_scan': False, 'book': 'paper'})
    assert A.ai_book_for_src(s, 'scan') == ('paper', '')
    s = A.ai_settings_norm({'real_from_scan': False})
    assert A.ai_book_for_src(s, None) == ('auto', '')


def test_engine_passes_source_and_ui():
    src = open('detection/ai_signals.py', encoding='utf-8').read()
    assert 'ai_book_for_src(s, src' in src and 'book=_book' in src
    html = open('templates/smart_money.html', encoding='utf-8').read()
    for k in ('aip-real-wl', 'aip-real-scan', 'real_from_wl', 'real_from_scan'):
        assert k in html


if __name__ == '__main__':
    fs = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fs:
        f(); print('✓', f.__name__)
    print('OK', len(fs))
