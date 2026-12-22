"""🛑 22.12: «у мінусі — лише по SL» вимкнено за замовчуванням + разова міграція."""
import importlib.util, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))


def _ai():
    sys.path.insert(0, ROOT)
    sp = importlib.util.spec_from_file_location('_ais2212', os.path.join(ROOT, 'detection', 'ai_signals.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def test_default_off_and_migration():
    a = _ai()
    assert a.AI_DEFAULTS['loss_sl_only'] is False
    assert a.ai_settings_norm({})['loss_sl_only'] is False
    # збережене True до правки → вимк
    assert a.ai_settings_norm({'loss_sl_only': True})['loss_sl_only'] is False
    # вибір після правки поважається
    assert a.ai_settings_norm({'loss_sl_only': True, 'loss_sl_off_v1': True})['loss_sl_only'] is True


def test_readers_fallback_false():
    tm = open(os.path.join(ROOT, 'detection/trade_manager.py'), encoding='utf-8').read()
    ai = open(os.path.join(ROOT, 'detection/ai_signals.py'), encoding='utf-8').read()
    assert "loss_sl_only', True)" not in tm and "loss_sl_only', True)" not in ai


def test_no_svv_in_indicator():
    for f in ('infosite/index.html', 'infosite/js/sessions.js'):
        assert 'SVV' not in open(os.path.join(ROOT, f), encoding='utf-8').read()


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
