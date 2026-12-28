# -*- coding: utf-8 -*-
"""29.12: підтвердження розряду за замовчуванням — закриття 15m (було «перший VOB 5m»)."""
import importlib.util, os
H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('ai_signals_t', os.path.join(H, 'detection', 'ai_signals.py'))
A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)


def test_default_is_15m():
    assert A.ai_settings_norm({})['discharge_tf'] == '15m'
    assert A.ai_settings_norm(None)['discharge_tf'] == '15m'


def test_saved_vobf_migrates_once():
    s = A.ai_settings_norm({'discharge_tf': 'vobf', 'dis_vobf_v1': True})
    assert s['discharge_tf'] == '15m' and s['dis_15m_v1'] is True
    # після міграції вибір людини поважається
    assert A.ai_settings_norm({'discharge_tf': 'vobf', 'dis_vobf_v1': True,
                               'dis_15m_v1': True})['discharge_tf'] == 'vobf'


def test_other_choices_kept():
    for tf in ('1h', '5m', 'v15', 'auto'):
        assert A.ai_settings_norm({'discharge_tf': tf, 'dis_vobf_v1': True})['discharge_tf'] == tf


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
    print('OK')
