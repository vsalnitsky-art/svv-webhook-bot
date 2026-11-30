"""30.11: дефолти налаштувань = поточний стан робочої установки (зі скрінів).

Зміна дефолту діє лише на чисту БД / нові ключі — збережені значення
(`merged.update(stored)`) і далі сильніші.
"""
import importlib.util
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _src(p):
    with open(os.path.join(ROOT, p), encoding='utf-8') as f:
        return f.read()


def _block(p, marker):
    s = _src(p)
    i = s.index(marker)
    return s[i:s.index('\n}\n', i)]


def _has(block, pairs):
    for k, v in pairs:
        assert f"'{k}': {v}," in block, (k, v)


def test_scanner_defaults():
    _has(_block('detection/smc_scanner.py', 'DEFAULT_SETTINGS = {'), [
        ('alert_mode', "'choch_bos'"), ('timeframe', "'15m'"), ('deduplicate_signals', 'False'),
        ('htf_timeframe', "'1h'"), ('htf_method', "'Internal Structure'"),
        ('ob_filter_choch_only', 'False'), ('mmc_gate_banner', 'True'), ('mmr_gate_banner', 'True'),
        ('spring_min_pot', '30'), ('spring_min_charge', '65'), ('sprw_gate_enabled', 'True'),
        ('sprx_gate_enabled', 'True'), ('ob_alert_enabled', 'False'), ('ob_alert_htf', "'1h'"),
        ('ob_alert_tags', "'choch'"), ('liq_filter_bars', '720'), ('use_pd_zone_filter', 'False'),
        ('forecast_1h_filter_enabled', 'True'), ('forecast_min_strength', "'moderate'"),
        ('volumized_timeframe', "'5m'"), ('volumized_swing_length', '8'),
        ('volumized_zone_count', "'One'"), ('info_vob_zone_count', "'Low'"),
        ('show_swing_hl_enabled', 'True')])


def test_trade_manager_defaults():
    _has(_block('detection/trade_manager.py', 'DEFAULT_SETTINGS = {'), [
        ('paper_fee_pct', '0.6'), ('paper_leverage', '20'), ('use_sl', 'False'), ('use_tp', 'False'),
        ('use_reverse_smc', 'False'), ('use_reverse_signal', 'True'), ('use_ctr_reversal_exit', 'False'),
        ('use_htf_flip', 'False'), ('use_trailing', 'False'), ('use_be', 'False'),
        ('use_forecast_1h_close', 'False'), ('opposite_ob_exit_timeframe', "'5m'"),
        ('use_exh_exit', 'True'), ('test_mode', 'False'), ('require_fuel_confirm', 'False'),
        ('telegram_alerts', 'False'), ('use_bos_partials', 'False'), ('trade_log_interval_sec', '60')])


def test_fuel_filter_and_vsv_blocks_defaults():
    b = _block('detection/fuel_filter.py', 'DEFAULT_SETTINGS = {')
    _has(b, [('enabled', 'True'), ('queue1_enabled', 'False'), ('mmm_limited_mode', 'False'),
             ('mm_ctr_enabled', 'False'), ('mm_dec_enabled', 'True'), ('mm_rdy_enabled', 'True'),
             ('mmn_bias_confirm_sec', '3600'), ('mmd_refresh_min', '10'), ('mmr_interval_min', '5'),
             ('sl_source_enabled', 'False'), ('mmn_bias_tg', 'True'), ('mm_bias_tg', 'False')])


def test_ai_sbr_spring_defaults():
    _has(_block('detection/ai_signals.py', 'AI_DEFAULTS = {'), [
        ('enabled', 'True'), ('min_charge', '35'), ('max_open', '50'), ('max_per_30m', '25'),
        ('rdy_filter', "'banner'"), ('discharge_tf', "'v15'")])
    _has(_block('detection/sbr_signals.py', 'DEFAULT_SETTINGS = {'), [
        ('alarm_tfs', "['30m']"), ('alarm_tm', "'on'"), ('alarm_ai', "'on'")])
    s = _src('detection/spring_scan.py')
    assert "DEFAULT_EXCHANGE = 'binance'" in s and 'DEFAULT_MIN_CHARGE = 60.0' in s
    assert 'DEFAULT_AUTO_MIN = 15' in s and s.count("'auto_on': True") >= 2
    assert "s = {'enabled': False, 'grade': 'ALL'}" in _src('web/info_portal.py')


def test_ai_settings_still_valid():
    sp = importlib.util.spec_from_file_location('_t_ai_def', os.path.join(ROOT, 'detection/ai_signals.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    n = m.ai_settings_norm({})
    assert n['discharge_tf'] == 'v15' and n['rdy_filter'] == 'banner' and n['max_open'] == 50


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('OK', k)
