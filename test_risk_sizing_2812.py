"""28.12: угоди ШІ — стоп за OB 15m без стелі 2%. Розмір — ЗВИЧАЙНИЙ розмір книги;
стоп ширший за 2% → розмір пропорційно менший (збиток як у звичайної угоди зі
стопом 2%), плече знижується, щоб стоп не заходив за ліквідацію (real + paper)."""
import sys, importlib.util, re
sys.path.insert(0, '.')
import test_manual_open as M

T = M.tm_mod
R = lambda p: open(p, encoding='utf-8').read()


def _ai():
    sp = importlib.util.spec_from_file_location('ai_sig_rs', 'detection/ai_signals.py')
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def test_liq_and_safe_leverage():
    assert abs(T.liq_dist_pct(20) - 4.5) < 1e-9 and T.liq_dist_pct(0) == 0.0
    assert T.safe_leverage(2.0, 20) == 20            # 2% ≤ 0.8 × 4.5%
    lv = T.safe_leverage(4.0, 20)                    # 4% при 20× небезпечно
    assert lv and lv < 20 and 4.0 <= 0.8 * T.liq_dist_pct(lv) + 1e-9
    assert 4.0 > 0.8 * T.liq_dist_pct(lv + 1)
    assert T.safe_leverage(90.0, 20) is None         # навіть 1× небезпечно


def test_risk_scale():
    assert T.risk_scale(1.5, 2.0) == 1.0 and T.risk_scale(2.0, 2.0) == 1.0   # не збільшуємо
    assert abs(T.risk_scale(4.0, 2.0) - 0.5) < 1e-9
    assert T.risk_scale(None, 2.0) == 1.0


def test_ob15_plan_ignores_cap_with_risk_sizing():
    ai = _ai()
    s = {'sl_max_pct': 2.0, 'risk_sizing': True}
    p, why = ai.ob15_plan('SHORT', 100.0, {}, 104.0, s)
    assert p and not why
    p, why = ai.ob15_plan('SHORT', 100.0, {}, 104.0, dict(s, risk_sizing=False))
    assert p is None and 'стелю' in why
    d = ai.ai_settings_norm({})
    assert d['risk_sizing'] is True and d['risk_ref_pct'] == 2.0 and d['liq_share'] == 0.8


def test_ai_open_real_and_paper_scaled_from_user_size():
    tm, by = M._make_tm(enabled=True)
    tm._settings.update(test_mode=True, paper_always=True, leverage=20, paper_leverage=20,
                        paper_deposit=1000.0, paper_sizing_mode='pct', paper_margin_pct=5.0)
    plan = {'stop': 104.0, 'stop_src': 'ob15', 'stop_label': 'OB 15m + буфер', 'target': 92.0}
    r = tm.ai_open('BTCUSDT', 'SHORT', plan=plan, risk={'ref_pct': 2.0, 'liq_share': 0.8})
    assert r['ok'], r
    qty = float(by.orders_placed[-1]['qty'])
    assert abs(qty - 0.5) < 0.05, qty              # $100 / $100 = 1 монета × ½ (стоп 4%)
    lev = by.leverage_set[-1][1]
    assert lev < 20 and 4.0 <= 0.8 * T.liq_dist_pct(lev) + 1e-9
    assert tm._positions['BTCUSDT'].get('leverage') == lev
    sp = tm._shadow_positions['BTCUSDT']; sz = sp.get('sz') or sp.get('paper_sizing') or {}
    # звичайно: 5% × $1000 = $50 маржі × 20 = $1000 → ½ = $500, плече ≤ безпечного
    assert abs(float(sz['notional']) - 500) < 2 and int(sz['lev']) <= lev, sz


def test_normal_stop_keeps_full_user_size():
    tm, by = M._make_tm(enabled=True)
    tm._settings.update(leverage=20)
    r = tm.ai_open('BTCUSDT', 'SHORT', plan={'stop': 101.5, 'stop_src': 'ob15'},
                   risk={'ref_pct': 2.0})
    assert r['ok'] and abs(float(by.orders_placed[-1]['qty']) - 1.0) < 1e-6
    assert by.leverage_set[-1][1] == 20


def test_ai_open_rejects_when_even_1x_unsafe():
    tm, by = M._make_tm(enabled=True)
    r = tm.ai_open('BTCUSDT', 'SHORT', plan={'stop': 190.0, 'stop_src': 'ob15'},
                   risk={'ref_pct': 2.0})
    assert not r['ok'] and 'ліквідації' in r['reason'] and not by.orders_placed


def test_wired_everywhere():
    ai, tm, ui = R('detection/ai_signals.py'), R('detection/trade_manager.py'), R('templates/smart_money.html')
    assert "if s.get('risk_sizing') else None" in ai
    assert "0.0 if ai_s.get('risk_sizing') else" in tm          # нагляд SL без стелі
    for k in ('aip-risk-on', 'aip-risk-pct', 'aip-liq-share'):
        assert ui.count(k) >= 3, k


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
