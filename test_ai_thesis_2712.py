"""🧠 Теза → підтвердження (27.12): вхід ШІ лише після того, як ринок підтвердив ідею."""
import test_autosl_chain  # noqa: F401  (стаби pybit)
import detection.ai_signals as A

S = {'thesis_pull_pct': 25, 'thesis_runaway_r': 1.0, 'thesis_wait_min': 120}


def B(t, o, h, l, c):
    return {'t': t, 'o': o, 'h': h, 'l': l, 'p': c}


def test_confirm_after_pullback_and_reclaim():
    th = A.thesis_new('LONG', 100.0, 98.0, 1000)       # ризик 2
    bars = [B(1000, 100, 100.2, 99.6, 99.8),            # відкат 0.4 (20%)
            B(1300, 99.8, 99.9, 99.3, 99.4),            # відкат 0.7 (35%) — екстремум, хай 99.9
            B(1600, 99.4, 99.8, 99.4, 99.7),            # закриття нижче 99.9 — ще ні
            B(1900, 99.7, 100.3, 99.6, 100.1)]          # закриття вище 99.9 → підтверджено
    th = A.thesis_step(th, bars, 100.1, 2300, S)
    assert th['state'] == 'confirmed' and th['pulled'] and abs(th['px_end'] - 100.1) < 1e-9


def test_invalid_when_stop_touched_before_entry():
    th = A.thesis_new('LONG', 100.0, 98.0, 1000)
    th = A.thesis_step(th, [B(1000, 100, 100.1, 97.9, 98.5)], 98.5, 1400, S)
    assert th['state'] == 'invalid'


def test_runaway_without_pullback_is_not_chased():
    th = A.thesis_new('SHORT', 100.0, 102.0, 1000)
    th = A.thesis_step(th, [B(1000, 100, 100.1, 99.0, 99.2), B(1300, 99.2, 99.3, 97.9, 98.0)], 98.0, 1700, S)
    assert th['state'] == 'missed'


def test_short_mirror_confirms():
    th = A.thesis_new('SHORT', 100.0, 102.0, 1000)
    bars = [B(1000, 100, 100.7, 99.9, 100.6),           # відкат угору 0.7 (35%), лоу 99.9
            B(1300, 100.6, 100.6, 99.7, 99.8)]          # закриття нижче 99.9 → підтверджено
    th = A.thesis_step(th, bars, 99.8, 1700, S)
    assert th['state'] == 'confirmed'


def test_expired_and_bad_stop():
    th = A.thesis_new('LONG', 100.0, 98.0, 1000)
    th = A.thesis_step(th, [], 100.0, 1000 + 121 * 60, S)
    assert th['state'] == 'expired'
    assert A.thesis_new('LONG', 100.0, 101.0, 1000) is None


def test_outcome_and_stats_choose_policy():
    bars = [B(1000 + i * 300, 100, 100 + 0.2 * i, 99.5, 100 + 0.2 * i) for i in range(1, 30)]
    o = A.thesis_outcome('LONG', 100.0, 98.0, bars, 1000, 1000 + 9 * 3600)
    assert o['res'] == 'win' and o['r'] == 1.5
    j = ([{'state': 'invalid', 'imm': {'res': 'loss', 'r': -1.0}}] * 20
         + [{'state': 'confirmed', 'imm': {'res': 'flat', 'r': 0.2}, 'conf': {'res': 'win', 'r': 1.5}}] * 12)
    st = A.thesis_stats(j)
    assert st['done'] == 32 and st['verdict'] == 'confirm'
    assert A.thesis_active({'thesis_mode': 'auto'}, st) is True
    assert A.thesis_active({'thesis_mode': 'auto'}, {'verdict': 'immediate'}) is False
    assert A.thesis_active({'thesis_mode': 'off'}, st) is False


def test_settings_and_wiring():
    s = A.ai_settings_norm({'thesis_mode': 'on', 'thesis_pull_pct': 500})
    assert s['thesis_mode'] == 'on' and s['thesis_pull_pct'] == 90
    assert A.AI_DEFAULTS['thesis_mode'] == 'off'   # 27.12: деф. вимкнено (вхід за контекстом)
    import inspect
    src = inspect.getsource(A.AiEngine._try_signal)
    assert '_thesis_register' in src and 'self._open_ai(S, ctx, ep, now)' in src
    assert 'banner' not in A._sib('ai_memory').NEVER



def test_engine_waits_then_opens_on_confirmation():
    """Наскрізно: готовий вхід ШІ → теза (угоди ще немає) → ринок підтвердив → угода."""
    import test_professional_integration as P
    L = P.L
    engine, sc, tm = P._engine(1)
    engine._ai_s = dict(engine._ai_s, thesis_mode='on')
    engine.tick(L.NOW)
    engine._pro_fetch_bars = lambda *a, **k: None
    assert not tm.opened, 'у мить сигналу угоду не відкриваємо'
    th = engine._thesis.get('XUSDT')
    assert th and th['state'] == 'wait', engine._thesis
    px, risk = th['px0'], th['risk']
    t0 = int(L.NOW)
    bars = [B(t0, px, px, px - 0.4 * risk, px - 0.3 * risk),           # відкат 40% ризику
            B(t0 + 300, px - 0.3 * risk, px - 0.2 * risk, px - 0.35 * risk, px - 0.25 * risk),
            B(t0 + 600, px - 0.25 * risk, px + 0.2 * risk, px - 0.3 * risk, px + 0.1 * risk)]
    with engine._pro_lock:
        engine._pro_bars['XUSDT'] = {'5m': (L.NOW, bars)}
    engine._thesis_tick(L.NOW + 1200)
    assert tm.opened and tm.opened[0]['side'] == 'LONG', tm.opened
    ent = tm.opened[0].get('entry') or {}
    assert (ent.get('thesis') or {}).get('state') == 'confirmed', ent.get('thesis')
    j = engine._thesis_j[-1]
    assert j['state'] == 'confirmed' and j['px_end'] is not None


def test_engine_invalid_thesis_never_opens():
    import test_professional_integration as P
    L = P.L
    engine, sc, tm = P._engine(1)
    engine._ai_s = dict(engine._ai_s, thesis_mode='on')
    engine.tick(L.NOW)
    engine._pro_fetch_bars = lambda *a, **k: None
    th = engine._thesis['XUSDT']
    t0 = int(L.NOW)
    with engine._pro_lock:
        engine._pro_bars['XUSDT'] = {'5m': (L.NOW, [B(t0, th['px0'], th['px0'], th['stop'] - 0.01, th['stop'])])}
    engine._thesis_tick(L.NOW + 900)
    assert not tm.opened and 'XUSDT' not in engine._thesis
    assert engine._thesis_j[-1]['state'] == 'invalid'



def test_broken_thesis_is_not_recreated_for_the_same_point():
    import test_professional_integration as P
    L = P.L
    engine, sc, tm = P._engine(1)
    engine._ai_s = dict(engine._ai_s, thesis_mode='on')
    engine.tick(L.NOW)
    th = engine._thesis['XUSDT']
    t0 = int(L.NOW)
    fetch = engine._pro_fetch_bars
    engine._pro_fetch_bars = lambda *a, **k: None
    with engine._pro_lock:
        engine._pro_bars['XUSDT'] = {'5m': (L.NOW, [B(t0, th['px0'], th['px0'], th['stop'] - 0.01, th['stop'])])}
    engine._thesis_tick(L.NOW + 900)
    engine._pro_fetch_bars = fetch
    engine.tick(L.NOW + 960)
    assert 'XUSDT' not in engine._thesis and not tm.opened


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v) and k != 'test_autosl_chain':
            v(); print('ok', k)
