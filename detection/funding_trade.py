"""💰 Відкриття ТЕСТОВИХ угод за сигналом Funding-монітора (24.12).

Монітор (`funding_watch`) лише вирішує, КОЛИ сталась точка входу (⚡ MSS 15m —
основний сценарій, ⚡ злам відкату після зламу, ⚡ вхід на виснаженні після
сквізу). Цей модуль відкриває за нею paper-угоду в Trade Manager бота і віддає
її під супровід ШІ («бот контролює» = `ai_escort`): вихід ШІ, 🔒 фіксація
прибутку, трейл, кульмінація. Стоп і ціль — рівні сигналу (Manual SL / TP-2).

⚠️ ЛИШЕ paper (Test Mode). Реальну книгу цей шлях не відкриває ніколи.
"""
from typing import Dict, Optional

OPENED_BY = 'fund → FND'


def ai_plan_of(side: str, tr: Dict) -> Optional[Dict]:
    """План угоди для ШІ: стоп / ціль / ризик % — ті самі рівні сигналу."""
    try:
        e, sl, tp = float(tr['entry']), float(tr['sl']), float(tr['tp'])
    except (KeyError, TypeError, ValueError):
        return None
    if e <= 0 or sl <= 0 or tp <= 0:
        return None
    risk = abs(e - sl) / e * 100.0
    rew = abs(tp - e) / e * 100.0
    return {'entry': e, 'stop': sl, 'target': tp, 'target_src': 'funding',
            'risk_pct': round(risk, 3), 'reward_pct': round(rew, 3),
            'net_rr': round(rew / risk, 2) if risk > 0 else None, 'stop_label': 'Funding · сигнал'}


def open_paper(symbol: str, side: str, tr: Dict, kind: str = 'main', tm=None) -> Dict:
    """→ {'status': opened|rejected|no_tm|error, 'reason', 'price'}."""
    try:
        if tm is None:
            from detection.trade_manager import get_trade_manager
            tm = get_trade_manager()
        if tm is None:
            return {'status': 'no_tm', 'reason': 'Trade Manager недоступний'}
        r = tm.manual_open(symbol, side, bypass_gates=True, by_hand=True, book='paper',
                           opened_by=OPENED_BY, manual_sl=tr.get('sl'), manual_tp=tr.get('tp')) or {}
        if not r.get('ok'):
            return {'status': 'rejected', 'reason': r.get('reason') or r.get('error') or '?'}
        try:
            tm.set_ai_escort(symbol, True, is_shadow=True)
        except Exception:
            pass
        plan = ai_plan_of(side, tr)
        try:
            with tm._lock:
                pos = (tm._shadow_positions or {}).get(str(symbol).upper())
                if pos is not None:
                    if plan:
                        pos['ai_plan'] = plan
                    pos['fund_signal'] = {'kind': kind, 't': tr.get('t'), 'entry': tr.get('entry'),
                                          'sl': tr.get('sl'), 'tp': tr.get('tp')}
            tm._persist_shadow_positions()
        except Exception:
            pass
        return {'status': 'opened', 'price': r.get('price') or r.get('entry')}
    except Exception as e:
        return {'status': 'error', 'reason': f'{type(e).__name__}: {e}'[:160]}
