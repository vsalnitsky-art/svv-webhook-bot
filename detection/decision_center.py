"""Decision Center — the bot's unified analytical brain.

Aggregates every piece of advisory analysis the bot computes (Entry Score
for both directions, Health Score for open positions, raw indicator state
from HTF/Forecast/CTR/SMC structure) into ONE coherent verdict object that
the UI can render as a single block, the Telegram messages can quote in
one line, and the post-mortem analytics can correlate against actual P&L.

Design principles:
  - ONE decision per symbol per call. No more split badges, no more
    "advanced users go check this other panel". Everything that matters
    for the user's choice lives in the dict this module returns.
  - HUMAN-READABLE rationale. We expose `headline` (short) and `rationale`
    (one-line explanation) so the UI doesn't need to interpret raw scores.
  - DATA-AGNOSTIC inputs. We accept already-computed evaluator results
    (LONG/SHORT entry scores, optional health) plus market-state primitives
    (htf_bias, forecast, ctr). We never refetch — the caller assembles
    state once and we synthesize.
  - ROBUST to missing data. Any field can be None. We degrade gracefully
    and the verdict surfaces what's missing.

The output of build_decision() looks like:

    {
        # The user's primary takeaway — these are what the chart-panel badge
        # and the Telegram one-liner read.
        'headline': 'LONG 78%',
        'recommended': 'LONG',          # 'LONG' | 'SHORT' | 'NEUTRAL'
        'verdict':     'good',           # 'good' | 'marginal' | 'poor'
        'prob_long':   0.78,
        'prob_short':  0.22,
        'confidence':  'high',           # 'high' | 'medium' | 'low'
        
        # One-line plain-English explanation
        'rationale': 'HTF bearish, but Forecast LONG 75% confirms with CTR Oversold (18)',
        
        # Detailed breakdown — only used by the expandable details panel
        'long_score':  52,
        'short_score': 12,
        'components_long':  [...],   # contribution list
        'components_short': [...],
        
        # Market state snapshot — same data the UI already has, included
        # here so consumers can use one object end-to-end
        'market': {
            'htf_bias': 'bear',
            'forecast': {...},
            'ctr': {...},
        },
        
        # Position attached if any
        'position': {
            'kind': 'real' | 'shadow',
            'side': 'LONG',
            'entry_price': 103450.0,
            'pnl_pct': 1.5,
            'health': {...},
        } or None,
    }
"""

from typing import Dict, List, Optional, Tuple
import math


def _ctr_words(stc) -> str:
    """Стан CTR словами — ЄДИНЕ правило в position_evaluator.ctr_zone_words."""
    try:
        from detection.position_evaluator import ctr_zone_words
    except Exception:
        import importlib.util as _u, os as _o, sys as _s
        m = _s.modules.get('vsv_pe_words')
        if m is None:
            sp = _u.spec_from_file_location(
                'vsv_pe_words', _o.path.join(_o.path.dirname(__file__), 'position_evaluator.py'))
            m = _u.module_from_spec(sp); sp.loader.exec_module(m); _s.modules['vsv_pe_words'] = m
        ctr_zone_words = m.ctr_zone_words
    return ctr_zone_words(stc)


# Softmax temperature — calibrated so probabilities reflect ADVISORY
# confidence, not false certainty. Higher temp = cooler, less extreme.
#   |scoreΔ|=10  →  ~56/44
#   |scoreΔ|=30  →  ~67/33
#   |scoreΔ|=50  →  ~75/25  (a genuinely clear edge)
#   |scoreΔ|=80  →  ~86/14  (strong, rarely higher in practice)
# Previously 30.0, which inflated a Δ40 lean into 79% and Δ65 into 92% —
# unjustified precision for what is advisory analysis over noisy inputs.
#
# NOTE(calibration — DO WHEN DATA READY, ~50+ closed trades):
#   `prob_long`/`prob_short` are a monotone transform of the score, NOT a
#   measured probability. Once the linked export has enough closed trades:
#     1. Build a reliability curve (predicted prob vs realised win-rate) and
#        FIT `TEMPERATURE` (Platt scaling) so "LONG 75%" actually wins ~75%.
#     2. Until then treat these as a LEAN, not a probability, in any UI wording.
#   The data to do this now flows into the export (dec_score/reco/verdict +
#   realised pnl_pct per session).
TEMPERATURE = 45.0

# Confidence buckets based on the WIN side's probability
CONFIDENCE_HIGH = 0.70   # 70%+ win-side prob → "high confidence"
CONFIDENCE_MED = 0.58    # 58-70% → "medium"
                          # below 58% → "low"

# How close LONG and SHORT scores have to be to call it Neutral.
# 1pt buffer prevents floating-point ties from looking decisive.
NEUTRAL_DIFF_THRESHOLD = 1.0


def _softmax2(a: float, b: float, temp: float = TEMPERATURE) -> Tuple[float, float]:
    """Two-class softmax with numerical stability."""
    try:
        a_t, b_t = a / temp, b / temp
        m = max(a_t, b_t)
        ea, eb = math.exp(a_t - m), math.exp(b_t - m)
        total = ea + eb
        if total <= 0:
            return 0.5, 0.5
        return ea / total, eb / total
    except Exception:
        return 0.5, 0.5


def _confidence_label(winner_prob: float) -> str:
    """Map probability to a human label. Used for color/intensity in UI."""
    if winner_prob >= CONFIDENCE_HIGH:
        return 'high'
    if winner_prob >= CONFIDENCE_MED:
        return 'medium'
    return 'low'


# 21.12: вердикт ФРАЗАМИ трейдера, без дублів. Раніше той самий факт «CTR на
# екстремумі проти угоди» друкувався ДВІЧІ: як застереження («попри CTR
# максимальна перепроданість») і як обмеження («⚠ обмежено: вхід у зону розвороту
# CTR (максимальна перепроданість)»). Тепер — ОДИН ризик, сформульований як у
# трейдера: що саме загрожує угоді і що бот із цим зробив (обмежив ймовірність).
_SIDE_RE = r'(LONG|SHORT)'


def _plain_label(lbl: str) -> str:
    lbl = str(lbl or '')
    return lbl.rsplit(':', 1)[0].strip() if ':' in lbl else lbl.strip()


def factor_phrase(lbl: str) -> Dict:
    """ЧИСТА: мітка компонента оцінювача → фраза трейдера {k, v}.
    k — назва фактора (перекладається), v — його значення."""
    import re
    t = _plain_label(lbl)
    m = re.match(r'^HTF\s+' + _SIDE_RE + r'$', t)
    if m:
        return {'k': 'Старший TF', 'v': m.group(1)}
    m = re.match(r'^Прогноз\s+(\S+)\s+' + _SIDE_RE + r'\s+(\d+)%$', t)
    if m:
        return {'k': 'Прогноз ' + m.group(1), 'v': f'{m.group(2)} {m.group(3)}%'}
    m = re.match(r'^Обʼєм\s+([\d.]+)×', t)
    if m:
        return {'k': 'Обсяг', 'v': f'{m.group(1)}× від середнього'}
    m = re.match(r'^CTR\s+' + _SIDE_RE + r'\s+\((\d+)б\)$', t)
    if m:
        return {'k': 'Цикл CTR', 'v': f'розворот у {m.group(1)} {m.group(2)} св. тому'}
    m = re.match(r'^CTR\s+(.+?(?:перепроданість|перекупленість))$', t)
    if m:
        return {'k': 'Цикл CTR', 'v': m.group(1)}
    if t.startswith('CHoCH same-dir'):
        return {'k': 'Структура', 'v': 'CHoCH у бік угоди'}
    if t.startswith('CHoCH against'):
        return {'k': 'Структура', 'v': 'CHoCH проти угоди'}
    m = re.match(r'^PD\s+(Premium|Discount|Equilibrium)\s+(\d+)%', t)
    if m:
        return {'k': 'PD', 'v': f'{m.group(1)} {m.group(2)}%'}
    return {'k': '', 'v': t}


def ctr_conflict_of(recommended, long_eval, short_eval, ctr) -> bool:
    """ЧИСТА (22.12): рекомендований бік іде в зону розвороту CTR —
    SHORT на перепроданості / LONG на перекупленості. Прапорець береться з
    оцінки САМЕ цього боку; STC (коли є) ще раз звіряє напрямок."""
    if recommended == 'LONG':
        flag = bool((long_eval or {}).get('ctr_conflict'))
    elif recommended == 'SHORT':
        flag = bool((short_eval or {}).get('ctr_conflict'))
    else:
        return False
    stc = (ctr or {}).get('stc')
    try:
        stc = float(stc) if stc is not None else None
    except Exception:
        stc = None
    if flag and stc is not None:
        if recommended == 'SHORT' and stc > 50:
            return False
        if recommended == 'LONG' and stc < 50:
            return False
    return flag


def rationale_parts(recommended: str,
                    long_components: List[Dict],
                    short_components: List[Dict],
                    htf_bias: Optional[str],
                    forecast: Optional[Dict],
                    ctr: Optional[Dict],
                    ctr_conflict: bool = False) -> Dict:
    """ЧИСТА: обґрунтування вердикту структурою {side, pros, against, risk,
    mixed, plain}. ЄДИНЕ джерело і для тексту `rationale`, і для показу."""
    out = {'side': recommended, 'pros': [], 'against': None, 'risk': None,
           'mixed': [], 'plain': ''}
    if recommended == 'NEUTRAL':
        if htf_bias and htf_bias != 'neutral':
            out['mixed'].append({'k': 'Старший TF',
                                 'v': {'bull': 'LONG', 'bear': 'SHORT'}.get(htf_bias, str(htf_bias))})
        if forecast and forecast.get('confidence', 0) > 0:
            sd = forecast.get('side', 0)
            out['mixed'].append({'k': 'Прогноз',
                                 'v': ('LONG' if sd > 0 else 'SHORT' if sd < 0 else 'змішаний')
                                 + f" {forecast.get('confidence')}%"})
        if ctr and ctr.get('last_dir'):
            w = _ctr_words(ctr.get('stc'))
            out['mixed'].append({'k': 'Цикл CTR', 'v': str(ctr['last_dir'])
                                 + (f' ({w})' if w and 'середина' not in w else '')})
        if not out['mixed']:
            out['plain'] = 'Немає сильних напрямкових сигналів — чекати збігу'
        return out
    src = long_components if recommended == 'LONG' else short_components
    pos = sorted([c for c in (src or []) if c.get('value', 0) > 0],
                 key=lambda c: c['value'], reverse=True)
    out['pros'] = [factor_phrase(c.get('label', '')) for c in pos[:2]]
    if not out['pros']:
        out['plain'] = f'Усі сигнали слабкі; {recommended} — менш поганий варіант'
    neg = sorted([c for c in (src or []) if c.get('value', 0) < 0], key=lambda c: c['value'])
    if ctr_conflict:
        w = _ctr_words((ctr or {}).get('stc'))
        if recommended == 'SHORT':
            out['risk'] = {'lead': 'SHORT на дні циклу CTR', 'zone': w,
                           'tail': 'ймовірний відскок угору — ймовірність знижено'}
        else:
            out['risk'] = {'lead': 'LONG на вершині циклу CTR', 'zone': w,
                           'tail': 'ймовірний відкат униз — ймовірність знижено'}
    if neg and abs(neg[0]['value']) >= 8:
        ph = factor_phrase(neg[0].get('label', ''))
        # той самий факт, що й ризик CTR, — не повторюємо
        if not (out['risk'] and ph.get('k') == 'Цикл CTR'):
            out['against'] = ph
    return out


def _ph_text(ph: Dict) -> str:
    return (ph['k'] + ': ' + ph['v']) if ph.get('k') else ph.get('v', '')


def rationale_text(parts: Dict) -> str:
    """ЧИСТА: `rationale_parts` → один рядок (банер бота, лог, експорт)."""
    if parts.get('mixed'):
        return 'Змішані сигнали: ' + ' · '.join(_ph_text(x) for x in parts['mixed']) + ' — чіткої переваги немає'
    if parts.get('plain') and not parts.get('pros'):
        t = parts['plain']
    else:
        t = ' · '.join(_ph_text(x) for x in parts.get('pros') or []) + ' → ' + str(parts.get('side'))
    if parts.get('against'):
        t += ' · проти: ' + _ph_text(parts['against'])
    r = parts.get('risk')
    if r:
        t += ' — ⚠ ризик: ' + r['lead'] + (f" ({r['zone']})" if r.get('zone') else '') + ', ' + r['tail']
    return t


def _build_rationale(recommended: str,
                     long_score: float,
                     short_score: float,
                     long_components: List[Dict],
                     short_components: List[Dict],
                     htf_bias: Optional[str],
                     forecast: Optional[Dict],
                     ctr: Optional[Dict],
                     ctr_conflict: bool = False) -> str:
    """Рядок обґрунтування — з тієї самої структури, що й показ."""
    return rationale_text(rationale_parts(recommended, long_components, short_components,
                                          htf_bias, forecast, ctr, ctr_conflict))


def _build_headline(recommended: str,
                    prob_long: float,
                    prob_short: float) -> str:
    """The one-line UI verdict. Always the same shape so it's quick to scan."""
    if recommended == 'NEUTRAL':
        # Show whichever side is fractionally higher, but flag NEUTRAL
        return f"NEUTRAL {round(prob_long * 100)}/{round(prob_short * 100)}"
    if recommended == 'LONG':
        return f"LONG {round(prob_long * 100)}%"
    return f"SHORT {round(prob_short * 100)}%"


def _resolve_recommended(long_score: float, short_score: float) -> str:
    """Pick the side or NEUTRAL when scores are essentially tied."""
    if abs(long_score - short_score) <= NEUTRAL_DIFF_THRESHOLD:
        return 'NEUTRAL'
    return 'LONG' if long_score > short_score else 'SHORT'


def build_decision(
    long_eval: Optional[Dict],
    short_eval: Optional[Dict],
    htf_bias: Optional[str] = None,
    forecast: Optional[Dict] = None,
    ctr: Optional[Dict] = None,
    position: Optional[Dict] = None,
) -> Dict:
    """Compose the unified Decision Center verdict.
    
    Args:
        long_eval, short_eval: results from evaluate_entry() for each side.
            Either may be None (feature disabled, error, etc.) — we degrade.
        htf_bias, forecast, ctr: market-state snapshot (for rationale text).
        position: optional dict with the current open position on this
            symbol — {kind, side, entry_price, pnl_pct, health}. None when
            no position exists.
    
    Never raises. On any internal failure returns a minimally valid dict
    so callers don't need to null-check shape.
    """
    # Extract scores; default to 0 for any missing eval (treated as neutral)
    long_score = float((long_eval or {}).get('score', 0))
    short_score = float((short_eval or {}).get('score', 0))
    long_components = (long_eval or {}).get('components', [])
    short_components = (short_eval or {}).get('components', [])
    # Conviction-cap flag: set when the winning side rides into a CTR cycle
    # extreme (mean-reversion risk). Surfaced in the rationale + headline.
    # Probabilities via softmax
    prob_long, prob_short = _softmax2(long_score, short_score)
    
    # Recommendation
    recommended = _resolve_recommended(long_score, short_score)
    # 22.12: ризик CTR — ЛИШЕ рекомендованого боку (раніше — будь-якого, і
    # конфлікт LONG на вершині циклу підписувався як «SHORT на дні циклу»).
    ctr_conflict = ctr_conflict_of(recommended, long_eval, short_eval, ctr)
    
    # Verdict — derive from the recommended side's evaluator output.
    # (When NEUTRAL, we report "marginal" since neither side is decisively
    # good or poor.)
    if recommended == 'LONG':
        verdict = (long_eval or {}).get('verdict', 'marginal')
    elif recommended == 'SHORT':
        verdict = (short_eval or {}).get('verdict', 'marginal')
    else:
        verdict = 'marginal'
    
    # Confidence based on winning side's probability magnitude
    winner_prob = max(prob_long, prob_short)
    confidence = _confidence_label(winner_prob)
    # A CTR-extreme conflict means we are leaning into a known reversal zone:
    # never report "high" confidence in that case — cap at "medium".
    if ctr_conflict and confidence == 'high':
        confidence = 'medium'
    
    # Rationale (human-readable)
    rationale = _build_rationale(
        recommended=recommended,
        long_score=long_score,
        short_score=short_score,
        long_components=long_components,
        short_components=short_components,
        htf_bias=htf_bias,
        forecast=forecast,
        ctr=ctr,
        ctr_conflict=ctr_conflict,
    )
    
    # Headline
    headline = _build_headline(recommended, prob_long, prob_short)
    parts = rationale_parts(recommended, long_components, short_components,
                            htf_bias, forecast, ctr, ctr_conflict)
    
    return {
        'headline': headline,
        'recommended': recommended,
        'verdict': verdict,
        'confidence': confidence,
        'prob_long': round(prob_long, 4),
        'prob_short': round(prob_short, 4),
        'rationale': rationale,
        'rationale_parts': parts,
        'ctr_conflict': ctr_conflict,
        'long_score': round(long_score, 1),
        'short_score': round(short_score, 1),
        'components_long': long_components,
        'components_short': short_components,
        'market': {
            'htf_bias': htf_bias,
            'forecast': forecast,
            'ctr': ctr,
        },
        'position': position,
    }


def telegram_one_liner(decision: Dict) -> str:
    """Compact one-line summary for Telegram OPEN/CLOSE messages.
    
    Format: '🤪 Decision: LONG 78% (good)'
    Returns empty string if the decision is empty or feature disabled.
    """
    if not decision or 'headline' not in decision:
        return ''
    headline = decision.get('headline', '?')
    verdict = decision.get('verdict', '')
    return f"🤪 Decision: {headline} ({verdict})"
