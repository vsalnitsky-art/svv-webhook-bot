"""⚠️ 22.12: рушій «Funding — Пружина» ВИДАЛЕНО — його замінив 💰 «Funding —
Моніторинг дисбалансу» (`detection/funding_watch.py`). Тут лишились СПІЛЬНІ
хелпери барів і рядка «Пружини» (`closed_only`, `shape_row`…), якими
користуються 🔭 «Пружина — скан біржі» та інфосайт.

Історія — 💰🌀 «Funding — Пружина»: алгоритм «Пружина» для КОЖНОЇ монети 💰 Funding
Rate Scanner (вимога 06.11, ЗАМІЩУЄ стару таблицю «💰 Funding — VSV по
монетах» з її шарами, скальпом, VOB→Черга-4, авто-відкриттям і Telegram).

Принципи:
- Розрахунок — ТОЙ САМИЙ `spring_coil.analyze`, що й панель 🌀 Пружина;
  свого правила тут немає (урок PD-зони: одна метрика — одне джерело).
- Монета з WATCHLIST → береться ГОТОВИЙ запис сканера (`spring_for`): нуль
  запитів, і число в обох таблицях одне й те саме.
- Решта монет → власне завантаження ЗАКРИТИХ 1h-барів (живий бар
  відкидається), ОДИН запит на монету на закритий бар (~1/год), паралельно.
- Біржа ще не закрила бар → повтор через `RETRY_SEC`; збій → backoff.
- Записи персистяться (`DB_KEY`): після рестарту таблиця не порожня, а
  запис, чий бар уже закрився, позначається ↻ до перерахунку.
- ЛИШЕ ПОКАЗ: нічого не відкриває і не шле в Telegram.
"""
import time
from typing import Dict, List

TF = '1h'
BAR_SEC = 3600
LIMIT = 300               # ≥ spring_coil.MIN_BARS (220) з запасом; < 1 сторінки біржі
SETTLE_SEC = 5            # після закриття бару даємо біржі кілька секунд
RETRY_SEC = 10            # біржа ще не віддала закритий бар → повтор
TICK_SEC = 5
WORKERS = 4
MAX_BACKOFF = 600
RESTORE_MAX_AGE = 6 * 3600
RATE_SAMPLE_SEC = 30      # «попередня» ставка = значення ~30с тому (тренд кольору)
VOL_BASE_SEC = 120        # база обсягу 24h для стрілки ↑/↓ (як було в «Funding — VSV»)
DB_KEY = 'funding_spring_v1'
DB_SETTINGS = 'funding_spring_settings'
ROW_KEYS = ('state', 'label', 'charge', 'bias', 'dir', 'pot_long', 'pot_short',
            'squeeze_bars', 'band', 'box_pct', 'vol_ratio', 'atr_rank',
            'fired', 'price', 'bar_t', 'parts',
            'lean', 'released', 'lean_pp', 'prob_long', 'tgt_long', 'tgt_short',
            'move_long_pct', 'move_short_pct', 'tension_long', 'tension_short',
            'phase', 'atr_peak_ratio', 'move24_pct', 'unit_r')


def _sc():
    try:
        from detection import spring_coil
        return spring_coil
    except Exception:
        import importlib.util
        import os
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spring_coil.py')
        spec = importlib.util.spec_from_file_location('_fs_spring_coil', p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def bar_t(b) -> int:
    """Час відкриття бару в СЕКУНДАХ (біржі віддають мс)."""
    try:
        t = int(float((b or {}).get('t') or 0))
    except (TypeError, ValueError):
        return 0
    return t // 1000 if t > 10 ** 12 else t


def expected_last(now: float, settle: float = SETTLE_SEC) -> int:
    """Час ВІДКРИТТЯ останнього бару, який уже мав закритись (із запасом settle)."""
    return int((now - settle) // BAR_SEC) * BAR_SEC - BAR_SEC


def closed_only(klines, now: float) -> List[Dict]:
    """Лише ЗАКРИТІ бари: живий (той, що ще не закрився) відкидається."""
    return [b for b in (klines or []) if bar_t(b) and bar_t(b) + BAR_SEC <= now]


def shape_row(rec: Dict) -> Dict:
    """Запис «Пружини» → рядок таблиці (ті самі правила, що /api/spring/state)."""
    r = dict(rec or {})
    if 'tension_long' not in r and r.get('box_hi') is not None:
        try:
            r.update(_sc().projection(r.get('price'), r.get('box_hi'), r.get('box_lo'),
                                      r.get('atr') or 0.0, r.get('pot_long'),
                                      r.get('pot_short'), r.get('fired'), r.get('charge')))
        except Exception:
            pass
    if r.get('state') == 'flat':
        r['dir'] = None
    return {k: r.get(k) for k in ROW_KEYS}
