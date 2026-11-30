"""🔷 ФІРМОВИЙ СИГНАЛ VSV — GIF-анімація в Telegram (вимога 01.12).

Дослівно: «Створи фірмовий сигнал VSV із GIF анімацією для телеграм, він буде
стосуватись на даний момент лише BTC… Візьми за основу сигнал SBR 30m, а саме
SCORE має бути чітко 100%. В сигнал пиши лише напрямок, Trigger, SL. Додай до
анімації картинку самої монети і назву у стилі інфосайту. Тумблер сигналу
розмісти поруч із будильником.»

- Джерело — ТОЙ САМИЙ рушій 🔔 SBR (`sbr_signals.SbrEngine`): свіжий сигнал на
  щойно закритому барі `tf` (деф. 30m) монети `symbol` (деф. BTCUSDT) зі
  Score ≥ `min_score` (деф. 100 — «чітко 100%»). Свого розрахунку немає.
- Налаштування живуть у `sbr_settings` (`vsv_on`, `vsv_symbol`, `vsv_tf`,
  `vsv_min_score`) — монета / TF / поріг уже ключі, UI поки лише тумблер.
- ЧИСТІ: `vsv_cfg`, `vsv_pick`, `vsv_caption`. Рендер — `render_gif` (Pillow);
  немає Pillow / шрифтів → None, і сигнал іде звичайним текстом (не мовчить).
- Шле ЛИШЕ повідомлення — нічого не відкриває (тест-замок).
"""
from __future__ import annotations

import io
import math
import os
from typing import Dict, List, Optional, Tuple

VSV_DEFAULTS = {
    'vsv_on': True,
    'vsv_symbol': 'BTCUSDT',
    'vsv_tf': '30m',
    'vsv_min_score': 100.0,
}
SCORE_EPS = 1e-6
TF_LABEL = {'15m': '15M', '30m': '30M', '45m': '45M', '1h': '1H', '4h': '4H', '1d': '1D'}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGO_PATH = os.path.join(_ROOT, 'infosite', 'img', 'logo.png')
_FONT_DIRS = ('/usr/share/fonts/truetype/dejavu', '/usr/share/fonts/dejavu',
              '/usr/share/fonts/TTF', os.path.join(_ROOT, 'static', 'fonts'))


def vsv_cfg(settings: Optional[Dict]) -> Dict:
    """ЧИСТА: нормалізовані налаштування сигналу VSV."""
    s = dict(settings or {})
    sym = str(s.get('vsv_symbol') or VSV_DEFAULTS['vsv_symbol']).upper().strip()
    if sym and not sym.endswith('USDT'):
        sym += 'USDT'
    tf = str(s.get('vsv_tf') or VSV_DEFAULTS['vsv_tf']).lower()
    if tf not in TF_LABEL:
        tf = VSV_DEFAULTS['vsv_tf']
    try:
        ms = float(s.get('vsv_min_score', VSV_DEFAULTS['vsv_min_score']))
    except (TypeError, ValueError):
        ms = VSV_DEFAULTS['vsv_min_score']
    ms = max(0.0, min(100.0, ms))
    on = s.get('vsv_on', VSV_DEFAULTS['vsv_on'])
    return {'vsv_on': bool(on), 'vsv_symbol': sym, 'vsv_tf': tf, 'vsv_min_score': ms}


def vsv_pick(settings, symbol: str, items: List[tuple]) -> Optional[Tuple[str, Dict]]:
    """ЧИСТА: (tf, сигнал) для фірмового сигналу або None.
    Монета = `vsv_symbol`, TF = `vsv_tf`, Score ≥ `vsv_min_score` (100 = рівно 100%)."""
    c = vsv_cfg(settings)
    if not c['vsv_on'] or str(symbol or '').upper() != c['vsv_symbol']:
        return None
    for tf, sig in items or []:
        if tf != c['vsv_tf'] or not isinstance(sig, dict):
            continue
        try:
            sc = float(sig.get('score'))
        except (TypeError, ValueError):
            continue
        if sc + SCORE_EPS >= c['vsv_min_score'] and sig.get('side') in ('LONG', 'SHORT'):
            return tf, sig
    return None


def _fmt(p) -> str:
    try:
        v = float(p)
    except (TypeError, ValueError):
        return '—'
    if v >= 1000:
        return f'{v:,.2f}'
    if v >= 1:
        return f'{v:.4f}'.rstrip('0').rstrip('.') if v < 10 else f'{v:.2f}'
    return f'{v:.6f}'.rstrip('0').rstrip('.')


def vsv_caption(side: str, sig: Dict) -> str:
    """ЧИСТА: текст під GIF — ЛИШЕ напрямок, Trigger, SL (вимога 01.12)."""
    L = side == 'LONG'
    return '\n'.join([
        f"<b>{'🟢 LONG' if L else '🔴 SHORT'}</b>",
        f"🎯 Trigger: <code>{_fmt(sig.get('trigger'))}</code>",
        f"🛑 SL: <code>{_fmt(sig.get('sl'))}</code>",
    ])


# ── рендер GIF ─────────────────────────────────────────────────────────────
W, H = 640, 360
FRAMES = 18
FRAME_MS = 90
C_BG0 = (8, 10, 15)
C_BG1 = (22, 27, 38)
C_LINE = (44, 50, 64)
C_TXT = (232, 235, 242)
C_DIM = (150, 157, 172)
C_LONG = (34, 214, 134)
C_SHORT = (247, 72, 84)
C_AMBER = (245, 184, 61)
COIN_COLORS = {'BTC': (247, 147, 26), 'ETH': (98, 126, 234), 'SOL': (153, 69, 255),
               'XRP': (35, 41, 47), 'BNB': (243, 186, 47), 'DOGE': (194, 166, 51)}
COIN_GLYPH = {'ETH': 'Ξ'}


def _font(size: int, bold=False, mono=False):
    from PIL import ImageFont
    names = (['DejaVuSansMono-Bold.ttf', 'DejaVuSansMono.ttf'] if mono else
             (['DejaVuSans-Bold.ttf'] if bold else ['DejaVuSans.ttf']))
    for d in _FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _base(sym: str):
    s = str(sym or '').upper()
    for q in ('USDT', 'USDC', 'USD'):
        if s.endswith(q) and len(s) > len(q):
            return s[:-len(q)], q
    return s, ''


def _coin_icon(base: str, size: int):
    """Монета у стилі інфосайту: кольорове коло + знак монети."""
    from PIL import Image, ImageDraw
    k = 4
    big = Image.new('RGBA', (size * k, size * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    col = COIN_COLORS.get(base, (110, 140, 220))
    d.ellipse((0, 0, size * k - 1, size * k - 1), fill=col + (255,))
    d.ellipse((size * k * .06, size * k * .06, size * k * .94, size * k * .94),
              outline=(255, 255, 255, 60), width=max(2, size * k // 40))
    S = size * k
    if base == 'BTC':
        # ₿ малюємо самі: у DejaVu знака немає (була б «порожня рамка»).
        lay = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        f = _font(int(S * .56), bold=True)
        bb = ld.textbbox((0, 0), 'B', font=f)
        tx = (S - (bb[2] - bb[0])) / 2 - bb[0]
        ty = (S - (bb[3] - bb[1])) / 2 - bb[1]
        ld.text((tx, ty), 'B', font=f, fill=(255, 255, 255, 255))
        w = max(4, S // 22)
        top, bot = ty + bb[1], ty + bb[3]
        for xr in (.40, .53):
            x = tx + bb[0] + (bb[2] - bb[0]) * xr
            ld.rectangle((x, top - S * .07, x + w, top + 2), fill=(255, 255, 255, 255))
            ld.rectangle((x, bot - 2, x + w, bot + S * .07), fill=(255, 255, 255, 255))
        big.alpha_composite(lay.rotate(-14, resample=Image.BICUBIC))
    else:
        glyph = COIN_GLYPH.get(base, base[:1] or '?')
        f = _font(int(S * .58), bold=True)
        bb = d.textbbox((0, 0), glyph, font=f)
        if f.getmask(glyph).getbbox() is None or glyph == '\u20bf':
            glyph = base[:1] or '?'
            bb = d.textbbox((0, 0), glyph, font=f)
        d.text(((S - (bb[2] - bb[0])) / 2 - bb[0], (S - (bb[3] - bb[1])) / 2 - bb[1]),
               glyph, font=f, fill=(255, 255, 255, 255))
    return big.resize((size, size), Image.LANCZOS)


def _logo(size: int):
    from PIL import Image, ImageDraw
    try:
        im = Image.open(LOGO_PATH).convert('RGBA').resize((size, size), Image.LANCZOS)
    except Exception:
        return None
    m = Image.new('L', (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size - 1, size - 1), radius=size // 5, fill=255)
    im.putalpha(m)
    return im


def _bg():
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), C_BG0)
    d = ImageDraw.Draw(im)
    for y in range(H):
        t = y / (H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(C_BG1[i] * (1 - t) + C_BG0[i] * t) for i in range(3)))
    for x in range(0, W, 40):
        d.line([(x, 0), (x, H)], fill=(18, 22, 31))
    for y in range(0, H, 40):
        d.line([(0, y), (W, y)], fill=(18, 22, 31))
    return im


def _glow(color, r, alpha):
    from PIL import Image, ImageDraw, ImageFilter
    g = Image.new('RGBA', (r * 4, r * 4), (0, 0, 0, 0))
    ImageDraw.Draw(g).ellipse((r, r, r * 3, r * 3), fill=color + (int(alpha),))
    return g.filter(ImageFilter.GaussianBlur(r * .45))


def render_gif(symbol: str, side: str, sig: Dict, tf: str = '30m') -> Optional[bytes]:
    """GIF ~1.6с у стилі інфосайту: логотип VSV, монета (картинка + назва),
    напрямок, Trigger, SL. Немає Pillow → None (сигнал піде текстом)."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    try:
        base, quote = _base(symbol)
        L = side == 'LONG'
        dc = C_LONG if L else C_SHORT
        bg = _bg()
        coin = _coin_icon(base, 92)
        logo = _logo(54)
        f_brand = _font(22, bold=True)
        f_tag = _font(13, bold=True)
        f_sym = _font(44, bold=True)
        f_q = _font(18, bold=True)
        f_dir = _font(40, bold=True)
        f_lbl = _font(13, bold=True)
        f_val = _font(26, mono=True)
        frames = []
        for i in range(FRAMES):
            ph = i / FRAMES
            pulse = .5 + .5 * math.sin(ph * 2 * math.pi)
            fr = bg.copy().convert('RGBA')
            d = ImageDraw.Draw(fr)
            # шапка: логотип + бренд
            if logo:
                fr.alpha_composite(logo, (24, 20))
            d.text((90, 24), 'VSV', font=f_brand, fill=C_AMBER)
            d.text((90 + d.textlength('VSV ', font=f_brand), 24), 'SIGNAL', font=f_brand, fill=C_TXT)
            d.text((90, 52), f'SBR · {TF_LABEL.get(tf, tf.upper())} · SCORE 100%', font=f_tag, fill=C_DIM)
            # бейдж «живий» праворуч зверху
            lx = W - 112
            d.rounded_rectangle((lx, 26, lx + 88, 50), radius=12, outline=C_LINE, fill=(16, 20, 28))
            d.ellipse((lx + 12, 33, lx + 22, 43), fill=dc if pulse > .35 else (60, 66, 80))
            d.text((lx + 30, 30), 'LIVE', font=f_tag, fill=C_TXT)
            # монета з ореолом
            cx, cy = 74, 150
            fr.alpha_composite(_glow(COIN_COLORS.get(base, (110, 140, 220)), 46, 70 + 70 * pulse), (cx - 92, cy - 92))
            fr.alpha_composite(coin, (cx - 46, cy - 46))
            d = ImageDraw.Draw(fr)
            d.text((136, 116), base, font=f_sym, fill=C_TXT)
            d.text((136 + d.textlength(base + ' ', font=f_sym) - 6, 138), quote, font=f_q, fill=C_DIM)
            d.text((138, 172), 'PERPETUAL · BYBIT', font=f_tag, fill=C_DIM)
            # напрямок — бейдж із пульсом і відблиском
            bx0, by0, bx1, by1 = 392, 112, 616, 188
            fr.alpha_composite(_glow(dc, 70, 40 + 60 * pulse), (int((bx0 + bx1) / 2 - 140), int((by0 + by1) / 2 - 140)))
            d = ImageDraw.Draw(fr)
            d.rounded_rectangle((bx0, by0, bx1, by1), radius=16,
                                fill=tuple(int(c * .22) for c in dc), outline=dc, width=3)
            sh = Image.new('RGBA', fr.size, (0, 0, 0, 0))
            sx = int(bx0 - 60 + (bx1 - bx0 + 120) * ph)
            ImageDraw.Draw(sh).polygon([(sx, by0), (sx + 26, by0), (sx - 4, by1), (sx - 30, by1)],
                                       fill=(255, 255, 255, 38))
            m = Image.new('L', fr.size, 0)
            ImageDraw.Draw(m).rounded_rectangle((bx0 + 3, by0 + 3, bx1 - 3, by1 - 3), radius=14, fill=255)
            fr.paste(sh, (0, 0), Image.composite(sh, Image.new('RGBA', fr.size), m))
            d = ImageDraw.Draw(fr)
            txt = ('▲ LONG' if L else '▼ SHORT')
            tw = d.textlength(txt, font=f_dir)
            off = int(-4 * pulse) if L else int(4 * pulse)
            d.text(((bx0 + bx1 - tw) / 2, (by0 + by1) / 2 - 24 + off), txt, font=f_dir, fill=dc)
            # нижній ряд: Trigger · SL
            y0 = 236
            d.line([(24, y0 - 14), (W - 24, y0 - 14)], fill=C_LINE)
            for k, (lbl, val, col) in enumerate((('TRIGGER', sig.get('trigger'), C_AMBER),
                                                 ('STOP LOSS', sig.get('sl'), C_SHORT))):
                x = 24 + k * 304
                d.rounded_rectangle((x, y0, x + 288, y0 + 88), radius=12, fill=(14, 18, 26), outline=C_LINE)
                d.rectangle((x, y0 + 14, x + 3, y0 + 74), fill=col)
                d.text((x + 18, y0 + 14), lbl, font=f_lbl, fill=C_DIM)
                d.text((x + 18, y0 + 38), _fmt(val), font=f_val, fill=C_TXT)
            frames.append(fr.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=96))
        out = io.BytesIO()
        frames[0].save(out, format='GIF', save_all=True, append_images=frames[1:],
                       duration=FRAME_MS, loop=0, optimize=True, disposal=2)
        return out.getvalue()
    except Exception as e:
        print(f'[VSV] gif render error: {e}')
        return None
