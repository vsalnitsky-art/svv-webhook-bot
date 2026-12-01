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


ATTN_TITLE = 'УВАГА'
ATTN_TEXT = 'На графіку відбуваються зміни, що потребують уваги'


def vsv_caption(side: str, sig: Dict) -> str:
    """ЧИСТА: текст під GIF / фолбек — напрямок + «зміни потребують уваги».
    02.12: рівнів (Trigger / SL) НЕ пишемо — вимога користувача."""
    L = side == 'LONG'
    return '\n'.join([
        f"<b>{'🟢 LONG' if L else '🔴 SHORT'}</b>",
        f"⚡ {ATTN_TEXT}",
    ])


# ── рендер GIF ─────────────────────────────────────────────────────────────
W, H = 640, 400
OUT_SCALE = 1.0    # 02.12: якість — без перемасштабування (640×400, не «квадратна»; у Telegram розмір у чаті той самий)
FRAMES = 60          # 60 × 70 мс ≈ 4.2с — повний оберт хвилі (безшовна петля)
FRAME_MS = 70
PAL_SAMPLES = 8      # кадрів для спільної палітри GIF
PULSES = 4           # пульсів бейджа / LIVE за петлю
# 〰 Хвиля «як на відео користувача» (01.12): плавна лінія, що біжить ліворуч,
# біла голова з ореолом, пунктир праворуч, мʼяка заливка, колір = напрямок.
WAVE_BOX = (24, 202, 616, 296)
WAVE_SS = 2          # суперсемплінг (згладжування)
WAVE_HEAD = 0.90     # голова на 90% ширини
WAVE_COL = {'LONG': (52, 224, 170), 'SHORT': (255, 74, 96)}
WAVE_HARM = ((1, .40, .3), (2, .27, 1.7), (3, .17, 4.1), (5, .09, 2.2), (7, .05, .9))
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


def _wave_y(u: float, period: float) -> float:
    """ЧИСТА: −1…+1, період `period` (петля безшовна: зсув на період = той самий кадр)."""
    return sum(a * math.sin(2 * math.pi * k * u / period + f) for k, a, f in WAVE_HARM)


class _Wave:
    """Кадри смуги-хвилі: заздалегідь градієнти, далі лише маски на кадр."""

    def __init__(self, side: str):
        from PIL import Image, ImageDraw
        x0, y0, x1, y1 = WAVE_BOX
        self.w, self.h = (x1 - x0) * WAVE_SS, (y1 - y0) * WAVE_SS
        self.col = WAVE_COL.get(side, WAVE_COL['LONG'])
        w, h, c = self.w, self.h, self.col
        self.hx = int(w * WAVE_HEAD)
        # тло: темне, індиго-відтінок у правому верхньому куті, тонкі вертикалі
        bg = Image.new('RGBA', (w, h), (9, 11, 17, 255))
        px = bg.load()
        for yy in range(0, h, 2):
            for xx in range(0, w, 2):
                t = max(0.0, (xx / w - .55) / .45) * max(0.0, 1 - yy / h * 1.3)
                v = (int(9 + 14 * t), int(11 + 12 * t), int(17 + 40 * t), 255)
                px[xx, yy] = v
                if xx + 1 < w: px[xx + 1, yy] = v
                if yy + 1 < h:
                    px[xx, yy + 1] = v
                    if xx + 1 < w: px[xx + 1, yy + 1] = v
        d = ImageDraw.Draw(bg)
        for k in range(1, 8):
            xx = int(w * k / 8)
            d.line([(xx, 0), (xx, h)], fill=(20, 24, 34, 255), width=WAVE_SS)
        self.bg = bg
        # колір лінії по горизонталі: прозоро ліворуч → колір → білий біля голови
        lg = Image.new('RGBA', (w, 1))
        for xx in range(w):
            t = xx / max(1, self.hx)
            a = int(255 * min(1.0, t / .22)) if t < 1 else 255
            m = max(0.0, (t - .62) / .38) if t <= 1 else 1.0
            rgb = tuple(int(c[i] + (255 - c[i]) * m) for i in range(3))
            lg.putpixel((xx, 0), rgb + (a,))
        self.line_col = lg.resize((w, h))
        # заливка: колір, згасає донизу і ліворуч
        fg = Image.new('RGBA', (w, h))
        fp = fg.load()
        for yy in range(0, h, 2):
            vy = max(0.0, 1 - yy / h) ** 1.3
            for xx in range(0, w, 2):
                a = int(46 * vy * min(1.0, xx / max(1, self.hx) / .5))
                for dy in (0, 1):
                    for dx in (0, 1):
                        if xx + dx < w and yy + dy < h:
                            fp[xx + dx, yy + dy] = c + (a,)
        self.fill_col = fg

    def frame(self, ph: float):
        from PIL import Image, ImageDraw, ImageFilter, ImageChops
        w, h, hx = self.w, self.h, self.hx
        per = float(hx)
        sft = ph * per
        mid, amp = h * .52, h * .30
        pts = [(xx, mid - amp * _wave_y(xx + sft, per)) for xx in range(0, hx + 1, 3 * WAVE_SS)]
        pts.append((hx, mid - amp * _wave_y(hx + sft, per)))
        hy = pts[-1][1]
        im = self.bg.copy()
        # заливка під лінією
        fm = Image.new('L', (w, h), 0)
        ImageDraw.Draw(fm).polygon(pts + [(hx, h), (0, h)], fill=255)
        fl = self.fill_col.copy()
        fl.putalpha(ImageChops.multiply(fl.getchannel('A'), fm))
        im.alpha_composite(fl)
        # ореол лінії + сама лінія
        lm = Image.new('L', (w, h), 0)
        ImageDraw.Draw(lm).line(pts, fill=255, width=int(2.6 * WAVE_SS), joint='curve')
        glow = lm.filter(ImageFilter.GaussianBlur(5 * WAVE_SS)).point(lambda v: min(255, v * 2))
        gl = self.line_col.copy()
        gl.putalpha(ImageChops.multiply(gl.getchannel('A'), glow.point(lambda v: v * 0.55)))
        im.alpha_composite(gl)
        ln = self.line_col.copy()
        ln.putalpha(ImageChops.multiply(ln.getchannel('A'), lm))
        im.alpha_composite(ln)
        d = ImageDraw.Draw(im)
        # пунктир від голови праворуч
        for xx in range(hx + 10 * WAVE_SS, w, 9 * WAVE_SS):
            d.line([(xx, hy), (xx + 4 * WAVE_SS, hy)], fill=(120, 128, 146, 150), width=WAVE_SS)
        # голова: ореол + біла крапка
        r = 5 * WAVE_SS
        hg = Image.new('L', (w, h), 0)
        ImageDraw.Draw(hg).ellipse((hx - r * 2, hy - r * 2, hx + r * 2, hy + r * 2), fill=200)
        hg = hg.filter(ImageFilter.GaussianBlur(4 * WAVE_SS))
        im.alpha_composite(Image.merge('RGBA', (*Image.new('RGB', (w, h), (255, 255, 255)).split(), hg)))
        d = ImageDraw.Draw(im)
        d.ellipse((hx - r, hy - r, hx + r, hy + r), fill=(255, 255, 255, 255))
        out = im.resize((w // WAVE_SS, h // WAVE_SS), Image.LANCZOS)
        mk = Image.new('L', out.size, 0)
        ImageDraw.Draw(mk).rounded_rectangle((0, 0, out.size[0] - 1, out.size[1] - 1), radius=12, fill=255)
        out.putalpha(mk)
        return out


def _quantize_frames(frames):
    """Якість GIF (02.12): ОДНА палітра 256 кольорів на всю анімацію (будується
    з кількох кадрів) — без «мерехтіння» кольорів між кадрами і без смуг на
    сяйві / градієнтах (раніше — власні 128 кольорів кожного кадру)."""
    from PIL import Image
    n = len(frames)
    pick = [frames[int(i * n / PAL_SAMPLES)] for i in range(min(PAL_SAMPLES, n))]
    w, h = frames[0].size
    sheet = Image.new('RGB', (w, h * len(pick)))
    for k, f in enumerate(pick):
        sheet.paste(f, (0, h * k))
    pal = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    # без дизерингу: на темному тлі він дає «шум» і вдвічі більший файл
    return [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]


def render_gif(symbol: str, side: str, sig: Dict, tf: str = '30m') -> Optional[bytes]:
    """GIF ~1.6с у стилі інфосайту: логотип VSV, монета (картинка + назва),
    напрямок і «зміни потребують уваги» (без рівнів). Немає Pillow → None (сигнал піде текстом)."""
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
        f_attn = None
        for _sz in (19, 18, 17, 16, 15):            # підгонка під ширину картки
            f_attn = _font(_sz, bold=True)
            try:
                if f_attn.getlength(ATTN_TEXT) <= W - 24 * 2 - 36:
                    break
            except Exception:
                break
        wave = _Wave('LONG' if L else 'SHORT')
        frames = []
        for i in range(FRAMES):
            ph = i / FRAMES
            pulse = .5 + .5 * math.sin(ph * PULSES * 2 * math.pi)
            fr = bg.copy().convert('RGBA')
            d = ImageDraw.Draw(fr)
            # шапка: логотип + бренд
            if logo:
                fr.alpha_composite(logo, (24, 20))
            d.text((90, 24), 'VSV', font=f_brand, fill=C_AMBER)
            d.text((90 + d.textlength('VSV ', font=f_brand), 24), 'SIGNAL', font=f_brand, fill=C_TXT)
            d.text((90, 52), 'TRADING INTELLIGENCE', font=f_tag, fill=C_DIM)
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
            sx = int(bx0 - 60 + (bx1 - bx0 + 120) * ((ph * 2) % 1.0))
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
            # 〰 хвиля кольору напрямку (як на відео)
            wx0, wy0, wx1, wy1 = WAVE_BOX
            fr.alpha_composite(wave.frame(ph), (wx0, wy0))
            d = ImageDraw.Draw(fr)
            d.rounded_rectangle((wx0, wy0, wx1 - 1, wy1 - 1), radius=12, outline=C_LINE)
            # нижній ряд (02.12): без рівнів — «зміни на графіку потребують уваги»
            y0, x0, x1 = 308, 24, W - 24
            d.rounded_rectangle((x0, y0, x1, y0 + 78), radius=12,
                                fill=tuple(int(14 + c * .10) for c in C_AMBER), outline=C_AMBER, width=2)
            d.rectangle((x0, y0 + 12, x0 + 4, y0 + 66), fill=C_AMBER)
            d.ellipse((x0 + 18, y0 + 14, x0 + 30, y0 + 26),
                      fill=C_AMBER if pulse > .35 else (90, 70, 30))
            d.text((x0 + 38, y0 + 11), ATTN_TITLE, font=f_lbl, fill=C_AMBER)
            d.text((x0 + 18, y0 + 36), ATTN_TEXT, font=f_attn, fill=C_TXT)
            img = fr.convert('RGB')
            if OUT_SCALE != 1:
                img = img.resize((int(W * OUT_SCALE), int(H * OUT_SCALE)), Image.LANCZOS)
            frames.append(img)
        frames = _quantize_frames(frames)
        out = io.BytesIO()
        frames[0].save(out, format='GIF', save_all=True, append_images=frames[1:],
                       duration=FRAME_MS, loop=0, optimize=False, disposal=1)
        return out.getvalue()
    except Exception as e:
        print(f'[VSV] gif render error: {e}')
        return None
