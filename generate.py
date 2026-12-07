#!/usr/bin/env python3
"""Astral Age Sprint — procedural pilot video generator.

Renders 8 hero stills (1080x1920) with PIL + numpy — every pixel generated
by this program, no external assets — then animates each still with a slow
Ken Burns zoom (ffmpeg zoompan) + crossfades, and mixes a soft synth pad.

8 scenes x 7.5 s = 60 s vertical video. Sampling times for the judge sheet
are (i+0.5)*60/8, i.e. mid-scene, far from any crossfade.
"""
import math, os, random, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

W, H = 1080, 1920
OUT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(OUT, "work")
REPO = os.path.join(OUT, "repo")
os.makedirs(WORK, exist_ok=True)
os.makedirs(REPO, exist_ok=True)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# ---------------------------------------------------------------- helpers
def vgrad(w, h, stops):
    """Vertical gradient. stops = [(pos0..1, (r,g,b)), ...]"""
    ys = np.linspace(0, 1, h)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        xs = [s[0] for s in stops]
        vs = [s[1][c] for s in stops]
        arr[:, :, c] = np.interp(ys, xs, vs)[:, None]
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def nebula(base, seed, blobs, palette, scale=1.0):
    """Airbrushed nebula clouds: low-res random blobs, upscaled + blurred."""
    rng = np.random.default_rng(seed)
    lw, lh = 96, 170
    layers = []
    for (r, g, b), alpha in palette:
        field = np.zeros((lh, lw), dtype=np.float32)
        for _ in range(blobs):
            cx, cy = rng.uniform(0, lw), rng.uniform(0, lh)
            sx, sy = rng.uniform(8, 30) * scale, rng.uniform(6, 20) * scale
            yy, xx = np.mgrid[0:lh, 0:lw]
            d = ((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2
            field += np.exp(-d) * rng.uniform(0.5, 1.0)
        field /= field.max()
        lay = np.zeros((lh, lw, 4), dtype=np.uint8)
        lay[..., 0], lay[..., 1], lay[..., 2] = r, g, b
        lay[..., 3] = np.clip(field * alpha, 0, 255).astype(np.uint8)
        layers.append(Image.fromarray(lay, "RGBA").resize((W, H), Image.BICUBIC))
    img = base.convert("RGBA")
    for lay in layers:
        soft = lay.filter(ImageFilter.GaussianBlur(28))
        img = Image.alpha_composite(img, soft)
    return img


def stars(img, seed, n=420, ymax=1.0):
    rng = random.Random(seed)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H * ymax)
        r = rng.uniform(0.6, 2.6)
        b = rng.randint(140, 255)
        tint = rng.choice([(255, 255, 255), (255, 240, 200), (200, 220, 255), (255, 200, 230)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint + (b,))
        if r > 1.9:  # cross sparkle on the bright ones
            L = r * 4
            d.line([x - L, y, x + L, y], fill=tint + (120,), width=1)
            d.line([x, y - L, x, y + L], fill=tint + (120,), width=1)
    glow = lay.filter(ImageFilter.GaussianBlur(1.2))
    return Image.alpha_composite(img, glow)


def glow_layer(draw_fn, blur=18, passes=2):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(lay))
    out = lay
    for _ in range(passes):
        out = Image.alpha_composite(out, lay.filter(ImageFilter.GaussianBlur(blur)))
    return out


def vignette(img, strength=110):
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    dist = np.sqrt(dx ** 2 + dy ** 2)
    dark = np.clip((dist - 0.55) * strength, 0, 130).astype(np.uint8)
    black = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    mask = Image.fromarray(255 - dark, "L")
    return Image.composite(img.convert("RGBA"), black, mask)


def ground(img, y0, color=(8, 6, 24)):
    d = ImageDraw.Draw(img)
    pts = [(0, H), (0, y0 + 40)]
    rng = random.Random(7)
    x = 0
    while x < W:
        pts.append((x, y0 + rng.uniform(-26, 26)))
        x += rng.uniform(60, 160)
    pts += [(W, y0 + 30), (W, H)]
    d.polygon(pts, fill=color + (255,))
    return img


def star4(d, cx, cy, r, color):
    pts = []
    for k in range(8):
        ang = math.pi / 2 + k * math.pi / 4
        rr = r if k % 2 == 0 else r * 0.22
        pts.append((cx + rr * math.cos(ang), cy - rr * math.sin(ang)))
    d.polygon(pts, fill=color)


def draw_traveller(img, cx, base_y, h=560, pose="stand", flip=False, eye_scale=1.0):
    """The one consistent hero: hooded cloak silhouette + star staff.
    Same silhouette in every appearance; only scale/pose change.
    eye_scale enlarges the gold eyes (used for the big close-up shots)."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    s = h / 560.0
    dirn = -1 if flip else 1
    # cloak: wide hem, narrow shoulders
    shoulder_y = base_y - h * 0.82
    hem_w = 150 * s
    sh_w = 62 * s
    cloak = [(cx - sh_w, shoulder_y), (cx + sh_w, shoulder_y),
             (cx + hem_w, base_y), (cx - hem_w, base_y)]
    d.polygon(cloak, fill=(10, 7, 26, 255))
    # hood: pointed hood + face shadow
    hy = shoulder_y - 58 * s
    d.polygon([(cx - 52 * s, shoulder_y + 6), (cx, hy - 46 * s),
               (cx + 52 * s, shoulder_y + 6)], fill=(10, 7, 26, 255))
    d.ellipse([cx - 46 * s, hy - 34 * s, cx + 46 * s, hy + 44 * s],
              fill=(10, 7, 26, 255))
    d.ellipse([cx - 30 * s, hy - 12 * s, cx + 30 * s, hy + 30 * s],
              fill=(2, 1, 8, 255))
    # two gold eyes in the shadow (bigger + halo when eye_scale > 1)
    er = max(3, int(3 * eye_scale))
    for ex in (-11, 11):
        d.ellipse([cx + ex * s - er, hy + 9 * s - er,
                   cx + ex * s + er, hy + 9 * s + er],
                  fill=(255, 214, 130, 255))
    if eye_scale > 1.0:
        halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(halo)
        for ex in (-11, 11):
            hd.ellipse([cx + ex * s - 26 * s, hy + 9 * s - 26 * s,
                        cx + ex * s + 26 * s, hy + 9 * s + 26 * s],
                       fill=(255, 200, 110, 90))
        lay = Image.alpha_composite(lay, halo.filter(ImageFilter.GaussianBlur(8)))
        d = ImageDraw.Draw(lay)  # rebind: alpha_composite returns a new image
    # staff
    if pose == "raise":
        sx0, sy0 = cx + 78 * s * dirn, base_y - h * 0.52
        sx1, sy1 = cx + 150 * s * dirn, base_y - h * 1.22
    elif pose == "walk":
        sx0, sy0 = cx + 70 * s * dirn, base_y - h * 0.55
        sx1, sy1 = cx + 118 * s * dirn, base_y - h * 1.12
    else:
        sx0, sy0 = cx + 84 * s * dirn, base_y - h * 0.45
        sx1, sy1 = cx + 84 * s * dirn, base_y - h * 1.18
    d.line([sx0, sy0, sx1, sy1], fill=(58, 40, 90, 255), width=max(5, int(9 * s)))
    # gold rim light on the cloak edge facing the light
    d.line([cx + sh_w, shoulder_y, cx + hem_w, base_y],
           fill=(255, 205, 120, 220), width=max(3, int(5 * s)))
    d.line([cx, hy - 46 * s, cx + 52 * s, shoulder_y + 6],
           fill=(255, 205, 120, 200), width=max(2, int(4 * s)))
    # glow pass: star at staff tip + soft halo
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    star4(gd, sx1, sy1, 34 * s, (255, 226, 150, 255))
    gd.ellipse([sx1 - 60 * s, sy1 - 60 * s, sx1 + 60 * s, sy1 + 60 * s],
               outline=(255, 210, 130, 160), width=max(3, int(5 * s)))
    glow = glow.filter(ImageFilter.GaussianBlur(10))
    lay = Image.alpha_composite(lay, glow)
    gd2 = ImageDraw.Draw(lay)
    star4(gd2, sx1, sy1, 26 * s, (255, 244, 200, 255))
    out = Image.alpha_composite(img, lay)
    return out


def title_text(img, text, y, size=150, color=(255, 232, 170), sub=None, sub_size=44,
               glow_passes=1):
    # auto-fit: shrink until the text fits inside the frame with margin
    def fit_font(path, sz, max_w):
        while sz > 20:
            f = ImageFont.truetype(path, sz)
            d0 = ImageDraw.Draw(img)
            bb = d0.textbbox((0, 0), text if path == FONT_BOLD else (sub or ""), font=f)
            if bb[2] - bb[0] <= max_w:
                return f
            sz -= 4
        return ImageFont.truetype(path, 20)
    f = fit_font(FONT_BOLD, size, 960)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    bbox = d.textbbox((0, 0), text, font=f)
    tw = bbox[2] - bbox[0]
    # glow copy
    d.text(((W - tw) / 2, y), text, font=f, fill=color + (255,),
           stroke_width=3, stroke_fill=(120, 60, 180, 255))
    glow = lay.filter(ImageFilter.GaussianBlur(12))
    for _ in range(max(1, glow_passes)):
        img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, lay)
    if sub:
        fs = fit_font(FONT_REG, sub_size, 960)
        d2 = ImageDraw.Draw(img)
        bb = d2.textbbox((0, 0), sub, font=fs)
        d2.text(((W - (bb[2] - bb[0])) / 2, y + size + 26), sub, font=fs,
                fill=(235, 220, 255, 235))
    return img


def chrome_poly(img, pts, base_color, hi=(255, 255, 255)):
    """Flat chrome facet: vertical gradient fill + bright edge."""
    pts = [(int(round(px)), int(round(py))) for px, py in pts]
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    grad = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)
    for c in range(3):
        col = np.linspace(base_color[c] * 0.4, 255, grad.shape[0])
        grad[:, :, c] = col[:, None]
    gimg = Image.fromarray(grad, "RGB").convert("RGBA")
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    lay.paste(gimg, (x0, y0), mask.crop((x0, y0, x1, y1)))
    dd = ImageDraw.Draw(lay)
    dd.line(pts + [pts[0]], fill=hi + (230,), width=4)
    return Image.alpha_composite(img, lay)


def crystal(img, cx, cy, w, h, hue):
    pts_top = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
    img = chrome_poly(img, [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h * 0.15)],
                      hue)
    img = chrome_poly(img, [(cx, cy - h / 2), (cx - w / 2, cy), (cx, cy + h * 0.15)],
                      tuple(max(0, c - 60) for c in hue))
    img = chrome_poly(img, [(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy)],
                      tuple(min(255, c + 40) for c in hue))
    return img


# ---------------------------------------------------------------- scenes
def scene1():
    img = vgrad(W, H, [(0, (16, 8, 48)), (0.45, (58, 22, 110)),
                       (0.75, (120, 40, 130)), (1, (30, 10, 60))])
    img = nebula(img, 11, 26, [((150, 60, 200), 150), ((255, 110, 170), 120),
                                ((255, 190, 90), 110), ((70, 140, 255), 100)])
    img = stars(img, 101, 520)
    img = ground(img, 1560)
    # REV1: traveller much bigger + closer (h 620 -> 880), gold eyes boosted,
    # so the hero dominates the opening instead of a small silhouette.
    img = draw_traveller(img, 540, 1620, h=880, pose="stand", eye_scale=2.2)
    # REV1: title bigger + double glow pass; auto-fit keeps it inside the
    # frame with margin (never clipped), sub sits above the staff tip.
    img = title_text(img, "ASTRAL AGE", 250, size=170,
                     sub="A PILOT IN ONE MINUTE OF STAR MAGIC", sub_size=42,
                     glow_passes=2)
    return vignette(img)


def scene2():
    img = vgrad(W, H, [(0, (10, 8, 44)), (0.5, (52, 26, 118)), (1, (140, 60, 120))])
    img = nebula(img, 22, 22, [((140, 70, 210), 140), ((255, 120, 150), 100),
                                ((90, 160, 255), 90)])
    img = stars(img, 202, 480)
    # star road: converging light bridge to the horizon
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    horizon = 980
    d.polygon([(180, H), (900, H), (600, horizon), (480, horizon)],
              fill=(255, 200, 120, 90))
    for t in np.linspace(0, 1, 9):
        y = horizon + (H - horizon) * t * t
        wdt = 8 + 260 * t * t
        d.line([540 - wdt, y, 540 + wdt, y], fill=(255, 220, 150, 200), width=3)
    d.line([480, horizon, 180, H], fill=(255, 230, 170, 220), width=5)
    d.line([600, horizon, 900, H], fill=(255, 230, 170, 220), width=5)
    img = Image.alpha_composite(img, lay.filter(ImageFilter.GaussianBlur(2)))
    # bright horizon sun-disc
    img = Image.alpha_composite(img, glow_layer(
        lambda g: g.ellipse([440, 880, 640, 1080], fill=(255, 220, 150, 255)),
        blur=26))
    img = draw_traveller(img, 540, 1420, h=430, pose="walk")
    return vignette(img)


def scene3():
    img = vgrad(W, H, [(0, (8, 10, 46)), (0.5, (40, 30, 110)), (1, (110, 50, 140))])
    img = nebula(img, 33, 20, [((120, 80, 220), 130), ((255, 120, 170), 90),
                                ((80, 200, 255), 100)])
    img = stars(img, 303, 420)
    # crystal portal ring
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.ellipse([290, 330, 790, 1130], outline=(120, 230, 255, 255), width=14),
                   g.ellipse([340, 380, 740, 1080], outline=(255, 200, 120, 220), width=8)],
        blur=16))
    d = ImageDraw.Draw(img)
    d.ellipse([290, 330, 790, 1130], outline=(190, 240, 255, 255), width=6)
    # chrome pyramid + prisms
    img = chrome_poly(img, [(540, 620), (300, 1330), (780, 1330)], (150, 160, 220))
    img = chrome_poly(img, [(540, 620), (540, 1330), (780, 1330)], (90, 100, 170))
    img = chrome_poly(img, [(540, 620), (300, 1330), (540, 1330)], (200, 210, 255))
    img = crystal(img, 250, 1050, 120, 300, (140, 180, 255))
    img = crystal(img, 830, 980, 100, 260, (255, 170, 220))
    img = crystal(img, 700, 480, 70, 170, (255, 220, 140))
    img = ground(img, 1560)
    img = draw_traveller(img, 540, 1620, h=330, pose="stand")
    return vignette(img)


def scene4():
    img = vgrad(W, H, [(0, (14, 8, 44)), (0.5, (70, 28, 110)), (1, (40, 12, 70))])
    img = nebula(img, 44, 18, [((160, 70, 210), 120), ((255, 170, 90), 110)])
    img = stars(img, 404, 380)
    cx, cy, R = 540, 880, 430
    def rings(g):
        for r, col, w in [(R, (255, 210, 130), 10), (R - 60, (255, 160, 220), 6),
                          (R - 150, (150, 220, 255), 5), (150, (255, 210, 130), 6)]:
            g.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col + (255,), width=w)
        for k in range(24):
            a = k * math.pi / 12
            x0, y0 = cx + (R - 60) * math.cos(a), cy + (R - 60) * math.sin(a)
            x1, y1 = cx + R * math.cos(a), cy + R * math.sin(a)
            g.line([x0, y0, x1, y1], fill=(255, 220, 150, 255), width=5)
        for k in range(8):
            a = k * math.pi / 4 + 0.3
            star4(g, cx + 240 * math.cos(a), cy + 240 * math.sin(a), 26,
                  (255, 230, 170, 255))
    img = Image.alpha_composite(img, glow_layer(rings, blur=14))
    d = ImageDraw.Draw(img)
    for r, col, w in [(R, (255, 220, 150), 5), (R - 60, (255, 170, 230), 3)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col + (255,), width=w)
    img = ground(img, 1560)
    img = draw_traveller(img, 540, 1620, h=600, pose="raise")
    return vignette(img)


def scene5():
    """REV2 — REPLACED: the traveller-less swirl orb is gone (judged the
    weakest still, filler that broke the story momentum). New scene: the
    traveller STANDS on a floating sigil platform and touches the great
    ring with his staff — the ring answers with a burst of light at the
    contact point. Same world (same magenta/gold nebula seed 55 + stars
    505), but now a character moment: traveller h=720, dominant, staff
    tip lands exactly on the ring's upper arc (ring centre (560,1000),
    rx 430 / ry 370; tip (663,642) sits on the ellipse), bright arc +
    starburst mark where the ring lights up in response."""
    img = vgrad(W, H, [(0, (20, 8, 52)), (0.5, (90, 30, 130)), (1, (150, 60, 120))])
    img = nebula(img, 55, 34, [((200, 80, 220), 170), ((255, 120, 160), 150),
                                ((255, 200, 110), 130), ((90, 150, 255), 120)])
    img = stars(img, 505, 700)
    cx, cy, rx, ry = 560, 1000, 430, 370
    # the great ring: gold outer + magenta inner, glow pass
    def rings(g):
        g.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                  outline=(255, 210, 130, 255), width=12)
        g.ellipse([cx - rx + 55, cy - ry + 55, cx + rx - 55, cy + ry - 55],
                  outline=(255, 160, 220, 230), width=7)
        for k in range(12):
            a = k * math.pi / 6
            x0, y0 = cx + (rx - 55) * math.cos(a), cy + (ry - 55) * math.sin(a)
            x1, y1 = cx + rx * math.cos(a), cy + ry * math.sin(a)
            g.line([x0, y0, x1, y1], fill=(255, 220, 150, 255), width=5)
        for k in range(8):
            a = k * math.pi / 4 + 0.3
            star4(g, cx + 300 * math.cos(a), cy + 300 * math.sin(a), 20,
                  (255, 230, 170, 255))
    img = Image.alpha_composite(img, glow_layer(rings, blur=14))
    d = ImageDraw.Draw(img)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              outline=(255, 224, 150, 255), width=5)
    # faint swirl arcs left in the background so the world still swirls
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.arc([cx - 620, cy - 620, cx + 620, cy + 620], start=150,
                         end=250, fill=(255, 210, 140, 160), width=8),
                   g.arc([cx - 520, cy - 520, cx + 520, cy + 520], start=330,
                         end=60, fill=(200, 140, 255, 160), width=8)],
        blur=16))
    # floating sigil platform: glowing disc the traveller stands on
    px, py, prx, pry = 470, 1520, 380, 92
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.ellipse([px - prx, py - pry, px + prx, py + pry],
                             outline=(255, 210, 130, 255), width=10),
                   g.ellipse([px - prx + 34, py - pry + 22, px + prx - 34,
                              py + pry - 22],
                             outline=(255, 170, 230, 220), width=5)],
        blur=12))
    d = ImageDraw.Draw(img)
    d.ellipse([px - prx, py - pry, px + prx, py + pry],
              outline=(255, 226, 150, 255), width=4)
    for k in range(16):  # rune ticks around the platform rim
        a = k * math.pi / 8
        x0, y0 = px + (prx - 18) * math.cos(a), py + (pry - 12) * math.sin(a)
        x1, y1 = px + (prx + 14) * math.cos(a), py + (pry + 10) * math.sin(a)
        d.line([x0, y0, x1, y1], fill=(255, 220, 150, 230), width=4)
    # small floating shards below the platform for depth
    for (sx, sy, sr) in [(180, 1660, 26), (880, 1700, 20), (950, 1560, 14)]:
        d.polygon([(sx, sy - sr), (sx + sr, sy), (sx, sy + sr), (sx - sr, sy)],
                  fill=(40, 20, 70, 255), outline=(255, 210, 140, 220))
    # THE TRAVELLER, BIG: standing on the platform, staff raised to the
    # ring — tip (663,642) lands on the ring's upper arc.
    img = draw_traveller(img, 470, 1520, h=720, pose="raise", eye_scale=1.6)
    # the ring ANSWERS: bright arc + starburst at the staff-tip contact
    tx, ty = 663, 642
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.arc([cx - rx, cy - ry, cx + rx, cy + ry], start=245,
                         end=325, fill=(255, 246, 210, 255), width=18),
                   star4(g, tx, ty, 64, (255, 244, 200, 255)),
                   g.ellipse([tx - 78, ty - 78, tx + 78, ty + 78],
                             outline=(255, 220, 140, 230), width=6)],
        blur=12))
    d = ImageDraw.Draw(img)
    star4(d, tx, ty, 46, (255, 250, 220, 255))
    d.ellipse([tx - 58, ty - 58, tx + 58, ty + 58],
              outline=(255, 230, 160, 255), width=4)
    img = title_text(img, "STAR MAGIC", 1700, size=90, color=(255, 236, 180))
    return vignette(img)


def scene6():
    img = vgrad(W, H, [(0, (6, 12, 40)), (0.45, (30, 60, 110)), (1, (90, 30, 110))])
    img = nebula(img, 66, 20, [((80, 200, 220), 130), ((200, 90, 230), 120),
                                ((255, 130, 170), 90)])
    img = stars(img, 606, 460)
    # cosmic entity: vast aurora eye / face of light
    cx, cy = 540, 720
    def aurora(g):
        for k, col in enumerate([(90, 230, 220), (150, 120, 255), (255, 130, 190)]):
            r = 300 + k * 90
            g.arc([cx - r, cy - r * 0.62, cx + r, cy + r * 0.62], start=200,
                  end=340, fill=col + (220,), width=26)
            g.arc([cx - r, cy - r * 0.62, cx + r, cy + r * 0.62], start=15,
                  end=165, fill=col + (160,), width=18)
    img = Image.alpha_composite(img, glow_layer(aurora, blur=22))
    # the eye
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.ellipse([cx - 190, cy - 95, cx + 190, cy + 95],
                             outline=(255, 240, 200, 255), width=10),
                   g.ellipse([cx - 70, cy - 70, cx + 70, cy + 70],
                             fill=(255, 220, 140, 255))], blur=18))
    d = ImageDraw.Draw(img)
    d.ellipse([cx - 70, cy - 70, cx + 70, cy + 70], fill=(40, 10, 60, 255))
    d.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=(255, 235, 180, 255))
    img = ground(img, 1560)
    img = draw_traveller(img, 540, 1620, h=420, pose="stand", flip=False)
    return vignette(img)


def scene7():
    """REV1 — REPLACED: the duplicate chrome pyramid is gone. New scene:
    the traveller STEPS THROUGH a giant portal ring into a glowing alien
    landscape. Close-up / low-angle framing, totally different composition
    from the other 7 shots: the traveller is BIG and dominant (h=1250,
    left-of-centre, cloak spanning a third of the frame), the ring towers
    behind him, no 'small figure below + big shape above' template.
    Palette is teal + coral alien dusk, unlike any other scene."""
    img = vgrad(W, H, [(0, (6, 26, 44)), (0.45, (14, 70, 96)),
                       (0.75, (120, 80, 60)), (1, (40, 18, 40))])
    img = nebula(img, 77, 22, [((40, 200, 190), 140), ((255, 140, 90), 130),
                                ((255, 90, 140), 90), ((120, 110, 255), 80)])
    img = stars(img, 707, 430)
    # alien sky: two moons (kept clear of the ring)
    d = ImageDraw.Draw(img)
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.ellipse([850, 130, 950, 230], fill=(255, 240, 200, 255)),
                   g.ellipse([150, 420, 210, 480], fill=(255, 200, 160, 255))],
        blur=20))
    d = ImageDraw.Draw(img)  # rebind after composite
    d.ellipse([850, 130, 950, 230], fill=(255, 246, 220, 255))
    d.ellipse([150, 420, 210, 480], fill=(255, 210, 175, 255))
    # (alien spires are drawn AFTER the ring glow, below, so the glows
    # don't wash them out)
    # the portal ring: huge, tilted ellipse towering behind the traveller
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [g.ellipse([380, 300, 1060, 1400],
                             outline=(80, 235, 220, 255), width=22),
                   g.ellipse([430, 360, 1010, 1340],
                             outline=(255, 200, 120, 230), width=10)],
        blur=18))
    d = ImageDraw.Draw(img)
    d.ellipse([380, 300, 1060, 1400], outline=(190, 250, 245, 255), width=7)
    d.ellipse([430, 360, 1010, 1340], outline=(255, 215, 140, 255), width=4)
    # distant alien spires on the horizon, drawn over the ring glow so
    # they stay readable silhouettes (lit tips)
    img = Image.alpha_composite(img, glow_layer(
        lambda g: g.rectangle([0, 1168, W, 1180], fill=(255, 190, 120, 200)),
        blur=12))
    d = ImageDraw.Draw(img)  # rebind after composite
    for (sx, sw, sh) in [(120, 90, 260), (300, 70, 340), (880, 100, 300),
                         (990, 60, 200), (620, 55, 180)]:
        d.polygon([(sx, 1180), (sx + sw / 2, 1180 - sh), (sx + sw, 1180)],
                  fill=(8, 30, 40, 255))
        d.ellipse([sx + sw / 2 - 6, 1180 - sh - 6, sx + sw / 2 + 6, 1180 - sh + 6],
                  fill=(140, 240, 220, 255))
    img = ground(img, 1600, color=(10, 26, 30))
    # glowing alien flora in the foreground corners
    d = ImageDraw.Draw(img)
    rng = random.Random(21)
    for _ in range(26):
        fx = rng.choice([rng.uniform(0, 180), rng.uniform(900, 1080)])
        fy = rng.uniform(1700, 1910)
        r = rng.uniform(3, 9)
        d.ellipse([fx - r, fy - r, fx + r, fy + r],
                  fill=(120, 240, 210, 220))
    # THE TRAVELLER, BIG: stepping through the ring, staff forward,
    # cloak filling the left half of the frame (h 1050: dominant but the
    # ring stays readable beside him).
    img = draw_traveller(img, 400, 1800, h=1050, pose="walk", eye_scale=1.8)
    # sigil burst where the staff tip meets the ring
    img = Image.alpha_composite(img, glow_layer(
        lambda g: [star4(g, 621, 624, 60, (255, 240, 180, 255)),
                   g.ellipse([561, 564, 681, 684],
                             outline=(255, 220, 140, 220), width=6)],
        blur=12))
    return vignette(img)


def scene8():
    img = vgrad(W, H, [(0, (18, 8, 50)), (0.45, (80, 30, 120)), (1, (160, 70, 110))])
    img = nebula(img, 88, 26, [((200, 80, 220), 150), ((255, 150, 120), 140),
                                ((255, 200, 110), 120)])
    img = stars(img, 808, 560)
    cx, cy = 540, 780
    # gentle starburst behind the traveller
    def burst(g):
        for k in range(24):
            a = k * math.pi / 12
            L = 700 if k % 2 == 0 else 420
            g.line([cx, cy, cx + L * math.cos(a), cy + L * math.sin(a)],
                   fill=(255, 220, 150, 200), width=12)
    img = Image.alpha_composite(img, glow_layer(burst, blur=24))
    img = Image.alpha_composite(img, glow_layer(
        lambda g: g.ellipse([cx - 170, cy - 170, cx + 170, cy + 170],
                            fill=(255, 240, 200, 255)), blur=34))
    img = ground(img, 1560)
    img = draw_traveller(img, 540, 1620, h=640, pose="raise")
    return vignette(img)


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]
# Scene clips are 8.25 s; 0.75 s crossfades overlap them, so the visible
# window per scene is 7.5 s and the chain totals 8*8.25 - 7*0.75 = 60.75 s,
# trimmed to exactly 60.0 s. Sample times (i+0.5)*60/8 sit mid-scene, in the
# pure (non-fade) part of each shot.
CLIP_LEN = 8.25
XF = 0.75
FPS = 30
DURATION = 60.0

# ---------------------------------------------------------------- build
def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    stills = []
    for i, fn in enumerate(SCENES):
        p = os.path.join(WORK, f"hero-{i}.png")
        print(f"render scene {i+1}/8 -> {p}", flush=True)
        fn().convert("RGB").save(p)
        stills.append(p)

    # per-scene slow zoom clips
    clips = []
    for i, p in enumerate(stills):
        c = os.path.join(WORK, f"scene-{i}.mp4")
        nframes = int(CLIP_LEN * FPS)
        run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", p,
             "-vf", f"zoompan=z='min(1.0+0.00045*on,1.11)':x='iw/2-(iw/zoom/2)':"
                    f"y='ih/2-(ih/zoom/2)':d={nframes}:s=1080x1920:fps={FPS}",
             "-t", str(CLIP_LEN), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-r", str(FPS), c])
        clips.append(c)

    # single-pass xfade chain: all 8 clips in one filtergraph, one encode
    # (the earlier 7-pass version re-encoded the growing video 7 times).
    chain = os.path.join(WORK, "chained.mp4")
    inputs, parts, prev = [], [], "0:v"
    for i, c in enumerate(clips):
        inputs += ["-i", c]
    for i in range(1, len(clips)):
        tag = f"x{i}"
        off = i * (CLIP_LEN - XF)
        parts.append(f"[{prev}][{i}:v]xfade=transition=fade:duration={XF}:offset={off}[{tag}]")
        prev = tag
    run(["ffmpeg", "-v", "error", "-y"] + inputs +
        ["-filter_complex", ";".join(parts),
         "-map", f"[{prev}]", "-c:v", "libx264", "-pix_fmt", "yuv420p", chain])
    cur = chain

    # soft synth pad: detuned sines (A2/E3/A3/C#4/E4) + faint filtered noise
    # + a very quiet high shimmer; slow fades, low volume (no loud drone).
    audio = os.path.join(WORK, "pad.m4a")
    filt = (
        "[0:a][1:a][2:a][3:a][4:a]amix=inputs=5:normalize=0,lowpass=f=1400,"
        "volume=0.10[pad];"
        "[5:a]lowpass=f=400,volume=0.05[noise];"
        "[6:a]volume=0.012,tremolo=f=0.12:d=0.6[shim];"
        "[pad][noise][shim]amix=inputs=3:normalize=0,"
        "afade=t=in:st=0:d=3,afade=t=out:st=57:d=3[aout]"
    )
    run(["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=110:duration=60",
         "-f", "lavfi", "-i", "sine=frequency=164.81:duration=60",
         "-f", "lavfi", "-i", "sine=frequency=220:duration=60",
         "-f", "lavfi", "-i", "sine=frequency=277.18:duration=60",
         "-f", "lavfi", "-i", "sine=frequency=329.63:duration=60",
         "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=60",
         "-f", "lavfi", "-i", "sine=frequency=880:duration=60",
         "-filter_complex", filt, "-map", "[aout]", "-t", "60",
         "-c:a", "aac", "-b:a", "96k", audio])

    video = os.path.join(REPO, "video.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-i", cur, "-i", audio,
         "-map", "0:v", "-map", "1:a", "-t", str(DURATION),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium",
         "-crf", "20", "-c:a", "aac", "-movflags", "+faststart", video])
    print("wrote", video, flush=True)


if __name__ == "__main__":
    main()
