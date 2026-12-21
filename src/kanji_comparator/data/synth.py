"""
Synthetic "handwriting" from KanjiVG strokes and from fonts.

Each synthetic writer is a set of style parameters (pen width, slant, how
sloppy the strokes are...) sampled once from its seed and reused for every
character, the way a real person keeps the same habits across characters.
On top of the style, every character gets its own random variation:

  per stroke      length change (short / overshooting strokes), low-frequency
                  wobble, hand tremor, small rotation / scale / displacement,
                  pen-pressure taper at the end
  whole glyph     smooth elastic warp, rotation, slant, aspect ratio
  rendering       round-capped strokes on a 256px canvas, optional blur,
                  then the shared normalize_glyph() down to IMG_SIZE

Fonts (Klee One, Zen Kurenaido, Yomogi...) add a different kind of variation:
real glyph designs, lightly distorted.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from kanji_comparator.data.kanjivg import VIEWBOX

CANVAS = 256
CENTER = VIEWBOX / 2.0
SCALE = CANVAS * 0.8 / VIEWBOX           # KanjiVG units -> canvas pixels


def sample_style(rng):
    """Style of one synthetic writer (KanjiVG units: the glyph box is 109 wide)."""
    return {
        'width': rng.uniform(2.2, 6.5),           # KanjiVG's own renders use 3
        'width_jitter': rng.uniform(0.0, 0.25),   # per-stroke width variation
        'taper_prob': rng.uniform(0.0, 0.7),      # strokes ending in a thin tail (harai)
        'slant': rng.normal(0.0, 0.10),           # horizontal shear
        'rotation': rng.normal(0.0, 3.0),         # degrees
        'aspect': float(np.exp(rng.normal(0.0, 0.07))),
        'wobble': rng.uniform(0.4, 2.0),          # smooth deviation along each stroke
        'tremor': rng.uniform(0.0, 0.35),         # high-frequency shake
        'stroke_shift': rng.uniform(0.5, 2.5),    # stroke placement error
        'stroke_rot': rng.uniform(1.0, 5.0),      # degrees
        'stroke_scale': rng.uniform(0.03, 0.09),
        'length_var': rng.uniform(0.0, 0.15),     # short / overshooting strokes
        'warp': rng.uniform(0.5, 4.0),            # elastic warp amplitude
        'blur': rng.uniform(0.0, 1.2),            # pixels on the 256 canvas
    }


# --- geometry ---------------------------------------------------------------------

def _arc_length(p):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _resample(p, n):
    s = _arc_length(p)
    if s[-1] < 1e-6:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)


def _rotation(deg):
    r = np.deg2rad(deg)
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])


def augment_stroke(points, style, rng):
    length = _arc_length(points)[-1]
    n = int(np.clip(length / 1.5, 8, 200))
    p = _resample(points, n)

    # Shorter start / shorter or overshooting end.
    lv = style['length_var']
    a = rng.uniform(0.0, lv * 0.5)
    b = rng.uniform(-lv, lv * 0.6)
    t = np.linspace(a, 1.0 + b, n)
    s = np.linspace(0.0, 1.0, n)
    out = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)
    over = t > 1.0
    if over.any():
        d = p[-1] - p[-2]
        d /= np.linalg.norm(d) + 1e-8
        out[over] = p[-1] + (t[over] - 1.0)[:, None] * length * d

    # Smooth wobble (2 low-frequency sine modes) + tremor (smoothed noise).
    u = np.linspace(0.0, 1.0, n)[:, None]
    for k in (1, 2):
        amp = rng.normal(0.0, style['wobble'] / k, size=2)
        out += amp * np.sin(np.pi * k * u + rng.uniform(0, 2 * np.pi, size=2))
    if style['tremor'] > 0:
        noise = rng.normal(0.0, style['tremor'], size=(n, 2))
        kernel = np.ones(5) / 5
        out += np.stack([np.convolve(noise[:, i], kernel, mode='same') for i in (0, 1)], axis=1)

    # Small rigid change of the whole stroke.
    c = out.mean(axis=0)
    m = _rotation(rng.normal(0.0, style['stroke_rot'])) * np.exp(rng.normal(0.0, style['stroke_scale']))
    out = (out - c) @ m.T + c + rng.normal(0.0, style['stroke_shift'], size=2)

    width = style['width'] * rng.uniform(1 - style['width_jitter'], 1 + style['width_jitter'])
    taper = rng.random() < style['taper_prob']
    return out, width, taper


def global_transform(strokes, style, rng):
    # Elastic warp: two random plane waves, one per axis.
    warp = []
    for _ in range(2):
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction) + 1e-8
        freq = rng.uniform(0.5, 1.5) * 2 * np.pi / VIEWBOX
        warp.append((direction, freq, rng.uniform(0, 2 * np.pi), rng.normal(0.0, style['warp'])))

    rot = _rotation(style['rotation'] + rng.normal(0.0, 1.5))
    shear = np.array([[1.0, style['slant'] + rng.normal(0.0, 0.03)], [0.0, 1.0]])
    aspect = np.diag([style['aspect'], 1.0 / style['aspect']])
    affine = rot @ shear @ aspect

    out = []
    for p in strokes:
        q = p.copy()
        for axis, (direction, freq, phase, amp) in enumerate(warp):
            q[:, axis] += amp * np.sin((p @ direction) * freq + phase)
        out.append((q - CENTER) @ affine.T + CENTER)
    return out


# --- rendering ------------------------------------------------------------------------

def _dot(draw, xy, r):
    draw.ellipse([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], fill=0)


def render_strokes(strokes, widths, tapers, blur=0.0):
    img = Image.new('L', (CANVAS, CANVAS), 255)
    draw = ImageDraw.Draw(img)
    for pts, w, taper in zip(strokes, widths, tapers):
        q = (pts - CENTER) * SCALE + CANVAS / 2
        wpx = max(w * SCALE, 1.0)
        cut = int(len(q) * 0.75) if taper and len(q) >= 8 else len(q)
        body = q[:cut]
        if len(body) >= 2:
            draw.line([tuple(x) for x in body], fill=0, width=int(round(wpx)), joint='curve')
        _dot(draw, body[0], wpx / 2)
        _dot(draw, body[-1], wpx / 2)
        if cut < len(q):                         # tapered tail: stamps of shrinking radius
            tail = _resample(q[cut - 1:], max(int(_arc_length(q[cut - 1:])[-1] / 0.7), 2))
            for i, xy in enumerate(tail):
                _dot(draw, xy, max(wpx / 2 * (1 - i / len(tail)), 0.6))
    if blur > 0.05:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return img


def synth_kanjivg(strokes, style, rng):
    """One synthetic handwritten sample (PIL image, 256px) of a KanjiVG character."""
    augmented = [augment_stroke(s, style, rng) for s in strokes]
    pts = global_transform([a[0] for a in augmented], style, rng)
    return render_strokes(pts, [a[1] for a in augmented], [a[2] for a in augmented],
                          blur=style['blur'] * rng.uniform(0.5, 1.0))


def render_font_char(ch, font_path, rng, font_index=0):
    """Glyph from a font, lightly rotated / slanted / scaled (PIL image, 256px)."""
    font = ImageFont.truetype(font_path, int(CANVAS * 0.7), index=font_index)
    img = Image.new('L', (CANVAS, CANVAS), 255)
    ImageDraw.Draw(img).text((CANVAS / 2, CANVAS / 2), ch, font=font, fill=0, anchor='mm')

    m = (_rotation(rng.normal(0.0, 3.0))
         @ np.array([[1.0, rng.normal(0.0, 0.08)], [0.0, 1.0]])
         * np.exp(rng.normal(0.0, 0.05)))
    inv = np.linalg.inv(m)                       # PIL maps output -> input
    c = np.array([CANVAS / 2, CANVAS / 2])
    off = c - inv @ c
    img = img.transform(img.size, Image.Transform.AFFINE,
                        data=(inv[0, 0], inv[0, 1], off[0], inv[1, 0], inv[1, 1], off[1]),
                        resample=Image.Resampling.BILINEAR, fillcolor=255)
    return img
