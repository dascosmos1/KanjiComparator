"""
Shared glyph normalization.

Every image that reaches the model (KanjiVG references, font renders, ETL
handwriting, user input in evaluate.py) goes through `normalize_glyph`, so all
sources end up in the same domain:

  * black strokes (0) on a white background (255), whatever the input polarity
  * background noise removed, ink contrast stretched
  * cropped to the glyph's bounding box and centred on a square canvas
    (aspect ratio preserved) with a small margin
"""
import numpy as np
from PIL import Image


def _to_gray_array(image):
    if isinstance(image, np.ndarray):
        return image.astype(np.uint8, copy=False)
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        # Transparent PNGs (e.g. some SVG renders): composite onto white first.
        rgba = image.convert('RGBA')
        background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    return np.asarray(image.convert('L'), dtype=np.uint8)


def otsu_threshold(values):
    """Otsu threshold of a uint8 array."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    return float(np.argmax(sigma_b))


def _drop_isolated_pixels(mask):
    """Remove mask pixels with fewer than 2 of their 8 neighbours set (scan specks)."""
    padded = np.pad(mask, 1).astype(np.uint8)
    h, w = mask.shape
    neighbours = sum(
        padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
    )
    return mask & (neighbours >= 2)


def normalize_glyph(image, size=64, margin=0.08):
    """Return a `size`x`size` uint8 array: black glyph on white, cropped and centred."""
    a = _to_gray_array(image)

    # Polarity: the border is (almost always) background.
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    ink = a if np.median(border) < 128 else 255 - a   # ink: high where there is a stroke

    t = otsu_threshold(ink)
    mask = _drop_isolated_pixels(ink > t)
    if not mask.any():
        return np.full((size, size), 255, dtype=np.uint8)

    ys, xs = np.nonzero(mask)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)

    # Drop faint background, stretch ink to full range.
    lo = t * 0.5
    hi = max(float(crop.max()), lo + 1.0)
    crop = np.clip((crop - lo) / (hi - lo), 0.0, 1.0)

    h, w = crop.shape
    side = max(int(round(max(h, w) * (1 + 2 * margin))), 1)
    canvas = np.zeros((side, side), dtype=np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop

    resized = Image.fromarray((canvas * 255).astype(np.uint8)).resize((size, size), Image.BOX)
    return 255 - np.asarray(resized, dtype=np.uint8)
