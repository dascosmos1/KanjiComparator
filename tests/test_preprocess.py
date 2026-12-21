import numpy as np
from PIL import Image

from kanji_comparator.preprocess import normalize_glyph


def _glyph(invert=False, offset=(10, 30)):
    """A black cross on white, drawn off-centre."""
    a = np.full((120, 120), 255, dtype=np.uint8)
    y, x = offset
    a[y:y + 40, x + 18:x + 22] = 0
    a[y + 18:y + 22, x:x + 40] = 0
    return 255 - a if invert else a


def test_output_shape_and_dtype():
    out = normalize_glyph(_glyph(), size=96)
    assert out.shape == (96, 96)
    assert out.dtype == np.uint8


def test_polarity_is_normalized():
    """White-on-black input ends up black-on-white, like the original."""
    a = normalize_glyph(_glyph(), size=64)
    b = normalize_glyph(_glyph(invert=True), size=64)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 1
    assert a[0, 0] == 255                      # white background


def test_glyph_is_centred():
    """The same glyph at different positions normalizes to the same image."""
    a = normalize_glyph(_glyph(offset=(5, 5)), size=64)
    b = normalize_glyph(_glyph(offset=(70, 60)), size=64)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 1


def test_blank_image_stays_blank():
    out = normalize_glyph(np.full((50, 50), 255, dtype=np.uint8), size=32)
    assert (out == 255).all()


def test_accepts_transparent_png():
    rgba = np.zeros((120, 120, 4), dtype=np.uint8)   # fully transparent
    rgba[30:90, 58:62] = (0, 0, 0, 255)              # opaque black stroke
    out = normalize_glyph(Image.fromarray(rgba, 'RGBA'), size=64)
    assert out[0, 0] == 255 and out.min() < 128
