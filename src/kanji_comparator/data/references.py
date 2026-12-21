import os

import numpy as np
from PIL import Image

from kanji_comparator.preprocess import normalize_glyph

_CACHE = {}


def load_references(reference_dirs, size=64):
    """Load and normalize every reference glyph.

    Each dir holds <code>.png (e.g. 04e00.png, KanjiVG naming) and optionally
    variants <code>-<name>.png (KanjiVG -Kaisho forms, font renders...).
    Returns {code: [uint8 arrays]}, the plain <code>.png of the first dir first.
    """
    key = (tuple(reference_dirs), size)
    if key in _CACHE:
        return _CACHE[key]

    refs = {}
    has_primary = set()
    for ref_dir in reference_dirs:
        if not os.path.isdir(ref_dir):
            print(f'  [references] skipping missing dir: {ref_dir}')
            continue
        for name in sorted(os.listdir(ref_dir)):
            if not name.lower().endswith('.png'):
                continue
            code, _, variant = name[:-4].lower().partition('-')
            arr = normalize_glyph(Image.open(os.path.join(ref_dir, name)), size=size)
            bucket = refs.setdefault(code, [])
            if not variant and code not in has_primary:
                bucket.insert(0, arr)
                has_primary.add(code)
            else:
                bucket.append(arr)
    _CACHE[key] = refs
    return refs


def primary_references(refs):
    return {code: imgs[0] for code, imgs in refs.items() if imgs}
