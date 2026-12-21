"""
"Confusable" kanji used as hard negatives.

Two complementary sources:
  * radical: KRADFILE (EDRDG) component decomposition -> Jaccard similarity of
    component sets. Catches 未/末, 持/待, 績/積 ...
  * visual: similarity of the (blurred) KanjiVG reference renders. Catches pairs
    that share no listed component, like 土/士, 人/入, 己/已, 千/干.
Plus a small hand-made list for hiragana (ETL8G includes them).

Codes are 5-hex-digit lowercase strings, the same naming KanjiVG uses (04e00).
"""
import gzip
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFilter

KANA_CONFUSABLE_GROUPS = [
    'ぬめ', 'ねれわ', 'はほけ', 'るろ', 'いり', 'こに', 'さきち', 'あおめ', 'うらつ',
    'たな', 'まも', 'ゆゐ', 'へく', 'そて',
]


def char_to_code(ch):
    return f'{ord(ch):05x}'


def load_kradfile(path):
    """Parse KRADFILE (EUC-JP, optionally .gz): {kanji_char: set(components)}."""
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        raw = f.read()
    decomp = {}
    for line in raw.decode('euc_jp', errors='replace').splitlines():
        if not line or line.startswith('#') or ' : ' not in line:
            continue
        kanji, comps = line.split(' : ', 1)
        kanji = kanji.strip()
        if len(kanji) != 1 or '\ufffd' in line:
            continue
        decomp[kanji] = set(comps.split())
    return decomp


def radical_confusables(decomp, vocab_codes, top_k=10, min_jaccard=0.5):
    """{code: [codes]} of kanji whose KRADFILE component sets overlap most."""
    vocab = {c for c in vocab_codes}
    comps = {char_to_code(k): v for k, v in decomp.items() if char_to_code(k) in vocab}
    index = defaultdict(set)
    for code, cs in comps.items():
        for comp in cs:
            index[comp].add(code)

    result = {}
    for code, cs in comps.items():
        candidates = set().union(*(index[c] for c in cs)) - {code}
        scored = []
        for other in candidates:
            os_ = comps[other]
            jac = len(cs & os_) / len(cs | os_)
            if jac >= min_jaccard:
                scored.append((jac, other))
        scored.sort(reverse=True)
        if scored:
            result[code] = [c for _, c in scored[:top_k]]
    return result


def visual_confusables(refs, top_k=10, min_similarity=0.6, size=32):
    """{code: [codes]} of kanji whose reference renders look most alike.

    refs: {code: uint8 array, black glyph on white} (one image per code).
    """
    codes = sorted(refs)
    if len(codes) < 2:
        return {}
    vecs = np.empty((len(codes), size * size), dtype=np.float32)
    for i, code in enumerate(codes):
        img = Image.fromarray(255 - refs[code])  # ink high
        img = img.filter(ImageFilter.GaussianBlur(radius=2)).resize((size, size), Image.BOX)
        vecs[i] = np.asarray(img, dtype=np.float32).ravel()
    vecs -= vecs.mean(axis=1, keepdims=True)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8

    result = {}
    chunk = 1024
    for start in range(0, len(codes), chunk):
        sims = vecs[start:start + chunk] @ vecs.T
        for row, i in enumerate(range(start, min(start + chunk, len(codes)))):
            sims[row, i] = -1.0
            top = np.argpartition(-sims[row], min(top_k, len(codes) - 1))[:top_k]
            top = top[np.argsort(-sims[row, top])]
            picked = [codes[j] for j in top if sims[row, j] >= min_similarity]
            if picked:
                result[codes[i]] = picked
    return result


def kana_confusables(vocab_codes):
    vocab = set(vocab_codes)
    result = defaultdict(list)
    for group in KANA_CONFUSABLE_GROUPS:
        codes = [char_to_code(ch) for ch in dict.fromkeys(group)]
        for c in codes:
            for other in codes:
                if other != c and c in vocab and other in vocab and other not in result[c]:
                    result[c].append(other)
    return dict(result)


def merge_confusables(*sources):
    merged = defaultdict(list)
    for source in sources:
        for code, others in source.items():
            for o in others:
                if o not in merged[code]:
                    merged[code].append(o)
    return dict(merged)


def save_confusables(path, confusables):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(confusables, f, ensure_ascii=False, indent=0, sort_keys=True)


def load_confusables(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)
