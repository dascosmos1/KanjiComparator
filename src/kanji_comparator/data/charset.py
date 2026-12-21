"""
Which characters the comparator supports, and which ones it cannot tell apart.

Supported: kanji and kana only.
  * kanji:    JIS X 0208 levels 1-2 (6,355: every common kanji, incl. all jōyō / jinmeiyō in
              their usual forms), the 4 jōyō kanji outside it (𠮟 塡 剝 頰) and 々.
              Leaves out radical-only forms (亻 氵 扌 ...), CJK compatibility duplicates
              (KanjiVG has U+F9xx copies of 零 鈴 冷 ...) and rare JIS X 0213 variants.
  * kana:     hiragana ぁ-ゖ, katakana ァ-ヺ and the long-vowel mark ー.
  * excluded: Latin letters, digits, punctuation, iteration marks (ゝゞヽヾ), radicals (⺡ ⻌ ...).

Equivalents: groups that look the same once a glyph is cropped and scaled
(normalize_glyph removes size), or that are written identically by hand:
small/large kana (ぃ/い, ッ/ツ), へ/ヘ, and katakana/kanji twins (カ/力, ロ/口, ー/一 ...).
They are never used as negatives of each other: asking the model to separate
identical images only adds label noise.
"""
from functools import lru_cache

EXTRA_KANJI = set('𠮟塡剝頰々')
EXTRA_KANA = set('ー')

SIZE_EQUIVALENTS = ['ぁあ', 'ぃい', 'ぅう', 'ぇえ', 'ぉお', 'っつ', 'ゃや', 'ゅゆ', 'ょよ', 'ゎわ', 'ゕか', 'ゖけ',
                    'ァア', 'ィイ', 'ゥウ', 'ェエ', 'ォオ', 'ッツ', 'ャヤ', 'ュユ', 'ョヨ', 'ヮワ', 'ヵカ', 'ヶケ']
LOOKALIKE_EQUIVALENTS = ['へヘ', 'べベ', 'ぺペ', 'ー一', 'ロ口', 'エ工', 'カ力', 'タ夕', 'ニ二', 'ハ八',
                         'ト卜', 'ノ丿', 'メ乂', 'ム厶']
EQUIVALENT_GROUPS = SIZE_EQUIVALENTS + LOOKALIKE_EQUIVALENTS


def code_char(code):
    return chr(int(code, 16))


def is_kana(ch):
    cp = ord(ch)
    return 0x3041 <= cp <= 0x3096 or 0x30A1 <= cp <= 0x30FA or ch in EXTRA_KANA


def is_kanji(ch):
    if ch in EXTRA_KANJI:
        return True
    try:
        b = ch.encode('euc_jp')
    except UnicodeEncodeError:
        return False
    return len(b) == 2 and 0xB0 <= b[0] <= 0xF4      # JIS X 0208 rows 16-84 = kanji levels 1 and 2


def is_supported(ch):
    return is_kana(ch) or is_kanji(ch)


def read_chars_file(path):
    """Characters listed in a UTF-8 text file (any layout; whitespace ignored)."""
    with open(path, encoding='utf-8') as f:
        return {ch for ch in f.read() if not ch.isspace()}


def supported_codes(codes, chars_file=None):
    """Subset of `codes` (5-hex KanjiVG names) that are kanji/kana and, if given, in chars_file."""
    only = read_chars_file(chars_file) if chars_file else None
    return {c for c in codes if is_supported(code_char(c)) and (only is None or code_char(c) in only)}


@lru_cache(maxsize=1)
def equivalence_classes():
    """{code: class code} for characters in EQUIVALENT_GROUPS (others are their own class)."""
    parent = {}

    def find(c):
        while parent.setdefault(c, c) != c:
            c = parent[c]
        return c

    for group in EQUIVALENT_GROUPS:
        codes = [f'{ord(ch):05x}' for ch in group]
        for other in codes[1:]:
            parent[find(other)] = find(codes[0])
    return {c: find(c) for c in parent}


def same_class(a, b):
    eq = equivalence_classes()
    return eq.get(a, a) == eq.get(b, b)
