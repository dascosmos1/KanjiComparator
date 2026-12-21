"""
Generate a synthetic handwriting cache from KanjiVG (and optionally fonts).

  python scripts/generate_synthetic.py                          # 40 writers x every KanjiVG kanji/kana
  python scripts/generate_synthetic.py --writers 60 --fonts-dir data/raw/fonts
  python scripts/generate_synthetic.py --max-chars 200          # quick test

Writes the same cache format as prepare_etl.py (default data/processed/synth/),
so it trains with:   python scripts/train.py --dataset cache --data-dir data/processed/synth
and can be mixed with ETL: --data-dir data/processed/etl data/processed/synth

Only kanji and kana are generated (kanji_comparator/data/charset.py): KanjiVG's Latin letters, digits,
punctuation and radical-only forms are skipped. --chars-file narrows it further.

Writers:
  synth-000 ... synth-NNN   synthetic writers, each with its own consistent style
  font-<name>               one writer per font file, --font-variants distorted copies per character
The train/val/test split is by writer, so val/test measure styles never seen in training.
"""
import argparse
import os
import re
from multiprocessing import Pool

import numpy as np

from kanji_comparator.config import CHARS_FILE, FONTS_DIR, IMG_SIZE, KANJIVG_DIR, KRADFILE, REFERENCE_DIRS, SYNTH_DIR
from kanji_comparator.data.cache import finalize_cache
from kanji_comparator.data.charset import supported_codes
from kanji_comparator.data.kanjivg import load_strokes
from kanji_comparator.data.synth import render_font_char, sample_style, synth_kanjivg
from kanji_comparator.preprocess import normalize_glyph

BASE_SVG = re.compile(r'^([0-9a-f]{5})\.svg$')     # skip variants like 04e00-Kaisho.svg
FONT_EXT = ('.ttf', '.otf', '.ttc')


def list_kanjivg(kanjivg_dir, chars_file=None):
    """Codes of the KanjiVG base SVGs that are kanji/kana (and in chars_file, if given)."""
    codes = [m.group(1) for m in map(BASE_SVG.match, os.listdir(kanjivg_dir)) if m]
    return sorted(supported_codes(codes, chars_file))


def font_coverage(font_path):
    from fontTools.ttLib import TTFont
    font = TTFont(font_path, fontNumber=0, lazy=True)
    cmap = font.getBestCmap() or {}
    font.close()
    return set(cmap)


def generate_char(job):
    """All samples of one character: [(writer, uint8 size x size)]."""
    code, svg_path, n_writers, seed, fonts, font_variants, size = job
    cp = int(code, 16)
    out = []
    strokes = load_strokes(svg_path)
    if strokes:
        for w in range(n_writers):
            style = sample_style(np.random.default_rng([seed, w]))
            rng = np.random.default_rng([seed, w, cp])
            out.append((f'synth-{w:03d}', normalize_glyph(synth_kanjivg(strokes, style, rng), size=size)))
    for f_idx, (font_path, font_name) in enumerate(fonts):
        for v in range(font_variants):
            rng = np.random.default_rng([seed, 10_000 + f_idx, v, cp])
            img = render_font_char(chr(cp), font_path, rng)
            out.append((f'font-{font_name}', normalize_glyph(img, size=size)))
    return code, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kanjivg-dir', default=KANJIVG_DIR, help='Folder with the KanjiVG .svg files')
    p.add_argument('--out', default=SYNTH_DIR)
    p.add_argument('--writers', type=int, default=40, help='Synthetic writers (each writes every character)')
    p.add_argument('--fonts-dir', default=None,
                   help=f'Folder with .ttf/.otf/.ttc fonts (e.g. {FONTS_DIR}); one writer per font')
    p.add_argument('--font-variants', type=int, default=2, help='Distorted copies per character and font')
    p.add_argument('--chars-file', default=CHARS_FILE,
                   help='Only these characters (UTF-8 text file, any layout); always restricted to kanji + kana')
    p.add_argument('--max-chars', type=int, default=None, help='Only the first N characters (quick tests)')
    p.add_argument('--kradfile', default=KRADFILE if os.path.exists(KRADFILE) else None,
                   help='EDRDG kradfile(.gz) for radical-based hard negatives (default: data/raw/kradfile.gz if present)')
    p.add_argument('--reference-dirs', nargs='+', default=REFERENCE_DIRS)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    args = p.parse_args()
    size = IMG_SIZE[0]

    if not os.path.isdir(args.kanjivg_dir):
        raise SystemExit(f'KanjiVG folder not found: {args.kanjivg_dir} '
                         f'(run scripts/download_data.sh)')
    codes = list_kanjivg(args.kanjivg_dir, args.chars_file)
    if args.max_chars:
        codes = codes[:args.max_chars]
    if not codes:
        raise SystemExit('No KanjiVG characters selected')

    fonts = []                                   # (path, name, coverage)
    if args.fonts_dir:
        for name in sorted(os.listdir(args.fonts_dir)):
            if name.lower().endswith(FONT_EXT):
                path = os.path.join(args.fonts_dir, name)
                cov = font_coverage(path)
                n = sum(int(c, 16) in cov for c in codes)
                print(f'  font {name}: covers {n}/{len(codes)} characters')
                if n:
                    fonts.append((path, os.path.splitext(name)[0], cov))

    jobs, total = [], 0
    for code in codes:
        char_fonts = [(path, name) for path, name, cov in fonts if int(code, 16) in cov]
        jobs.append((code, os.path.join(args.kanjivg_dir, f'{code}.svg'), args.writers, args.seed,
                     char_fonts, args.font_variants, size))
        total += args.writers + len(char_fonts) * args.font_variants
    print(f'{len(codes)} characters, {args.writers} synthetic writers, {len(fonts)} fonts '
          f'-> up to {total} images in {args.out}')

    os.makedirs(args.out, exist_ok=True)
    images = np.lib.format.open_memmap(os.path.join(args.out, 'images.npy'), mode='w+',
                                       dtype=np.uint8, shape=(total, size, size))
    meta, offset = [], 0
    with Pool(args.workers) as pool:
        for k, (code, samples) in enumerate(pool.imap(generate_char, jobs, chunksize=8)):
            for writer, img in samples:
                images[offset] = img
                source = 'font' if writer.startswith('font-') else 'synth'
                meta.append((offset, code, chr(int(code, 16)), writer, source))
                offset += 1
            if (k + 1) % 500 == 0 or k + 1 == len(jobs):
                print(f'  {k + 1}/{len(jobs)} characters')
    images.flush()

    finalize_cache(args.out, images, meta, args.reference_dirs, size, kradfile=args.kradfile)


if __name__ == '__main__':
    main()
