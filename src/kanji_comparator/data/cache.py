"""
Shared last step of every cache builder (prepare_etl.py, generate_synthetic.py).

A cache folder holds:
  images.npy         uint8 [N, S, S] memmap (S = IMG_SIZE), normalized (black on white, cropped, centred)
  meta.csv           idx, code, char, writer, source   (one row per usable image)
  confusables.json   {code: [confusable codes]} for hard negatives
  preview.png        random samples next to their reference, for a visual sanity check
"""
import csv
import os
import random
from collections import Counter

import numpy as np
from PIL import Image

from kanji_comparator.data.charset import code_char, is_supported, same_class
from kanji_comparator.data.confusables import (kana_confusables, load_kradfile, merge_confusables, radical_confusables,
                              save_confusables, visual_confusables)
from kanji_comparator.data.references import load_references, primary_references


def save_preview(path, images, meta, refs, n=48, seed=0):
    rng = random.Random(seed)
    picks = rng.sample(range(len(meta)), min(n, len(meta)))
    size = images.shape[1]
    cols = 8
    rows_n = (len(picks) + cols - 1) // cols
    sheet = Image.new('L', (cols * 2 * size + (cols - 1) * 8, rows_n * size), 255)
    for k, i in enumerate(picks):
        idx, code = meta[i][0], meta[i][1]
        x, y = (k % cols) * (2 * size + 8), (k // cols) * size
        sheet.paste(Image.fromarray(np.asarray(images[idx])), (x, y))
        if code in refs:
            sheet.paste(Image.fromarray(refs[code]), (x + size, y))
    sheet.save(path)


def finalize_cache(out_dir, images, meta, reference_dirs, size, kradfile=None, expected_writers=None):
    """Write meta.csv, print sanity stats, build confusables.json and preview.png.

    meta: [(idx, code, char, writer, source)]
    """
    with open(os.path.join(out_dir, 'meta.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'code', 'char', 'writer', 'source'])
        w.writerows(meta)

    print(f'\nUsable images: {len(meta)}')
    for source in sorted({m[4] for m in meta}):
        rows = [m for m in meta if m[4] == source]
        writers = Counter(m[3] for m in rows)
        expected = f' (expected ~{expected_writers[source]} with all files)' if expected_writers and source in expected_writers else ''
        print(f'  {source}: {len(rows)} samples, {len({m[1] for m in rows})} classes, '
              f'{len(writers)} writers{expected}, {len(rows) / len(writers):.0f} samples/writer')
        if expected_writers and source in expected_writers and len(writers) < 2:
            print(f'  WARNING: {source} has a single writer id; the writer split will not work. '
                  'Check the sheet-number field of that ETL format.')

    print('\nLoading references...')
    refs = primary_references(load_references(reference_dirs, size=size))
    vocab = sorted({m[1] for m in meta})
    missing = [c for c in vocab if c not in refs]
    print(f'  {len(vocab) - len(missing)}/{len(vocab)} classes have a reference image '
          f'(classes without one are ignored in training)')

    # Hard negatives only among supported characters (kanji + kana), never between equivalents (ぃ/い).
    vocab = [c for c in vocab if is_supported(code_char(c))]
    sources = [kana_confusables(vocab)]
    vis = visual_confusables({c: refs[c] for c in vocab if c in refs})
    sources.append(vis)
    print(f'  visual confusables: {len(vis)} classes')
    if kradfile:
        rad = radical_confusables(load_kradfile(kradfile), vocab)
        sources.append(rad)
        print(f'  radical confusables: {len(rad)} classes')
    else:
        print('  (no --kradfile: radical-based confusables skipped)')
    confusables = merge_confusables(*sources)
    confusables = {c: kept for c, others in confusables.items()
                   if (kept := [o for o in others if not same_class(c, o)])}
    save_confusables(os.path.join(out_dir, 'confusables.json'), confusables)
    for code in ('0672a', '0571f', '05df1'):
        if code in confusables:
            print(f'  e.g. {chr(int(code, 16))} -> {"".join(chr(int(c, 16)) for c in confusables[code][:10])}')
            break

    save_preview(os.path.join(out_dir, 'preview.png'), images, meta, refs)
    print(f'\nDone. Check {os.path.join(out_dir, "preview.png")} (sample | reference pairs).')
