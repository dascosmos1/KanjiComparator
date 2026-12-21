"""
Convert raw ETL8G / ETL9G files into a training cache.

  python scripts/prepare_etl.py                          # reads data/raw/etlcdb/
  python scripts/prepare_etl.py --etl-root /path/to/etlcdb

Output (default data/processed/etl/):
  images.npy         uint8 [N, S, S] memmap (S = IMG_SIZE), normalized (black on white, cropped, centred)
  meta.csv           idx, code, char, writer, source   (one row per usable record)
  confusables.json   {code: [confusable codes]} for hard negatives
  preview.png        random samples next to their reference, for a visual sanity check
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

from kanji_comparator.config import ETL_DIR, ETL_RAW_DIR, IMG_SIZE, KRADFILE, REFERENCE_DIRS
from kanji_comparator.data.cache import finalize_cache
from kanji_comparator.data.confusables import char_to_code
from kanji_comparator.data.etl import count_records, find_etl_files, iter_records
from kanji_comparator.preprocess import normalize_glyph

EXPECTED_WRITERS = {'ETL8G': 160, 'ETL9G': 4000}


def process_file(job):
    source, path, size = job
    images, rows = [], []
    for sheet, char, img in iter_records(path, source):
        images.append(normalize_glyph(img, size=size))
        rows.append((char_to_code(char) if char else None, char, f'{source}-{sheet}', source))
    return path, np.stack(images), rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--etl-root', default=ETL_RAW_DIR,
                   help='Folder containing the ETL8G_xx / ETL9G_xx files (searched recursively)')
    p.add_argument('--sources', nargs='+', default=['ETL8G', 'ETL9G'], choices=['ETL8G', 'ETL9G'])
    p.add_argument('--out', default=ETL_DIR)
    p.add_argument('--kradfile', default=KRADFILE if os.path.exists(KRADFILE) else None,
                   help='EDRDG kradfile(.gz) for radical-based hard negatives (default: data/raw/kradfile.gz if present)')
    p.add_argument('--reference-dirs', nargs='+', default=REFERENCE_DIRS)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--max-files', type=int, default=None, help='Only convert the first N files per source (quick tests)')
    args = p.parse_args()
    size = IMG_SIZE[0]

    files = find_etl_files(args.etl_root, args.sources)
    if args.max_files:
        files = [f for s in args.sources for f in [f for f in files if f[0] == s][:args.max_files]]
    if not files:
        raise SystemExit(f'No {"/".join(args.sources)} files found under {args.etl_root}')
    total = sum(count_records(path) for _, path in files)
    print(f'{len(files)} files, {total} records -> {args.out}')

    os.makedirs(args.out, exist_ok=True)
    images = np.lib.format.open_memmap(os.path.join(args.out, 'images.npy'), mode='w+',
                                       dtype=np.uint8, shape=(total, size, size))
    meta = []          # (idx, code, char, writer, source)
    skipped = 0
    offset = 0
    jobs = [(source, path, size) for source, path in files]
    with Pool(args.workers) as pool:
        for path, imgs, rows in pool.imap(process_file, jobs):
            images[offset:offset + len(imgs)] = imgs
            for k, (code, char, writer, source) in enumerate(rows):
                if code is None:
                    skipped += 1
                    continue
                meta.append((offset + k, code, char, writer, source))
            offset += len(imgs)
            print(f'  {os.path.basename(path)}: {len(imgs)} records')
    images.flush()
    if skipped:
        print(f'skipped {skipped} records with an unknown JIS code')

    finalize_cache(args.out, images, meta, args.reference_dirs, size,
                   kradfile=args.kradfile, expected_writers=EXPECTED_WRITERS)


if __name__ == '__main__':
    main()
