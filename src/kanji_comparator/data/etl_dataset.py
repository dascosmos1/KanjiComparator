"""
Pairs dataset over one or more caches (prepare_etl.py, generate_synthetic.py).
Several caches are simply concatenated: writer ids are prefixed by source
(ETL9G-123, synth-007, font-KleeOne), so the writer split works across all of them.

Splits (deterministic, from SPLIT_SEED):

  * kanji:   NOVEL_KANJI_FRACTION of the kanji are "novel" and never used in training
  * writers: writers are split train / val / test, so no person appears in two splits

                     train kanji        novel kanji
  train writers      train              (unused)
  val writers        val                val_novel
  test writers       test               test_novel

Each handwriting sample gives two pairs (reference first, handwriting second):
  positive: reference of its own kanji                   label 1, kind 'pos'
  negative: reference of a confusable kanji              label 0, kind 'hard'
            (prob. hard_negative_ratio) or a random one  label 0, kind 'random'

Only kanji and kana are used (kanji_comparator/data/charset.py; optionally narrowed with chars_file).
Characters in the same equivalence class (ぃ/い, カ/力 ...) are never negatives of each other.

Train pairs draw a fresh negative (and reference variant) on every call.
Every other split precomputes its pairs once from the seed, so metrics are
comparable between epochs and runs; `pair_kinds` tells which negatives are hard.
"""
import csv
import os
import random
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from kanji_comparator.config import (CHARS_FILE, ETL_DIR, HARD_NEGATIVE_RATIO, IMG_SIZE, NOVEL_KANJI_FRACTION, REFERENCE_DIRS,
                    SPLIT_SEED, TEST_WRITER_FRACTION, VAL_WRITER_FRACTION)
from kanji_comparator.data.charset import same_class, supported_codes
from kanji_comparator.data.confusables import load_confusables
from kanji_comparator.data.references import load_references

SPLITS = ('train', 'val', 'val_novel', 'test', 'test_novel')


@lru_cache(maxsize=4)
def load_meta(data_dirs):
    """data_dirs: tuple of cache folders. Returns (sources, idx, codes, writers), one entry per image."""
    sources, idx, codes, writers = [], [], [], []
    for src, data_dir in enumerate(data_dirs):
        with open(os.path.join(data_dir, 'meta.csv'), newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                sources.append(src)
                idx.append(int(row['idx']))
                codes.append(row['code'])
                writers.append(row['writer'])
    return sources, idx, codes, writers


def as_dirs(data_dirs):
    return (data_dirs,) if isinstance(data_dirs, str) else tuple(data_dirs)


def make_splits(codes, writers, ref_codes, seed=SPLIT_SEED, novel_fraction=NOVEL_KANJI_FRACTION,
                val_fraction=VAL_WRITER_FRACTION, test_fraction=TEST_WRITER_FRACTION):
    """Return ({split: [row positions]}, seen_codes, novel_codes)."""
    usable = [i for i, c in enumerate(codes) if c in ref_codes]
    vocab = sorted({codes[i] for i in usable})
    kanji = [c for c in vocab if int(c, 16) >= 0x3400]      # kana always stay in train

    rng = random.Random(seed)
    novel = set(rng.sample(kanji, int(len(kanji) * novel_fraction)))
    writer_list = sorted({writers[i] for i in usable})
    rng.shuffle(writer_list)
    n_val = max(1, int(len(writer_list) * val_fraction))
    n_test = max(1, int(len(writer_list) * test_fraction))
    val_w = set(writer_list[:n_val])
    test_w = set(writer_list[n_val:n_val + n_test])

    splits = {s: [] for s in SPLITS}
    for i in usable:
        is_novel = codes[i] in novel
        if writers[i] in val_w:
            splits['val_novel' if is_novel else 'val'].append(i)
        elif writers[i] in test_w:
            splits['test_novel' if is_novel else 'test'].append(i)
        elif not is_novel:
            splits['train'].append(i)
    return splits, set(vocab) - novel, novel


def check_cache_size(images_paths, img_size):
    for path in images_paths:
        shape = np.load(path, mmap_mode='r').shape
        if shape[1:] != (img_size, img_size):
            raise SystemExit(f'{path} holds {shape[1]}x{shape[2]} images but the model uses {img_size}x{img_size}. '
                             'Rebuild the cache (generate_synthetic.py / prepare_etl.py) after changing IMG_SIZE '
                             'in kanji_comparator/config.py.')


class ETLPairsDataset(Dataset):
    def __init__(self, split, transform=None, data_dirs=ETL_DIR, reference_dirs=None,
                 hard_negative_ratio=HARD_NEGATIVE_RATIO, max_samples=None, seed=SPLIT_SEED,
                 chars_file=CHARS_FILE, img_size=IMG_SIZE[0]):
        if split not in SPLITS:
            raise ValueError(f'split must be one of {SPLITS}')
        self.split = split
        self.transform = transform
        self.data_dirs = as_dirs(data_dirs)
        self.images_paths = [os.path.join(d, 'images.npy') for d in self.data_dirs]
        self.hard_negative_ratio = hard_negative_ratio
        self.is_train = split == 'train'
        self._images = None
        check_cache_size(self.images_paths, img_size)

        self.refs = load_references(list(reference_dirs or REFERENCE_DIRS), size=img_size)
        src_idx, row_idx, codes, writers = load_meta(self.data_dirs)
        allowed = supported_codes(self.refs, chars_file)       # kanji + kana with a reference image
        splits, seen, novel = make_splits(codes, writers, allowed, seed=seed)

        rows = splits[split]
        if max_samples and len(rows) > max_samples:
            rows = sorted(random.Random(seed).sample(rows, max_samples))
        self.samples = [((src_idx[i], row_idx[i]), codes[i]) for i in rows]   # ((cache, row), code)

        # Training never sees a novel kanji, not even as a negative reference.
        pool = seen if self.is_train else seen | novel
        self.neg_pool = sorted(pool)
        pool_set = set(pool)
        raw_conf = {}
        for d in self.data_dirs:
            conf_path = os.path.join(d, 'confusables.json')
            if os.path.exists(conf_path):
                for c, others in load_confusables(conf_path).items():
                    raw_conf.setdefault(c, [])
                    raw_conf[c] += [o for o in others if o not in raw_conf[c]]
        if not raw_conf:
            print(f'  [{split}] no confusables.json: all negatives will be random')
        self.confusables = {c: [o for o in others if o in pool_set and not same_class(c, o)]
                            for c, others in raw_conf.items() if c in pool_set}

        self.pairs = None
        if not self.is_train:
            self.pairs = [self._make_pair(k, random.Random(seed * 1_000_003 + k))
                          for k in range(2 * len(self.samples))]

        n_hard = sum(1 for p in (self.pairs or []) if p[4] == 'hard')
        print(f'  [{split}] {len(self.samples)} handwriting samples, '
              f'{len({c for _, c in self.samples})} kanji, {len(self)} pairs'
              + (f' ({n_hard} hard negatives)' if self.pairs else ''))

    # -- pairs -----------------------------------------------------------------
    def _make_pair(self, k, rng):
        n = len(self.samples)
        img_row, code = self.samples[k % n]
        if k < n:
            ref_code, label, kind = code, 1, 'pos'
        else:
            hard = self.confusables.get(code)
            if hard and rng.random() < self.hard_negative_ratio:
                ref_code, kind = rng.choice(hard), 'hard'
            else:
                ref_code, kind = code, 'random'
                while same_class(ref_code, code):
                    ref_code = self.neg_pool[rng.randrange(len(self.neg_pool))]
            label = 0
        variant = rng.randrange(len(self.refs[ref_code])) if self.is_train else 0
        return img_row, ref_code, variant, label, kind

    @property
    def pair_kinds(self):
        """'pos' / 'hard' / 'random' per pair, in index order (eval splits only)."""
        return [p[4] for p in self.pairs] if self.pairs is not None else None

    # -- torch Dataset -------------------------------------------------------------
    def _image_store(self, src):
        if self._images is None:                 # opened lazily in each worker
            self._images = [np.load(p, mmap_mode='r') for p in self.images_paths]
        return self._images[src]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_images'] = None                  # never pickle the memmap into workers
        return state

    def __len__(self):
        return 2 * len(self.samples)

    def __getitem__(self, k):
        # DataLoader seeds Python's `random` per worker, so train negatives differ per epoch.
        (src, img_row), ref_code, variant, label, _ = self.pairs[k] if self.pairs is not None else self._make_pair(k, random)
        img1 = Image.fromarray(self.refs[ref_code][variant])
        img2 = Image.fromarray(np.array(self._image_store(src)[img_row]))
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)
