"""Project-wide settings. Paths are relative to the repository root: run the scripts from there."""
import os

# --- Data (git-ignored; see docs/DATA.md) ---
DATA_PATH = 'data'
RAW_DIR = os.path.join(DATA_PATH, 'raw')                # downloaded / third-party inputs
PROCESSED_DIR = os.path.join(DATA_PATH, 'processed')    # everything the scripts generate from raw/

KANJIVG_DIR = os.path.join(RAW_DIR, 'kanjivg')          # KanjiVG SVGs (scripts/download_data.sh)
KRADFILE = os.path.join(RAW_DIR, 'kradfile.gz')         # EDRDG radical decomposition (scripts/download_data.sh)
FONTS_DIR = os.path.join(RAW_DIR, 'fonts')              # optional .ttf/.otf/.ttc for generate_synthetic.py
ETL_RAW_DIR = os.path.join(RAW_DIR, 'etlcdb')           # ETL8G / ETL9G binaries (manual download)
KANJI_HANDWRITING_DIR = os.path.join(RAW_DIR, 'handwriting')   # legacy dataset: numbered PNGs + meta.csv
KANJI_METADATA_CSV = os.path.join(KANJI_HANDWRITING_DIR, 'meta.csv')

# Reference images: one folder per source, files named <code>.png or <code>-<variant>.png.
# Add font renders next to it (e.g. data/processed/references/NotoSerifJP) as they become available.
KANJI_REFERENCE_DIR = os.path.join(PROCESSED_DIR, 'references', 'kanjivg')   # scripts/render_references.py
REFERENCE_DIRS = [KANJI_REFERENCE_DIR]

# Training caches (see docs/PLAN_ENTRENAMIENTO.md)
ETL_DIR = os.path.join(PROCESSED_DIR, 'etl')            # output of scripts/prepare_etl.py
SYNTH_DIR = os.path.join(PROCESSED_DIR, 'synth')        # output of scripts/generate_synthetic.py

# --- Outputs (git-ignored) ---
OUTPUTS_DIR = 'outputs'
CHECKPOINT_DIR = os.path.join(OUTPUTS_DIR, 'checkpoints')
PLOTS_DIR = os.path.join(OUTPUTS_DIR, 'plots')
DEBUG_DIR = os.path.join(OUTPUTS_DIR, 'debug')
LEGACY_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'kanji_model.pt')
CACHE_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'kanji_model_etl.pt')

# Splits: fixed seed so train / val / test never change between runs.
SPLIT_SEED = 42
NOVEL_KANJI_FRACTION = 0.10   # kanji never seen in training (test generalisation)
VAL_WRITER_FRACTION = 0.10
TEST_WRITER_FRACTION = 0.10
# Kanji + kana only (kanji_comparator/data/charset.py). Optionally narrow it further with a UTF-8 file of characters
# (e.g. the 2,136 jōyō + kana); generate_synthetic.py and train.py also take --chars-file.
CHARS_FILE = None
HARD_NEGATIVE_RATIO = 0.5     # share of negatives drawn from confusable kanji
VAL_MAX_SAMPLES = 20000       # handwriting samples per epoch-level validation (x2 pairs)

BATCH_SIZE = 64
LR = 0.001
EPOCHS = 25
# 96 keeps dense kanji (濃, 闊, 醍 ...) and dakuten legible; 64 was losing them.
# Caches store images at this size: regenerate them after changing it (train.py checks).
IMG_SIZE = (96, 96)
