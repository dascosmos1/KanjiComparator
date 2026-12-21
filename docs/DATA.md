# Data guide

All data lives under `data/`, which is git-ignored. Paths are defined in [`src/kanji_comparator/config.py`](../src/kanji_comparator/config.py).

```
data/
├── raw/                              # inputs, never modified by the scripts
│   ├── kanjivg/                      # KanjiVG SVGs (<code>.svg)        ← scripts/download_data.sh
│   ├── kradfile.gz                   # EDRDG radical decomposition      ← scripts/download_data.sh
│   ├── etlcdb/                       # ETL8G_xx / ETL9G_xx binaries     ← manual download (below)
│   ├── fonts/                        # optional .ttf / .otf / .ttc      ← manual
│   └── handwriting/                  # legacy dataset: <n>.png + meta.csv (not distributed)
└── processed/                        # everything below is regenerated from raw/
    ├── references/kanjivg/           # <code>.png reference glyphs      ← scripts/render_references.py
    ├── synth/                        # synthetic handwriting cache      ← scripts/generate_synthetic.py
    └── etl/                          # ETL handwriting cache            ← scripts/prepare_etl.py
```

`<code>` is the character's Unicode code point as 5 lowercase hex digits: `065e5` is 日.

## Sources

### KanjiVG (required)

Stroke-order SVGs for about 6,700 kanji and kana. The project uses them as references and as the basis for synthetic handwriting.

- License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), © Ulrich Apel and the KanjiVG contributors.
- `bash scripts/download_data.sh` fetches the `-main` release, pinned for reproducibility. Override it with `KANJIVG_RELEASE=YYYYMMDD`.

### KRADFILE (recommended)

Decomposition of each kanji into its components. Kanji that share most of their components, such as 未/末, become hard negatives. If the file is present, `scripts/generate_synthetic.py` and `scripts/prepare_etl.py` use it automatically.

- License: [CC BY-SA 4.0](https://www.edrdg.org/edrdg/licence.html), © Electronic Dictionary Research and Development Group.
- Downloaded by `bash scripts/download_data.sh`.

### ETL8G / ETL9G (optional, real handwriting)

About 760k handwritten samples from about 4,160 writers, published by AIST.

1. Register and download them at <http://etlcdb.db.aist.go.jp/>.
2. Unpack the `ETL8G_xx` / `ETL9G_xx` files anywhere under `data/raw/etlcdb/`. The script searches the folder recursively.
3. Run `python scripts/prepare_etl.py`. Add `--max-files 1` for a quick test.

Free for research; commercial use requires AIST's permission.

### Fonts (optional)

Japanese fonts dropped into `data/raw/fonts/` add one extra "writer" per font to the synthetic cache:

```bash
python scripts/generate_synthetic.py --fonts-dir data/raw/fonts
```

Google Fonts such as Noto Sans/Serif JP, Klee One or Zen Kurenaido (OFL) work well.

## Cache format

`scripts/prepare_etl.py` and `scripts/generate_synthetic.py` both write the same format, so caches can be mixed with `--data-dir data/processed/etl data/processed/synth`:

| File | Content |
|---|---|
| `images.npy` | `uint8 [N, S, S]` memmap, already normalised (S = `IMG_SIZE`) |
| `meta.csv` | `idx, code, char, writer, source`, one row per usable image |
| `confusables.json` | `{code: [confusable codes]}`, used for hard negatives |
| `preview.png` | random samples next to their reference; check it after every build |

Caches store images at `IMG_SIZE`. Rebuild them after changing it; `train.py` refuses a cache with the wrong size.

## Google Colab

The notebook expects the data on Google Drive under `MyDrive/kanji-dataset/` and maps it onto `data/`:

| Drive | Local |
|---|---|
| `kanji-dataset/referenceKanji/` | `data/processed/references/kanjivg/` (symlink) |
| `kanji-dataset/handwritingKanji/` | `data/raw/handwriting/` (symlink) |
| `kanji-dataset/synth/`, `kanji-dataset/etl/` | `data/processed/synth/`, `data/processed/etl/` (copied: memmaps are slow over Drive) |
