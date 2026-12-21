# KanjiComparator

A Siamese CNN that decides whether a **handwritten kanji matches a target kanji**, built for language-learning apps that need to check what a student writes.

The hard part is not telling 日 from 猫, but rejecting look-alikes such as 未/末 or 土/士 without frustrating students by rejecting their correct (if messy) handwriting. The training and evaluation pipeline is designed around that trade-off.

<p align="center">
  <img src="docs/images/distances_epoch_final.png" width="49%" alt="Embedding distance distribution for same vs different kanji">
  <img src="docs/images/roc_curve.png" width="45%" alt="ROC curve on the validation set">
</p>

## How it works

- **Model**: a small two-layer CNN encoder shared by both branches. It maps each glyph to an L2-normalised 128-d embedding and is trained with contrastive loss ([`siamese_cnn.py`](src/kanji_comparator/models/siamese_cnn.py)).
- **Decision**: two images match if the distance between their embeddings is below a threshold. The threshold is calibrated on validation data and stored inside the checkpoint:
  - **default**: maximises TPR − FPR (Youden's J);
  - **strict** (`--strict`): keeps the false-accept rate on look-alike kanji ≤ 5%.
- **Shared preprocessing**: every image (references, fonts, handwriting, user input) goes through the same normalisation: black on white, denoised, cropped and centred ([`preprocess.py`](src/kanji_comparator/preprocess.py)).
- **Hard negatives**: half of the negative pairs are *confusable* kanji, mined from radical decomposition (KRADFILE) and from visual similarity between reference glyphs ([`confusables.py`](src/kanji_comparator/data/confusables.py)).
- **Honest splits**: train, validation and test never share a writer. A further 10% of characters are never seen in training (`*_novel` splits), which measures whether the model compares shapes or just memorises classes.
- **Training data**: synthetic handwriting generated from KanjiVG stroke data and optional fonts ([`generate_synthetic.py`](scripts/generate_synthetic.py)), and/or the ETL8G/ETL9G handwriting databases ([`prepare_etl.py`](scripts/prepare_etl.py)).

## Results

These results are from the current checkpoint: 64 px input, trained on the synthetic KanjiVG cache, best epoch 15. "Hard" negatives are look-alike kanji; "random" negatives are any other kanji.

| Split | Threshold | AUC | TPR | FPR hard | FPR random |
|---|---|---|---|---|---|
| test | default | 0.973 | 0.964 | 0.175 | 0.030 |
| test | strict | 0.973 | 0.681 | 0.051 | 0.004 |
| test_novel (unseen kanji) | default | 0.977 | 0.950 | 0.155 | 0.028 |
| test_novel (unseen kanji) | strict | 0.977 | 0.666 | 0.030 | 0.007 |

The main open problem is accepting look-alikes (FPR hard). The roadmap to bring it down is in [`docs/PLAN_ENTRENAMIENTO.md`](docs/PLAN_ENTRENAMIENTO.md) (in Spanish).

## Project structure

```
├── src/kanji_comparator/     # the installable package
│   ├── config.py             # paths, splits and hyper-parameters
│   ├── preprocess.py         # glyph normalisation shared by every image source
│   ├── metrics.py            # inference, thresholds, per-kind FPR
│   ├── visualize.py          # training / ROC plots
│   ├── checkpoint.py         # checkpoint I/O + similarity score
│   ├── models/siamese_cnn.py
│   └── data/                 # datasets, ETL reader, KanjiVG parser, synthesis, confusables
├── scripts/                  # command-line entry points (run from the repo root)
├── notebooks/                # Google Colab training notebook
├── tests/                    # pytest unit tests
├── docs/                     # training plan, data guide, README images
├── data/                     # git-ignored: raw/ inputs and processed/ caches (see docs/DATA.md)
└── outputs/                  # git-ignored: checkpoints/, plots/, debug/
```

## Installation

Requires Python ≥ 3.12 (tested on 3.14).

```bash
git clone https://github.com/dascosmos1/KanjiComparator.git
cd KanjiComparator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[render,dev]"
```

The `render` extra is only needed by `scripts/render_references.py`. Its dependency `pycairo` builds against the system cairo library: `brew install cairo pkg-config` (macOS) or `apt install libcairo2-dev` (Debian/Ubuntu).

## Quick start

Run every command from the repository root.

```bash
# 1. Data: KanjiVG + KRADFILE into data/raw/ (ETL8G/9G need registration, see docs/DATA.md)
bash scripts/download_data.sh

# 2. Reference images and a synthetic handwriting cache
python scripts/render_references.py
python scripts/generate_synthetic.py --max-chars 200        # quick test; drop the flag for all ~6,700 characters

# 3. Train: best epoch + calibrated thresholds -> outputs/checkpoints/, plots + metrics.json -> outputs/plots/
python scripts/train.py --dataset cache

# 4. Evaluate a held-out split, or compare two images
python scripts/analyze_roc.py --model outputs/checkpoints/kanji_model_etl.pt --dataset cache --split test_novel
python scripts/evaluate.py --model outputs/checkpoints/kanji_model_etl.pt \
    --img1 reference.png --img2 handwritten.png --strict --debug
```

Every script supports `--help`. To train on a GPU in Google Colab, open [`notebooks/colab_training.ipynb`](notebooks/colab_training.ipynb).

## Tests

```bash
pytest
```

## Data and acknowledgements

This project builds on these third-party resources. None of them are redistributed in this repository; see [`docs/DATA.md`](docs/DATA.md) for how to obtain them.

- [KanjiVG](https://kanjivg.tagaini.net/) by Ulrich Apel: stroke data for references and synthetic handwriting (CC BY-SA 3.0).
- [KRADFILE](https://www.edrdg.org/krad/kradinf.html) by the Electronic Dictionary Research and Development Group: radical decomposition for confusable mining (CC BY-SA 4.0).
- [ETL Character Database](http://etlcdb.db.aist.go.jp/) (ETL8G, ETL9G) by AIST: handwritten samples, free for research; commercial use requires AIST's permission.
