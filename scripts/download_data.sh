#!/usr/bin/env bash
# Download the freely available third-party data into data/raw/.
#
#   bash scripts/download_data.sh            # skips anything already present
#   FORCE=1 bash scripts/download_data.sh    # re-download everything
#   KANJIVG_RELEASE=20260714 bash scripts/download_data.sh
#
# ETL8G / ETL9G require registration and are NOT downloaded here: see docs/DATA.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
KANJIVG_RELEASE="${KANJIVG_RELEASE:-20260714}"
KANJIVG_URL="https://github.com/KanjiVG/kanjivg/releases/download/r${KANJIVG_RELEASE}/kanjivg-${KANJIVG_RELEASE}-main.zip"
KRADFILE_URL="https://www.edrdg.org/pub/Nihongo/kradfile.gz"

mkdir -p "$RAW"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# --- KanjiVG (CC BY-SA 3.0): stroke SVGs -> data/raw/kanjivg/ ---
if [[ -n "${FORCE:-}" || ! -d "$RAW/kanjivg" || -z "$(ls -A "$RAW/kanjivg" 2>/dev/null)" ]]; then
  echo "KanjiVG r${KANJIVG_RELEASE} -> data/raw/kanjivg/"
  curl -fL --progress-bar -o "$TMP/kanjivg.zip" "$KANJIVG_URL"
  unzip -q "$TMP/kanjivg.zip" -d "$TMP/kanjivg"
  rm -rf "$RAW/kanjivg"
  mv "$TMP/kanjivg/kanji" "$RAW/kanjivg"
  echo "  $(ls "$RAW/kanjivg" | wc -l | tr -d ' ') SVGs"
else
  echo "KanjiVG: data/raw/kanjivg/ already present (FORCE=1 to re-download)"
fi

# --- KRADFILE (EDRDG, CC BY-SA 4.0): radical decomposition -> data/raw/kradfile.gz ---
if [[ -n "${FORCE:-}" || ! -f "$RAW/kradfile.gz" ]]; then
  echo "KRADFILE -> data/raw/kradfile.gz"
  curl -fL --progress-bar -o "$TMP/kradfile.gz" "$KRADFILE_URL"
  mv "$TMP/kradfile.gz" "$RAW/kradfile.gz"
else
  echo "KRADFILE: data/raw/kradfile.gz already present (FORCE=1 to re-download)"
fi

mkdir -p "$RAW/fonts" "$RAW/etlcdb"
echo
echo "Next: python scripts/render_references.py   (reference PNGs from KanjiVG)"
echo "      python scripts/generate_synthetic.py  (synthetic handwriting cache)"
