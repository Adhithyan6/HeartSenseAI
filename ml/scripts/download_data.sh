#!/usr/bin/env bash
# Downloads the Kaggle Cardiovascular Disease dataset (70,000 records, public).
# https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw/cardio"
mkdir -p "$DEST"
curl -fsSL -o "$DEST/cardio.zip" \
  https://www.kaggle.com/api/v1/datasets/download/sulianova/cardiovascular-disease-dataset
unzip -o -q "$DEST/cardio.zip" -d "$DEST"
echo "Saved to $DEST/cardio_train.csv ($(wc -l < "$DEST/cardio_train.csv") lines)"
