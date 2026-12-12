#!/usr/bin/env bash
# Base-to-novel and domain generalization (16 shots, seeds 1-3), 432-configuration
# grid average, blend coefficients chosen on (base / source) validation only.
source "$(dirname "$0")/common.sh"
cd "$REPO/medical"
"$PYTHON" run_b2n.py --feature_dir "$FEATURES" --out "$OUT/b2n" --datasets "${DATASETS[@]}" \
    --wide_soup --swa_tail_epochs 0
"$PYTHON" run_dg.py --feature_dir "$FEATURES" --out "$OUT/dg" --sources busi btmri \
    --wide_soup --swa_tail_epochs 0
