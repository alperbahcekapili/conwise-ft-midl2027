#!/usr/bin/env bash
# Appendix "Why the grid average works": diagnostics of the 432 blended
# projectors on six datasets, K in {1, 4, 16}, seeds 1-2.
source "$(dirname "$0")/common.sh"
cd "$REPO/medical"
"$PYTHON" analyze_soup.py --feature_dir "$FEATURES" --out "$OUT/soup_analysis" \
    --datasets BTMRI CHMNIST DermaMNIST Kvasir LungColon RETINA --shots 1 4 16 --seeds 1 2
