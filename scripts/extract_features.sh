#!/usr/bin/env bash
# BiomedCLIP features: test set, text prototypes and W_init per dataset, and
# 100 augmented views of every K-shot training image + the validation images
# for every (K, seed). Domain-generalization targets need only the test set.
source "$(dirname "$0")/common.sh"
cd "$REPO/medical"
"$PYTHON" extract_features.py --root_path "$DATA_ROOT" --feature_dir "$FEATURES" \
    --datasets "${DATASETS[@]}" --shots "${SHOTS[@]}" --seeds 1 2 3 --n_views 100
"$PYTHON" extract_features.py --root_path "$DATA_ROOT" --feature_dir "$FEATURES" \
    --datasets "${DG_TARGETS[@]}" --shared_only
