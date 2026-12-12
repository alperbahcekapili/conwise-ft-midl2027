#!/usr/bin/env bash
# The references and variants of Table 1, on the same cached features:
#   text_probe2.py  linear probe on h (lp768w)
#   text_probe3.py  learned class vectors, no text: 432 grid, per-config blend,
#                   uniform average of the blended W and of U
#   text_probe.py   frozen W_init with random (rand512) or text-initialised class
#                   vectors, without (text512nb) and with (text512) the blend
source "$(dirname "$0")/common.sh"
cd "$REPO"
"$PYTHON" probes/text_probe2.py --root "$FEATURES" --out "$OUT/probe_linear" \
    --datasets "${NAMES[@]}" --shots "${SHOTS[@]}" --seeds 1 2 3 --swa_k 0
"$PYTHON" probes/text_probe.py --root "$FEATURES" --out "$OUT/probe_frozen_projection" \
    --datasets "${NAMES[@]}" --shots "${SHOTS[@]}" --seeds 1 2 3 --swa_k 0
"$PYTHON" probes/text_probe3.py --root "$FEATURES" --out "$OUT/probe_notext_soup" \
    --datasets "${NAMES[@]}" --shots "${SHOTS[@]}" --seeds 1 2 3
