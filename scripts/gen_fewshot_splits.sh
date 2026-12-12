#!/usr/bin/env bash
# Few-shot draws with BiomedCoOp's own code: for every dataset, K in {1,2,4,8,16}
# and seed in {1,2,3}, writes <DATA_ROOT>/<DATASET>/split_fewshot/shot_K-seed_S.json
# (and the .pkl BiomedCoOp itself writes).
#   BIOMEDCOOP  path to a checkout of https://github.com/HealthX-Lab/BiomedCoOp
#               (the paper used commit 23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
: "${DATA_ROOT:?set DATA_ROOT}"; : "${BIOMEDCOOP:?set BIOMEDCOOP to a BiomedCoOp checkout}"
"${PYTHON:-python}" "$REPO/medical/scripts/gen_biomedcoop_fewshot.py" "$BIOMEDCOOP" "$DATA_ROOT"
