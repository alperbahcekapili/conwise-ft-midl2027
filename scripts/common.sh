# Shared settings for the run scripts. Override any of them in the environment.
#   DATA_ROOT  BiomedCoOp data root (one directory per dataset, with split_fewshot/)
#   FEATURES   where extract_features.py writes / the trainers read cached features
#   OUT        where results are written; laid out like results/ so that
#              python analysis/make_tables.py --results "$OUT" works on it
#   PYTHON     python interpreter
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_ROOT:?set DATA_ROOT to the BiomedCoOp data root}"
: "${FEATURES:?set FEATURES to the feature directory}"
OUT="${OUT:-$REPO/outputs}"
PYTHON="${PYTHON:-python}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
FEATURES="$(mkdir -p "$FEATURES" && cd "$FEATURES" && pwd)"
export PYTHONPATH="$REPO/third_party/Dassl.pytorch${PYTHONPATH:+:$PYTHONPATH}"

DATASETS=(btmri busi chmnist covid ctkidney dermamnist kneexray kvasir lungcolon octmnist retina)
# DATASET.NAME of each config, used for feature directories and the probe scripts
NAMES=(BTMRI BUSI CHMNIST COVID_19 CTKidney DermaMNIST KneeXray Kvasir LungColon OCTMNIST RETINA)
SHOTS=(1 2 4 8 16)
DG_TARGETS=(buid busbra udiat btmri_p btmri_s brisc)
