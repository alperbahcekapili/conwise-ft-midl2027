#!/usr/bin/env bash
# ConWise-FT few-shot (Tables 1, 2, 3, per-dataset and Evi-Steer appendices) and
# its ablations (Table 4: without SupCon, without blend, one blend after
# averaging): the 432-configuration grid, trained once per (dataset, K, seed).
#
# The paper's main rows come from a run that trained the union of three grids
# (run_soup.py's default --grids g18 g432 shell) and read off the g432 subset;
# the ablation rows come from a second, --grids g432 run. Configurations are
# trained independently, so one --grids g432 run gives both up to GPU
# non-determinism (results/fewshot_soup vs results/fewshot_soup_ablation differ
# by at most 0.1 points on the dataset average).
source "$(dirname "$0")/common.sh"
cd "$REPO/medical"
"$PYTHON" run_soup.py --feature_dir "$FEATURES" --out "$OUT/fewshot_soup" \
    --datasets "${DATASETS[@]}" --shots "${SHOTS[@]}" --seeds 1 2 3 --grids g432
ln -sfn fewshot_soup "$OUT/fewshot_soup_ablation"
