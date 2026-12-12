#!/usr/bin/env bash
# Per-configuration results for the selection baselines of Table 4 and the
# selection-regret appendix: every configuration's blended projector is scored
# separately (main.py, all configurations batched per seed).
#   sweep_grid432  the paper's 432-configuration grid -> per-cell selection, regret
#   sweep_grid18   18-configuration grid of the yaml   -> one default configuration
#                  (lr 1e-3, lambda 1, tau 0.05)
source "$(dirname "$0")/common.sh"
cd "$REPO/medical"
GRID432="{'proj_lr': [5e-05, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01], \
'supcon_lambda': [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0], \
'supcon_temperature': [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], 'n_views': [100]}"
for i in "${!DATASETS[@]}"; do
  ds=${DATASETS[$i]}; name=${NAMES[$i]}
  for k in "${SHOTS[@]}"; do
    for grid in grid432 grid18; do
      out="$OUT/sweep_$grid/$ds/shots_$k"
      [ -f "$out/$name.csv" ] && continue
      extra=()
      [ "$grid" = grid432 ] && extra=(hp_grid "$GRID432")
      "$PYTHON" main.py --base_config configs/trainers/ContrastivePlus/few_shot_1.yaml \
          --dataset_config "configs/datasets/$ds.yaml" --opts \
          feature_dir "$FEATURES" output_dir "$out/" shots "$k" tasks 3 \
          hp_search True fewshot_split_files True ${extra[@]+"${extra[@]}"}
    done
  done
done
