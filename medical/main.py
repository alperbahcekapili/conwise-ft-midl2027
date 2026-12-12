"""Hyperparameter-grid sweep for ConWise-FT from precomputed features.

Trains every configuration of ``hp_grid`` (all combos batched in one pass per
seed) on the exact BiomedCoOp few-shot draws, for seeds 1..``tasks``, and writes
one CSV row per (combo, checkpoint epoch) with mean / per-seed test and
validation accuracy. The paper uses it for per-cell selection and the
selection-regret appendix (432-configuration grid) and for the single default
configuration (18-configuration grid); see README.md.

Pruned from BiomedCoOp's ``main.py``: only the precomputed-feature sweep path is
kept (features come from ``extract_features.py``).

usage (from medical/):
  python main.py --base_config configs/trainers/ContrastivePlus/few_shot_1.yaml \
      --dataset_config configs/datasets/btmri.yaml \
      --opts feature_dir FEATURES output_dir OUT/ shots 4 hp_search True tasks 3 fewshot_split_files True
"""

import os
import json
import random
import argparse

import pandas as pd
from tqdm import tqdm

import torch

from trainers import __dict__ as all_methods
from utils import load_cfg_from_cfg_file, merge_cfg_from_list, compute_confidence_interval


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_config',
                        default='configs/trainers/ContrastivePlus/few_shot_1.yaml',
                        help='Base (method) config.')
    parser.add_argument('--dataset_config', default='configs/datasets/btmri.yaml',
                        help='Per-dataset config.')
    parser.add_argument('--opts', default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg = load_cfg_from_cfg_file(args.base_config)
    cfg.update(load_cfg_from_cfg_file(args.dataset_config))
    if args.opts is not None:
        cfg = merge_cfg_from_list(cfg, args.opts)
    return cfg


def main():
    cfg = get_arguments()

    print("\nRunning configs.")
    print(cfg, "\n")

    method = all_methods[cfg['method']](args=cfg)

    feature_dir = cfg.get('feature_dir', '') or None
    if not (feature_dir and bool(cfg.get('hp_search', False))):
        raise ValueError("this entry point trains from precomputed features only: "
                         "set feature_dir and hp_search True (see README.md)")
    run_sweep_from_features(cfg=cfg, method=method, feature_dir=feature_dir)


def run_sweep_from_features(*, cfg, method, feature_dir):
    """The fewshot_split_files sweep, reading every bundle from feature_dir."""
    import feature_store
    if not cfg.get('fewshot_split_files', False):
        raise ValueError("feature_dir holds the exact BiomedCoOp draws: "
                         "set fewshot_split_files=True")
    name = cfg.DATASET.NAME
    missing = [s for s in range(1, cfg['tasks'] + 1)
               for nv in {int(c.get('n_views', method.n_views)) for c in method.resolve_hp_grid()}
               if not feature_store.has_bundle(feature_dir, name, cfg['shots'], s, nv)]
    if missing:
        raise FileNotFoundError(f"{feature_dir}/{name}: no features for {cfg['shots']}-shot "
                                f"seed(s) {sorted(set(missing))}; run extract_features.py")

    def load(task_idx, n_views):
        return feature_store.load_bundle(
            feature_dir, name, cfg['shots'], task_idx + 1, n_views,
            use_biomedcoop_templates=bool(cfg.get('use_biomedcoop_templates', False)))

    run_contrastive_plus_sweep(cfg=cfg, method=method, load_bundle=load)


def run_contrastive_plus_sweep(*, cfg, method, load_bundle):
    """HP-sweep driver for ContrastivePlus_*.

    ``load_bundle(task_idx, n_views)`` supplies the precomputed feature bundle.

    Loop order: for each task (seed) and each ``n_views`` group, all HP combos
    that share the bundle are trained **simultaneously** via
    :meth:`train_with_combo_grid` (one stacked batched pass instead of a Python
    loop over combos) for a large speedup at identical per-combo results. The
    bundle is loaded once per (seed, n_views) and cached in RAM. CSV gets one
    row per combo with mean / std test acc across the seeds.
    """
    from collections import OrderedDict

    combos = method.resolve_hp_grid()
    n_combos = len(combos)
    n_tasks = cfg['tasks']
    checkpoint_epochs = method.checkpoint_epochs
    print(f"[sweep] {n_combos} combo(s) x {n_tasks} task(s) = {n_combos * n_tasks} "
          f"trainings, checkpoints at {checkpoint_epochs} epochs "
          f"(combos batched per seed)")

    bundle_cache = {}

    def _bundle_for(task_idx, n_views):
        key = (task_idx, int(n_views))
        if key in bundle_cache:
            return bundle_cache[key]
        random.seed(task_idx + 1)
        torch.manual_seed(task_idx + 1)
        bundle_cache[key] = load_bundle(task_idx, n_views)
        return bundle_cache[key]

    METRICS = [
        ('acc', 'test'),
        ('macro_f1', 'test_macro_f1'),
        ('precision', 'test_precision'),
        ('recall', 'test_recall'),
        ('val', 'val'),
        ('val_loss', 'val_loss_at_best'),
        ('best_val_loss', 'best_val_loss'),
    ]

    # Group combo indices by n_views: combos in a group share a bundle and are
    # trained together. The default grid has a single n_views, so this is one
    # group of all combos.
    groups = OrderedDict()
    for ci, combo in enumerate(combos):
        groups.setdefault(int(combo.get('n_views', 1)), []).append(ci)

    # Accumulator keyed by (combo_idx, epoch) so HP selection can be done
    # independently per checkpoint epoch downstream (matching combos at the
    # same epoch budget against each other -- no early stopping).
    per_combo = {(ci, ep): {name: [] for name, _ in METRICS}
                for ci in range(n_combos) for ep in checkpoint_epochs}
    sweep_bar = tqdm(total=n_combos * n_tasks, desc="sweep (combo x seed)",
                     dynamic_ncols=True, position=0)
    for task_idx in range(n_tasks):
        for n_views, combo_indices in groups.items():
            bundle = _bundle_for(task_idx, n_views)
            group_combos = [combos[ci] for ci in combo_indices]
            tag = f"t{task_idx + 1}/{n_tasks} nv{n_views} x{len(group_combos)}"
            results_by_epoch = method.train_with_combo_grid(
                bundle, group_combos, checkpoint_epochs=checkpoint_epochs, tag=tag)
            for ep, results in results_by_epoch.items():
                for ci, result in zip(combo_indices, results):
                    for name, key in METRICS:
                        per_combo[(ci, ep)][name].append(result[key])
            for _ in combo_indices:
                sweep_bar.update(1)
        sweep_bar.set_postfix(seed=f"{task_idx + 1}/{n_tasks}")
    sweep_bar.close()

    rows = []
    for combo_idx, combo in enumerate(combos):
        for ep in checkpoint_epochs:
            row = dict(combo)
            row['method'] = cfg['method']
            row['num_shots'] = cfg['shots']
            row['combo_id'] = combo_idx
            row['epochs'] = ep
            row['n_seeds'] = n_tasks
            for name, _ in METRICS:
                mean, std = compute_confidence_interval(per_combo[(combo_idx, ep)][name])
                row[f'mean_{name}'] = round(mean, 4)
                row[f'std_{name}'] = round(std, 4)
                row[f'per_seed_{name}'] = json.dumps(
                    [round(v, 4) for v in per_combo[(combo_idx, ep)][name]])
            rows.append(row)
            tqdm.write(
                f"[sweep] combo {combo_idx + 1}/{n_combos} @ epoch {ep} summary: "
                f"mean_acc={row['mean_acc']:.4f} ± {row['std_acc']:.4f} | "
                f"mean_macro_f1={row['mean_macro_f1']:.4f} | "
                f"mean_best_val_loss={row['mean_best_val_loss']:.4f}"
            )

    if not os.path.exists(cfg['output_dir']):
        os.makedirs(cfg['output_dir'])
    csv_path = os.path.join(cfg['output_dir'], cfg.DATASET.NAME + ".csv")
    df = pd.DataFrame.from_records(rows)
    mean_cols = [f'mean_{n}' for n, _ in METRICS]
    std_cols = [f'std_{n}' for n, _ in METRICS]
    per_seed_cols = [f'per_seed_{n}' for n, _ in METRICS]
    ordered = (
        ['method', 'num_shots', 'combo_id', 'epochs'] + list(method.HP_KEYS) +
        mean_cols + std_cols + ['n_seeds'] + per_seed_cols
    )
    df = df[[c for c in ordered if c in df.columns]]
    df.to_csv(csv_path, index=False)
    print(f"[sweep] wrote per-(combo, epoch) summary to {csv_path}")

    print("\n[sweep] === final ranking per checkpoint epoch (by mean test acc) ===")
    for ep in checkpoint_epochs:
        print(f"-- epoch {ep} --")
        df_ep = df[df['epochs'] == ep].sort_values('mean_acc', ascending=False)
        print(df_ep.to_string(index=False))


if __name__ == '__main__':
    main()
