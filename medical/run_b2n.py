"""Base-to-novel generalization for ConWise-FT, BiomedCoOp's protocol
(BiomedCoOp repo scripts/biomedcoop/base2new.sh): 16 shots, seeds 1-3, classes
split by label into base = first ceil(n/2), new = the rest (datasets/*.py
subsample_classes), applied *after* the 16-shot draw, so the base training set
is exactly the base-class part of the official 16-shot draw. Train on base
(train + val restricted to base classes), then test on the base-class test
images with base prompts and on the new-class test images with new prompts.

Per seed, the hp grid is trained at the fixed 50-epoch budget with a WiSE-FT
blend chosen on base val. With --wide_soup (the paper's setting) the 432-config
grid is trained and the blended projectors of all configs are averaged; no
configuration is selected. Without it, the configuration of the yaml hp_grid
with the best mean *base* validation accuracy over seeds is reported (ties
averaged). New-class data is never used for any choice. Runs from precomputed
features.

usage (from medical/), as in the paper:
  python run_b2n.py --feature_dir FEATURES --out OUT/b2n --wide_soup --swa_tail_epochs 0
Writes <out>/b2n_raw.csv and <out>/b2n_summary.csv (base, new, HM per dataset).
"""
import argparse, csv, math, os, statistics as st
import torch

import feature_store
from trainers import __dict__ as all_methods
from utils import load_cfg_from_cfg_file

ALL = ["btmri", "busi", "chmnist", "covid", "ctkidney", "dermamnist", "kneexray",
       "kvasir", "lungcolon", "octmnist", "retina"]
SHOTS, SEEDS, N_VIEWS = 16, [1, 2, 3], 100

ap = argparse.ArgumentParser()
ap.add_argument("--feature_dir", required=True)
ap.add_argument("--out", default="output/b2n")
ap.add_argument("--datasets", nargs="+", default=ALL)
ap.add_argument("--base_config", default="configs/trainers/ContrastivePlus/few_shot_1.yaml")
ap.add_argument("--wide_soup", action="store_true",
                help="train the 432-combo grid and report the uniform average of all combos' blended projectors (no config selection)")
ap.add_argument("--swa_tail_epochs", type=int, default=None,
                help="override the config (0 = no tail-SWA candidate in the blend)")
a = ap.parse_args()
G432 = [(lr, lam, tau) for lr in [5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2]
        for lam in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        for tau in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]]
os.makedirs(a.out, exist_ok=True)


def cfg_for(ds):
    cfg = load_cfg_from_cfg_file(a.base_config)
    cfg.update(load_cfg_from_cfg_file(f"configs/datasets/{ds}.yaml"))
    cfg['cache_bundles'] = False
    cfg['shots'] = SHOTS
    if a.swa_tail_epochs is not None:
        cfg['swa_tail_epochs'] = a.swa_tail_epochs
    return cfg


def restrict(x, y, keep_lo, keep_hi):
    """rows with label in [keep_lo, keep_hi), labels shifted to start at 0"""
    m = (y >= keep_lo) & (y < keep_hi)
    return x[m], y[m] - keep_lo


raw = []
for ds in a.datasets:
    cfg = cfg_for(ds)
    method = all_methods[cfg['method']](args=cfg)
    combos = method.resolve_hp_grid()
    if a.wide_soup:
        combos = [dict(combos[0], proj_lr=lr, supcon_lambda=lam, supcon_temperature=tau) for lr, lam, tau in G432]
    for seed in SEEDS:
        b = feature_store.load_bundle(a.feature_dir, cfg.DATASET.NAME, SHOTS, seed, N_VIEWS,
                                      use_biomedcoop_templates=bool(cfg.get('use_biomedcoop_templates', False)))
        n = b['text_weights_'].shape[1]
        assert int(b['labels'].max()) + 1 == n, "train draw must cover every class"
        m = math.ceil(n / 2)
        base = dict(b)
        base['features'], base['labels'] = restrict(b['features'], b['labels'], 0, m)
        base['val_features'], base['val_labels'] = restrict(b['val_features'], b['val_labels'], 0, m)
        base['test_features_'], base['test_labels_'] = restrict(b['test_features_'], b['test_labels_'], 0, m)
        base['text_weights_'] = b['text_weights_'][:, :m].contiguous()
        new = dict(device=b['device'] if 'device' in b else "cuda")
        new['test_features_'], new['test_labels_'] = restrict(b['test_features_'], b['test_labels_'], m, n)
        new['text_weights_'] = b['text_weights_'][:, m:].contiguous()
        res = method.train_with_combo_grid(base, combos, checkpoint_epochs=[50], tag=f"b2n {ds} seed{seed}")[50]
        zs_base = method._eval_with_proj(base, b['proj_init'])['test']
        zs_new = method._eval_with_proj(new, b['proj_init'])['test']
        if a.wide_soup:
            sp = torch.stack([r['proj'].float() for r in res]).mean(0)
            rb = method._eval_with_proj(base, sp)
            res = [dict(res[0], proj=sp, val=rb['val'], test=rb['test'], wise_alpha=float('nan'), wise_candidate='soup')]
            row_combos = [dict(combos[0], proj_lr='soup', supcon_lambda='soup', supcon_temperature='soup')]
        else:
            row_combos = combos
        for ci, r in enumerate(res):
            raw.append(dict(dataset=ds, seed=seed, combo=ci, n_classes=n, n_base=m,
                            proj_lr=row_combos[ci]['proj_lr'], supcon_lambda=row_combos[ci]['supcon_lambda'],
                            supcon_temperature=row_combos[ci]['supcon_temperature'],
                            wise_alpha=r['wise_alpha'], wise_candidate=r['wise_candidate'],
                            base_val=r['val'], base_test=r['test'],
                            new_test=method._eval_with_proj(new, r['proj'])['test'],
                            zs_base=zs_base, zs_new=zs_new))
        print(f"[b2n] {ds} seed{seed}: base {m} / new {n - m} classes", flush=True)

with open(f"{a.out}/b2n_raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)

hm = lambda b, n: 2 * b * n / (b + n) if b + n else 0.0
summ = []
for ds in a.datasets:
    rows = [r for r in raw if r['dataset'] == ds]
    vals = {c: st.mean(r['base_val'] for r in rows if r['combo'] == c) for c in {r['combo'] for r in rows}}
    tied = sorted(c for c, v in vals.items() if abs(v - max(vals.values())) < 1e-6)
    per_seed = lambda col: [st.mean(r[col] for r in rows if r['combo'] in tied and r['seed'] == s) for s in SEEDS]
    B, N = st.mean(per_seed('base_test')), st.mean(per_seed('new_test'))
    zb, zn = st.mean(r['zs_base'] for r in rows), st.mean(r['zs_new'] for r in rows)
    summ.append(dict(dataset=ds, combos="+".join(map(str, tied)), base=round(B, 2), new=round(N, 2),
                     hm=round(hm(B, N), 2), zs_base=round(zb, 2), zs_new=round(zn, 2), zs_hm=round(hm(zb, zn), 2)))
    print(f"{ds:11s} base {B:6.2f} new {N:6.2f} HM {hm(B, N):6.2f} | zero-shot {zb:6.2f} {zn:6.2f} {hm(zb, zn):6.2f}")
B = st.mean(s['base'] for s in summ); N = st.mean(s['new'] for s in summ)
summ.append(dict(dataset="AVERAGE", combos="", base=round(B, 2), new=round(N, 2), hm=round(hm(B, N), 2),
                 zs_base="", zs_new="", zs_hm=""))
print(f"AVERAGE     base {B:6.2f} new {N:6.2f} HM {hm(B, N):6.2f}")
with open(f"{a.out}/b2n_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
