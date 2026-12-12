"""Domain generalization (OOD) for ConWise-FT, BiomedCoOp's protocol
(BiomedCoOp repo scripts/biomedcoop/dg.sh, also used by Evi-Steer):
train on a source dataset with 16 shots (exact BiomedCoOp draws, seeds 1-3) and
evaluate the trained model, without any adaptation, on the target datasets'
official test splits, classifying against the target's own class prompts.

  busi  -> buid, busbra, udiat
  btmri -> btmri_p, btmri_s, brisc

Everything comes from precomputed features (extract_features.py; targets with
--shared_only). Per seed, the hp grid is trained once at the fixed 50-epoch
budget with the WiSE-FT blend chosen on source val. With --wide_soup (the paper's
setting) the 432-config grid is trained and the blended projectors of all configs
are averaged; without it the yaml hp_grid configuration with the best mean
*source* validation accuracy over seeds is reported. Target labels are never
used for any choice.

usage (from medical/), as in the paper:
  python run_dg.py --feature_dir FEATURES --out OUT/dg --wide_soup --swa_tail_epochs 0
Writes <out>/dg_raw.csv (every source, combo, seed, target) and <out>/dg_summary.csv.
"""
import argparse, csv, os, statistics as st
import torch

import feature_store
from trainers import __dict__ as all_methods
from utils import load_cfg_from_cfg_file

PAIRS = {"busi": ["buid", "busbra", "udiat"], "btmri": ["btmri_p", "btmri_s", "brisc"]}
SHOTS, SEEDS, N_VIEWS = 16, [1, 2, 3], 100

ap = argparse.ArgumentParser()
ap.add_argument("--feature_dir", required=True)
ap.add_argument("--out", default="output/dg")
ap.add_argument("--sources", nargs="+", default=list(PAIRS))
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


def target_bundle(ds):
    name = cfg_for(ds).DATASET.NAME
    sh = torch.load(feature_store.shared_path(a.feature_dir, name), map_location="cpu")
    return dict(device="cuda", test_features_=sh['test_features'].float().cuda(),
                test_labels_=sh['test_labels'].cuda(), text_weights_=sh['text_weights'].float().cuda()), name


raw = []
for src in a.sources:
    cfg = cfg_for(src)
    method = all_methods[cfg['method']](args=cfg)
    combos = method.resolve_hp_grid()
    if a.wide_soup:
        combos = [dict(combos[0], proj_lr=lr, supcon_lambda=lam, supcon_temperature=tau) for lr, lam, tau in G432]
    assert {int(c.get('n_views', method.n_views)) for c in combos} == {N_VIEWS}
    targets = {t: target_bundle(t) for t in PAIRS[src]}
    for seed in SEEDS:
        b = feature_store.load_bundle(a.feature_dir, cfg.DATASET.NAME, SHOTS, seed, N_VIEWS,
                                      use_biomedcoop_templates=bool(cfg.get('use_biomedcoop_templates', False)))
        res = method.train_with_combo_grid(b, combos, checkpoint_epochs=[50], tag=f"dg {src} seed{seed}")[50]
        if a.wide_soup:
            sp = torch.stack([r['proj'].float() for r in res]).mean(0)
            rs = method._eval_with_proj(b, sp)
            res = [dict(res[0], proj=sp, val=rs['val'], test=rs['test'], wise_alpha=float('nan'), wise_candidate='soup')]
        for ci, r in enumerate(res):
            row = dict(source=src, seed=seed, combo=ci, proj_lr=(combos[ci]['proj_lr'] if not a.wide_soup else 'soup'),
                       supcon_lambda=(combos[ci]['supcon_lambda'] if not a.wide_soup else 'soup'),
                       supcon_temperature=(combos[ci]['supcon_temperature'] if not a.wide_soup else 'soup'),
                       wise_alpha=r['wise_alpha'], wise_candidate=r['wise_candidate'],
                       src_val=r['val'], src_test=r['test'])
            for t, (tb, _) in targets.items():
                row[t] = method._eval_with_proj(tb, r['proj'])['test']
                row[t + "_zeroshot"] = method._eval_with_proj(tb, b['proj_init'])['test']
            raw.append(row)
        print(f"[dg] {src} seed{seed}: done", flush=True)

keys = sorted({k for r in raw for k in r}, key=lambda k: list(raw[0]).index(k) if k in raw[0] else 99)
with open(f"{a.out}/dg_raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in raw for k in r))); w.writeheader(); w.writerows(raw)

with open(f"{a.out}/dg_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "selected_combo", "mean_src_val", "dataset", "mean_test", "std_test", "zero_shot"])
    for src in a.sources:
        rows = [r for r in raw if r['source'] == src]
        # Few-shot val sets are tiny (BUSI: 12 images), so several configs can tie on
        # mean source val; report the average over all tied configs instead of an
        # arbitrary pick (no target or test information enters the choice).
        vals = {c: st.mean(r['src_val'] for r in rows if r['combo'] == c) for c in {r['combo'] for r in rows}}
        tied = sorted(c for c, v in vals.items() if abs(v - max(vals.values())) < 1e-6)
        best = "+".join(str(c) for c in tied)
        sel = [r for r in rows if r['combo'] in tied]
        mv = max(vals.values())
        for d, col in [(src, 'src_test')] + [(t, t) for t in PAIRS[src]]:
            # per seed: mean over the tied configs; then mean/std over seeds
            v = [st.mean(r[col] for r in sel if r['seed'] == sd) for sd in SEEDS]
            zs = st.mean(r[d + "_zeroshot"] for r in sel) if d != src else float('nan')
            w.writerow([src, best, round(mv, 2), d, round(st.mean(v), 2), round(st.stdev(v), 2), round(zs, 2)])
            print(f"{src} -> {d:8s} {st.mean(v):6.2f} ± {st.stdev(v):.2f}   (zero-shot {zs:.2f})  combo {best}")
