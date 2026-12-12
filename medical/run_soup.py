"""ConWise-FT few-shot runner: uniform average ("soup") of the whole hp grid, no config selection.
The paper's method is the g432 subset, variant soup_blended; the ablations of Table 4 are
g432_nosupcon/soup_blended, g432/soup_noblend and g432/soup_raw.

For each (dataset, shots, seed) the union of the --grids (default: all three) is trained once at the fixed
50-epoch budget without tail-SWA (identical training to the main sweep):
  g18    proj_lr {5e-4,7.5e-4,1e-3} x lambda {.1,.5,1} x tau {.05,.1}
  g432   proj_lr {5e-5..1e-2} x lambda {0..10} x tau {.01..0.5}
  shell  proj_lr {1e-5,2.5e-5,5e-5,.01,.02,.05,.1} x lambda {5,10,20,50,100} x tau {.001,.002,.005,.01,.02}
Every combo yields W*_h = (1-a_h) W0 + a_h W_h, its blend chosen on val (as in the method).
Reported, per grid subset S:
  soup_blended  mean_h W*_h over S                      (val used only inside each combo's blend)
  soup_raw      mean_h W_h over S, then one blend a chosen on val
  soup_noblend  mean_h W_h over S, no blend
Writes <out>/<ds>/shots_<K>.json with per-seed test/val for every (subset, variant).

usage (from medical/): python run_soup.py --feature_dir F --out O --datasets btmri --shots 1 2 4 8 16
"""
import argparse, itertools, json, os
import torch

import feature_store
from trainers import __dict__ as all_methods
from utils import load_cfg_from_cfg_file

G = {
    "g18": ([5e-4, 7.5e-4, 1e-3], [0.1, 0.5, 1.0], [0.05, 0.1]),
    "g432": ([5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2], [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
             [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]),
    "shell": ([1e-5, 2.5e-5, 5e-5, 1e-2, 2e-2, 5e-2, 1e-1], [5.0, 10.0, 20.0, 50.0, 100.0],
              [0.001, 0.002, 0.005, 0.01, 0.02]),
}
SUBSETS = {"g18": ["g18"], "g432": ["g432"], "shell": ["shell"], "g432+shell": ["g432", "shell"]}
# ablation subsets (only used when g432 is trained): no SupCon = the lambda = 0 combos
ABL = {"g432_nosupcon": lambda c: c[1] == 0.0}

ap = argparse.ArgumentParser()
ap.add_argument("--feature_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
ap.add_argument("--grids", nargs="+", default=list(G), help="grids to train (union)")
ap.add_argument("--base_config", default="configs/trainers/ContrastivePlus/few_shot_1.yaml")
a = ap.parse_args()

keys = []                                     # union of the chosen grids, each combo once
member = {}
for g, (lrs, lams, taus) in ((g, G[g]) for g in a.grids):
    for c in itertools.product(lrs, lams, taus):
        if c not in member:
            keys.append(c); member[c] = set()
        member[c].add(g)

for ds in a.datasets:
    cfg = load_cfg_from_cfg_file(a.base_config)
    cfg.update(load_cfg_from_cfg_file(f"configs/datasets/{ds}.yaml"))
    cfg["cache_bundles"] = False
    cfg["swa_tail_epochs"] = 0
    method = all_methods[cfg["method"]](args=cfg)
    tmpl = method.resolve_hp_grid()[0]
    combos = [dict(tmpl, proj_lr=lr, supcon_lambda=lam, supcon_temperature=tau) for lr, lam, tau in keys]
    nv = int(tmpl.get("n_views", method.n_views))
    for k in a.shots:
        path = os.path.join(a.out, ds, f"shots_{k}.json")
        if os.path.exists(path):
            continue
        cfg["shots"] = k
        subs = {s: gs for s, gs in SUBSETS.items() if set(gs) <= set(a.grids)}
        rec = {f"{s}/{v}": [] for s in list(subs) + (["g432_nosupcon"] if "g432" in a.grids else []) for v in ["soup_blended", "soup_raw", "soup_noblend"]}
        for seed in a.seeds:
            torch.manual_seed(seed)
            b = feature_store.load_bundle(a.feature_dir, cfg.DATASET.NAME, k, seed, nv,
                                          use_biomedcoop_templates=bool(cfg.get("use_biomedcoop_templates", False)))
            res = method.train_with_combo_grid(b, combos, checkpoint_epochs=[50], tag=f"soup {ds} {k}s seed{seed}")[50]
            W0 = b["proj_init"].float().cpu()
            sel = {s: [i for i, c in enumerate(keys) if member[c] & set(gs)] for s, gs in subs.items()}
            if "g432" in a.grids:
                sel["g432_nosupcon"] = [i for i, c in enumerate(keys) if "g432" in member[c] and ABL["g432_nosupcon"](c)]
            for s, idx in sel.items():
                blended = torch.stack([res[i]["proj"].float() for i in idx]).mean(0)
                r1 = method._eval_with_proj(b, blended)
                rec[f"{s}/soup_blended"].append(dict(seed=seed, n=len(idx), test=r1["test"], val=r1["val"]))
                raw = torch.stack([res[i]["proj_pre"].float() for i in idx]).mean(0)
                best = None
                for al in [round(0.1 * j, 1) for j in range(11)]:
                    r = method._eval_with_proj(b, (1 - al) * W0 + al * raw)
                    if best is None or r["val"] > best[1]["val"]:
                        best = (al, r)
                rn = method._eval_with_proj(b, raw)
                rec[f"{s}/soup_noblend"].append(dict(seed=seed, n=len(idx), test=rn["test"], val=rn["val"]))
                rec[f"{s}/soup_raw"].append(dict(seed=seed, n=len(idx), alpha=best[0], test=best[1]["test"], val=best[1]["val"]))
            print(f"[soup] {ds} {k}-shot seed{seed}: " + " ".join(
                f"{s}={rec[f'{s}/soup_blended'][-1]['test']:.2f}" for s in sel), flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(rec, open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)
