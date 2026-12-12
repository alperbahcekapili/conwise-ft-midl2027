"""Why does averaging the 432 blended projectors work? Diagnostics per (dataset, K, seed).

Trains the 432-config grid exactly as the method does (no tail-SWA, 50 epochs, per-config
validation-selected blend), then measures, on the blended projectors W*_g = W0 + D_g:
  - blend:      distribution of alpha_g (alpha=0 means the config is the zero-shot model), per learning rate
  - geometry:   ||D_g||, pairwise cosine of the D_g, PCA of the D_g, ||mean D|| / mean ||D_g||
  - accuracy:   each config (test, val), the soup W0 + mean D, best-by-val single config,
                prediction ensemble (mean softmax of all 432), oracle best single (diagnostic)
  - diversity:  pairwise test-prediction disagreement between configs, and with the soup
  - controls:   soup direction rescaled to the typical individual norm, and best-by-val direction
                rescaled to the soup norm (separates "shrinkage" from "averaging out directions")
Writes <out>/<DS>_K<k>_s<seed>.json. Test labels are used only for these diagnostics.
"""
import argparse, itertools, json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import torch
import torch.nn.functional as F
import feature_store
from trainers import __dict__ as all_methods
from utils import load_cfg_from_cfg_file

YAML = dict(BTMRI="btmri", BUSI="busi", CHMNIST="chmnist", COVID_19="covid", CTKidney="ctkidney", DermaMNIST="dermamnist",
            KneeXray="kneexray", Kvasir="kvasir", LungColon="lungcolon", OCTMNIST="octmnist", RETINA="retina")
LRS = [5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2]
G432 = list(itertools.product(LRS, [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0], [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
ap = argparse.ArgumentParser()
ap.add_argument("--feature_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--shots", nargs="+", type=int, default=[1, 4, 16]); ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def probs(X, W, T, s=100.0):
    return F.softmax(s * F.normalize(X @ W, dim=-1) @ T, dim=-1)


for name in a.datasets:
    cfg = load_cfg_from_cfg_file("configs/trainers/ContrastivePlus/few_shot_1.yaml")
    cfg.update(load_cfg_from_cfg_file(f"configs/datasets/{YAML[name]}.yaml"))
    cfg["cache_bundles"] = False; cfg["swa_tail_epochs"] = 0
    method = all_methods[cfg["method"]](args=cfg)
    tmpl = method.resolve_hp_grid()[0]
    combos = [dict(tmpl, proj_lr=lr, supcon_lambda=l, supcon_temperature=t) for lr, l, t in G432]
    for k, seed in itertools.product(a.shots, a.seeds):
        path = f"{a.out}/{name}_K{k}_s{seed}.json"
        if os.path.exists(path): continue
        cfg["shots"] = k
        torch.manual_seed(seed)
        b = feature_store.load_bundle(a.feature_dir, name, k, seed, 100,
                                      use_biomedcoop_templates=bool(cfg.get("use_biomedcoop_templates", False)))
        res = method.train_with_combo_grid(b, combos, checkpoint_epochs=[50], tag=f"ana {name} {k} {seed}")[50]
        dev = "cuda"
        W0 = b["proj_init"].float().to(dev); T = b["text_weights_"].float().to(dev)
        Xt, yt = b["test_features_"].float().to(dev), b["test_labels_"].to(dev)
        Xv, yv = b["val_features"].float().to(dev), b["val_labels"].to(dev)
        Ws = torch.stack([r["proj"].float() for r in res]).to(dev)            # (G,768,512)
        alpha = [float(r["wise_alpha"]) if r["used_mix"] else 1.0 for r in res]
        D = (Ws - W0).reshape(len(res), -1)                                     # (G, 393216)
        n = D.norm(dim=1)
        acc = lambda W, X=Xt, y=yt: float((probs(X, W, T).argmax(-1) == y).float().mean() * 100)
        tests = [acc(W) for W in Ws]; vals = [acc(W, Xv, yv) for W in Ws]
        Wsoup = Ws.mean(0); Dbar = (Wsoup - W0).flatten()
        # geometry over configs that actually move (alpha > 0)
        mv = [i for i in range(len(res)) if n[i] > 1e-8]
        Dm = D[mv]; Dn = F.normalize(Dm, dim=1)
        C = Dn @ Dn.T
        off = C[~torch.eye(len(mv), dtype=torch.bool, device=dev)]
        Gc = Dm @ Dm.T; Gc = Gc - Gc.mean(0, keepdim=True) - Gc.mean(1, keepdim=True) + Gc.mean()
        ev = torch.linalg.eigvalsh(Gc).flip(0).clamp(min=0); evr = (ev / ev.sum()).cpu().tolist()
        # predictions and ensemble
        P = torch.stack([probs(Xt, W, T) for W in Ws])                          # (G,N,C)
        pred = P.argmax(-1)
        soup_pred = probs(Xt, Wsoup, T).argmax(-1)
        g = torch.Generator(device="cpu").manual_seed(0)
        ii = torch.randint(0, len(res), (3000,), generator=g); jj = torch.randint(0, len(res), (3000,), generator=g)
        dis = float((pred[ii] != pred[jj]).float().mean() * 100)
        dis_mv = None
        if len(mv) > 1:
            mvt = torch.tensor(mv)
            i2 = mvt[torch.randint(0, len(mv), (3000,), generator=g)]; j2 = mvt[torch.randint(0, len(mv), (3000,), generator=g)]
            dis_mv = float((pred[i2] != pred[j2]).float().mean() * 100)
        best_val = max(range(len(res)), key=lambda i: (vals[i], -i))
        mean_norm = float(n[mv].mean()) if mv else 0.0
        ctrl_soupdir = acc(W0 + (Dbar / Dbar.norm() * mean_norm).view_as(W0)) if Dbar.norm() > 0 and mean_norm > 0 else None
        Db = D[best_val]
        ctrl_bestshrunk = acc(W0 + (Db / Db.norm() * Dbar.norm()).view_as(W0)) if Db.norm() > 0 else None
        bylr = {}
        for lr in LRS:
            idx = [i for i, c in enumerate(G432) if c[0] == lr]
            bylr[str(lr)] = dict(alpha=st.mean(alpha[i] for i in idx), zero_frac=sum(alpha[i] == 0 for i in idx) / len(idx),
                                 norm=st.mean(float(n[i]) for i in idx), test=st.mean(tests[i] for i in idx))
        out = dict(dataset=name, K=k, seed=seed, n_cfg=len(res),
                   alpha=dict(mean=st.mean(alpha), zero_frac=sum(x == 0 for x in alpha) / len(alpha),
                              one_frac=sum(x == 1 for x in alpha) / len(alpha), hist={str(v): alpha.count(v) for v in sorted(set(alpha))}),
                   test=dict(zero_shot=acc(W0), soup=acc(Wsoup), ensemble=float((P.mean(0).argmax(-1) == yt).float().mean() * 100),
                             best_by_val=tests[best_val], indiv_mean=st.mean(tests), indiv_median=st.median(tests),
                             indiv_min=min(tests), indiv_max=max(tests), oracle_rank_of_soup=sum(t > acc(Wsoup) for t in tests),
                             ctrl_soup_direction_at_indiv_norm=ctrl_soupdir, ctrl_bestval_direction_at_soup_norm=ctrl_bestshrunk),
                   val=dict(soup=acc(Wsoup, Xv, yv), best=max(vals), n_tied_best=sum(v == max(vals) for v in vals), n_val=int(yv.numel())),
                   geometry=dict(n_moving=len(mv), mean_norm_moving=mean_norm, soup_norm=float(Dbar.norm()),
                                 soup_over_mean_norm=float(Dbar.norm()) / mean_norm if mean_norm else None,
                                 pairwise_cos_mean=float(off.mean()) if off.numel() else None,
                                 pairwise_cos_p10=float(off.quantile(0.1)) if off.numel() else None,
                                 pca_top1=evr[0] if evr else None, pca_top5=sum(evr[:5]) if evr else None),
                   diversity=dict(pairwise_disagree_all=dis, pairwise_disagree_moving=dis_mv,
                                  soup_vs_indiv_disagree=float((pred != soup_pred).float().mean() * 100)),
                   by_lr=bylr)
        json.dump(out, open(path + ".tmp", "w"), indent=1); os.replace(path + ".tmp", path)
        print(f"[ana] {name} K={k} s={seed}: soup {out['test']['soup']:.2f} ens {out['test']['ensemble']:.2f} "
              f"bestval {out['test']['best_by_val']:.2f} indiv mean {out['test']['indiv_mean']:.2f} alpha0 {out['alpha']['zero_frac']:.2f} "
              f"cos {out['geometry']['pairwise_cos_mean']}", flush=True)
