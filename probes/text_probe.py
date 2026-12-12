"""Are the text prototypes useful? Linear-head variants on the same cached features as ConWise-FT.

Same data, views, batch size (64), optimiser (Adam), epochs (50), logit scale (100) and selection
rule as ConWise-FT; only the classifier differs (the paper runs it with --swa_k 0, the default):
  rand768   head V (C x 768) on the normalised raw image feature h, random init, no text anywhere
  rand512   head U (C x 512) on the frozen zero-shot embedding z = norm(h W_init), random init
  text512   head U (C x 512) on z, initialised at the text prototypes T (alpha=0 is exactly zero-shot)
            and blended back towards T over the WiSE alpha grid, as ConWise-FT does for W
  text512nb text512 without the blend (alpha=1 only); read off the same training run
For each (variant, lr, seed) the (candidate, alpha) with the best val acc (ties: lower val loss) is kept.
Output: one JSON per dataset with every (K, variant, lr, seed) result.
Paper rows (Table 1): rand512 = frozen W_init + random class vectors; text512nb = frozen W_init +
text-init class vectors; text512 = the same + blend to text. rand768 is not reported.

usage: python probes/text_probe.py --root FEATURES --out OUT/probe_frozen_projection --datasets BTMRI BUSI ..."""
import argparse, json, math, os, time
import torch, torch.nn.functional as F

LRS = [5e-4, 7.5e-4, 1e-3, 5e-3, 1e-2]
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
EPOCHS, BATCH, SCALE, SWA_K = 50, 64, 100.0, 0


def train_head(x, y, init, val_x, val_y, test_x, test_y, anchor, blend, seed, dev):
    """x: (N,D) normalised inputs; init: (C,D) start; anchor: (C,D) blend target or None.
    Trains len(LRS) heads at once; returns one result dict per lr (and an alpha=1-only copy)."""
    H = len(LRS)
    U = init.unsqueeze(0).repeat(H, 1, 1).clone().requires_grad_(True)       # (H,C,D)
    lr = torch.tensor(LRS, device=dev).view(H, 1, 1)
    m = torch.zeros_like(U); v = torch.zeros_like(U); t = 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    g = torch.Generator(device=dev).manual_seed(seed)
    steps = x.shape[0] // BATCH
    swa = []

    def logits(W, inp):                    # W (H,C,D), inp (B,D) -> (H,B,C)
        return SCALE * torch.matmul(inp, F.normalize(W, dim=-1).transpose(1, 2))

    for ep in range(EPOCHS):
        perm = torch.randperm(x.shape[0], device=dev, generator=g)
        xs, ys = x[perm], y[perm]
        for i in range(steps):
            xb, yb = xs[i * BATCH:(i + 1) * BATCH], ys[i * BATCH:(i + 1) * BATCH]
            lg = logits(U, xb)
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.repeat(H), reduction="none").view(H, -1).mean(1).sum()
            grad, = torch.autograd.grad(loss, U)
            with torch.no_grad():
                t += 1
                m.mul_(b1).add_(grad, alpha=1 - b1); v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                U.add_(-(lr / (1 - b1 ** t)) * m / ((v.sqrt() / math.sqrt(1 - b2 ** t)).add_(eps)))
        if SWA_K and ep >= EPOCHS - SWA_K:
            swa.append(U.detach().clone())

    @torch.no_grad()
    def evaluate(W, inp, lab):             # -> acc (H,), loss (H,)
        lg = logits(W, inp)
        acc = (lg.argmax(-1) == lab).float().mean(1) * 100
        ls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.repeat(H), reduction="none").view(H, -1).mean(1)
        return acc, ls

    cands = [("current", U.detach())] + ([("swa_tail", torch.stack(swa).mean(0))] if swa else [])
    out = {"blend": [None] * H, "noblend": [None] * H}
    for key, alphas in (("blend", ALPHAS if blend else [1.0]), ("noblend", [1.0])):
        best = [(-1.0, float("inf"), None, None)] * H
        for name, cand in cands:
            for a in alphas:
                W = cand if a == 1.0 else (1 - a) * anchor.unsqueeze(0) + a * cand
                va, vl = evaluate(W, val_x, val_y)
                ta, _ = evaluate(W, test_x, test_y)
                for h in range(H):
                    if va[h] > best[h][0] or (va[h] == best[h][0] and vl[h] < best[h][1]):
                        best[h] = (float(va[h]), float(vl[h]), (name, a), float(ta[h]))
        out[key] = [dict(lr=LRS[h], val_acc=b[0], val_loss=b[1], cand=b[2][0], alpha=b[2][1], test_acc=b[3])
                    for h, b in enumerate(best)]
    return out


def run_dataset(root, ds, shots, seeds, dev):
    s = torch.load(f"{root}/{ds}/shared.pt", map_location=dev, weights_only=False)
    P = s["proj_init"].float()                                   # (768,512)
    T = F.normalize(s["text_weights"].float().T, dim=-1)         # (C,512)
    C = T.shape[0]
    th = s["test_features"].float(); ty = s["test_labels"].to(dev)
    th_n, tz = F.normalize(th, dim=-1), F.normalize(th @ P, dim=-1)
    zs = float(((tz @ T.T).argmax(1) == ty).float().mean() * 100)
    res = dict(dataset=ds, C=C, zero_shot=zs, runs=[])
    for k in shots:
        for seed in seeds:
            f = torch.load(f"{root}/{ds}/shot_{k}-seed_{seed}_nv100.pt", map_location=dev, weights_only=False)
            x, y = f["features"].float(), f["labels"].to(dev)
            vx, vy = f["val_features"].float(), f["val_labels"].to(dev)
            xn, xz = F.normalize(x, dim=-1), F.normalize(x @ P, dim=-1)
            vn, vz = F.normalize(vx, dim=-1), F.normalize(vx @ P, dim=-1)
            torch.manual_seed(1000 + seed)
            r768 = torch.randn(C, 768, device=dev) * 0.01
            r512 = torch.randn(C, 512, device=dev) * 0.01
            t0 = time.time()
            a = train_head(xn, y, r768, vn, vy, th_n, ty, None, False, seed, dev)["noblend"]
            b = train_head(xz, y, r512, vz, vy, tz, ty, None, False, seed, dev)["noblend"]
            c = train_head(xz, y, T.clone(), vz, vy, tz, ty, T, True, seed, dev)
            for name, rows in (("rand768", a), ("rand512", b), ("text512", c["blend"]), ("text512nb", c["noblend"])):
                for r in rows:
                    res["runs"].append(dict(K=k, seed=seed, variant=name, **r))
            print(f"{ds} K={k} seed={seed} {time.time() - t0:.1f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--swa_k", type=int, default=0, help="tail-SWA window; 0 (the paper) disables it")
    a = ap.parse_args()
    SWA_K = a.swa_k
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        r = run_dataset(a.root, ds, a.shots, a.seeds, dev)
        json.dump(r, open(f"{a.out}/{ds}.json", "w"), indent=1)
        print(f">>> wrote {a.out}/{ds}.json", flush=True)
