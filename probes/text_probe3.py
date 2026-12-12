"""Text-free variant under the final recipe: ConWise-FT with the text prototypes replaced by learnable class
vectors (random init), trained on the same 432-configuration grid (lr x lambda x tau), 50 epochs, no tail-SWA.
Each configuration's W is blended towards W_init with alpha chosen on validation (val acc, ties by val loss,
as in the method); the blended W and the learned class vectors U are then averaged uniformly over the grid
(all configurations share one initialisation of W and U). Reports the averaged model per (K, seed).
Paper row (Table 1): learned class vectors, no text.

usage: python probes/text_probe3.py --root FEATURES --out OUT/probe_notext_soup --datasets BTMRI BUSI ..."""
import argparse, itertools, json, os, time
import sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # imports from text_probe2.py next to this file
from text_probe2 import supcon, Adam, EPOCHS, BATCH, SCALE, ALPHAS

GRID = list(itertools.product([5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2],
                              [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
                              [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))   # the paper's 432-config grid
NORM_U = False


def fwd(Wp, Up, inp):
    z = F.normalize(torch.matmul(inp, Wp), dim=-1)
    return z, SCALE * torch.matmul(z, F.normalize(Up, dim=-1).transpose(-1, -2))


@torch.no_grad()
def ev(Wp, Up, inp, lab, C):
    _, o = fwd(Wp, Up, inp)
    H = o.shape[0]
    acc = (o.argmax(-1) == lab).float().mean(1) * 100
    loss = F.cross_entropy(o.reshape(-1, C), lab.repeat(H), reduction="none").view(H, -1).mean(1)
    return acc, loss


def run_notext_soup(x, y, C, P0, val, test, seed, dev):
    H = len(GRID)
    lr = torch.tensor([c[0] for c in GRID], device=dev); lam = torch.tensor([c[1] for c in GRID], device=dev)
    tau = torch.tensor([c[2] for c in GRID], device=dev)
    torch.manual_seed(1000 + seed)
    W = P0.unsqueeze(0).repeat(H, 1, 1).clone().requires_grad_(True)
    U = (torch.randn(C, P0.shape[1], device=dev) * 0.01).unsqueeze(0).repeat(H, 1, 1).requires_grad_(True)
    opt = Adam([W, U], lr); g = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(EPOCHS):
        perm = torch.randperm(x.shape[0], device=dev, generator=g)
        for i in range(x.shape[0] // BATCH):
            idx = perm[i * BATCH:(i + 1) * BATCH]; z, o = fwd(W, U, x[idx])
            ce = F.cross_entropy(o.reshape(-1, C), y[idx].repeat(H), reduction="none").view(H, -1).mean(1)
            loss = (ce + lam * supcon(z, y[idx], tau)).sum()
            opt.step(torch.autograd.grad(loss, [W, U]))
    W, U = W.detach(), U.detach()
    best_acc = torch.full((H,), -1.0, device=dev); best_loss = torch.full((H,), float("inf"), device=dev)
    best_a = torch.ones(H, device=dev)
    for a in ALPHAS:                                   # per-config blend, chosen on validation
        va, vl = ev((1 - a) * P0 + a * W, U, *val, C)
        better = (va > best_acc) | ((va == best_acc) & (vl < best_loss))
        best_acc = torch.where(better, va, best_acc); best_loss = torch.where(better, vl, best_loss)
        best_a = torch.where(better, torch.full_like(best_a, a), best_a)
    Wb = (1 - best_a.view(H, 1, 1)) * P0 + best_a.view(H, 1, 1) * W
    Ws = Wb.mean(0, keepdim=True)
    Us = (F.normalize(U, dim=-1) if NORM_U else U).mean(0, keepdim=True)   # NORM_U: unit-norm class vectors before averaging
    va, _ = ev(Ws, Us, *val, C); ta, _ = ev(Ws, Us, *test, C)
    return dict(val_acc=float(va[0]), test_acc=float(ta[0]), alpha_mean=float(best_a.mean()))


def run_dataset(root, ds, shots, seeds, dev):
    s = torch.load(f"{root}/{ds}/shared.pt", map_location=dev, weights_only=False)
    P0 = s["proj_init"].float(); C = s["text_weights"].shape[1]
    tx, ty = s["test_features"].float(), s["test_labels"].to(dev)
    res = dict(dataset=ds, C=C, runs=[])
    for k in shots:
        for seed in seeds:
            f = torch.load(f"{root}/{ds}/shot_{k}-seed_{seed}_nv100.pt", map_location=dev, weights_only=False)
            x, y = f["features"].float(), f["labels"].to(dev)
            val = (f["val_features"].float(), f["val_labels"].to(dev)); test = (tx, ty)
            t0 = time.time()
            r = run_notext_soup(x, y, C, P0, val, test, seed, dev)
            res["runs"].append(dict(K=k, seed=seed, variant="notext_soup_normu" if NORM_U else "notext_soup", **r))
            print(f"{ds} K={k} seed={seed} test={r['test_acc']:.2f} {time.time() - t0:.1f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--swa_k", type=int, default=0, help="unused (no tail-SWA)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        json.dump(run_dataset(a.root, ds, a.shots, a.seeds, dev), open(f"{a.out}/{ds}.json", "w"), indent=1)
        print(f">>> wrote {a.out}/{ds}.json", flush=True)


if __name__ == "__main__":
    main()
