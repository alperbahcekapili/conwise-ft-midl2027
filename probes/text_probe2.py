"""Matched-budget text probe: no-text variants with the same 18-configuration budget as ConWise-FT.
  lp768w  linear cosine head (C x 768) on h, random init, CE, 18 learning rates log-spaced in [1e-4, 3e-2]
  notext  ConWise-FT with the text prototypes replaced by learnable class vectors (random init):
          trainable W (init W_init) and U (C x 512), CE + lambda*SupCon on norm(hW), the same 18-point grid
          (lr x lambda x tau) and blend of W towards W_init. Everything else as in text_probe.py.
The paper runs it with --swa_k 0 (the default), so no tail-SWA candidate enters the selection.
Paper row (Table 1): lp768w = linear probe on h. The notext variant trained alongside is not
reported; the paper's text-free row is text_probe3.py.

usage: python probes/text_probe2.py --root FEATURES --out OUT/probe_linear --datasets BTMRI BUSI ..."""
import argparse, json, math, os, time, itertools
import torch, torch.nn.functional as F

EPOCHS, BATCH, SCALE, SWA_K = 50, 64, 100.0, 0
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
LP_LRS = [float(x) for x in torch.logspace(math.log10(1e-4), math.log10(3e-2), 18)]
GRID = list(itertools.product([5e-4, 7.5e-4, 1e-3], [0.1, 0.5, 1.0], [0.05, 0.1]))   # lr, lambda, tau


def supcon(feats, labels, temp):           # batched SupCon over H configurations
    H, B, _ = feats.shape
    logits = torch.bmm(feats, feats.transpose(1, 2)) / temp.view(H, 1, 1)
    lab = labels.view(-1, 1); mask = torch.eq(lab, lab.T).float()
    lm = torch.ones_like(mask); lm.fill_diagonal_(0); mp = mask * lm
    log_prob = logits - torch.logsumexp(logits.masked_fill(lm == 0, float("-inf")), dim=2, keepdim=True)
    pc = mp.sum(1); hp = (pc > 0).float()
    mlpp = (mp.unsqueeze(0) * log_prob).sum(2) / pc.clamp_min(1.0) * hp
    return -mlpp.sum(1) / hp.sum().clamp_min(1.0)


class Adam:
    def __init__(s, params, lr):
        s.p, s.lr, s.t = params, lr, 0
        s.m = [torch.zeros_like(p) for p in params]; s.v = [torch.zeros_like(p) for p in params]
    @torch.no_grad()
    def step(s, grads):
        s.t += 1
        for p, g, m, v in zip(s.p, grads, s.m, s.v):
            m.mul_(0.9).add_(g, alpha=0.1); v.mul_(0.999).addcmul_(g, g, value=0.001)
            lr = s.lr.view(-1, *([1] * (p.dim() - 1)))
            p.add_(-(lr / (1 - 0.9 ** s.t)) * m / ((v.sqrt() / math.sqrt(1 - 0.999 ** s.t)).add_(1e-8)))


def select(H, cands, evaluate, val, test):
    best = [(-1.0, float("inf"), None, None)] * H
    for name, a, params in cands:
        va, vl = evaluate(params, *val); ta, _ = evaluate(params, *test)
        for h in range(H):
            if va[h] > best[h][0] or (va[h] == best[h][0] and vl[h] < best[h][1]):
                best[h] = (float(va[h]), float(vl[h]), (name, a), float(ta[h]))
    return best


def run_lp(x, y, C, val, test, seed, dev):
    H = len(LP_LRS); lr = torch.tensor(LP_LRS, device=dev)
    torch.manual_seed(1000 + seed)
    V = (torch.randn(C, x.shape[1], device=dev) * 0.01).unsqueeze(0).repeat(H, 1, 1).requires_grad_(True)
    opt = Adam([V], lr); g = torch.Generator(device=dev).manual_seed(seed); swa = []
    lg = lambda W, inp: SCALE * torch.matmul(F.normalize(inp, dim=-1), F.normalize(W, dim=-1).transpose(1, 2))
    for ep in range(EPOCHS):
        perm = torch.randperm(x.shape[0], device=dev, generator=g)
        for i in range(x.shape[0] // BATCH):
            idx = perm[i * BATCH:(i + 1) * BATCH]; o = lg(V, x[idx])
            loss = F.cross_entropy(o.reshape(-1, C), y[idx].repeat(H), reduction="none").view(H, -1).mean(1).sum()
            opt.step(torch.autograd.grad(loss, [V]))
        if SWA_K and ep >= EPOCHS - SWA_K: swa.append(V.detach().clone())
    @torch.no_grad()
    def ev(W, inp, lab):
        o = lg(W, inp)
        return (o.argmax(-1) == lab).float().mean(1) * 100, F.cross_entropy(o.reshape(-1, C), lab.repeat(H), reduction="none").view(H, -1).mean(1)
    best = select(H, [("current", 1.0, V.detach())] + ([("swa_tail", 1.0, torch.stack(swa).mean(0))] if swa else []), ev, val, test)
    return [dict(lr=LP_LRS[h], val_acc=b[0], val_loss=b[1], cand=b[2][0], alpha=b[2][1], test_acc=b[3]) for h, b in enumerate(best)]


def run_notext(x, y, C, P0, val, test, seed, dev):
    H = len(GRID)
    lr = torch.tensor([c[0] for c in GRID], device=dev); lam = torch.tensor([c[1] for c in GRID], device=dev)
    tau = torch.tensor([c[2] for c in GRID], device=dev)
    torch.manual_seed(1000 + seed)
    W = P0.unsqueeze(0).repeat(H, 1, 1).clone().requires_grad_(True)
    U = (torch.randn(C, P0.shape[1], device=dev) * 0.01).unsqueeze(0).repeat(H, 1, 1).requires_grad_(True)
    opt = Adam([W, U], lr); g = torch.Generator(device=dev).manual_seed(seed); swa = []
    def fwd(Wp, Up, inp):
        z = F.normalize(torch.matmul(inp, Wp), dim=-1)
        return z, SCALE * torch.matmul(z, F.normalize(Up, dim=-1).transpose(1, 2))
    for ep in range(EPOCHS):
        perm = torch.randperm(x.shape[0], device=dev, generator=g)
        for i in range(x.shape[0] // BATCH):
            idx = perm[i * BATCH:(i + 1) * BATCH]; z, o = fwd(W, U, x[idx])
            ce = F.cross_entropy(o.reshape(-1, C), y[idx].repeat(H), reduction="none").view(H, -1).mean(1)
            loss = (ce + lam * supcon(z, y[idx], tau)).sum()
            opt.step(torch.autograd.grad(loss, [W, U]))
        if SWA_K and ep >= EPOCHS - SWA_K: swa.append((W.detach().clone(), U.detach().clone()))
    @torch.no_grad()
    def ev(params, inp, lab):
        _, o = fwd(params[0], params[1], inp)
        return (o.argmax(-1) == lab).float().mean(1) * 100, F.cross_entropy(o.reshape(-1, C), lab.repeat(H), reduction="none").view(H, -1).mean(1)
    pairs = [("current", (W.detach(), U.detach()))]
    if swa:
        pairs.append(("swa_tail", (torch.stack([a for a, _ in swa]).mean(0), torch.stack([b for _, b in swa]).mean(0))))
    cands = []
    for name, (Wc, Uc) in pairs:
        for a in ALPHAS:
            cands.append((name, a, ((1 - a) * P0.unsqueeze(0) + a * Wc, Uc)))
    best = select(H, cands, ev, val, test)
    return [dict(lr=GRID[h][0], lam=GRID[h][1], tau=GRID[h][2], val_acc=b[0], val_loss=b[1], cand=b[2][0], alpha=b[2][1], test_acc=b[3])
            for h, b in enumerate(best)]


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
            for r in run_lp(x, y, C, val, test, seed, dev): res["runs"].append(dict(K=k, seed=seed, variant="lp768w", **r))
            for r in run_notext(x, y, C, P0, val, test, seed, dev): res["runs"].append(dict(K=k, seed=seed, variant="notext", **r))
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
        json.dump(run_dataset(a.root, ds, a.shots, a.seeds, dev), open(f"{a.out}/{ds}.json", "w"), indent=1)
        print(f">>> wrote {a.out}/{ds}.json", flush=True)
