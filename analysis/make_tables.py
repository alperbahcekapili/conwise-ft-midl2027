"""Regenerate the numbers of every results table in the paper from results/.

usage: python analysis/make_tables.py [--results results]

Reads only the aggregated per-run outputs shipped in results/ (or the same files
written by your own runs, laid out the same way; see README.md). Selection rules:
  * ConWise-FT and its ablations: no configuration is selected (grid average).
  * The text-free variant (learned class vectors) is averaged the same way.
  * Per-cell selection, linear probe and the frozen-projection variants: the configuration
    with the highest validation accuracy averaged over seeds, ties broken by lower
    mean validation loss; exact ties are averaged.
Test labels enter no choice. The "best on test" numbers are diagnostics only.
"""
import argparse, csv, json, os, statistics as st
from collections import defaultdict

NAME = dict(btmri="BTMRI", busi="BUSI", chmnist="CHMNIST", covid="COVID_19", ctkidney="CTKidney",
            dermamnist="DermaMNIST", kneexray="KneeXray", kvasir="Kvasir", lungcolon="LungColon",
            octmnist="OCTMNIST", retina="RETINA")
PRETTY = dict(btmri="BTMRI", busi="BUSI", chmnist="CHMNIST", covid="COVID-QU-Ex", ctkidney="CTKidney",
              dermamnist="DermaMNIST", kneexray="KneeXray", kvasir="Kvasir", lungcolon="LC25000",
              octmnist="OCTMNIST", retina="RETINA")
DS, K, SEEDS = list(NAME), [1, 2, 4, 8, 16], [1, 2, 3]
NINE = [d for d in DS if d not in ("dermamnist", "kneexray")]      # Evi-Steer's 9 datasets
ZERO_SHOT_BIOMEDCOOP = 52.27      # BiomedCLIP + prompt ensemble, as reported by BiomedCoOp
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# ---------------------------------------------------------------- loaders
def soup(ds, k, key="g432/soup_blended", src="fewshot_soup"):
    """per-seed test accuracy of a grid-average variant (run_soup.py output)"""
    j = json.load(open(f"{R}/{src}/{ds}/shots_{k}.json"))[key]
    return [x["test"] for x in sorted(j, key=lambda x: x["seed"])]


def sweep_rows(ds, k, src):
    """main.py sweep CSV rows at epoch 50"""
    return [r for r in csv.DictReader(open(f"{R}/{src}/{ds}/shots_{k}/{NAME[ds]}.csv")) if r["epochs"] == "50"]


def sweep_selected(ds, k, src="sweep_grid432"):
    r = sweep_rows(ds, k, src)
    b = max(r, key=lambda y: (float(y["mean_val"]), -float(y["mean_val_loss"])))
    return json.loads(b["per_seed_acc"])


def sweep_oracle(ds, k, src="sweep_grid432"):
    return max(float(y["mean_acc"]) for y in sweep_rows(ds, k, src))


def sweep_config(ds, k, lr, lam, tau, src="sweep_grid18"):
    r = [y for y in sweep_rows(ds, k, src) if float(y["proj_lr"]) == lr and float(y["supcon_lambda"]) == lam
         and float(y["supcon_temperature"]) == tau]
    assert len(r) == 1, (ds, k, len(r))
    return json.loads(r[0]["per_seed_acc"])


def probe(ds, k, variant, src):
    """text_probe*.py output, configuration selected per (dataset, K) on mean val over seeds"""
    runs = json.load(open(f"{R}/{src}/{NAME[ds]}.json"))["runs"]
    g = defaultdict(list)
    for r in runs:
        if r["K"] == k and r["variant"] == variant:
            g[(r["lr"], r.get("lam"), r.get("tau"))].append(r)
    cf = [(st.mean(x["val_acc"] for x in v), -st.mean(x["val_loss"] for x in v), c) for c, v in g.items()]
    b = max(cf, key=lambda c: c[:2]); ties = [c[2] for c in cf if c[:2] == b[:2]]
    return [st.mean(next(x["test_acc"] for x in g[c] if x["seed"] == s) for c in ties) for s in SEEDS]


# ---------------------------------------------------------------- helpers
def avg_row(per_seed, dss=DS, ks=K):
    """dataset-averaged mean per K, plus std over seeds of the dataset-averaged accuracy"""
    m = [st.mean(st.mean(per_seed(d, k)) for d in dss) for k in ks]
    sd = [st.stdev([st.mean(per_seed(d, k)[i] for d in dss) for i in range(len(SEEDS))]) for k in ks]
    return m, sd


def fmt(vals):
    return " ".join(f"{v:6.2f}" for v in vals)


def line(name, m, ref=None, sd=None):
    s = f"{name:44s} {fmt(m)} | mean {st.mean(m):6.2f}"
    if ref is not None:
        s += f" | delta {st.mean(m) - ref:+.2f}"
    if sd is not None:
        s += f" | seed std {fmt(sd)}"
    print(s)


CW = lambda d, k: soup(d, k)
LP = lambda d, k: probe(d, k, "lp768w", "probe_linear")


def notext_soup(ds, k):
    """text_probe3.py output: text-free variant, 432-grid blend-and-average (no selection)"""
    runs = json.load(open(f"{R}/probe_notext_soup/{NAME[ds]}.json"))["runs"]
    return [next(r["test_acc"] for r in runs if r["K"] == k and r["seed"] == s) for s in SEEDS]


NOTEXT = notext_soup


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=R)
    R = ap.parse_args().results

    hdr = f"{'':44s} " + " ".join(f"K={k:<4d}" for k in K)
    cw_m, cw_sd = avg_row(CW)
    ref = st.mean(cw_m)

    print("=== Table 1: references and variants (11 datasets, 3 seeds)")
    print(hdr)
    line("Zero-shot (BiomedCoOp's reported number)", [ZERO_SHOT_BIOMEDCOOP] * 5, ref)
    line("Linear probe on h (images only)", avg_row(LP)[0], ref)
    line("ConWise-FT", cw_m, ref)
    line("Learned class vectors, no text", avg_row(NOTEXT)[0], ref)
    line("Frozen W_init, random class vectors", avg_row(lambda d, k: probe(d, k, "rand512", "probe_frozen_projection"))[0], ref)
    line("Frozen W_init, text-init class vectors", avg_row(lambda d, k: probe(d, k, "text512nb", "probe_frozen_projection"))[0], ref)
    line("  + blend to text", avg_row(lambda d, k: probe(d, k, "text512", "probe_frozen_projection"))[0], ref)
    zs = st.mean(json.load(open(f"{R}/probe_frozen_projection/{NAME[d]}.json"))["zero_shot"] for d in DS)
    print(f"(zero-shot of the same text prototypes, from our features: {zs:.2f})")

    print("\n=== Table 2: our rows (mean, and std over seeds of the dataset-averaged accuracy)")
    print(hdr)
    lp_m, lp_sd = avg_row(LP)
    line("Linear probe", lp_m, sd=lp_sd)
    line("ConWise-FT", cw_m, sd=cw_sd)

    print("\n=== Table 3 (cost): accuracy columns")
    nine = avg_row(CW, NINE, [4, 8, 16])[0]
    print(f"Acc_11 (11 datasets, K=1..16) {ref:.2f}   Acc_9 (Evi-Steer's 9 datasets, K=4..16) {st.mean(nine):.2f}")

    print("\n=== Table 4: components and the grid average")
    print(hdr)
    abl = lambda key: (lambda d, k: soup(d, k, key, "fewshot_soup_ablation"))
    line("ConWise-FT (average of 432 blended)", cw_m, ref)
    line(" without SupCon (48 configs, lambda=0)", avg_row(abl("g432_nosupcon/soup_blended"))[0], ref)
    line(" without blend (alpha_g = 1)", avg_row(abl("g432/soup_noblend"))[0], ref)
    line(" one blend after averaging", avg_row(abl("g432/soup_raw"))[0], ref)
    line("Per-cell selection from the 432 grid", avg_row(sweep_selected)[0], ref)
    line("One default config (1e-3, 1, 0.05)", avg_row(lambda d, k: sweep_config(d, k, 1e-3, 1.0, 0.05))[0], ref)
    line("(check: g432 average from the ablation run)", avg_row(abl("g432/soup_blended"))[0], ref)

    print("\n=== Appendix: ConWise-FT per dataset (mean over 3 seeds)")
    print(f"{'':12s} " + " ".join(f"K={k:<4d}" for k in K))
    for d in DS:
        print(f"{PRETTY[d]:12s} {fmt([st.mean(CW(d, k)) for k in K])}")
    print(f"{'Average':12s} {fmt(cw_m)}")

    print("\n=== Appendix: Evi-Steer's 9 datasets, K=4,8,16")
    m9, sd9 = avg_row(CW, NINE, [4, 8, 16])
    print("ConWise-FT " + "  ".join(f"{a:.2f} +- {s:.2f}" for a, s in zip(m9, sd9)))

    print("\n=== Appendix: selection regret on the 432 grid (best-on-test minus val-selected)")
    reg = [st.mean(sweep_oracle(d, k) for d in DS) - st.mean(st.mean(sweep_selected(d, k)) for d in DS) for k in K]
    print(f"{'':12s} {fmt(reg)}")

    print("\n=== Appendix: base-to-novel (16 shots, 3 seeds)")
    hm = lambda b, n: 2 * b * n / (b + n)
    rows = {}
    for d in DS:
        f = f"{R}/b2n/b2n_{d}.csv"                       # one run per dataset (shipped results)
        f = f if os.path.exists(f) else f"{R}/b2n/b2n_summary.csv"   # one run over all datasets
        r = next(x for x in csv.DictReader(open(f)) if x["dataset"] == d)
        rows[d] = (float(r["base"]), float(r["new"]))
        print(f"{PRETTY[d]:12s} base {rows[d][0]:6.2f} novel {rows[d][1]:6.2f} HM {hm(*rows[d]):6.2f}")
    for name, dss in [("Average", DS), ("10 datasets (no BUSI)", [d for d in DS if d != "busi"])]:
        B, N = st.mean(rows[d][0] for d in dss), st.mean(rows[d][1] for d in dss)
        print(f"{name:22s} base {B:6.2f} novel {N:6.2f} HM {hm(B, N):6.2f}")

    print("\n=== Table: domain generalization (16 shots, 3 seeds)")
    dg = list(csv.DictReader(open(f"{R}/dg/dg_summary.csv")))
    for r in dg:
        print(f"{r['source']:6s} -> {r['dataset']:8s} {float(r['mean_test']):6.2f} +- {float(r['std_test']):.2f}")
    tg = [float(r["mean_test"]) for r in dg if r["dataset"] != r["source"]]
    print(f"average over the {len(tg)} targets: {st.mean(tg):.2f}")

    print("\n=== Appendix: why the grid average works (6 datasets, seeds 1-2)")
    soup_analysis()


def soup_analysis():
    by = defaultdict(list)
    for f in sorted(os.listdir(f"{R}/soup_analysis")):
        r = json.load(open(f"{R}/soup_analysis/{f}"))
        by[r["K"]].append(r)
    m = lambda L, f: st.mean(f(x) for x in L)
    for k in sorted(by):
        L = by[k]
        print(f"-- K={k} ({len(L)} runs)")
        print(f"validation images per run {m(L, lambda r: r['val']['n_val']):.0f}; "
              f"configs tied at best val {m(L, lambda r: r['val']['n_tied_best']):.0f} of 432")
        print(f"test: zero-shot {m(L, lambda r: r['test']['zero_shot']):.2f} | mean of 432 {m(L, lambda r: r['test']['indiv_mean']):.2f} "
              f"| selected on val {m(L, lambda r: r['test']['best_by_val']):.2f} | grid average {m(L, lambda r: r['test']['soup']):.2f} "
              f"| ensemble {m(L, lambda r: r['test']['ensemble']):.2f} | best on test (diagnostic) {m(L, lambda r: r['test']['indiv_max']):.2f}")
        print(f"configs below the grid average {m(L, lambda r: 100 * (1 - r['test']['oracle_rank_of_soup'] / r['n_cfg'])):.0f}%")
        print(f"mean pairwise cosine of D_g {m(L, lambda r: r['geometry']['pairwise_cos_mean']):.2f}; "
              f"variance in first / first five components {100 * m(L, lambda r: r['geometry']['pca_top1']):.0f} / "
              f"{100 * m(L, lambda r: r['geometry']['pca_top5']):.0f}%; "
              f"|mean D| / mean |D_g| {m(L, lambda r: r['geometry']['soup_over_mean_norm']):.2f}; "
              f"two configs disagree on {m(L, lambda r: r['diversity']['pairwise_disagree_all']):.1f}% of test images")
        print(f"averaged direction at mean individual norm {m(L, lambda r: r['test']['ctrl_soup_direction_at_indiv_norm'] or 0):.2f}; "
              f"selected config's direction at averaged norm {m(L, lambda r: r['test']['ctrl_bestval_direction_at_soup_norm'] or 0):.2f}; "
              f"mean blend coefficient {m(L, lambda r: r['alpha']['mean']):.2f}")
        print("by learning rate: " + "  ".join(
            f"{lr}: alpha={m(L, lambda r: r['by_lr'][lr]['alpha']):.2f} |D|={m(L, lambda r: r['by_lr'][lr]['norm']):.2f}"
            for lr in ["5e-05", "0.0001", "0.00025", "0.0005", "0.001", "0.0025", "0.005", "0.01"]))


if __name__ == "__main__":
    main()
