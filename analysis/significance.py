"""Significance tests of the paper (Section "Statistical tests").

ConWise-FT (whole-grid average) against
  * the linear probe and the text-free variant: paired over 11 datasets x 3 seeds,
    hierarchical bootstrap (datasets, then seeds; 95% interval, 10,000 draws) and
    Wilcoxon signed-rank, Holm-corrected over the five shot counts;
  * BiomedCoOp and Evi-Steer: Wilcoxon over their published per-dataset means.
The linear probe's learning rate is selected as in make_tables.py; the text-free
variant averages its grid like ConWise-FT.

usage: python analysis/significance.py
"""
import os, random, statistics as st, sys
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import NAME, K, soup, probe, notext_soup
# BiomedCoOp per-dataset (its supplementary Table S8)
BCOOP = dict(btmri=[65.08,70.57,77.23,78.55,83.3], busi=[50.71,50.71,59.32,63.27,70.34], covid=[72.64,71.53,73.28,76.26,78.72],
             ctkidney=[56.13,64.21,66.5,77.16,83.20], dermamnist=[58.64,57.17,60.07,61.98,62.59], kvasir=[62.17,67.25,74.08,77.72,78.89],
             chmnist=[59.82,59.79,71.19,74.78,79.05], lungcolon=[77.56,77.74,85.60,88.77,92.68], retina=[36.64,38.67,45.58,56.47,61.28],
             kneexray=[36.13,37.72,35.91,37.7,39.69], octmnist=[51.83,55.03,54.73,58.87,66.93])
# Evi-Steer per-dataset (its Table 1), K=4,8,16
EVI = dict(btmri=[78.28,83.42,86.39], busi=[65.54,72.74,73.16], covid=[69.93,74.69,73.44], ctkidney=[71.98,77.71,90.11],
           kvasir=[74.22,79.64,82.33], chmnist=[75.29,82.78,84.22], lungcolon=[86.12,90.39,92.05], retina=[49.19,62.22,68.53], octmnist=[72.33,72.40,80.37])

def cw(ds, k):
    # final method: uniform average of the blended projectors of the whole 432-config grid
    return soup(ds, k)


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); m = len(ps); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj

def paired(name, other):
    random.seed(0); rows = []
    for k in K:
        D = {ds: [a - b for a, b in zip(cw(ds, k), other(ds, k))] for ds in NAME}
        flat = [x for v in D.values() for x in v]
        bs = sorted(st.mean(random.choice(D[d]) for d in [random.choice(list(D)) for _ in D] for _ in range(3)) for _ in range(10000))
        rows.append((k, st.mean(flat), bs[249], bs[9749], wilcoxon(flat).pvalue, sum(st.mean(v) > 0 for v in D.values())))
    adj = holm([r[4] for r in rows])
    print(f"\n== ConWise-FT vs {name}: paired over 11 datasets x 3 seeds")
    for r, a in zip(rows, adj):
        print(f"K={r[0]:<2d} diff {r[1]:+6.2f}  95% CI [{r[2]:+6.2f}, {r[3]:+6.2f}]  Wilcoxon p={r[4]:.4f}  Holm p={a:.4f}  won {r[5]}/11")

def vs_published(name, table, ks):
    print(f"\n== ConWise-FT vs {name}: Wilcoxon over per-dataset means")
    ps, rows = [], []
    for i, k in enumerate(ks):
        dd = [st.mean(cw(ds, k)) - table[ds][i] for ds in table]
        p = wilcoxon(dd).pvalue; ps.append(p); rows.append((k, st.mean(dd), p, sum(x > 0 for x in dd), len(dd)))
    for r, a in zip(rows, holm(ps)):
        print(f"K={r[0]:<2d} diff {r[1]:+6.2f}  Wilcoxon p={r[2]:.4f}  Holm p={a:.4f}  won {r[3]}/{r[4]}")

label = "linear probe (learning rate selected on validation)"
print(f"\n[{label}] means: " + " ".join(f"{st.mean(st.mean(probe(ds, k, 'lp768w', 'probe_linear')) for ds in NAME):.2f}" for k in K))
paired(label, lambda ds, k: probe(ds, k, "lp768w", "probe_linear"))
label = "text-free variant, 432-grid blend-and-average"
print(f"\n[{label}] means: " + " ".join(f"{st.mean(st.mean(notext_soup(ds, k)) for ds in NAME):.2f}" for k in K))
paired(label, notext_soup)
vs_published("BiomedCoOp (Table S8)", BCOOP, K)
vs_published("Evi-Steer (Table 1, 9 datasets)", EVI, [4, 8, 16])
