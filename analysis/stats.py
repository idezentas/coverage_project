"""İstatistik: Kruskal-Wallis (genel) + eşli Wilcoxon işaretli sıralar (aynı haritalar -> eşli),
Holm düzeltmeli p ve eşli rank-biserial etki büyüklüğü.  Çıktı: results/stats_*.csv"""
import itertools
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scipy import stats
from analysis.common import load

TEST_METRICS = ["coverage", "steps", "path_length", "repeat_rate", "turns"]


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0
    p = stats.wilcoxon(nz).pvalue
    ranks = stats.rankdata(np.abs(nz))
    r = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()      # + : a > b
    return float(p), float(r)


def holm(ps):
    ps = np.asarray(ps); n = len(ps); order = np.argsort(ps)
    adj = np.empty(n); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (n - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    df, order = load()
    kw_rows, pw_rows = [], []
    for lv in ["easy", "medium", "hard"]:
        for met in TEST_METRICS:
            wide = df[df.level == lv].pivot(index="seed", columns="method", values=met)[order]
            H, p = stats.kruskal(*[wide[m].values for m in order])
            kw_rows.append(dict(level=lv, metric=met, H=H, p=p))
            rows = []
            for a, b in itertools.combinations(order, 2):
                pv, r = paired(wide[a], wide[b])
                rows.append(dict(level=lv, metric=met, A=a, B=b, mean_A=wide[a].mean(), mean_B=wide[b].mean(),
                                 median_A=wide[a].median(), median_B=wide[b].median(), p=pv, effect_r=r))
            adj = holm([r["p"] for r in rows])
            for r, pa in zip(rows, adj):
                r["p_holm"] = pa
            pw_rows += rows
    pd.DataFrame(kw_rows).to_csv("results/stats_kruskal.csv", index=False)
    pw = pd.DataFrame(pw_rows)
    pw.to_csv("results/stats_pairwise_wilcoxon.csv", index=False)
    print(pd.DataFrame(kw_rows).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\nHibrit vs Greedy+A* (eşli Wilcoxon, Holm):")
    sel = pw[((pw.A == "Greedy+A*") & (pw.B == "Hibrit (DDQN+A*)"))]
    print(sel[["level", "metric", "mean_A", "mean_B", "p_holm", "effect_r"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
