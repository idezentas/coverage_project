"""Ortalama ± std özet tablosu -> results/summary.csv ve results/summary.md"""
import sys
sys.path.insert(0, ".")
import pandas as pd
from analysis.common import LEVEL_TR, METRICS, load

df, order = load()
cols = ["coverage", "steps", "path_length", "repeat_rate", "turns", "time_s"]
g = df.groupby(["level", "method"], observed=True)[cols].agg(["mean", "std", "median"])
g.to_csv("results/summary.csv")
lines = []
for lv in ["easy", "medium", "hard"]:
    sub = df[df.level == lv]
    ms = sub.groupby("method", observed=True)
    lines.append(f"\n**{LEVEL_TR[lv]}** (n={sub.seed.nunique()} harita, ort. engel oranı %{100*sub.obstacle_ratio.mean():.0f}, ort. serbest hücre {sub.n_free.mean():.0f})\n")
    lines.append("| Yöntem | Kapsama (%) | Adım | Yol | Tekrar (%) | Dönüş | Tamamlama (%) | Hesap (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in order:
        s = sub[sub.method == m]
        f = lambda c, d=1: f"{s[c].mean():.{d}f} ± {s[c].std():.{d}f}"
        lines.append(f"| {m} | {f('coverage')} | {f('steps',0)} | {f('path_length',0)} | {f('repeat_rate')} | "
                     f"{f('turns',0)} | {100*s.completed.mean():.0f} | {1000*s.time_s.mean():.1f} |")
open("results/summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
