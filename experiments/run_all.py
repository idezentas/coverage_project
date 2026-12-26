"""Toplu deney: tüm yöntemler x 3 seviye x N harita (seed 0..N-1).
Çıktı: results/results.csv (metrikler) ve results/curves.csv (zaman-kapsama eğrisi)."""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from envs.coverage_env import CoverageEnv
from envs.grid import LEVELS, generate_map
from experiments.evaluate import METHODS, load_policies, run_method
from metrics.metrics import T_GRID, compute_metrics, curve_on_grid
from planners.hybrid import HybridEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=100)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    policies = load_policies(f"{args.out}/models")
    methods = [m for m in METHODS if m in policies or m in ("Boustrophedon", "Greedy+A*")]
    missing = set(METHODS) - set(methods)
    if missing:
        print("UYARI: model yok, atlandı:", missing, file=sys.stderr)
    pure_env, hyb_env = CoverageEnv(), HybridEnv()
    rows, curves = [], []
    for level in LEVELS:
        for seed in range(args.n_seeds):
            gm = generate_map(level, seed)
            for m in methods:
                path, dt = run_method(m, gm, policies, pure_env, hyb_env)
                met, curve = compute_metrics(gm, path)
                rows.append(dict(method=m, level=level, seed=seed, time_s=dt,
                                 obstacle_ratio=gm.obstacle_ratio, **met))
                curves.append(dict(method=m, level=level, seed=seed,
                                   **{f"t{t:.2f}": v for t, v in zip(T_GRID, curve_on_grid(curve, gm.n_free))}))
        print(f"{level} bitti", flush=True)
    pd.DataFrame(rows).to_csv(f"{args.out}/results.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{args.out}/curves.csv", index=False)
    print("yazıldı:", len(rows), "satır")


if __name__ == "__main__":
    main()
