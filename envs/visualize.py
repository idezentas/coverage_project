"""Engel, izlenen yol ve kapsanan alanın görselleştirilmesi."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_path(gm, path, ax=None, title=None):
    n = gm.n
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(4.5, 4.5))
    img = np.ones((n, n, 3))
    covered = np.zeros((n, n), dtype=bool)
    for p in path:
        covered[p] = True
    img[covered] = (0.80, 0.90, 1.00)
    img[(~covered) & (~gm.obstacles)] = (1.00, 0.80, 0.80)      # kapsanamayan hücre
    img[gm.obstacles] = (0.15, 0.15, 0.15)
    ax.imshow(img, interpolation="nearest")
    ys, xs = zip(*path)
    ax.plot(xs, ys, "-", color="tab:blue", lw=1.0, alpha=0.8)
    ax.plot(*gm.start[::-1], "o", color="tab:green", ms=7)
    ax.plot(xs[-1], ys[-1], "s", color="tab:red", ms=6)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)
    if own:
        plt.tight_layout()
    return ax
