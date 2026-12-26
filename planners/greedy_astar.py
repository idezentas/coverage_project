"""Greedy 'en yakın kapsanmamış hücre' + A* baseline."""
from __future__ import annotations

import numpy as np

from envs.grid import bfs_dist
from planners.astar import astar


def nearest_uncovered(gm, pos, covered):
    """BFS ile en yakın kapsanmamış hücre (eşitlikte satır-sütun sırası)."""
    n = gm.n
    dist = bfs_dist(gm, pos)
    best, best_key = None, None
    for i, d in enumerate(dist):
        if d > 0 and not covered[i // n, i % n]:
            key = (d, i)
            if best_key is None or key < best_key:
                best_key, best = key, (i // n, i % n)
    return best


def plan(gm):
    n = gm.n
    covered = np.zeros((n, n), dtype=bool)
    pos = gm.start
    covered[pos] = True
    path = [pos]
    remaining = gm.n_free - 1
    while remaining > 0:
        tgt = nearest_uncovered(gm, pos, covered)
        seg = astar(gm, pos, tgt)
        for cell in seg[1:]:
            path.append(cell)
            if not covered[cell]:
                covered[cell] = True
                remaining -= 1
        pos = tgt
    return path
