"""Boustrophedon (zigzag) baseline.

Hücreler satır satır, her satırda yön değiştirerek ziyaret edilir. Engel yüzünden
komşu olmayan hedefe geçişlerde A* köprü yolu üretilir.
"""
from __future__ import annotations

import numpy as np

from planners.astar import astar


def plan(gm):
    n, obs = gm.n, gm.obstacles
    order = []
    for r in range(n):
        cols = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
        order += [(r, c) for c in cols if not obs[r, c]]
    covered = np.zeros((n, n), dtype=bool)
    pos = gm.start
    covered[pos] = True
    path = [pos]
    for tgt in order:
        if covered[tgt]:
            continue
        seg = astar(gm, pos, tgt)
        for cell in seg[1:]:
            path.append(cell)
            covered[cell] = True
        pos = tgt
    return path
