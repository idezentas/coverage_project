"""Hibrit yöntem: RL üst düzey hedef seçer, A* aradaki yolu üretir.

Her karar anında robotun konumuna göre 4 yön sektörü (yukarı/aşağı/sağ/sol) için
'o sektördeki en yakın kapsanmamış hücre' aday hedef olarak hesaplanır. RL ajanı
4 adaydan birini seçer; A* robotu o hedefe götürür (yol üzerindeki hücreler de
kapsanır). Her karar en az 1 yeni hücre kapsadığı için bölüm her zaman tam
kapsamayla biter; RL yalnızca verimliliği (tekrar/yol uzunluğu) belirler.
"""
from __future__ import annotations

import numpy as np

from envs.grid import LEVELS, MOVES, bfs_dist, generate_map
from planners.astar import astar


class HybridEnv:
    R_REVISIT = -0.1          # tekrar ziyaret edilen hücre başına ceza

    def __init__(self, levels=LEVELS, n=15, train_seeds=(10_000, 11_000),
                 max_step_factor=3.0, seed=0, compact=False):
        self.R_REVISIT = -1.0 if compact else -0.1
        self.dscale = 5.0 if compact else 2 * n
        self.compact = compact        # True: yalnızca aday özellikleri + yön (21 boyut), ham grid yok
        self.levels, self.n = tuple(levels), n
        self.train_seeds, self.max_step_factor = train_seeds, max_step_factor
        self.rng = np.random.default_rng(seed)
        self.obs_dim, self.n_actions = (21 if compact else 3 * n * n + 17), 4
        self._rr, self._cc = np.indices((n, n))

    # --- aday hedefler ------------------------------------------------------
    def _candidates(self):
        n = self.n
        r, c = self.pos
        dist = np.array(bfs_dist(self.gm, self.pos), dtype=np.int32).reshape(n, n)
        unc = (~self.covered) & (~self.gm.obstacles) & (dist > 0)
        dr, dc = self._rr - r, self._cc - c
        adr, adc = np.abs(dr), np.abs(dc)
        sectors = [(dr < 0) & (adr >= adc), (dr > 0) & (adr >= adc),
                   (dc > 0) & (adc > adr), (dc < 0) & (adc > adr)]
        big = 10 ** 6
        flat_all = np.where(unc, dist, big).ravel()
        nearest_all = int(flat_all.argmin())
        cands, valid = [], []
        for m in sectors:
            masked = np.where(unc & m, dist, big).ravel()
            i = int(masked.argmin())
            if masked[i] >= big:                       # sektör boş -> genel en yakın
                cands.append(divmod(nearest_all, n)); valid.append(0.0)
            else:
                cands.append(divmod(i, n)); valid.append(1.0)
        return cands, valid, dist

    def _obs(self):
        n = self.n
        grid = np.zeros((3, n, n), dtype=np.float32)
        grid[0][self.pos] = 1.0
        grid[1] = self.gm.obstacles
        grid[2] = self.covered
        r, c = self.pos
        feats = []
        for (tr, tc), v in zip(self.cands, self.valid):
            feats += [v, self.dist[tr, tc] / self.dscale, (tr - r) / n, (tc - c) / n]
        feats.append(self.n_cov / self.gm.n_free)
        if self.compact:
            head = np.zeros(4, dtype=np.float32)
            if self.last_dir >= 0:
                head[self.last_dir] = 1.0
            return np.concatenate([np.array(feats, dtype=np.float32), head])
        return np.concatenate([grid.ravel(), np.array(feats, dtype=np.float32)])

    # --- Gymnasium benzeri arayüz -----------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "map" in options:
            gm = options["map"]
        else:
            level = self.levels[int(self.rng.integers(len(self.levels)))]
            gm = generate_map(level, int(self.rng.integers(*self.train_seeds)), self.n)
        self.gm = gm
        self.pos = gm.start
        self.covered = np.zeros((gm.n, gm.n), dtype=bool)
        self.covered[self.pos] = True
        self.n_cov, self.moves, self.last_dir = 1, 0, -1
        self.max_steps = int(self.max_step_factor * gm.n_free)
        self.path = [self.pos]
        self.cands, self.valid, self.dist = self._candidates()
        return self._obs(), {"coverage": self.n_cov / gm.n_free}

    def step(self, a):
        tgt = self.cands[int(a)]
        seg = astar(self.gm, self.pos, tgt)
        revisits = 0
        for cell in seg[1:]:
            if self.covered[cell]:
                revisits += 1
            else:
                self.covered[cell] = True
                self.n_cov += 1
            self.path.append(cell)
        self.moves += len(seg) - 1
        if len(self.path) >= 2:
            (r0, c0), (r1, c1) = self.path[-2], self.path[-1]
            self.last_dir = MOVES.index((r1 - r0, c1 - c0))
        self.pos = tgt
        reward = self.R_REVISIT * revisits
        terminated = self.n_cov == self.gm.n_free
        truncated = (not terminated) and self.moves >= self.max_steps
        if not (terminated or truncated):
            self.cands, self.valid, self.dist = self._candidates()
        return (self._obs() if not terminated else np.zeros(self.obs_dim, np.float32),
                float(reward), terminated, truncated,
                {"coverage": self.n_cov / self.gm.n_free})
