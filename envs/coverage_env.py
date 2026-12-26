"""Saf RL ortamı (Gymnasium arayüzüyle uyumlu).

Gözlem : düz float32 vektör = [3 kanal tam grid (konum, engel, kapsanan)] + [robot çevresinde
         7x7 egosentrik yama: engel/sınır ve kapsanan kanalları]
Eylem  : Discrete(4) -> 0 yukarı, 1 aşağı, 2 sağ, 3 sol
Bölüm  : tam kapsamada VEYA engel/sınıra çarpmada biter (çarpma = başarısızlık);
         zaman sınırı 3 x serbest hücre, ayrıca 60 adımdır yeni hücre yoksa kesilir.
Ödül   : yeni hücre +, tekrar ziyaret -, engel/sınır çarpması -, adım maliyeti -,
         doğrusal hareket + ve kenar hücresine tekrar giriş - (Makale 3'ün ödül
         terimlerinin yaklaşık bir uyarlaması), tam kapsamada büyük bonus.
gymnasium kuruluysa gym.Env'den türer, yoksa aynı arayüzü bağımsız sağlar.
"""
from __future__ import annotations

import numpy as np

from envs.grid import LEVELS, MOVES, generate_map

try:                                    # gymnasium isteğe bağlı
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:                     # pragma: no cover
    gym = spaces = None
    _Base = object


class CoverageEnv(_Base):
    R_NEW, R_REVISIT, R_COLLIDE = 1.0, -0.3, -2.0
    R_STEP, R_LINEAR, R_BORDER, R_DONE = -0.02, 0.05, -0.03, 10.0

    def __init__(self, levels=LEVELS, n=15, train_seeds=(10_000, 11_000),
                 max_step_factor=3.0, stall_limit=60, seed=0):
        self.levels, self.n = tuple(levels), n
        self.stall_limit = stall_limit      # bu kadar adımdır yeni hücre yoksa bölüm kesilir (takılma önlemi)
        self.train_seeds = train_seeds          # eğitim haritaları; deney seed'lerinden (0-99) ayrık
        self.max_step_factor = max_step_factor
        self.rng = np.random.default_rng(seed)
        self.K = 3                                  # yama yarıçapı -> (2K+1)x(2K+1)
        self.obs_dim, self.n_actions = 3 * n * n + 2 * (2 * self.K + 1) ** 2, 4
        if spaces is not None:
            self.observation_space = spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)
            self.action_space = spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "map" in options:
            gm = options["map"]
        else:
            level = self.levels[int(self.rng.integers(len(self.levels)))]
            gm = generate_map(level, int(self.rng.integers(*self.train_seeds)), self.n)
        self.gm, n = gm, gm.n
        self.pos = gm.start
        self.covered = np.zeros((n, n), dtype=bool)
        self.covered[self.pos] = True
        self.n_cov, self.t, self.last_a, self.collisions, self.stall = 1, 0, -1, 0, 0
        self.max_steps = int(self.max_step_factor * gm.n_free)
        self.path = [self.pos]
        K = self.K
        self._grid = np.zeros((3, n, n), dtype=np.float32)
        self._grid[0][self.pos] = 1.0
        self._grid[1] = gm.obstacles
        self._grid[2][self.pos] = 1.0
        self._pad_blk = np.ones((n + 2 * K, n + 2 * K), dtype=np.float32)   # dışarısı = engel
        self._pad_blk[K:K + n, K:K + n] = gm.obstacles
        self._pad_cov = np.zeros((n + 2 * K, n + 2 * K), dtype=np.float32)
        self._pad_cov[K + self.pos[0], K + self.pos[1]] = 1.0
        return self._obs(), {"coverage": self.n_cov / gm.n_free}

    def _obs(self):
        K, (r, c) = self.K, self.pos
        w = 2 * K + 1
        return np.concatenate([self._grid.ravel(), self._pad_blk[r:r + w, c:c + w].ravel(),
                               self._pad_cov[r:r + w, c:c + w].ravel()])

    def step(self, a):
        gm, n = self.gm, self.gm.n
        a = int(a)
        dr, dc = MOVES[a]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        self.t += 1
        reward = self.R_STEP
        crashed = False
        if not (0 <= nr < n and 0 <= nc < n) or gm.obstacles[nr, nc]:
            reward += self.R_COLLIDE
            self.collisions += 1
            crashed = True                  # Makale 1 gibi: çarpışma bölümü bitirir
        else:
            self._grid[0][r, c] = 0.0
            self.pos = (nr, nc)
            self._grid[0][nr, nc] = 1.0
            if not self.covered[nr, nc]:
                self.covered[nr, nc] = True
                self._grid[2][nr, nc] = 1.0
                self._pad_cov[self.K + nr, self.K + nc] = 1.0
                self.n_cov += 1
                self.stall = -1
                reward += self.R_NEW
            else:
                reward += self.R_REVISIT
                if nr in (0, n - 1) or nc in (0, n - 1):
                    reward += self.R_BORDER
            if a == self.last_a:
                reward += self.R_LINEAR
            self.last_a = a
        self.stall += 1
        self.path.append(self.pos)
        terminated = crashed or self.n_cov == gm.n_free
        if self.n_cov == gm.n_free:
            reward += self.R_DONE
        truncated = (not terminated) and (self.t >= self.max_steps or self.stall >= self.stall_limit)
        info = {"coverage": self.n_cov / gm.n_free, "collisions": self.collisions, "crashed": crashed}
        return self._obs(), float(reward), terminated, truncated, info
