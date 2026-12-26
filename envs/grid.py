"""Grid ortamı, 3 zorluk seviyeli statik engel üreteci ve ortak yardımcılar.

Hareketler (4 yönlü): 0=yukarı, 1=aşağı, 2=sağ, 3=sol.
Başlangıçtan erişilemeyen hücreler engel olarak kapatılır; böylece
kapsama oranının paydası (n_free) yalnızca erişilebilir hücrelerdir.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

MOVES = [(-1, 0), (1, 0), (0, 1), (0, -1)]
LEVELS = ("easy", "medium", "hard")
_LEVEL_ID = {"easy": 1, "medium": 2, "hard": 3}
_MIN_FREE = {"easy": 0.78, "medium": 0.62, "hard": 0.50}   # serbest hücre alt sınırı


@dataclass(eq=False)
class GridMap:
    obstacles: np.ndarray            # (n, n) bool, True = engel
    start: tuple
    level: str
    seed: int
    n_filled: int = 0                # erişilemez olduğu için kapatılan hücre sayısı
    adj: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        n = self.obstacles.shape[0]
        adj = []
        for r in range(n):
            for c in range(n):
                nb = []
                if not self.obstacles[r, c]:
                    for dr, dc in MOVES:
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < n and 0 <= cc < n and not self.obstacles[rr, cc]:
                            nb.append(rr * n + cc)
                adj.append(tuple(nb))
        self.adj = adj

    @property
    def n(self) -> int:
        return self.obstacles.shape[0]

    @property
    def n_free(self) -> int:
        return int((~self.obstacles).sum())

    @property
    def obstacle_ratio(self) -> float:
        return float(self.obstacles.mean())


def _components(free: np.ndarray):
    n = free.shape[0]
    seen = np.zeros_like(free, dtype=bool)
    best = []
    for r in range(n):
        for c in range(n):
            if free[r, c] and not seen[r, c]:
                comp, dq = [], deque([(r, c)])
                seen[r, c] = True
                while dq:
                    y, x = dq.popleft()
                    comp.append((y, x))
                    for dr, dc in MOVES:
                        yy, xx = y + dr, x + dc
                        if 0 <= yy < n and 0 <= xx < n and free[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True
                            dq.append((yy, xx))
                if len(comp) > len(best):
                    best = comp
    return best


def _raw_obstacles(level: str, n: int, rng: np.random.Generator) -> np.ndarray:
    obs = np.zeros((n, n), dtype=bool)
    if level == "easy":                      # az ve dağınık engeller
        obs |= rng.random((n, n)) < 0.08
    elif level == "medium":                  # karışık + blok engeller
        obs |= rng.random((n, n)) < 0.08
        for _ in range(int(rng.integers(2, 5))):
            h, w = (int(v) for v in rng.integers(2, 4, size=2))
            r = int(rng.integers(0, n - h + 1))
            c = int(rng.integers(0, n - w + 1))
            obs[r:r + h, c:c + w] = True
    else:                                    # dar geçitler + çıkmaz hücreler
        obs |= rng.random((n, n)) < 0.12
        for _ in range(int(rng.integers(3, 6))):
            L = int(rng.integers(5, 10))
            if rng.random() < 0.5:           # yatay duvar, tek hücre geçit
                r = int(rng.integers(1, n - 1)); c = int(rng.integers(0, n - L + 1))
                obs[r, c:c + L] = True
                obs[r, c + int(rng.integers(0, L))] = False
            else:                            # dikey duvar, tek hücre geçit
                c = int(rng.integers(1, n - 1)); r = int(rng.integers(0, n - L + 1))
                obs[r:r + L, c] = True
                obs[r + int(rng.integers(0, L)), c] = False
        for _ in range(3):                   # çıkmaz: 4 komşudan 3'ü kapalı
            r = int(rng.integers(1, n - 1)); c = int(rng.integers(1, n - 1))
            nbrs = [(r + dr, c + dc) for dr, dc in MOVES]
            keep = int(rng.integers(0, 4))
            for i, (y, x) in enumerate(nbrs):
                if i != keep:
                    obs[y, x] = True
            obs[r, c] = False
    return obs


@lru_cache(maxsize=20000)
def generate_map(level: str, seed: int, n: int = 15) -> GridMap:
    """Seed ile tekrarlanabilir harita. Aynı (level, seed) her zaman aynı haritayı verir."""
    rng = np.random.default_rng([_LEVEL_ID[level], int(seed), n])
    for _ in range(1000):
        obs = _raw_obstacles(level, n, rng)
        comp = _components(~obs)
        if len(comp) < _MIN_FREE[level] * n * n:
            continue
        free = np.zeros((n, n), dtype=bool)
        for y, x in comp:
            free[y, x] = True
        n_filled = int((~obs).sum() - len(comp))
        start = min(comp, key=lambda p: (p[0] + p[1], p[0]))      # sol üste en yakın hücre
        return GridMap(obstacles=~free, start=start, level=level, seed=int(seed), n_filled=n_filled)
    raise RuntimeError("Uygun harita üretilemedi")


def bfs_dist(gm: GridMap, start: tuple) -> list:
    """start'tan tüm hücrelere en kısa adım sayısı (düz indeks listesi, erişilemez = -1)."""
    n = gm.n
    dist = [-1] * (n * n)
    s = start[0] * n + start[1]
    dist[s] = 0
    dq = deque([s])
    adj = gm.adj
    while dq:
        u = dq.popleft()
        du = dist[u] + 1
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = du
                dq.append(v)
    return dist
