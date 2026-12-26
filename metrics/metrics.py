"""Kapsama metrikleri. Girdi: zaman adımı başına robot konumu listesi (yerinde kalma dahil)."""
from __future__ import annotations

import numpy as np

T_GRID = np.linspace(0.0, 3.0, 61)       # normalize zaman ekseni (adım / n_free)


def compute_metrics(gm, path):
    """Dönüş: (metrik sözlüğü, adım adım kapsama oranı dizisi).

    steps        : zaman adımı sayısı (çarpışıp yerinde kalma dahil)
    path_length  : gerçekten yapılan hareket sayısı
    repeat_rate  : zaten kapsanmış hücreye giren hareketlerin hareketlere oranı
    turns        : ardışık hareketler arasındaki yön değişimi sayısı
    collisions   : engel/sınıra çarpıp yerinde kalınan adım sayısı
    """
    obs, n_free = gm.obstacles, gm.n_free
    n = gm.n
    covered = np.zeros_like(obs)
    covered[path[0]] = True
    n_cov = 1
    moves = revisits = turns = stays = 0
    prev_dir = None
    curve = np.empty(len(path), dtype=np.float32)
    curve[0] = n_cov / n_free
    for t in range(1, len(path)):
        (r0, c0), (r1, c1) = path[t - 1], path[t]
        if (r0, c0) == (r1, c1):
            stays += 1
        else:
            assert abs(r1 - r0) + abs(c1 - c0) == 1, f"Geçersiz hareket {path[t-1]}->{path[t]}"
            assert 0 <= r1 < n and 0 <= c1 < n and not obs[r1, c1], f"Engele giriş {path[t]}"
            moves += 1
            d = (r1 - r0, c1 - c0)
            if prev_dir is not None and d != prev_dir:
                turns += 1
            prev_dir = d
            if covered[r1, c1]:
                revisits += 1
            else:
                covered[r1, c1] = True
                n_cov += 1
        curve[t] = n_cov / n_free
    full = np.nonzero(curve >= 1.0 - 1e-9)[0]
    m = dict(
        coverage=100.0 * n_cov / n_free,
        steps=len(path) - 1,
        path_length=moves,
        repeat_rate=100.0 * revisits / max(moves, 1),
        turns=turns,
        collisions=stays,
        completed=int(len(full) > 0),
        n_free=n_free,
    )
    return m, curve


def curve_on_grid(curve, n_free, t_grid=T_GRID):
    """Kapsama eğrisini normalize zaman ızgarasına örnekle (bitince son değer korunur)."""
    idx = np.minimum((t_grid * n_free).astype(int), len(curve) - 1)
    return 100.0 * curve[idx]
