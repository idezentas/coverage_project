"""Birim testleri:  python -m unittest discover -s tests -v"""
import unittest

import numpy as np

from envs.coverage_env import CoverageEnv
from envs.grid import LEVELS, bfs_dist, generate_map
from metrics.metrics import compute_metrics
from planners import boustrophedon, greedy_astar
from planners.astar import astar
from planners.hybrid import HybridEnv


class TestMaps(unittest.TestCase):
    def test_reproducible(self):
        for lv in LEVELS:
            a, b = generate_map(lv, 7), generate_map(lv, 7)
            self.assertTrue((a.obstacles == b.obstacles).all())

    def test_start_free_and_all_free_cells_reachable(self):
        for lv in LEVELS:
            for s in range(20):
                gm = generate_map(lv, s)
                self.assertFalse(gm.obstacles[gm.start])
                d = np.array(bfs_dist(gm, gm.start)).reshape(gm.n, gm.n)
                self.assertTrue(((d >= 0) == (~gm.obstacles)).all())

    def test_difficulty_ordering(self):
        r = [np.mean([generate_map(lv, s).obstacle_ratio for s in range(50)]) for lv in LEVELS]
        self.assertLess(r[0], r[1]); self.assertLess(r[1], r[2])


class TestAStar(unittest.TestCase):
    def test_optimal_and_valid(self):
        rng = np.random.default_rng(0)
        for lv in LEVELS:
            gm = generate_map(lv, 3)
            free = [tuple(p) for p in np.argwhere(~gm.obstacles)]
            for _ in range(40):
                s, g = free[rng.integers(len(free))], free[rng.integers(len(free))]
                p = astar(gm, s, g)
                self.assertEqual(len(p) - 1, bfs_dist(gm, s)[g[0] * gm.n + g[1]])
                self.assertTrue(all(not gm.obstacles[c] for c in p))


class TestPlanners(unittest.TestCase):
    def test_full_coverage_no_obstacle_entry(self):
        for lv in LEVELS:
            for s in range(30):
                gm = generate_map(lv, s)
                for plan in (boustrophedon.plan, greedy_astar.plan):
                    m, _ = compute_metrics(gm, plan(gm))      # engele giriş/geçersiz hareket assert ile yakalanır
                    self.assertEqual(m["coverage"], 100.0)


class TestEnvs(unittest.TestCase):
    def test_collision_stays_in_place(self):
        env = CoverageEnv(); env.reset(options={"map": generate_map("easy", 0)})
        pos0 = env.pos
        env.step(0)                       # başlangıç sol üstte: yukarı = sınır
        self.assertEqual(env.pos, pos0)
        self.assertEqual(env.collisions, 1)

    def test_collision_terminates_episode(self):
        env = CoverageEnv(); env.reset(options={"map": generate_map("easy", 0)})
        _, _, term, _, info = env.step(0)         # yukarı = sınır
        self.assertTrue(term and info["crashed"])

    def test_pure_env_path_is_valid(self):
        rng = np.random.default_rng(0)
        env = CoverageEnv(seed=1); env.reset(seed=1)
        for _ in range(300):
            _, _, te, tr, _ = env.step(int(rng.integers(4)))
            if te or tr: break
        compute_metrics(env.gm, env.path)

    def test_hybrid_always_completes(self):
        rng = np.random.default_rng(0)
        env = HybridEnv(max_step_factor=50)      # rastgele politika bütçeyi aşmasın
        for lv in LEVELS:
            gm = generate_map(lv, 5)
            env.reset(options={"map": gm})
            term = trunc = False
            while not (term or trunc):
                _, _, term, trunc, _ = env.step(int(rng.integers(4)))
            self.assertTrue(term)
            m, _ = compute_metrics(gm, env.path)
            self.assertEqual(m["coverage"], 100.0)


class TestMetrics(unittest.TestCase):
    def test_counts(self):
        gm = generate_map("easy", 0)
        # yatay olarak ardışık 3 serbest hücre bul
        s = next((r, c) for r in range(gm.n) for c in range(gm.n - 2)
                 if not gm.obstacles[r, c:c + 3].any())
        path = [s, (s[0], s[1] + 1), (s[0], s[1] + 2), (s[0], s[1] + 1), s]
        m, curve = compute_metrics(gm, path)
        self.assertEqual(m["path_length"], 4)
        self.assertEqual(m["turns"], 1)            # sağ,sağ,sol,sol -> tek yön değişimi
        self.assertAlmostEqual(m["repeat_rate"], 50.0)
        self.assertEqual(len(curve), 5)


if __name__ == "__main__":
    unittest.main()
