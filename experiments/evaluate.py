"""Tüm yöntemleri tek bir arayüzle çalıştıran yardımcılar."""
from __future__ import annotations

import os
import time

from envs.coverage_env import CoverageEnv
from planners import boustrophedon, greedy_astar
from planners.hybrid import HybridEnv
from planners.policy import EvalPolicy

METHODS = ["Boustrophedon", "Greedy+A*", "PPO", "A2C", "DQN", "DDQN", "Hibrit-grid (DDQN+A*)", "Hibrit (DDQN+A*)"]
PURE = {"PPO": "pure_ppo", "A2C": "pure_a2c", "DQN": "pure_dqn", "DDQN": "pure_ddqn"}
HYBRID = {"Hibrit-grid (DDQN+A*)": "hybrid_ddqn", "Hibrit (DDQN+A*)": "hybrid_compact_ddqn"}
_HYB_ENVS = {}


def load_policies(model_dir="results/models", mode="stochastic"):
    pols = {}
    for name, f in {**PURE, **HYBRID}.items():
        p = os.path.join(model_dir, f + ".npz")
        if os.path.exists(p):
            pols[name] = EvalPolicy(p, mode=mode)
    return pols


def rollout(env, policy, gm):
    policy.seed(gm.seed)                    # tekrar üretilebilirlik
    obs, _ = env.reset(options={"map": gm})
    while True:
        obs, _, term, trunc, _ = env.step(policy.act(obs))
        if term or trunc:
            return env.path


def run_method(method, gm, policies, pure_env=None, hybrid_env=None):
    """(yol, hesaplama süresi sn) döndürür."""
    t0 = time.perf_counter()
    if method == "Boustrophedon":
        path = boustrophedon.plan(gm)
    elif method == "Greedy+A*":
        path = greedy_astar.plan(gm)
    elif method in PURE:
        path = rollout(pure_env or CoverageEnv(), policies[method], gm)
    else:
        if method not in _HYB_ENVS:
            _HYB_ENVS[method] = HybridEnv(compact=(method == "Hibrit (DDQN+A*)"))
        path = rollout(_HYB_ENVS[method], policies[method], gm)
    return path, time.perf_counter() - t0
