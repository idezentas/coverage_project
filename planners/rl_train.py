"""Eğitim betiği.  Örn:  python -m planners.rl_train --algo ppo --env pure --steps 600000"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from envs.coverage_env import CoverageEnv
from planners.hybrid import HybridEnv
from planners.rl_algos import A2C, DQN, PPO


def build(algo, env_kind, seed):
    env_fn = {"pure": lambda s: CoverageEnv(seed=s), "hybrid": lambda s: HybridEnv(seed=s),
              "hybrid_compact": lambda s: HybridEnv(seed=s, compact=True)}[env_kind]
    probe = env_fn(0)
    d, a = probe.obs_dim, probe.n_actions
    agent = {"ppo": lambda: PPO(d, a, seed=seed), "a2c": lambda: A2C(d, a, seed=seed),
             "dqn": lambda: DQN(d, a, double=False, seed=seed),
             "ddqn": lambda: DQN(d, a, double=True, seed=seed)}[algo]()
    return agent, env_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "a2c", "dqn", "ddqn"], required=True)
    ap.add_argument("--env", choices=["pure", "hybrid", "hybrid_compact"], default="pure")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    agent, env_fn = build(args.algo, args.env, args.seed)
    t0 = time.time()
    agent.learn(env_fn, args.steps)
    name = f"{args.env}_{args.algo}"
    agent.save(os.path.join(args.out, name + ".npz"))
    pd.DataFrame(agent.log).to_csv(os.path.join(args.out, f"trainlog_{name}.csv"), index=False)
    print(f"{name} bitti: {time.time()-t0:.0f} sn", flush=True)


if __name__ == "__main__":
    main()
