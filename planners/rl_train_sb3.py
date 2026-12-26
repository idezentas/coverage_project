"""İSTEĞE BAĞLI: Stable-Baselines3 ile PPO/A2C/DQN eğitimi (kendi makinende).
NOT: Bu betik sandbox'ta ÇALIŞTIRILMADI (gymnasium/SB3/torch kurulu değildi). Sonuçlar
planners/rl_algos.py'deki NumPy gerçeklemeleriyle üretildi. SB3'te Double DQN yoktur;
DQN burada vanilla DQN'dir.   pip install gymnasium stable-baselines3 torch
Kullanım:  python -m planners.rl_train_sb3 --algo ppo --steps 2000000
"""
import argparse

from stable_baselines3 import A2C, DQN, PPO

from envs.coverage_env import CoverageEnv

ALGOS = {"ppo": PPO, "a2c": A2C, "dqn": DQN}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, required=True)
    ap.add_argument("--steps", type=int, default=2_000_000)
    a = ap.parse_args()
    model = ALGOS[a.algo]("MlpPolicy", CoverageEnv(), policy_kwargs=dict(net_arch=[64, 64]), verbose=1)
    model.learn(a.steps)
    model.save(f"results/models/sb3_{a.algo}")
