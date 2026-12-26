"""Değerlendirme için kaydedilmiş modelleri yükler.

mode='stochastic' : PPO/A2C politikasından örnekle; DQN/DDQN için ε-açgözlü (ε=0.05)
mode='greedy'     : saf argmax (çarpışmada aynı durum aynı eylemi ürettiği için
                    yerinde sonsuz takılmaya yatkındır; yalnızca karşılaştırma için)
Her bölümde seed(s) çağrılır -> deney tekrar üretilebilir.
"""
from __future__ import annotations

import numpy as np

from planners.nn import MLP
from planners.rl_algos import flat, softmax


class EvalPolicy:
    def __init__(self, path, mode="stochastic", eps=0.05):
        data = np.load(path)
        self.kind = str(data["kind"])
        self.is_q = self.kind in ("dqn", "ddqn")
        self.net = MLP.from_state(data, "q" if self.is_q else "pi")
        self.mode, self.eps = mode, eps
        self.rng = np.random.default_rng(0)

    def seed(self, s):
        self.rng = np.random.default_rng(int(s))

    def act(self, obs):
        out = self.net.forward(flat(obs)[None])[0]
        if self.mode == "greedy":
            return int(np.argmax(out))
        if self.is_q:
            return int(self.rng.integers(len(out))) if self.rng.random() < self.eps else int(np.argmax(out))
        p = softmax(out[None])[0]
        return int(self.rng.choice(len(p), p=p))
