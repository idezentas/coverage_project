"""Saf NumPy MLP + Adam (torch/SB3 kurulu olmayan ortam için)."""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes, rng, last_scale=1.0):
        self.W, self.b = [], []
        L = len(sizes) - 1
        for i in range(L):
            std = np.sqrt(2.0 / sizes[i]) * (last_scale if i == L - 1 else 1.0)
            self.W.append((rng.standard_normal((sizes[i], sizes[i + 1])) * std).astype(np.float32))
            self.b.append(np.zeros(sizes[i + 1], dtype=np.float32))

    @property
    def params(self):
        return [p for wb in zip(self.W, self.b) for p in wb]

    def forward(self, x, cache=False):
        acts = [x]
        for i in range(len(self.W)):
            x = x @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                x = np.maximum(x, 0.0)
            acts.append(x)
        return (x, acts) if cache else x

    def backward(self, acts, dout):
        grads = [None] * (2 * len(self.W))
        d = dout.astype(np.float32, copy=False)
        for i in reversed(range(len(self.W))):
            grads[2 * i] = acts[i].T @ d
            grads[2 * i + 1] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return grads

    def state(self, prefix):
        out = {}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            out[f"{prefix}_W{i}"], out[f"{prefix}_b{i}"] = W, b
        return out

    @classmethod
    def from_state(cls, data, prefix):
        net = cls.__new__(cls)
        net.W, net.b, i = [], [], 0
        while f"{prefix}_W{i}" in data:
            net.W.append(np.asarray(data[f"{prefix}_W{i}"], dtype=np.float32))
            net.b.append(np.asarray(data[f"{prefix}_b{i}"], dtype=np.float32))
            i += 1
        return net


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=None):
        self.params, self.lr, self.betas, self.eps = params, lr, betas, eps
        self.max_grad_norm = max_grad_norm
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        if self.max_grad_norm:
            norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
            if norm > self.max_grad_norm:
                grads = [g * (self.max_grad_norm / (norm + 1e-6)) for g in grads]
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
