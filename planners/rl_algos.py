"""DQN / Double DQN / A2C / PPO — saf NumPy gerçeklemeleri.

Ortam arayüzü: env.reset(seed=)->(obs,info), env.step(a)->(obs,r,term,trunc,info),
env.obs_dim, env.n_actions. Gözlem düzleştirilerek MLP'ye verilir.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from planners.nn import MLP, Adam


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def flat(o):
    return np.asarray(o, dtype=np.float32).reshape(-1)


class _Logger:
    def __init__(self, name, every):
        self.name, self.every, self.rows = name, every, []
        self.ret, self.cov = deque(maxlen=100), deque(maxlen=100)
        self.t0, self.next = time.time(), every

    def episode(self, ret, cov):
        self.ret.append(ret); self.cov.append(cov)

    def maybe(self, t, **extra):
        if t >= self.next and self.ret:
            self.next += self.every
            row = dict(step=t, mean_return=float(np.mean(self.ret)),
                       mean_coverage=100 * float(np.mean(self.cov)), **extra)
            self.rows.append(row)
            print(f"[{self.name}] adım {t:>8d}  ödül {row['mean_return']:8.2f}  "
                  f"kapsama %{row['mean_coverage']:5.1f}  ({time.time()-self.t0:5.0f}s)", flush=True)


# =============================================================================
class DQN:
    def __init__(self, obs_dim, n_actions, double=False, hidden=(128, 128), lr=5e-4,
                 gamma=0.99, buffer=50_000, batch=64, learning_starts=2_000, train_freq=4,
                 target_update=1_000, eps_final=0.05, eps_fraction=0.5, reward_scale=0.1, seed=0):
        self.kind = "ddqn" if double else "dqn"
        self.double, self.nA, self.obs_dim = double, n_actions, obs_dim
        self.lr, self.gamma, self.buffer, self.batch = lr, gamma, buffer, batch
        self.learning_starts, self.train_freq, self.target_update = learning_starts, train_freq, target_update
        self.eps_final, self.eps_fraction, self.scale, self.seed = eps_final, eps_fraction, reward_scale, seed
        self.rng = np.random.default_rng(seed)
        sizes = [obs_dim, *hidden, n_actions]
        self.q = MLP(sizes, self.rng)
        self.qt = MLP(sizes, self.rng)
        self._sync()
        self.opt = Adam(self.q.params, lr=lr, max_grad_norm=10.0)
        self.log = []

    def _sync(self):
        for p, pt in zip(self.q.params, self.qt.params):
            pt[...] = p

    def act(self, obs, deterministic=True):
        return int(np.argmax(self.q.forward(flat(obs)[None])[0]))

    def learn(self, env_fn, total_steps, log_every=20_000):
        env = env_fn(self.seed)
        obs, _ = env.reset(seed=self.seed)
        B, D = self.buffer, self.obs_dim
        O = np.zeros((B, D), np.float32); O2 = np.zeros((B, D), np.float32)
        A = np.zeros(B, np.int64); R = np.zeros(B, np.float32); T = np.zeros(B, np.float32)
        size = ptr = 0
        lg = _Logger(self.kind, log_every)
        ep_ret = 0.0
        ar = np.arange(self.batch)
        for t in range(1, total_steps + 1):
            eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * t / (self.eps_fraction * total_steps))
            o = flat(obs)
            a = int(self.rng.integers(self.nA)) if self.rng.random() < eps else self.act(o)
            obs2, r, term, trunc, info = env.step(a)
            O[ptr], A[ptr], R[ptr], O2[ptr], T[ptr] = o, a, r * self.scale, flat(obs2), float(term)
            ptr = (ptr + 1) % B; size = min(size + 1, B)
            ep_ret += r
            if term or trunc:
                lg.episode(ep_ret, info["coverage"]); ep_ret = 0.0
                obs, _ = env.reset()
            else:
                obs = obs2
            if t > self.learning_starts and t % self.train_freq == 0:
                idx = self.rng.integers(0, size, self.batch)
                qt_next = self.qt.forward(O2[idx])
                if self.double:
                    a2 = np.argmax(self.q.forward(O2[idx]), 1)
                    nxt = qt_next[ar, a2]
                else:
                    nxt = qt_next.max(1)
                y = R[idx] + self.gamma * (1.0 - T[idx]) * nxt
                q, acts = self.q.forward(O[idx], cache=True)
                dout = np.zeros_like(q)
                dout[ar, A[idx]] = np.clip(q[ar, A[idx]] - y, -1.0, 1.0) / self.batch
                self.opt.step(self.q.backward(acts, dout))
            if t % self.target_update == 0:
                self._sync()
            lg.maybe(t, epsilon=eps)
        self.log = lg.rows
        return self

    def save(self, path):
        np.savez(path, kind=self.kind, **self.q.state("q"))


# =============================================================================
class _ActorCritic:
    """Ortak: ayrı politika ve değer ağları (SB3 varsayılanı gibi), GAE ve güncelleme."""

    def __init__(self, obs_dim, n_actions, hidden, lr, gamma, lam, ent, vf_coef,
                 max_grad_norm, reward_scale, seed):
        self.nA, self.obs_dim = n_actions, obs_dim
        self.gamma, self.lam, self.ent, self.vf_coef = gamma, lam, ent, vf_coef
        self.scale, self.seed = reward_scale, seed
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, *hidden, n_actions], self.rng, last_scale=0.01)
        self.vf = MLP([obs_dim, *hidden, 1], self.rng)
        self.opt = Adam(self.pi.params + self.vf.params, lr=lr, max_grad_norm=max_grad_norm)
        self.lr0 = lr
        self.log = []

    def act(self, obs, deterministic=True):
        logits = self.pi.forward(flat(obs)[None])[0]
        return int(np.argmax(logits))

    def _sample(self, obs):
        p = softmax(self.pi.forward(obs))
        a = (p.cumsum(1) > self.rng.random((len(obs), 1))).argmax(1)
        return a, np.log(p[np.arange(len(obs)), a] + 1e-10)

    def _gae(self, R, V, D, last_v):
        T = len(R)
        adv = np.zeros_like(R)
        last = 0.0
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[t + 1]
            nonterm = 1.0 - D[t]
            delta = R[t] + self.gamma * nv * nonterm - V[t]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[t] = last
        return adv, adv + V

    def _update(self, O, A, OLD_LP, ADV, RET, clip=None, normalize=False):
        """Tek minibatch güncellemesi. clip=None -> A2C kaybı, aksi halde PPO kırpmalı kayıp."""
        B = len(O)
        if normalize:
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        ar = np.arange(B)
        logits, pa = self.pi.forward(O, cache=True)
        p = softmax(logits)
        logp = np.log(p + 1e-10)
        lp_a = logp[ar, A]
        onehot = np.zeros_like(p); onehot[ar, A] = 1.0
        if clip is None:
            g = -ADV / B
        else:
            ratio = np.exp(lp_a - OLD_LP)
            active = ((ADV >= 0) & (ratio < 1 + clip)) | ((ADV < 0) & (ratio > 1 - clip))
            g = np.where(active, -ADV * ratio, 0.0) / B
        H = -(p * logp).sum(1, keepdims=True)
        dz = g[:, None] * (onehot - p) + self.ent * p * (logp + H) / B
        gp = self.pi.backward(pa, dz.astype(np.float32))
        v, va = self.vf.forward(O, cache=True)
        dv = (self.vf_coef * (v[:, 0] - RET) / B)[:, None]
        gv = self.vf.backward(va, dv.astype(np.float32))
        self.opt.step(gp + gv)

    def _rollout_step(self, envs, obs, lg, ep_ret):
        a, lp = self._sample(obs)
        nxt = np.empty_like(obs)
        rew = np.zeros(len(envs), np.float32); done = np.zeros(len(envs), np.float32)
        for i, e in enumerate(envs):
            o2, r, term, trunc, info = e.step(int(a[i]))
            ep_ret[i] += r
            r *= self.scale
            if trunc and not term:           # zaman sınırı: değerle bootstrap
                r += self.gamma * float(self.vf.forward(flat(o2)[None])[0, 0])
            if term or trunc:
                lg.episode(ep_ret[i], info["coverage"]); ep_ret[i] = 0.0
                o2, _ = e.reset()
                done[i] = 1.0
            nxt[i] = flat(o2); rew[i] = r
        return a, lp, rew, done, nxt

    def save(self, path):
        np.savez(path, kind=self.kind, **self.pi.state("pi"))


class A2C(_ActorCritic):
    kind = "a2c"

    def __init__(self, obs_dim, n_actions, hidden=(64, 64), n_envs=8, n_steps=16, lr=5e-4,
                 gamma=0.99, ent=0.01, vf_coef=0.5, reward_scale=0.1, seed=0):
        super().__init__(obs_dim, n_actions, hidden, lr, gamma, 1.0, ent, vf_coef, 0.5, reward_scale, seed)
        self.n_envs, self.n_steps = n_envs, n_steps

    def learn(self, env_fn, total_steps, log_every=50_000):
        envs = [env_fn(self.seed + i) for i in range(self.n_envs)]
        obs = np.stack([flat(e.reset(seed=self.seed + i)[0]) for i, e in enumerate(envs)])
        lg, ep_ret = _Logger(self.kind, log_every), np.zeros(self.n_envs)
        per = self.n_envs * self.n_steps
        for u in range(total_steps // per):
            O = np.zeros((self.n_steps, self.n_envs, self.obs_dim), np.float32)
            A = np.zeros((self.n_steps, self.n_envs), np.int64)
            R = np.zeros((self.n_steps, self.n_envs), np.float32); D = np.zeros_like(R); V = np.zeros_like(R)
            for s in range(self.n_steps):
                O[s] = obs; V[s] = self.vf.forward(obs)[:, 0]
                A[s], _, R[s], D[s], obs = self._rollout_step(envs, obs, lg, ep_ret)
            last_v = self.vf.forward(obs)[:, 0]
            adv = np.zeros_like(R); ret = np.zeros_like(R)
            for i in range(self.n_envs):
                adv[:, i], ret[:, i] = self._gae(R[:, i], V[:, i], D[:, i], last_v[i])
            self._update(O.reshape(-1, self.obs_dim), A.reshape(-1), None,
                         adv.reshape(-1), ret.reshape(-1), clip=None, normalize=True)
            lg.maybe((u + 1) * per)
        self.log = lg.rows
        return self


class PPO(_ActorCritic):
    kind = "ppo"

    def __init__(self, obs_dim, n_actions, hidden=(64, 64), n_envs=8, n_steps=256, epochs=4,
                 minibatch=256, lr=5e-4, gamma=0.99, lam=0.95, clip=0.2, ent=0.01,
                 vf_coef=0.5, reward_scale=0.1, seed=0):
        super().__init__(obs_dim, n_actions, hidden, lr, gamma, lam, ent, vf_coef, 0.5, reward_scale, seed)
        self.n_envs, self.n_steps, self.epochs, self.mb, self.clip = n_envs, n_steps, epochs, minibatch, clip

    def learn(self, env_fn, total_steps, log_every=50_000):
        envs = [env_fn(self.seed + i) for i in range(self.n_envs)]
        obs = np.stack([flat(e.reset(seed=self.seed + i)[0]) for i, e in enumerate(envs)])
        lg, ep_ret = _Logger(self.kind, log_every), np.zeros(self.n_envs)
        per = self.n_envs * self.n_steps
        n_upd = total_steps // per
        for u in range(n_upd):
            self.opt.lr = self.lr0 * (1.0 - u / n_upd)
            O = np.zeros((self.n_steps, self.n_envs, self.obs_dim), np.float32)
            A = np.zeros((self.n_steps, self.n_envs), np.int64)
            LP = np.zeros((self.n_steps, self.n_envs), np.float32)
            R = np.zeros_like(LP); D = np.zeros_like(LP); V = np.zeros_like(LP)
            for s in range(self.n_steps):
                O[s] = obs; V[s] = self.vf.forward(obs)[:, 0]
                A[s], LP[s], R[s], D[s], obs = self._rollout_step(envs, obs, lg, ep_ret)
            last_v = self.vf.forward(obs)[:, 0]
            adv = np.zeros_like(R); ret = np.zeros_like(R)
            for i in range(self.n_envs):
                adv[:, i], ret[:, i] = self._gae(R[:, i], V[:, i], D[:, i], last_v[i])
            Of, Af, LPf = O.reshape(-1, self.obs_dim), A.reshape(-1), LP.reshape(-1)
            advf, retf = adv.reshape(-1), ret.reshape(-1)
            for _ in range(self.epochs):
                perm = self.rng.permutation(len(Of))
                for k in range(0, len(Of), self.mb):
                    j = perm[k:k + self.mb]
                    self._update(Of[j], Af[j], LPf[j], advf[j], retf[j], clip=self.clip, normalize=True)
            lg.maybe((u + 1) * per)
        self.log = lg.rows
        return self


# =============================================================================
class Policy:
    """Kaydedilmiş modeli yükleyip kararlı (argmax) politika olarak kullanır."""

    def __init__(self, path):
        data = np.load(path)
        self.kind = str(data["kind"])
        self.net = MLP.from_state(data, "q" if self.kind in ("dqn", "ddqn") else "pi")

    def act(self, obs, deterministic=True):
        return int(np.argmax(self.net.forward(flat(obs)[None])[0]))
