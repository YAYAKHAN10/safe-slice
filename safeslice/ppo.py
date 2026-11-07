"""PPO allocators for SliceEnv (PyTorch, CPU).

constraint = "none"   plain PPO (maximise utilisation reward only)
constraint = "avg"    PPO-Lagrangian: E[c_t] <= d                     (CMDP default, Gu et al. 2024)
constraint = "cvar"   CVaR-constrained PPO: CVaR_alpha(c_t) <= kappa  (Safe-Slice allocator)
                      CVaR is estimated from samples with the Rockafellar-Uryasev form
                          CVaR = nu + E[(c - nu)+] / (1 - alpha),  nu = VaR_alpha (batch quantile)
                      and the multiplier is updated with MDMM-style damping (as in CRAPO,
                      Yang et al. 2026) to stop it oscillating.
shaping  = "sigmoid"  SafeSlice-style risk-sensitive reward  r - w * sigmoid(k (c - c0))
                      (Nagib et al. 2025); used for the SafeSlice-like baseline.

Action: 4 Gaussian logits -> softmax share of B for [eMBB, URLLC, mMTC, best-effort].
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import EnvConfig, SliceEnv


@dataclass
class PPOConfig:
    constraint: str = "none"     # none | avg | cvar
    shaping: str = "none"        # none | sigmoid
    limit: float = 0.0           # d (avg) or kappa (cvar)
    alpha: float = 0.95          # CVaR level
    updates: int = 300
    n_envs: int = 32
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 8
    minibatch: int = 1024
    ent_coef: float = 0.0
    lag_lr: float = 0.2
    lag_damp: float = 2.0        # MDMM damping coefficient
    lag_init: float = 0.0
    sig_w: float = 0.5           # sigmoid shaping weight
    sig_k: float = 40.0
    sig_c0: float = 0.05
    hidden: int = 64
    seed: int = 0


def _mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.pi = _mlp(obs_dim, 4, hidden)
        self.log_std = nn.Parameter(torch.full((4,), -0.5))
        self.vr = _mlp(obs_dim, 1, hidden)
        self.vc = _mlp(obs_dim, 1, hidden)

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())

    @staticmethod
    def to_alloc(a: np.ndarray, B: float) -> np.ndarray:
        e = np.exp(a - a.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, :3] * B


class Policy:
    """Inference wrapper used by evaluation and by the agent's `allocate` tool."""

    def __init__(self, model: ActorCritic, B: float, name: str = ""):
        self.model, self.B, self.name = model.eval(), B, name

    @torch.no_grad()
    def __call__(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32)
        a = self.model.pi(o) if deterministic else self.model.dist(o).sample()
        return ActorCritic.to_alloc(a.numpy().astype(np.float64), self.B)

    @classmethod
    def load(cls, path: str | Path, B: float | None = None) -> "Policy":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        B = ck["env_cfg"]["B"] if B is None else B
        m = ActorCritic(ck["obs_dim"], ck["cfg"]["hidden"])
        m.load_state_dict(ck["state_dict"])
        return cls(m, B, Path(path).stem)


def _gae(rew, val, last_val, gamma, lam):
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    g = 0.0
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * nv - val[t]
        g = delta + gamma * lam * g
        adv[t] = g
    return adv, adv + val


def train(train_demands: np.ndarray, env_cfg: EnvConfig, cfg: PPOConfig, out_dir: str | Path,
          log_every: int = 10) -> Path:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(1)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    env = SliceEnv(train_demands, env_cfg, n_envs=cfg.n_envs, seed=cfg.seed)
    model = ActorCritic(env_cfg.obs_dim, cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lag = cfg.lag_init
    log = []
    t_start = time.time()

    for upd in range(cfg.updates):
        obs = env.reset()
        O, A, LP, R, C, VR, VC, V = [], [], [], [], [], [], [], []
        done = False
        while not done:
            ot = torch.as_tensor(obs)
            with torch.no_grad():
                d = model.dist(ot)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                vr = model.vr(ot).squeeze(-1)
                vc = model.vc(ot).squeeze(-1)
            alloc = ActorCritic.to_alloc(a.numpy().astype(np.float64), env_cfg.B)
            obs, r, c, done, info = env.step(alloc)
            O.append(ot); A.append(a); LP.append(lp); VR.append(vr.numpy()); VC.append(vc.numpy())
            R.append(r); C.append(c); V.append(info["viol"].any(1))
        R = np.array(R); C = np.array(C); VR = np.array(VR); VC = np.array(VC)

        # ---- constraint statistics on this batch
        flat_c = C.ravel()
        var = float(np.quantile(flat_c, cfg.alpha))
        cvar = float(var + np.maximum(flat_c - var, 0).mean() / (1 - cfg.alpha))
        mean_c = float(flat_c.mean())
        if cfg.constraint == "cvar":
            c_used = np.maximum(C - var, 0) / (1 - cfg.alpha)  # RU-transformed per-step cost
            measured = cvar
        else:
            c_used = C
            measured = mean_c
        r_used = R
        if cfg.shaping == "sigmoid":
            r_used = R - cfg.sig_w / (1 + np.exp(-cfg.sig_k * (C - cfg.sig_c0)))

        with torch.no_grad():
            last = torch.as_tensor(obs)
            lr_ = model.vr(last).squeeze(-1).numpy() * 0  # episode ends: no bootstrap
            lc_ = lr_
        adv_r, ret_r = _gae(r_used, VR, lr_, cfg.gamma, cfg.lam)
        adv_c, ret_c = _gae(c_used, VC, lc_, cfg.gamma, cfg.lam)

        # ---- Lagrange multiplier (dual ascent + MDMM damping)
        if cfg.constraint in ("avg", "cvar"):
            viol = measured - cfg.limit
            lag = max(0.0, lag + cfg.lag_lr * viol)
            pen = max(0.0, lag + cfg.lag_damp * viol)
        else:
            pen = 0.0

        Ob = torch.cat(O); Ab = torch.cat(A); LPb = torch.cat(LP)
        Ar = torch.as_tensor(adv_r.ravel(), dtype=torch.float32)
        Ac = torch.as_tensor(adv_c.ravel(), dtype=torch.float32)
        Rr = torch.as_tensor(ret_r.ravel(), dtype=torch.float32)
        Rc = torch.as_tensor(ret_c.ravel(), dtype=torch.float32)
        Ar = (Ar - Ar.mean()) / (Ar.std() + 1e-8)
        Ac = Ac - Ac.mean()
        Ac = Ac / (Ac.std() + 1e-8) if Ac.std() > 1e-8 else Ac
        adv = (Ar - pen * Ac) / (1.0 + pen)

        n = Ob.shape[0]
        for _ in range(cfg.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                d = model.dist(Ob[idx])
                lp = d.log_prob(Ab[idx]).sum(-1)
                ratio = (lp - LPb[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
                vl = ((model.vr(Ob[idx]).squeeze(-1) - Rr[idx]) ** 2).mean() + \
                     ((model.vc(Ob[idx]).squeeze(-1) - Rc[idx]) ** 2).mean()
                loss = pg + 0.5 * vl - cfg.ent_coef * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        row = {"update": upd, "steps": (upd + 1) * n, "reward": float(R.mean()), "cost": mean_c,
               "cvar95": cvar, "viol_rate": float(np.mean(V)), "lagrange": lag,
               "std": float(model.log_std.detach().exp().mean()), "time_s": round(time.time() - t_start, 1)}
        log.append(row)
        if upd % log_every == 0 or upd == cfg.updates - 1:
            print(json.dumps(row), flush=True)

    path = out_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "cfg": asdict(cfg), "obs_dim": env_cfg.obs_dim,
                "env_cfg": asdict(env_cfg)}, path)
    with open(out_dir / "train_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    return path
