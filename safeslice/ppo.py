"""PPO allocators for SliceEnv (PyTorch, CPU).

constraint = "none"   plain PPO (maximise utilisation reward only)
constraint = "avg"    PPO-Lagrangian: E[c_t] <= d                     (CMDP default, Gu et al. 2024)
constraint = "cvar"   CVaR-constrained PPO: CVaR_alpha(c_t) <= kappa  (Safe-Slice allocator)
                      CVaR is estimated from samples with the Rockafellar-Uryasev form
                          CVaR = nu + E[(c - nu)+] / (1 - alpha),  nu = VaR_alpha (batch quantile)
                      and the multiplier is updated with MDMM-style damping (as in CRAPO,
                      Yang et al. 2026) to stop it oscillating.
constraint = "pid"    PPO-PID Lagrangian (Stooke, Achiam & Abbeel, ICML 2020): the multiplier is a PID
                      controller on the episodic-cost error, lambda = max(0, Kp e + Ki I + Kd max(0, dJ)),
                      J = expected episodic cost (per-step mean x steps per episode), e = J - d T.
constraint = "saute"  Saute-RL (Sootla et al., ICML 2022): the state is augmented with the remaining
                      safety budget z (z_0 = 1, z_{t+1} = z_t - c_t / (b T)), the reward becomes -1 once
                      z <= 0, and plain PPO is run on the augmented MDP. limit = per-step budget b.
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
    constraint: str = "none"     # none | avg | cvar | pid | saute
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
    pid_kp: float = 1.0          # PPO-PID gains (ANALYSIS_PLAN_v2: paper defaults, not tuned)
    pid_ki: float = 0.01
    pid_kd: float = 4.0
    pid_ema: float = 0.9         # smoothing of the episodic-cost estimate used by the D term
    saute_penalty: float = -1.0  # Saute reward once the budget is used up (reward is in [0, 1])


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


def saute_obs(obs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Saute state augmentation: append the remaining safety budget (clipped to [-1, 1])."""
    return np.concatenate([obs, np.clip(z, -1.0, 1.0)[:, None]], 1).astype(np.float32)


class SautePolicy:
    """Deployment wrapper for a Saute policy: tracks each episode's remaining budget from the realised
    step costs (SliceEnv.last_cost) and feeds it to the policy. Called as f(obs, env) like Alloc."""

    def __init__(self, path: str | Path, B: float | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.pol = Policy.load(path, B)
        self.budget = ck["cfg"]["limit"] * (ck["env_cfg"]["T"] - ck["env_cfg"]["hist"])
        self.z = None

    def __call__(self, obs, env):
        if self.z is None or env.t == env.t0 or len(self.z) != env.N:
            self.z = np.ones(env.N)
        else:
            self.z = self.z - env.last_cost / self.budget
        return self.pol(saute_obs(obs, self.z))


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
    saute = cfg.constraint == "saute"
    t_ep = env_cfg.T - env_cfg.hist                     # decisions per episode
    obs_dim = env_cfg.obs_dim + (1 if saute else 0)
    model = ActorCritic(obs_dim, cfg.hidden)
    pid_i, pid_j = 0.0, None
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lag = cfg.lag_init
    log = []
    t_start = time.time()

    for upd in range(cfg.updates):
        obs = env.reset()
        z = np.ones(env.N)
        O, A, LP, R, C, VR, VC, V, RS = [], [], [], [], [], [], [], [], []
        done = False
        while not done:
            ot = torch.as_tensor(saute_obs(obs, z) if saute else obs)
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
            if saute:
                RS.append(np.where(z > 0, r, cfg.saute_penalty))
                z = z - c / (cfg.limit * t_ep)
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
        r_used = np.array(RS) if saute else R
        if cfg.shaping == "sigmoid":
            r_used = R - cfg.sig_w / (1 + np.exp(-cfg.sig_k * (C - cfg.sig_c0)))

        with torch.no_grad():
            last = torch.as_tensor(saute_obs(obs, z) if saute else obs)
            lr_ = model.vr(last).squeeze(-1).numpy() * 0  # episode ends: no bootstrap
            lc_ = lr_
        adv_r, ret_r = _gae(r_used, VR, lr_, cfg.gamma, cfg.lam)
        adv_c, ret_c = _gae(c_used, VC, lc_, cfg.gamma, cfg.lam)

        # ---- Lagrange multiplier (dual ascent + MDMM damping)
        if cfg.constraint in ("avg", "cvar"):
            viol = measured - cfg.limit
            lag = max(0.0, lag + cfg.lag_lr * viol)
            pen = max(0.0, lag + cfg.lag_damp * viol)
        elif cfg.constraint == "pid":
            J, e = mean_c * t_ep, (mean_c - cfg.limit) * t_ep
            pid_i = max(0.0, pid_i + e)
            j_s = J if pid_j is None else cfg.pid_ema * pid_j + (1 - cfg.pid_ema) * J
            deriv = 0.0 if pid_j is None else max(0.0, j_s - pid_j)
            pid_j = j_s
            lag = max(0.0, cfg.pid_kp * e + cfg.pid_ki * pid_i + cfg.pid_kd * deriv)
            pen = lag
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
    torch.save({"state_dict": model.state_dict(), "cfg": asdict(cfg), "obs_dim": obs_dim,
                "env_cfg": asdict(env_cfg)}, path)
    with open(out_dir / "train_log.jsonl", "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    return path
