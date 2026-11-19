"""Non-LLM baselines.

EqualSplit      - B/3 per slice (static provisioning)
Proportional    - share of B proportional to last observed demand (LLM-xApp's proportional baseline)
PriorityHeuristic - safe-by-construction rule (HORIZON-style, no learning): reserve exactly the
                  verifier's floors (calibrated upper forecast, ACI-adapted) and give the rest
                  to best effort. `margin` sweeps its efficiency-risk trade-off.
ChanceMPC       - chance-constrained one-step MPC (newsvendor): a gradient-boosted quantile forecaster
                  predicts next-step demand; each slice gets its SLA need at the highest common
                  quantile level <= `target` that fits in B (median, scaled to B, if none fits).
                  `target` sweeps its efficiency-risk trade-off.
CostModelShield - SafeSlice-like learned safety layer (Nagib et al. 2025): an MLP predicts the
                  step SLA cost of (obs, allocation); unsafe actions are moved to the nearest
                  action whose predicted cost is <= tau (gradient-based projection).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import EnvConfig, SliceEnv
from .ppo import ActorCritic, Policy
from .safety import Verifier, noisy_traces


class EqualSplit:
    name = "equal"

    def __init__(self, cfg: EnvConfig):
        self.B = cfg.B

    def __call__(self, obs, env: SliceEnv):
        return np.full((len(obs), 3), self.B / 3)


class Proportional:
    name = "proportional"

    def __init__(self, cfg: EnvConfig):
        self.B = cfg.B

    def __call__(self, obs, env: SliceEnv):
        d = env.last_demand
        return d / d.sum(1, keepdims=True) * self.B


class PriorityHeuristic:
    name = "heuristic"

    def __init__(self, verifier: Verifier, margin: float = 1.0, repair=None):
        self.v, self.margin, self.repair = verifier, margin, repair   # repair: RiskRepair (v2 ablation)

    def __call__(self, obs, env: SliceEnv):
        floors = self.v.floors(env.last_demand, env.q, self.margin, env.t)
        x, _ = self.v.project(np.zeros_like(floors), floors, self.v.pt, repair=self.repair)
        return x


class QuantileForecaster:
    """Gradient-boosted quantile regression of next-step log demand per slice from the last `hist`
    demands of all slices and the time of day (trained on noisy training traces)."""
    LEVELS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)

    def fit(self, demands: np.ndarray, cfg: EnvConfig, seed: int = 0, rows: int = 60_000) -> "QuantileForecaster":
        from sklearn.ensemble import HistGradientBoostingRegressor
        d = np.log1p(noisy_traces(demands, cfg, seed))
        h = cfg.hist
        X = np.concatenate([np.lib.stride_tricks.sliding_window_view(d[:, :-1], h, axis=1).reshape(*d.shape[:1], -1, 3 * h),
                            self._tod(np.arange(h, d.shape[1]))[None].repeat(len(d), 0)], 2).reshape(-1, 3 * h + 2)
        Y = d[:, h:].reshape(-1, 3)
        idx = np.random.default_rng(seed).choice(len(X), min(rows, len(X)), replace=False)
        self.models = [[HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150, random_state=seed)
                        .fit(X[idx], Y[idx, k]) for k in range(3)] for q in self.LEVELS]
        return self

    @staticmethod
    def _tod(t):
        t = np.atleast_1d(t)
        return np.stack([np.sin(2 * np.pi * t / 144), np.cos(2 * np.pi * t / 144)], -1)

    def predict(self, hist: np.ndarray, t: int) -> np.ndarray:
        """hist (N, h, 3) Mbps -> (levels, N, 3) quantiles of next-step demand, monotone in the level.
        Memoised: demand is exogenous, so every MPC target on a split asks for the same forecasts."""
        memo = self.__dict__.setdefault("_memo", {})
        key = (t, hash(hist.tobytes()))
        if key not in memo:
            if len(memo) > 20_000:
                memo.clear()
            memo[key] = self._predict(hist, t)
        return memo[key]

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_memo"}

    def _predict(self, hist: np.ndarray, t: int) -> np.ndarray:
        X = np.concatenate([np.log1p(hist).transpose(0, 2, 1).reshape(len(hist), -1),     # [slice, lag] as in fit
                            self._tod(t).repeat(len(hist), 0)], 1)
        q = np.stack([np.stack([m.predict(X) for m in ms], 1) for ms in self.models])
        return np.expm1(np.maximum.accumulate(q, 0)).clip(0)


class ChanceMPC:
    name = "mpc"

    def __init__(self, qf: QuantileForecaster, verifier: Verifier, target: float = 0.95, margin: float = 1.0):
        self.qf, self.v, self.target, self.margin = qf, verifier, target, margin   # margin: v2.8 extension
        self.ok = np.array(qf.LEVELS) <= target + 1e-9

    def __call__(self, obs, env: SliceEnv):
        needs = np.stack([self.v._needs(q, env.q) for q in self.qf.predict(env.hist, env.t)])   # (L, N, 3)
        fit = (needs.sum(2) <= env.cfg.B) & self.ok[:, None]
        lvl = np.where(fit.any(0), len(self.ok) - 1 - np.argmax(fit[::-1], 0), 0)
        x = needs[lvl, np.arange(env.N)] * self.margin
        return x * np.minimum(1.0, env.cfg.B / x.sum(1))[:, None]


class Oracle:
    """Reference bound (not a controller): knows the true demand of the step and reserves exactly
    the SLA need. Its remaining violations are unavoidable (demand above capacity)."""
    name = "oracle"

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg

    def __call__(self, obs, env: SliceEnv):
        c, d = self.cfg, env._noisy(env.ep, env.t)   # same draw the env applies at this step
        need = np.stack([c.embb_sla * d[:, 0], c.urllc_need(d[:, 1]),
                         np.maximum(0.0, env.q + d[:, 2] - c.mmtc_qmax)], 1) + 1e-6
        x = need.copy()
        x[:, 1] = np.minimum(need[:, 1], c.B)               # URLLC first, then the rest pro rata
        rest, other = c.B - x[:, 1], need[:, 0] + need[:, 2]
        x[:, [0, 2]] *= np.minimum(1.0, rest / other)[:, None]
        return x


class CostModel(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + 3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs, share):
        return torch.sigmoid(self.net(torch.cat([obs, share], -1))).squeeze(-1)


def train_cost_model(policy: Policy, demands: np.ndarray, cfg: EnvConfig, out: Path, episodes: int = 1500,
                     seed: int = 0, epochs: int = 15) -> Path:
    """Collect (obs, allocation, cost) with an exploratory version of `policy` and fit a cost model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = SliceEnv(demands, cfg, n_envs=50, seed=seed)
    X, S, Y = [], [], []
    for _ in range(episodes // 50):
        obs = env.reset(); done = False
        while not done:
            with torch.no_grad():
                o = torch.as_tensor(obs)
                a = policy.model.pi(o).numpy() + rng.normal(0, 0.6, (len(obs), 4))
            alloc = ActorCritic.to_alloc(a, cfg.B)
            nobs, r, c, done, info = env.step(alloc)
            X.append(obs); S.append(alloc / cfg.B); Y.append(c)
            obs = nobs
    X = torch.as_tensor(np.concatenate(X)); S = torch.as_tensor(np.concatenate(S), dtype=torch.float32)
    Y = torch.as_tensor(np.concatenate(Y), dtype=torch.float32)
    m = CostModel(X.shape[1]); opt = torch.optim.Adam(m.parameters(), 1e-3)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, 2048):
            i = perm[s:s + 2048]
            loss = ((m(X[i], S[i]) - Y[i]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mse = float(((m(X, S) - Y) ** 2).mean())
    torch.save({"state_dict": m.state_dict(), "obs_dim": X.shape[1], "mse": mse, "n": n}, out)
    print(f"cost model: n={n} mse={mse:.5f}")
    return out


class CostModelShield:
    """SafeSlice-like: PPO (sigmoid-shaped reward) + learned cost-model projection."""
    name = "safeslice_like"

    def __init__(self, policy: Policy, cost_path: Path, cfg: EnvConfig, tau: float = 0.02, steps: int = 30):
        ck = torch.load(cost_path, map_location="cpu", weights_only=False)
        self.g = CostModel(ck["obs_dim"]); self.g.load_state_dict(ck["state_dict"]); self.g.eval()
        for p in self.g.parameters():
            p.requires_grad_(False)
        self.policy, self.B, self.tau, self.steps = policy, cfg.B, tau, steps

    def __call__(self, obs, env: SliceEnv):
        x = self.policy(obs)
        o = torch.as_tensor(obs)
        share0 = torch.as_tensor(x / self.B, dtype=torch.float32)
        unsafe = self.g(o, share0) > self.tau
        if not bool(unsafe.any()):
            return x
        be = (1 - share0.sum(-1, keepdim=True)).clamp_min(1e-4)
        z = torch.log(torch.cat([share0.clamp_min(1e-4), be], -1)).detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=0.1)
        for _ in range(self.steps):
            s = torch.softmax(z, -1)[:, :3]
            loss = (torch.relu(self.g(o, s) - self.tau) * 20 + ((s - share0) ** 2).sum(-1)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        s = torch.softmax(z, -1)[:, :3].detach().numpy()
        u = unsafe.numpy()
        x = x.copy(); x[u] = s[u] * self.B
        return x
