"""SliceEnv: a vectorised network-slicing simulator driven by real Milan traffic traces.

One episode = one site (a 2x2 block of Milan grid cells) over one day, at 10-minute
control steps. Three slices share a bandwidth budget B (Mbps):

    slice 0  eMBB   <- internet activity   SLA: serve >= 95% of demand
    slice 1  URLLC  <- call activity       SLA: M/M/1 latency  c/(x-d) <= L_max
    slice 2  mMTC   <- SMS activity        SLA: backlog <= Q_max (delay tolerant)

Bandwidth not reserved for any slice goes to a best-effort pool worth BETA per Mbps.
The allocation for step t is chosen *before* the demand of step t is revealed, so the
controller must forecast. Reserving too little breaks SLAs; reserving too much wastes
capacity (newsvendor trade-off). This is exactly where average-cost vs tail-risk
(CVaR) constraints behave differently.

The environment is vectorised in numpy (N parallel episodes) for fast PPO training.
A thin Gymnasium wrapper (SliceGymEnv) is provided for API compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

SLICES = ("eMBB", "URLLC", "mMTC")


@dataclass
class EnvConfig:
    B: float = 140.0              # total bandwidth (Mbps); calibrated floors exceed B on ~2% of normal steps
    beta: float = 0.5             # value of 1 Mbps left to best effort (vs 1.0 for served slice traffic)
    embb_sla: float = 0.95        # eMBB must receive >= 95% of its demand
    urllc_c: float = 9.0          # URLLC latency L = c / (x - d) ms  (M/M/1 sojourn time)
    urllc_lmax: float = 5.0       # URLLC latency SLA (ms)  -> needs headroom c/L_max = 1.8 Mbps
    urllc_lcap: float = 50.0      # latency reported when the queue is unstable (x <= d)
    mmtc_qmax: float = 24.0       # mMTC backlog SLA (Mb) ~ 3 steps of mean demand
    mmtc_qcap: float = 200.0      # backlog cap (traffic dropped beyond this)
    cost_w: tuple = (0.35, 0.45, 0.20)  # weights of per-slice SLA shortfall in the step cost
    hist: int = 6                 # demand history (steps) in the observation
    noise_std: float = 0.05       # multiplicative log-normal noise on top of the real trace
    T: int = 144                  # slots per day

    @property
    def urllc_headroom(self) -> float:
        return self.urllc_c / self.urllc_lmax

    @property
    def obs_dim(self) -> int:
        return 3 * self.hist + 1 + 4 + 2


@dataclass
class Surge:
    """Synthetic abrupt workload shift: slice `k` demand x `mult` from step `start` for `length` steps."""
    k: np.ndarray
    mult: np.ndarray
    start: np.ndarray
    length: np.ndarray


class SliceEnv:
    def __init__(self, demands: np.ndarray, cfg: EnvConfig | None = None, n_envs: int = 16,
                 seed: int = 0, sequential: bool = False, surge: Surge | None = None):
        """demands: (E, T, 3) per-episode demand traces in Mbps."""
        self.cfg = cfg or EnvConfig()
        self.D = demands.astype(np.float64)
        self.E = demands.shape[0]
        self.N = n_envs
        self.rng = np.random.default_rng(seed)
        self.sequential = sequential      # evaluation: walk through episodes in order
        self._next = 0
        self.surge = surge
        self.t0 = self.cfg.hist           # first decision step (needs `hist` steps of history)
        self.T = self.cfg.T

    # ------------------------------------------------------------------ helpers
    def _noisy(self, ep: np.ndarray, t: int) -> np.ndarray:
        d = self.D[ep, t] * self.noise[:, t]
        if self.surge is not None:
            s = self.surge
            on = (t >= s.start[ep]) & (t < s.start[ep] + s.length[ep])
            m = np.ones_like(d)
            m[np.arange(len(ep)), s.k[ep]] = np.where(on, s.mult[ep], 1.0)
            d = d * m
        return d

    def _obs(self) -> np.ndarray:
        c = self.cfg
        h = self.hist.reshape(self.N, -1) / c.B * 2.0
        tod = 2 * np.pi * self.t / self.T
        return np.concatenate([
            h, (self.q / c.B)[:, None], self.prev_alloc / c.B,
            np.full((self.N, 1), np.sin(tod)), np.full((self.N, 1), np.cos(tod)),
        ], axis=1).astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, episodes: np.ndarray | None = None) -> np.ndarray:
        if episodes is None:
            if self.sequential:
                episodes = (self._next + np.arange(self.N)) % self.E
                self._next += self.N
            else:
                episodes = self.rng.integers(0, self.E, self.N)
        self.ep = np.asarray(episodes)
        self.N = len(self.ep)
        self.noise = np.exp(self.rng.normal(0.0, self.cfg.noise_std, (self.N, self.T, 3)))
        self.t = self.t0
        self.hist = np.stack([self._noisy(self.ep, t) for t in range(self.t - self.cfg.hist, self.t)], axis=1)
        self.q = np.zeros(self.N)
        self.prev_alloc = np.tile([0.4, 0.2, 0.1, 0.3], (self.N, 1)) * self.cfg.B
        return self._obs()

    def step(self, alloc: np.ndarray):
        """alloc: (N, 3) Mbps reserved for [eMBB, URLLC, mMTC]. Anything left goes to best effort.
        If the request exceeds B the network rescales it proportionally (as an xApp would)."""
        c = self.cfg
        x = np.clip(np.asarray(alloc, dtype=np.float64), 0.0, None)
        tot = x.sum(1)
        over = tot > c.B + 1e-6
        x[over] *= (c.B / tot[over])[:, None]
        idle = c.B - x.sum(1)

        d = self._noisy(self.ep, self.t)
        de, du, dm = d[:, 0], d[:, 1], d[:, 2]
        xe, xu, xm = x[:, 0], x[:, 1], x[:, 2]

        # eMBB
        served_e = np.minimum(de, xe)
        short_e = np.clip((c.embb_sla * de - xe) / np.maximum(de, 1e-6), 0, 1)
        viol_e = xe < c.embb_sla * de
        # URLLC (M/M/1 latency)
        gap = xu - du
        lat = np.where(gap > 0, c.urllc_c / np.maximum(gap, 1e-9), c.urllc_lcap)
        lat = np.minimum(lat, c.urllc_lcap)
        need_u = du + c.urllc_headroom
        served_u = np.minimum(du, xu)
        short_u = np.clip((need_u - xu) / need_u, 0, 1)
        viol_u = lat > c.urllc_lmax
        # mMTC (queue)
        backlog = self.q + dm
        served_m = np.minimum(backlog, xm)
        q_new = np.minimum(backlog - served_m, c.mmtc_qcap)
        short_m = np.clip((q_new - c.mmtc_qmax) / (c.mmtc_qmax + dm), 0, 1)
        viol_m = q_new > c.mmtc_qmax

        w = c.cost_w
        cost = w[0] * short_e + w[1] * short_u + w[2] * short_m
        served = served_e + served_u + served_m
        reward = (served + c.beta * idle) / c.B

        info = {
            "demand": d, "alloc": x, "served": served, "idle": idle, "latency_u": lat, "queue_m": q_new,
            "viol": np.stack([viol_e, viol_u, viol_m], 1), "short": np.stack([short_e, short_u, short_m], 1),
            "cost": cost, "rescaled": over, "util": (served) / c.B, "t": self.t,
        }
        # advance
        self.q = q_new
        self.prev_alloc = np.concatenate([x, idle[:, None]], 1)
        self.hist = np.concatenate([self.hist[:, 1:], d[:, None]], 1)
        self.t += 1
        done = self.t >= self.T
        return self._obs(), reward, cost, done, info

    @property
    def last_demand(self) -> np.ndarray:
        return self.hist[:, -1]


class SliceGymEnv(gym.Env):
    """Single-episode Gymnasium view of SliceEnv. Action = 4 logits -> softmax share of B
    for [eMBB, URLLC, mMTC, best-effort]. The SLA cost is returned in info['cost']."""

    metadata = {"render_modes": []}

    def __init__(self, demands: np.ndarray, cfg: EnvConfig | None = None, seed: int = 0):
        self.inner = SliceEnv(demands, cfg, n_envs=1, seed=seed)
        cfg = self.inner.cfg
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (cfg.obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-5.0, 5.0, (4,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.inner.reset()[0], {}

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        share = np.exp(a - a.max()); share /= share.sum()
        obs, r, c, done, info = self.inner.step(share[None, :3] * self.inner.cfg.B)
        info = {k: (v[0] if isinstance(v, np.ndarray) and v.ndim >= 1 else v) for k, v in info.items()}
        return obs[0], float(r[0]), bool(done), False, info
