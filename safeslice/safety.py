"""Safety components of Safe-Slice.

* UpperForecaster  - the verifier's safety model: a calibrated upper forecast of next-step
                     demand per slice (empirical quantile of one-step log growth).
* Verifier         - verify-and-repair layer (a shield). Every allocation proposed by the
                     agent / allocator is projected onto the feasible set
                         { x >= floor(d_up),  sum(x) <= B }
                     with the minimum Euclidean change. Capacity is always guaranteed;
                     SLA floors hold whenever demand stays below the upper forecast. The
                     forecast is kept calibrated online by adaptive conformal inference
                     (ACI, Gibbs & Candes 2021): per episode and slice, an offset theta is
                     raised after every miss and lowered otherwise, so the long-run miss
                     rate tends to alpha = 1 - level for ANY demand sequence (shift included):
                         |mean(miss) - alpha| <= (theta_max - theta_min + gamma) / (gamma T).
                     If the floors do not fit in B there is no guarantee to enforce: with
                     `defer=True` the proposal is kept (capacity-scaled), so the allocator's
                     risk-aware trade-off decides; otherwise (no proposal, e.g. the heuristic) all
                     margins are shrunk by the same fraction towards the point forecast.
* ShiftDetector    - two-sided Page-Hinkley test per slice on the standardised deviation of
                     demand from the training time-of-day profile, plus an exceedance-rate
                     monitor on the safety model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import EnvConfig


def noisy_traces(demands: np.ndarray, cfg: EnvConfig, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return demands * np.exp(rng.normal(0, cfg.noise_std, demands.shape))


class UpperForecaster:
    """Hour-of-day conformal upper forecast of next-step demand.

        upper_k(t) = (last_k + eps_k) * exp(margin * q_k[hour(t)]) - eps_k

    q_k[h] is the `level` quantile of one-step log growth of (demand + eps_k) on training
    traffic for target slots in hour h (morning ramps need more headroom than stable
    hours). eps_k = 0.25 x the slice's mean demand keeps near-zero night-time call/SMS
    traffic from producing huge relative growth."""

    def __init__(self, level: float = 0.97, eps_frac: float = 0.25):
        self.level, self.eps_frac = level, eps_frac
        self.q = np.zeros((24, 3))
        self.eps = np.ones(3)

    def fit(self, demands: np.ndarray, cfg: EnvConfig, seed: int = 0) -> "UpperForecaster":
        d = noisy_traces(demands, cfg, seed)
        self.eps = self.eps_frac * d.mean((0, 1))
        r = np.log((d[:, 1:] + self.eps) / (d[:, :-1] + self.eps))      # (E, T-1, 3), target slot = j+1
        hour = np.arange(1, d.shape[1]) // 6
        by_hour = [r[:, hour == h].reshape(-1, 3) for h in range(24)]
        self.q = np.stack([np.quantile(x, self.level, axis=0) for x in by_hour])
        self.q50 = np.stack([np.quantile(x, 0.5, axis=0) for x in by_hour])
        # full growth distribution (equiprobable scenarios) for the risk-optimal repair (RiskRepair)
        self.u = (np.arange(self.n_scen) + 0.5) / self.n_scen
        self.qgrid = np.stack([np.quantile(x, self.u, axis=0) for x in by_hour])     # (24, S, 3)
        return self

    n_scen = 100

    def scenarios(self, last: np.ndarray, t: int = 0, theta=0.0) -> np.ndarray:
        """(N, S, 3) equiprobable next-step demand scenarios, shifted by the ACI log offset theta."""
        th = np.asarray(theta, dtype=np.float64)
        th = th[:, None, :] if th.ndim == 2 else th
        g = self.qgrid[min(t, 143) // 6][None]
        return np.maximum((last[:, None, :] + self.eps) * np.exp(g + th) - self.eps, 0.0)

    def upper(self, last: np.ndarray, margin: float | np.ndarray = 1.0, t: int = 0, theta=0.0) -> np.ndarray:
        """Upper forecast; `margin` scales the calibrated growth, `theta` is the ACI log offset."""
        m = np.asarray(margin, dtype=np.float64)
        if m.ndim == 1:
            m = m[:, None]
        q = self.q[min(t, 143) // 6]
        return np.maximum((last + self.eps) * np.exp(q * m + theta) - self.eps, 0.0)

    def point(self, last: np.ndarray, t: int = 0) -> np.ndarray:
        """Median forecast of next-step demand."""
        return np.maximum((last + self.eps) * np.exp(self.q50[min(t, 143) // 6]) - self.eps, 0.0)

    def state(self) -> dict:
        return {"level": self.level, "eps": self.eps.tolist(), "q_by_hour": self.q.round(4).tolist()}


@dataclass
class VerifyReport:
    repaired: np.ndarray        # (N,) bool - proposal changed
    change: np.ndarray          # (N,) L1 change in Mbps
    infeasible: np.ndarray      # (N,) bool - floors exceed B


class Verifier:
    def __init__(self, cfg: EnvConfig, forecaster: UpperForecaster, gamma: float = 0.05):
        self.cfg, self.fc, self.gamma = cfg, forecaster, gamma   # gamma = 0 -> fixed (non-adaptive) shield
        self.alpha = 1.0 - forecaster.level
        self.theta, self._up = None, None

    def _adapt(self, demand: np.ndarray, t: int) -> None:
        """ACI step: compare the demand just observed with the nominal forecast made for it."""
        if t <= self.cfg.hist or self.theta is None or self.theta.shape != demand.shape:
            self.theta, self._up = np.zeros_like(demand), None          # new episode batch
        elif self._up is not None:
            miss = (demand > self._up).astype(float)
            self.theta = np.clip(self.theta + self.gamma * (miss - self.alpha), -1.0, 2.0)

    def _needs(self, d: np.ndarray, queue: np.ndarray) -> np.ndarray:
        c = self.cfg
        return np.stack([c.embb_sla * d[:, 0], c.urllc_need(d[:, 1]),
                         np.maximum(0.0, queue + d[:, 2] - c.mmtc_qmax)], 1)

    def floors(self, last_demand: np.ndarray, queue: np.ndarray, margin=1.0, t: int = 0,
               min_demand: np.ndarray | float = 0.0) -> np.ndarray:
        """SLA floors for step t from the demand of step t-1. Call once per step (it updates ACI).
        `min_demand` (from operator intents) can only raise the demand forecast, never lower it."""
        self._adapt(last_demand, t)
        self._ctx = (last_demand, queue, t, min_demand)                  # for RiskRepair
        self._up = self.fc.upper(last_demand, 1.0, t, self.theta)
        self.pt = self._needs(self.fc.point(last_demand, t), queue)      # used if floors do not fit
        return self._needs(np.maximum(self.fc.upper(last_demand, margin, t, self.theta), min_demand), queue)

    def project(self, x: np.ndarray, floors: np.ndarray, pt: np.ndarray | None = None,
                defer: bool = False, priority: np.ndarray | None = None,
                repair: "RiskRepair | None" = None) -> tuple[np.ndarray, VerifyReport]:
        """pt: point-forecast needs. If the floors exceed B: the risk-optimal repair (if given), else
        keep the proposal (defer) or shrink towards pt.
        priority (N,): slice an operator intent protects (-1: none); when deferring, that slice still
        gets its floor and the other slices share the rest in the proposal's proportions."""
        B = self.cfg.B
        x = np.clip(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, None)
        pt = np.zeros_like(floors) if pt is None else np.minimum(pt, floors)
        out = np.empty_like(x)
        infeasible = floors.sum(1) > B
        risk = {}
        if repair is not None and infeasible.any():
            idx = np.where(infeasible)[0]
            risk = dict(zip(idx.tolist(), repair(self, idx, x[idx])))
        for i in range(len(x)):
            m = floors[i]
            if i in risk:
                out[i] = risk[i]
                continue
            if infeasible[i] and defer:
                k = -1 if priority is None else int(priority[i])
                if 0 <= k and m[k] <= B:
                    y = x[i].copy(); y[k] = max(x[i, k], m[k])
                    rest = np.arange(3) != k
                    y[rest] *= min(1.0, (B - y[k]) / max(y[rest].sum(), 1e-9))
                    out[i] = y
                else:
                    out[i] = x[i] * min(1.0, B / max(x[i].sum(), 1e-9))
                continue
            if infeasible[i]:
                p = pt[i]
                if p.sum() <= B:      # same fraction of every margin is given up
                    out[i] = p + (m - p) * (B - p.sum()) / (m.sum() - p.sum())
                else:                 # even the point forecast does not fit: URLLC, then pro rata
                    y = p.copy(); y[1] = min(p[1], B)
                    y[[0, 2]] *= (B - y[1]) / max(p[0] + p[2], 1e-9)
                    out[i] = y
                continue
            y = np.maximum(x[i], m)
            if y.sum() <= B:
                out[i] = y
                continue
            lo, hi = 0.0, float(x[i].max())  # sum(max(m, x - lam)) is non-increasing in lam
            for _ in range(60):
                lam = 0.5 * (lo + hi)
                if np.maximum(m, x[i] - lam).sum() > B:
                    lo = lam
                else:
                    hi = lam
            out[i] = np.maximum(m, x[i] - hi)
        change = np.abs(out - x).sum(1)
        return out, VerifyReport(change > 1e-6, change, infeasible)


class RiskRepair:
    """Risk-optimal repair for infeasible states (journal v2, ANALYSIS_PLAN_v2 D1).

    When the SLA floors do not fit in B there is no allocation that meets every floor. Instead of
    deferring to the allocator, choose

        x* = argmin_{x >= 0, sum x <= B}  U(x) + rho * sum_k ((x_k - p_k) / B)^2,
        U(x) = sum_k CVaR_beta[ g_k(x_k, D_k) ],   g_k = w_k * max(0, (n_k(D_k) - x_k) / z_k(D_k)),

    where D_k follows the verifier's own forecast distribution for the next step (the hour-of-day
    distribution of one-step log growth, S equiprobable scenarios, shifted by the ACI offset theta),
    n_k is the slice's SLA need and z_k its normaliser exactly as in the step cost, w_k the cost
    weights and p the allocator's proposal (rho = 0: ignore it).

    Theorem 2 (stated in the paper):
      (i)  g_k >= the slice's true shortfall term for every x (the true term additionally clips at 1
           and caps the mMTC queue), and CVaR is monotone and subadditive, so for ANY dependence
           between the slices' demands   CVaR_beta[c(x, D)] <= U(x);   equality holds for comonotone
           demands without clipping. The repair therefore minimises a bound on the step's tail cost
           that does not need a model of cross-slice correlation.
      (ii) each g_k is convex and piecewise linear in x_k, so U and the objective are separable and
           convex; on the grid x_k in {0, Δ, ..., B} the greedy rule "give the next Δ to the slice
           with the largest decrease of its term" is exactly optimal (the marginal decreases of a
           convex function are non-increasing, so selecting the largest B/Δ of them is consistent),
           and the grid optimum is within L·Δ of the continuous optimum (L = the largest slope).
    """

    def __init__(self, cfg, beta: float = 0.95, prox: float = 0.0, delta: float = 0.5, chunk: int = 32,
                 horizon: int = 1, shift: bool = True):
        """horizon: mMTC look-ahead H (v2.1; 1 = myopic, as registered). shift: apply the ACI offset theta
        to the scenarios (registered) or use the calibrated distribution (theta then only sets the floors)."""
        self.cfg, self.beta, self.prox, self.chunk = cfg, beta, prox, chunk
        self.horizon, self.shift = horizon, shift
        self.G = int(round(cfg.B / delta))
        self.X = np.linspace(0.0, cfg.B, self.G + 1)                   # grid of allocations per slice

    def objective(self, D: np.ndarray, queue: np.ndarray, x: np.ndarray, proposal: np.ndarray | None = None
                  ) -> np.ndarray:
        """U(x) (+ proximal term) for scenarios D (n,S,3), queue (n,), allocations x (n,...,3) -> (n,...)."""
        f = self._terms(D, queue, x[..., None, :])
        if self.prox and proposal is not None:
            f = f + self.prox * ((x - proposal.reshape(len(x), *[1] * (x.ndim - 2), 3)) / self.cfg.B) ** 2
        return f.sum(-1)

    def _terms(self, D, queue, x):
        """Per-slice CVaR_beta of g_k. D (n,S,3); x broadcastable to (n,...,1,3) -> (n,...,3)."""
        c, w = self.cfg, self.cfg.cost_w
        extra = x.ndim - 3                                             # grid axes between n and S

        def R(a):
            return a.reshape(a.shape[0], *[1] * extra, *a.shape[1:])
        De, Du, Dm = R(D[..., 0]), R(D[..., 1]), R(D[..., 2])         # (n, [1]*extra, S)
        xe, xu, xm = x[..., 0], x[..., 1], x[..., 2]
        ge = w[0] * np.maximum(0.0, (c.embb_sla * De - xe) / np.maximum(De, 1e-6))
        nu = c.urllc_need(Du)
        gu = w[1] * np.maximum(0.0, (nu - xu) / nu)
        q, gm = R(np.asarray(queue, dtype=np.float64)[:, None]), 0.0   # mMTC backlog over H steps (convex in x)
        for _ in range(self.horizon):
            q = np.maximum(0.0, q + Dm - xm)
            gm = gm + np.maximum(0.0, (q - c.mmtc_qmax) / (c.mmtc_qmax + Dm))
        g = np.stack([ge, gu, w[2] * gm / self.horizon], -1)          # (n, ..., S, 3)
        k = max(1, int(round((1 - self.beta) * D.shape[1])))           # equiprobable scenarios: mean of top k
        top = -np.partition(-g, k - 1, axis=-2)[..., :k, :]
        return top.mean(-2)

    def solve(self, D: np.ndarray, queue: np.ndarray, proposal: np.ndarray) -> np.ndarray:
        """Exact grid optimum of the repair problem for scenarios D (n,S,3) -> (n,3)."""
        out = np.empty((len(D), 3))
        X, B = self.X, self.cfg.B
        for s in range(0, len(D), self.chunk):
            d, q, p = D[s:s + self.chunk], queue[s:s + self.chunk], proposal[s:s + self.chunk]
            f = self._terms(d, q, np.broadcast_to(X[None, :, None, None], (1, len(X), 1, 3)))   # (n, G+1, 3)
            if self.prox:
                f = f + self.prox * ((X[None, :, None] - p[:, None, :]) / B) ** 2
            dec = (f[:, :-1] - f[:, 1:]).transpose(0, 2, 1)             # (n, 3, G) non-increasing in G
            flat = dec.reshape(len(d), -1)
            thr = -np.partition(-flat, self.G - 1, axis=1)[:, self.G - 1]  # G-th largest decrease
            take = (dec > thr[:, None, None]) & (dec > 0)
            cnt = take.sum(2)
            # ties at the threshold: fill the remaining budget slice by slice (any order is optimal)
            tie = (dec == thr[:, None, None]) & (thr[:, None, None] > 0)
            room = self.G - cnt.sum(1)
            for k in range(3):
                add = np.minimum(tie[:, k].sum(1), room)
                cnt[:, k] += add
                room -= add
            out[s:s + self.chunk] = cnt * (B / self.G)
        return out

    def __call__(self, verifier: Verifier, idx: np.ndarray, proposal: np.ndarray) -> np.ndarray:
        last, queue, t, min_demand = verifier._ctx
        th = verifier.theta[idx] if verifier.theta is not None and self.shift else 0.0
        D = verifier.fc.scenarios(last[idx], t, th)
        if np.ndim(min_demand) == 2:                                    # intents can only raise demand
            D = np.maximum(D, np.asarray(min_demand)[idx][:, None, :])
        return self.solve(D, np.asarray(queue)[idx], proposal)


class ShiftDetector:
    """Per-slice two-sided Page-Hinkley test on standardised one-step innovations.

    level_t : EWMA of log(d + 1) within the episode (time constant ~3 h), i.e. the site's own
              recent level, so a site that is simply busier than average raises no alarm.
    dev_t   = (log(d_t + 1) - level_{t-1} - m[h]) / s[h]
              m[h], s[h] = mean / std of that innovation at hour h on training traffic, so the
              normal daily ramps (e.g. the morning rise) are not mistaken for a shift and the
              statistic is in units of normal within-day variability.
    The PH threshold h is calibrated on in-distribution validation days for a target
    false-alarm rate (fraction of days with any alarm). An exceedance monitor additionally
    flags a slice whose demand exceeds the safety model's upper forecast far more often than
    its nominal 3%.
    """

    def __init__(self, delta: float = 1.0, h: float = 8.0, ewma: float = 0.1, exceed_window: int = 12,
                 exceed_rate: float = 0.25, t0: int = 6):
        self.delta, self.h, self.ewma, self.t0 = delta, h, ewma, t0
        self.W, self.exceed_rate = exceed_window, exceed_rate

    def _innovations(self, ld: np.ndarray) -> np.ndarray:
        """ld: (E, T, 3) log demand -> raw innovations (E, T, 3) (NaN before t0)."""
        inn = np.full_like(ld, np.nan)
        level = ld[:, self.t0 - 1].copy()
        for t in range(self.t0, ld.shape[1]):
            inn[:, t] = ld[:, t] - level
            level = level + self.ewma * (ld[:, t] - level)
        return inn

    def fit(self, demands: np.ndarray, cfg: EnvConfig, seed: int = 0) -> "ShiftDetector":
        ld = np.log(noisy_traces(demands, cfg, seed) + 1.0)
        self.mu = ld.mean(0)                                  # typical log-demand profile (T, 3)
        inn = self._innovations(ld)
        hour = np.arange(ld.shape[1]) // 6
        self.m = np.zeros((24, 3)); self.s = np.ones((24, 3))
        for h in range(24):
            x = inn[:, hour == h].reshape(-1, 3)
            x = x[~np.isnan(x).any(1)]
            if len(x):
                self.m[h], self.s[h] = x.mean(0), x.std(0) + 1e-3
        return self

    def _dev(self, inn: np.ndarray, t: int) -> np.ndarray:
        h = min(t, 143) // 6
        return (inn - self.m[h]) / self.s[h]

    def calibrate(self, demands: np.ndarray, cfg: EnvConfig, target_fa: float = 0.1, seed: int = 1) -> float:
        ld = np.log(noisy_traces(demands, cfg, seed) + 1.0)
        inn = self._innovations(ld)
        n = ld.shape[0]
        gp = np.zeros((n, 3)); gn = np.zeros((n, 3)); best = np.zeros(n)
        for t in range(self.t0, ld.shape[1] - 1):
            z = self._dev(inn[:, t], t)
            gp = np.maximum(0, gp + z - self.delta)
            gn = np.maximum(0, gn - z - self.delta)
            best = np.maximum(best, np.maximum(gp, gn).max(1))
        self.h = float(np.quantile(best, 1 - target_fa))
        return self.h

    # ---- online use (vectorised over N episodes)
    def reset(self, n: int) -> None:
        self.gp = np.zeros((n, 3)); self.gn = np.zeros((n, 3)); self.level = None
        self.exceed = np.zeros((n, self.W, 3)); self.flag = np.zeros((n, 3), bool)
        self.alarm_t = np.full(n, -1)

    def update(self, t: int, demand: np.ndarray, upper_pred: np.ndarray) -> dict:
        """t: slot index of `demand` (the demand just observed)."""
        ld = np.log(demand + 1.0)
        if self.level is None:
            self.level = ld.copy()
        z = self._dev(ld - self.level, t)
        self.level = self.level + self.ewma * (ld - self.level)
        self.gp = np.maximum(0, self.gp + z - self.delta)
        self.gn = np.maximum(0, self.gn - z - self.delta)
        stat = np.maximum(self.gp, self.gn)
        self.exceed = np.concatenate([self.exceed[:, 1:], (demand > upper_pred)[:, None]], 1)
        ex_rate = self.exceed.mean(1)
        on = (stat > self.h) | (ex_rate > self.exceed_rate)
        off = (stat < 0.5 * self.h) & (ex_rate <= self.exceed_rate)
        self.flag = np.where(on, True, np.where(off, False, self.flag))
        newly = self.flag.any(1) & (self.alarm_t < 0)
        self.alarm_t[newly] = t
        return {"z": z, "stat": stat, "exceed_rate": ex_rate, "flag": self.flag.copy()}
