"""Safety components of Safe-Slice.

* UpperForecaster  - the verifier's safety model: a calibrated upper forecast of next-step
                     demand per slice (empirical quantile of one-step log growth).
* Verifier         - verify-and-repair layer (a shield). Every allocation proposed by the
                     agent / allocator is projected onto the feasible set
                         { x >= floor(d_up),  sum(x) <= B }
                     with the minimum Euclidean change. Capacity is always guaranteed;
                     SLA floors are guaranteed whenever demand stays below the safety
                     model's upper forecast (the usual "shield is only as good as its
                     safety model" caveat, Koenighofer et al. 2025).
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
        self.q = np.stack([np.quantile(r[:, hour == h].reshape(-1, 3), self.level, axis=0) for h in range(24)])
        return self

    def upper(self, last: np.ndarray, margin: float | np.ndarray = 1.0, t: int = 0) -> np.ndarray:
        m = np.asarray(margin, dtype=np.float64)
        if m.ndim == 1:
            m = m[:, None]
        q = self.q[min(t, 143) // 6]
        return np.maximum((last + self.eps) * np.exp(q * m) - self.eps, 0.0)

    def state(self) -> dict:
        return {"level": self.level, "eps": self.eps.tolist(), "q_by_hour": self.q.round(4).tolist()}


@dataclass
class VerifyReport:
    repaired: np.ndarray        # (N,) bool - proposal changed
    change: np.ndarray          # (N,) L1 change in Mbps
    infeasible: np.ndarray      # (N,) bool - floors exceed B, priority fallback used
    capacity_fixed: np.ndarray  # (N,) bool - proposal exceeded B


class Verifier:
    PRIORITY = (1, 0, 2)  # URLLC, eMBB, mMTC

    def __init__(self, cfg: EnvConfig, forecaster: UpperForecaster):
        self.cfg = cfg
        self.fc = forecaster

    def floors(self, last_demand: np.ndarray, queue: np.ndarray, margin=1.0, t: int = 0) -> np.ndarray:
        c = self.cfg
        up = self.fc.upper(last_demand, margin, t)
        return np.stack([
            c.embb_sla * up[:, 0],
            up[:, 1] + c.urllc_headroom,
            np.maximum(0.0, queue + up[:, 2] - c.mmtc_qmax),
        ], 1)

    def project(self, x: np.ndarray, floors: np.ndarray) -> tuple[np.ndarray, VerifyReport]:
        B = self.cfg.B
        x = np.clip(np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0), 0.0, None)
        cap_fixed = x.sum(1) > B + 1e-6
        out = np.empty_like(x)
        infeasible = floors.sum(1) > B
        for i in range(len(x)):
            m = floors[i]
            if infeasible[i]:
                # Graceful degradation when the floors cannot all fit: URLLC keeps its full
                # floor (critical), the eMBB and mMTC floors are scaled down proportionally
                # to the capacity that is left. Since the scaled floors sum to B, the
                # result is exactly those floors.
                y = np.zeros(3)
                y[1] = min(m[1], B)
                rest = B - y[1]
                other = m[0] + m[2]
                if other > 0:
                    y[0], y[2] = m[0] * rest / other, m[2] * rest / other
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
        return out, VerifyReport(change > 1e-6, change, infeasible, cap_fixed)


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
