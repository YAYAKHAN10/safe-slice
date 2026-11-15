"""Tune / validate the shift detector on VALIDATION data only (never on test).

    python validate_detector.py

val       : Nov 21-22 episodes (in-distribution) -> false-alarm rate
val_surge : the same episodes with synthetic surges drawn with a different seed (7) than the
            test surges (123) -> detection rate and delay.
Writes results/detector_validation.csv.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from safeslice.common import RESULTS, env_config, load_splits
from safeslice.env import EnvConfig, SliceEnv
from safeslice.runner import make_surge
from safeslice.safety import ShiftDetector, UpperForecaster


def run(det: ShiftDetector, fc: UpperForecaster, d: np.ndarray, cfg: EnvConfig, surge=None):
    n = len(d)
    env = SliceEnv(d, cfg, n_envs=n, seed=1000, surge=surge)
    env.reset(np.arange(n)); det.reset(n)
    flags = []
    up = fc.upper(env.last_demand, 1.0, env.t)
    done = False
    while not done:
        _, _, _, done, _ = env.step(np.full((n, 3), cfg.B / 3))
        det.update(env.t - 1, env.last_demand, up)
        flags.append(det.flag.copy())
        up = fc.upper(env.last_demand, 1.0, env.t)
    return np.array(flags), env.t0   # (T', n, 3)


def main():
    S = load_splits()
    cfg = env_config(S)
    fc = UpperForecaster().fit(S["train"], cfg)
    val = S["val"]
    surge = make_surge(len(val), seed=7)
    rows = []
    for delta, ewma in itertools.product([0.25, 0.5, 1.0], [0.02, 0.05, 0.1]):
        det = ShiftDetector(delta=delta, ewma=ewma).fit(S["train"], cfg)
        det.calibrate(val, cfg, target_fa=0.10)
        fl, t0 = run(det, fc, val, cfg)
        fa = fl.any((0, 2)).mean()
        fl2, _ = run(det, fc, val, cfg, surge)
        det_rate, delays = [], []
        for i in range(len(val)):
            a = surge.start[i] - t0; b = a + surge.length[i]
            f = fl2[a:b, i, surge.k[i]]
            det_rate.append(f.any())
            if f.any():
                delays.append(np.argmax(f) * 10)
        rows.append({"delta": delta, "ewma": ewma, "h": round(det.h, 2), "false_alarm_days": fa,
                     "surges_detected": float(np.mean(det_rate)), "median_delay_min": float(np.median(delays)),
                     "mean_delay_min": float(np.mean(delays))})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "detector_validation.csv", index=False)


if __name__ == "__main__":
    main()
