"""Sensitivity of Safe-Slice and its closest baselines to deployment conditions (test splits).

    python sensitivity.py

One factor at a time around the frozen operating point (seeds 0-2): capacity B (policies trained at
the nominal B), verifier level 1 - alpha, ACI step gamma, surge strength, and measurement noise.
Methods: Safe-Slice (rule planner), its allocator without verifier (CVaR-PPO k = 0.06), heuristic
m = 1.0 and m = 2.0. Writes results/sensitivity.csv and results/figures/sensitivity.png.
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from evaluate import SAFE_SLICE, methods_for_seed, split_data, static_methods
from safeslice.common import RESULTS, build_safety, env_config, load_splits
from safeslice.env import Surge
from safeslice.runner import cvar, rollout

METHODS = [SAFE_SLICE, "cvar_ppo (k=0.06)", "heuristic (m=1.0)", "heuristic (m=2.0)"]
SEEDS = [0, 1, 2]


def main():
    splits = load_splits()
    base = env_config(splits)
    grid = [("B (Mbps)", base.B * f, {"B": base.B * f}) for f in (0.85, 1.0, 1.15)]
    grid += [("1 - alpha", lv, {"level": lv}) for lv in (0.95, 0.97, 0.99)]
    grid += [("gamma", g, {"gamma": g}) for g in (0.0, 0.02, 0.05, 0.1)]
    grid += [("surge strength", s, {"surge": s}) for s in (0.5, 1.0, 1.5)]
    grid += [("noise std", n, {"noise_std": n}) for n in (0.02, 0.05, 0.1)]
    rows = []
    for factor, value, kw in grid:
        cfg = replace(base, B=kw.get("B", base.B), noise_std=kw.get("noise_std", base.noise_std))
        fc, ver, det = build_safety(splits, cfg, kw.get("level", 0.97), kw.get("gamma", 0.05))
        for sp in ["id_test", "surge"]:
            d, surge = split_data(splits, sp)
            if surge is not None:
                surge = Surge(surge.k, 1 + (surge.mult - 1) * kw.get("surge", 1.0), surge.start, surge.length)
            elif "surge" in kw:
                continue
            for seed in SEEDS:
                ms = {**static_methods(cfg, ver), **methods_for_seed(seed, cfg, fc, ver, det)}
                for m in METHODS:
                    if seed > 0 and m.startswith("heuristic"):
                        continue        # deterministic: one run
                    r = rollout(ms[m](), d, cfg, surge=surge)
                    rows.append({"factor": factor, "value": value, "split": sp, "method": m, "seed": seed,
                                 "viol_rate": r["viol"].any(2).mean(), "cvar95": cvar(r["cost"]),
                                 "reward": r["reward"].mean()})
        print(factor, value, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "sensitivity.csv", index=False)
    print(df.groupby(["split", "factor", "value", "method"])[["viol_rate", "cvar95", "reward"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
