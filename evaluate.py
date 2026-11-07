"""Evaluate every non-LLM method on all test splits (all 5 seeds for learned methods).

    python evaluate.py

Writes results/episodes.csv (one row per method x seed x split x episode) and
results/pooled.csv (split-level tail metrics). LLM-based methods are evaluated by
evaluate_llm.py on a fixed episode subset (API budget).
"""
from __future__ import annotations

import copy
import time

import pandas as pd

from safeslice.agent import RulePlanner, SafeSliceAgent
from safeslice.baselines import CostModelShield, EqualSplit, PriorityHeuristic, Proportional
from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, load_splits
from safeslice.env import EnvConfig
from safeslice.ppo import Policy
from safeslice.runner import episode_metrics, make_surge, pooled_metrics, rollout

TEST_SPLITS = ["id_test", "temporal_shift", "spatial_shift", "surge"]


def policies(seed: int, cfg: EnvConfig) -> dict:
    return {a: Policy.load(RUNS / a / f"seed{seed}" / "model.pt", cfg.B)
            for a in ["ppo", "ppo_lag", "ppo_cvar", "ppo_cvar_cons", "safeslice_ppo"]}


class Alloc:
    """Allocator-only controller (no verifier)."""

    def __init__(self, pol, name):
        self.pol, self.name = pol, name

    def __call__(self, obs, env):
        return self.pol(obs)


def methods_for_seed(seed: int, cfg: EnvConfig, fc, ver, det) -> dict:
    P = policies(seed, cfg)
    cvar_pair = {"nominal": P["ppo_cvar"], "conservative": P["ppo_cvar_cons"]}
    return {
        # baselines
        "ppo": lambda: Alloc(P["ppo"], "ppo"),
        "ppo_lag (avg-cost)": lambda: Alloc(P["ppo_lag"], "ppo_lag"),
        "safeslice_like [5]": lambda: CostModelShield(P["safeslice_ppo"], RUNS / "safeslice_ppo" / f"seed{seed}" /
                                                      "cost_model.pt", cfg),
        "cvar_ppo (allocator only)": lambda: Alloc(P["ppo_cvar"], "ppo_cvar"),
        # Safe-Slice (rule planner) and ablations
        "Safe-Slice (rule planner)": lambda: SafeSliceAgent(cvar_pair, ver, copy.deepcopy(det), RulePlanner()),
        "abl: no verifier": lambda: SafeSliceAgent(cvar_pair, None, copy.deepcopy(det), RulePlanner(), forecaster=fc),
        "abl: no shift detector": lambda: SafeSliceAgent(cvar_pair, ver, None, None),
        "abl: avg-cost allocator": lambda: SafeSliceAgent({"nominal": P["ppo_lag"], "conservative": P["ppo_lag"]},
                                                          ver, copy.deepcopy(det), RulePlanner()),
    }


def static_methods(cfg, ver) -> dict:
    return {"equal split": lambda: EqualSplit(cfg), "proportional": lambda: Proportional(cfg),
            "priority heuristic": lambda: PriorityHeuristic(ver)}


def split_data(splits, name):
    if name == "surge":
        d = splits["id_test"]
        return d, make_surge(len(d))
    return splits[name], None


def main():
    cfg = EnvConfig()
    splits = load_splits()
    fc, ver, det = build_safety(splits, cfg)
    rows, pooled = [], []

    def run(method, seed, factory):
        for sp in TEST_SPLITS:
            d, surge = split_data(splits, sp)
            t0 = time.time()
            r = rollout(factory(), d, cfg, surge=surge)
            for m in episode_metrics(r, surge):
                rows.append({"method": method, "seed": seed, "split": sp, **m})
            pooled.append({"method": method, "seed": seed, "split": sp, **pooled_metrics(r)})
            print(f"{method:28s} seed={seed} {sp:15s} viol={r['viol'].any(2).mean():.3f} "
                  f"util={r['util'].mean():.3f} ({time.time() - t0:.1f}s)", flush=True)

    for name, f in static_methods(cfg, ver).items():
        run(name, -1, f)
    for seed in SEEDS:
        for name, f in methods_for_seed(seed, cfg, fc, ver, det).items():
            run(name, seed, f)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "episodes.csv", index=False)
    pd.DataFrame(pooled).to_csv(RESULTS / "pooled.csv", index=False)
    print("wrote", RESULTS / "episodes.csv")


if __name__ == "__main__":
    main()
