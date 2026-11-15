"""Evaluate every non-LLM method on all test splits (all 10 seeds for learned methods).

    python evaluate.py

Writes results/episodes.csv (one row per method x seed x split x episode) and
results/pooled.csv (split-level tail metrics). LLM-based methods are evaluated by
evaluate_llm.py on a fixed episode subset (API budget).

Constrained methods are run at several limits/margins so they can be compared at equal reward.
"""
from __future__ import annotations

import copy
import time

import pandas as pd

from safeslice.agent import RulePlanner, SafeSliceAgent
from safeslice.baselines import ChanceMPC, CostModelShield, EqualSplit, Oracle, PriorityHeuristic, Proportional
from safeslice.common import ALGOS, RESULTS, RUNS, SEEDS, build_safety, env_config, load_splits, quantile_forecaster
from safeslice.env import EnvConfig
from safeslice.ppo import Policy
from safeslice.runner import episode_metrics, make_surge, pooled_metrics, rollout
from safeslice.safety import Verifier

TEST_SPLITS = ["id_test", "temporal_shift", "spatial_shift", "surge"]
HEURISTIC_MARGINS = [1.0, 1.25, 1.5, 2.0]
MPC_TARGETS = [0.8, 0.9, 0.95, 0.99]
SAFE_SLICE = "Safe-Slice (rule planner)"


class Alloc:
    """Allocator-only controller (no verifier)."""

    def __init__(self, pol):
        self.pol = pol

    def __call__(self, obs, env):
        return self.pol(obs)


def methods_for_seed(seed: int, cfg: EnvConfig, fc, ver, det) -> dict:
    P = {a: Policy.load(RUNS / a / f"seed{seed}" / "model.pt", cfg.B) for a in ALGOS}
    pair = lambda a, b: {"nominal": P[a], "conservative": P[b]}
    full = pair("ppo_cvar", "ppo_cvar_cons")
    agent = lambda pols, v=ver, d=True, plan=True, defer=True: lambda: SafeSliceAgent(
        pols, v, copy.deepcopy(det) if d else None, RulePlanner() if plan else None, forecaster=fc,
        defer_infeasible=defer)
    lim = lambda a: ALGOS[a].limit
    return {
        # baselines (each constrained family at several limits)
        "ppo": lambda: Alloc(P["ppo"]),
        **{f"ppo_lag (E[c]<={lim(a)})": (lambda a=a: Alloc(P[a]))
           for a in ["ppo_lag_0.02", "ppo_lag_0.01", "ppo_lag", "ppo_lag_0.001"]},
        **{f"cvar_ppo (k={lim(a)})": (lambda a=a: Alloc(P[a]))
           for a in ["ppo_cvar_0.2", "ppo_cvar_0.15", "ppo_cvar_0.12", "ppo_cvar", "ppo_cvar_cons"]},
        "safeslice_like [5]": lambda: CostModelShield(P["safeslice_ppo"], RUNS / "safeslice_ppo" / f"seed{seed}" /
                                                      "cost_model.pt", cfg),
        # Safe-Slice: CVaR allocators (nominal k=0.06, conservative k=0.035) + ACI verifier + detector + planner
        SAFE_SLICE: agent(full),
        # ablations (one component changed at a time)
        "abl: no verifier": agent(full, v=None),
        "abl: fixed shield (no ACI)": agent(full, v=Verifier(cfg, fc, gamma=0.0)),
        "abl: shrink instead of defer": agent(full, defer=False),
        "abl: no detector/planner": agent(full, d=False, plan=False),
        "abl: avg-cost allocator": agent(pair("ppo_lag", "ppo_lag_0.001")),
    }


def static_methods(cfg, ver, qf=None) -> dict:
    """Seed-independent baselines; the MPC family is included when its quantile forecaster is given."""
    mpc = {f"mpc (q={q})": (lambda q=q: ChanceMPC(qf, ver, q)) for q in MPC_TARGETS} if qf is not None else {}
    return {"equal split": lambda: EqualSplit(cfg), "proportional": lambda: Proportional(cfg),
            **{f"heuristic (m={m})": (lambda m=m: PriorityHeuristic(ver, margin=m)) for m in HEURISTIC_MARGINS},
            **mpc, "oracle (perfect forecast)": lambda: Oracle(cfg)}


def split_data(splits, name):
    if name == "surge":
        d = splits["id_test"]
        return d, make_surge(len(d))
    return splits[name], None


def main():
    splits = load_splits()
    cfg = env_config(splits)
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
            print(f"{method:36s} seed={seed} {sp:15s} viol={r['viol'].any(2).mean():.3f} "
                  f"reward={r['reward'].mean():.3f} ({time.time() - t0:.1f}s)", flush=True)

    for name, f in static_methods(cfg, ver, quantile_forecaster(splits, cfg)).items():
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
