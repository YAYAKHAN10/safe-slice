"""Evaluate every non-LLM method on all test splits (all 10 seeds for learned methods).

    python evaluate.py

Writes results/episodes.csv (one row per method x seed x split x episode) and
results/pooled.csv (split-level tail metrics). LLM-based methods are evaluated by
evaluate_llm.py on a fixed episode subset (API budget).

Constrained methods are run at several limits/margins so they can be compared at equal reward.

URLLC delay model (journal v2, claim C9): SAFESLICE_URLLC=mismatch runs the simulator with the delay model
fitted to 5G-LENA (runs/urllc_model.json, ns3_calibrate.py) while every controller keeps the M/M/1 model it
was designed/trained with; SAFESLICE_URLLC=aware also gives the calibrated model to the model-based parts
(verifier floors, MPC, heuristic; learned policies are not retrained). The oracle always knows the true model.
Results go to results/[<dataset>/]urllc_<mode>/.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import replace

import pandas as pd

from safeslice.agent import RulePlanner, SafeSliceAgent
from safeslice.baselines import ChanceMPC, CostModelShield, EqualSplit, Oracle, PriorityHeuristic, Proportional
from safeslice.common import ALGOS, RESULTS, ROOT, RUNS, SEEDS, build_safety, env_config, load_splits, quantile_forecaster
from safeslice.env import EnvConfig
from safeslice.ppo import Policy, SautePolicy
from safeslice.runner import episode_metrics, make_surge, pooled_metrics, rollout
from safeslice.safety import RiskRepair, Verifier

TEST_SPLITS = ["id_test", "temporal_shift", "spatial_shift", "surge"]
HEURISTIC_MARGINS = [1.0, 1.25, 1.5, 2.0]
MPC_TARGETS = [0.8, 0.9, 0.95, 0.99]
SAFE_SLICE = "Safe-Slice (rule planner)"          # v1: defer when the floors do not fit
SAFE_SLICE_V2 = "Safe-Slice v2 (repair)"           # v2: adopted repair (ANALYSIS_PLAN_v2 D1, amendment v2.1)
# D1 / v2.1 decision (validation, results/repair_validation_v21.csv): mMTC look-ahead H = 3, calibrated
# (unshifted) scenarios, beta = 0 (expected shortfall cost), proximal weight rho = 1.
REPAIR_V2 = dict(horizon=3, shift=False, beta=0.0, prox=1.0)


class Alloc:
    """Allocator-only controller (no verifier)."""

    def __init__(self, pol):
        self.pol = pol

    def __call__(self, obs, env):
        return self.pol(obs)


class ShieldedMPC:
    """MPC proposal passed through the Safe-Slice verifier (same ACI floors, defer when infeasible): isolates
    what the RL allocator adds beyond the safety layer (claim C11)."""

    def __init__(self, mpc: ChanceMPC, verifier: Verifier):
        self.mpc, self.v = mpc, verifier

    def __call__(self, obs, env):
        x = self.mpc(obs, env)
        floors = self.v.floors(env.last_demand, env.q, 1.0, env.t)
        return self.v.project(x, floors, self.v.pt, defer=True)[0]


def methods_for_seed(seed: int, cfg: EnvConfig, fc, ver, det) -> dict:
    path = lambda a: RUNS / a / f"seed{seed}" / "model.pt"
    P = {a: Policy.load(path(a), cfg.B) for a in ALGOS if not a.startswith("saute") and path(a).exists()}
    pair = lambda a, b: {"nominal": P[a], "conservative": P[b]}
    full = pair("ppo_cvar", "ppo_cvar_cons")
    agent = lambda pols, v=ver, d=True, plan=True, defer=True, repair=None: lambda: SafeSliceAgent(
        pols, v, copy.deepcopy(det) if d else None, RulePlanner() if plan else None, forecaster=fc,
        defer_infeasible=defer, repair=RiskRepair(cfg, **repair) if repair else None)
    lim = lambda a: ALGOS[a].limit
    return {
        # baselines (each constrained family at several limits)
        "ppo": lambda: Alloc(P["ppo"]),
        **{f"ppo_lag (E[c]<={lim(a)})": (lambda a=a: Alloc(P[a]))
           for a in ["ppo_lag_0.02", "ppo_lag_0.01", "ppo_lag", "ppo_lag_0.001", "ppo_lag_0.0005", "ppo_lag_0.0002"] if a in P},
        **{f"cvar_ppo (k={lim(a)})": (lambda a=a: Alloc(P[a]))
           for a in ["ppo_cvar_0.2", "ppo_cvar_0.15", "ppo_cvar_0.12", "ppo_cvar", "ppo_cvar_cons", "ppo_cvar_0.02",
                     "ppo_cvar_0.01"] if a in P},
        "safeslice_like [5]": lambda: CostModelShield(P["safeslice_ppo"], RUNS / "safeslice_ppo" / f"seed{seed}" /
                                                      "cost_model.pt", cfg),
        # Safe-Slice: CVaR allocators (nominal k=0.06, conservative k=0.035) + ACI verifier + detector + planner
        SAFE_SLICE: agent(full),
        SAFE_SLICE_V2: agent(full, repair=REPAIR_V2),
        # ablations (one component changed at a time)
        "abl: no verifier": agent(full, v=None),
        "abl: fixed shield (no ACI)": agent(full, v=Verifier(cfg, fc, gamma=0.0)),
        "abl: shrink instead of defer": agent(full, defer=False),
        "abl: no detector/planner": agent(full, d=False, plan=False),
        "abl: avg-cost allocator": agent(pair("ppo_lag", "ppo_lag_0.001")),
        # journal v2 baselines, included once trained (train.py --algo ...)
        **{f"saute (b={lim(a)})": (lambda a=a: SautePolicy(path(a), cfg.B))
           for a in ["saute_0.06", "saute_0.02", "saute_0.005", "saute_0.002", "saute_0.001"] if path(a).exists()},
        **{f"ppo_pid (E[c]<={lim(a)})": (lambda a=a: Alloc(P[a]))
           for a in ["ppo_pid_0.01", "ppo_pid", "ppo_pid_0.001", "ppo_pid_0.0005", "ppo_pid_0.0002"] if a in P},
    }


def static_methods(cfg, ver, qf=None) -> dict:
    """Seed-independent baselines; the MPC family is included when its quantile forecaster is given."""
    mpc = {f"mpc (q={q})": (lambda q=q: ChanceMPC(qf, ver, q)) for q in MPC_TARGETS} if qf is not None else {}
    shielded = {"mpc+shield": lambda: ShieldedMPC(ChanceMPC(qf, ver, 0.95), copy.deepcopy(ver))} if qf is not None else {}
    return {"equal split": lambda: EqualSplit(cfg), "proportional": lambda: Proportional(cfg),
            **{f"heuristic (m={m})": (lambda m=m: PriorityHeuristic(ver, margin=m)) for m in HEURISTIC_MARGINS},
            # C11: the heuristic with the same repair; it has no allocator proposal, so no proximal term
            "heuristic+repair (m=1.0)": lambda: PriorityHeuristic(copy.deepcopy(ver), 1.0,
                                                                   repair=RiskRepair(cfg, **{**REPAIR_V2, "prox": 0.0})),
            **mpc, **shielded, "oracle (perfect forecast)": lambda: Oracle(cfg)}


EXT_HEURISTIC_MARGINS = [2.5, 3.0, 4.0]          # amendment v2.8 (exploratory)
EXT_MPC_MARGINS = [1.1, 1.25, 1.5]                 # MPC q = 0.99 with its reservation scaled


def ext_static_methods(cfg, ver, qf) -> dict:
    """Exploratory sweep extension of the static families (amendment v2.8); not part of static_methods."""
    return {**{f"heuristic (m={m})": (lambda m=m: PriorityHeuristic(ver, margin=m)) for m in EXT_HEURISTIC_MARGINS},
            **{f"mpc (q=0.99, x{k})": (lambda k=k: ChanceMPC(qf, ver, 0.99, margin=k)) for k in EXT_MPC_MARGINS}}


def split_data(splits, name):
    if name == "surge":
        d = splits["id_test"]
        return d, make_surge(len(d))
    return splits[name], None


URLLC_MODE = os.environ.get("SAFESLICE_URLLC", "mm1")


def urllc_configs(cfg: EnvConfig) -> tuple[EnvConfig, EnvConfig]:
    """(controller config, simulator config) for SAFESLICE_URLLC = mm1 | mismatch | aware."""
    if URLLC_MODE == "mm1":
        return cfg, cfg
    if URLLC_MODE not in ("mismatch", "aware"):
        raise ValueError(f"SAFESLICE_URLLC={URLLC_MODE}")
    # radio-level model, shared by every dataset (fitted once on Milan training steps)
    sim = replace(cfg, urllc_model=json.loads((ROOT / "runs" / "urllc_model.json").read_text()))
    return (sim if URLLC_MODE == "aware" else cfg), sim


def main():
    global RESULTS
    splits = load_splits()
    cfg, sim_cfg = urllc_configs(env_config(splits))
    if URLLC_MODE != "mm1":
        RESULTS = RESULTS / f"urllc_{URLLC_MODE}"
    fc, ver, det = build_safety(splits, cfg)
    rows, pooled = [], []

    def run(method, seed, factory):
        for sp in TEST_SPLITS:
            d, surge = split_data(splits, sp)
            t0 = time.time()
            r = rollout(factory(), d, sim_cfg, surge=surge)
            for m in episode_metrics(r, surge):
                rows.append({"method": method, "seed": seed, "split": sp, **m})
            pooled.append({"method": method, "seed": seed, "split": sp, **pooled_metrics(r)})
            print(f"{method:36s} seed={seed} {sp:15s} viol={r['viol'].any(2).mean():.3f} "
                  f"reward={r['reward'].mean():.3f} ({time.time() - t0:.1f}s)", flush=True)

    for name, f in static_methods(cfg, ver, quantile_forecaster(splits, cfg)).items():
        run(name, -1, (lambda: Oracle(sim_cfg)) if name.startswith("oracle") else f)
    for seed in SEEDS:
        for name, f in methods_for_seed(seed, cfg, fc, ver, det).items():
            run(name, seed, f)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "episodes.csv", index=False)
    pd.DataFrame(pooled).to_csv(RESULTS / "pooled.csv", index=False)
    print("wrote", RESULTS / "episodes.csv")


if __name__ == "__main__":
    main()
