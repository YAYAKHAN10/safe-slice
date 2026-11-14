"""Choose the verifier's ACI step size gamma and check its repair rule on VALIDATION data only.

    python validate_shield.py

The shield is run on its own (zero proposal = the priority heuristic) on the validation days,
without and with surges (seed 7; test surges use seed 123) and with extra demand volatility
(the shift ACI is built for). gamma is chosen as the value with the lowest CVaR95 under volatility
whose violation rate on plain validation days rises by at most 1 point.
Writes results/shield_validation.csv.

Part 2 (agent): full Safe-Slice with the verifier's infeasible rule "shrink" vs "defer" (keep the
allocator's proposal), all seeds. Rule fixed before running: adopt "defer" if it lowers mean CVaR95
under both surge and volatility and raises the plain-validation violation rate by <= 1 point.
Writes results/verifier_mode_validation.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import copy

from safeslice.agent import RulePlanner, SafeSliceAgent
from safeslice.baselines import PriorityHeuristic
from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, load_splits
from safeslice.ppo import Policy
from safeslice.env import EnvConfig
from safeslice.runner import cvar, make_surge, rollout
from safeslice.safety import UpperForecaster, Verifier


class OldRepair(Verifier):
    """Phase-2 infeasible rule for comparison: URLLC keeps its full floor, the rest pro rata."""

    def project(self, x, floors, pt=None):
        out, rep = super().project(x, floors, None)
        for i in np.where(rep.infeasible)[0]:
            m = floors[i]; y = np.zeros(3); y[1] = min(m[1], self.cfg.B)
            y[[0, 2]] = m[[0, 2]] * (self.cfg.B - y[1]) / max(m[0] + m[2], 1e-9)
            out[i] = y
        return out, rep


def main():
    cfg = EnvConfig()
    S = load_splits()
    fc = UpperForecaster().fit(S["train"], cfg)
    val = S["val"]
    volatile = val * np.random.default_rng(7).lognormal(0, 0.3, val.shape)
    rows = []
    for repair, V in [("shrink to point forecast", Verifier), ("URLLC first (Phase 2)", OldRepair)]:
        for gamma in [0.0, 0.01, 0.02, 0.05, 0.1]:
            for case, d, surge in [("val", val, None), ("val + surge", val, make_surge(len(val), seed=7)),
                                   ("val + volatility", volatile, None)]:
                v = V(cfg, fc, gamma=gamma)
                r = rollout(PriorityHeuristic(v), d, cfg, surge=surge)
                rows.append({"repair": repair, "gamma": gamma, "case": case, "viol_rate": r["viol"].any(2).mean(),
                             "cvar95": cvar(r["cost"]), "cvar99": cvar(r["cost"], 0.99), "reward": r["reward"].mean()})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "shield_validation.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["repair", "gamma"], columns="case", values=["viol_rate", "cvar95", "reward"]).round(4))
    new = df[df.repair == "shrink to point forecast"].pivot_table(index="gamma", columns="case", values=["viol_rate", "cvar95"])
    ok = new[("viol_rate", "val")] <= new.loc[0.0, ("viol_rate", "val")] + 0.01
    print("chosen gamma:", new[ok][("cvar95", "val + volatility")].idxmin())

    verifier_mode(cfg, S, volatile)


def verifier_mode(cfg, S, volatile):
    fc, ver, det = build_safety(S, cfg)
    val, rows = S["val"], []
    for seed in SEEDS:
        P = {k: Policy.load(RUNS / k / f"seed{seed}" / "model.pt", cfg.B) for k in ["ppo_cvar", "ppo_cvar_cons"]}
        pair = {"nominal": P["ppo_cvar"], "conservative": P["ppo_cvar_cons"]}
        for mode in ["shrink", "defer"]:
            for case, d, surge in [("val", val, None), ("val + surge", val, make_surge(len(val), seed=7)),
                                   ("val + volatility", volatile, None)]:
                agent = SafeSliceAgent(pair, ver, copy.deepcopy(det), RulePlanner(), defer_infeasible=mode == "defer")
                r = rollout(agent, d, cfg, surge=surge)
                rows.append({"seed": seed, "mode": mode, "case": case, "viol_rate": r["viol"].any(2).mean(),
                             "cvar95": cvar(r["cost"]), "cvar99": cvar(r["cost"], 0.99), "reward": r["reward"].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "verifier_mode_validation.csv", index=False)
    m = df.groupby(["mode", "case"])[["viol_rate", "cvar95", "cvar99", "reward"]].mean().unstack("mode")
    print(m.round(4))
    better = all(m.loc[c, ("cvar95", "defer")] < m.loc[c, ("cvar95", "shrink")] for c in ["val + surge", "val + volatility"])
    ok = m.loc["val", ("viol_rate", "defer")] <= m.loc["val", ("viol_rate", "shrink")] + 0.01
    print("adopt defer:", better and ok)


if __name__ == "__main__":
    main()
