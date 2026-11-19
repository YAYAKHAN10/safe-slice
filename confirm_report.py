"""Claims table for the confirmatory run (ANALYSIS_PLAN_v2 §5–6). Reads results only; frozen with confirm.py.

    python confirm.py report [--dry-run]

Per dataset (SAFESLICE_DATASET): main table, the 16-comparison Holm family (Safe-Slice v2 minus method, paired
over seeds), matched-reward comparisons against every swept family (C2: v1 families, C8: + Saute-RL and
PPO-PID), C6, C11, C9 (ranking under the calibrated URLLC model), C1 and C7 (theorem checks), shift severity.
Writes confirm_report.md and claims.csv next to the results; when both datasets are present, prints the
cross-dataset verdicts the plan defines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from confirm import SPLITS, load_data, out_dir
from evaluate import SAFE_SLICE, SAFE_SLICE_V2
from make_report import FAMILIES, PRIMARY, ci, holm, matched, mmd, per_seed, wilcoxon
from safeslice.common import DATASET, ROOT, load_splits

REF = SAFE_SLICE_V2
HOLM_FAMILY = PRIMARY + ["saute (b=0.02)", "ppo_pid (E[c]<=0.005)", "mpc+shield", "heuristic+repair (m=1.0)", SAFE_SLICE]
FAMILIES_V2 = {**FAMILIES,
               "Saute-RL": [f"saute (b={b})" for b in [0.06, 0.02, 0.005]],
               "PPO-PID Lagrangian": [f"ppo_pid (E[c]<={x})" for x in [0.01, 0.005, 0.001]]}
SHIFT = ["confirm_surge", "confirm_spatial"]
ALPHA = 0.05
KEY_METHODS = [REF, SAFE_SLICE, "heuristic (m=1.0)", "heuristic (m=2.0)", "heuristic+repair (m=1.0)", "mpc (q=0.95)",
               "mpc+shield", "ppo_lag (E[c]<=0.005)", "ppo_pid (E[c]<=0.005)", "saute (b=0.02)", "cvar_ppo (k=0.06)",
               "safeslice_like [5]", "oracle (perfect forecast)"]


def load(dry: bool, mode: str):
    p = out_dir(dry, mode) / "episodes.csv"
    if not p.exists():
        return None
    ep = pd.read_csv(p)
    return per_seed(ep, set(ep[ep.seed == -1].method))


def paired(ps, m, sp, key):
    J = ps[(ps.method == REF) & (ps.split == sp)].merge(ps[(ps.method == m) & (ps.split == sp)], on="seed",
                                                        suffixes=("_a", "_b"))
    d = (J[key + "_a"] - J[key + "_b"]).to_numpy()
    return d, wilcoxon(d)


def report(dry: bool):
    ps = load(dry, "mm1")
    if ps is None:
        raise SystemExit(f"no results in {out_dir(dry, 'mm1')}: run `python confirm.py run{' --dry-run' if dry else ''}` first")
    out = out_dir(dry, "mm1").parent
    md = [f"# Confirmatory results — {DATASET}{' (DRY RUN on development splits)' if dry else ''}", ""]
    claims = []

    # ---------------- main table
    md += ["## Main table (mean ± 95% t-interval over seeds)", "",
           "| Method | Split | violation | CVaR95 | reward |", "|---|---|---|---|---|"]
    for m in [m for m in KEY_METHODS if m in set(ps.method)]:
        for sp in SPLITS:
            s = ps[(ps.method == m) & (ps.split == sp)]
            name = f"**{m}**" if m == REF else m
            md.append(f"| {name} | {sp} | {ci(s.viol_rate)} | {ci(s.cvar95_cost)} | {ci(s.reward)} |")
    md.append("")

    # ---------------- Holm family: Safe-Slice v2 minus method
    fam = [m for m in HOLM_FAMILY if m in set(ps.method)]
    rows = []
    for m in fam:
        for sp in SPLITS:
            row = {"method": m, "split": sp}
            for k in ["viol_rate", "cvar95_cost", "reward"]:
                d, (p, r) = paired(ps, m, sp, k)
                row.update({k: d.mean() if len(d) else np.nan, k + "_p": p, k + "_r": r, "n": len(d)})
            rows.append(row)
    T = pd.DataFrame(rows)
    for k in ["viol_rate", "cvar95_cost"]:
        T[k + "_ph"] = T.groupby("split")[k + "_p"].transform(lambda p: holm(p.tolist()))
    T.to_csv(out / "tests.csv", index=False)
    md += [f"## Paired tests: {REF} minus method (Holm over {len(fam)} comparisons per split and metric)", "",
           "| Method | Split | Δ viol. | p (Holm) | Δ CVaR95 | p (Holm) | Δ reward | n |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.method} | {r.split} | {r.viol_rate:+.4f} | {r.viol_rate_ph:.3g} | {r.cvar95_cost:+.4f} | "
           f"{r.cvar95_cost_ph:.3g} | {r.reward:+.4f} | {r.n} |" for r in T.itertuples()]
    md.append("")

    def sig_lower(m, sp, key="cvar95_cost"):
        r = T[(T.method == m) & (T.split == sp)]
        return bool(len(r) and r[key].iloc[0] < 0 and r[key + "_ph"].iloc[0] < ALPHA)

    # ---------------- C6: repair vs defer
    if SAFE_SLICE in fam:
        cells = {sp: sig_lower(SAFE_SLICE, sp) for sp in SHIFT}
        claims.append({"claim": "C6", "dataset": DATASET, "cells": str(cells), "supported_here": all(cells.values())})

    # ---------------- C11: RL allocator beyond the safety layer (surge)
    for m in ["mpc+shield", "heuristic+repair (m=1.0)"]:
        if m in fam:
            claims.append({"claim": f"C11 vs {m}", "dataset": DATASET, "cells": str({"confirm_surge": sig_lower(m, "confirm_surge")}),
                           "supported_here": sig_lower(m, "confirm_surge")})

    # ---------------- C2 / C8: matched reward against each family
    md += ["## Matched reward: Safe-Slice v2 CVaR95 minus family CVaR95 interpolated at v2's reward", "",
           "| Family | Split | Δ CVaR95 | p | p (Holm) | seeds in range |", "|---|---|---|---|---|---|"]
    mrows = []
    for sp in SHIFT:
        ss = ps[(ps.method == REF) & (ps.split == sp)].set_index("seed")
        for fname, members in FAMILIES_V2.items():
            if not any(m in set(ps.method) for m in members):
                continue
            d = []
            for seed, r in ss.iterrows():
                v = matched(ps, members, sp, seed, r.reward, "cvar95_cost")
                if not np.isnan(v):
                    d.append(r.cvar95_cost - v)
            d = np.array(d)
            p = wilcoxon(d)[0] if len(d) else 1.0
            mrows.append({"family": fname, "split": sp, "diff": d.mean() if len(d) else np.nan, "p": p, "n": len(d)})
    M = pd.DataFrame(mrows)
    if len(M):
        M["p_holm"] = M.groupby("split")["p"].transform(lambda p: holm(p.tolist()))
        M["lower"] = (M["diff"] < 0) & (M.p_holm < ALPHA)
        M.to_csv(out / "matched.csv", index=False)
        md += [f"| {r.family} | {r.split} | {r.diff:+.4f} | {r.p:.3g} | {r.p_holm:.3g} | {r.n} |" for r in M.itertuples()]
        for fname in M.family.unique():
            cells = dict(zip(M[M.family == fname].split, M[M.family == fname].lower.astype(bool)))
            tag = "C2+C8" if fname in FAMILIES else "C8"
            claims.append({"claim": f"{tag} vs {fname}", "dataset": DATASET, "cells": str(cells),
                           "supported_here": sum(cells.values()) > len(cells) / 2})
    md.append("")

    # ---------------- C9: ranking under the calibrated URLLC model
    pm = load(dry, "mismatch")
    if pm is not None:
        md += ["## C9: CVaR95 ranking, M/M/1 vs calibrated URLLC model (model mismatch)", "",
               "| Split | Spearman ρ | methods |", "|---|---|---|"]
        rhos = {}
        for sp in SPLITS:
            a = ps[(ps.split == sp) & (ps.method != "oracle (perfect forecast)")].groupby("method").cvar95_cost.mean()
            b = pm[(pm.split == sp) & (pm.method != "oracle (perfect forecast)")].groupby("method").cvar95_cost.mean()
            j = pd.concat([a, b], axis=1, join="inner")
            rhos[sp] = float(stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic)
            md.append(f"| {sp} | {rhos[sp]:.3f} | {len(j)} |")
        md.append("")
        claims.append({"claim": "C9", "dataset": DATASET, "cells": str({k: round(v, 3) for k, v in rhos.items()}),
                       "supported_here": all(v >= 0.5 for v in rhos.values())})

    # ---------------- C1 / C7: theorem checks
    t1 = out_dir(dry, "mm1") / "theorem1.csv"
    if t1.exists():
        th = pd.read_csv(t1)
        g = th[~th.clip_active]
        md += ["## C1: Theorem 1 per episode and slice", "",
               f"{len(th)} (episode, slice) cases, {int(th.clip_active.sum())} with the ACI upper clip active (not covered). "
               f"Bound holds on {g.holds.mean():.4f} of the rest; mean violation {g.viol_rate.mean():.3f} vs mean bound "
               f"{g.bound.mean():.3f}; mean ρ {g.rho.mean():.3f}.", ""]
        claims.append({"claim": "C1", "dataset": DATASET, "cells": f"holds {int(g.holds.sum())}/{len(g)}",
                       "supported_here": bool(g.holds.all())})
    t2 = out_dir(dry, "mm1") / "theorem2.csv"
    if t2.exists():
        th2 = pd.read_csv(t2)
        md += ["## C7: Theorem 2 (greedy = exhaustive grid optimum)", "",
               f"{len(th2)} infeasible steps; max |greedy − grid optimum| = {th2.gap_to_grid.abs().max():.2e}; "
               f"greedy − 10× finer grid: max {th2.gap_to_fine.max():.2e}.", ""]
        claims.append({"claim": "C7 (Theorem 2)", "dataset": DATASET, "cells": f"max gap {th2.gap_to_grid.abs().max():.1e}",
                       "supported_here": bool(th2.gap_to_grid.abs().max() <= 1e-6)})

    # ---------------- shift severity
    S = load_splits()
    data = load_data(dry)
    md += ["## Shift severity (squared MMD to training demand)", "", "| Split | MMD² |", "|---|---|"]
    for sp, (d, _) in data.items():
        md.append(f"| {sp} | {mmd(S['train'], d):.4f} |")
    md.append("")

    C = pd.DataFrame(claims)
    C.to_csv(out / "claims.csv", index=False)
    md += ["## Claims (this dataset)", "", "| Claim | Cells | Supported here |", "|---|---|---|"]
    md += [f"| {r.claim} | {r.cells} | {'yes' if r.supported_here else 'no'} |" for r in C.itertuples()]
    (out / "confirm_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-len(C) - 4:]))
    print("wrote", out / "confirm_report.md")
    combined(dry)


def combined(dry: bool):
    """Cross-dataset verdicts as defined in ANALYSIS_PLAN_v2 §5 (needs both datasets' claims.csv)."""
    base = ROOT / "results"
    sub = "confirm_dryrun" if dry else "confirm"
    paths = {"milan": base / sub / "claims.csv", "trentino": base / "trentino" / sub / "claims.csv"}
    if not all(p.exists() for p in paths.values()):
        return
    C = pd.concat([pd.read_csv(p) for p in paths.values()])
    print("\nCross-dataset verdicts:")
    for claim, g in C.groupby("claim"):
        if claim.startswith(("C2", "C8")):           # majority of (dataset x split) cells
            cells = [v for c in g.cells for v in eval(c).values()]
            ok = sum(cells) > len(cells) / 2
        else:                                         # C1, C6, C7, C9, C11: must hold on every dataset
            ok = bool(g.supported_here.all())
        print(f"  {claim:40s} {'SUPPORTED' if ok else 'not supported'}")


# --------------------------------------------------------------------------- amendment v2.8 (EXPLORATORY)
FAMILIES_EXT = {
    "priority heuristic": FAMILIES_V2["priority heuristic"] + [f"heuristic (m={m})" for m in [2.5, 3.0, 4.0]],
    "chance-constrained MPC": FAMILIES_V2["chance-constrained MPC"] + [f"mpc (q=0.99, x{k})" for k in [1.1, 1.25, 1.5]],
    "PPO-Lagrangian (avg-cost)": FAMILIES_V2["PPO-Lagrangian (avg-cost)"] + ["ppo_lag (E[c]<=0.0005)", "ppo_lag (E[c]<=0.0002)"],
    "CVaR-PPO, no verifier": FAMILIES_V2["CVaR-PPO, no verifier"] + ["cvar_ppo (k=0.02)", "cvar_ppo (k=0.01)"],
    "Saute-RL": FAMILIES_V2["Saute-RL"] + ["saute (b=0.002)", "saute (b=0.001)"],
    "PPO-PID Lagrangian": FAMILIES_V2["PPO-PID Lagrangian"] + ["ppo_pid (E[c]<=0.0005)", "ppo_pid (E[c]<=0.0002)"],
}


def exploratory(dry: bool):
    """Matched-reward test of C2/C8 on the extended families (exploratory; registered verdicts unchanged)."""
    main_p, ext_p = out_dir(dry, "mm1") / "episodes.csv", out_dir(dry, "mm1_ext") / "episodes.csv"
    ep = pd.concat([pd.read_csv(main_p, low_memory=False), pd.read_csv(ext_p, low_memory=False)])
    ps = per_seed(ep, set(ep[ep.seed == -1].method))
    out = out_dir(dry, "mm1").parent
    rows = []
    for sp in SHIFT:
        ss = ps[(ps.method == REF) & (ps.split == sp)].set_index("seed")
        for fname, members in FAMILIES_EXT.items():
            f = ps[(ps.split == sp) & ps.method.isin(members)]
            d = []
            for seed, r in ss.iterrows():
                v = matched(ps, members, sp, seed, r.reward, "cvar95_cost")
                if not np.isnan(v):
                    d.append(r.cvar95_cost - v)
            d = np.array(d)
            rows.append({"dataset": DATASET, "family": fname, "split": sp, "diff": d.mean() if len(d) else np.nan,
                         "p": wilcoxon(d)[0] if len(d) else 1.0, "n": len(d), "v2_reward": ss.reward.mean(),
                         "family_min_reward": f.groupby("method").reward.mean().min()})
    M = pd.DataFrame(rows)
    M["p_holm"] = M.groupby("split")["p"].transform(lambda p: holm(p.tolist()))
    M["lower"] = (M["diff"] < 0) & (M.p_holm < ALPHA)
    M.to_csv(out / "exploratory_matched.csv", index=False)
    md = [f"# EXPLORATORY (amendment v2.8) — matched reward on extended sweeps, {DATASET}", "",
          "Registered C2/C8 verdicts are unchanged. Δ = Safe-Slice v2 CVaR95 minus family CVaR95 at v2's reward.", "",
          "| Family | Split | Δ CVaR95 | p (Holm) | seeds in range | v2 reward | family min reward |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.family} | {r.split} | {r.diff:+.4f} | {r.p_holm:.3g} | {r.n} | {r.v2_reward:.3f} | {r.family_min_reward:.3f} |"
           for r in M.itertuples()]
    (out / "exploratory_matched.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    base = ROOT / "results"
    sub = "confirm_dryrun" if dry else "confirm"
    paths = [base / sub / "exploratory_matched.csv", base / "trentino" / sub / "exploratory_matched.csv"]
    if all(p.exists() for p in paths):
        A = pd.concat([pd.read_csv(p) for p in paths])
        print("\nExploratory cross-dataset (majority of 4 cells):")
        for fam, g in A.groupby("family"):
            print(f"  {fam:30s} {int(g.lower.sum())}/4 cells -> {'lower CVaR at matched reward' if g.lower.sum() > 2 else 'not shown'}"
                  f" (seeds in range: {g.n.tolist()})")
