"""Build result tables (results/summary.md, results/summary.csv) and figures (results/figures/*.png)
from results/episodes.csv, results/pooled.csv, results/llm_episodes.csv and runs/*/train_log.jsonl.

Statistics: the unit of replication is the training seed. Episode metrics are averaged within each
(method, seed, split); tables give mean and 95% t-interval over seeds; Safe-Slice is compared with
every other method by a paired Wilcoxon signed-rank test over seeds, Holm-corrected per metric,
with the rank-biserial effect size. Constrained families are also compared at Safe-Slice's reward
(per-seed linear interpolation along each family's limit sweep).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from evaluate import HEURISTIC_MARGINS, MPC_TARGETS, SAFE_SLICE, TEST_SPLITS as SPLITS
from safeslice.common import RESULTS, RUNS, SEEDS, env_config, load_splits
from safeslice.env import SLICES

FIG = RESULTS / "figures"
SPLIT_LABEL = {"id_test": "In-distribution", "temporal_shift": "Temporal shift (holidays)",
               "spatial_shift": "Spatial shift (unseen busy sites)", "surge": "Abrupt surge"}
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY, INK, INK2 = "#a3a29c", "#0b0b0b", "#52514e"
METRICS = [("viol_rate", "SLA violation rate"), ("cvar95_cost", "CVaR95 of SLA shortfall"),
           ("max_cost", "Worst-step shortfall"), ("reward", "Reward"), ("best_effort", "Best-effort share"),
           ("repair_rate", "Repair rate"), ("dec_ms_p95", "Decision p95 (ms)")]
# families swept along their limit, used for matched-reward comparisons and Pareto plots
FAMILIES = {"priority heuristic": [f"heuristic (m={m})" for m in HEURISTIC_MARGINS],
            "chance-constrained MPC": [f"mpc (q={q})" for q in MPC_TARGETS],
            "PPO-Lagrangian (avg-cost)": [f"ppo_lag (E[c]<={x})" for x in [0.02, 0.01, 0.005, 0.001]],
            "CVaR-PPO, no verifier": [f"cvar_ppo (k={x})" for x in [0.2, 0.15, 0.12, 0.06, 0.035]]}
# planned comparisons (Phase 2 baselines at their operating points + ablations); sweep points are for Pareto plots
PRIMARY = ["heuristic (m=1.0)", "heuristic (m=2.0)", "mpc (q=0.95)", "ppo_lag (E[c]<=0.005)", "cvar_ppo (k=0.06)", "safeslice_like [5]",
           "abl: no verifier", "abl: fixed shield (no ACI)", "abl: shrink instead of defer", "abl: no detector/planner",
           "abl: avg-cost allocator"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "figure.dpi": 150,
                     "legend.frameon": False})


def per_seed(ep: pd.DataFrame, methods_static: set) -> pd.DataFrame:
    """(method, seed, split) means; static methods (seed -1) are repeated for every seed so they pair."""
    ps = ep.groupby(["method", "seed", "split"]).mean(numeric_only=True).reset_index()
    st = ps[ps.method.isin(methods_static)]
    return pd.concat([ps[~ps.method.isin(methods_static)]] + [st.assign(seed=s) for s in SEEDS])


def ci(x: np.ndarray) -> str:
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return f"{x.mean():.3f}"
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():.3f} ± {h:.3f}"


def wilcoxon(d: np.ndarray) -> tuple[float, float]:
    """Two-sided p and rank-biserial effect size r in [-1, 1] (negative: Safe-Slice lower)."""
    d = d[d != 0]
    if len(d) == 0:
        return 1.0, 0.0
    rk = stats.rankdata(np.abs(d))
    return float(stats.wilcoxon(d).pvalue), float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum())


def holm(p: list[float]) -> np.ndarray:
    p = np.asarray(p); order = np.argsort(p); out = np.empty_like(p); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def matched(ps: pd.DataFrame, family: list[str], split: str, seed: int, target: float, key: str) -> float:
    """Metric of a family interpolated at reward `target` along its sweep (NaN if outside its range)."""
    f = ps[(ps.split == split) & (ps.seed == seed) & ps.method.isin(family)].sort_values("reward")
    if len(f) < 2 or not f.reward.min() <= target <= f.reward.max():
        return np.nan
    return float(np.interp(target, f.reward, f[key]))


def mmd(a: np.ndarray, b: np.ndarray, n: int = 1500, seed: int = 0) -> float:
    """Squared MMD (RBF kernel, median-heuristic bandwidth) between per-step demand vectors."""
    rng = np.random.default_rng(seed)
    x = np.log1p(a.reshape(-1, 3)[rng.choice(a.shape[0] * a.shape[1], n)])
    y = np.log1p(b.reshape(-1, 3)[rng.choice(b.shape[0] * b.shape[1], n)])
    z = np.vstack([x, y]); d2 = ((z[:, None] - z[None]) ** 2).sum(-1)
    k = np.exp(-d2 / np.median(d2[d2 > 0]))
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(RESULTS / "episodes.csv")
    ep["detected"] = ep.get("detected", pd.Series(dtype=float)).map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    pooled = pd.read_csv(RESULTS / "pooled.csv")
    order = list(dict.fromkeys(ep["method"]))
    static = set(ep[ep.seed == -1].method)
    ps = per_seed(ep, static)
    md = ["# Safe-Slice - evaluation results", "",
          f"Learned methods: mean ± 95% t-interval over {len(SEEDS)} training seeds (static methods have none). "
          "Episode = one site-day (138 control steps of 10 min). Lower is better for violation, CVaR and worst step; "
          "higher is better for reward and best-effort share.", ""]

    # ---------------- main tables per split
    rows = []
    for sp in SPLITS:
        md += [f"## {SPLIT_LABEL[sp]} (`{sp}`)", "", "| Method | " + " | ".join(m[1] for m in METRICS) +
               " | pooled CVaR99 |", "|---|" + "---|" * (len(METRICS) + 1)]
        for m in order:
            s = ps[(ps.method == m) & (ps.split == sp)]
            pl = pooled[(pooled.method == m) & (pooled.split == sp)]
            name = f"**{m}**" if m == SAFE_SLICE else m
            md.append(f"| {name} | " + " | ".join(ci(s[k]) for k, _ in METRICS) + f" | {ci(pl['pooled_cvar99'])} |")
            rows.append({"method": m, "split": sp, **{k: s[k].mean() for k, _ in METRICS},
                         **{k + "_std": s[k].std(ddof=1) if len(s) > 1 else 0.0 for k, _ in METRICS},
                         "pooled_cvar99": pl["pooled_cvar99"].mean()})
        md.append("")
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "summary.csv", index=False)

    # ---------------- significance: Safe-Slice vs every method, paired over seeds
    md += ["## Paired tests: Safe-Slice minus method (seed-level, n = %d)" % len(SEEDS), "",
           f"Wilcoxon signed-rank over seeds, Holm-corrected within each split and metric over the {len(PRIMARY)} "
           "planned comparisons; r = rank-biserial effect size (−1: Safe-Slice lower on every seed).", "",
           "| Method | Split | Δ violation | p (Holm) | r | Δ CVaR95 | p (Holm) | r | Δ reward |", "|---|---|---|---|---|---|---|---|---|"]
    tests = []
    for m in [m for m in PRIMARY if m in order]:
        for sp in SPLITS:
            J = ps[(ps.method == SAFE_SLICE) & (ps.split == sp)].merge(
                ps[(ps.method == m) & (ps.split == sp)], on="seed", suffixes=("_a", "_b"))
            row = {"method": m, "split": sp}
            for k in ["viol_rate", "cvar95_cost", "reward"]:
                d = (J[k + "_a"] - J[k + "_b"]).to_numpy()
                row[k], (row[k + "_p"], row[k + "_r"]) = d.mean(), wilcoxon(d)
            tests.append(row)
    T = pd.DataFrame(tests)
    for k in ["viol_rate", "cvar95_cost"]:
        T[k + "_ph"] = T.groupby("split")[k + "_p"].transform(lambda p: holm(p.tolist()))
    T.to_csv(RESULTS / "tests.csv", index=False)
    for _, r in T.iterrows():
        md.append(f"| {r.method} | {r.split} | {r.viol_rate:+.4f} | {r.viol_rate_ph:.3g} | {r.viol_rate_r:+.2f} | "
                  f"{r.cvar95_cost:+.4f} | {r.cvar95_cost_ph:.3g} | {r.cvar95_cost_r:+.2f} | {r.reward:+.4f} |")
    md.append("")

    # ---------------- matched-reward comparison
    md += ["## Matched-reward comparison", "",
           "Each family's violation rate and CVaR95 interpolated at Safe-Slice's own reward (per seed). "
           "'–' = Safe-Slice's reward is outside the family's swept range.", "",
           "| Split | Safe-Slice reward | Safe-Slice viol. / CVaR95 | " +
           " | ".join(f"{f} viol. / CVaR95" for f in FAMILIES) + " |", "|---|---|---|" + "---|" * len(FAMILIES)]
    for sp in SPLITS:
        ss = ps[(ps.method == SAFE_SLICE) & (ps.split == sp)].set_index("seed")
        cells = []
        for fam in FAMILIES.values():
            v = [matched(ps, fam, sp, s, ss.loc[s, "reward"], "viol_rate") for s in ss.index]
            c = [matched(ps, fam, sp, s, ss.loc[s, "reward"], "cvar95_cost") for s in ss.index]
            ok = ~np.isnan(v)
            cells.append(f"{np.mean(np.array(v)[ok]):.3f} / {np.mean(np.array(c)[ok]):.3f} ({ok.sum()} seeds)"
                         if ok.any() else "–")
        md.append(f"| {sp} | {ss.reward.mean():.3f} | {ss.viol_rate.mean():.3f} / {ss.cvar95_cost.mean():.3f} | "
                  + " | ".join(cells) + " |")
    md.append("")

    # ---------------- shift severity and degradation
    S = load_splits()
    sev = {sp: mmd(S["id_test"], S[sp]) for sp in ["temporal_shift", "spatial_shift"]}
    md += ["## Shift severity and degradation", "",
           "Severity = squared MMD between per-step demand of the shifted split and the in-distribution test split. "
           "Degradation = shifted minus in-distribution violation rate (seed means).", "",
           "| Method | " + " | ".join(f"{SPLIT_LABEL[s]}" + (f" (MMD² {sev[s]:.3f})" if s in sev else "")
                                  for s in SPLITS[1:]) + " |", "|---|---|---|---|"]
    for m in order:
        base = summ[(summ.method == m) & (summ.split == "id_test")]["viol_rate"].item()
        md.append(f"| {m} | " + " | ".join(
            f"{summ[(summ.method == m) & (summ.split == s)]['viol_rate'].item() - base:+.3f}" for s in SPLITS[1:]) + " |")
    md.append("")

    # ---------------- surge window
    su = ep[ep.split == "surge"]
    md += ["## Abrupt surge: behaviour inside the surge window", "",
           "| Method | violation rate in surge (surged slice) | recovery time (min) | CVaR95 in surge | surges detected | "
           "detection delay (min) |", "|---|---|---|---|---|---|"]
    for m in order:
        s = su[su.method == m].groupby("seed").mean(numeric_only=True)
        has = s["detected"].notna().any()
        md.append(f"| {m} | {ci(s['surge_viol_rate'])} | {ci(s['recovery_min'])} | {ci(s['surge_cvar95'])} | "
                  f"{ci(s['detected']) if has else '–'} | {ci(s['detect_delay_min']) if has else '–'} |")
    md.append("")
    idt = ep[(ep.split == "id_test") & ep.alarm_t.notna()]
    if len(idt):
        fa = idt.groupby("method").apply(lambda g: (g.alarm_t >= 0).mean(), include_groups=False)
        md += ["Shift-detector false-alarm rate on in-distribution test episodes (fraction of episodes with any "
               "alarm): " + ", ".join(f"{k}: {v:.2f}" for k, v in fa.items()), ""]

    md += llm_section() + intent_section() + ns3_section()
    (RESULTS / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", RESULTS / "summary.md")

    fig_training()
    fig_main(summ, order)
    fig_pareto(ps)
    fig_surge_example()
    if (RESULTS / "llm_episodes.csv").exists():
        fig_llm(pd.read_csv(RESULTS / "llm_episodes.csv"))
    if (RESULTS / "sensitivity.csv").exists():
        fig_sensitivity(pd.read_csv(RESULTS / "sensitivity.csv"))
    print("figures in", FIG)


def ns3_section() -> list[str]:
    path = RESULTS / "ns3_steps.csv"
    if not path.exists():
        return []
    d = pd.read_csv(path)
    md = ["## Packet-level check in ns-3 + 5G-LENA", "",
          f"{d.groupby('split').size().iloc[0] // d.method.nunique()} sampled steps per split (id_test: uniform; "
          "surge: inside the surge window), the same steps for every method, seed 0. Violation = any slice. "
          "p: exact McNemar test of Safe-Slice vs the method on the paired steps (ns-3 verdicts).", "",
          "| Split | Method | violation (env) | violation (ns-3) | per slice ns-3 eMBB / URLLC / mMTC | p |",
          "|---|---|---|---|---|---|"]
    for sp, g in d.groupby("split"):
        a = g[g.method == SAFE_SLICE].set_index(["episode", "t"]).ns3_viol
        for m, h in g.groupby("method", sort=False):
            b = h.set_index(["episode", "t"]).ns3_viol.reindex(a.index)
            n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
            p = "–" if m == SAFE_SLICE else f"{stats.binomtest(n01, n01 + n10).pvalue:.3g}" if n01 + n10 else "1"
            md.append(f"| {sp} | {m} | {h.env_viol.mean():.3f} | {h.ns3_viol.mean():.3f} | "
                      f"{h.ns3_viol0.mean():.3f} / {h.ns3_viol1.mean():.3f} / {h.ns3_viol2.mean():.3f} | {p} |")
        r = g.groupby("method")[["env_viol", "ns3_viol"]].mean()
        md.append(f"| {sp} | Spearman ρ (method ranking env vs ns-3) | {stats.spearmanr(r.env_viol, r.ns3_viol)[0]:.2f} | | | |")
    agree = [(d[f"env_viol{k}"] == d[f"ns3_viol{k}"]).mean() for k in range(3)]
    md += ["", "Step-level agreement of the SLA verdict (env vs ns-3): any slice "
           f"{(d.env_viol == d.ns3_viol).mean():.3f}; eMBB {agree[0]:.3f}, URLLC {agree[1]:.3f}, mMTC {agree[2]:.3f}.", ""]
    return md


def intent_section() -> list[str]:
    pa, ie = RESULTS / "intent_parse.csv", RESULTS / "intent_episodes.csv"
    if not (pa.exists() and ie.exists()):
        return []
    p, e = pd.read_csv(pa), pd.read_csv(ie)
    md = ["## Operator intents", "",
          "Parsing: fraction of intents parsed exactly (slice, window and load all correct; for unsafe/invalid "
          "requests: rejected). Unsafe intents can never lower the floors (validate + max), so a wrong parse costs "
          "efficiency or protection of the intended slice, never the verifier's guarantee.", "",
          "| Parser | templated (n) | free-form (n) | unsafe/invalid rejected (n) | slice / window / load (all valid intents) | "
          "median latency (s) |", "|---|---|---|---|---|---|"]
    for name, g in p.groupby("parser", sort=False):
        k = g.groupby("kind")["exact"].agg(["mean", "size"])
        v = g[g.kind != "unsafe/invalid"]
        cell = lambda kind: f"{k.loc[kind, 'mean']:.3f} ({k.loc[kind, 'size']})"
        md.append(f"| {name} | {cell('templated')} | {cell('free-form')} | {cell('unsafe/invalid')} | "
                  f"{v.slice.mean():.3f} / {v.window.mean():.3f} / {v.load.mean():.3f} | {g.latency_s.median():.2f} |")
    cols = [("surge_viol_rate", "surged-slice violation in window"), ("viol_rate", "violation (any slice)"),
            ("cvar95_cost", "CVaR95"), ("reward", "reward")]
    ps = e.groupby(["method", "seed"]).mean(numeric_only=True).reset_index()
    base = ps[ps.method == "no intent"].set_index("seed")
    md += ["", f"Closed loop: Safe-Slice on the {e.episode.nunique()} surge episodes with a templated intent "
           f"({e.seed.nunique()} seeds; Δ = method minus no intent, Wilcoxon over seeds).", "",
           "| Intents | " + " | ".join(c[1] for c in cols) + " | Δ surged-slice violation (p) | Δ any-slice violation (p) |",
           "|---|" + "---|" * (len(cols) + 2)]
    for m in dict.fromkeys(e.method):
        s = ps[ps.method == m].set_index("seed")
        dd = [(s[k] - base[k]).to_numpy() for k in ["surge_viol_rate", "viol_rate"]]
        tail = " | ".join(f"{d.mean():+.4f} ({wilcoxon(d)[0]:.3g})" if m != "no intent" else "–" for d in dd)
        md.append(f"| {m} | " + " | ".join(ci(s[k]) for k, _ in cols) + f" | {tail} |")
    br = e[e.method.isin(["no intent", "oracle + priority"])].groupby(["surge_slice", "method"])[
        ["surge_viol_rate", "viol_rate", "cvar95_cost"]].mean().round(3)
    md += ["", "By surged slice (seed means): " + "; ".join(
        f"{sl} {m}: {r.surge_viol_rate:.3f} / {r.viol_rate:.3f} / {r.cvar95_cost:.3f}" for (sl, m), r in br.iterrows())
        + " (surged-slice violation / any-slice violation / CVaR95).", ""]
    return md


def llm_section() -> list[str]:
    path = RESULTS / "llm_episodes.csv"
    if not path.exists():
        return []
    allb = pd.read_csv(path)
    le = allb[allb.batch == allb.batch.max()]   # main LLM table: the largest batch (all methods paired)
    model = le["llm_model"].dropna().iloc[0] if "llm_model" in le else "?"
    md = [f"## LLM-in-the-loop evaluation (real API calls, `{model}`)", "",
          f"Episodes per split: {le.groupby('split').episode.nunique().to_dict()}; seeds: "
          f"{sorted(le.seed.unique().tolist())}. Methods are run on the same fixed episode subset (column n = episodes); "
          "decision time counts the API latency, not the free-tier pacing waits. Raw responses: "
          "results/llm_cache.jsonl; every decision: results/llm_episodes_decisions.jsonl.", ""]
    for sp in SPLITS:
        md += [f"**{SPLIT_LABEL[sp]}**", "", "| Method | n | violation rate | CVaR95 | worst step | reward | "
               "LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        x = le[le.split == sp]
        g = x.groupby("method", sort=False).mean(numeric_only=True).join(x.groupby("method").size().rename("n"))
        for m, r in g.iterrows():
            md.append(f"| {m} | {r.n} | {r.viol_rate:.3f} | {r.cvar95_cost:.3f} | {r.max_cost:.3f} | {r.reward:.3f} | "
                      f"{r.llm_calls:.1f} | {r.dec_ms_p50:.2f} | {r.dec_ms_p95:.1f} | {r.dec_ms_max:.0f} |")
        md.append("")
    a, b = le[le.method == "Safe-Slice (LLM planner)"], le[le.method == SAFE_SLICE]
    J = a.merge(b, on=["split", "episode"], suffixes=("_llm", "_rule"))
    if len(J):
        md += [f"Paired over the same {len(J)} episodes, LLM planner minus rule planner: " + ", ".join(
            f"{lab} {(J[k + '_llm'] - J[k + '_rule']).mean():+.4f} (Wilcoxon p = "
            f"{wilcoxon((J[k + '_llm'] - J[k + '_rule']).to_numpy())[0]:.3g})"
            for k, lab in [("viol_rate", "violation"), ("cvar95_cost", "CVaR95"), ("reward", "reward")]) + ".", ""]
    o = allb[allb.method == "LLM-only [1],[2] (no verifier)"]
    if len(o):  # LLM-only vs the other methods run in the same batch (same episodes and noise)
        J = o[["split", "episode", "batch"]].merge(allb, on=["split", "episode", "batch"]).groupby("method").mean(numeric_only=True)
        md += [f"Same {len(o)} episode(s) as LLM-only: " + "; ".join(
            f"{m} viol {J.loc[m, 'viol_rate']:.3f} / CVaR95 {J.loc[m, 'cvar95_cost']:.3f} / reward {J.loc[m, 'reward']:.3f}"
            for m in ["LLM-only [1],[2] (no verifier)", SAFE_SLICE, "heuristic (m=2.0)", "heuristic (m=1.0)",
                      "ppo", "oracle (perfect forecast)"] if m in J.index) + ".", ""]
    dec, cache = RESULTS / "llm_episodes_decisions.jsonl", RESULTS / "llm_cache.jsonl"
    if dec.exists():
        recs = [json.loads(l) for l in dec.read_text(encoding="utf-8").splitlines() if l.strip()]
        lat = np.array([r["llm_latency"] for r in recs if r.get("llm_latency", 0) > 0])
        if cache.exists():
            cr = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
            md += [f"Invalid LLM outputs (JSON failed twice; previous decision kept): "
                   f"{sum('_error' in r['out'] for r in cr)} of {len(cr)} calls. "
                   f"Tokens: {sum(r.get('tokens', 0) for r in cr):,}.", ""]
        if len(lat):
            md += [f"LLM call latency over {len(lat)} calls: median {np.median(lat):.2f} s, p95 "
                   f"{np.quantile(lat, 0.95):.2f} s, max {lat.max():.2f} s (control step = 600 s).", ""]
    return md


def fig_training():
    from safeslice.common import ALGOS
    algos = ["ppo", "ppo_lag", "ppo_cvar_0.15", "ppo_cvar", "ppo_cvar_cons", "safeslice_ppo"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for j, key in enumerate(algos):
        logs = [pd.read_json(p, lines=True) for s in SEEDS if (p := RUNS / key / f"seed{s}" / "train_log.jsonl").exists()]
        if not logs:
            continue
        a = ALGOS[key]
        lab = key + (f" ({a.constraint} ≤ {a.limit})" if a.constraint != "none" else "")
        df = pd.concat(logs).groupby("update")
        for ax, k, t in zip(axes, ["reward", "cvar95", "viol_rate"],
                            ["Reward per step", "CVaR95 of step SLA shortfall", "SLA violation rate"]):
            m = df[k].mean().rolling(10, min_periods=1).mean()
            sd = df[k].std().rolling(10, min_periods=1).mean()
            x = df["steps"].mean() / 1e6
            ax.plot(x, m, color=C[j], lw=1.6, label=lab)
            ax.fill_between(x, m - sd, m + sd, color=C[j], alpha=0.10, lw=0)
            ax.set_title(t, color=INK, fontsize=9, loc="left")
            ax.set_xlabel("environment steps (millions)")
    axes[0].legend(fontsize=6.5, loc="lower right")
    fig.suptitle(f"Training curves (mean ± std over {len(SEEDS)} seeds, stochastic policy)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png"); plt.close(fig)


def fig_main(summ, order):
    for metric, title in [("viol_rate", "SLA violation rate (lower is better)"),
                          ("cvar95_cost", "CVaR95 of per-step SLA shortfall (lower is better)"),
                          ("reward", "Reward (higher is better)")]:
        fig, axes = plt.subplots(1, 4, figsize=(12, 5.4), sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, sp in zip(axes, SPLITS):
            s = summ[summ.split == sp].set_index("method").loc[order]
            col = [C[0] if m == SAFE_SLICE else (C[3] if m.startswith("abl") else GREY) for m in order]
            ax.barh(y, s[metric], xerr=s[metric + "_std"], color=col, height=0.62, edgecolor="white", lw=2,
                    error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 0})
            ax.set_title(SPLIT_LABEL[sp], fontsize=8.5, color=INK, loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, order, fontsize=7)
        fig.suptitle(title, x=0.01, ha="left", color=INK)
        fig.tight_layout()
        fig.savefig(FIG / f"main_{metric}.png"); plt.close(fig)


def fig_pareto(ps):
    """Violation rate and CVaR95 against reward: families as sweeps, Safe-Slice and ablations as points."""
    g = ps.groupby(["method", "split"]).mean(numeric_only=True).reset_index()
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    for col, sp in enumerate(SPLITS):
        s = g[g.split == sp].set_index("method")
        for row, k in enumerate(["viol_rate", "cvar95_cost"]):
            ax = axes[row, col]
            for j, (fam, ms) in enumerate(FAMILIES.items()):
                f = s.loc[[m for m in ms if m in s.index]].sort_values("reward")
                ax.plot(f.reward, f[k], "-o", color=[GREY, C[5], C[2], C[1]][j], ms=4, lw=1.4, label=fam)
            for m, mk, c in [(SAFE_SLICE, "o", C[0]), ("abl: no verifier", "s", C[3]),
                             ("abl: shrink instead of defer", "D", C[6]), ("oracle (perfect forecast)", "*", INK)]:
                if m in s.index:
                    ax.plot(s.loc[m, "reward"], s.loc[m, k], mk, color=c, ms=10 if mk != "*" else 12, mec="white",
                            label=m)
            ax.set_title(f"{SPLIT_LABEL[sp]}", fontsize=8.5, color=INK, loc="left")
            if row == 1:
                ax.set_xlabel("reward (higher = less over-reservation)")
        axes[0, 0].set_ylabel("SLA violation rate"); axes[1, 0].set_ylabel("CVaR95 of SLA shortfall")
    axes[0, 0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle(f"Efficiency vs risk (seed means, {len(SEEDS)} seeds): lower-right is better", x=0.01, ha="left",
                 color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "pareto.png"); plt.close(fig)


def fig_surge_example():
    """Replay one surge episode step by step for three controllers and plot the surged slice."""
    from evaluate import methods_for_seed, split_data, static_methods
    from safeslice.common import build_safety
    from safeslice.env import SliceEnv
    splits = load_splits()
    cfg = env_config(splits)
    fc, ver, det = build_safety(splits, cfg)
    d, surge = split_data(splits, "surge")
    e = int(np.argmax((surge.k == 1) * surge.mult * (surge.length > 24)))  # a strong URLLC surge
    ms_ = {**static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}
    show = [("cvar_ppo (k=0.06)", C[1]), ("heuristic (m=1.0)", C[2]), (SAFE_SLICE, C[0])]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    k = int(surge.k[e])
    for j, (name, col) in enumerate(show):
        ctrl = ms_[name]()
        env = SliceEnv(d, cfg, n_envs=1, seed=1000, surge=surge)
        obs = env.reset(np.array([e]))
        agent = hasattr(ctrl, "act")
        if agent:
            ctrl.reset(env)
        ts, alloc, dem, viol = [], [], [], []
        done = False
        while not done:
            a = ctrl.act(obs)[0] if agent else ctrl(obs, env)
            obs, r, c, done, info = env.step(a)
            if agent:
                ctrl.observe_outcome(info, np.zeros(1, bool))
            ts.append(info["t"] / 6); alloc.append(info["alloc"][0, k]); dem.append(info["demand"][0, k])
            viol.append(info["viol"][0, k])
        if j == 0:
            axes[0].plot(ts, dem, color=INK, lw=1.2, label=f"{SLICES[k]} demand")
        axes[0].plot(ts, alloc, color=col, lw=2, label=f"{name}: allocation")
        vt = [t for t, v in zip(ts, viol) if v]
        axes[1].scatter(vt, [j] * len(vt), s=60, color=col, marker="|", linewidths=2)
    st, ln = surge.start[e] / 6, surge.length[e] / 6
    for ax in axes:
        ax.axvspan(st, st + ln, color="#ecebe7", zorder=0)
    axes[0].set_ylabel("Mbps")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].set_title(f"Surge example: {SLICES[k]} demand ×{surge.mult[e]:.1f} (shaded window), test episode {e}",
                      loc="left", fontsize=9, color=INK)
    axes[1].set_yticks(range(len(show)), [s[0] for s in show], fontsize=7)
    axes[1].set_title("steps with an SLA violation on this slice", loc="left", fontsize=8, color=INK2)
    axes[1].set_xlabel("hour of day")
    axes[1].set_ylim(-0.5, len(show) - 0.5)
    fig.tight_layout()
    fig.savefig(FIG / "surge_example.png"); plt.close(fig)


def fig_sensitivity(df: pd.DataFrame):
    facs = list(dict.fromkeys(df.factor))
    fig, axes = plt.subplots(2, len(facs), figsize=(2.3 * len(facs), 4.2), sharey="row")
    show = [(SAFE_SLICE, C[0]), ("cvar_ppo (k=0.06)", C[1]), ("heuristic (m=1.0)", C[2]), ("heuristic (m=2.0)", C[3])]
    for j, fac in enumerate(facs):
        for i, sp in enumerate(["id_test", "surge"]):
            ax = axes[i, j]
            g = df[(df.factor == fac) & (df.split == sp)]
            ax.set_title(fac if i == 0 else "", fontsize=8)
            if g.empty:                   # surge strength only applies to the surge split
                ax.axis("off")
                continue
            for k, (m, col) in enumerate(show):
                s = g[g.method == m].groupby("value").cvar95.mean()
                ax.plot(s.index, s.values, "o--" if k == 1 else "o-", color=col, ms=3, lw=1.2,
                        label=m if (i, j) == (0, 1) else None)
            if j == 0:
                ax.set_ylabel(f"CVaR95 ({'ID' if sp == 'id_test' else 'surge'})")
    fig.legend(loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "sensitivity.png"); plt.close(fig)


def fig_llm(le: pd.DataFrame):
    """LLM-in-the-loop subset: violation rate per method."""
    le = le[le.batch == le.batch.max()]   # one batch: same episodes and noise for every bar
    show = ["LLM-only [1],[2] (no verifier)", "abl: LLM planner, no verifier", "heuristic (m=1.0)",
            "cvar_ppo (k=0.06)", SAFE_SLICE, "Safe-Slice (LLM planner)"]
    show = [m for m in show if m in set(le.method)]
    g = le.groupby(["method", "split"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    y = np.arange(len(show))[::-1]
    for ax, sp in zip(axes, SPLITS):
        v = [g.loc[(m, sp), "viol_rate"] if (m, sp) in g.index else np.nan for m in show]
        col = [C[0] if m.startswith("Safe-Slice (LLM") else (C[1] if m.startswith("LLM-only") else GREY) for m in show]
        ax.barh(y, v, color=col, height=0.62, edgecolor="white", lw=2)
        for yi, vi in zip(y, v):
            ax.text(vi, yi, f" {vi:.3f}", va="center", fontsize=7, color=INK2)
        ax.set_title(SPLIT_LABEL[sp], fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, show, fontsize=7.5)
    model = le["llm_model"].dropna().iloc[0].split("/")[-1] if "llm_model" in le else "LLM"
    fig.suptitle(f"LLM in the loop (real {model} calls, same episodes for every method): SLA violation rate",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "llm_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    main()
