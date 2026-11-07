"""Build result tables (results/summary.md, results/summary.csv) and figures (results/figures/*.png)
from results/episodes.csv, results/pooled.csv, results/llm_episodes.csv and runs/*/train_log.jsonl."""
from __future__ import annotations

import copy
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, load_splits
from safeslice.env import SLICES, EnvConfig

FIG = RESULTS / "figures"
SPLITS = ["id_test", "temporal_shift", "spatial_shift", "surge"]
SPLIT_LABEL = {"id_test": "In-distribution", "temporal_shift": "Temporal shift (holidays)",
               "spatial_shift": "Spatial shift (unseen hot sites)", "surge": "Abrupt surge"}
# reference categorical palette (validated order), neutral for non-highlighted marks
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY, INK, INK2 = "#a3a29c", "#0b0b0b", "#52514e"
HL = "Safe-Slice (rule planner)"
METRICS = [("viol_rate", "SLA violation rate", "{:.3f}"), ("cvar95_cost", "CVaR95 of SLA shortfall", "{:.3f}"),
           ("max_cost", "Worst-step shortfall", "{:.3f}"), ("util", "Utilisation", "{:.3f}"),
           ("reward", "Reward", "{:.3f}"), ("repair_rate", "Repair rate", "{:.2f}"),
           ("dec_ms_p95", "Decision p95 (ms)", "{:.2f}")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "figure.dpi": 150,
                     "legend.frameon": False})


def ms(x: pd.Series) -> str:
    return f"{x.mean():.3f} ± {x.std(ddof=0):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def seed_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Average over episodes within each (method, seed, split), then mean/std over seeds."""
    per_seed = ep.groupby(["method", "seed", "split"]).mean(numeric_only=True).reset_index()
    return per_seed


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    d = a - b
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(RESULTS / "episodes.csv")
    if "detected" in ep:
        ep["detected"] = ep["detected"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    pooled = pd.read_csv(RESULTS / "pooled.csv")
    ps = seed_table(ep)
    order = list(dict.fromkeys(ep["method"]))
    md = ["# Safe-Slice - evaluation results", "",
          "All numbers: mean ± std over 5 training seeds (static baselines have no seed). Episode = one site-day "
          "(138 control steps of 10 min). Lower is better for violation/CVaR/worst-step; higher for utilisation/reward.", ""]

    # ---------------- main tables per split
    rows = []
    for sp in SPLITS:
        md += [f"## {SPLIT_LABEL[sp]} (`{sp}`)", "",
               "| Method | " + " | ".join(m[1] for m in METRICS) + " | pooled CVaR99 |",
               "|---|" + "---|" * (len(METRICS) + 1)]
        for m in order:
            s = ps[(ps.method == m) & (ps.split == sp)]
            pl = pooled[(pooled.method == m) & (pooled.split == sp)]
            cells = [ms(s[k]) for k, _, _ in METRICS]
            name = f"**{m}**" if m == HL else m
            md.append(f"| {name} | " + " | ".join(cells) + f" | {ms(pl['pooled_cvar99'])} |")
            rows.append({"method": m, "split": sp, **{k: s[k].mean() for k, _, _ in METRICS},
                         **{k + "_std": s[k].std(ddof=0) for k, _, _ in METRICS},
                         "pooled_cvar99": pl["pooled_cvar99"].mean()})
        md.append("")
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "summary.csv", index=False)

    # ---------------- shift degradation + surge
    md += ["## Degradation under shift (violation rate, shifted − in-distribution)", "",
           "| Method | " + " | ".join(SPLIT_LABEL[s] for s in SPLITS[1:]) + " |", "|---|---|---|---|"]
    for m in order:
        base = summ[(summ.method == m) & (summ.split == "id_test")]["viol_rate"].item()
        md.append(f"| {m} | " + " | ".join(
            f"{summ[(summ.method == m) & (summ.split == s)]['viol_rate'].item() - base:+.3f}" for s in SPLITS[1:]) + " |")
    md.append("")
    su = ep[ep.split == "surge"]
    md += ["## Abrupt surge: behaviour inside the surge window", "",
           "| Method | violation rate in surge (surged slice) | recovery time (min) | CVaR95 in surge | surges detected | detection delay (min) |",
           "|---|---|---|---|---|---|"]
    for m in order:
        s = su[su.method == m].groupby("seed").mean(numeric_only=True)
        has = "detected" in s and s["detected"].notna().any()
        dd = ms(s["detect_delay_min"]) if has else "–"
        dt = ms(s["detected"].astype(float)) if has else "–"
        md.append(f"| {m} | {ms(s['surge_viol_rate'])} | {ms(s['recovery_min'])} | {ms(s['surge_cvar95'])} | {dt} | {dd} |")
    md.append("")
    idt = ep[(ep.split == "id_test") & ep.alarm_t.notna()] if "alarm_t" in ep else pd.DataFrame()
    if len(idt):
        fa = idt.groupby("method").apply(lambda g: (g.alarm_t >= 0).mean(), include_groups=False)
        md += ["Shift-detector false-alarm rate on in-distribution test episodes (fraction of episodes with any alarm): " +
               ", ".join(f"{k}: {v:.2f}" for k, v in fa.items()), ""]

    # ---------------- significance: Safe-Slice vs strongest baselines (paired by seed+episode)
    md += ["## Paired comparison: Safe-Slice (rule planner) minus baseline", "",
           "Difference in per-episode metric, paired on the same episode and seed; 95% bootstrap CI.", "",
           "| Baseline | Split | Δ violation rate [95% CI] | Δ CVaR95 [95% CI] | Δ utilisation [95% CI] |", "|---|---|---|---|---|"]
    for b in ["cvar_ppo (allocator only)", "ppo_lag (avg-cost)", "safeslice_like [5]", "priority heuristic"]:
        for sp in SPLITS:
            A = ep[(ep.method == HL) & (ep.split == sp)]
            Bd = ep[(ep.method == b) & (ep.split == sp)]
            if Bd.seed.iloc[0] == -1:   # static baseline: same for every seed
                Bd = pd.concat([Bd.assign(seed=s) for s in SEEDS])
            J = A.merge(Bd, on=["seed", "episode"], suffixes=("_a", "_b"))
            cells = []
            for k in ["viol_rate", "cvar95_cost", "util"]:
                d, lo, hi = bootstrap_diff(J[k + "_a"].to_numpy(), J[k + "_b"].to_numpy())
                cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            md.append(f"| {b} | {sp} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------- LLM subset
    llm_path = RESULTS / "llm_episodes.csv"
    if llm_path.exists():
        le = pd.read_csv(llm_path)
        n_ep = le.groupby("split").episode.nunique().to_dict()
        model = le["llm_model"].dropna().iloc[0] if "llm_model" in le else "?"
        md += [f"## LLM-in-the-loop evaluation (real Groq API calls, `{model}`)", "",
               f"Fixed random subset of episodes per split ({n_ep}); seed-0 allocators; every method runs on exactly "
               "the same episodes. Every LLM decision is a real API response (results/llm_episodes_decisions.jsonl, "
               "raw responses in results/llm_cache.jsonl).", ""]
        for sp in SPLITS:
            md += [f"**{SPLIT_LABEL[sp]}**", "", "| Method | violation rate | CVaR95 | worst step | utilisation | "
                   "infeasible proposals | LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            g = le[le.split == sp].groupby("method", sort=False).mean(numeric_only=True)
            for m, r in g.iterrows():
                md.append(f"| {m} | {r.viol_rate:.3f} | {r.cvar95_cost:.3f} | {r.max_cost:.3f} | {r.util:.3f} | "
                          f"{r.infeasible_proposals:.3f} | {r.llm_calls:.1f} | {r.dec_ms_p50:.2f} | {r.dec_ms_p95:.1f} | {r.dec_ms_max:.0f} |")
            md.append("")
        dec = RESULTS / "llm_episodes_decisions.jsonl"
        if dec.exists():
            recs = [json.loads(l) for l in dec.read_text(encoding="utf-8").splitlines() if l.strip()]
            lat = np.array([r["llm_latency"] for r in recs if r.get("llm_latency", 0) > 0])
            cache = RESULTS / "llm_cache.jsonl"
            if cache.exists():
                cr = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
                bad = sum("_error" in r["out"] for r in cr)
                md += [f"Invalid LLM outputs (JSON failed twice; the controller kept its previous decision): {bad} of "
                       f"{len(cr)} calls. Tokens used: {sum(r.get('tokens', 0) for r in cr):,}.", ""]
            if len(lat):
                md += [f"LLM call latency over {len(lat)} calls: median {np.median(lat):.2f} s, p95 "
                       f"{np.quantile(lat, 0.95):.2f} s, max {lat.max():.2f} s (control step = 600 s).", ""]

    (RESULTS / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", RESULTS / "summary.md")

    fig_training()
    fig_main(summ, order)
    fig_tradeoff(summ, order)
    fig_surge_example()
    if llm_path.exists():
        fig_llm(pd.read_csv(llm_path))
    print("figures in", FIG)


def fig_training():
    from safeslice.common import ALGOS
    algos = [("ppo", "PPO"), ("ppo_lag", f"PPO-Lagrangian, E[c] ≤ {ALGOS['ppo_lag'].limit}"),
             ("ppo_cvar", f"CVaR-PPO nominal, κ = {ALGOS['ppo_cvar'].limit}"),
             ("ppo_cvar_cons", f"CVaR-PPO conservative, κ = {ALGOS['ppo_cvar_cons'].limit}"),
             ("safeslice_ppo", "PPO + sigmoid shaping [5]")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for j, (key, lab) in enumerate(algos):
        logs = []
        for s in SEEDS:
            p = RUNS / key / f"seed{s}" / "train_log.jsonl"
            if p.exists():
                logs.append(pd.read_json(p, lines=True))
        if not logs:
            continue
        df = pd.concat(logs).groupby("update")
        for ax, k, t in zip(axes, ["reward", "cvar95", "viol_rate"],
                            ["Reward per step", "CVaR95 of step SLA shortfall", "SLA violation rate"]):
            m = df[k].mean().rolling(10, min_periods=1).mean()
            sd = df[k].std().rolling(10, min_periods=1).mean()
            x = df["steps"].mean() / 1e6
            ax.plot(x, m, color=C[j], lw=2, label=lab)
            ax.fill_between(x, m - sd, m + sd, color=C[j], alpha=0.12, lw=0)
            ax.set_title(t, color=INK, fontsize=9, loc="left")
            ax.set_xlabel("environment steps (millions)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Training curves (mean ± std over 5 seeds, stochastic policy)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png"); plt.close(fig)


def fig_main(summ, order):
    for metric, title in [("viol_rate", "SLA violation rate (lower is better)"),
                          ("cvar95_cost", "CVaR95 of per-step SLA shortfall (lower is better)"),
                          ("util", "Utilisation (higher is better)")]:
        fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, sp in zip(axes, SPLITS):
            s = summ[summ.split == sp].set_index("method").loc[order]
            col = [C[0] if m.startswith("Safe-Slice") else GREY for m in order]
            ax.barh(y, s[metric], xerr=s[metric + "_std"], color=col, height=0.62, edgecolor="white", lw=2,
                    error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 0})
            ax.set_title(SPLIT_LABEL[sp], fontsize=8.5, color=INK, loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y, order, fontsize=7.5)
        fig.suptitle(title, x=0.01, ha="left", color=INK)
        fig.tight_layout()
        fig.savefig(FIG / f"main_{metric}.png"); plt.close(fig)


def fig_tradeoff(summ, order):
    """Reward (served traffic + best-effort value) vs tail risk, key methods only."""
    show = [(HL, C[0], "o"), ("cvar_ppo (allocator only)", C[1], "s"), ("ppo_lag (avg-cost)", C[2], "D"),
            ("priority heuristic", GREY, "^")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, sp in zip(axes, SPLITS):
        s = summ[summ.split == sp].set_index("method")
        for m, col, mk in show:
            ax.errorbar(s.loc[m, "cvar95_cost"], s.loc[m, "reward"], xerr=s.loc[m, "cvar95_cost_std"],
                        yerr=s.loc[m, "reward_std"], fmt=mk, ms=8, color=col, mec="white", mew=1.5,
                        ecolor=col, elinewidth=1, label=m)
        ax.set_title(SPLIT_LABEL[sp], fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("CVaR95 of SLA shortfall (lower is better)")
    axes[0].set_ylabel("reward per step (higher is better)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Efficiency vs tail risk (mean ± std over 5 seeds)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff.png"); plt.close(fig)


def fig_llm(le: pd.DataFrame):
    """LLM-in-the-loop subset: violation rate and per-decision p95 latency per method."""
    show = ["LLM-only [1],[2] (no verifier)", "abl: LLM planner, no verifier", "priority heuristic",
            "cvar_ppo (allocator only)", "Safe-Slice (rule planner)", "Safe-Slice (LLM planner)"]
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


def fig_surge_example():
    """Replay one surge episode step by step for three controllers and plot the surged slice."""
    from evaluate import methods_for_seed, split_data, static_methods
    from safeslice.env import SliceEnv
    cfg = EnvConfig()
    splits = load_splits()
    fc, ver, det = build_safety(splits, cfg)
    d, surge = split_data(splits, "surge")
    e = int(np.argmax((surge.k == 1) * surge.mult * (surge.length > 24)))  # a strong URLLC surge
    ms_ = {**static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}
    show = [("cvar_ppo (allocator only)", C[1]), ("priority heuristic", C[2]), (HL, C[0])]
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


if __name__ == "__main__":
    main()
