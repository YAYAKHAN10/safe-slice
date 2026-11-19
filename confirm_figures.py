"""Journal-v2 figures from the confirmatory results (reads results only; no simulation, no sealed-data access).

    python confirm_figures.py            # -> results/figures_v2/*.png and *.pdf

Colour: Safe-Slice v2 = blue (#2a78d6), a second emphasis (Safe-Slice v1 or LLM-only) = orange (#eb6834),
every baseline = recessive gray with direct labels and distinct markers (identity is never colour alone).
Validated light-mode on white: blue/orange pass all checks all-pairs; gray is a neutral context tone.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_report import per_seed
from safeslice.common import ROOT

R = ROOT / "results"
OUT = R / "figures_v2"
BLUE, ORANGE, GRAY, LIGHT = "#2a78d6", "#eb6834", "#8a8983", "#d6d5d0"
INK, INK2 = "#0b0b0b", "#52514e"
V2, V1 = "Safe-Slice v2 (repair)", "Safe-Slice (rule planner)"
NAME = "Safe-Slice"                    # method name used in the journal paper (one place to change)
DATASETS = {"Milan": R / "confirm", "Trentino": R / "trentino" / "confirm"}
SPLIT = {"confirm_id": "in-distribution", "confirm_spatial": "unseen busier sites", "confirm_surge": "demand surge"}
FAMILIES = {
    "heuristic": ([f"heuristic (m={m})" for m in [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]], "o"),
    "chance-constr. MPC": ([f"mpc (q={q})" for q in [0.8, 0.9, 0.95, 0.99]] + [f"mpc (q=0.99, x{k})" for k in [1.1, 1.25, 1.5]], "s"),
    "PPO-Lagrangian": ([f"ppo_lag (E[c]<={x})" for x in [0.02, 0.01, 0.005, 0.001, 0.0005, 0.0002]], "^"),
    "CVaR-PPO (no verifier)": ([f"cvar_ppo (k={x})" for x in [0.2, 0.15, 0.12, 0.06, 0.035, 0.02, 0.01]], "v"),
    "Saute-RL": ([f"saute (b={b})" for b in [0.06, 0.02, 0.005, 0.002, 0.001]], "D"),
    "PPO-PID": ([f"ppo_pid (E[c]<={x})" for x in [0.01, 0.005, 0.001, 0.0005, 0.0002]], "P"),
}

plt.rcParams.update({"font.size": 8.5, "font.family": "sans-serif", "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.6, "figure.dpi": 200,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.titlecolor": INK, "text.color": INK,
                     "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def seed_table(d):
    ep = pd.concat([pd.read_csv(d / "mm1" / "episodes.csv", low_memory=False)] +
                   ([pd.read_csv(d / "mm1_ext" / "episodes.csv", low_memory=False)] if (d / "mm1_ext" / "episodes.csv").exists() else []))
    return per_seed(ep, set(ep[ep.seed == -1].method))


def means(ps):
    return ps.groupby(["method", "split"])[["viol_rate", "cvar95_cost", "reward"]].mean()


# ---------------------------------------------------------------- 1. trade-off fronts (headline figure)
def fig_fronts(tabs):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for r, (ds, ps) in enumerate(tabs.items()):
        m = means(ps)
        for c, sp in enumerate(["confirm_surge", "confirm_spatial"]):
            ax = axes[r, c]
            xs = []
            for fam, (members, mk) in FAMILIES.items():
                pts = m.loc[[(x, sp) for x in members if (x, sp) in m.index]].sort_values("reward")
                if len(pts):
                    ax.plot(pts.reward, pts.cvar95_cost, color=GRAY, marker=mk, ms=4, lw=1.0, mfc="white", mew=1.0, zorder=2)
                    xs += pts.reward.tolist()
            for meth, col, lab, dy in [(V1, ORANGE, "v1 (defer)", 7), (V2, BLUE, NAME, -3)]:
                p = m.loc[(meth, sp)]
                ax.scatter(p.reward, p.cvar95_cost, s=70, color=col, edgecolor="white", linewidth=1.5, zorder=5)
                ax.annotate(lab, (p.reward, p.cvar95_cost), xytext=(7, dy), textcoords="offset points", fontsize=7.5,
                            color=INK, fontweight="bold" if meth == V2 else "normal",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
                xs.append(p.reward)
            ax.set_xlim(min(xs) - 0.01, max(xs) + 0.01)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.06 * (hi - lo), hi)
            ax.set_title(f"{ds} — {SPLIT[sp]}", loc="left")
            if r == 1:
                ax.set_xlabel("reward  →  better")
            if c == 0:
                ax.set_ylabel("CVaR$_{0.95}$ of SLA shortfall  ↓ better")
    handles = [Line2D([], [], color=GRAY, marker=mk, mfc="white", ms=5, lw=1.0, label=f) for f, (_, mk) in FAMILIES.items()]
    handles += [Line2D([], [], color=ORANGE, marker="o", ls="none", ms=7, label=f"{NAME} v1 (defer)"),
                Line2D([], [], color=BLUE, marker="o", ls="none", ms=7, label=NAME)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Tail risk vs reward on the sealed test days, every baseline family swept along its constraint",
                 x=0.0, ha="left", fontsize=9.5)
    fig.text(0.0, -0.115, "Gray: each family's sweep. Points below the registered sweep range come from an exploratory "
             "extension (amendment v2.8). Means over 10 training seeds.", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig1_tradeoff_fronts")


# ---------------------------------------------------------------- 2. repair vs defer (C6), per seed
def fig_c6(tabs):
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9))
    axes = list(axs.flat)
    k = 0
    for ds, ps in tabs.items():
        for sp in ["confirm_surge", "confirm_spatial"]:
            ax = axes[k]; k += 1
            a = ps[(ps.method == V1) & (ps.split == sp)].set_index("seed").cvar95_cost
            b = ps[(ps.method == V2) & (ps.split == sp)].set_index("seed").cvar95_cost
            for s in a.index:
                ax.plot([0, 1], [a[s], b[s]], color=LIGHT, lw=1.0, zorder=1)
            ax.plot([0, 1], [a.mean(), b.mean()], color=BLUE, lw=2.2, marker="o", ms=6, mec="white", zorder=3)
            ax.annotate(f"{(b.mean() / a.mean() - 1) * 100:+.0f}%", (1, b.mean()), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK)
            ax.set_xticks([0, 1], ["defer (v1)", "repair (v2)"])
            ax.set_xlim(-0.25, 1.45)
            ax.set_title(f"{ds}, {SPLIT[sp]}", loc="left", fontsize=7)
            if k in (1, 3):
                ax.set_ylabel("CVaR$_{0.95}$")
    fig.tight_layout()
    save(fig, "fig2_repair_vs_defer")


# ---------------------------------------------------------------- 3. direct comparisons (dot plot)
def fig_direct(tabs):
    names = [("heuristic (m=2.0)", "heuristic m=2"), ("heuristic (m=1.0)", "heuristic m=1"),
             ("mpc (q=0.95)", "MPC q=0.95"), ("mpc+shield", "MPC + shield"), ("heuristic+repair (m=1.0)", "heuristic + repair"),
             ("ppo_lag (E[c]<=0.005)", "PPO-Lagrangian"), ("ppo_pid (E[c]<=0.005)", "PPO-PID"), ("saute (b=0.02)", "Saute-RL"),
             ("cvar_ppo (k=0.06)", "CVaR-PPO, no verifier"), ("safeslice_like [5]", "Nagib et al. (re-impl.)"),
             (V1, f"{NAME} v1 (defer)"), (V2, NAME), ("oracle (perfect forecast)", "oracle (perfect forecast)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
    for r, (ds, ps) in enumerate(tabs.items()):
        for c, sp in enumerate(["confirm_surge", "confirm_spatial"]):
            ax = axes[r, c]
            for i, (m, lab) in enumerate(names):
                s = ps[(ps.method == m) & (ps.split == sp)].cvar95_cost
                if len(s) == 0:
                    continue
                col = BLUE if m == V2 else ORANGE if m == V1 else (INK2 if m.startswith("oracle") else GRAY)
                h = 1.96 * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 and s.std() > 0 else 0
                ax.errorbar(s.mean(), i, xerr=h, fmt="o" if not m.startswith("oracle") else "d", color=col, ms=6 if m == V2 else 4.5,
                            mec="white", elinewidth=1.2, capsize=0, zorder=3)
            v2 = ps[(ps.method == V2) & (ps.split == sp)].cvar95_cost.mean()
            ax.axvline(v2, color=BLUE, lw=0.8, ls=(0, (3, 3)), zorder=1)
            ax.set_yticks(range(len(names)), [l for _, l in names])
            ax.invert_yaxis()
            ax.set_title(f"{ds} — {SPLIT[sp]}", loc="left")
            ax.set_xlabel("CVaR$_{0.95}$ of SLA shortfall (lower is better)")
    fig.suptitle("Sealed test days: tail risk of every method at its registered operating point (mean, 95% CI over seeds)",
                 x=0.0, ha="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig3_direct_comparison")


# ---------------------------------------------------------------- 4. C9 model mismatch
def fig_c9():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0))
    for ax, (ds, d) in zip(axes, DATASETS.items()):
        a = pd.read_csv(d / "mm1" / "episodes.csv", low_memory=False).groupby(["method", "split"]).cvar95_cost.mean()
        b = pd.read_csv(d / "mismatch" / "episodes.csv", low_memory=False).groupby(["method", "split"]).cvar95_cost.mean()
        j = pd.concat([a, b], axis=1, join="inner", keys=["mm1", "cal"]).reset_index()
        j = j[~j.method.str.startswith("oracle")]
        lim = [0, max(j.mm1.max(), j.cal.max()) * 1.05]
        ax.plot(lim, lim, color=LIGHT, lw=1.0, zorder=1)
        o = j[j.method != V2]
        ax.scatter(o.mm1, o.cal, s=14, color=GRAY, alpha=0.8, edgecolor="none", zorder=2, label="other methods")
        v = j[j.method == V2]
        ax.scatter(v.mm1, v.cal, s=45, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4, label=NAME)
        from scipy import stats
        rhos = [stats.spearmanr(g.mm1, g.cal).statistic for _, g in j.groupby("split")]
        ax.set_title(f"{ds}: ρ = {min(rhos):.3f}–{max(rhos):.3f}", loc="left", fontsize=7)
        ax.set_xlabel("CVaR$_{0.95}$, M/M/1 model")
        ax.set_ylabel("CVaR$_{0.95}$, fitted model")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.legend(loc="upper left", fontsize=5.5, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig4_urllc_model_mismatch")


# ---------------------------------------------------------------- 5. Theorem 1 slack
def fig_thm1():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    for ax, (ds, d) in zip(axes, DATASETS.items()):
        t = pd.read_csv(d / "mm1" / "theorem1.csv")
        t = t[(~t.clip_active) & (t.method == V2)]
        slack = t.bound - t.viol_rate
        ax.hist(slack, bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=INK, lw=1.0)
        ax.set_title(f"{ds}: {int((slack >= -1e-9).sum()):,} / {len(slack):,}", loc="left", fontsize=7)
        ax.set_xlabel("bound − violation rate")
    axes[0].set_ylabel("cases")
    fig.tight_layout()
    save(fig, "fig5_theorem1_slack")


# ---------------------------------------------------------------- 6. repair variant selection (validation)
def fig_repair_selection():
    df = pd.read_csv(R / "repair_validation_v21.csv")
    m = df.groupby(["mode", "case"])[["cvar95", "viol_rate", "reward"]].mean().unstack("case")
    base = m.loc["defer"]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for mode, row in m.iterrows():
        if mode == "defer":
            continue
        ok = (row[("cvar95", "val + surge")] < base[("cvar95", "val + surge")] and
              row[("cvar95", "val + volatility")] < base[("cvar95", "val + volatility")] and
              row[("viol_rate", "val")] <= base[("viol_rate", "val")] + 0.01 and
              all(row[("reward", c)] >= base[("reward", c)] - 0.01 for c in ["val", "val + surge", "val + volatility"]))
        tail = "beta=0.95" in mode
        ax.scatter(row[("cvar95", "val + surge")], row[("cvar95", "val + volatility")], s=40 if ok else 22,
                   color=BLUE if ok else GRAY, marker="x" if tail and not ok else "o", edgecolor="white" if ok else None,
                   linewidth=1.0, zorder=3 if ok else 2)
        if mode == "H=3 noshift beta=0 rho=1":
            ax.annotate("adopted:\nH = 3, β = 0, ω = 1,\nunshifted scenarios", (row[("cvar95", "val + surge")], row[("cvar95", "val + volatility")]),
                        xytext=(28, 42), textcoords="offset points", fontsize=6.5, color=INK, ha="left",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    bx, by = base[("cvar95", "val + surge")], base[("cvar95", "val + volatility")]
    ax.scatter(bx, by, s=60, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate("defer (v1)", (bx, by), xytext=(8, 6), textcoords="offset points", fontsize=7.5)
    ax.axvline(bx, color=ORANGE, lw=0.7, ls=(0, (3, 3))); ax.axhline(by, color=ORANGE, lw=0.7, ls=(0, (3, 3)))
    ax.set_xlabel("CVaR$_{0.95}$, validation + surges")
    ax.set_ylabel("CVaR$_{0.95}$, validation + volatility")
    ax.set_title("Repair variants on validation data (19), 10 seeds", loc="left", fontsize=7)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="none", label="passed the pre-registered rule"),
                       Line2D([], [], color=GRAY, marker="o", ls="none", label="failed, β = 0"),
                       Line2D([], [], color=GRAY, marker="x", ls="none", label="failed, β = 0.95 (tail-chasing)"),
                       Line2D([], [], color=ORANGE, marker="o", ls="none", label="defer (v1)")],
              loc="upper left", fontsize=5.5)
    reg = pd.read_csv(R / "repair_validation.csv")
    reg = reg[(reg.seed >= 0) & (reg["mode"] != "defer")].groupby(["mode", "case"]).cvar95.mean().unstack("case")
    ax.scatter(reg["val + surge"], reg["val + volatility"], s=22, marker="x", color=GRAY, zorder=2)
    fig.tight_layout()
    save(fig, "fig6_repair_variant_selection")


# ---------------------------------------------------------------- 7. intents (C3) and LLM-only (C4a)
def fig_llm():
    d = R / "confirm" / "llm"
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0))
    E = pd.read_csv(d / "intent_episodes.csv").groupby(["method", "seed"]).surge_viol_rate.mean().unstack("method")
    order = ["no intent", "oracle", "LLM gpt-oss-20b", "LLM gpt-oss-120b", "LLM qwen3.8-27b"]
    ax = axes[0]
    for i, m in enumerate(order):
        s = E[m]; h = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
        ax.errorbar(s.mean(), i, xerr=h, fmt="o", color=GRAY if m == "no intent" else BLUE, ms=5.5, mec="white", capsize=0)
    ax.set_yticks(range(len(order)), ["no intent", "true intents", "gpt-oss-20b intents", "gpt-oss-120b intents",
                                      "qwen3.8-27b intents"])
    ax.invert_yaxis()
    ax.set_xlabel("violation rate inside the surge window")
    ax.set_title("C3: operator intents (160 sealed surges, 10 seeds)", loc="left", fontsize=7)
    L = pd.concat([pd.read_csv(f) for f in sorted(d.glob("llm_only_*.csv"))])
    rows = [(NAME, L[L.method == V2].viol_rate, BLUE), ("heuristic m=2", L[L.method == "heuristic (m=2.0)"].viol_rate, GRAY),
            ("heuristic m=1", L[L.method == "heuristic (m=1.0)"].viol_rate, GRAY)]
    rows += [(f"LLM-only, {t}", L[L.method == f"LLM-only ({t})"].viol_rate, ORANGE)
             for t in ["qwen3.8-27b", "gpt-oss-120b", "gpt-oss-20b"]]
    ax = axes[1]
    for i, (lab, s, col) in enumerate(rows):
        ax.barh(i, s.mean(), height=0.55, color=col, edgecolor="white", linewidth=2)
        ax.annotate(f"{s.mean():.2f}", (s.mean(), i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("SLA violation rate")
    ax.set_title("C4a: an LLM allocating directly (4 sealed episodes)", loc="left", fontsize=7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig7_llm_intents_and_llm_only")


# ---------------------------------------------------------------- 8. C5 packet-level replay
def fig_c5():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0))
    for ax, (ds, d) in zip(axes, DATASETS.items()):
        df = pd.read_csv(d / "ns3_steps.csv")
        for sp, mk in [("id_test", "o"), ("surge", "s")]:
            g = df[df.split == sp].groupby("method")[["env_viol", "ns3_viol"]].mean()
            o = g.drop(index=V2)
            ax.scatter(o.env_viol, o.ns3_viol, s=22, marker=mk, color=GRAY, edgecolor="none", zorder=2,
                       label=f"others, {'in-distr.' if sp == 'id_test' else 'surge'}")
            v = g.loc[V2]
            ax.scatter(v.env_viol, v.ns3_viol, s=55, marker=mk, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
        lim = [0, 1]
        ax.plot(lim, lim, color=LIGHT, lw=1.0, zorder=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("violation rate, flow level")
        ax.set_ylabel("violation rate, ns-3")
        ax.set_title(f"{ds} (blue: {NAME})", loc="left", fontsize=7)
    axes[0].legend(loc="upper left", fontsize=5.5, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig8_ns3_replay_ranking")


def fig_qualitative():
    """One validation surge episode (development data, never sealed): the surged slice's demand and allocations,
    and the per-step SLA cost, for the method, v1 and the m = 2 heuristic. The episode is the one with the MEDIAN
    surge-window CVaR improvement of the method over v1 (among episodes where they differ), so it is representative."""
    from evaluate import methods_for_seed, static_methods
    from safeslice.common import build_safety, env_config, load_splits
    from safeslice.runner import cvar, make_surge, rollout
    S = load_splits(); cfg = env_config(S); fc, ver, det = build_safety(S, cfg)
    d = S["val"]; surge = make_surge(len(d), seed=7)
    ms = {**static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}
    runs = {m: rollout(ms[m](), d, cfg, surge=surge) for m in [V2, V1, "heuristic (m=2.0)"]}
    t0 = runs[V2]["t0"]; T = runs[V2]["cost"].shape[0]; tt = np.arange(T) + t0
    win = [(tt >= surge.start[e]) & (tt < surge.start[e] + surge.length[e]) for e in range(len(d))]
    diff = np.array([cvar(runs[V2]["cost"][win[e], e]) - cvar(runs[V1]["cost"][win[e], e]) for e in range(len(d))])
    cand = np.where(np.abs(diff) > 1e-9)[0]
    e = cand[np.argsort(diff[cand])[len(cand) // 2]]
    k = int(surge.k[e]); slice_name = ["eMBB", "URLLC", "mMTC"][k]
    hours = tt / 6.0
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    for ax in axes:
        ax.axvspan(surge.start[e] / 6.0, (surge.start[e] + surge.length[e]) / 6.0, color="#ecebe7", zorder=0, lw=0)
    ax = axes[0]
    ax.plot(hours, runs[V2]["demand"][:, e, k], color=INK, lw=1.2, label=f"{slice_name} demand")
    for m, col, lab, ls in [("heuristic (m=2.0)", GRAY, "heuristic m=2", (0, (3, 2))), (V1, ORANGE, "v1 (defer)", "-"), (V2, BLUE, NAME, "-")]:
        ax.plot(hours, runs[m]["alloc"][:, e, k], color=col, lw=1.3, ls=ls, label=lab)
    ax.set_ylabel(f"{slice_name} (Mbps)")
    ax.legend(loc="upper right", fontsize=5.5, ncol=1, handlelength=1.8, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.92)
    ax.set_title(f"Validation episode {e}: {slice_name} surge ×{surge.mult[e]:.1f} (shaded)", loc="left", fontsize=7)
    ax = axes[1]
    for m, col, lab, ls in [("heuristic (m=2.0)", GRAY, "heuristic m=2", (0, (3, 2))), (V1, ORANGE, "v1 (defer)", "-"), (V2, BLUE, NAME, "-")]:
        w = win[e]
        ax.plot(hours, runs[m]["cost"][:, e], color=col, lw=1.1, ls=ls,
                label=f"{lab}: window CVaR {cvar(runs[m]['cost'][w, e]):.2f}")
    ax.set_ylabel("step SLA cost")
    ax.set_xlabel("hour of day")
    ax.legend(loc="upper left", fontsize=5.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    fig.tight_layout()
    save(fig, "fig9_qualitative_episode")
    print("qualitative episode", e, "slice", slice_name, "v2-v1 window CVaR diff", round(float(diff[e]), 4),
          "| median of", len(cand), "differing episodes")


def main():
    tabs = {ds: seed_table(d) for ds, d in DATASETS.items()}
    fig_fronts(tabs)
    fig_direct(tabs)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})
    fig_c6(tabs)
    fig_c9()
    fig_thm1()
    fig_repair_selection()
    fig_llm()
    fig_c5()
    fig_qualitative()


if __name__ == "__main__":
    main()
