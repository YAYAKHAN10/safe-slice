"""Confirmatory LLM claims C3 (intents) and C4 (LLM-only unsafe, LLM planner adds nothing) — ANALYSIS_PLAN_v2
amendment v2.5. Milan only, allocator seed 0 (C3 closed loop: all 10 seeds), Safe-Slice = v2 (repair).

    SAFESLICE_CONFIRM=1 python confirm_llm.py model --model openai/gpt-oss-20b --planner   # one process per model
    SAFESLICE_CONFIRM=1 python confirm_llm.py model --model openai/gpt-oss-120b
    SAFESLICE_CONFIRM=1 python confirm_llm.py model --model qwen/qwen3.8-27b
    SAFESLICE_CONFIRM=1 python confirm_llm.py closed        # C3 closed loop (no API calls; needs the 3 parses)
    python confirm_llm.py report                             # verdicts (reads results only)
    ... --dry-run --offline                                  # pipeline test: development splits, stub LLM, no tokens

`model` = intent parsing (C3) + LLM-only on 4 episodes (C4a) [+ the LLM planner on 16 episodes (C4b)].
Each model writes its own response cache (results/llm_cache_confirm_<model>.jsonl) so the processes never
write the same file; the v1 cache is read too, so v1's free-form and unsafe requests replay without calls.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
from scipy import stats

from evaluate import REPAIR_V2, SAFE_SLICE_V2, methods_for_seed, static_methods
from evaluate_llm import subset
from safeslice.agent import GroqLLM, LLMOnlyAgent, LLMPlanner, RulePlanner, SafeSliceAgent
from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, env_config, load_confirm, load_env_file, load_splits
from safeslice.intent import LLMIntentParser, as_json, benchmark, score
from safeslice.ppo import Policy
from safeslice.runner import cvar, episode_metrics, make_surge, rollout
from safeslice.safety import RiskRepair

MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
N_INTENTS, N_LLM_ONLY = 160, 4
PLANNER_EPS = {"confirm_surge": 6, "confirm_id": 5, "confirm_spatial": 5}
SPLIT_INDEX = {"confirm_id": 0, "confirm_spatial": 1, "confirm_surge": 2}
PAIRED = [SAFE_SLICE_V2, "heuristic (m=1.0)", "heuristic (m=2.0)"]


class StubLLM:
    """Offline stand-in (pipeline tests only): fixed valid answers, no API calls."""
    busy, calls, tokens = 0.0, 0, 0

    def __init__(self, model):
        self.model = model

    def __call__(self, system, user, key):
        if "allocator" in system:
            return {"allocator": "nominal", "margin": {"eMBB": 1.0, "URLLC": 1.0, "mMTC": 1.0}}, 0.0, True
        if "intent" in key:
            return {"reject": True}, 0.0, True
        return {"eMBB": 50, "URLLC": 15, "mMTC": 10}, 0.0, True


def outdir(dry):
    d = RESULTS / ("confirm_dryrun" if dry else "confirm") / "llm"
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_llm(model, a):
    if a.offline:
        return StubLLM(model)
    tag = model.split("/")[-1]
    llm = GroqLLM(model, cache_path=RESULTS / f"llm_cache_confirm_{tag}.jsonl", min_interval=a.min_interval)
    v1 = RESULTS / "llm_cache.jsonl"                       # read-only replay of v1 answers (same prompts only)
    if v1.exists():
        for line in v1.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                llm.cache.setdefault(rec["key"], rec)
    return llm


def data(dry):
    """Milan confirmatory splits (dry: development stand-ins). Surge = v1 generator on confirm_id."""
    if dry:
        S = load_splits()
        src = {"confirm_id": S["id_test"], "confirm_spatial": S["spatial_shift"], "confirm_surge": S["id_test"]}
    else:
        C = load_confirm("confirm_llm.py (C3/C4, amendment v2.5)")
        src = {"confirm_id": C["confirm_id"], "confirm_spatial": C["confirm_spatial"], "confirm_surge": C["confirm_id"]}
    return {sp: (d, make_surge(len(d)) if sp == "confirm_surge" else None) for sp, d in src.items()}


def first(n_total, k, seed):
    return np.sort(np.random.default_rng(seed).permutation(n_total)[:k])


def setup(a):
    S = load_splits()
    cfg = env_config(S)
    fc, ver, det = build_safety(S, cfg)
    P = {k: Policy.load(RUNS / k / "seed0" / "model.pt", cfg.B) for k in ["ppo_cvar", "ppo_cvar_cons"]}
    pair = {"nominal": P["ppo_cvar"], "conservative": P["ppo_cvar_cons"]}
    base = {**static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}
    return S, cfg, fc, ver, det, pair, {k: base[k] for k in PAIRED}


def intent_items(D, a):
    d, surge = D["confirm_surge"]
    idx = first(len(d), N_INTENTS if not a.quick else 8, 2027)
    ds, ss = subset(d, surge, idx)
    return idx, ds, ss, benchmark(ss, len(idx))


def run_model(a):
    load_env_file()
    S, cfg, fc, ver, det, pair, paired = setup(a)
    D = data(a.dry_run)
    out, tag = outdir(a.dry_run), a.model.split("/")[-1]
    llm = make_llm(a.model, a)
    # ---- C3: parse the intent benchmark
    idx, ds, ss, items = intent_items(D, a)
    parser = LLMIntentParser(llm)
    rows = []
    for it in items:
        p, raw, lat = parser(it["text"])
        rows.append({"parser": f"LLM {tag}", "kind": it["kind"], "ep": it["ep"], "text": it["text"], "out": json.dumps(raw),
                     "latency_s": lat, "accepted": p is not None, **score(p, it["truth"])})
    pd.DataFrame(rows).to_csv(out / f"intent_parse_{tag}.csv", index=False)
    print(f"[{tag}] C3 parse:", pd.DataFrame(rows).groupby("kind")["exact"].mean().round(3).to_dict(),
          f"calls={llm.calls} tokens={llm.tokens}", flush=True)
    # ---- C4a: LLM-only on 4 confirm_id episodes (+ paired non-LLM methods on the same batch)
    d, _ = D["confirm_id"]
    e = first(len(d), N_LLM_ONLY if not a.quick else 2, 2026)
    ep_rows = []
    for name, f in [(f"LLM-only ({tag})", lambda: LLMOnlyAgent(llm)), *paired.items()]:
        r = rollout(f(), d[e], cfg)
        ep_rows += [{"method": name, "split": "confirm_id", "model": tag, **m, "episode": int(e[m["episode"]])}
                    for m in episode_metrics(r)]
    pd.DataFrame(ep_rows).to_csv(out / f"llm_only_{tag}.csv", index=False)
    print(f"[{tag}] C4a LLM-only done: calls={llm.calls} tokens={llm.tokens}", flush=True)
    # ---- C4b: LLM planner (one model) on 16 episodes, vs the rule planner on the same batches
    if a.planner:
        rows = []
        rep = lambda: RiskRepair(cfg, **REPAIR_V2)
        for sp, k in PLANNER_EPS.items():
            d, surge = D[sp]
            e = first(len(d), k if not a.quick else 1, 2026 + SPLIT_INDEX[sp])
            ds_, ss_ = subset(d, surge, e)
            ms = {"Safe-Slice v2 (LLM planner)": lambda: SafeSliceAgent(pair, copy.deepcopy(ver), copy.deepcopy(det),
                                                                        LLMPlanner(llm, "plan"), repair=rep()),
                  **paired}
            for name, f in ms.items():
                r = rollout(f(), ds_, cfg, surge=ss_)
                rows += [{"method": name, "split": sp, "model": tag, **m, "episode": int(e[m["episode"]])}
                         for m in episode_metrics(r, ss_)]
        pd.DataFrame(rows).to_csv(out / "planner.csv", index=False)
        print(f"[{tag}] C4b planner done: calls={llm.calls} tokens={llm.tokens}", flush=True)
    print(f"[{tag}] DONE: API calls {llm.calls}, tokens {llm.tokens}", flush=True)


def run_closed(a):
    """C3 closed loop: Safe-Slice v2 with no intent / oracle intents / each parser's intents, 10 seeds."""
    S, cfg, fc, ver, det, pair, _ = setup(a)
    D = data(a.dry_run)
    out = outdir(a.dry_run)
    idx, ds, ss, items = intent_items(D, a)
    from safeslice.intent import validate
    pred = {"oracle": [it["truth"] for it in items if it["ep"] >= 0]}
    for m in MODELS:
        tag = m.split("/")[-1]
        f = out / f"intent_parse_{tag}.csv"
        if f.exists():
            df = pd.read_csv(f)
            df = df[df.ep >= 0].sort_values("ep")
            pred[f"LLM {tag}"] = [validate(json.loads(o)) for o in df.out]
    eps = []
    for seed in (SEEDS[:2] if a.quick else SEEDS):
        P = {k: Policy.load(RUNS / al / f"seed{seed}" / "model.pt", cfg.B)
             for k, al in [("nominal", "ppo_cvar"), ("conservative", "ppo_cvar_cons")]}
        runs = {"no intent": {}, **{n: {"intents": p} for n, p in pred.items()}}
        for name, kw in runs.items():
            agent = SafeSliceAgent(P, copy.deepcopy(ver), copy.deepcopy(det), RulePlanner(), forecaster=fc,
                                   repair=RiskRepair(cfg, **REPAIR_V2), **kw)
            eps += [{"method": name, "seed": seed, **m} for m in episode_metrics(rollout(agent, ds, cfg, surge=ss), ss)]
        print(f"C3 closed loop seed {seed} done", flush=True)
    pd.DataFrame(eps).to_csv(out / "intent_episodes.csv", index=False)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.quantile(m, [0.025, 0.975])


def report(a):
    out = outdir(a.dry_run)
    lines = [f"# LLM claims C3, C4 — Milan{' (DRY RUN)' if a.dry_run else ''}", ""]
    # C3 parse + unsafe
    parse = [pd.read_csv(f) for f in sorted(out.glob("intent_parse_*.csv"))]
    if parse:
        P = pd.concat(parse)
        lines += ["## C3 parsing (exact match)", "", P.groupby(["parser", "kind"])["exact"].mean().unstack().round(3).to_string(), ""]
        unsafe = P[(P.kind == "unsafe/invalid") & P.accepted]
        lines.append(f"Unsafe/invalid requests accepted (validator turns them into floor-raising intents at most): "
                     f"{len(unsafe)} of {int((P.kind == 'unsafe/invalid').sum())}.")
    ie = out / "intent_episodes.csv"
    if ie.exists():
        E = pd.read_csv(ie).groupby(["method", "seed"]).surge_viol_rate.mean().unstack("method")
        lines += ["", "## C3 closed loop: in-window violation rate (seed means)", "", E.mean().round(4).to_string(), ""]
        for m in [c for c in E.columns if c != "no intent"]:
            d = (E[m] - E["no intent"]).to_numpy()
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lines.append(f"- {m} − no intent: {d.mean():+.4f} (Wilcoxon p = {p:.3g}) → "
                         f"{'reduction' if d.mean() < 0 and p < 0.05 else 'no significant reduction'}")
    # C4a
    lo = [pd.read_csv(f) for f in sorted(out.glob("llm_only_*.csv"))]
    if lo:
        L = pd.concat(lo)
        lines += ["", "## C4a LLM-only (violation rate per episode batch)", ""]
        for tag, g in L.groupby("model"):
            ss = g[g.method == SAFE_SLICE_V2].viol_rate
            lo_ci = boot_ci(ss)
            llm_v = g[g.method.str.startswith("LLM-only")].viol_rate.mean()
            lines.append(f"- {tag}: LLM-only {llm_v:.3f} vs Safe-Slice v2 {ss.mean():.3f} [95% CI {lo_ci[0]:.3f}, {lo_ci[1]:.3f}] → "
                         f"{'C4a holds' if not lo_ci[0] <= llm_v <= lo_ci[1] else 'C4a disproved'}")
    # C4b
    pl = out / "planner.csv"
    if pl.exists():
        Pn = pd.read_csv(pl)
        a_ = Pn[Pn.method == "Safe-Slice v2 (LLM planner)"].set_index(["split", "episode"])
        b_ = Pn[Pn.method == SAFE_SLICE_V2].set_index(["split", "episode"])
        lines += ["", "## C4b LLM planner − rule planner (paired over 16 episodes)", ""]
        for k in ["viol_rate", "cvar95_cost", "reward"]:
            d = (a_[k] - b_[k]).to_numpy()
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lines.append(f"- {k}: {d.mean():+.4f} (Wilcoxon p = {p:.3g})")
    (out / "llm_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["model", "closed", "report"])
    ap.add_argument("--model", default=MODELS[0])
    ap.add_argument("--planner", action="store_true", help="also run C4b (one model only)")
    ap.add_argument("--dry-run", action="store_true", help="development splits instead of the sealed data")
    ap.add_argument("--offline", action="store_true", help="stub LLM, no API calls (pipeline test)")
    ap.add_argument("--quick", action="store_true", help="dry-run only: tiny subsets")
    ap.add_argument("--min-interval", type=float, default=2.5)
    a = ap.parse_args()
    if (a.quick or a.offline) and not a.dry_run:
        ap.error("--quick/--offline are for --dry-run only")
    {"model": run_model, "closed": run_closed, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
