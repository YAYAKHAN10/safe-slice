"""Evaluate the LLM-based controllers with real Groq API calls on a fixed episode subset.

    python evaluate_llm.py --per-split 2 --model openai/gpt-oss-20b

Methods on the same subset (seed-0 allocators):
    Safe-Slice (LLM planner)           LLM plans; CVaR allocator acts; verifier repairs (full system)
    abl: LLM planner, no verifier      same, verifier removed
    LLM-only [1],[2] (no verifier)     LLM proposes the allocation itself every 60 min, self-check in prompt
    + all non-LLM methods (cheap) for a like-for-like comparison on these episodes.

LLM responses are cached in results/llm_cache.jsonl, so the script can be resumed.
Every LLM row comes from a real API call (cached calls replay a real earlier response).
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd

from evaluate import TEST_SPLITS, methods_for_seed, split_data, static_methods
from safeslice.agent import GroqLLM, LLMOnlyAgent, LLMPlanner, SafeSliceAgent
from safeslice.common import RESULTS, build_safety, load_env_file, load_splits
from safeslice.env import EnvConfig, Surge
from safeslice.ppo import Policy
from safeslice.common import RUNS
from safeslice.runner import episode_metrics, rollout


def subset(d, surge, idx):
    if surge is None:
        return d[idx], None
    return d[idx], Surge(surge.k[idx], surge.mult[idx], surge.start[idx], surge.length[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=2)
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--only", default=None, help="|-separated method names to run")
    ap.add_argument("--out", default=None, help="output csv name inside results/")
    a = ap.parse_args()
    load_env_file()
    cfg = EnvConfig()
    splits = load_splits()
    fc, ver, det = build_safety(splits, cfg)
    llm = GroqLLM(a.model, cache_path=RESULTS / "llm_cache.jsonl")
    P = {k: Policy.load(RUNS / k / "seed0" / "model.pt", cfg.B) for k in ["ppo_cvar", "ppo_cvar_cons"]}
    pair = {"nominal": P["ppo_cvar"], "conservative": P["ppo_cvar_cons"]}

    llm_methods = {
        "Safe-Slice (LLM planner)": lambda: SafeSliceAgent(pair, ver, copy.deepcopy(det), LLMPlanner(llm, "plan")),
        "abl: LLM planner, no verifier": lambda: SafeSliceAgent(pair, None, copy.deepcopy(det),
                                                                LLMPlanner(llm, "plan"), forecaster=fc),
        "LLM-only [1],[2] (no verifier)": lambda: LLMOnlyAgent(llm),
    }
    keep = [m.strip() for m in a.only.split("|")] if a.only else None
    others = {} if keep and all(k in llm_methods for k in keep) else         {**static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}
    methods = {**llm_methods, **others}
    if keep:
        methods = {k: v for k, v in methods.items() if k in keep}

    rng = np.random.default_rng(2026)
    rows, logs = [], []
    out_csv = RESULTS / (a.out or "llm_episodes.csv")
    for sp in TEST_SPLITS:
        d, surge = split_data(splits, sp)
        idx = np.sort(rng.choice(len(d), a.per_split, replace=False))
        ds, ss = subset(d, surge, idx)
        for name, f in methods.items():
            ctrl = f()
            r = rollout(ctrl, ds, cfg, surge=ss)
            for m in episode_metrics(r, ss):
                m["episode"] = int(idx[m["episode"]])
                rows.append({"method": name, "seed": 0, "split": sp, "llm_model": a.model, **m})
            if hasattr(ctrl, "log"):
                for e in ctrl.log:
                    logs.append({"method": name, "split": sp, **e, "ep": int(idx[e["ep"]])})
            print(f"{name:32s} {sp:15s} viol={r['viol'].any(2).mean():.3f} util={r['util'].mean():.3f} "
                  f"llm_calls={int((r['llm_s'] > 0).sum())} total_api_calls={llm.calls} tokens={llm.tokens}", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    with open(RESULTS / ((a.out or "llm_episodes.csv").replace(".csv", "") + "_decisions.jsonl"), "w", encoding="utf-8") as fh:
        for e in logs:
            fh.write(json.dumps(e, default=float) + "\n")
    print("wrote", out_csv, "API calls this run:", llm.calls, "tokens:", llm.tokens)


if __name__ == "__main__":
    main()
