"""Evaluate the LLM-based controllers with real Groq API calls on a fixed episode subset.

    python evaluate_llm.py --per-split 4 --only "Safe-Slice (LLM planner)"
    python evaluate_llm.py --per-split 1 --splits id_test --only "LLM-only [1],[2] (no verifier)"

Methods (seed-0 allocators), all on the same episodes of each split:
    Safe-Slice (LLM planner)           LLM plans; CVaR allocator acts; verifier repairs (full system)
    abl: LLM planner, no verifier      same, verifier removed
    LLM-only [1],[2] (no verifier)     LLM writes the allocation itself every 10 min, self-check in prompt
    + all non-LLM methods (cheap) for a paired comparison on the same episodes.

Each split has a fixed episode order, so a smaller --per-split uses a subset of a larger one. The
measurement noise depends on the batch (SliceEnv draws it for all episodes of a rollout at once), so
rows store the batch size and methods are only compared within the same batch.
Results are merged into results/llm_episodes.csv (rows of re-run method/split/episode are replaced).
LLM responses are cached in results/llm_cache.jsonl, so an interrupted run resumes without new calls.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd

from evaluate import TEST_SPLITS, methods_for_seed, split_data, static_methods
from safeslice.agent import GroqLLM, LLMOnlyAgent, LLMPlanner, SafeSliceAgent
from safeslice.common import RESULTS, RUNS, build_safety, env_config, load_env_file, load_splits
from safeslice.env import Surge
from safeslice.ppo import Policy
from safeslice.runner import episode_metrics, rollout

OUT, DEC = RESULTS / "llm_episodes.csv", RESULTS / "llm_episodes_decisions.jsonl"


def subset(d, surge, idx):
    if surge is None:
        return d[idx], None
    return d[idx], Surge(surge.k[idx], surge.mult[idx], surge.start[idx], surge.length[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=4)
    ap.add_argument("--splits", default=",".join(TEST_SPLITS))
    ap.add_argument("--model", default="openai/gpt-oss-20b")
    ap.add_argument("--only", default=None, help="|-separated LLM method names (non-LLM methods always run)")
    ap.add_argument("--min-interval", type=float, default=5.0, help="seconds between API calls (free tier: 8k tokens/min)")
    a = ap.parse_args()
    load_env_file()
    splits = load_splits()
    cfg = env_config(splits)
    fc, ver, det = build_safety(splits, cfg)
    llm = GroqLLM(a.model, cache_path=RESULTS / "llm_cache.jsonl", min_interval=a.min_interval)
    P = {k: Policy.load(RUNS / k / "seed0" / "model.pt", cfg.B) for k in ["ppo_cvar", "ppo_cvar_cons"]}
    pair = {"nominal": P["ppo_cvar"], "conservative": P["ppo_cvar_cons"]}
    llm_methods = {
        "Safe-Slice (LLM planner)": lambda: SafeSliceAgent(pair, ver, copy.deepcopy(det), LLMPlanner(llm, "plan")),
        "abl: LLM planner, no verifier": lambda: SafeSliceAgent(pair, None, copy.deepcopy(det),
                                                                LLMPlanner(llm, "plan"), forecaster=fc),
        "LLM-only [1],[2] (no verifier)": lambda: LLMOnlyAgent(llm),
    }
    if a.only:
        llm_methods = {k: v for k, v in llm_methods.items() if k in [m.strip() for m in a.only.split("|")]}
    methods = {**llm_methods, **static_methods(cfg, ver), **methods_for_seed(0, cfg, fc, ver, det)}

    rows, logs, done = [], [], set()
    for sp in a.splits.split(","):
        d, surge = split_data(splits, sp)
        order = np.random.default_rng(2026 + TEST_SPLITS.index(sp)).permutation(len(d))
        idx = np.sort(order[:a.per_split])
        ds, ss = subset(d, surge, idx)
        for name, f in methods.items():
            ctrl = f()
            r = rollout(ctrl, ds, cfg, surge=ss)
            for m in episode_metrics(r, ss):
                m["episode"] = int(idx[m["episode"]])
                rows.append({"method": name, "seed": 0, "split": sp, "llm_model": a.model, "batch": a.per_split, **m})
                done.add((name, sp, m["episode"], a.per_split))
            for e in getattr(ctrl, "log", []):
                logs.append({"method": name, "split": sp, "batch": a.per_split, **e, "ep": int(idx[e["ep"]])})
            if name in llm_methods:
                print(f"{name:32s} {sp:15s} viol={r['viol'].any(2).mean():.3f} reward={r['reward'].mean():.3f} "
                      f"llm_calls={int((r['llm_s'] > 0).sum())} api_calls={llm.calls} tokens={llm.tokens}", flush=True)

    # merge: rows of the (method, split, episode, batch) run now replace any earlier rows
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUT) if OUT.exists() else new.iloc[:0]
    old = old[old.columns.intersection(new.columns)] if "batch" in old else new.iloc[:0]  # pre-batch rows are dropped
    keep = ~old.set_index(["method", "split", "episode", "batch"]).index.isin(list(done))
    pd.concat([old[keep], new]).to_csv(OUT, index=False)
    prev = [json.loads(l) for l in DEC.read_text(encoding="utf-8").splitlines() if l.strip()] if DEC.exists() else []
    with open(DEC, "w", encoding="utf-8") as fh:
        for e in [e for e in prev if (e["method"], e["split"], e["ep"], e.get("batch")) not in done] + logs:
            fh.write(json.dumps(e, default=float) + "\n")
    print("wrote", OUT, "API calls this run:", llm.calls, "tokens:", llm.tokens)


if __name__ == "__main__":
    main()
