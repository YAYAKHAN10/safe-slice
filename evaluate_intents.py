"""Operator intents -> verifier constraints: parsing accuracy and closed-loop effect.

    python evaluate_intents.py                                   # oracle + regex parsers
    python evaluate_intents.py --models openai/gpt-oss-20b,...   # + LLM parsers (cached in results/llm_cache.jsonl)

Benchmark (safeslice/intent.py): one templated intent per surge episode (the first --n episodes of
the surge split; truth = the surge as an operator would state it), 30 hand-written free-form
intents and 30 unsafe or invalid requests (truth = reject).
Closed loop: Safe-Slice (rule planner) on the same surge episodes, all 10 seeds, with no intent,
the true intents (oracle), each parser's intents (forecast floors only, the validated default), and
the true intents with the opt-in priority mode (validate_shield.py intent).
Writes results/intent_parse.csv and results/intent_episodes.csv.
"""
from __future__ import annotations

import argparse
import copy

import pandas as pd

from evaluate import split_data
from evaluate_llm import subset
from safeslice.agent import GroqLLM, RulePlanner, SafeSliceAgent
from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, env_config, load_env_file, load_splits
from safeslice.intent import LLMIntentParser, as_json, benchmark, regex_parse, score
from safeslice.ppo import Policy
from safeslice.runner import episode_metrics, rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160, help="surge episodes with a templated intent")
    ap.add_argument("--models", default="", help="comma-separated Groq models used as intent parsers")
    ap.add_argument("--min-interval", type=float, default=3.0, help="seconds between API calls (free tier: 8k tokens/min)")
    ap.add_argument("--parse-only", action="store_true", help="only fill the LLM cache (run one process per model)")
    a = ap.parse_args()
    load_env_file()
    splits = load_splits()
    cfg = env_config(splits)
    fc, ver, det = build_safety(splits, cfg)
    d, surge = split_data(splits, "surge")
    ds, ss = subset(d, surge, slice(0, a.n))
    items = benchmark(ss, a.n)

    parsers = {"oracle": lambda it: (it["truth"], as_json(it["truth"]), 0.0),
               "regex": lambda it: (p := regex_parse(it["text"]), as_json(p), 0.0)}
    for m in filter(None, a.models.split(",")):
        llm = LLMIntentParser(GroqLLM(m, cache_path=RESULTS / "llm_cache.jsonl", min_interval=a.min_interval))
        parsers[f"LLM {m.split('/')[-1]}"] = lambda it, llm=llm: llm(it["text"])

    rows, pred = [], {}
    for name, parse in parsers.items():
        pred[name] = []
        for it in items:
            p, raw, lat = parse(it)
            rows.append({"parser": name, "kind": it["kind"], "text": it["text"], "out": raw, "latency_s": lat,
                         **score(p, it["truth"])})
            if it["ep"] >= 0:
                pred[name].append(p)
        df = pd.DataFrame([r for r in rows if r["parser"] == name])
        print(f"{name:24s}", df.groupby("kind")["exact"].mean().round(3).to_dict(), flush=True)
    RESULTS.mkdir(exist_ok=True)
    if a.parse_only:
        return
    pd.DataFrame(rows).to_csv(RESULTS / "intent_parse.csv", index=False)

    eps = []
    for seed in SEEDS:
        pair = {k: Policy.load(RUNS / al / f"seed{seed}" / "model.pt", cfg.B)
                for k, al in [("nominal", "ppo_cvar"), ("conservative", "ppo_cvar_cons")]}
        runs = {"no intent": {}, **{n: {"intents": p} for n, p in pred.items()},
                "oracle + priority": {"intents": pred["oracle"], "intent_priority": True}}
        for name, kw in runs.items():
            agent = SafeSliceAgent(pair, ver, copy.deepcopy(det), RulePlanner(), forecaster=fc, **kw)
            for m in episode_metrics(rollout(agent, ds, cfg, surge=ss), ss):
                eps.append({"method": name, "seed": seed, **m})
        print(f"seed {seed} done", flush=True)
    pd.DataFrame(eps).to_csv(RESULTS / "intent_episodes.csv", index=False)
    print("wrote", RESULTS / "intent_parse.csv", RESULTS / "intent_episodes.csv")


if __name__ == "__main__":
    main()
