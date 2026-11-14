# Phase 3 changes

## ▶ Status / resume here (2026-11-14)

| Milestone | Status |
|---|---|
| M0 setup, M1 data/env, M2 verifier, M3 allocators, M4 baselines, M5 stats/figures | ✅ done and checked |
| M6 LLM (planner on 16 episodes, LLM-only on 1 ID episode) | ✅ done and checked: 317 calls, 0 invalid, 205k tokens |
| M7 Phase 3 report (`paper/safeslice_phase3.tex`, IEEE, 8 pages, all 7 deliverables) and README update | ✅ done |

All LLM results replay from `results/llm_cache.jsonl` without an API key (`GROQ_API_KEY= python evaluate_llm.py ...`).

**Main results so far** (test splits, 10 seeds, Holm-corrected Wilcoxon; full tables in `results/summary.md`):
* Safe-Slice reaches the best tail-risk front: surge CVaR95 0.136 vs 0.155 for the heuristic at similar reward and for the old "shrink" verifier (−12%, p = 0.020, all 10 seeds agree); busier unseen sites 0.118 vs 0.130.
* Against its own allocator without verifier: fewer violations on every split (p = 0.020), tail not worse.
* PPO-Lagrangian (mean-cost) cannot reach these risk-averse operating points; Safe-Slice beats it on violations and CVaR on every split.
* ACI and the shift detector/planner have practically no effect on test (≤ 0.003); the LLM planner equals the rule planner (below).

Changes to the Phase 2 methodology and to the first implementation, and why. Each entry links to
the review finding that motivated it.

## M1 — Data and environment

| Change | Why |
|---|---|
| Capacity `B` 140 → **110 Mbps** (= p95 of training total demand). | At 140, total demand exceeded capacity on 0.3% of test steps, so the problem was forecasting, not slicing. At 110 an oracle with perfect forecasts still fails on 1.6% of training steps and the verifier floors exceed capacity on 14.5%, so contention is real. Chosen from training data only. |
| Spatial-shift sites keep their real load (scaled with the mean ID provisioning instead of their own history), and are drawn from unseen sites at **1.2–1.5×** the mean ID training load (was: top 5%). | Per-site rescaling cancelled the shift: every method scored about 0.2% violations on the "hot" sites. Unseen sites have no history, so standard provisioning is the realistic choice. Without rescaling, the top-5% sites are 5.6–11× the ID load (always overloaded), so a moderate band was chosen from training-period load only. Train/val/ID-test/holiday splits are byte-identical to before (`logs/split_hashes_*.txt`). |
| Oracle lower bounds per split (violation rate): ID 3.1%, holidays 1.4%, busier unseen sites 21.6%, surge 12.1%. | Shows each split's difficulty: holidays are a real but *easier* shift; the spatial split is a real overload. | |
| Old B = 140 results moved to `results/archive_b140/`. | They no longer match the environment. | |
| Added an **oracle** reference (true demand of each step, exact SLA reservation). | Separates unavoidable violations (demand above capacity) from controller errors, and gives the reward upper bound. |
| LLM prompts take `B` from the config; the LLM cache key now includes the system prompt. | The prompts hard-coded 140 Mbps, and a changed prompt could silently replay a stale cached answer. |

## M2 — Safety layer (verifier)

| Change | Why | Evidence (validation data only, `validate_shield.py`) |
|---|---|---|
| **Adaptive conformal (ACI) floors**: per episode and slice, a log offset θ += γ(miss − α), α = 0.03, γ = 0.05. | A fixed forecast is only calibrated on training-like traffic. ACI keeps the long-run miss rate near α for any demand sequence, which gives the verifier a guarantee under shift (RG1, RG3). | Volatility shift: violations 54.2% → 42.7%, CVaR95 0.244 → 0.229, reward −2.5 points. Normal days: miss rate stays ≈3% per slice. γ chosen by a fixed rule (lowest CVaR under volatility, ≤ +1 point violations on normal days). |
| **Infeasible repair**: when the floors exceed B, every margin is shrunk by the same fraction towards the point (median) forecast. URLLC-first is kept only if even the point forecast does not fit. | The Phase 2 rule (URLLC floor kept whole, rest pro rata) concentrated shortfall and made the surge tail worse than the allocator alone. | Validation surges: CVaR95 0.354 → 0.270, CVaR99 0.504 → 0.389, reward 0.729 → 0.744. |
| Note: a pure **level** shift is already tracked by the one-step forecast (misses only at onset). ACI matters for **volatility** shift. | Found while writing the unit test; it shapes how results are interpreted. | `tests/test_safety.py::test_aci_restores_coverage_under_shift` |

## M3 — Allocators

| Change | Why | Evidence |
|---|---|---|
| **10 seeds** per configuration (was 5). | With 5 seeds a two-sided Wilcoxon test cannot go below p = 0.0625, so the Phase 2 test plan was impossible. | — |
| **Limit sweeps**: PPO-Lagrangian E[c] ≤ {0.02, 0.01, 0.005, 0.001}; CVaR-PPO κ ≤ {0.2, 0.15, 0.12, 0.06, 0.035}. | Comparing at equal reward needs each family to span loose → tight. At B = 110 the original tight limits are unreachable (multiplier saturates, policies nearly identical), so looser limits were added. | Validation: κ = 0.02…0.09 gave CVaR95 0.073–0.077 (indistinguishable). |
| **Tried and dropped: shield-aware training** (verifier inside the training loop). | The shield lifts any under-reservation to the floor, so the policy gets no gradient against it: exploration noise stayed high (std 0.40 vs 0.15) and the result equalled the heuristic. Reported as a negative result; the allocator is trained without the verifier and the verifier is applied at deployment. | Validation CVaR95: shield-trained 0.091 vs CVaR-PPO 0.075 vs heuristic 0.092. |
| Safe-Slice keeps the Phase 2 operating point (nominal κ = 0.06, conservative κ = 0.035). | No re-tuning of the proposed method after seeing results. | — |

## M4/M5 — Baselines, evaluation and statistics

| Change | Why |
|---|---|
| Baselines: equal split, proportional, priority heuristic (margin sweep 1.0–2.0), oracle, PPO, PPO-Lagrangian (4 limits), CVaR-PPO (5 limits), SafeSlice-like [5]. Ablations: no verifier, fixed shield (no ACI), no detector/planner, average-cost allocator. | Each constrained family is swept so every method can be compared at equal reward (Pareto plots, `results/figures/pareto.png`). |
| Statistics over seeds (the unit of replication): 95% t-intervals; paired Wilcoxon signed-rank; Holm correction within each split and metric over the 9 planned comparisons; rank-biserial effect size; matched-reward interpolation along each family. | The earlier bootstrap over episodes was pseudo-replication (narrow CIs). Holm over all 88 method×split pairs made significance impossible (min p 0.17), so the family is the planned comparisons. |
| Utilisation replaced by best-effort share and reward in the tables. | Utilisation was identical (0.435–0.437) for all reasonable methods. |
| Shift severity (squared MMD between demand distributions) reported with the degradation table. | Phase 2 Step 9. |

## M5b — Verifier defers to the allocator when its floors do not fit (disclosed post-test change)

**Disclosure.** This change was motivated by the first M5 test results: with the "shrink" rule,
the verifier pulled Safe-Slice onto the heuristic curve and worsened the tail under overload
(surge CVaR95 0.155 vs 0.137 for its own allocator, Holm p = 0.023). To avoid tuning on test data,
the decision rule was fixed *before* running and evaluated on validation only
(`validate_shield.py`, part 2): adopt "defer" if it lowers mean CVaR95 under both validation
surge and validation volatility and raises the plain-validation violation rate by ≤ 1 point. The
test splits were then re-run once.

| Change | Why | Evidence (validation, 10 seeds) |
|---|---|---|
| When the floors exceed capacity, the verifier keeps the allocator's proposal (capacity-scaled) instead of shrinking margins. The heuristic (no proposal) still uses shrinking. | The verifier's guarantee only exists when its floors fit; in infeasible states the CVaR allocator's learned trade-off between slices is better than forecast floors. | CVaR95 surge 0.268 → 0.221, volatility 0.227 → 0.177, normal 0.083 → 0.074; violations not higher; reward ±0.01. |
| Ablation "shrink instead of defer" added. | Phase 2 A5 (repair type). | — |

## M6 — LLM in the loop

| Change | Why |
|---|---|
| LLM-only baseline decides **every 10 min** (was: held for 60 min). | Same cadence as every other method; the 60-min hold made the baseline look worse than an LLM controller needs to be. |
| Fixed episode order per split; smaller runs use a subset of larger ones; results merge into `results/llm_episodes.csv`. | Lets the LLM experiments run in parts within the free-tier quota and stay paired with the non-LLM methods. |
| Scope: Safe-Slice (LLM planner) on 4 episodes × 4 splits, LLM-only on 1 ID episode, seed 0, `openai/gpt-oss-20b` (Groq free tier: 200k tokens/day). The "LLM planner without verifier" ablation is not re-run. | Quota. The verifier's effect is already measured over 10 seeds with the rule planner. LLM results are indicative, not statistically strong. |
| The planner's system prompt and the LLM cache key include B; the old B = 140 cache is archived. | Old answers would be for a different capacity. |

**Planner results** (seed 0, the same 16 episodes for every method, `openai/gpt-oss-20b`): LLM planner minus rule
planner — violations +0.005 (Wilcoxon p = 0.063), CVaR95 −0.0001 (p = 0.43), reward −0.0003 (p = 0.98). The LLM
planner matches the 3-line rule planner but adds no measurable value, at ~11 calls per episode-day. 179 calls,
0 invalid outputs; latency median 0.61 s, p95 1.02 s, max 2.2 s (control step 600 s).

**LLM-only results** (1 ID episode, 138 calls, all methods in the same batch): violations 0.558, CVaR95 0.237, reward
0.737 — close to unconstrained PPO (0.761 / 0.211 / 0.742). Safe-Slice (rule planner) on the same episode: 0.036 / 0.026 /
0.642; heuristic m = 1.0: 0.109 / 0.050 / 0.701. The LLM sizes each slice near its recent average demand ("eMBB 95% of
avg demand") with no headroom for the next step, so the self-check in the prompt does not prevent violations. One
episode: indicative only. Over both runs, 317 calls, 0 invalid; API latency median 0.70 s, p95 1.15 s.

| Fix found in the M6 check | Why |
|---|---|
| Decision time counts only the API latency, not the free-tier pacing wait (`GroqLLM.busy` is subtracted from the step's compute time). | The 5 s pacing sleep was being counted as decision time (LLM-only p50 5.0 s instead of 0.78 s). |
| LLM results are stored per (method, split, episode, batch) and compared only within one batch. | `SliceEnv` draws noise for the whole batch, so the same episode gets different noise in a 1-episode and a 4-episode run. The 1-episode LLM-only run had overwritten the 4-episode baseline rows (planner comparison shifted from +0.0050 to +0.0041). The LLM subsets therefore do not reproduce the 10-seed tables' per-episode values; comparisons are within each subset. |

## Deviations from the Phase 2 plan (kept)

| Phase 2 plan | Phase 3 | Reason |
|---|---|---|
| ns-3 + 5G-LENA, 51 PRBs, 0.5 s step | Trace-driven queueing simulator, 10-min step | Real traces are at 10-min resolution. A packet-level port is future work. |
