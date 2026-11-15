# Phase 3 changes

## ▶ Status / resume here (2026-11-14)

| Milestone | Status |
|---|---|
| M0 setup, M1 data/env, M2 verifier, M3 allocators, M4 baselines, M5 stats/figures | ✅ done and checked |
| M6 LLM (planner on 16 episodes, LLM-only on 1 ID episode) | ✅ done and checked: 317 calls, 0 invalid, 205k tokens |
| M7 Phase 3 report (`paper/safeslice_phase3.tex`, IEEE, 8 pages, all 7 deliverables) and README update | ✅ done |
| **Journal track** (plan: R0 → R2 → R3 → R4 → R5 → R1 → R6 → R7 → R8; analysis frozen in `ANALYSIS_PLAN.md`) | |
| R0 positioning, frozen analysis plan, cleanup | ✅ done |
| R2 second dataset (Trentino) | ✅ done (CESNET not added: different traffic semantics, no time today) |
| R3 verifier theorem + operator intents | ✅ done |
| R4 stronger baselines | ✅ chance-constrained MPC done; Saute-RL not done |
| R5 LLM intent study (3 models, free tier) | ✅ done |
| R1 ns-3 + 5G-LENA packet-level check | ✅ done (Gate 1 not met → evaluation framing) |
| R6 sensitivity | ✅ done |
| R7 journal paper | ✅ IEEEtran journal, new sections; Dockerfile/CITATION not added |
| R8 submission package | not started |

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

## R0 — Positioning, frozen analysis plan, cleanup

| Change | Why |
|---|---|
| `ANALYSIS_PLAN.md`: claims C1–C5, what would disprove each one, metrics, tests and operating points, frozen before R1–R6. | So the journal-track experiments cannot be tuned on test data (the M5b disclosure must not happen again). |
| Removed dead code: `SliceGymEnv` and the `gymnasium` dependency, the `util` metric (dropped from the tables in M5), `_fmt`, `CostModelShield.n_repaired`, and the superseded `report/` (docx + Node build). | Never used. Results are identical: max abs difference 0 over all 191,160 episode rows and the pooled metrics; only wall-clock timing columns differ. |
| `tests/test_smoke.py`: every evaluated method, including both LLM methods with an offline stub LLM, runs 2 episodes on every test split. | The regression gate for every later milestone. |
| Paper: related work for 2023–2026 (intent contracts with LLMs, CAIF and ORION; conformal reliability guarantees for URLLC scheduling and Lyapunov resource allocation). | They narrow RG1 and RG3: intents are validated for translation accuracy only, and conformal guarantees assume a fixed traffic model. |
| ns-3.48 + 5G-LENA v5.1 built outside the repo (`../ns3/ns-3-dev`, optimized build, nr module only, ≈130 MB). | Prepares R1. On macOS with Command Line Tools, configure needs `CXXFLAGS="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"` (the CLT's own libc++ headers are incomplete). |

## R2 — Second dataset (Trentino)

| Change | Why | Evidence |
|---|---|---|
| `SAFESLICE_DATASET=<name>` selects the dataset; Milan keeps its original paths, other datasets use `runs/<name>/`, `results/<name>/`, `data/processed/<name>.npz`. `data/download_milan.py` → `data/download.py` (Milan + Trentino). `build_dataset.py` takes the grid per dataset (Milan 4×4 blocks of 235 m cells; Trentino 1 km² cells, one site each). | Same pipeline for every dataset, with no flags threaded through every script. | Milan splits rebuilt byte-identical (array equality and `slices.json` identical). |
| `common.env_config(splits)`: B = ceil(p95 of training total demand). | The B = 110 rule (p95, chosen on training data) applied unchanged to each dataset. | Milan: ceil(109.4) = 110 (unchanged). Trentino: 112. |
| Trentino: 6259 active cells; all 11 learned families × 10 seeds retrained; nothing tuned on Trentino. | Second region (rural/alpine) and a real, extreme holiday shift (tourism: mean load 2.8×). | Safe-Slice vs heuristic m = 2: fewer violations, lower CVaR **and** higher reward on ID, unseen sites, surge (Holm p = 0.022 each; surge CVaR 0.198 vs 0.251). Worse under holidays (+0.040 CVaR, p = 0.022). `results/trentino/summary.md` |

## R3 — Verifier guarantee and operator intents

| Change | Why | Evidence |
|---|---|---|
| **Theorem 1** (paper, Section II): per episode and slice, violation rate ≤ α + ρ + (θ_max/γ + 1)/T for any demand sequence on which the ACI upper clip is inactive (ρ = fraction of steps whose floors exceed B). | Turns "ACI keeps the miss rate near α" into a stated, checkable guarantee, and names what the verifier cannot guarantee (ρ, a capacity property). | `tests/test_safety.py::test_violation_bound_theorem`: holds on 60 adversarial sequences × 3 slices (mean violation 0.15 vs bound 0.42, ρ = 0.10). Finite-horizon term at T = 138 is 0.30 (loose per day, O(1/T)). |
| **Intents** (`safeslice/intent.py`): (slice, window, load ≥ 1) → in the window the verifier uses max(upper forecast, load × demand at window start). A validator rejects malformed, weakening or unsafe requests. | Gives the LLM a task that needs language. Intents can only raise floors, so Theorem 1 holds for any parser output. | — |
| Benchmark of 220 requests: 160 templated (one per surge episode, truth = the rounded surge), 30 hand-written free-form, 30 unsafe/invalid. Parsers: regex baseline (written once, not tuned), oracle, 3 LLMs. | Separates "LLM needed" (free-form) from "keyword parser suffices" (templated). | `results/intent_parse.csv` |
| **Opt-in priority mode** (intended slice keeps its floor when floors do not fit), tested on validation surges with a rule fixed before running (adopt if the surged-slice violations fall and any-slice violations rise ≤ 1 point). **Not adopted.** | The first test run showed intents as floors alone barely help (0.503 → 0.501): during surges floors exceed B and the verifier defers. Disclosed: the idea came from that test result; the decision was made on validation only. | Validation: surged slice 0.487 → 0.286, any slice +1.3 points, CVaR95 0.152 → 0.252 → fails. Test (run once, both modes): 0.503 → 0.297, +1.25 points, CVaR95 0.136 → 0.239. `results/intent_mode_validation.csv` |

## R4 — Stronger baselines

| Change | Why | Evidence |
|---|---|---|
| **Chance-constrained MPC** (`baselines.ChanceMPC`) with a gradient-boosted quantile forecaster (`QuantileForecaster`, 7 levels, fit on train once and cached in `runs/quantile_forecaster.pkl`); targets q ∈ {0.8, 0.9, 0.95, 0.99} as a new swept family; `mpc (q=0.95)` added to the planned comparisons. New dependency: scikit-learn. | The first baseline a networking reviewer asks for. | Validation coverage within 2 points of nominal. Test: dominated; Safe-Slice beats `mpc (q=0.95)` on violations and CVaR on every split of both datasets (p = 0.022). Holm family is now 11 comparisons (was 10). |
| Forecasts are memoised per (step, history): demand is exogenous, so the 4 targets share one forecast. | One MPC rollout took ~20 min under load. | Results identical; ~4× faster. |
| **Saute-RL not done.** | Needs a state-augmented policy and 40+ training runs per dataset; no time today. | — |

## R5 — LLM study (free tier, today)

| Change | Why |
|---|---|
| Intent parsing with 3 free Groq models (`gpt-oss-20b`, `gpt-oss-120b`, `qwen/qwen3.8-27b`), 220 requests each, temperature 0, one sample. 660 calls, 0 invalid JSON, 232k tokens (61k–87k per model); all cached (replay with `GROQ_API_KEY=`). | The Groq daily quota is per model, so 3 models fit in one day. Planned 3 samples per request did not fit the quota with the closed-loop runs; reported as 1 sample. |
| Results: free-form exact 0.933 / 0.900 / 1.000 (regex 0.667); templated 0.994 / 0.975 / 0.975 (regex 0.975); unsafe rejected 0.933 / 1.000 / 1.000. | gpt-oss-20b accepted 2 of 30 unsafe/invalid requests; the validator turned both into floor-raising intents (no safety effect). |
| Closed loop with each LLM's intents equals the oracle (all within 0.0001). | Parsing errors are rare and floors-only intents have little effect (R3). |
| The LLM planner and LLM-only runs were not repeated with more seeds or models. | Quota went to the intent study, which is where the LLM can add value. Their M6 results stand, indicative. |

## R1 — Packet-level check in ns-3 + 5G-LENA

| Change | Why | Evidence |
|---|---|---|
| `ns3/safeslice-nr.cc`: one gNB, one BWP per slice sized to its allocation, UDP flows at the step's demand, 0.4 s measured after attach; many steps per process. `ns3_validate.py`: rolls out 6 methods (seed 0) and replays 200 sampled steps per split (ID uniform, surge inside the window) in ns-3 (2400 runs). `runner.rollout` now also records `alloc`, `demand`, `queue`. | Phase 2 promised ns-3; reviewers ask for it. Demand is exogenous, so a replay is exact for the decisions. | Build: `ln -s $PWD/ns3/safeslice-nr.cc ../ns3/ns-3-dev/scratch/ && ./ns3 build safeslice-nr`. |
| Channel: two-ray (FTR) fading, ideal RRC; BWPs ≥ 2 MHz; efficiency calibrated per slice (3.74/3.69/2.93 Mbps/MHz). | With 3GPP fast fading, the same allocation gave 3.5–48 Mbps across RNG runs at 30 m LOS; BWPs < 2 MHz carried nothing. | Six RNG runs of one case give identical results. |
| Results: method ranking identical (Spearman ρ = 1.00 on both splits); per-step SLA agreement 94.2% (eMBB 98.6, URLLC 90.8, mMTC 98.9). ns-3 finds 215 extra URLLC violations: the M/M/1 model is optimistic. | C5 supported (deviation: C5 was stated for CVaR95 rankings; a per-step ns-3 verdict only gives violation rankings). **Gate 1 not met**: in surge windows Safe-Slice's violation rate is not lower than the heuristic's (0.695 vs 0.645, p = 0.031, same direction as the simulator on these steps); CVaR is not measurable per step. The paper is framed as an evaluation paper. | `results/ns3_steps.csv`, `summary.md` |

## R6 — Sensitivity

| Change | Why | Evidence |
|---|---|---|
| `sensitivity.py`: one factor at a time (B ±15%, 1−α, γ, surge strength, noise), Safe-Slice vs its allocator and heuristics m = 1, 2, seeds 0–2. `build_safety` takes `level` and `gamma` (defaults = frozen point). | Shows where the method stops helping. | Surge: Safe-Slice pooled CVaR 12–19% below both heuristics at every setting. ID: no advantage over m = 2 at B = 126.5. α and γ change the tail by ≤ 0.002. `results/sensitivity.csv`, `figures/sensitivity.png` |

## R7 — Paper

`paper/safeslice_phase3.tex` is now IEEEtran journal format: new title and abstract (evaluation framing), Theorem 1 with proof, sections on intents, Trentino, ns-3 and sensitivity, MPC rows in Table III, and the pre-registered claims C1–C5 with their outcomes. The Phase 3 course sections are kept. Not done: a separate 12–14 page rewrite, Dockerfile, CITATION.cff.

## Deviations from the Phase 2 plan (kept)

| Phase 2 plan | Phase 3 | Reason |
|---|---|---|
| ns-3 + 5G-LENA, 51 PRBs, 0.5 s step | Trace-driven queueing simulator, 10-min step; ns-3 + 5G-LENA replays sampled steps (R1) | Real traces are at 10-min resolution; closed-loop packet-level training is future work. |
