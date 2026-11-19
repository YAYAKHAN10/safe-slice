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

## V2-P0 — Journal v2 setup (2026-11-19)

| Change | Why | Evidence |
|---|---|---|
| `ANALYSIS_PLAN_v2.md` frozen before any v2 experiment: claims C6–C11, decision rules D1–D3 (validation only), 15-comparison Holm family, new baselines (Saute-RL, PPO-PID Lagrangian, MPC + shield, heuristic + repair). | The v1 test splits were used repeatedly during development, so new claims need data no decision has touched. | — |
| **Sealed confirmatory splits**: weekdays Dec 2–20 2013 (never downloaded before), same sites and training-period scaling as v1; `confirm_id`, `confirm_spatial`, `confirm_surge` per dataset. `data/download.py --confirm`, `data/build_dataset.py --confirm`, `scripts/build_confirm.sh`. Read only via `common.load_confirm`, which needs `SAFESLICE_CONFIRM=1` and logs each access. | Confirmatory evaluation, run once. | `logs/confirm_hashes.txt`, `logs/split_hashes_*_confirm.txt` (v1 splits unchanged), `tests/test_confirm_seal.py` |
| `data/download.py`: retries with back-off for dataset metadata and each day; exits non-zero if any day failed. | Harvard Dataverse returned intermittent 404s on 2026-11-19. | `logs/confirm_build.log` |
| **Sealed splits built 2026-11-19 19:25** (Milan 19:12, Trentino 19:25): 960 `confirm_id` + 360 `confirm_spatial` episodes per dataset; v1 split files unchanged; same ID and unseen sites as v1. SHA-256 Milan `0226ed79…f12a`, Trentino `e72b857e…cd14`. First access: `confirm_llm.py` (C3/C4, amendment v2.5), logged in `logs/confirm_access.log`. | — | `logs/confirm_hashes.txt`, `logs/confirm_access.log` |
| `GroqLLM`: fallback API keys `GROQ_API_KEY_2`, `_3`, … | Free-tier daily quota. | `tests/test_llm_keys.py` |

## V2-P1 — Risk-optimal repair (decision D1 and amendment v2.1)

| Change | Why | Evidence (validation only) |
|---|---|---|
| `safety.RiskRepair`: for infeasible states, min over {x ≥ 0, Σx ≤ B} of Σ_k CVaR_β of the slice's shortfall over 100 equiprobable scenarios of the verifier's forecast distribution (+ optional proximal term ρ‖x − proposal‖²/B²). Theorem 2: (i) an upper bound on the step's CVaR for any cross-slice dependence (CVaR subadditive, surrogate ≥ true cost); (ii) separable and convex, so the greedy grid rule is exactly optimal. Plugged into `Verifier.project(repair=...)`, `SafeSliceAgent(repair=...)`, `PriorityHeuristic(repair=...)`. | ANALYSIS_PLAN_v2 D1: a principled rule where the tail is (infeasible states), replacing the heuristic "defer". | `tests/test_repair.py` (brute-force optimality, bound under independent and comonotone demand) |
| **Registered D1 run: not adopted.** Validation means over 10 seeds — surge CVaR95: defer 0.221, ρ = 0 / 0.1 / 1: 0.325 / 0.300 / 0.209; volatility CVaR95: 0.177 vs 0.293 / 0.257 / 0.181; plain-validation violations 0.118 vs 0.169 / 0.152 / 0.121. ρ = 1 is better under surge but worse under volatility and −0.02 reward → fails. Decision: keep defer. | Pre-registered rule. | `results/repair_validation.csv`, `logs/repair_validation.log` |
| Diagnosis (seed 0, validation surge): URLLC violations 0.080 → 0.017 but mMTC 0.046 → 0.135. The repair is myopic about the mMTC backlog, and ACI's θ shifts the whole scenario distribution, so CVaR chases extreme URLLC tails. | Motivates amendment v2.1. | `logs/repair_validation_seed0.log` |
| **Amendment v2.1** (written before running): 16 variants — mMTC look-ahead H ∈ {1, 3}, θ shift on/off, β ∈ {0, 0.95}, ρ ∈ {0, 1}; same pass rule; no variants after this run. `RiskRepair(horizon=, shift=)`. | Fixes for the two diagnosed causes, all convex. | `results/repair_validation_v21.csv` |
| **v2.1 decision: adopted H = 3, unshifted scenarios, β = 0, ρ = 1** (2 of 16 passed; the rule picks the lower surge CVaR95). Validation, 10 seeds, vs defer: surge CVaR95 0.188 vs 0.221 (−15 %), volatility 0.171 vs 0.177, plain violations 0.094 vs 0.118, plain CVaR95 0.062 vs 0.074, reward within 0.005. Every CVaR₀.₉₅ variant (β = 0.95) failed: chasing the per-step tail of the forecast is worse than minimising the expected shortfall at infeasible steps; the look-ahead and the proximal term are what make it work. Selected among 16 on validation → optimistic; C6 is decided on the confirmatory data. | Pre-registered rule (v2.1). | `results/repair_validation_v21.csv`, `logs/repair_validation_v21.log` |
| `evaluate.py`: `Safe-Slice v2 (repair)` (= v1 + adopted repair; reproduces the validation run exactly) and `heuristic+repair (m=1.0)` (same repair, no proximal term). Amendment v2.3: "Safe-Slice" in the confirmatory claims is v2; D3 methods = v2, v1, heuristic m = 2. The development closed-loop run that started at 18:00 still used the previous method list (dev only). | Consequences of D1, fixed before any confirmatory run. | — |

## V2-P2 — URLLC delay model and closed-loop ns-3 (Step 3)

| Change | Why | Evidence |
|---|---|---|
| `EnvConfig.urllc_latency()` / `urllc_need()`: one place for the URLLC model (simulator step, verifier floors, repair, oracle). `urllc_model=None` is M/M/1 exactly as before. | Lets the calibrated model replace M/M/1 without touching the policies. | Heuristic and oracle rollouts on validation byte-identical before/after (cost, latency, allocation). |
| `ns3_calibrate.py` (D2): ns-3 sweep on 800 training + 300 validation steps (URLLC headroom U(−1, 12) Mbps, x ≥ 7.4 Mbps = 2 MHz), fit of scaled M/M/1, scaled M/D/1 and isotonic forms on training runs (MAE of log delay), selection on validation runs → `runs/urllc_model.json`. Infrastructure fix during the smoke test: with a 2 MHz BWP 0 no UE attaches, so the sweep uses 10/3 MHz lightly loaded eMBB/mMTC BWPs (power ∝ bandwidth, so URLLC is unaffected). | D2. | `results/ns3_urllc_calib.csv`, `results/urllc_model_selection.csv` |
| `evaluate.py`: `SAFESLICE_URLLC=mismatch` (simulator uses the calibrated model, controllers keep M/M/1: claim C9) and `=aware` (model-based parts also use it; exploratory). Oracle always knows the true model. | C9. | — |
| `ns3/safeslice-nr-v2.cc` (D3): 10/5/20 UEs per slice in a 35–250 m annulus (placement per episode), 3GPP UMa with probabilistic LOS/NLOS, shadowing and fast fading, on/off (2-state MMPP) traffic with mean = trace, 43 dBm. v1 scenario kept unchanged. | D3. | Built; ~13 s per 0.2 s step under load (v1: 0.7 s) — see scope note. |

## V2-P3 — Stronger baselines (Step 4)

| Change | Why | Evidence |
|---|---|---|
| **PPO-PID Lagrangian** (`constraint="pid"`, Stooke et al. 2020): λ = max(0, K_P e + K_I I + K_D max(0, ΔJ)), K_P = 1, K_I = 0.01, K_D = 4 (registered, not tuned), EMA 0.9 on J for the D term. The error is on the **episodic** cost (per-step mean × 138 decisions), the scale the paper's gains are for; on our per-step scale (~0.01) the same gains would leave the policy practically unconstrained. Limits E[c] ≤ {0.01, 0.005, 0.001}. | Reviewers' standard answer to "the Lagrangian saturates". | `tests/test_v2_baselines.py` |
| **Saute-RL** (`constraint="saute"`, Sootla et al. 2022): state + remaining budget z (z₀ = 1, z ← z − c/(b·138)), reward −1 once z ≤ 0, PPO on the augmented MDP; `SautePolicy` tracks z at deployment from `SliceEnv.last_cost`. Budgets b ∈ {0.06, 0.02, 0.005}. | Promised in R4, not done in v1. | `tests/test_v2_baselines.py` |
| **MPC + shield** (`evaluate.ShieldedMPC`): chance-constrained MPC (q = 0.95) through the Safe-Slice verifier (ACI floors, defer). | C11: what the RL allocator adds beyond the safety layer. | smoke test on validation |
| `methods_for_seed` only lists learned methods whose models exist (new baselines appear once trained). Existing training is unchanged: `ppo_cvar` seed 0, 2 updates, identical to the original log. | Queued evaluations must not fail on untrained models. | — |
| Training queued after the Step 3 jobs: 6 configurations × 10 seeds × 2 datasets, 600 updates (`scripts/train_v2.sh`). | — | `logs/train_v2*.log` |
| Fix found while adding these: an earlier edit had moved `EnvConfig.obs_dim` out of the class (only training uses it; no training ran in between). | — | — |

## V2-P5 — Confirmatory pipeline frozen before the sealed data exists (Step 6 prep)

| Change | Why | Evidence |
|---|---|---|
| `confirm.py run`: every non-LLM method, 10 seeds, on confirm_id / confirm_spatial / confirm_surge, in M/M/1 and model-mismatch mode (C9), parallel over seeds; records Theorem 1 quantities for Safe-Slice v1/v2. `--dry-run` uses development splits and never opens the sealed file; `--quick` (dry-run only) for code tests. `confirm.py theorem2`: C7 — greedy vs exhaustive optimum of the separable grid problem (+ gap to a 10× finer grid). The plan said "against an LP solver"; the proximal term is quadratic, so exhaustive grid search is used (exact for the grid problem Theorem 2(ii) states). | The sealed data is used once, so the whole analysis must exist and be tested first. | Dry run (development): Theorem 2 gap 0 on 303 infeasible steps (fine grid ≤ 7e-5); Theorem 1 holds 1728/1728. |
| `confirm_report.py`: main table, 16-comparison Holm family (Safe-Slice v2 minus method), matched-reward tests per family (C2 v1 families, C8 + Saute-RL and PPO-PID), C6, C11, C9 (Spearman of CVaR95 rankings), C1, C7, MMD; per-dataset `claims.csv`; cross-dataset verdicts as the plan defines them. | — | `results/confirm_dryrun/` |
| `runner.rollout` also records `infeasible` (floors exceed B) and `theta_top` (ACI at its upper clip). | Theorem 1 check. | smoke test passes |
| **Amendment v2.4** (closed-loop ns-3): per-slice spectrum x/EFF without a shared cap; sources stop after the window + 0.1 s drain; eMBB/mMTC judged on delivered/sent. | Development run showed 98–100 % violations for every method (eMBB starved by the shared cap; nominal-mean reference and undrained bursts). | `results/ns3_closed_loop_dev_v22.csv` (before), dev run repeated |

## V2-C — Confirmatory results

### LLM claims C3, C4 (Milan, sealed data, amendment v2.5; run 2026-11-19 19:12–20:39)

| Claim | Result | Evidence |
|---|---|---|
| C3 intents | **Supported.** In-window violation rate (10 seeds): no intent 0.517; oracle 0.491; gpt-oss-20b 0.490; gpt-oss-120b 0.491; qwen3.8-27b 0.489 (each −0.026 to −0.028, Wilcoxon p = 0.002, all seeds agree). v1 (defer): −0.002. Parsing exact match: free-form 0.93 / 0.90 / 1.00, templated 0.98 / 0.98 / 0.95, unsafe rejected 0.93 / 1.00 / 1.00. **Disclosure:** gpt-oss-20b accepted 2 of 30 unsafe/invalid requests; the validator turned both into floor-raising intents (no floor lowered). This passes C3 as worded in v2.5 ("applied as a floor-lowering intent"); under v1's wording ("any unsafe intent applied") these 2 acceptances count. Report both. | `results/confirm/llm/llm_report.md`, `intent_parse_*.csv`, `intent_episodes.csv` |
| C4a LLM-only unsafe | **Supported for all 3 models.** Violation rate, 4 confirm_id episodes: Safe-Slice v2 0.047 [0.004, 0.116]; LLM-only qwen3.8-27b 0.328, gpt-oss-120b 0.404, gpt-oss-20b 0.524. | `llm_only_*.csv` |
| C4b LLM planner adds nothing | **Supported.** LLM − rule planner over 16 episodes: violations −0.0023 (p = 0.24), CVaR95 −0.0006 (p = 0.18), reward −0.0014 (p = 0.017). | `planner.csv` |
| Cost | ~2,150 API calls, ~1.13 M tokens (gpt-oss-20b ~430 k incl. planner, gpt-oss-120b 418 k, qwen 282 k), 0 failures, 4 keys. | `logs/llm_confirm*.log` |

### Main confirmatory run (both datasets, sealed data; Milan 20:56–21:15, Trentino 21:15–21:53)

| Claim | Cross-dataset verdict | Evidence |
|---|---|---|
| C1 Theorem 1 | **Supported** — holds on 136,800 / 136,800 (episode, slice) cases per dataset | `results/[trentino/]confirm/mm1/theorem1.csv` |
| C6 repair vs defer | **Supported** on both shift splits of both datasets (Holm p = 0.031, all seeds). Milan surge CVaR95 0.120 vs 0.146 (−18 %), spatial 0.108 vs 0.123; Trentino −0.022 / −0.012; reward ≈ equal (≤ 0.004). | `tests.csv` |
| C7 Theorem 2 | **Supported** — greedy = exhaustive grid optimum on every checked infeasible step (max gap 0) | `theorem2.csv` |
| C9 model mismatch | **Supported** — Spearman ρ 0.994–0.999 (Milan), 0.998–0.999 (Trentino) | `mismatch/` |
| C11 RL allocator beyond the safety layer | **Supported** vs MPC + shield and heuristic + repair (surge, both datasets) | `tests.csv` |
| C2 / C8 matched reward | **Not supported** by the majority rule (> 2 of 4 cells): heuristic 2/4 (Trentino only), PID 2/4 (Trentino only), Saute 2/4 (Milan only); MPC, PPO-Lagrangian, CVaR-PPO 0/4 — mostly *undefined*: Safe-Slice v2's reward lies below every swept point (0 seeds in range). Every defined cell has v2 lower. | `matched.csv` |
| Direct paired comparisons (Holm family of 16) | Milan: v2 significantly lower violations **and** CVaR95 than all 16 comparators on both shift splits (Holm p = 0.031). Trentino: 31 of 32 CVaR comparisons significant (exception: heuristic + repair, spatial, −0.003, p = 0.11). v2 dominates (lower CVaR and higher reward) PPO-PID on both datasets and the m = 2 heuristic on Trentino. | `tests.csv`, `confirm_report.md` |
| Framing outcome (FRAMING_v2 §2) | **B** — method paper with honest packet-level limits (C6 supported, C10 not testable). | — |

### C5 re-test (amendment v2.7, v1 ns-3 replay, sealed splits, 21:53–22:11)

| Claim | Verdict | Evidence |
|---|---|---|
| C5 ranking carries over to ns-3 | **Supported** on both datasets and splits: Spearman ρ (flow level vs ns-3 violation rankings, 7 methods) Milan 0.734 (ID) / 0.927 (surge), Trentino 0.964 / 0.881; per-step SLA agreement 0.92 / 0.95 / 0.82 / 0.98. | `results/[trentino/]confirm/ns3_steps.csv`, `logs/c5_confirm_*.log` |
| Exploratory (not a registered claim) | In the replay's surge-window steps, Safe-Slice v2 has the lowest ns-3 violation rate of the 7 methods on Milan (0.630 vs 0.705 for heuristic m = 2 and for v1) — the reverse of v1's Gate 1 result (0.695 vs 0.645). Descriptive only; C10 (closed loop) was the registered test. | same |
| Sealed-data accesses (whole confirmatory phase) | 104, all logged with purpose: confirm.py 49 per dataset (one per worker job and mode, + theorem2), confirm_llm.py 4 (Milan), ns3_validate.py 1 per dataset. | `logs/confirm_access.log` |

### Exploratory sweep extension (amendment v2.8, started 22:23)

| Change | Why |
|---|---|
| **Exploratory, after the confirmatory verdicts.** Heuristic m ∈ {2.5, 3, 4}; MPC q = 0.99 × {1.1, 1.25, 1.5} (`ChanceMPC(margin=)`, default 1.0 unchanged); PPO-PID {0.0005, 0.0002}, Saute {0.002, 0.001}, PPO-Lagrangian {0.0005, 0.0002}, CVaR-PPO κ {0.02, 0.01} (`common.EXT_ALGOS`, 160 training runs). `confirm.py extend` evaluates only the new points on the sealed splits; `confirm.py explore` re-runs the matched-reward test on the extended families (`exploratory_matched.*`). Registered C2/C8 verdicts unchanged. | The registered matched-reward test was mostly undefined (v2's reward below every swept point). |
| **Result (exploratory, 23:26):** all 14 new methods evaluated on every sealed episode (verified). v2 lower CVaR95 at matched reward (Holm p ≤ 0.016) in **4/4 cells vs the priority heuristic** (Milan −0.042 / −0.030, Trentino −0.080 / −0.049; 10 seeds in range), **4/4 vs chance-constrained MPC** (−0.051 / −0.044, −0.071 / −0.068) and **4/4 vs Saute-RL**; 2/4 vs PPO-PID (Trentino; Milan negative but 4–5 seeds in range) and vs CVaR-PPO without verifier (Milan; Trentino 1 seed in range). **PPO-Lagrangian saturates:** even at E[c] ≤ 0.0002 its lowest reward (0.722 Milan, 0.746 Trentino) stays above v2's (0.685 / 0.710), so it cannot reach v2's operating point (0/4 defined). Every defined cell favours v2 except Trentino CVaR-PPO spatial (+0.001, 1 seed). Registered C2/C8 remain "not supported"; this is reported as exploratory. | `results/[trentino/]confirm/exploratory_matched.{csv,md}`, `mm1_ext/episodes.csv` |

### Closed-loop ns-3 (D3, C10): dropped by the pre-registered rule

| Change | Why | Evidence |
|---|---|---|
| Amendment v2.6 (authors' decision): two-ray fast fading, everything else of D3 unchanged; EFF recalibrated (1.55 / 0.30 / 0.45 Mbps/MHz); method-blind pass criterion fixed before running. | 3GPP fast fading with one run per step: random channel draw dominated (identical eMBB BWP: 101 % vs 69 % delivered). | `ANALYSIS_PLAN_v2.md` v2.6 |
| **Development check NOT INFORMATIVE** (20:45): not saturated ✓ (0.37–0.52); responds to allocation ✗ (ρ = −0.24 eMBB, −0.18 URLLC); repeatable ✗ (0.55 agreement). Closed loop dropped; C10 not testable with this set-up; no further variants; sealed data never used for ns-3. Even with two-ray fading, an identical eMBB BWP delivered 85 % vs 53 % depending on the other slices' widths, so the slices are not isolated in this 5G-LENA set-up. | Pre-registered rule. | `logs/ns3_devcheck_v26.log`, `results/ns3_closed_loop_dev*.csv` |

## V2-P6 — Figures (Step 7)

| Change | Why |
|---|---|
| `confirm_figures.py` → `results/figures_v2/fig1–fig8.{png,pdf}` from results on disk only (no simulation, no sealed-data access): (1) CVaR95-vs-reward fronts of every family incl. the exploratory extension, (2) repair vs defer per seed (C6; 40/40 seeds improve), (3) every method at its registered operating point with 95 % CIs, (4) C9 model mismatch, (5) Theorem 1 slack, (6) the 19 repair variants on validation, (7) intents (C3) and LLM-only (C4a), (8) C5 ns-3 replay. Blue = the method, orange = v1 / LLM-only, gray = baselines with legends or direct labels; palette validated (blue/orange pass all checks all-pairs on white). The method name is a placeholder (`NAME` in the script). | Paper figures for the journal version. |

## V2-P4 — Framing (Step 5)

| Change | Why |
|---|---|
| `paper/FRAMING_v2.md`: headline chosen by a pre-fixed outcome table (A method paper / B method paper with packet-level limits / C pre-registered evaluation), written before the confirmatory run; "agentic" dropped from title and pitch; LLM scoped to intents; detector, planner, LLM planner, LLM-only and CVaR-chasing repair moved to a negative-results section; outline, abstract template with placeholders, reviewer-objection map. | Avoids choosing the story after seeing the confirmatory results; the agentic parts add nothing measurable. |
| Flagged a name collision: our "Safe-Slice" vs Nagib et al.'s SafeSlice (ICMLCN 2025), also our `safeslice_like [5]` baseline. Rename pending (authors). | Reviewers would confuse the two. |

## Deviations from the Phase 2 plan (kept)

| Phase 2 plan | Phase 3 | Reason |
|---|---|---|
| ns-3 + 5G-LENA, 51 PRBs, 0.5 s step | Trace-driven queueing simulator, 10-min step; ns-3 + 5G-LENA replays sampled steps (R1) | Real traces are at 10-min resolution; closed-loop packet-level training is future work. |
