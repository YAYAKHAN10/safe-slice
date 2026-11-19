# Analysis plan v2 — journal version (frozen 2026-11-19, before any v2 experiment)

Supersedes nothing in `ANALYSIS_PLAN.md` (v1, frozen 2026-11-15); it adds a confirmatory test set, the new
method and baselines, and the claims they are tested against. Any change after this date is reported as a
deviation in `CHANGES.md` with its date and reason. v1 code and results are tagged `v1-evaluation`.

## 1. Why a confirmatory test set
The v1 test splits (`id_test`, `temporal_shift`, `spatial_shift`, `surge`) were run many times during
development (M5b and R3 are disclosed post-test decisions). From v2 on they are **development test** splits:
they may be used to debug and to report v1-comparable numbers, but no claim below is decided on them.

## 2. Confirmatory data (sealed)
| split | sites | days | episodes per dataset |
|---|---|---|---|
| `confirm_id` | the 64 ID sites of v1 | 15 weekdays, Dec 2–6, 9–13, 16–20 2013 | 960 |
| `confirm_spatial` | the same 24 unseen busier sites as v1 (1.2–1.5× mean ID load) | same | 360 |
| `confirm_surge` | `confirm_id` episodes + `runner.make_surge` (same generator and parameters as v1) | same | 960 |

* Both datasets (Milan, Trentino). Sites, scaling (G, a_s) and B come from the training period only, exactly
  as in v1 (`data/build_dataset.py --confirm`; `scripts/build_confirm.sh` checks the sites are identical and the
  v1 split files unchanged).
* These days were never downloaded before 2026-11-19. They lie 2–4 weeks after training and before Christmas, so
  some natural drift is expected; it is measured (squared MMD to training) and reported, not corrected.
* SHA-256 of each file: `logs/confirm_hashes.txt`. Code can only read them through
  `common.load_confirm(reason)`, which requires `SAFESLICE_CONFIRM=1` and appends every access to
  `logs/confirm_access.log`. The log is published with the paper. Building and hashing are not accesses;
  printing anything beyond episode counts is.
* **Each final configuration is run on the confirmatory splits once.** If a run crashes, it is re-run with
  unchanged code and configuration and the crash is logged.

## 3. What is frozen now
* Safe-Slice v1 operating point (unchanged): CVaR-PPO nominal κ = 0.06, conservative κ = 0.035; ACI α = 0.03,
  γ = 0.05; Page–Hinkley detector as calibrated on validation; rule planner; B = ceil(p95 of training total
  demand) per dataset.
* Trained models: the 220 v1 models (11 configurations × 10 seeds × 2 datasets) are **not retrained**.
* New learned baselines (trained once, 10 seeds, both datasets, 600 updates, same PPO hyper-parameters as v1):
  * Saute-RL, budgets {0.06, 0.02, 0.005} (per-step cost budget, state-augmented policy);
  * PPO-PID Lagrangian (Stooke et al., 2020), limits {0.01, 0.005, 0.001}, K_P = 1, K_I = 0.01, K_D = 4
    (paper defaults; not tuned).
* Fixed non-learned additions: `mpc+shield` = chance-constrained MPC (q = 0.95) followed by the Safe-Slice verifier
  (same ACI floors and infeasible-state rule as Safe-Slice).

## 4. Decisions made on validation data only (rules fixed now)
| ID | Decision | Rule (fixed before running) |
|---|---|---|
| D1 | Adopt **risk-optimal repair** (min weighted CVaR₀.₉₅ of shortfall over the forecaster's quantile scenarios, s.t. Σx ≤ B, optional proximal term to the allocator's proposal) in place of "defer" for infeasible states | Adopt iff, on validation (10 seeds), mean CVaR95 is lower than "defer" under **both** validation surge and validation volatility shift, the plain-validation violation rate rises by ≤ 1 point, and mean reward falls by ≤ 0.01. The proximal weight is chosen from {0, 0.1, 1} by the same rule (lowest validation-surge CVaR95 among those that pass). If none passes, "defer" stays and C6 is reported as not supported. |
| D2 | Calibrated URLLC delay model | Fit only on ns-3 runs of **training-split** steps; candidate forms {M/M/1 with fitted service-rate scale, M/D/1-scaled, monotone isotonic fit}; pick the lowest MAE of log-delay on ns-3 runs of **validation** steps. |
| D3 | Closed-loop ns-3 configuration | Fixed now: one gNB; UEs per slice 10/5/20; 3GPP UMa, LOS/NLOS per 38.901; queue state carried across steps; intra-step traffic an MMPP whose 10-min mean equals the trace; 3 RNG seeds per step; methods: Safe-Slice, cvar_ppo (κ=0.06, no verifier), heuristic m = 1 and m = 2, oracle. Only infrastructure bugs (crashes, wrong units) may be fixed after a run; each fix is logged. |

### Amendment v2.1 (2026-11-19, written before any v2.1 variant was run; confirmatory data still sealed)
**Why.** The D1 quick check (validation, seed 0) showed the registered repair losing to "defer" for every ρ
(validation-surge CVaR95 0.325 / 0.311 / 0.230 for ρ = 0 / 0.1 / 1 vs 0.226). Diagnosis on the same validation
rollouts: URLLC violations 0.080 → 0.017 but mMTC violations 0.046 → 0.135. Two causes: (a) the repair is
myopic, and an mMTC shortfall builds a backlog that violates later steps; (b) during surges ACI raises θ, and
shifting the *whole* scenario distribution by θ makes CVaR₀.₉₅ chase extreme URLLC tails. The registered D1 run
(10 seeds, ρ ∈ {0, 0.1, 1}) is completed and reported unchanged as the registered outcome.

**Variants (fixed now, all convex, so Theorem 2(ii) still applies):**
* mMTC horizon H ∈ {1, 3}: the mMTC term is the mean over h = 1..H of the shortfall of the backlog
  q_h = max(0, q_{h−1} + d − x) (the slice's demand scenario and allocation held for H steps). H = 1 is the
  registered term. Theorem 2(i) then bounds this step's CVaR plus a look-ahead penalty, not this step alone.
* Scenario shift: θ applied to the scenarios (registered) or not (calibrated distribution; θ still sets the floors).
* β ∈ {0 (expected cost), 0.95 (registered)}.
* ρ ∈ {0, 1}.

16 variants × 3 validation cases × 10 seeds, `validate_repair.py --amend`, results in
`results/repair_validation_v21.csv`. **Same pass rule as D1** against "defer"; among passing variants the lowest
validation-surge CVaR95 is adopted. If none passes, "defer" stays and C6 is reported as not supported. No further
variants are tried after this run. Choosing among 16 variants on validation is a selection step; C6 is decided
only on the sealed confirmatory data.

### Amendment v2.2 (2026-11-19, before any closed-loop or calibrated-model run; confirmatory data still sealed)
**D2 implementation.** Sweep of 800 training + 300 validation steps, URLLC headroom U(−1, 12) Mbps, URLLC
allocation ≥ 7.4 Mbps (2 MHz; the fitted model is reported as valid above this). eMBB/mMTC BWPs 10/3 MHz with
light traffic (a 2 MHz BWP 0 lets no UE attach — infrastructure fix found in a smoke test). C9 is evaluated in
**mismatch** mode (simulator = calibrated model, every controller = M/M/1). An **aware** mode (model-based parts
also use the calibrated model, policies not retrained) is run as exploratory and labelled so.

**D3 scope reduced** (the v2 scenario takes ~7–13 s per simulated step, ~20–30× v1; the registered size,
≈ 130k step-simulations, would take ≥ 2.5 days of CPU). Chosen by the authors before any run:
* 40 `confirm_surge` episodes per dataset (Milan and Trentino), drawn with
  `numpy.random.default_rng(2026).choice(960, 40, replace=False)`; every step inside each surge window;
* 1 fading RNG run per step (run 0); measured window 0.2 s per step (was 0.4 s);
* 3 methods, allocator seed 0: Safe-Slice (frozen v1 point), heuristic m = 2, CVaR-PPO κ = 0.06 without verifier.

**Closed loop.** Steps before the window use the flow-level simulator; inside the window every step is
simulated in ns-3 and its outcome feeds back: the mMTC backlog is q′ = min(max(0, q + d₂ − thr₂), q_cap),
and the controller observes the ns-3 violations. BWP widths: x_k / EFF_k with EFF_k measured once for the v2
channel (saturated 10 MHz BWPs, 8 placements, `ns3_closed_loop.py calibrate`), minimum 5 MHz for BWP 0 and 2 MHz
otherwise, scaled down like v1 if the total exceeds B / mean(EFF).

**Per-step outcome in ns-3.** Violations: eMBB thr₀ < 0.95 d₀; URLLC mean delay > 5 ms; mMTC q′ > Q_max.
Shortfalls in [0, 1]: eMBB clip((0.95 d₀ − thr₀)/d₀); URLLC clip(1 − 5 ms / delay) (0 when the SLA holds);
mMTC clip((q′ − Q_max)/(Q_max + d₂)) as in the simulator; cost = the simulator's weights (0.35, 0.45, 0.20).

**C10 test.** Per episode: violation rate and CVaR95 of the per-step cost over its in-window steps;
Safe-Slice vs heuristic m = 2, two-sided Wilcoxon over the 40 paired episodes per dataset (and pooled over
both datasets, 80 pairs). Pooled CVaR95 over all in-window steps with an episode-bootstrap 95 % CI is reported
alongside. Disproved as stated in §5. Development runs for timing and debugging use validation surges only.

### Amendment v2.3 (2026-11-19, after the v2.1 decision; confirmatory data still sealed)
**v2.1 outcome.** Two variants passed (H = 1 and H = 3, both unshifted, β = 0, ρ = 1); the rule adopted the one
with the lower validation-surge CVaR95: **H = 3, unshifted scenarios, β = 0, ρ = 1** (surge CVaR95 0.188 vs 0.221
for defer, volatility 0.171 vs 0.177, plain-validation violations 0.094 vs 0.118, reward −0.0006 / +0.0002 /
−0.0044). With β = 0 the repair minimises the expected shortfall cost of the step (plus the mMTC look-ahead and
the proximal term); Theorem 2(i) then holds with equality up to clipping (expectation is additive), and (ii) is
unchanged. It was selected among 16 variants on validation data, so validation numbers are optimistic.

**Consequences (fixed now):**
* "Safe-Slice" in C2, C6–C11 and the Holm family means **Safe-Slice v2** = the v1 operating point with this repair
  for infeasible states (`evaluate.SAFE_SLICE_V2`). v1 (defer) is the comparison for C6 and the 16th Holm
  comparison ("abl: defer instead of repair").
* `heuristic+repair (m = 1.0)` (C11) uses the same repair without the proximal term (the heuristic has no
  allocator proposal to stay close to).
* **D3 methods:** Safe-Slice v2, Safe-Slice v1 (defer), heuristic m = 2. Safe-Slice v1 replaces CVaR-PPO without
  verifier (same budget: 3 methods), so the closed loop also tests the repair at packet level (C6). C10 =
  Safe-Slice v2 vs heuristic m = 2; v1 vs heuristic m = 2 is reported as well.

### Amendment v2.4 (2026-11-19, after a development closed-loop run on 4 validation surges; confirmatory data still sealed)
**Finding.** In the development run every method violated an SLA on 98–100 % of in-window steps (flow level
on the same episodes: 27 %), almost all eMBB (95–100 %), so the test could not distinguish methods. Two
measurement artifacts of the v2.2 set-up, not properties of the controllers: (a) the shared spectrum cap
B / mean(EFF) with very different efficiencies (2.73 / 0.98 / 3.47 Mbps/MHz) scaled eMBB's spectrum to ~60 % of
its allocation; (b) eMBB and mMTC were judged against the nominal mean demand, while the on/off sources send
±35 % around it in a 0.2 s window, and packets still queued from the last burst at the window's end counted as
lost although they drain within a 10-min step.

**Changes (infrastructure and measurement; decision rules, methods, episodes and tests unchanged):**
* Spectrum per slice = x_k / EFF_k (minimum 5 / 2 / 2 MHz), no shared cap: each slice gets the capacity the
  flow-level model assumes, so ns-3 tests delivery and delay under packet-level dynamics.
* Sources stop at the end of the 0.2 s window; the simulation runs 0.1 s longer (drain), and ns-3 also reports
  the bytes actually sent in the window.
* eMBB: violated if delivered / sent < 0.95; shortfall clip(0.95 − delivered/sent). mMTC: backlog
  q′ = min((q + d₂)(1 − delivered/sent), q_cap), violated if q′ > Q_max, shortfall as before. URLLC unchanged
  (mean delay > 5 ms; delay now includes queueing that drains after the window).
* Transmit power per MHz fixed at the calibration's density (43 dBm over 30 MHz) instead of 43 dBm split over the
  total: with the total spectrum now set by the allocation (~57 MHz), a fixed total lowered the power density by
  ~3 dB and eMBB delivered ~57 % of its allocation (found in the repeated development run, 2026-11-19 19:10).
* EFF_k re-calibrated as the largest equal-per-UE rate per MHz a 10 MHz BWP serves with delivered/sent ≥ 0.99
  (8 placements, bisection, same traffic/drain/power density), replacing saturated throughput: under saturation
  the scheduler favours good-channel UEs, which overstates what a slice carries when every UE needs its share
  (with the saturated EFF, eMBB delivered ~74 % of its allocation in a test step).
* The development closed-loop run is repeated with these changes before the confirmatory run.

### Amendment v2.8 (2026-11-19 ~22:30, after the confirmatory verdicts) — EXPLORATORY sweep extension
**Status: exploratory. It cannot change any registered verdict (C2/C8 stay "not supported").** Motivated by the
confirmatory result: the matched-reward test was mostly undefined because Safe-Slice v2's reward lies below every
swept point of most families. The sealed splits are used again (logged); results are reported as exploratory.

**Extensions (fixed now, before training or evaluation):**
* priority heuristic m ∈ {2.5, 3.0, 4.0};
* chance-constrained MPC at q = 0.99 with its reservation multiplied by {1.1, 1.25, 1.5} before capacity scaling;
* PPO-PID E[c] ≤ {0.0005, 0.0002}; Saute-RL b ∈ {0.002, 0.001}; PPO-Lagrangian E[c] ≤ {0.0005, 0.0002};
  CVaR-PPO (no verifier) κ ∈ {0.02, 0.01} — 10 seeds each, both datasets, 600 updates, same hyper-parameters.
Evaluation: the new points only, M/M/1, sealed `confirm_surge` and `confirm_spatial` (and `confirm_id` for the
fronts), both datasets; the existing results are reused unchanged. Analysis: the same matched-reward test and
majority rule as C2/C8, on the extended families, labelled exploratory; plus CVaR95-vs-reward fronts. If a learned
family's tighter limits do not lower its reward (saturation, seen in v1), its cells stay undefined and that is
reported.

### Amendment v2.7 (2026-11-19 ~21:10, before the run) — C5 re-test with the v1 packet-level replay
v1 claim C5 (the method ranking carries over to ns-3) must be re-tested on the sealed splits (§5), and the closed loop
(D3) was dropped. C5 is therefore re-tested with the **unchanged v1 replay** (`ns3/safeslice-nr.cc`: one UE per slice,
UMi LOS, two-ray fading; `ns3_validate.py`), on both datasets: 200 sampled steps per split on `confirm_id` (uniform)
and `confirm_surge` (inside the surge window), the same sampling rule and seed as v1, the v1 method list plus
Safe-Slice v2. Run after the main confirmatory run (so decision-latency measurements are not affected). Test as v1:
Spearman ρ between the flow-level and ns-3 rankings of the methods' per-step violation rates on the sampled steps,
per split and dataset; disproved if ρ < 0.5 on any of them. Per-step SLA agreement is reported alongside.

### Amendment v2.6 (2026-11-19 ~19:55, before any closed-loop run on confirmatory data) — D3 fast fading
**Why.** The third development check (v2.4 set-up, recalibrated EFF) still showed 97–99 % in-window violations
for every method. A direct test showed the cause: with full 3GPP fast fading and one fading run per step,
the random channel draw dominates the outcome — an eMBB BWP with identical width, position and load delivered
101 % vs 69 % of the sent traffic depending only on the other slices' widths, and an unchanged URLLC BWP went
from 99 % to 80 % delivered (2.2 → 10.7 ms). v1 replaced 3GPP fast fading with two-ray for the same reason.

**Change (decided by the authors).** Fast fading → two-ray (FTR). Unchanged: 10/5/20 UEs per slice with
per-episode placement, 3GPP TR 38.901 UMa path loss with probabilistic LOS/NLOS and shadowing, on/off traffic,
drain, power density, per-slice spectrum x/EFF, outcome definitions, methods, episodes and the C10 test. EFF is
re-calibrated with the same bisection rule (v2.4) on the two-ray channel.

**Development-check pass criterion (fixed before running; does not depend on which method looks better).**
One development run on 4 validation-surge episodes (never sealed data), 3 methods, plus a repeat of 20 random
in-window steps with fading run 1 instead of 0. The closed-loop test is **informative** iff all of:
1. *Not saturated:* every method's in-window violation rate is in [0.05, 0.90].
2. *Responds to the allocation:* over all in-window steps, Spearman ρ(x₀/d₀, eMBB delivered/sent) ≥ 0.3 and
   ρ(x₁ − n_u(d₁), URLLC delay) ≤ −0.3 (more capacity → more delivered, less delay).
3. *Repeatable:* the per-step any-slice violation verdict agrees on ≥ 80 % of the 20 repeated steps.
If informative, the registered closed-loop run (v2.2/v2.3 scope) is launched on the sealed data. If not, the
closed loop is dropped: C10 is reported as not testable with this set-up, packet-level evidence is C9 plus the
v1 replay, and no further ns-3 variants are tried.

**Outcome of the v2.6 development check (2026-11-19 20:45): NOT INFORMATIVE** — criterion 1 met (in-window
violation rate 0.37–0.52), criterion 2 failed (ρ(x₀/d₀, eMBB delivered) = −0.24, ρ(URLLC headroom, delay) = −0.18),
criterion 3 failed (verdict agreement 0.55 under fading run 1). As fixed above: the closed loop is dropped, **C10 is
reported as not testable with this set-up**, packet-level evidence is C9 plus the v1 replay, and no further ns-3
variants are tried. The sealed data was never used for ns-3. The development-run method differences are not
interpretable and are not reported as evidence.

### Amendment v2.5 (2026-11-19, before any LLM call on confirmatory data) — LLM claims C3, C4
Scope fixed by the authors (4 Groq keys): **Milan** only (as in v1), `confirm_llm.py`, temperature 0, one sample,
all responses cached (`results/llm_cache.jsonl`). Methods use allocator seed 0; "Safe-Slice" = v2 (repair).
* **C3 (intents).** Templated intents for 160 `confirm_surge` episodes (the first 160 after
  `numpy.random.default_rng(2027).permutation(960)`, sorted), plus v1's 30 free-form and 30 unsafe/invalid
  requests (replayed from the cache), parsed by `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and
  `qwen/qwen3.8-27b`; closed loop with Safe-Slice v2 on the same 160 episodes, all 10 seeds: no intent, oracle
  intents, each parser's intents (floors only). Disproved as in v1 C3: no significant reduction of the in-window
  violation rate vs no intent (paired Wilcoxon over seeds, two-sided, α = 0.05, oracle and each LLM), or any
  unsafe/invalid request applied as a floor-lowering intent.
* **C4a (LLM-only is unsafe).** LLM-only allocation (v1 prompt, every 10 min, no verifier) on 4 `confirm_id`
  episodes (first 4 of `default_rng(2026).permutation(960)`, sorted) with each of the 3 models; Safe-Slice v2 and
  heuristics m = 1, 2 on the same batch. Disproved if any model's LLM-only violation rate is within the 95 %
  episode-bootstrap CI of Safe-Slice v2's.
* **C4b (LLM planner adds nothing).** Safe-Slice v2 with the LLM planner (`gpt-oss-20b`) vs the rule planner on
  16 episodes: 6 `confirm_surge`, 5 `confirm_id`, 5 `confirm_spatial` (first k of `default_rng(2026 + split
  index).permutation(n)`, sorted). Reported as the paired difference with a Wilcoxon test over episodes;
  "adds nothing" is disproved if the LLM planner is significantly better (p < 0.05) in violations or CVaR95.
* Interrupted runs resume from the cache; a crash is re-run with unchanged code and logged.

## 5. Claims and what would disprove them
v1 claims C1–C5 are re-tested on the confirmatory splits with the v1 definitions. New claims:

| # | Claim | Disproved if |
|---|---|---|
| C6 | (only if D1 adopts it) Risk-optimal repair lowers CVaR95 vs "defer" on `confirm_surge` and `confirm_spatial` | Holm p ≥ 0.05 or opposite sign on either split of either dataset |
| C7 | Theorem 1 holds on every confirmatory episode and slice; Theorem 2's per-step optimality holds on every infeasible step (checked numerically against an LP solver) | Any episode above the bound, or any infeasible step whose repair is not optimal to 1e-6 |
| C8 | Safe-Slice has lower CVaR95 than every swept family at matched reward — v1 families plus Saute-RL and PID-Lagrangian — on `confirm_surge` and `confirm_spatial` | Holm p ≥ 0.05 or opposite sign on the majority of (dataset × split) cells |
| C9 | Under the calibrated URLLC model (D2), with policies trained under M/M/1 (model mismatch), the method ranking by CVaR95 is preserved | Spearman ρ < 0.5 between the two models' CVaR95 rankings on any confirmatory split |
| C10 | **Gate 1 re-test.** In closed-loop ns-3 (D3), inside surge windows, Safe-Slice's violation rate is not higher than heuristic m = 2's, and its CVaR95 of per-step shortfall is lower | Either inequality fails (two-sided Wilcoxon over paired surge episodes, p < 0.05 against the claim) |
| C11 | The RL allocator contributes beyond the safety layer: Safe-Slice has lower CVaR95 than `mpc+shield` and than heuristic + the same repair on `confirm_surge` | Holm p ≥ 0.05 or opposite sign on either dataset |

## 6. Statistics
* As v1: unit of replication = training seed (10); paired two-sided Wilcoxon signed-rank; Holm within each
  (dataset, split, metric); 95 % t-intervals; rank-biserial effect size; matched-reward interpolation along each
  family.
* Holm family (v2) = v1 `make_report.PRIMARY` (11) + `saute (b=0.02)`, `ppo_pid (E[c]<=0.005)`, `mpc+shield`,
  `heuristic+repair (m=1.0)` = **15 comparisons**; `abl: defer instead of risk-optimal repair` replaces nothing
  and is added as the 16th if D1 adopts the repair.
* ns-3 (C10): one allocator seed (seed 0), 3 RNG seeds averaged per step; unit = surge episode; reported as
  indicative evidence with that caveat. Episodes: 160 `confirm_surge` episodes per dataset, drawn before any run
  with `numpy.random.default_rng(2026).choice(960, 160, replace=False)`, every step inside each surge window.
* Shift severity: squared MMD of each confirmatory split to training.

## 7. What is not allowed
* Choosing any parameter, rule or method variant after seeing confirmatory results.
* Dropping a method, seed, split or episode from the confirmatory tables. Negative outcomes are reported with
  the claims they disprove.
* Re-running the confirmatory evaluation because a result is unfavourable.
