# Safe-Slice — training and evaluation code

Safe, risk-aware agentic bandwidth allocation for network slicing under workload shift.
Agentic AI project, FAST-NUCES — Mustafa Kashif (23i-2583), Ishmal Faheem (23i-5032),
Yahya Abdul Hakeem Khan (23i-2627).

This repository implements, trains and evaluates the methodology proposed in our
literature review (gaps G1–G5):

| Gap | What the code does | Where |
|---|---|---|
| G1 unverified agent actions | every allocation passes a verify-and-repair shield (min-norm projection onto `{x ≥ SLA floors, Σx ≤ B}`, floors from an adaptive conformal forecast; defers to the allocator when the floors do not fit) | `safeslice/safety.py: Verifier` |
| G2 no tail-risk control | allocator trained with a **CVaR₀.₉₅ constraint** on per-step SLA shortfall (Rockafellar–Uryasev estimate, MDMM-damped multiplier, as in CRAPO) | `safeslice/ppo.py` |
| G3 shift not controlled | real traffic with separate **in-distribution, temporal-shift, spatial-shift and surge** test splits; shift detector (Page-Hinkley + forecast-exceedance monitor); perfect-forecast oracle | `data/`, `safeslice/safety.py: ShiftDetector` |
| G4 agent + allocator + verifier not combined | LangGraph loop `detect → plan (LLM) → allocate (CVaR-PPO) → verify` | `safeslice/agent.py` |
| G5 decision overhead unreported | per-decision latency (p50/p95/max) and LLM call latency are measured for every method | `safeslice/runner.py` |

## Data — real traffic traces

Telecom Italia *Big Data Challenge* Milan dataset (Harvard Dataverse, doi:10.7910/DVN/EGZHFV):
SMS, call and internet activity per 235 m grid cell per 10 minutes. 25 days are used
(~8.5 GB raw, aggregated on the fly; raw files are deleted).

* **Sites:** 4×4 grid blocks (≈1.5 km², a macro site) → 625 sites.
* **Slices:** eMBB ← internet, URLLC ← calls, mMTC ← SMS. Each in-distribution site is scaled so that
  its own training-period mean load is 45/12/8 Mbps (operators provision per site from history).
  Unseen spatial-shift sites have no history, so they get the mean ID scaling and keep their real, higher load.
* **Splits** (episode = one site × one day, 138 decisions of 10 min):

| split | sites | days | episodes | shift |
|---|---|---|---|---|
| train | 64 mid-load sites | 13 weekdays, Nov 4–20 2013 | 832 | — |
| val | same | Nov 21–22 | 128 | calibration and design choices only |
| id_test | same | Nov 25–29 | 320 | none |
| temporal_shift | same | Dec 24, 25, 26, 31, Jan 1 | 320 | holiday traffic (less eMBB/URLLC, SMS bursts) |
| spatial_shift | 24 unseen sites at 1.2–1.5× the mean ID load | Nov 25–29 | 120 | real overload |
| surge | id_test episodes | — | 320 | one slice ×1.5–3 for 3–6 h at a random time |

**Second dataset: Trentino** (doi:10.7910/DVN/QLCABU, same days, rural/alpine province, 1 km² cells, one cell per
site). Same pipeline and splits; B = 112 Mbps. Its holiday split is a real, extreme shift (tourism: mean load 2.8×).
Select it with `SAFESLICE_DATASET=trentino` (models in `runs/trentino/`, results in `results/trentino/`).

## Simulator (`safeslice/env.py`)

Three slices share **B = 110 Mbps** (p95 of training total demand, so capacity binds). The controller chooses
the allocation **before** seeing the demand of the step. SLAs: eMBB ≥ 95% of demand; URLLC latency
`c/(x−d) ≤ 5 ms` (M/M/1); mMTC backlog ≤ 24 Mb. Step cost = weighted normalised SLA shortfall ∈ [0,1];
reward = (served traffic + 0.5 × bandwidth left to best effort)/B, a newsvendor trade-off between
over-reserving (wasted capacity) and under-reserving (SLA violations).

## Methods compared

| method | description |
|---|---|
| equal split / proportional | static and demand-proportional provisioning |
| priority heuristic (m = 1.0–2.0) | reserve the verifier's floors with margin m, no learning |
| mpc (q = 0.8 … 0.99) | chance-constrained one-step MPC: gradient-boosted quantile forecast, SLA needs at the highest common quantile ≤ q that fits |
| oracle (perfect forecast) | reserves the exact SLA need of the true demand: floor of unavoidable violations |
| ppo | unconstrained PPO |
| ppo_lag (E[c] ≤ 0.02 … 0.001) | PPO-Lagrangian, mean-cost constraint, 4 limits |
| cvar_ppo (κ = 0.2 … 0.035) | CVaR₀.₉₅-constrained allocator, no verifier, 5 limits |
| safeslice_like [5] | re-implementation of Nagib et al. (SafeSlice, ICMLCN 2025): sigmoid risk reward + learned cost-model shield |
| **Safe-Slice (rule planner)** | full loop, κ = 0.06 nominal / 0.035 conservative policy, all seeds and episodes |
| **Safe-Slice (LLM planner)** | full loop with `openai/gpt-oss-20b` (Groq) as planner, 4 episodes per split |
| LLM-only [1],[2] | the LLM writes the allocation every 10 min with a self-check in the prompt, no verifier (1 episode) |
| Safe-Slice + intents | operator requests → (slice, window, load) → raised verifier floors; parsed by regex or an LLM (3 models) |
| ablations | no verifier · fixed shield (no ACI) · shrink instead of defer · no detector/planner · average-cost allocator |

## Quick start (no download or training needed)

The repo contains the processed dataset, the trained models (`runs/`), all results and the LLM response cache.
`bash run.sh` (Linux/macOS) or `run.bat` (Windows) sets up the environment, runs the tests, re-evaluates every
method and rebuilds the report. Step by step:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # (Scripts/ on Windows)
python -m pytest -q tests      # unit tests
python evaluate.py             # all non-LLM methods, 10 seeds, all splits
python evaluate_llm.py --per-split 4 --only "Safe-Slice (LLM planner)"                       # replays the cache
python evaluate_llm.py --per-split 1 --splits id_test --only "LLM-only [1],[2] (no verifier)"  # replays the cache
python evaluate_intents.py --models openai/gpt-oss-20b,openai/gpt-oss-120b,qwen/qwen3.8-27b    # replays the cache
python sensitivity.py          # one-factor sensitivity (seeds 0-2)
python make_report.py          # results/summary.md, tests.csv and figures
SAFESLICE_DATASET=trentino python evaluate.py && SAFESLICE_DATASET=trentino python make_report.py
```

Packet-level check (needs ns-3.48 + 5G-LENA v5.1 built next to the repo in `../ns3/ns-3-dev`; on macOS configure
with `CXXFLAGS="-nostdinc++ -isystem $(xcrun --show-sdk-path)/usr/include/c++/v1"`):

```bash
ln -s "$PWD/ns3/safeslice-nr.cc" ../ns3/ns-3-dev/scratch/ && (cd ../ns3/ns-3-dev && ./ns3 build safeslice-nr)
python ns3_validate.py --steps 200 --procs 4     # results/ns3_steps.csv
```

The LLM commands need no API key: all 977 responses (317 planner/LLM-only, 660 intent) are in `results/llm_cache.jsonl`. New prompts need
`GROQ_API_KEY` in `.env`. Optional fallback keys `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ... are used in order when
the active key hits a rate limit (or is invalid); the client only waits when every key is limited.

## Reproduce from scratch

```bash
# .env needs DATAVERSE_EMAIL=... (dataset guestbook) and GROQ_API_KEY=... (only for new LLM calls)
python data/download.py              # downloads + aggregates 25 days (Milan)
python data/build_dataset.py         # builds data/processed/slices.npz
SAFESLICE_DATASET=trentino python data/download.py && SAFESLICE_DATASET=trentino python data/build_dataset.py
python -m pytest -q tests
python train.py                      # 11 configurations x 10 seeds, 600 updates (~190 s per run on an Apple M1)
python validate_shield.py            # ACI step size and infeasible-state rule, validation data only
python validate_detector.py          # detector parameters, validation data only
python evaluate.py && python make_report.py
```

## Outputs

* `runs/<algo>/seed<k>/model.pt`, `train_log.jsonl` — trained allocators and training curves
* `runs/safety_calibration.json` — forecaster quantiles and detector threshold (fit on train/val only)
* `results/episodes.csv`, `results/pooled.csv` — every metric for every method × seed × split × episode
* `results/tests.csv` — paired Wilcoxon tests (Holm-corrected) and effect sizes
* `results/shield_validation.csv`, `verifier_mode_validation.csv`, `detector_validation.csv` — design choices made on validation data
* `results/llm_episodes.csv`, `llm_episodes_decisions.jsonl`, `llm_cache.jsonl` — LLM runs, every LLM decision, raw responses
* `results/intent_parse.csv`, `intent_episodes.csv`, `intent_mode_validation.csv` — intent parsing, closed loop, priority-mode decision (validation)
* `results/ns3_steps.csv` — 2400 replayed steps: simulator vs ns-3 throughput, delay and SLA verdict
* `results/sensitivity.csv` — one-factor sensitivity; `results/trentino/` — everything for the second dataset
* `results/summary.md`, `results/figures/` — all tables and figures
* `results/archive_b140/` — superseded results of the first implementation (B = 140)
* `paper/safeslice_phase3.tex` / `.pdf` — Phase 3 report (IEEE format); `CHANGES.md` — every change and why; `ANALYSIS_PLAN.md` — frozen claims and tests for the journal track

## Key results (full tables: `results/summary.md`, discussion: `paper/`)

Test splits, seed means over 10 seeds — SLA violation rate / CVaR₀.₉₅ of SLA shortfall / reward:

| method | in-distribution | holidays | unseen busy sites | surge |
|---|---|---|---|---|
| priority heuristic (m=2.0) | 0.085 / 0.043 / 0.666 | 0.028 / 0.020 / 0.597 | 0.311 / 0.130 / 0.751 | 0.187 / 0.155 / 0.691 |
| ppo (unconstrained) | 0.830 / 0.239 / 0.743 | 0.768 / 0.245 / 0.680 | 0.847 / 0.260 / 0.803 | 0.852 / 0.300 / 0.755 |
| ppo_lag (E[c] ≤ 0.005) | 0.110 / 0.050 / 0.702 | 0.055 / 0.032 / 0.617 | 0.351 / 0.136 / 0.783 | 0.223 / 0.150 / 0.723 |
| cvar_ppo (κ=0.06, no verifier) | 0.087 / 0.039 / 0.665 | 0.034 / 0.019 / 0.562 | 0.325 / 0.119 / 0.754 | 0.198 / 0.137 / 0.688 |
| safeslice_like [5] | 0.274 / 0.141 / 0.675 | 0.124 / 0.059 / 0.589 | 0.548 / 0.246 / 0.745 | 0.462 / 0.271 / 0.688 |
| **Safe-Slice (rule planner)** | **0.081 / 0.038 / 0.659** | **0.030 / 0.018 / 0.558** | **0.314 / 0.118 / 0.748** | **0.190 / 0.136 / 0.682** |
| oracle (perfect forecast) | 0.031 / 0.020 / 0.759 | 0.014 / 0.013 / 0.695 | 0.216 / 0.101 / 0.821 | 0.121 / 0.122 / 0.775 |

Second dataset (Trentino) and new checks (details in `paper/` and `CHANGES.md`, R1–R6):

* **Trentino:** against the m = 2 heuristic, Safe-Slice has fewer violations, lower CVaR **and** higher reward on
  in-distribution, unseen sites and surge (Holm p = 0.022 each; surge CVaR 0.198 vs 0.251); worse under the extreme
  holiday overload.
* **MPC** (chance-constrained, quantile forecasts) is dominated on every split of both datasets (p = 0.022).
* **ns-3 + 5G-LENA:** identical method ranking (Spearman ρ = 1.00), 94% per-step SLA agreement; the M/M/1 model is
  optimistic for URLLC. The surge-window violation advantage does not appear at packet level (Gate 1 not met).
* **Intents:** LLMs parse free-form requests with 90–100% accuracy (regex 67%); intents can never weaken the verifier,
  but under overload they only move shortfall between slices.
* **Theorem 1:** violation rate ≤ α + ρ + (θ_max/γ + 1)/T for any demand sequence (ρ = infeasible fraction).

Milan, original findings:

1. **Verifier.** Fewer violations than the same allocator without verifier on every split (Holm p = 0.020, all
   10 seeds agree), at < 1% reward cost; it intervenes on 13–32% of steps.
2. **Tail under overload.** At equal reward, the tuned heuristic matches Safe-Slice's violation rate but not its
   tail: surge CVaR₀.₉₅ 0.155 vs 0.136 (−12%, p = 0.020), unseen busy sites 0.130 vs 0.118.
3. **CVaR vs mean constraint.** PPO-Lagrangian saturates and cannot reach the risk-averse region; Safe-Slice beats it
   on violations on every split (p = 0.020).
4. **Negative results.** The shift detector (64% of surges detected, mean delay 79 min, 14% false-alarm days) and the
   planner do not change outcomes (≤ 0.001); ACI floors equal fixed floors on test (they help under volatility shift
   on validation). The LLM planner equals the rule planner (+0.005 violations, p = 0.063, 16 episodes). LLM-only
   allocation violates the SLA on 56% of steps.
5. **Decision overhead.** Allocator + verifier 0.03 ms p95; LLM API latency median 0.70 s, p95 1.15 s (317 calls,
   0 invalid outputs).

## Honest limitations

* Training and the 10-seed evaluation use a Mbps-level simulator at 10-min steps; ns-3 replays sampled steps of one
  seed with a simplified channel (two-ray fading, one UE per slice), so it checks the SLA model and ranking, not
  closed-loop tail metrics.
* The verifier's SLA guarantee is relative to its forecast and holds only when its floors fit in capacity.
* LLM results use seed 0 on a fixed subset (Groq free tier: 200k tokens/day) and are indicative.
* The verifier's infeasible-state rule was changed after a first test run; the rule was chosen on validation
  data with a pre-registered criterion (see `CHANGES.md`, M5b).
* `safeslice_like [5]` is our re-implementation of the idea in our simulator, not the authors' code.

## Large result files

Ten per-episode result files exceed GitHub's size limits and are committed gzipped
(`results/**/episodes.csv.gz`). Restore them before running the report or figure scripts:

```bash
find results -name "episodes.csv.gz" -exec gunzip -k {} \;
```
