# Safe-Slice — training and evaluation code

Safe, risk-aware agentic bandwidth allocation for network slicing under workload shift.
Agentic AI project, FAST-NUCES — Mustafa Kashif (23i-2583), Ishmal Faheem (23i-5032),
Yahya Abdul Hakeem Khan (23i-2627).

This repository implements, trains and evaluates the methodology proposed in our
literature review (gaps G1–G5):

| Gap | What the code does | Where |
|---|---|---|
| G1 unverified agent actions | every allocation passes a verify-and-repair shield (min-norm projection onto `{x ≥ SLA floors, Σx ≤ B}`) | `safeslice/safety.py: Verifier` |
| G2 no tail-risk control | allocator trained with a **CVaR₀.₉₅ constraint** on per-step SLA shortfall (Rockafellar–Uryasev estimate, MDMM-damped multiplier, as in CRAPO) | `safeslice/ppo.py` |
| G3 shift not controlled | real traffic with separate **in-distribution, temporal-shift, spatial-shift and surge** test splits; shift detector (Page-Hinkley + forecast-exceedance monitor) | `data/`, `safeslice/safety.py: ShiftDetector` |
| G4 agent + allocator + verifier not combined | LangGraph loop `detect → plan (LLM) → allocate (CVaR-PPO) → verify` | `safeslice/agent.py` |
| G5 decision overhead unreported | per-decision latency (p50/p95/max) and LLM call latency are measured for every method | `safeslice/runner.py` |

## Data — real traffic traces

Telecom Italia *Big Data Challenge* Milan dataset (Harvard Dataverse, doi:10.7910/DVN/EGZHFV):
SMS, call and internet activity per 235 m grid cell per 10 minutes. 25 days are used
(~8.5 GB raw, aggregated on the fly to ~430 MB; raw files are deleted).

* **Sites:** 4×4 grid blocks (≈1.5 km², a macro site) → 625 sites.
* **Slices:** eMBB ← internet, URLLC ← calls, mMTC ← SMS. Each site's traffic is scaled so
  that its own training-period mean load corresponds to 45/12/8 Mbps (operators provision per
  site from history); the slice mix and daily shape still differ by site and day.
* **Splits** (episode = one site × one day, 138 decisions of 10 min):

| split | sites | days | episodes | shift |
|---|---|---|---|---|
| train | 64 mid-load sites | 13 weekdays, Nov 4–20 2013 | 832 | — |
| val | same | Nov 21–22 | 128 | calibration only |
| id_test | same | Nov 25–29 | 320 | none |
| temporal_shift | same | Dec 24, 25, 26, 31, Jan 1 | 320 | holiday traffic (less eMBB/URLLC, SMS bursts) |
| spatial_shift | 24 unseen city-centre sites (top 5% load) | Nov 25–29 | 120 | different mix and shape |
| surge | id_test episodes | — | 320 | one slice ×1.5–3 for 3–6 h at a random time |

## Simulator (`safeslice/env.py`)

Three slices share B = 140 Mbps. The controller chooses the allocation **before** seeing the
demand of the step. SLAs: eMBB ≥ 95% of demand; URLLC latency `c/(x−d) ≤ 5 ms` (M/M/1);
mMTC backlog ≤ 24 Mb. Step cost = weighted normalised SLA shortfall ∈ [0,1]; reward =
(served traffic + 0.5 × bandwidth left to best effort)/B, i.e. a newsvendor trade-off
between over-reserving (wasted capacity) and under-reserving (SLA violations).

## Methods compared

| method | description |
|---|---|
| equal split / proportional | static and demand-proportional provisioning (LLM-xApp baselines) |
| priority heuristic | safe-by-construction rule (HORIZON-style): reserve calibrated upper forecast in priority order; no learning |
| ppo | unconstrained PPO |
| ppo_lag (avg-cost) | PPO-Lagrangian, `E[c] ≤ 0.005` (CMDP standard) |
| safeslice_like [5] | PPO with sigmoid risk-sensitive reward + learned cost-model safety layer (re-implementation of the idea of Nagib et al. 2025 in our simulator) |
| cvar_ppo (allocator only) | our CVaR-constrained allocator, `CVaR₀.₉₅(c) ≤ 0.06`, no verifier |
| **Safe-Slice (rule planner)** | full loop with a deterministic planner (all seeds, all episodes) |
| **Safe-Slice (LLM planner)** | full loop, `openai/gpt-oss-20b` via Groq as planner (real API calls, episode subset) |
| LLM-only [1],[2] | the LLM writes the allocation itself every hour with an in-prompt self-check, no verifier |
| ablations | no verifier · no shift detector · average-cost allocator instead of CVaR · LLM planner without verifier |

## Quick start (no download or training needed)

The repo already contains the processed dataset (`data/processed/slices.npz`), the trained models (`runs/`)
and all results, so you can test straight away.

**One click:** double-click `run.bat` on Windows, or run `bash run.sh` on Linux/macOS. It sets up the environment,
runs the tests and the full evaluation, and rebuilds the results. Or step by step:

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # (bin/ on Linux/macOS)
python -m pytest -q tests      # unit tests
python evaluate.py             # re-evaluate the saved models on every split
python make_report.py          # rebuild results/summary.md and figures
```

The LLM experiments (`evaluate_llm.py`) need your own `GROQ_API_KEY` in a `.env` file. Without one, they replay
the cached responses in `results/llm_cache.jsonl`, but only for prompts that were already run.

## Reproduce from scratch

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # (bin/ on Linux/macOS)
# .env needs GROQ_API_KEY=... and DATAVERSE_EMAIL=... (the dataset guestbook requires an email)
python data/download_milan.py        # ~35 min, downloads + aggregates 25 days
python data/build_dataset.py         # builds data/processed/slices.npz
python -m pytest -q tests            # verifier / env / detector unit tests
python train.py --updates 600        # 5 allocators x 5 seeds (~40 min on 12 CPU cores)
python evaluate.py                   # all non-LLM methods, all seeds, all splits
python evaluate_llm.py               # LLM methods on 2 episodes per split (real Groq calls, cached)
python make_report.py                # results/summary.md + results/figures/*.png
```

## Outputs

* `runs/<algo>/seed<k>/model.pt`, `train_log.jsonl` — trained allocators and training curves
* `runs/safety_calibration.json` — forecaster quantiles and detector threshold (fit on train/val only)
* `results/episodes.csv`, `results/pooled.csv` — every metric for every method × seed × split × episode
* `results/llm_episodes.csv`, `results/llm_episodes_decisions.jsonl`, `results/llm_cache.jsonl` — LLM runs, every plan the LLM made, raw responses
* `results/llm_gpt-oss-120b_partial/` — an earlier partial run with the larger model (stopped by the daily token cap)
* `results/detector_validation.csv` — shift-detector parameter sweep on validation data
* `results/summary.md`, `results/summary.csv`, `results/figures/` — tables and figures for the report

## Key results (full tables: `results/summary.md`)

SLA violation rate, mean ± std over 5 seeds (all 320/320/120/320 test episodes):

| method | in-distribution | holidays | unseen hot sites | surge |
|---|---|---|---|---|
| priority heuristic | 0.078 | 0.088 | 0.005 | 0.140 |
| ppo (unconstrained) | 0.767 ± 0.089 | 0.710 ± 0.084 | 0.748 ± 0.121 | 0.791 ± 0.081 |
| ppo_lag (avg-cost) | 0.076 ± 0.019 | 0.051 ± 0.010 | 0.018 ± 0.007 | 0.170 ± 0.020 |
| safeslice_like [5] | 0.065 ± 0.018 | 0.046 ± 0.013 | 0.033 ± 0.021 | 0.204 ± 0.038 |
| cvar_ppo (allocator only) | 0.032 ± 0.008 | 0.028 ± 0.012 | 0.006 ± 0.002 | 0.113 ± 0.008 |
| **Safe-Slice (rule planner)** | **0.017 ± 0.002** | **0.009 ± 0.002** | **0.002 ± 0.000** | **0.088 ± 0.002** |

What the experiments show:

1. **CVaR constraint (G2).** Against the average-cost PPO-Lagrangian, the CVaR-constrained allocator cuts the
   violation rate by 34–67% and CVaR₀.₉₅ by 25–60% across the four splits, at 3.5–5% lower reward (it reserves
   more headroom).
2. **Verifier (G1).** Adding the verifier and planner to the same allocator cuts violations by a further 22–68%
   (largest on the shifted splits; paired bootstrap CIs exclude 0). The price is ~1–3% reward and a ~30–50% repair
   rate (mostly small top-ups). The first version of the verifier's infeasible-case fallback (strict priority)
   *hurt* mMTC badly; graceful degradation (keep URLLC, scale the others down proportionally) fixed it.
3. **Surges are the hard case (G3).** All methods degrade under a 1.5–3× slice surge. Safe-Slice has the lowest
   violation rate and fastest recovery (≈51 min vs 68 min for the allocator alone), but its *tail* in surges is
   worse than the allocator alone (CVaR₀.₉₅ 0.093 vs 0.075): when total demand exceeds capacity the verifier keeps
   URLLC whole and degrades eMBB/mMTC, concentrating shortfall in fewer, larger steps.
4. **Shift detector.** Detects 64% of test surges, mean delay 79 min, with 14% false-alarm days (tuned on validation
   only, `results/detector_validation.csv`). With the rule planner, reacting to an alarm (conservative policy +
   larger margins) did **not** improve on the no-detector ablation — the planner's reaction policy matters, which is
   what the LLM planner is evaluated on.
5. **LLM in the loop (G4), real `gpt-oss-20b` calls, 8 episodes × 3 LLM methods, 310 API calls.**
   * LLM-only control (the LLM writes the allocation, as in WirelessAgent/LLM-xApp) never exceeded capacity but
     under-reserved badly: **39–57% violation rate** on every split (worse than a static equal split on 3 of 4).
   * Using the LLM as a *planner* inside Safe-Slice (allocator + verifier act every step) gives 0–1.1% violations
     outside surges, about the same as the rule planner (0–0.7%). Under surges the LLM planner was slightly worse
     (10.5% vs 8.3%) on these 2 episodes — the LLM did not add measurable value over the simple rule, while costing
     ~10 calls per episode-day.
   * Removing the verifier under the LLM planner raises violations (1.1% → 2.9% in-distribution, 0.7% → 1.4% on
     holidays); in the 2 surge episodes it was lower (8.7% vs 10.5%), consistent with finding 3.
   * Malformed LLM output occurred once in 310 calls; the agent kept its previous decision.
6. **Decision overhead (G5).** Non-LLM decisions take at most ~1.5 ms per episode-step (p95). LLM calls take median
   0.72 s, p95 1.46 s, max 5.7 s — three orders of magnitude slower, but still far below the 10-minute control
   interval because the planner is only called on triggers (~9–11 calls per day), not every step.

## Development notes (for transparency)

* Capacity (B = 140 Mbps), site size (4×4 cells), the hour-of-day forecaster and the mMTC backlog limit were chosen
  from training-data statistics before any method was evaluated (calibrated floors must be feasible most of the time).
* Two bugs were found and fixed during evaluation: `Policy.load` scaled actions to 100 Mbps instead of the
  checkpoint's B; the verifier's infeasible fallback discarded the proposal. The SafeSlice-like cost models were
  refit after the loader fix (`python train.py --cost-only`).
* The shift detector was redesigned after its first test run showed weak surge detection; the new design and its two
  parameters were selected on validation days with differently-seeded surges only.

## Honest limitations

* The network is simulated (queueing-model SLAs); only the traffic is real.
* The verifier's SLA guarantee is relative to its safety model (a calibrated 97% upper forecast):
  capacity is always guaranteed, SLA floors only when demand stays below that forecast.
* LLM methods were run on a fixed subset (2 episodes per split, all methods on the same episodes) with
  `gpt-oss-20b`, because Groq's free tier caps each model at 200k tokens/day; the larger `gpt-oss-120b` ran out
  of quota after the in-distribution split (kept as a supplementary result). The rule-planner version runs on
  every episode and seed. LLM-subset numbers are therefore indicative, not statistically strong.
* `safeslice_like [5]` is our re-implementation of the idea in our simulator, not the authors' code.

## Report

`report/SafeSlice_Training_and_Evaluation.docx` is the written training-and-evaluation report. It is generated
from the result files, so it never drifts from the data:

```bash
# report/numbers.json holds every number used in the text (exported from results/)
cd report && npm install docx@9 && node build_report.js
```
