# Analysis plan (frozen 2026-11-15, before milestones R1–R6)

Any change after a test split has been run is reported as a deviation in CHANGES.md.

## Fixed operating point (not re-tuned)
- **Safe-Slice:** CVaR-PPO nominal κ = 0.06 and conservative κ = 0.035; the verifier uses ACI with α = 0.03 and γ = 0.05, and defers when its floors are infeasible; Page–Hinkley detector (h and δ calibrated on validation); rule planner.
- **Capacity:** B = p95 of each dataset's own training total demand.
- **Swept families** for matched-reward comparisons:
  - heuristic m ∈ {1.0, 1.25, 1.5, 2.0};
  - PPO-Lagrangian E[c] ∈ {0.02, 0.01, 0.005, 0.001};
  - CVaR-PPO κ ∈ {0.2, 0.15, 0.12, 0.06, 0.035};
  - R4 adds MPC (quantile levels) and Saute-RL (budgets), swept the same way.

## Claims and what would disprove them

| # | Claim | Disproved if |
|---|---|---|
| C1 | Each slice's violation rate is at most α + ρ + (θ_max/γ + 1)/T, with ρ the infeasible fraction (R3 theorem; corrected from "miss rate ≤ α + 2/(γT)" while writing the proof, before any R3 test run) | Any episode above this bound |
| C2 | Under shift (surge, spatial), Safe-Slice has a lower CVaR95 than every swept family at matched reward | Holm-corrected p ≥ 0.05, or the opposite sign, on the majority of datasets (R2) or in ns-3 (R1) |
| C3 | Intent-aware Safe-Slice (LLM translation + validation + verifier) lowers violations in the intended window compared with no intent, and never applies an unsafe intent | No significant reduction against the no-intent baseline, or any unsafe intent applied |
| C4 | Letting the LLM allocate directly (LLM-only) is unsafe; the LLM planner adds nothing over the rule planner | LLM-only reaches Safe-Slice's violation rate within its CI |
| C5 | The ranking of methods in the queueing simulator carries over to ns-3 + 5G-LENA | Spearman ρ < 0.5 between the two simulators' CVaR95 rankings |

## Metrics
- Violation rate (any slice), CVaR95 and maximum of the per-step SLA shortfall, reward, best-effort share, repair rate, and decision p95.
- Intents: exact match, field accuracy, unsafe-rejection rate, and the closed-loop violation rate in the intent window.

## Tests
- **Unit of replication:** the training seed (10 seeds; 3 in ns-3 and in sensitivity runs). Episode metrics are averaged within each seed.
- **Tests:** a 95% t-interval; a paired two-sided Wilcoxon signed-rank test over seeds; Holm correction within each (dataset, split, metric) over the planned comparisons in `make_report.PRIMARY`; the rank-biserial effect size.
- **LLM results:** 1 allocator seed, so the unit is the episode (or intent × sample). These are reported as indicative and use Wilcoxon over paired episodes.
- **Shift severity:** squared MMD to the training distribution.

## Data use
- Train on train only; calibrate on validation only.
- Each test split is run once per final configuration.
