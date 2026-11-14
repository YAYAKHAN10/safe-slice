# Safe-Slice - evaluation results

All numbers: mean ± std over 5 training seeds (static baselines have no seed). Episode = one site-day (138 control steps of 10 min). Lower is better for violation/CVaR/worst-step; higher for utilisation/reward.

## In-distribution (`id_test`)

| Method | SLA violation rate | CVaR95 of SLA shortfall | Worst-step shortfall | Utilisation | Reward | Repair rate | Decision p95 (ms) | pooled CVaR99 |
|---|---|---|---|---|---|---|---|---|
| equal split | 0.367 | 0.091 | 0.115 | 0.399 | 0.399 | 0.000 | 0.000 | 0.168 |
| proportional | 0.187 | 0.409 | 0.445 | 0.437 | 0.437 | 0.000 | 0.000 | 0.449 |
| priority heuristic | 0.078 | 0.036 | 0.081 | 0.435 | 0.657 | 0.000 | 0.002 | 0.100 |
| ppo | 0.767 ± 0.089 | 0.223 ± 0.027 | 0.265 ± 0.025 | 0.415 ± 0.002 | 0.691 ± 0.001 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.282 ± 0.020 |
| ppo_lag (avg-cost) | 0.076 ± 0.019 | 0.036 ± 0.007 | 0.076 ± 0.008 | 0.434 ± 0.001 | 0.659 ± 0.007 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.097 ± 0.006 |
| safeslice_like [5] | 0.065 ± 0.018 | 0.036 ± 0.010 | 0.068 ± 0.009 | 0.435 ± 0.001 | 0.628 ± 0.008 | 0.000 ± 0.000 | 0.192 ± 0.004 | 0.184 ± 0.032 |
| cvar_ppo (allocator only) | 0.032 ± 0.008 | 0.018 ± 0.004 | 0.051 ± 0.009 | 0.436 ± 0.000 | 0.629 ± 0.004 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.075 ± 0.006 |
| **Safe-Slice (rule planner)** | 0.017 ± 0.002 | 0.011 ± 0.001 | 0.036 ± 0.003 | 0.437 ± 0.000 | 0.622 ± 0.003 | 0.429 ± 0.089 | 0.062 ± 0.005 | 0.062 ± 0.003 |
| abl: no verifier | 0.031 ± 0.008 | 0.018 ± 0.004 | 0.050 ± 0.008 | 0.436 ± 0.000 | 0.628 ± 0.004 | 0.000 ± 0.000 | 0.026 ± 0.002 | 0.074 ± 0.006 |
| abl: no shift detector | 0.017 ± 0.002 | 0.011 ± 0.001 | 0.037 ± 0.003 | 0.437 ± 0.000 | 0.624 ± 0.003 | 0.431 ± 0.091 | 0.056 ± 0.010 | 0.062 ± 0.003 |
| abl: avg-cost allocator | 0.028 ± 0.004 | 0.017 ± 0.002 | 0.050 ± 0.003 | 0.436 ± 0.000 | 0.644 ± 0.004 | 0.772 ± 0.092 | 0.065 ± 0.011 | 0.073 ± 0.003 |

## Temporal shift (holidays) (`temporal_shift`)

| Method | SLA violation rate | CVaR95 of SLA shortfall | Worst-step shortfall | Utilisation | Reward | Repair rate | Decision p95 (ms) | pooled CVaR99 |
|---|---|---|---|---|---|---|---|---|
| equal split | 0.138 | 0.030 | 0.039 | 0.320 | 0.320 | 0.000 | 0.000 | 0.129 |
| proportional | 0.152 | 0.352 | 0.415 | 0.332 | 0.332 | 0.000 | 0.000 | 0.449 |
| priority heuristic | 0.088 | 0.041 | 0.087 | 0.330 | 0.618 | 0.000 | 0.002 | 0.100 |
| ppo | 0.710 ± 0.084 | 0.216 ± 0.023 | 0.257 ± 0.024 | 0.318 ± 0.001 | 0.642 ± 0.001 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.280 ± 0.017 |
| ppo_lag (avg-cost) | 0.051 ± 0.010 | 0.028 ± 0.005 | 0.062 ± 0.008 | 0.329 ± 0.000 | 0.608 ± 0.007 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.112 ± 0.016 |
| safeslice_like [5] | 0.046 ± 0.013 | 0.029 ± 0.007 | 0.040 ± 0.007 | 0.331 ± 0.000 | 0.558 ± 0.011 | 0.000 ± 0.000 | 0.221 ± 0.024 | 0.205 ± 0.002 |
| cvar_ppo (allocator only) | 0.028 ± 0.012 | 0.018 ± 0.009 | 0.041 ± 0.016 | 0.330 ± 0.001 | 0.577 ± 0.011 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.087 ± 0.027 |
| **Safe-Slice (rule planner)** | 0.009 ± 0.002 | 0.006 ± 0.001 | 0.019 ± 0.004 | 0.331 ± 0.000 | 0.562 ± 0.012 | 0.286 ± 0.108 | 0.045 ± 0.004 | 0.039 ± 0.004 |
| abl: no verifier | 0.023 ± 0.011 | 0.013 ± 0.007 | 0.036 ± 0.015 | 0.331 ± 0.000 | 0.565 ± 0.013 | 0.000 ± 0.000 | 0.027 ± 0.003 | 0.064 ± 0.024 |
| abl: no shift detector | 0.008 ± 0.002 | 0.005 ± 0.001 | 0.017 ± 0.005 | 0.331 ± 0.000 | 0.574 ± 0.010 | 0.302 ± 0.120 | 0.046 ± 0.008 | 0.027 ± 0.005 |
| abl: avg-cost allocator | 0.014 ± 0.002 | 0.009 ± 0.001 | 0.029 ± 0.004 | 0.331 ± 0.000 | 0.599 ± 0.004 | 0.668 ± 0.125 | 0.045 ± 0.005 | 0.050 ± 0.004 |

## Spatial shift (unseen hot sites) (`spatial_shift`)

| Method | SLA violation rate | CVaR95 of SLA shortfall | Worst-step shortfall | Utilisation | Reward | Repair rate | Decision p95 (ms) | pooled CVaR99 |
|---|---|---|---|---|---|---|---|---|
| equal split | 0.454 | 0.083 | 0.096 | 0.416 | 0.416 | 0.000 | 0.000 | 0.141 |
| proportional | 0.169 | 0.309 | 0.381 | 0.457 | 0.457 | 0.000 | 0.000 | 0.426 |
| priority heuristic | 0.005 | 0.002 | 0.011 | 0.456 | 0.667 | 0.000 | 0.002 | 0.010 |
| ppo | 0.748 ± 0.121 | 0.188 ± 0.029 | 0.222 ± 0.027 | 0.440 ± 0.002 | 0.708 ± 0.001 | 0.000 ± 0.000 | 0.004 ± 0.001 | 0.230 ± 0.023 |
| ppo_lag (avg-cost) | 0.018 ± 0.007 | 0.005 ± 0.002 | 0.021 ± 0.006 | 0.456 ± 0.000 | 0.672 ± 0.007 | 0.000 ± 0.000 | 0.003 ± 0.001 | 0.024 ± 0.007 |
| safeslice_like [5] | 0.033 ± 0.021 | 0.015 ± 0.010 | 0.025 ± 0.010 | 0.456 ± 0.000 | 0.644 ± 0.008 | 0.000 ± 0.000 | 0.591 ± 0.020 | 0.132 ± 0.084 |
| cvar_ppo (allocator only) | 0.006 ± 0.002 | 0.002 ± 0.001 | 0.011 ± 0.005 | 0.457 ± 0.000 | 0.643 ± 0.003 | 0.000 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.005 |
| **Safe-Slice (rule planner)** | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.001 | 0.457 ± 0.000 | 0.638 ± 0.002 | 0.401 ± 0.100 | 0.086 ± 0.020 | 0.005 ± 0.001 |
| abl: no verifier | 0.006 ± 0.002 | 0.002 ± 0.001 | 0.011 ± 0.005 | 0.457 ± 0.000 | 0.643 ± 0.003 | 0.000 ± 0.000 | 0.043 ± 0.004 | 0.010 ± 0.005 |
| abl: no shift detector | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.001 | 0.457 ± 0.000 | 0.638 ± 0.002 | 0.401 ± 0.100 | 0.087 ± 0.028 | 0.005 ± 0.001 |
| abl: avg-cost allocator | 0.003 ± 0.000 | 0.001 ± 0.000 | 0.008 ± 0.001 | 0.457 ± 0.000 | 0.657 ± 0.003 | 0.811 ± 0.105 | 0.086 ± 0.007 | 0.007 ± 0.001 |

## Abrupt surge (`surge`)

| Method | SLA violation rate | CVaR95 of SLA shortfall | Worst-step shortfall | Utilisation | Reward | Repair rate | Decision p95 (ms) | pooled CVaR99 |
|---|---|---|---|---|---|---|---|---|
| equal split | 0.407 | 0.146 | 0.170 | 0.417 | 0.417 | 0.000 | 0.000 | 0.262 |
| proportional | 0.259 | 0.416 | 0.451 | 0.475 | 0.475 | 0.000 | 0.000 | 0.473 |
| priority heuristic | 0.140 | 0.094 | 0.154 | 0.467 | 0.674 | 0.000 | 0.002 | 0.284 |
| ppo | 0.791 ± 0.081 | 0.256 ± 0.033 | 0.304 ± 0.029 | 0.443 ± 0.003 | 0.702 ± 0.002 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.390 ± 0.071 |
| ppo_lag (avg-cost) | 0.170 ± 0.020 | 0.100 ± 0.006 | 0.153 ± 0.008 | 0.465 ± 0.002 | 0.677 ± 0.006 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.230 ± 0.012 |
| safeslice_like [5] | 0.204 ± 0.038 | 0.169 ± 0.023 | 0.207 ± 0.018 | 0.469 ± 0.001 | 0.643 ± 0.008 | 0.000 ± 0.000 | 0.259 ± 0.042 | 0.348 ± 0.004 |
| cvar_ppo (allocator only) | 0.113 ± 0.008 | 0.075 ± 0.003 | 0.124 ± 0.007 | 0.468 ± 0.001 | 0.653 ± 0.003 | 0.000 ± 0.000 | 0.002 ± 0.000 | 0.200 ± 0.009 |
| **Safe-Slice (rule planner)** | 0.088 ± 0.002 | 0.093 ± 0.001 | 0.138 ± 0.003 | 0.468 ± 0.000 | 0.637 ± 0.002 | 0.505 ± 0.077 | 0.081 ± 0.009 | 0.365 ± 0.000 |
| abl: no verifier | 0.101 ± 0.009 | 0.069 ± 0.004 | 0.119 ± 0.006 | 0.469 ± 0.001 | 0.646 ± 0.002 | 0.000 ± 0.000 | 0.028 ± 0.002 | 0.200 ± 0.014 |
| abl: no shift detector | 0.082 ± 0.002 | 0.073 ± 0.001 | 0.119 ± 0.003 | 0.470 ± 0.000 | 0.646 ± 0.002 | 0.526 ± 0.087 | 0.078 ± 0.010 | 0.279 ± 0.000 |
| abl: avg-cost allocator | 0.098 ± 0.003 | 0.099 ± 0.001 | 0.151 ± 0.003 | 0.467 ± 0.000 | 0.657 ± 0.003 | 0.815 ± 0.064 | 0.077 ± 0.009 | 0.365 ± 0.000 |

## Degradation under shift (violation rate, shifted − in-distribution)

| Method | Temporal shift (holidays) | Spatial shift (unseen hot sites) | Abrupt surge |
|---|---|---|---|
| equal split | -0.229 | +0.087 | +0.040 |
| proportional | -0.035 | -0.018 | +0.072 |
| priority heuristic | +0.010 | -0.073 | +0.062 |
| ppo | -0.057 | -0.019 | +0.024 |
| ppo_lag (avg-cost) | -0.025 | -0.057 | +0.095 |
| safeslice_like [5] | -0.019 | -0.032 | +0.139 |
| cvar_ppo (allocator only) | -0.003 | -0.026 | +0.082 |
| Safe-Slice (rule planner) | -0.008 | -0.015 | +0.071 |
| abl: no verifier | -0.008 | -0.025 | +0.070 |
| abl: no shift detector | -0.009 | -0.015 | +0.064 |
| abl: avg-cost allocator | -0.014 | -0.025 | +0.070 |

## Abrupt surge: behaviour inside the surge window

| Method | violation rate in surge (surged slice) | recovery time (min) | CVaR95 in surge | surges detected | detection delay (min) |
|---|---|---|---|---|---|
| equal split | 0.511 | 116.281 | 0.156 | – | – |
| proportional | 0.246 | 52.406 | 0.147 | – | – |
| priority heuristic | 0.264 | 56.188 | 0.133 | – | – |
| ppo | 0.462 ± 0.054 | 104.694 ± 10.578 | 0.263 ± 0.027 | – | – |
| ppo_lag (avg-cost) | 0.326 ± 0.023 | 74.450 ± 2.964 | 0.137 ± 0.009 | – | – |
| safeslice_like [5] | 0.471 ± 0.056 | 94.119 ± 9.967 | 0.197 ± 0.020 | – | – |
| cvar_ppo (allocator only) | 0.288 ± 0.015 | 67.787 ± 4.243 | 0.108 ± 0.006 | – | – |
| Safe-Slice (rule planner) | 0.226 ± 0.001 | 50.862 ± 0.176 | 0.123 ± 0.002 | 0.644 ± 0.000 | 78.835 ± 0.000 |
| abl: no verifier | 0.291 ± 0.014 | 68.013 ± 3.958 | 0.103 ± 0.005 | 0.644 ± 0.000 | 78.835 ± 0.000 |
| abl: no shift detector | 0.232 ± 0.001 | 50.612 ± 0.167 | 0.104 ± 0.003 | – | – |
| abl: avg-cost allocator | 0.232 ± 0.001 | 51.769 ± 0.183 | 0.134 ± 0.003 | 0.644 ± 0.000 | 78.835 ± 0.000 |

Shift-detector false-alarm rate on in-distribution test episodes (fraction of episodes with any alarm): Safe-Slice (rule planner): 0.14, abl: avg-cost allocator: 0.14, abl: no verifier: 0.14

## Paired comparison: Safe-Slice (rule planner) minus baseline

Difference in per-episode metric, paired on the same episode and seed; 95% bootstrap CI.

| Baseline | Split | Δ violation rate [95% CI] | Δ CVaR95 [95% CI] | Δ utilisation [95% CI] |
|---|---|---|---|---|
| cvar_ppo (allocator only) | id_test | -0.015 [-0.016, -0.014] | -0.007 [-0.008, -0.006] | +0.001 [+0.001, +0.001] |
| cvar_ppo (allocator only) | temporal_shift | -0.019 [-0.021, -0.018] | -0.011 [-0.013, -0.010] | +0.001 [+0.001, +0.001] |
| cvar_ppo (allocator only) | spatial_shift | -0.004 [-0.004, -0.003] | -0.001 [-0.001, -0.001] | +0.000 [+0.000, +0.000] |
| cvar_ppo (allocator only) | surge | -0.026 [-0.027, -0.024] | +0.018 [+0.014, +0.022] | -0.000 [-0.001, -0.000] |
| ppo_lag (avg-cost) | id_test | -0.059 [-0.061, -0.057] | -0.025 [-0.026, -0.025] | +0.002 [+0.002, +0.003] |
| ppo_lag (avg-cost) | temporal_shift | -0.042 [-0.044, -0.040] | -0.022 [-0.023, -0.021] | +0.002 [+0.002, +0.002] |
| ppo_lag (avg-cost) | spatial_shift | -0.016 [-0.018, -0.015] | -0.004 [-0.005, -0.004] | +0.001 [+0.001, +0.001] |
| ppo_lag (avg-cost) | surge | -0.082 [-0.085, -0.080] | -0.007 [-0.011, -0.003] | +0.003 [+0.002, +0.003] |
| safeslice_like [5] | id_test | -0.048 [-0.051, -0.045] | -0.025 [-0.027, -0.023] | +0.002 [+0.001, +0.002] |
| safeslice_like [5] | temporal_shift | -0.037 [-0.041, -0.033] | -0.022 [-0.025, -0.020] | +0.000 [+0.000, +0.000] |
| safeslice_like [5] | spatial_shift | -0.031 [-0.037, -0.024] | -0.014 [-0.018, -0.011] | +0.001 [+0.001, +0.001] |
| safeslice_like [5] | surge | -0.116 [-0.120, -0.112] | -0.076 [-0.080, -0.072] | -0.001 [-0.002, -0.001] |
| priority heuristic | id_test | -0.061 [-0.063, -0.060] | -0.025 [-0.026, -0.024] | +0.002 [+0.002, +0.002] |
| priority heuristic | temporal_shift | -0.079 [-0.081, -0.077] | -0.035 [-0.036, -0.034] | +0.001 [+0.001, +0.001] |
| priority heuristic | spatial_shift | -0.003 [-0.003, -0.003] | -0.001 [-0.001, -0.001] | +0.001 [+0.001, +0.001] |
| priority heuristic | surge | -0.052 [-0.054, -0.050] | -0.000 [-0.003, +0.002] | +0.000 [+0.000, +0.001] |

## LLM-in-the-loop evaluation (real Groq API calls, `openai/gpt-oss-20b`)

Fixed random subset of episodes per split ({'id_test': 2, 'spatial_shift': 2, 'surge': 2, 'temporal_shift': 2}); seed-0 allocators; every method runs on exactly the same episodes. Every LLM decision is a real API response (results/llm_episodes_decisions.jsonl, raw responses in results/llm_cache.jsonl).

**In-distribution**

| Method | violation rate | CVaR95 | worst step | utilisation | infeasible proposals | LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Safe-Slice (LLM planner) | 0.011 | 0.008 | 0.053 | 0.444 | 0.000 | 9.0 | 0.87 | 155.1 | 443 |
| abl: LLM planner, no verifier | 0.029 | 0.015 | 0.079 | 0.443 | 0.000 | 9.0 | 0.68 | 163.1 | 442 |
| LLM-only [1],[2] (no verifier) | 0.565 | 0.442 | 0.512 | 0.422 | 0.000 | 23.0 | 0.00 | 33.2 | 232 |
| equal split | 0.312 | 0.068 | 0.082 | 0.423 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| proportional | 0.181 | 0.394 | 0.432 | 0.444 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| priority heuristic | 0.094 | 0.041 | 0.096 | 0.442 | 0.000 | 0.0 | 0.02 | 0.0 | 0 |
| ppo | 0.761 | 0.191 | 0.209 | 0.422 | 0.000 | 0.0 | 0.04 | 0.1 | 0 |
| ppo_lag (avg-cost) | 0.072 | 0.036 | 0.101 | 0.440 | 0.000 | 0.0 | 0.03 | 0.1 | 0 |
| safeslice_like [5] | 0.076 | 0.022 | 0.051 | 0.441 | 0.000 | 0.0 | 8.90 | 15.9 | 975 |
| cvar_ppo (allocator only) | 0.029 | 0.015 | 0.079 | 0.443 | 0.000 | 0.0 | 0.04 | 0.1 | 0 |
| Safe-Slice (rule planner) | 0.007 | 0.008 | 0.053 | 0.443 | 0.000 | 0.0 | 0.96 | 1.4 | 2 |
| abl: no verifier | 0.018 | 0.013 | 0.079 | 0.443 | 0.000 | 0.0 | 0.71 | 0.9 | 1 |
| abl: no shift detector | 0.007 | 0.008 | 0.053 | 0.443 | 0.000 | 0.0 | 0.81 | 1.1 | 1 |
| abl: avg-cost allocator | 0.014 | 0.009 | 0.053 | 0.443 | 0.000 | 0.0 | 0.88 | 1.1 | 1 |

**Temporal shift (holidays)**

| Method | violation rate | CVaR95 | worst step | utilisation | infeasible proposals | LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Safe-Slice (LLM planner) | 0.007 | 0.002 | 0.007 | 0.277 | 0.000 | 11.0 | 0.86 | 132.0 | 427 |
| abl: LLM planner, no verifier | 0.014 | 0.007 | 0.037 | 0.276 | 0.000 | 11.0 | 0.68 | 139.5 | 908 |
| LLM-only [1],[2] (no verifier) | 0.388 | 0.357 | 0.466 | 0.270 | 0.000 | 23.0 | 0.00 | 37.6 | 256 |
| equal split | 0.000 | 0.000 | 0.000 | 0.277 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| proportional | 0.138 | 0.306 | 0.443 | 0.277 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| priority heuristic | 0.087 | 0.044 | 0.128 | 0.275 | 0.000 | 0.0 | 0.02 | 0.0 | 0 |
| ppo | 0.576 | 0.210 | 0.277 | 0.267 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| ppo_lag (avg-cost) | 0.025 | 0.022 | 0.086 | 0.276 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| safeslice_like [5] | 0.004 | 0.000 | 0.003 | 0.277 | 0.000 | 0.0 | 14.26 | 16.2 | 20 |
| cvar_ppo (allocator only) | 0.014 | 0.007 | 0.037 | 0.276 | 0.000 | 0.0 | 0.08 | 0.1 | 0 |
| Safe-Slice (rule planner) | 0.007 | 0.002 | 0.007 | 0.277 | 0.000 | 0.0 | 0.97 | 1.4 | 2 |
| abl: no verifier | 0.014 | 0.007 | 0.037 | 0.276 | 0.000 | 0.0 | 0.71 | 0.9 | 1 |
| abl: no shift detector | 0.007 | 0.002 | 0.007 | 0.277 | 0.000 | 0.0 | 0.82 | 1.1 | 3 |
| abl: avg-cost allocator | 0.011 | 0.004 | 0.020 | 0.277 | 0.000 | 0.0 | 0.90 | 1.2 | 2 |

**Spatial shift (unseen hot sites)**

| Method | violation rate | CVaR95 | worst step | utilisation | infeasible proposals | LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Safe-Slice (LLM planner) | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 8.0 | 0.86 | 1.1 | 152 |
| abl: LLM planner, no verifier | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 8.0 | 0.69 | 1.0 | 254 |
| LLM-only [1],[2] (no verifier) | 0.388 | 0.398 | 0.530 | 0.433 | 0.000 | 23.0 | 0.00 | 36.7 | 362 |
| equal split | 0.424 | 0.074 | 0.090 | 0.422 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| proportional | 0.149 | 0.323 | 0.447 | 0.451 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| priority heuristic | 0.004 | 0.000 | 0.003 | 0.450 | 0.000 | 0.0 | 0.02 | 0.0 | 0 |
| ppo | 0.696 | 0.197 | 0.232 | 0.435 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| ppo_lag (avg-cost) | 0.014 | 0.002 | 0.013 | 0.450 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| safeslice_like [5] | 0.011 | 0.002 | 0.011 | 0.450 | 0.000 | 0.0 | 8.76 | 17.0 | 23 |
| cvar_ppo (allocator only) | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 0.0 | 0.04 | 0.1 | 0 |
| Safe-Slice (rule planner) | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 0.0 | 0.98 | 1.4 | 2 |
| abl: no verifier | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 0.0 | 0.68 | 0.9 | 1 |
| abl: no shift detector | 0.000 | 0.000 | 0.000 | 0.451 | 0.000 | 0.0 | 0.81 | 1.0 | 1 |
| abl: avg-cost allocator | 0.004 | 0.000 | 0.003 | 0.451 | 0.000 | 0.0 | 0.86 | 1.1 | 2 |

**Abrupt surge**

| Method | violation rate | CVaR95 | worst step | utilisation | infeasible proposals | LLM calls/episode | decision p50 (ms) | decision p95 (ms) | decision max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Safe-Slice (LLM planner) | 0.105 | 0.079 | 0.150 | 0.465 | 0.000 | 11.0 | 0.88 | 128.3 | 709 |
| abl: LLM planner, no verifier | 0.087 | 0.063 | 0.113 | 0.468 | 0.000 | 10.5 | 0.71 | 209.0 | 1068 |
| LLM-only [1],[2] (no verifier) | 0.551 | 0.420 | 0.537 | 0.441 | 0.000 | 23.0 | 0.00 | 4419.3 | 39043 |
| equal split | 0.388 | 0.153 | 0.174 | 0.413 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| proportional | 0.315 | 0.448 | 0.449 | 0.473 | 0.000 | 0.0 | 0.00 | 0.0 | 0 |
| priority heuristic | 0.214 | 0.108 | 0.166 | 0.466 | 0.000 | 0.0 | 0.02 | 0.0 | 0 |
| ppo | 0.775 | 0.213 | 0.272 | 0.442 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| ppo_lag (avg-cost) | 0.181 | 0.091 | 0.158 | 0.458 | 0.000 | 0.0 | 0.03 | 0.0 | 0 |
| safeslice_like [5] | 0.217 | 0.150 | 0.216 | 0.468 | 0.000 | 0.0 | 12.45 | 16.2 | 18 |
| cvar_ppo (allocator only) | 0.120 | 0.065 | 0.113 | 0.464 | 0.000 | 0.0 | 0.04 | 0.1 | 0 |
| Safe-Slice (rule planner) | 0.083 | 0.072 | 0.123 | 0.468 | 0.000 | 0.0 | 0.98 | 1.5 | 2 |
| abl: no verifier | 0.087 | 0.064 | 0.113 | 0.468 | 0.000 | 0.0 | 0.70 | 0.9 | 1 |
| abl: no shift detector | 0.080 | 0.074 | 0.123 | 0.468 | 0.000 | 0.0 | 0.81 | 1.0 | 2 |
| abl: avg-cost allocator | 0.098 | 0.084 | 0.150 | 0.467 | 0.000 | 0.0 | 0.88 | 1.1 | 1 |

Invalid LLM outputs (JSON failed twice; the controller kept its previous decision): 1 of 310 calls. Tokens used: 199,738.

LLM call latency over 339 calls: median 0.72 s, p95 1.46 s, max 5.66 s (control step = 600 s).
