# Confirmatory results — trentino

## Main table (mean ± 95% t-interval over seeds)

| Method | Split | violation | CVaR95 | reward |
|---|---|---|---|---|
| **Safe-Slice v2 (repair)** | confirm_id | 0.225 ± 0.003 | 0.127 ± 0.001 | 0.689 ± 0.003 |
| **Safe-Slice v2 (repair)** | confirm_spatial | 0.435 ± 0.003 | 0.209 ± 0.004 | 0.770 ± 0.003 |
| **Safe-Slice v2 (repair)** | confirm_surge | 0.310 ± 0.002 | 0.229 ± 0.003 | 0.710 ± 0.003 |
| Safe-Slice (rule planner) | confirm_id | 0.249 ± 0.006 | 0.137 ± 0.002 | 0.695 ± 0.004 |
| Safe-Slice (rule planner) | confirm_spatial | 0.461 ± 0.007 | 0.221 ± 0.005 | 0.774 ± 0.004 |
| Safe-Slice (rule planner) | confirm_surge | 0.333 ± 0.005 | 0.251 ± 0.007 | 0.714 ± 0.003 |
| heuristic (m=1.0) | confirm_id | 0.299 | 0.185 | 0.712 |
| heuristic (m=1.0) | confirm_spatial | 0.493 | 0.259 | 0.790 |
| heuristic (m=1.0) | confirm_surge | 0.377 | 0.312 | 0.731 |
| heuristic (m=2.0) | confirm_id | 0.263 | 0.176 | 0.668 |
| heuristic (m=2.0) | confirm_spatial | 0.469 | 0.257 | 0.753 |
| heuristic (m=2.0) | confirm_surge | 0.344 | 0.308 | 0.688 |
| heuristic+repair (m=1.0) | confirm_id | 0.261 | 0.147 | 0.711 |
| heuristic+repair (m=1.0) | confirm_spatial | 0.460 | 0.212 | 0.786 |
| heuristic+repair (m=1.0) | confirm_surge | 0.344 | 0.238 | 0.729 |
| mpc (q=0.95) | confirm_id | 0.352 | 0.193 | 0.745 |
| mpc (q=0.95) | confirm_spatial | 0.554 | 0.289 | 0.819 |
| mpc (q=0.95) | confirm_surge | 0.428 | 0.315 | 0.764 |
| mpc+shield | confirm_id | 0.324 | 0.187 | 0.729 |
| mpc+shield | confirm_spatial | 0.529 | 0.288 | 0.807 |
| mpc+shield | confirm_surge | 0.401 | 0.314 | 0.748 |
| ppo_lag (E[c]<=0.005) | confirm_id | 0.262 ± 0.009 | 0.150 ± 0.002 | 0.730 ± 0.002 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | 0.468 ± 0.010 | 0.239 ± 0.006 | 0.806 ± 0.002 |
| ppo_lag (E[c]<=0.005) | confirm_surge | 0.348 ± 0.008 | 0.268 ± 0.004 | 0.749 ± 0.002 |
| ppo_pid (E[c]<=0.005) | confirm_id | 0.226 ± 0.003 | 0.135 ± 0.003 | 0.680 ± 0.008 |
| ppo_pid (E[c]<=0.005) | confirm_spatial | 0.439 ± 0.005 | 0.222 ± 0.006 | 0.766 ± 0.007 |
| ppo_pid (E[c]<=0.005) | confirm_surge | 0.313 ± 0.003 | 0.257 ± 0.008 | 0.701 ± 0.008 |
| saute (b=0.02) | confirm_id | 0.279 ± 0.014 | 0.152 ± 0.004 | 0.719 ± 0.002 |
| saute (b=0.02) | confirm_spatial | 0.494 ± 0.019 | 0.231 ± 0.005 | 0.790 ± 0.004 |
| saute (b=0.02) | confirm_surge | 0.363 ± 0.012 | 0.270 ± 0.006 | 0.733 ± 0.004 |
| cvar_ppo (k=0.06) | confirm_id | 0.254 ± 0.007 | 0.138 ± 0.002 | 0.704 ± 0.005 |
| cvar_ppo (k=0.06) | confirm_spatial | 0.465 ± 0.008 | 0.221 ± 0.005 | 0.782 ± 0.004 |
| cvar_ppo (k=0.06) | confirm_surge | 0.337 ± 0.006 | 0.251 ± 0.007 | 0.723 ± 0.005 |
| safeslice_like [5] | confirm_id | 0.547 ± 0.033 | 0.273 ± 0.012 | 0.698 ± 0.006 |
| safeslice_like [5] | confirm_spatial | 0.687 ± 0.011 | 0.345 ± 0.015 | 0.768 ± 0.007 |
| safeslice_like [5] | confirm_surge | 0.625 ± 0.017 | 0.360 ± 0.010 | 0.710 ± 0.007 |
| oracle (perfect forecast) | confirm_id | 0.135 | 0.103 | 0.800 |
| oracle (perfect forecast) | confirm_spatial | 0.336 | 0.195 | 0.852 |
| oracle (perfect forecast) | confirm_surge | 0.226 | 0.241 | 0.813 |

## Paired tests: Safe-Slice v2 (repair) minus method (Holm over 16 comparisons per split and metric)

| Method | Split | Δ viol. | p (Holm) | Δ CVaR95 | p (Holm) | Δ reward | n |
|---|---|---|---|---|---|---|---|
| heuristic (m=1.0) | confirm_id | -0.0737 | 0.0312 | -0.0582 | 0.0312 | -0.0227 | 10 |
| heuristic (m=1.0) | confirm_spatial | -0.0581 | 0.0312 | -0.0499 | 0.0312 | -0.0193 | 10 |
| heuristic (m=1.0) | confirm_surge | -0.0669 | 0.0312 | -0.0826 | 0.0312 | -0.0205 | 10 |
| heuristic (m=2.0) | confirm_id | -0.0378 | 0.0312 | -0.0484 | 0.0312 | +0.0216 | 10 |
| heuristic (m=2.0) | confirm_spatial | -0.0332 | 0.0312 | -0.0480 | 0.0312 | +0.0175 | 10 |
| heuristic (m=2.0) | confirm_surge | -0.0341 | 0.0312 | -0.0787 | 0.0312 | +0.0225 | 10 |
| mpc (q=0.95) | confirm_id | -0.1274 | 0.0312 | -0.0654 | 0.0312 | -0.0558 | 10 |
| mpc (q=0.95) | confirm_spatial | -0.1185 | 0.0312 | -0.0796 | 0.0312 | -0.0489 | 10 |
| mpc (q=0.95) | confirm_surge | -0.1183 | 0.0312 | -0.0861 | 0.0312 | -0.0538 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_id | -0.0372 | 0.0312 | -0.0229 | 0.0312 | -0.0410 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | -0.0322 | 0.0312 | -0.0295 | 0.0312 | -0.0357 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_surge | -0.0373 | 0.0312 | -0.0382 | 0.0312 | -0.0390 | 10 |
| cvar_ppo (k=0.06) | confirm_id | -0.0288 | 0.0312 | -0.0106 | 0.0312 | -0.0147 | 10 |
| cvar_ppo (k=0.06) | confirm_spatial | -0.0295 | 0.0312 | -0.0116 | 0.0312 | -0.0120 | 10 |
| cvar_ppo (k=0.06) | confirm_surge | -0.0267 | 0.0312 | -0.0221 | 0.0312 | -0.0132 | 10 |
| safeslice_like [5] | confirm_id | -0.3224 | 0.0312 | -0.1462 | 0.0312 | -0.0089 | 10 |
| safeslice_like [5] | confirm_spatial | -0.2515 | 0.0312 | -0.1356 | 0.0312 | +0.0025 | 10 |
| safeslice_like [5] | confirm_surge | -0.3144 | 0.0312 | -0.1310 | 0.0312 | -0.0003 | 10 |
| abl: no verifier | confirm_id | -0.0288 | 0.0312 | -0.0106 | 0.0312 | -0.0145 | 10 |
| abl: no verifier | confirm_spatial | -0.0294 | 0.0312 | -0.0116 | 0.0312 | -0.0119 | 10 |
| abl: no verifier | confirm_surge | -0.0267 | 0.0312 | -0.0221 | 0.0312 | -0.0130 | 10 |
| abl: fixed shield (no ACI) | confirm_id | -0.0248 | 0.0312 | -0.0103 | 0.0312 | -0.0047 | 10 |
| abl: fixed shield (no ACI) | confirm_spatial | -0.0261 | 0.0312 | -0.0117 | 0.0312 | -0.0031 | 10 |
| abl: fixed shield (no ACI) | confirm_surge | -0.0227 | 0.0312 | -0.0221 | 0.0312 | -0.0036 | 10 |
| abl: shrink instead of defer | confirm_id | -0.0490 | 0.0312 | -0.0505 | 0.0312 | +0.0003 | 10 |
| abl: shrink instead of defer | confirm_spatial | -0.0397 | 0.0312 | -0.0487 | 0.0312 | -0.0008 | 10 |
| abl: shrink instead of defer | confirm_surge | -0.0442 | 0.0312 | -0.0801 | 0.0312 | +0.0017 | 10 |
| abl: no detector/planner | confirm_id | -0.0244 | 0.0312 | -0.0104 | 0.0312 | -0.0055 | 10 |
| abl: no detector/planner | confirm_spatial | -0.0255 | 0.0312 | -0.0116 | 0.0312 | -0.0043 | 10 |
| abl: no detector/planner | confirm_surge | -0.0224 | 0.0312 | -0.0221 | 0.0312 | -0.0044 | 10 |
| abl: avg-cost allocator | confirm_id | -0.0256 | 0.0312 | -0.0209 | 0.0312 | -0.0251 | 10 |
| abl: avg-cost allocator | confirm_spatial | -0.0226 | 0.0312 | -0.0294 | 0.0312 | -0.0226 | 10 |
| abl: avg-cost allocator | confirm_surge | -0.0257 | 0.0312 | -0.0380 | 0.0312 | -0.0236 | 10 |
| saute (b=0.02) | confirm_id | -0.0540 | 0.0312 | -0.0253 | 0.0312 | -0.0295 | 10 |
| saute (b=0.02) | confirm_spatial | -0.0585 | 0.0312 | -0.0222 | 0.0312 | -0.0195 | 10 |
| saute (b=0.02) | confirm_surge | -0.0528 | 0.0312 | -0.0409 | 0.0312 | -0.0228 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_id | -0.0011 | 0.432 | -0.0081 | 0.0312 | +0.0092 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_spatial | -0.0038 | 0.0645 | -0.0129 | 0.0312 | +0.0039 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_surge | -0.0032 | 0.0312 | -0.0280 | 0.0312 | +0.0095 | 10 |
| mpc+shield | confirm_id | -0.0992 | 0.0312 | -0.0601 | 0.0312 | -0.0397 | 10 |
| mpc+shield | confirm_spatial | -0.0935 | 0.0312 | -0.0789 | 0.0312 | -0.0366 | 10 |
| mpc+shield | confirm_surge | -0.0905 | 0.0312 | -0.0845 | 0.0312 | -0.0381 | 10 |
| heuristic+repair (m=1.0) | confirm_id | -0.0358 | 0.0312 | -0.0196 | 0.0312 | -0.0216 | 10 |
| heuristic+repair (m=1.0) | confirm_spatial | -0.0247 | 0.0312 | -0.0031 | 0.105 | -0.0157 | 10 |
| heuristic+repair (m=1.0) | confirm_surge | -0.0339 | 0.0312 | -0.0085 | 0.0312 | -0.0194 | 10 |
| Safe-Slice (rule planner) | confirm_id | -0.0244 | 0.0312 | -0.0103 | 0.0312 | -0.0052 | 10 |
| Safe-Slice (rule planner) | confirm_spatial | -0.0255 | 0.0312 | -0.0116 | 0.0312 | -0.0042 | 10 |
| Safe-Slice (rule planner) | confirm_surge | -0.0224 | 0.0312 | -0.0221 | 0.0312 | -0.0041 | 10 |

## Matched reward: Safe-Slice v2 CVaR95 minus family CVaR95 interpolated at v2's reward

| Family | Split | Δ CVaR95 | p | p (Holm) | seeds in range |
|---|---|---|---|---|---|
| priority heuristic | confirm_surge | -0.0803 | 0.00195 | 0.0117 | 10 |
| chance-constrained MPC | confirm_surge | +nan | 1 | 1 | 0 |
| PPO-Lagrangian (avg-cost) | confirm_surge | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_surge | +nan | 1 | 1 | 0 |
| Saute-RL | confirm_surge | -0.0545 | 0.0156 | 0.0625 | 7 |
| PPO-PID Lagrangian | confirm_surge | -0.0296 | 0.00391 | 0.0195 | 9 |
| priority heuristic | confirm_spatial | -0.0488 | 0.00195 | 0.0117 | 10 |
| chance-constrained MPC | confirm_spatial | +nan | 1 | 1 | 0 |
| PPO-Lagrangian (avg-cost) | confirm_spatial | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_spatial | +nan | 1 | 1 | 0 |
| Saute-RL | confirm_spatial | -0.0306 | 0.0312 | 0.125 | 6 |
| PPO-PID Lagrangian | confirm_spatial | -0.0142 | 0.00195 | 0.0117 | 10 |

## C9: CVaR95 ranking, M/M/1 vs calibrated URLLC model (model mismatch)

| Split | Spearman ρ | methods |
|---|---|---|
| confirm_id | 0.998 | 36 |
| confirm_spatial | 0.999 | 36 |
| confirm_surge | 0.999 | 36 |

## C1: Theorem 1 per episode and slice

136800 (episode, slice) cases, 0 with the ACI upper clip active (not covered). Bound holds on 1.0000 of the rest; mean violation 0.150 vs mean bound 0.905; mean ρ 0.578.

## C7: Theorem 2 (greedy = exhaustive grid optimum)

1806 infeasible steps; max |greedy − grid optimum| = 0.00e+00; greedy − 10× finer grid: max 4.43e-05.

## Shift severity (squared MMD to training demand)

| Split | MMD² |
|---|---|
| confirm_id | 0.0078 |
| confirm_spatial | 0.0506 |
| confirm_surge | 0.0078 |

## Claims (this dataset)

| Claim | Cells | Supported here |
|---|---|---|
| C6 | {'confirm_surge': True, 'confirm_spatial': True} | yes |
| C11 vs mpc+shield | {'confirm_surge': True} | yes |
| C11 vs heuristic+repair (m=1.0) | {'confirm_surge': True} | yes |
| C2+C8 vs priority heuristic | {'confirm_surge': True, 'confirm_spatial': True} | yes |
| C2+C8 vs chance-constrained MPC | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs PPO-Lagrangian (avg-cost) | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs CVaR-PPO, no verifier | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C8 vs Saute-RL | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C8 vs PPO-PID Lagrangian | {'confirm_surge': True, 'confirm_spatial': True} | yes |
| C9 | {'confirm_id': 0.998, 'confirm_spatial': 0.999, 'confirm_surge': 0.999} | yes |
| C1 | holds 136800/136800 | yes |
| C7 (Theorem 2) | max gap 0.0e+00 | yes |
