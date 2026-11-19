# Confirmatory results — milan

## Main table (mean ± 95% t-interval over seeds)

| Method | Split | violation | CVaR95 | reward |
|---|---|---|---|---|
| **Safe-Slice v2 (repair)** | confirm_id | 0.070 ± 0.002 | 0.034 ± 0.001 | 0.663 ± 0.007 |
| **Safe-Slice v2 (repair)** | confirm_spatial | 0.282 ± 0.002 | 0.108 ± 0.003 | 0.749 ± 0.005 |
| **Safe-Slice v2 (repair)** | confirm_surge | 0.169 ± 0.001 | 0.120 ± 0.001 | 0.685 ± 0.007 |
| Safe-Slice (rule planner) | confirm_id | 0.089 ± 0.004 | 0.042 ± 0.002 | 0.664 ± 0.007 |
| Safe-Slice (rule planner) | confirm_spatial | 0.322 ± 0.009 | 0.123 ± 0.011 | 0.750 ± 0.006 |
| Safe-Slice (rule planner) | confirm_surge | 0.196 ± 0.006 | 0.146 ± 0.008 | 0.685 ± 0.007 |
| heuristic (m=1.0) | confirm_id | 0.150 | 0.064 | 0.716 |
| heuristic (m=1.0) | confirm_spatial | 0.355 | 0.147 | 0.785 |
| heuristic (m=1.0) | confirm_surge | 0.243 | 0.173 | 0.734 |
| heuristic (m=2.0) | confirm_id | 0.090 | 0.046 | 0.671 |
| heuristic (m=2.0) | confirm_spatial | 0.310 | 0.139 | 0.753 |
| heuristic (m=2.0) | confirm_surge | 0.191 | 0.163 | 0.695 |
| heuristic+repair (m=1.0) | confirm_id | 0.131 | 0.055 | 0.715 |
| heuristic+repair (m=1.0) | confirm_spatial | 0.327 | 0.119 | 0.783 |
| heuristic+repair (m=1.0) | confirm_surge | 0.223 | 0.134 | 0.734 |
| mpc (q=0.95) | confirm_id | 0.192 | 0.073 | 0.729 |
| mpc (q=0.95) | confirm_spatial | 0.413 | 0.167 | 0.801 |
| mpc (q=0.95) | confirm_surge | 0.293 | 0.188 | 0.748 |
| mpc+shield | confirm_id | 0.142 | 0.063 | 0.718 |
| mpc+shield | confirm_spatial | 0.369 | 0.161 | 0.792 |
| mpc+shield | confirm_surge | 0.245 | 0.183 | 0.738 |
| ppo_lag (E[c]<=0.005) | confirm_id | 0.118 ± 0.007 | 0.054 ± 0.003 | 0.706 ± 0.003 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | 0.354 ± 0.012 | 0.140 ± 0.005 | 0.785 ± 0.002 |
| ppo_lag (E[c]<=0.005) | confirm_surge | 0.231 ± 0.008 | 0.164 ± 0.007 | 0.726 ± 0.003 |
| ppo_pid (E[c]<=0.005) | confirm_id | 0.077 ± 0.004 | 0.038 ± 0.001 | 0.630 ± 0.015 |
| ppo_pid (E[c]<=0.005) | confirm_spatial | 0.300 ± 0.007 | 0.122 ± 0.006 | 0.729 ± 0.012 |
| ppo_pid (E[c]<=0.005) | confirm_surge | 0.188 ± 0.006 | 0.151 ± 0.007 | 0.654 ± 0.015 |
| saute (b=0.02) | confirm_id | 0.122 ± 0.017 | 0.057 ± 0.007 | 0.685 ± 0.007 |
| saute (b=0.02) | confirm_spatial | 0.353 ± 0.009 | 0.132 ± 0.006 | 0.764 ± 0.004 |
| saute (b=0.02) | confirm_surge | 0.237 ± 0.012 | 0.161 ± 0.006 | 0.702 ± 0.005 |
| cvar_ppo (k=0.06) | confirm_id | 0.095 ± 0.007 | 0.042 ± 0.002 | 0.669 ± 0.008 |
| cvar_ppo (k=0.06) | confirm_spatial | 0.331 ± 0.012 | 0.124 ± 0.011 | 0.756 ± 0.006 |
| cvar_ppo (k=0.06) | confirm_surge | 0.204 ± 0.009 | 0.147 ± 0.010 | 0.691 ± 0.008 |
| safeslice_like [5] | confirm_id | 0.288 ± 0.044 | 0.148 ± 0.014 | 0.677 ± 0.005 |
| safeslice_like [5] | confirm_spatial | 0.540 ± 0.015 | 0.245 ± 0.009 | 0.748 ± 0.010 |
| safeslice_like [5] | confirm_surge | 0.462 ± 0.019 | 0.270 ± 0.006 | 0.689 ± 0.006 |
| oracle (perfect forecast) | confirm_id | 0.037 | 0.023 | 0.761 |
| oracle (perfect forecast) | confirm_spatial | 0.222 | 0.108 | 0.822 |
| oracle (perfect forecast) | confirm_surge | 0.129 | 0.130 | 0.777 |

## Paired tests: Safe-Slice v2 (repair) minus method (Holm over 16 comparisons per split and metric)

| Method | Split | Δ viol. | p (Holm) | Δ CVaR95 | p (Holm) | Δ reward | n |
|---|---|---|---|---|---|---|---|
| heuristic (m=1.0) | confirm_id | -0.0796 | 0.0312 | -0.0300 | 0.0312 | -0.0526 | 10 |
| heuristic (m=1.0) | confirm_spatial | -0.0732 | 0.0312 | -0.0387 | 0.0312 | -0.0360 | 10 |
| heuristic (m=1.0) | confirm_surge | -0.0740 | 0.0312 | -0.0521 | 0.0312 | -0.0491 | 10 |
| heuristic (m=2.0) | confirm_id | -0.0197 | 0.0312 | -0.0119 | 0.0312 | -0.0077 | 10 |
| heuristic (m=2.0) | confirm_spatial | -0.0282 | 0.0312 | -0.0306 | 0.0312 | -0.0037 | 10 |
| heuristic (m=2.0) | confirm_surge | -0.0216 | 0.0312 | -0.0423 | 0.0312 | -0.0092 | 10 |
| mpc (q=0.95) | confirm_id | -0.1216 | 0.0312 | -0.0388 | 0.0312 | -0.0661 | 10 |
| mpc (q=0.95) | confirm_spatial | -0.1315 | 0.0312 | -0.0588 | 0.0312 | -0.0518 | 10 |
| mpc (q=0.95) | confirm_surge | -0.1240 | 0.0312 | -0.0674 | 0.0312 | -0.0629 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_id | -0.0481 | 0.0312 | -0.0207 | 0.0312 | -0.0425 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | -0.0723 | 0.0312 | -0.0317 | 0.0312 | -0.0359 | 10 |
| ppo_lag (E[c]<=0.005) | confirm_surge | -0.0620 | 0.0312 | -0.0436 | 0.0312 | -0.0403 | 10 |
| cvar_ppo (k=0.06) | confirm_id | -0.0248 | 0.0312 | -0.0080 | 0.0312 | -0.0056 | 10 |
| cvar_ppo (k=0.06) | confirm_spatial | -0.0495 | 0.0312 | -0.0157 | 0.0312 | -0.0066 | 10 |
| cvar_ppo (k=0.06) | confirm_surge | -0.0353 | 0.0312 | -0.0267 | 0.0312 | -0.0052 | 10 |
| safeslice_like [5] | confirm_id | -0.2178 | 0.0312 | -0.1146 | 0.0312 | -0.0141 | 10 |
| safeslice_like [5] | confirm_spatial | -0.2580 | 0.0312 | -0.1375 | 0.0312 | +0.0014 | 10 |
| safeslice_like [5] | confirm_surge | -0.2929 | 0.0312 | -0.1495 | 0.0312 | -0.0033 | 10 |
| abl: no verifier | confirm_id | -0.0247 | 0.0312 | -0.0080 | 0.0312 | -0.0054 | 10 |
| abl: no verifier | confirm_spatial | -0.0493 | 0.0312 | -0.0156 | 0.0312 | -0.0063 | 10 |
| abl: no verifier | confirm_surge | -0.0343 | 0.0312 | -0.0257 | 0.0312 | -0.0041 | 10 |
| abl: fixed shield (no ACI) | confirm_id | -0.0202 | 0.0312 | -0.0079 | 0.0312 | -0.0005 | 10 |
| abl: fixed shield (no ACI) | confirm_spatial | -0.0419 | 0.0312 | -0.0152 | 0.0312 | -0.0011 | 10 |
| abl: fixed shield (no ACI) | confirm_surge | -0.0273 | 0.0312 | -0.0252 | 0.0312 | +0.0002 | 10 |
| abl: shrink instead of defer | confirm_id | -0.0184 | 0.0312 | -0.0110 | 0.0312 | -0.0008 | 10 |
| abl: shrink instead of defer | confirm_spatial | -0.0294 | 0.0312 | -0.0292 | 0.0312 | -0.0022 | 10 |
| abl: shrink instead of defer | confirm_surge | -0.0231 | 0.0312 | -0.0415 | 0.0312 | -0.0012 | 10 |
| abl: no detector/planner | confirm_id | -0.0188 | 0.0312 | -0.0079 | 0.0312 | -0.0007 | 10 |
| abl: no detector/planner | confirm_spatial | -0.0399 | 0.0312 | -0.0153 | 0.0312 | -0.0015 | 10 |
| abl: no detector/planner | confirm_surge | -0.0264 | 0.0312 | -0.0262 | 0.0312 | -0.0010 | 10 |
| abl: avg-cost allocator | confirm_id | -0.0259 | 0.0312 | -0.0140 | 0.0312 | -0.0335 | 10 |
| abl: avg-cost allocator | confirm_spatial | -0.0432 | 0.0312 | -0.0235 | 0.0312 | -0.0264 | 10 |
| abl: avg-cost allocator | confirm_surge | -0.0361 | 0.0312 | -0.0388 | 0.0312 | -0.0310 | 10 |
| saute (b=0.02) | confirm_id | -0.0516 | 0.0312 | -0.0228 | 0.0312 | -0.0220 | 10 |
| saute (b=0.02) | confirm_spatial | -0.0711 | 0.0312 | -0.0236 | 0.0312 | -0.0142 | 10 |
| saute (b=0.02) | confirm_surge | -0.0676 | 0.0312 | -0.0408 | 0.0312 | -0.0170 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_id | -0.0070 | 0.0312 | -0.0041 | 0.0312 | +0.0335 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_spatial | -0.0180 | 0.0312 | -0.0145 | 0.0312 | +0.0209 | 10 |
| ppo_pid (E[c]<=0.005) | confirm_surge | -0.0189 | 0.0312 | -0.0304 | 0.0312 | +0.0309 | 10 |
| mpc+shield | confirm_id | -0.0719 | 0.0312 | -0.0295 | 0.0312 | -0.0546 | 10 |
| mpc+shield | confirm_spatial | -0.0868 | 0.0312 | -0.0534 | 0.0312 | -0.0425 | 10 |
| mpc+shield | confirm_surge | -0.0762 | 0.0312 | -0.0629 | 0.0312 | -0.0526 | 10 |
| heuristic+repair (m=1.0) | confirm_id | -0.0605 | 0.0312 | -0.0213 | 0.0312 | -0.0524 | 10 |
| heuristic+repair (m=1.0) | confirm_spatial | -0.0454 | 0.0312 | -0.0112 | 0.0312 | -0.0337 | 10 |
| heuristic+repair (m=1.0) | confirm_surge | -0.0541 | 0.0312 | -0.0134 | 0.0312 | -0.0483 | 10 |
| Safe-Slice (rule planner) | confirm_id | -0.0189 | 0.0312 | -0.0079 | 0.0312 | -0.0005 | 10 |
| Safe-Slice (rule planner) | confirm_spatial | -0.0399 | 0.0312 | -0.0153 | 0.0312 | -0.0008 | 10 |
| Safe-Slice (rule planner) | confirm_surge | -0.0270 | 0.0312 | -0.0252 | 0.0312 | +0.0003 | 10 |

## Matched reward: Safe-Slice v2 CVaR95 minus family CVaR95 interpolated at v2's reward

| Family | Split | Δ CVaR95 | p | p (Holm) | seeds in range |
|---|---|---|---|---|---|
| priority heuristic | confirm_surge | -0.0421 | 1 | 1 | 1 |
| chance-constrained MPC | confirm_surge | +nan | 1 | 1 | 0 |
| PPO-Lagrangian (avg-cost) | confirm_surge | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_surge | -0.0233 | 0.0156 | 0.0781 | 7 |
| Saute-RL | confirm_surge | -0.0470 | 0.00195 | 0.0117 | 10 |
| PPO-PID Lagrangian | confirm_surge | -0.0261 | 0.125 | 0.5 | 4 |
| priority heuristic | confirm_spatial | -0.0306 | 0.25 | 1 | 3 |
| chance-constrained MPC | confirm_spatial | +nan | 1 | 1 | 0 |
| PPO-Lagrangian (avg-cost) | confirm_spatial | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_spatial | -0.0171 | 0.25 | 1 | 3 |
| Saute-RL | confirm_spatial | -0.0259 | 0.00195 | 0.0117 | 10 |
| PPO-PID Lagrangian | confirm_spatial | -0.0147 | 0.0625 | 0.312 | 5 |

## C9: CVaR95 ranking, M/M/1 vs calibrated URLLC model (model mismatch)

| Split | Spearman ρ | methods |
|---|---|---|
| confirm_id | 0.994 | 36 |
| confirm_spatial | 0.997 | 36 |
| confirm_surge | 0.999 | 36 |

## C1: Theorem 1 per episode and slice

136800 (episode, slice) cases, 0 with the ACI upper clip active (not covered). Bound holds on 1.0000 of the rest; mean violation 0.075 vs mean bound 0.577; mean ρ 0.249.

## C7: Theorem 2 (greedy = exhaustive grid optimum)

1090 infeasible steps; max |greedy − grid optimum| = 0.00e+00; greedy − 10× finer grid: max 7.44e-05.

## Shift severity (squared MMD to training demand)

| Split | MMD² |
|---|---|
| confirm_id | 0.0034 |
| confirm_spatial | 0.0195 |
| confirm_surge | 0.0034 |

## Claims (this dataset)

| Claim | Cells | Supported here |
|---|---|---|
| C6 | {'confirm_surge': True, 'confirm_spatial': True} | yes |
| C11 vs mpc+shield | {'confirm_surge': True} | yes |
| C11 vs heuristic+repair (m=1.0) | {'confirm_surge': True} | yes |
| C2+C8 vs priority heuristic | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs chance-constrained MPC | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs PPO-Lagrangian (avg-cost) | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs CVaR-PPO, no verifier | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C8 vs Saute-RL | {'confirm_surge': True, 'confirm_spatial': True} | yes |
| C8 vs PPO-PID Lagrangian | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C9 | {'confirm_id': 0.994, 'confirm_spatial': 0.997, 'confirm_surge': 0.999} | yes |
| C1 | holds 136800/136800 | yes |
| C7 (Theorem 2) | max gap 0.0e+00 | yes |
