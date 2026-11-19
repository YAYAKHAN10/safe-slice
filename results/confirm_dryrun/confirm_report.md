# Confirmatory results — milan (DRY RUN on development splits)

## Main table (mean ± 95% t-interval over seeds)

| Method | Split | violation | CVaR95 | reward |
|---|---|---|---|---|
| **Safe-Slice v2 (repair)** | confirm_id | 0.060 ± 0.020 | 0.025 ± 0.005 | 0.685 ± 0.107 |
| **Safe-Slice v2 (repair)** | confirm_spatial | 0.321 ± 0.032 | 0.117 ± 0.029 | 0.769 ± 0.064 |
| **Safe-Slice v2 (repair)** | confirm_surge | 0.172 ± 0.014 | 0.109 ± 0.011 | 0.708 ± 0.095 |
| Safe-Slice (rule planner) | confirm_id | 0.077 ± 0.030 | 0.030 ± 0.005 | 0.686 ± 0.112 |
| Safe-Slice (rule planner) | confirm_spatial | 0.361 ± 0.127 | 0.132 ± 0.033 | 0.771 ± 0.066 |
| Safe-Slice (rule planner) | confirm_surge | 0.195 ± 0.066 | 0.127 ± 0.004 | 0.709 ± 0.098 |
| heuristic (m=1.0) | confirm_id | 0.141 | 0.052 | 0.720 |
| heuristic (m=1.0) | confirm_spatial | 0.399 | 0.155 | 0.799 |
| heuristic (m=1.0) | confirm_surge | 0.247 | 0.156 | 0.742 |
| heuristic (m=2.0) | confirm_id | 0.079 | 0.034 | 0.678 |
| heuristic (m=2.0) | confirm_spatial | 0.360 | 0.150 | 0.770 |
| heuristic (m=2.0) | confirm_surge | 0.196 | 0.149 | 0.705 |
| heuristic+repair (m=1.0) | confirm_id | 0.120 | 0.046 | 0.721 |
| heuristic+repair (m=1.0) | confirm_spatial | 0.359 | 0.126 | 0.795 |
| heuristic+repair (m=1.0) | confirm_surge | 0.222 | 0.124 | 0.741 |
| mpc+shield | confirm_id | 0.139 | 0.048 | 0.724 |
| mpc+shield | confirm_spatial | 0.413 | 0.180 | 0.806 |
| mpc+shield | confirm_surge | 0.257 | 0.175 | 0.747 |
| ppo_lag (E[c]<=0.005) | confirm_id | 0.110 ± 0.029 | 0.043 ± 0.002 | 0.723 ± 0.015 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | 0.425 ± 0.047 | 0.166 ± 0.013 | 0.804 ± 0.003 |
| ppo_lag (E[c]<=0.005) | confirm_surge | 0.233 ± 0.002 | 0.154 ± 0.001 | 0.745 ± 0.013 |
| cvar_ppo (k=0.06) | confirm_id | 0.081 ± 0.085 | 0.031 ± 0.028 | 0.694 ± 0.138 |
| cvar_ppo (k=0.06) | confirm_spatial | 0.374 ± 0.251 | 0.134 ± 0.072 | 0.779 ± 0.091 |
| cvar_ppo (k=0.06) | confirm_surge | 0.200 ± 0.106 | 0.127 ± 0.001 | 0.716 ± 0.122 |
| oracle (perfect forecast) | confirm_id | 0.020 | 0.011 | 0.772 |
| oracle (perfect forecast) | confirm_spatial | 0.254 | 0.122 | 0.833 |
| oracle (perfect forecast) | confirm_surge | 0.120 | 0.110 | 0.788 |

## Paired tests: Safe-Slice v2 (repair) minus method (Holm over 7 comparisons per split and metric)

| Method | Split | Δ viol. | p (Holm) | Δ CVaR95 | p (Holm) | Δ reward | n |
|---|---|---|---|---|---|---|---|
| heuristic (m=1.0) | confirm_id | -0.0808 | 1 | -0.0278 | 1 | -0.0350 | 2 |
| heuristic (m=1.0) | confirm_spatial | -0.0774 | 1 | -0.0374 | 1 | -0.0293 | 2 |
| heuristic (m=1.0) | confirm_surge | -0.0754 | 1 | -0.0469 | 1 | -0.0338 | 2 |
| heuristic (m=2.0) | confirm_id | -0.0197 | 1 | -0.0091 | 1 | +0.0073 | 2 |
| heuristic (m=2.0) | confirm_spatial | -0.0387 | 1 | -0.0325 | 1 | -0.0005 | 2 |
| heuristic (m=2.0) | confirm_surge | -0.0241 | 1 | -0.0401 | 1 | +0.0030 | 2 |
| ppo_lag (E[c]<=0.005) | confirm_id | -0.0503 | 1 | -0.0185 | 1 | -0.0372 | 2 |
| ppo_lag (E[c]<=0.005) | confirm_spatial | -0.1042 | 1 | -0.0487 | 1 | -0.0346 | 2 |
| ppo_lag (E[c]<=0.005) | confirm_surge | -0.0612 | 1 | -0.0453 | 1 | -0.0364 | 2 |
| cvar_ppo (k=0.06) | confirm_id | -0.0216 | 1 | -0.0059 | 1 | -0.0083 | 2 |
| cvar_ppo (k=0.06) | confirm_spatial | -0.0529 | 1 | -0.0168 | 1 | -0.0092 | 2 |
| cvar_ppo (k=0.06) | confirm_surge | -0.0288 | 1 | -0.0176 | 1 | -0.0079 | 2 |
| mpc+shield | confirm_id | -0.0795 | 1 | -0.0234 | 1 | -0.0390 | 2 |
| mpc+shield | confirm_spatial | -0.0914 | 1 | -0.0628 | 1 | -0.0362 | 2 |
| mpc+shield | confirm_surge | -0.0852 | 1 | -0.0666 | 1 | -0.0389 | 2 |
| heuristic+repair (m=1.0) | confirm_id | -0.0603 | 1 | -0.0211 | 1 | -0.0353 | 2 |
| heuristic+repair (m=1.0) | confirm_spatial | -0.0378 | 1 | -0.0091 | 1 | -0.0257 | 2 |
| heuristic+repair (m=1.0) | confirm_surge | -0.0503 | 1 | -0.0146 | 1 | -0.0322 | 2 |
| Safe-Slice (rule planner) | confirm_id | -0.0171 | 1 | -0.0058 | 1 | -0.0010 | 2 |
| Safe-Slice (rule planner) | confirm_spatial | -0.0399 | 1 | -0.0144 | 1 | -0.0015 | 2 |
| Safe-Slice (rule planner) | confirm_surge | -0.0231 | 1 | -0.0177 | 1 | -0.0011 | 2 |

## Matched reward: Safe-Slice v2 CVaR95 minus family CVaR95 interpolated at v2's reward

| Family | Split | Δ CVaR95 | p | p (Holm) | seeds in range |
|---|---|---|---|---|---|
| priority heuristic | confirm_surge | -0.0412 | 1 | 1 | 1 |
| PPO-Lagrangian (avg-cost) | confirm_surge | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_surge | +nan | 1 | 1 | 0 |
| priority heuristic | confirm_spatial | -0.0310 | 1 | 1 | 1 |
| PPO-Lagrangian (avg-cost) | confirm_spatial | +nan | 1 | 1 | 0 |
| CVaR-PPO, no verifier | confirm_spatial | +nan | 1 | 1 | 0 |

## C9: CVaR95 ranking, M/M/1 vs calibrated URLLC model (model mismatch)

| Split | Spearman ρ | methods |
|---|---|---|
| confirm_id | 0.976 | 8 |
| confirm_spatial | 1.000 | 8 |
| confirm_surge | 0.952 | 8 |

## C1: Theorem 1 per episode and slice

1728 (episode, slice) cases, 0 with the ACI upper clip active (not covered). Bound holds on 1.0000 of the rest; mean violation 0.089 vs mean bound 0.643; mean ρ 0.316.

## Shift severity (squared MMD to training demand)

| Split | MMD² |
|---|---|
| confirm_id | 0.0032 |
| confirm_spatial | 0.0223 |
| confirm_surge | 0.0032 |

## Claims (this dataset)

| Claim | Cells | Supported here |
|---|---|---|
| C6 | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C11 vs mpc+shield | {'confirm_surge': False} | no |
| C11 vs heuristic+repair (m=1.0) | {'confirm_surge': False} | no |
| C2+C8 vs priority heuristic | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs PPO-Lagrangian (avg-cost) | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C2+C8 vs CVaR-PPO, no verifier | {'confirm_surge': False, 'confirm_spatial': False} | no |
| C9 | {'confirm_id': 0.976, 'confirm_spatial': 1.0, 'confirm_surge': 0.952} | yes |
| C1 | holds 1728/1728 | yes |
