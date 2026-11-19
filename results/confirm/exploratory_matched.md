# EXPLORATORY (amendment v2.8) — matched reward on extended sweeps, milan

Registered C2/C8 verdicts are unchanged. Δ = Safe-Slice v2 CVaR95 minus family CVaR95 at v2's reward.

| Family | Split | Δ CVaR95 | p (Holm) | seeds in range | v2 reward | family min reward |
|---|---|---|---|---|---|---|
| priority heuristic | confirm_surge | -0.0418 | 0.0117 | 10 | 0.685 | 0.642 |
| chance-constrained MPC | confirm_surge | -0.0512 | 0.0156 | 9 | 0.685 | 0.668 |
| PPO-Lagrangian (avg-cost) | confirm_surge | +nan | 1 | 0 | 0.685 | 0.722 |
| CVaR-PPO, no verifier | confirm_surge | -0.0234 | 0.0156 | 9 | 0.685 | 0.678 |
| Saute-RL | confirm_surge | -0.0470 | 0.0117 | 10 | 0.685 | 0.647 |
| PPO-PID Lagrangian | confirm_surge | -0.0261 | 0.25 | 4 | 0.685 | 0.641 |
| priority heuristic | confirm_spatial | -0.0304 | 0.0117 | 10 | 0.749 | 0.713 |
| chance-constrained MPC | confirm_spatial | -0.0441 | 0.0156 | 9 | 0.749 | 0.736 |
| PPO-Lagrangian (avg-cost) | confirm_spatial | +nan | 1 | 0 | 0.749 | 0.782 |
| CVaR-PPO, no verifier | confirm_spatial | -0.0136 | 0.0156 | 9 | 0.749 | 0.745 |
| Saute-RL | confirm_spatial | -0.0264 | 0.0117 | 10 | 0.749 | 0.713 |
| PPO-PID Lagrangian | confirm_spatial | -0.0147 | 0.125 | 5 | 0.749 | 0.718 |
