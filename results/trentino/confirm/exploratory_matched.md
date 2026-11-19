# EXPLORATORY (amendment v2.8) — matched reward on extended sweeps, trentino

Registered C2/C8 verdicts are unchanged. Δ = Safe-Slice v2 CVaR95 minus family CVaR95 at v2's reward.

| Family | Split | Δ CVaR95 | p (Holm) | seeds in range | v2 reward | family min reward |
|---|---|---|---|---|---|---|
| priority heuristic | confirm_surge | -0.0803 | 0.0117 | 10 | 0.710 | 0.645 |
| chance-constrained MPC | confirm_surge | -0.0714 | 0.0117 | 10 | 0.710 | 0.695 |
| PPO-Lagrangian (avg-cost) | confirm_surge | +nan | 1 | 0 | 0.710 | 0.746 |
| CVaR-PPO, no verifier | confirm_surge | -0.0176 | 1 | 1 | 0.710 | 0.714 |
| Saute-RL | confirm_surge | -0.0556 | 0.0117 | 10 | 0.710 | 0.669 |
| PPO-PID Lagrangian | confirm_surge | -0.0296 | 0.0117 | 9 | 0.710 | 0.689 |
| priority heuristic | confirm_spatial | -0.0488 | 0.0117 | 10 | 0.770 | 0.720 |
| chance-constrained MPC | confirm_spatial | -0.0677 | 0.0117 | 10 | 0.770 | 0.759 |
| PPO-Lagrangian (avg-cost) | confirm_spatial | +nan | 1 | 0 | 0.770 | 0.803 |
| CVaR-PPO, no verifier | confirm_spatial | +0.0010 | 1 | 1 | 0.770 | 0.775 |
| Saute-RL | confirm_spatial | -0.0358 | 0.0117 | 10 | 0.770 | 0.728 |
| PPO-PID Lagrangian | confirm_spatial | -0.0141 | 0.0117 | 10 | 0.770 | 0.757 |
