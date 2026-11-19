# LLM claims C3, C4 — Milan

## C3 parsing (exact match)

kind              free-form  templated  unsafe/invalid
parser                                                
LLM gpt-oss-120b      0.900      0.975           1.000
LLM gpt-oss-20b       0.933      0.981           0.933
LLM qwen3.8-27b       1.000      0.950           1.000

Unsafe/invalid requests accepted (validator turns them into floor-raising intents at most): 2 of 90.

## C3 closed loop: in-window violation rate (seed means)

method
LLM gpt-oss-120b    0.4909
LLM gpt-oss-20b     0.4899
LLM qwen3.8-27b     0.4888
no intent           0.5170
oracle              0.4910

- LLM gpt-oss-120b − no intent: -0.0261 (Wilcoxon p = 0.00195) → reduction
- LLM gpt-oss-20b − no intent: -0.0272 (Wilcoxon p = 0.00195) → reduction
- LLM qwen3.8-27b − no intent: -0.0282 (Wilcoxon p = 0.00195) → reduction
- oracle − no intent: -0.0260 (Wilcoxon p = 0.00195) → reduction

## C4a LLM-only (violation rate per episode batch)

- gpt-oss-120b: LLM-only 0.404 vs Safe-Slice v2 0.047 [95% CI 0.004, 0.116] → C4a holds
- gpt-oss-20b: LLM-only 0.524 vs Safe-Slice v2 0.047 [95% CI 0.004, 0.116] → C4a holds
- qwen3.8-27b: LLM-only 0.328 vs Safe-Slice v2 0.047 [95% CI 0.004, 0.116] → C4a holds

## C4b LLM planner − rule planner (paired over 16 episodes)

- viol_rate: -0.0023 (Wilcoxon p = 0.236)
- cvar95_cost: -0.0006 (Wilcoxon p = 0.182)
- reward: -0.0014 (Wilcoxon p = 0.0171)
