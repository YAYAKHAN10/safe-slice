# Journal v2 — framing decisions (Step 5, 2026-11-19)

Written **before** the confirmatory run. The paper's headline is chosen by the outcome table in §2 — not
after reading the results. No confirmatory number goes into the abstract, title or contributions until
`ANALYSIS_PLAN_v2.md` §5 claims are decided.

## 1. What changes from v1

| v1 (Phase 3 report) | v2 (journal) | Why |
|---|---|---|
| "Does **Agentic AI** Make Network Slicing Safer?" | No "agentic" in the title or pitch | The agentic parts (detector, planner, LLM planner) measurably add nothing; selling them invites rejection. |
| Six contributions, implementation-first | Three to four contributions, mechanism-first | Reviewers read the contribution list first; implementation and benchmark details are not contributions. |
| Verifier with "defer" in infeasible states (heuristic) | Verifier = ACI floors (Theorem 1, feasible states) + look-ahead expected-cost repair (Theorem 2, infeasible states) | v2 has a principled rule exactly where the tail lives. |
| LLM as planner, intent parser and allocator, side by side | LLM confined to **intent translation**, safe by construction (intents can only raise floors) | The one LLM role that needs language and cannot hurt safety. |
| Detector, planner, LLM planner presented as components | Reported in a "What did not help" section (negative results, with the mechanism) | Honest and useful; keeps them out of the method story. |
| Test splits used repeatedly | Development vs **sealed confirmatory** results, run once; access log published | The main rigour claim of v2. |
| ns-3 replay of sampled steps, 1 UE/slice | Closed-loop ns-3 (multi-UE, UMa, bursty) + calibrated URLLC model (model-mismatch test) | Answers "is the flow-level simulator believable?" |

### Name collision — decide before writing
Our method "Safe-Slice" vs Nagib et al.'s **SafeSlice** (ICMLCN 2025), which is also our `safeslice_like [5]` baseline.
A reviewer will confuse the two. **Rename** in the journal version (code can keep `safeslice/`). Candidates
(check each for prior use with a quick search first): *TailGuard*, *VeriSlice*, *ShieldSlice*, *CORS*
(Conformal Risk-aware Slicing). The rest of this file uses **⟨NAME⟩**.

## 2. Headline by outcome (fixed now)

Key claims: **C6** (repair beats defer on confirm surge + spatial), **C8** (lower CVaR95 than every swept family
incl. Saute/PID at matched reward under shift), **C10** (closed-loop ns-3 Gate 1), **C9** (ranking survives model
mismatch), **C11** (RL allocator adds beyond the safety layer).

| Outcome | Paper type | Working title | Target venue |
|---|---|---|---|
| **A.** C6 and C8 supported, C10 supported | Method paper | *⟨NAME⟩: Verified Tail-Risk Control for Network Slicing under Real Workload Shift, with Guarantees in Feasible and Infeasible States* | IEEE TNSM (first), IEEE TMLCN |
| **B.** C6 and/or C8 supported, C10 not | Method paper with honest packet-level limits | *Verified Tail-Risk Slicing under Workload Shift: Guarantees, Repair at Capacity, and a Packet-Level Reality Check* | IEEE TMLCN, Elsevier Computer Networks |
| **C.** C6 and C8 not supported | Pre-registered evaluation paper | *What Makes Learned Network Slicing Safe under Workload Shift? A Pre-Registered Evaluation on Real Operator Traces* | Computer Networks, IEEE Open J. ComSoc, ICMLCN |

C9 and C11 change wording, not the type: C9 fails → "the ranking depends on the URLLC model" goes into the
abstract; C11 fails → the claim becomes "the safety layer, not the RL allocator, carries the benefit".

## 3. Thesis (one sentence per outcome)
* **A/B:** Tail risk in slicing is concentrated in states where the SLA floors do not fit in capacity; a
  verifier that is distribution-free where floors fit and cost-optimal with look-ahead where they do not,
  on top of a CVaR-trained allocator, lowers the tail under real workload shift — and an LLM can safely
  steer it through intents, but should not allocate.
* **C:** Under real workload shift, the tail-risk objective and the safety layer — not detection,
  planning or LLM reasoning — determine safety, and gains measured in flow-level simulation must be
  confirmed at packet level.

## 4. Contributions (final list, wording per outcome)
1. **Verifier with guarantees in both regimes.** Theorem 1: distribution-free per-slice violation bound
   α + ρ + O(1/T) where floors fit (ACI). Theorem 2: in infeasible states, the repair minimises a bound on the
   step's expected shortfall cost for any cross-slice dependence, solved exactly by a greedy rule in < 1 ms.
   *(C: keep Theorem 1; Theorem 2 as an analysis of why per-step tail repair fails.)*
2. **Pre-registered confirmatory evaluation** on two real operator datasets (Milan, Trentino) with sealed
   test days, 10 seeds, swept baselines incl. chance-constrained MPC, PPO-Lagrangian, PPO-PID, Saute-RL,
   MPC + shield; analysis plan and data-access log published.
3. **Packet-level evidence**: URLLC delay model calibrated on 5G-LENA (model-mismatch test) and closed-loop
   multi-UE ns-3 evaluation inside surge windows.
4. **Safe LLM intents**: free-form operator intents translated by LLMs into constraints that cannot weaken
   the guarantee (3 models, 220-request benchmark), and what they can and cannot achieve under overload.

Negative results (one section, not a contribution bullet): shift detector + planner, LLM planner, LLM-only
allocation, CVaR-chasing repair (all 8 β = 0.95 variants failed on validation).

## 5. Outline (IEEE journal, 12–14 pages)
1. Introduction — problem (tail SLA breaches under shift), gap (RG1–RG3 narrowed by 2023–26 work), thesis,
   contributions. *No architecture diagram of an "agent".*
2. Related work — table: method × {guarantee, handles shift, tail metric, real traces, packet-level, LLM role}.
3. System model — slices, SLAs, newsvendor trade-off, capacity binding, feasible vs infeasible states (ρ).
4. Method — CVaR-PPO allocator (brief); verifier: ACI floors + Theorem 1; repair + Theorem 2; intents.
5. Evaluation protocol — datasets, splits, **sealed confirmatory days**, pre-registration, statistics,
   baselines and sweeps, matched-reward comparison.
6. Results (confirmatory) — main table + Pareto fronts; C6, C8, C11; Theorem checks (C1, C7).
7. Packet level — calibrated URLLC model (C9), closed-loop ns-3 (C10).
8. Operator intents — benchmark, closed loop, limits under overload.
9. What did not help — detector/planner, LLM planner, LLM-only, CVaR-chasing repair; mechanism for each.
10. Sensitivity and threats to validity — incl. selection among 16 repair variants, development-split reuse.
11. Conclusion.
Appendix / supplement: proofs, all development-split tables (v1-comparable), hyper-parameters, ablations.

## 6. Abstract template (fill only after the confirmatory run)
> Learned slice controllers fail where it matters: in rare, severe SLA breaches when traffic departs from
> training data. We show that this tail risk concentrates in states where SLA floors exceed capacity, and
> propose ⟨NAME⟩, which [combines …]. Its verifier is distribution-free where the floors fit (Theorem 1) and
> cost-optimal with mMTC look-ahead where they do not (Theorem 2). In a pre-registered evaluation with sealed
> test days on two operator datasets, ⟨NAME⟩ [lowers CVaR95 by [X]% vs the best swept baseline under surges
> (p = [ ]) …]. A URLLC model calibrated on 5G-LENA [preserves / changes] the ranking, and closed-loop
> multi-UE ns-3 simulation [confirms / does not confirm] the surge advantage. LLMs translate free-form
> operator intents with [90–100]% accuracy into constraints that cannot weaken the guarantee; letting them
> allocate directly violates SLAs on [56]% of steps.

## 7. Anticipated reviewer objections → where answered
| Objection | Answer |
|---|---|
| "You tuned on test data." | Sealed confirmatory days, run once, access log; v1 post-test change (M5b) disclosed. |
| "The repair was picked from 16 variants." | Selection on validation only; C6 decided on sealed data; threat discussed. |
| "Flow-level simulator at 10-min steps is unrealistic." | Calibrated URLLC model (C9) + closed-loop ns-3 with bursty intra-step traffic (C10). |
| "Your Lagrangian baseline is weak." | PPO-PID and Saute-RL added, swept, matched-reward comparison. |
| "Is the RL allocator needed?" | C11: MPC + shield and heuristic + repair. |
| "Where is the agent / the LLM?" | Deliberately scoped: LLM only for intents; negative results for planner/LLM-only. |
| "2013 data, one operator." | Threat to validity; two regions (urban, rural/alpine), real holiday and spatial shifts. |
| "Synthetic surges." | Stated; plus real holiday and unseen-site shifts. |

## 8. Open decisions for the authors
1. Method name (§1).
2. Author list (README: 3 authors, paper: 2).
3. Venue order once the outcome row (§2) is known.
