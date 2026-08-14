# Research Proposal: Simulate-Then-Act — Coupling a Frontier Interactive World Model with a VLM Reasoner

**Proposal ID:** GENIE-LOOP-POC
**Date:** 2026-08-14
**Status:** Proposed
**Principal Investigators:** Foresight Research Team
**Builds on:** C4 Pixel Verification (completed 2026-01-25, recommendation: pivot)

---

## Executive Summary

C4 tested whether comparing predicted video to actual outcomes improves decision accuracy, and the answer was no — but the experiment could not distinguish between two very different explanations:

1. **The idea is wrong:** generated rollouts carry no decision-relevant signal.
2. **The generator was too weak:** our LTX-Video + 10M-param adapter pipeline produced rollouts too unfaithful to verify against (first-attempt accuracy was 10%, and even a perfect verifier cannot rescue a predictor that is almost always wrong).

C4 also left one positive breadcrumb: **semantic (VLM) feedback outperformed every pixel-level metric** (7.4% vs 3.7% correction rate), and LPIPS was *worse than random* as a correctness signal (AUROC 0.386). The field has since converged on the same conclusion — DeepMind now evaluates Gemini Robotics policies inside a Veo-based generative world simulator, judging outcomes semantically, and Genie 3 demonstrates real-time interactive world generation at 720p/24fps.

We propose a proof of concept that isolates the original hypothesis from the generator-fidelity confound by **renting frontier world-model fidelity instead of training our own**. The agent loop is: a frozen VLM reasoner proposes candidate actions, an off-the-shelf interactive world model (Genie-class if accessible; open-weight Cosmos-class otherwise) rolls each candidate forward as video, the VLM *perceives* those rollouts, and then decides. We evaluate on tasks with programmatic ground truth so correctness is cheap and sample sizes can be large (C4's fatal N=30–50 problem).

The design contains two hypotheses:

- **H1 (Simulate-Then-Act):** A VLM that perceives world-model rollouts of its candidate actions makes better decisions than the same VLM reasoning in text alone.
- **H2 (Fidelity Scaling):** The decision-accuracy gain increases monotonically with world-model fidelity. This directly adjudicates whether C4 failed for conceptual or capability reasons — it is the "my architecture/training set was too small" hypothesis, made falsifiable.

No model training is required for the core PoC. Estimated duration: 5 months. Estimated compute: ~$8–12K (inference-dominated).

---

## 1. Background and Motivation

### 1.1 What C4 established

| Finding | Evidence | Implication for this proposal |
|---------|----------|-------------------------------|
| LPIPS does not predict semantic correctness | r=0.106 (p=0.58), AUROC=0.386 | All verification in this PoC is semantic (VLM-as-judge). No pixel metrics on the critical path. |
| VLM feedback > pixel feedback | 7.4% vs 3.7% correction rate | The VLM is a viable perceiver of generated video. |
| VLM reliably describes generated video | E3.8: 93% action-recall retention on LTX outputs | Perception of synthetic rollouts is not the bottleneck. |
| Base predictor was very weak | V1 accuracy = 10% | Gains from verification were bounded by generator quality — the confound this PoC removes. |
| Sample sizes were underpowered | N=30–50 per sub-experiment | This PoC requires N≥500 paired episodes per condition. |

### 1.2 Why now

Three external developments make the PoC feasible in a way it was not in January:

1. **Genie 3 / Project Genie** (DeepMind): real-time interactive world generation from text, navigable at 24fps with minutes-scale consistency. Public demo exists; research API access uncertain (see Risk R1).
2. **Open-weight world foundation models** (NVIDIA Cosmos family; open interactive models such as Matrix-Game-class systems): action-conditionable video generation with released weights — a credible mid-fidelity substrate we can run ourselves.
3. **Veo-as-simulator** (DeepMind, "Evaluating Gemini Robotics Policies in a Veo World Simulator"): direct evidence that a frontier lab considers generative rollouts a valid substrate for *evaluating actions before executing them* — precisely the Foresight thesis. Their verification is semantic, consistent with C4.

### 1.3 Relation to prior art (and the gap we fill)

Mental simulation for decision-making is old (Dyna, MuZero, Dreamer), but those systems verify in *learned latent spaces* co-trained with the policy. V-JEPA 2 plans in latent space zero-shot. The Veo-simulator work evaluates *robot policies* offline. **The untested cell in this matrix is a general-purpose frozen VLM reasoner using a frozen generative world model as an on-demand imagination substrate at decision time** — no co-training, two commodity parts, one glue loop. If that works even modestly, it is the cheapest possible architecture for "models that can actually see forward in time," and it composes with every future improvement in either part.

---

## 2. Hypotheses

### H1: Simulate-Then-Act

> A VLM agent that (a) proposes K candidate actions, (b) observes world-model video rollouts of each candidate, and (c) selects an action conditioned on those rollouts, achieves higher task success than the same VLM selecting from the same K candidates via text-only chain-of-thought.

Null: rollout perception provides no significant improvement (paired test, α=0.05) over text-only reasoning.

Note the framing change from C4: this is **selection among alternatives** (C4's "Ensemble Selection" pivot option, logged with high priority), not self-correction of a single prediction. Selection is a strictly easier verification problem — the judge compares K concrete futures rather than diagnosing what is wrong with one.

### H2: Fidelity Scaling

> Holding the agent loop, prompts, tasks, and VLM fixed, the H1 accuracy gain is an increasing function of world-model fidelity.

We instantiate a **substrate ladder** — the same experiment run at three fidelity tiers:

| Tier | Substrate | Fidelity expectation | Availability |
|------|-----------|---------------------|--------------|
| S0 (floor) | Foresight LTX pipeline (existing, from C3/E3.8) | Low — known weak | Have it |
| S1 (mid) | Open-weight world model (Cosmos-class, action-conditioned, optionally post-trained on task domain) | Medium | Open weights |
| S2 (frontier) | Genie 3 / Veo via research access; fallback: best available hosted video model with action conditioning via prompt | High | Uncertain (R1) |

If accuracy gain rises monotonically S0 → S1 → S2, C4's null result is explained by generator weakness and the Foresight thesis survives. If the gain is flat at ~zero across all tiers *while the oracle condition shows headroom* (Section 3.2), the thesis is genuinely falsified — pixel-space imagination does not help even when the pixels are good.

---

## 3. Experimental Design

### 3.1 Task domains

Both domains have **programmatic ground truth** (a real simulator/engine), which gives us (a) cheap correctness labels at scale, (b) an oracle-rollout upper bound, and (c) a fidelity measure for generated rollouts.

**D1 — Physical outcome prediction: PHYRE (primary).**
Single-intervention physics puzzles (place a ball to make two objects touch). Binary success, thousands of tasks, solvable only by forecasting dynamics — exactly the capability generated rollouts should add. Protocol: sample K=4 candidate actions per puzzle (one near-optimal from the solver, three plausible distractors); the agent must pick the action that solves the task.

**D2 — Embodied 3D choice: procedurally generated navigation/interaction (MiniWorld or ProcTHOR).**
The agent sees a first-person frame and a goal ("reach the red door without crossing the gap") and picks among K movement plans. This is the domain closest to the Genie 3 "drop an agent into a world" vision and the visual-audiobook application: it tests whether generated 3D world rollouts support spatial decisions.

D1 is the workhorse (large N, fast, unambiguous). D2 is the generalization probe (small N acceptable, reported separately).

### 3.2 Conditions

All conditions receive identical task context and the same K candidate actions. Paired design: every episode is run through every condition.

| Condition | Rollout source | Purpose |
|-----------|---------------|---------|
| A: Text-only CoT | none | Baseline — reasoning without seeing |
| B: Static frame + CoT | none (input frame only) | Controls for "any image helps" |
| C: World-model rollouts | substrate S0/S1/S2 | **Treatment** (×3 fidelity tiers) |
| D: Oracle rollouts | ground-truth simulator render | Upper bound — perfect fidelity |
| E: Mismatched rollouts | substrate, but rollouts shuffled across candidates | Placebo control — same tokens/compute, no information |

The condition set is the crux of the design:

- **D vs A** measures total headroom. If the VLM cannot exploit even *perfect* rollouts, the bottleneck is perception, not generation, and no world model will help (decisive negative, cheap to obtain — run D first).
- **C vs A** is H1. **C(S0) vs C(S1) vs C(S2)** is H2.
- **C vs E** confirms gains come from rollout *content*, not from extra context or inference-time compute.
- **B** guards against attributing to simulation what a single glance provides.

### 3.3 Verification is semantic, by construction

The VLM sees each candidate's rollout and answers structured questions ("In rollout k, do the green ball and blue platform end up touching? Answer per rollout, then choose."). No LPIPS, FVD, or pixel metric appears anywhere on the decision path — per C4's E4.1, they are noise. Pixel metrics are retained *only* as descriptive statistics of substrate quality, never as decision signals.

### 3.4 Metrics

| Metric | Definition | Target | Acceptable | Failure |
|--------|-----------|--------|------------|---------|
| `accuracy_uplift` (H1) | success(C_best) − success(A), paired | > 0.15 | > 0.08 | < 0.05 |
| `headroom` | success(D) − success(A) | > 0.20 | > 0.10 | < 0.05 |
| `fidelity_gain_slope` (H2) | Spearman ρ of (substrate fidelity, uplift) across S0–S2 | ρ = 1.0 (3 points, monotone) | monotone S0<S2 | non-monotone / flat |
| `rollout_fidelity` | VLM-judged outcome agreement: generated rollout vs oracle rollout, same action | > 0.75 (S2) | > 0.60 | < 0.40 |
| `placebo_gap` | success(C) − success(E) | > 0.10 | > 0.05 | ≈ 0 |
| `cost_per_decision` | wall-clock + $ for condition C | < 60s / < $0.25 | < 180s / < $1 | above |

Statistical requirements: N ≥ 500 paired episodes per condition in D1 (McNemar's test for paired binary outcomes, α=0.05, Bonferroni across the condition family); power analysis at pilot (Phase 1) locks final N. Prompts, seeds, and success criteria pre-registered in this repo before Phase 2 runs.

### 3.5 Agent loop (reference implementation)

```
frame, goal, candidates[K] ── VLM: describe expected outcome per candidate (text prior)
                                │
                    for k in K: │  world_model.rollout(frame, candidates[k]) → video_k
                                │
      VLM: per-video structured perception ("what happened in rollout k?")
                                │
      VLM: select argmax candidate given goal + text prior + K perceived outcomes
                                │
                          execute in ground-truth simulator → success ∈ {0,1}
```

Frozen VLM (Qwen2.5-VL-72B or current frontier API model — chosen in Phase 0 and held fixed), frozen world model, zero trained parameters. The entire contribution of the PoC is the loop and the evidence.

---

## 4. Phases and Timeline

### Phase 0 — Substrate selection and access (Weeks 1–3)
- Pursue Genie/Veo research access (submit immediately; do not block on it).
- Stand up S1 (open-weight Cosmos-class) and revive S0 (existing LTX pipeline).
- Build the PHYRE and MiniWorld harnesses: candidate generation, oracle rendering, episode logging.
- **Exit criterion:** ≥2 substrate tiers producing action-conditioned rollouts on 20 pilot episodes each.

### Phase 1 — Perception check and pilot (Weeks 4–6)
- Run condition D (oracle rollouts) vs A on 100 pilot episodes: measure `headroom`.
- Measure `rollout_fidelity` per substrate on the same episodes.
- Power analysis → lock N; pre-register prompts and thresholds.
- **Kill switch:** if `headroom` < 0.05, stop — the VLM cannot use perfect rollouts, and the PoC cannot succeed. Report as a perception-bottleneck finding (still publishable, and directly actionable: it says work on VLM video perception, not world models).

### Phase 2 — H1 main experiment (Weeks 7–12)
- Full paired run: conditions A, B, C(S1), D, E at N≥500 on PHYRE.
- C(S2) if access granted; otherwise best-available hosted substrate documented as S2′.
- **Deliverable:** H1 verdict with confidence intervals; per-error-type analysis (which physics failures fool the substrate).

### Phase 3 — H2 fidelity ladder + D2 generalization (Weeks 13–18)
- C(S0) and remaining tiers on the same episode set → `fidelity_gain_slope`.
- D2 (MiniWorld/ProcTHOR) run at N≥150 as generalization probe.
- Optional (budget permitting): light task-domain post-training of S1 to add a fourth fidelity point between S1 and S2.

### Phase 4 — Analysis and write-up (Weeks 19–21)
- results.yaml + FINDINGS.md per repo conventions; paper draft.
- Go/no-go recommendation for the follow-on (below).

**Follow-on if successful (out of scope here, named for direction):** move from selection to *search* — tree-expansion over interactive rollouts (the world model's action-conditioning makes it a step-function, so MCTS-style lookahead is natural), and application to the long-horizon narrative-world setting (visual audiobooks) where "ground truth" is authorial constraint rather than physics.

---

## 5. Risks and Mitigations

| ID | Risk | Likelihood | Mitigation |
|----|------|-----------|------------|
| R1 | No Genie 3 / Veo API access | High | Design is valid with S0/S1 alone: H2 needs *a* fidelity gradient, not the frontier endpoint. Hosted video models with action-in-prompt conditioning serve as S2′. Document access status transparently. |
| R2 | Action conditioning is unfaithful (rollout ignores the specified action) | Medium | Measured directly by `rollout_fidelity` in Phase 1; it becomes a reported moderator variable, and per-tier faithfulness differences are *part of* H2 rather than a nuisance. |
| R3 | VLM cannot perceive fine physical detail in video | Medium | Phase 1 kill switch (headroom check) catches this for ~$300 of inference before the main spend. |
| R4 | PHYRE contamination in VLM training data | Medium | Use procedurally regenerated variants (PHYRE supports template re-randomization); condition A performance near chance on distractors is the contamination canary. |
| R5 | Gains exist but cost is absurd | Low | `cost_per_decision` tracked from Phase 1; K and rollout length are the knobs. Note costs fall with substrate progress independent of us. |
| R6 | Result is "B ≈ C" (a static image suffices) | Medium | That is itself a finding: dynamics prediction adds nothing over spatial snapshot for these tasks → pick harder-dynamics tasks (D1 template filtering toward multi-bounce puzzles). |

---

## 6. Relationship to the Foresight Research Plan

- Registers as a new claim, proposed ID **C5: Simulation-Augmented Decision-Making**, superseding C4's inference-time verification loop. Gate 4 should be redefined over C5 (edit `research_plan.yaml`; regenerate docs).
- Reuses: E3.8 pipeline (as substrate S0), the VLM-judge machinery from E4.3's best condition, Modal execution harness, results.yaml/validation tooling.
- Retires: LPIPS/FVD as decision signals (kept only as descriptive substrate statistics).
- The hybrid encoder (P2) is **not** on the critical path here — a deliberate choice. If H1/H2 succeed with off-the-shelf substrates, the P2/C2 conditioning stack becomes the path to *controllable, first-party* substrates; if H1 fails at frontier fidelity, we saved ourselves from scaling a dead end.

## 7. Deliverables

1. `research/experiments/c5-simulation-decisions/` — results.yaml, FINDINGS.md, artifacts (per repo convention)
2. `packages/foresight-eval/` additions — episode harness, paired-condition runner, VLM-judge module (typed, per CLAUDE.md style)
3. Substrate adapter interface — one `WorldModelSubstrate` protocol with S0/S1/S2 implementations, so future substrates are drop-in
4. Paper draft: *"Does Imagination Need to Be Good? Fidelity Scaling in Simulation-Augmented VLM Decision-Making"*
5. Updated `research_plan.yaml` with C5 and redefined Gate 4

---

## Appendix A: Why selection-not-correction is the right PoC shape

C4's verification loop asked the model to *diagnose and repair* its own single prediction — a hard credit-assignment problem even for humans. Selection among K sampled futures only requires *ranking* concrete alternatives, which is exactly what VLM judges are empirically good at (E4.3: VLM feedback was the only condition with signal). Selection is also the primitive that composes into search: once ranking works, iterated ranking over expanded action trees is engineering, not research. AlphaGo's lesson applies — the value came from rollout-and-select long before anyone attempted rollout-and-self-correct.

## Appendix B: Compute estimate

| Item | Volume | Est. cost |
|------|--------|-----------|
| S1 rollouts (self-hosted, A100/H100) | 500 eps × 4 candidates × 3 conditions-with-rollouts × 2 domains ≈ 15K clips | $4–6K |
| VLM inference (API or self-hosted 72B) | ~60K structured calls | $2–3K |
| S2 hosted generation (if API) | 2K clips | $1–2K |
| Oracle rendering, harness dev | CPU | ~$200 |
| **Total** | | **$8–12K** |

Inference-only; no training runs. Fits Modal + current W&B setup.
