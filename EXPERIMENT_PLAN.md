# Render-Equivalence — Experiment Execution Plan

A concrete build-and-run plan that turns the protocol in `rendereq_runbook.txt` into an
ordered set of tasks. The runbook says *what* to measure; this says *what to build, in what
order, and what gates each step*. Nothing here changes the science — it sequences it.

**The one rule that overrides everything:** build only enough to run **E1**, run it, and let
its result decide whether to continue. E1 is the make-or-break test (does REA beat the best
label-free baseline at predicting correctness). Do not build E2–E6 infrastructure before E1
passes.

What already exists in the bundle vs. what you must build:

| Component | Status |
|---|---|
| REA / RM, RFR / RER, AUROC, risk–coverage, ECE, McNemar, paired bootstrap | **Done** (`rendereq_metrics.py`) |
| RENDEQ generator (data → question → exact answer + intermediate reads → K styled renders) | **Build (Phase 1)** |
| Model-inference + answer-parsing harness | **Build (Phase 2)** |
| Baseline confidence signals (token prob, verbalized, self-consistency, Khan&Fu) | **Build (Phase 3)** |
| Experiment drivers E1–E6 wiring the above into the metrics | **Build (Phase 4+)** |

---

## Phase 0 — Setup & decisions (½ day, no GPU)

- [ ] Confirm the metrics smoke test runs: `python3 rendereq_metrics.py` → Regime A lines read **OK**, Regime B shows the failure mode. (No TeX/GPU needed.)
- [ ] Pin the environment: Python, numpy, plotting libs (matplotlib + at least one of plotly/bokeh/ggplot-style for *library* as a style axis), an inference stack (vLLM **or** HF transformers + flash-attn).
- [ ] **Verify exact current model names/versions** before committing to weights: Qwen2.5-VL-7B & -3B (primary), an InternVL ~8B, LLaVA-OneVision-7B. Record exact HF repo IDs / revision hashes.
- [ ] Decide the answer-parsing contract now (see Phase 2) — it is the most common silent failure.

**Gate:** smoke test OK and models located. Then proceed.

---

## Phase 1 — Build the RENDEQ generator (2–4 days, no GPU)

> **STATUS: COMPLETE.** Implemented in `rendeq_generator.py`; verification in
> `PHASE1_STATUS.md` (self-checks pass 0-bad over 300 instances; all 7 families render).

This is the reusable artifact and the foundation of every experiment. For each instance
produce the tuple the paper defines: `(D, q, a*, {intermediate reads r_j}, {(θ_i, x_i)}_{i=1..K})`.

- [ ] **Data sampler `D`** per plot family: bar, grouped/stacked bar, line, scatter, pie, log-axis. Difficulty knobs: #series, #points, value precision, near-ties, overlap.
- [ ] **Question + exact-answer program** per question type: value read, pairwise comparison, extremum, trend/slope sign, arithmetic-over-reads. The program returns **both** `a*` **and** the intermediate reads it consumes (needed for E3's perception/reasoning split).
- [ ] **Renderer `R(D; θ)`** with an **individually togglable** style space `Θ`: library, palette, theme, gridlines, aspect ratio, marker/line, font, tick density, legend placement, resolution/DPI. Each factor must be variable *in isolation* (this is what makes E5's causal attribution valid) and **logged per render**.
- [ ] Emit `K=8` style-randomized renders per instance by default.
- [ ] **Generator self-checks** (cheap correctness guards, no model involved):
  - same `D`, different `θ` ⇒ identical `a*` and identical intermediate reads (semantic-equivalence invariant);
  - `a*` recomputed independently from `D` matches the program's answer on a sample;
  - every rendered image is non-degenerate (axes/series visible; no clipped labels that destroy the read).
- [ ] **Splits:** (a) in-style (full `Θ`); (b) out-of-style (hold out an entire library/style family for test); (c) real-data anchor — **verify which public chart benchmarks expose source tables** before relying on this; if none do, mark external validity as a limitation and proceed on synthetic.

**Gate:** generator self-checks pass and a human eyeballs ~20 render-equivalence sets and agrees they are semantically identical and individually readable.

---

## Phase 2 — Inference + parsing harness (1–2 days, GPU)

The component that produces `ŷ_i` from `(x_i, q)`. Treat the VLM as a black box.

- [ ] One prompt template per question type that **forces a machine-parseable answer** (e.g. a fixed `Answer: <value>` line, or strict JSON). Parsing ambiguity masquerades as disagreement and silently inflates RFR — fix it here, not later.
- [ ] A robust parser with an explicit `UNPARSEABLE` outcome that is **logged and counted**, never silently dropped.
- [ ] Log, per `(item, rendering, model, seed)`: raw output, parsed `ŷ_i`, token/sequence logprob (for the baseline), latency, and the full style config `θ_i`.
- [ ] Batch with vLLM/HF; RM costs `K` forward passes per item — budget accordingly.

**Gate:** on a 20-item probe, parse-success ≥ ~95%. If parsing errors dominate, fix the prompt/parser before spending GPU budget.

---

## Phase 3 — Baseline confidence signals (1 day)

E1 is a *comparison*, so the baselines must exist before E1 means anything. All label-free:

- [ ] **Token/sequence probability** confidence (from Phase-2 logprobs).
- [ ] **Verbalized confidence** (model states a confidence; parse it).
- [ ] **Response-space self-consistency at a fixed image** (`K` resampled responses on **one** rendering) — the single most important baseline; REA must beat it.
- [ ] **Prompt-ensemble agreement** (paraphrased prompts, fixed image).
- [ ] **Khan & Fu 2024** consistency signal (verify the exact method against the paper before implementing).

**Gate:** every baseline emits a per-item scalar confidence on the probe set.

---

## Phase 4 — PILOT (1 day, the real day-1 of running)

End-to-end on **1 model × 1 plot family × ~100 items × K=4**:

- [ ] Full pipeline runs: generate → infer → parse → REA/RM → AUROC/risk–coverage produce **sane curves**.
- [ ] Per-rendering answers **and** intermediate reads are logged.
- [ ] Sanity: does REA visibly track correctness at all on this slice? (directional only, not a result).

**Gate:** pipeline is clean and logging is complete. Only now scale up.

---

## Phase 5 — E1: does REA predict correctness? (THE decisive experiment)

Run first at scale; everything downstream is conditional on it.

- [ ] For every item × model: compute REA (`rea_categorical` / `rea_numeric`) and **each** baseline confidence.
- [ ] Score each confidence vs. correctness with **AUROC** and **risk–coverage AUC**; report **ECE**.
- [ ] **Win condition:** REA's AUROC ≥ best baseline's, ideally with **non-overlapping CIs on the difference** via paired bootstrap on per-item correctness/scores.
- [ ] **Guard against the Regime-B trap:** verify high REA tracks high *accuracy*, not high agreement on *wrong* answers (bin accuracy by REA; the top REA bin must be the most accurate). The runbook flags this explicitly.
- [ ] ≥ 3 seeds; mean + 95% bootstrap CI on every number. Fill Table `tab:e1`.

**Decision gate:**
- **Pass** → continue to E2–E5.
- **Fail** (REA ≤ best baseline across all models) → **STOP and re-scope** per the runbook's "IF E1 FAILS": reframe as a controlled label-free testbed + honest negative result (the generator is still a contribution), explained via the perception/reasoning decomposition. Update abstract, intro, and Section 5. Do **not** bury it.

---

## Phase 6 — E2–E5 (only if E1 passes)

- [ ] **E2 (RM accuracy):** single-render vs RM (mode/median) vs response self-consistency vs Chart-CoCa candidate-conditioned answering **at matched sample budget** (`K` resampled responses vs `K` renderings). McNemar (categorical) / paired bootstrap on per-item squared error (continuous). Report RFR & RER per family. *Watch:* RM "gains" must survive the matched-budget comparison.
- [ ] **E3 (error decomposition):** use intermediate reads to label each error perception vs reasoning; report the split and which class RM repairs (expect RM fixes idiosyncratic perception errors, per the Analysis).
- [ ] **E4 (calibration):** reliability diagrams + ECE for REA vs baselines.
- [ ] **E5 (sensitivity/ablations):** (a) `K ∈ {2,4,8,16}` accuracy/AUROC vs cost — find the knee; (b) single-style-factor ablation — rank which factors (aspect ratio, palette, gridlines, library, …) induce the most disagreement.

---

## Phase 7 — E6 (optional, compute-permitting)

- [ ] Fine-tune a 3–7B VLM with a **label-free** reward = cross-render agreement (no GT answers); hold out whole plot families to test generalization. Frame strictly as an extension — do not let it become the headline.

---

## Phase 8 — Write-up & pre-submission

- [ ] Replace **every** `[RESULT PLACEHOLDER]` / `--` cell with measured value + 95% CI; delete every `>>> TO RUN`.
- [ ] **No GT leakage** audit: confirm REA/RM never touch the answer key (only post-hoc scoring does).
- [ ] Fill every `{{double-brace}}` author in `rendereq.bib` from the real source; **verify every row of Table 1** (novelty) against the cited paper.
- [ ] **Fresh arXiv scoop check** (fast-moving area); re-check Zoom Consistency (2604.15376) and Chart-CoCa (2508.11975).
- [ ] Independently verify Proposition 1 and complete the appendix proof (restrict to binary/modal-vs-rest if the multi-class argument is shaky).
- [ ] Swap to the ICLR 2027 template when the CFP posts; verify the deadline; anonymize; complete the reproducibility checklist; release generator + code + seeds with pinned versions.
- [ ] Get 2–3 independent human mock reviews; resolve every issue.

---

## Critical path & rough effort

```
Phase 0 (½d) → Phase 1 generator (2–4d) → Phase 2 harness (1–2d, GPU)
   → Phase 3 baselines (1d) → Phase 4 pilot (1d) → ── E1 ──> [GATE]
                                                       pass → E2–E5 (3–5d) → write-up
                                                       fail → re-scope (negative result)
```

The generator (Phase 1) is the longest pole and the reusable artifact; the rest is wiring
already-implemented metrics to model outputs. Time-to-E1-answer is the number that matters —
optimize the plan to reach the E1 gate fast, then let the result dictate the rest.

## The five things most likely to sink this (watch list)

1. **Parsing ambiguity inflates disagreement** → fix the answer contract in Phase 2 (gate on parse rate).
2. **GT leakage into REA/RM** → keeps the core claim valid; audit before trusting any number.
3. **Unmatched compute budget in E2** → RM vs self-consistency must use equal samples or E2 is invalid.
4. **Regime-B masquerade** → high REA on systematically-wrong answers; check REA tracks accuracy, not mere agreement.
5. **Getting scooped** → re-run the novelty check right before submission; the wedge is sharp but the area moves monthly.
```
