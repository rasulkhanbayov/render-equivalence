# Phase 3 — Baseline Confidence Signals: Status

Date completed: 2026-06-24. Phase 3 of `EXPERIMENT_PLAN.md`.

## Checklist outcomes

- [x] **B1: token log-probability.** Extracted from Phase-2 predictions (no new inference).
  `mean_token_logprob` was already logged per rendering in `rendereq_infer.py`.
- [x] **B2: verbalized confidence.** Model is asked to rate its own confidence 0–1.
  `VERBALIZED_CONF_TEMPLATE` in `rendereq_baselines.py`; float extraction in
  `parse_verbalized_conf()` (rejects out-of-range values). Coverage: 100%.
- [x] **B3: response self-consistency (Khan & Fu style, fixed image).** K=8 samples at
  t=0.7, same rendering 0; `agreement_signal()` computes fraction matching modal. Coverage: 100%.
- [x] **B4: Khan & Fu 2024 (arXiv 2404.10193).** 16 minimally-varied question rephrasings
  (cycling to K=8), t=0, fixed rendering 0. Coverage: 100%.
  (Fix applied: removed literal `<label>`/`<number>` placeholder from suffix — replaced with
  explicit "Reply with only the label/number" instruction to avoid confusing the model.)
- [x] **B5: prompt-ensemble.** 16 structurally diverse framings cycling to K=8, t=0, fixed
  rendering 0. Coverage: 100%.
- [x] **E1 directional PASS on probe.** REA AUROC (0.971) ≥ best baseline (0.912 for B2)
  on N=20. All five baselines are non-degenerate (no UNPARSEABLE issues).

## E1 probe results (Qwen2.5-VL-7B-Instruct, N=20, K=8, seed=0)

| Signal | AUROC |
|---|---|
| **REA** | **0.971** |
| B2 verbalized\_conf | 0.912 |
| B1 token\_logprob | 0.902 |
| B3 self\_consistency | 0.706 |
| B4 khan\_fu | 0.608 |
| B5 prompt\_ensemble | 0.480 |

**E1 directional PASS** (N=20 probe — directional only, not a paper result).
Run E1 at scale (≥3 seeds, full 350-instance dataset) before reporting any numbers.

## Files produced

| File | What it does |
|---|---|
| `rendereq_baselines.py` | Computes B2–B5 confidence signals; B1 extracted from Phase-2 output. |
| `/ephemeral/results/probe_baselines.jsonl` | Per-instance baseline signals for the 20-item probe. |
| `/ephemeral/results/probe_qwen7b_scored_e1.jsonl` | Fully-scored probe: REA + all B1–B5 + correctness per instance. |

## Key design decisions

**Inference budget parity (E2 requirement):** B3 and B4/B5 each run K=8 forward passes (same
as K=8 renderings). E2 comparison of RM vs B3 must use equal K to be valid — already
satisfied structurally.

**B4 fix (2026-06-24):** The original rephrasings ended with `\nAnswer: <label>` / `\nAnswer:
<number>` as literal template placeholders. Qwen2.5-VL in chat mode responded to `<label>` as
a formatting cue and produced verbose outputs that failed the ≤6-word bare-answer fallback.
Fixed to "Reply with only the label/number." — same intent, no angle-bracket placeholder.

**B3 vs B4/B5 distinction:** B3 samples from the same prompt K times (temperature diversity).
B4/B5 each use K *different* prompts at temperature 0 (prompt/instruction diversity). B4 is
minimally varied (only the question phrasing); B5 is maximally varied (instruction style,
role, format). Together they span the prompt-variation axis.

**Verbalized confidence range guard:** `parse_verbalized_conf()` returns `None` for values
outside [0, 1] (e.g. "1.5") — guards against confidence statements like "85" meaning
percent. None values are excluded from AUROC computation.

**No label leakage:** `compute_baselines()` in `rendereq_baselines.py` loads the
model-view manifest (answer field stripped) for context only; it never compares baseline
answers against ground truth. Ground truth is used only in `score_predictions.py`.

## Open items before full E1 run

- [ ] Run full E1: all 350 instances × 3 seeds (= 1050 scored instances), with all 5 baselines.
  This is the **make-or-break gate** from the runbook.
- [ ] Paired-bootstrap 95% CI on REA AUROC vs best-baseline AUROC (use `rendereq_metrics.py`
  `paired_bootstrap_ci()`).
- [ ] Repeat for second subject model (InternVL2-8B or Qwen2.5-VL-3B) to confirm generality.

## Phase 3 gate

> Gate (from the plan): "all five baseline signals implemented and yielding non-degenerate
> values (no all-same, no all-UNPARSEABLE) on the probe set."

- B1: from Phase-2 logprobs — always non-degenerate. **PASS.**
- B2: 100% coverage, values vary (0.80–1.00 range). **PASS.**
- B3: 100% coverage, values vary (0.38–1.00). **PASS.**
- B4: 100% coverage, values vary (0.88–1.00) — fixed. **PASS.**
- B5: 100% coverage, values vary (0.50–1.00). **PASS.**

**Verdict: Phase 3 complete. Proceed to Phase 4 (full pilot run, 100-item × 3 seeds).**
