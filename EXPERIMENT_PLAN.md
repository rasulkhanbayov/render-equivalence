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
| RENDEQ generator (data → question → exact answer + intermediate reads → K styled renders) | **Done** (`rendeq_generator.py`) |
| Model-inference + answer-parsing harness | **Build (Phase 2)** |
| Baseline confidence signals (token prob, verbalized, self-consistency, Khan&Fu) | **Build (Phase 3)** |
| Experiment drivers E1–E6 wiring the above into the metrics | **Build (Phase 4+)** |

---

## Confirmed environment (as of 2026-06-24)

| Component | Confirmed version / status |
|---|---|
| Python | 3.10.12 (system) |
| numpy | 2.2.6 |
| matplotlib | 3.10.9 |
| plotly | **NOT installed** — needed for `library` style axis |
| kaleido | **NOT installed** — needed for plotly PNG export |
| torch | **NOT installed** — Phase 2 prerequisite |
| transformers | **NOT installed** — Phase 2 prerequisite |
| vllm | **NOT installed** — Phase 2 prerequisite |
| accelerate | **NOT installed** — Phase 2 prerequisite |
| flash-attn | **NOT installed** — Phase 2 prerequisite |
| qwen-vl-utils | **NOT installed** — Phase 2 prerequisite |
| huggingface_hub | 1.14.0 ✓ |
| datasets | 4.8.5 ✓ |
| openai SDK | 2.32.0 ✓ |
| anthropic SDK | 0.95.0 ✓ |
| pillow | 12.2.0 ✓ |
| GPU | **NVIDIA A100 80GB PCIe** (81920 MiB, CUDA 12.2, driver 535.183.06) |
| RAM | ~120 GB |
| Root disk `/dev/vda1` | 97 GB total, **~8.7 GB free (92% used)** — do NOT put model weights here |
| Ephemeral disk `/dev/vdb` | 738 GB, **~700 GB free** — put all model weights and datasets here |

**Critical disk rule:** all HuggingFace model caches, datasets, and large build outputs must
be redirected to `/ephemeral`. Set `HF_HOME=/ephemeral/hf_cache` and
`HF_DATASETS_CACHE=/ephemeral/hf_cache/datasets` before any `from_pretrained` call or
`huggingface-cli download`.

---

## Phase 0 — Setup & decisions  **[COMPLETE]**

> All outcomes recorded in `PHASE0_STATUS.md`. Summary:
> - Metrics smoke test: **OK** (`rendereq_metrics.py` Regime A all pass, Regime B shows failure mode).
> - GPU: **A100 80GB** — all planned VLMs fit locally in bf16 without quantization.
> - Inference location: **resolved — local vLLM on this A100**. No rented GPU needed.
> - Missing packages (torch stack + plotly/kaleido): to be installed at the start of Phase 2.
> - Open item: exact HF model IDs / revision hashes to be pinned in Phase 2 before downloading weights.

---

## Phase 1 — RENDEQ generator  **[COMPLETE]**

> Implemented in `rendeq_generator.py`; full verification in `PHASE1_STATUS.md`:
> self-checks pass 0-bad over 300 instances; all 7 families render cleanly; out-of-style
> split verified; dataset-build entry point confirmed.
>
> **Note:** the `plotly` backend in the generator will fall back to matplotlib until plotly +
> kaleido are installed in Phase 2. The `library` style axis (`matplotlib` vs `plotly`) will
> only be fully exercised after those packages are in.

---

## Phase 2 — Environment install + inference harness  **[COMPLETE]**

> All outcomes recorded in `PHASE2_STATUS.md`. Summary:
> - Packages installed: torch 2.5.1+cu121, plotly 5.24.1, kaleido 0.2.1, HF transformers,
>   accelerate, flash-attn, qwen-vl-utils.
> - GPU gate: PASS — `torch.cuda.get_device_name(0)` = "NVIDIA A100 80GB PCIe".
> - RENDEQ dataset built: 350 instances × K=8 renders (2800 images, `/ephemeral/rendeq_data/`).
> - Inference harness written: `rendereq_infer.py` (label-free, model-view manifest strips
>   `answer`; HF transformers primary with vLLM auto-fallback).
> - Offline scorer written: `score_predictions.py` (only file that loads answer key).
> - 20-item probe PASS: parse-success 100%, RM 0.900, REA 0.887, AUROC(REA) 0.971.
> - Note: vLLM ABI incompatibility on CUDA 12.2; HF transformers used as primary backend.

---

## Phase 2 detail — Environment install + inference harness  (archived)

This phase has two sub-steps: (a) complete the environment, then (b) build the harness.

### 2a — Install missing packages

Do this in order to avoid conflicts. All large files go to `/ephemeral`.

```bash
# 0. Point HuggingFace cache at the ephemeral volume (add to ~/.bashrc too)
export HF_HOME=/ephemeral/hf_cache
export HF_DATASETS_CACHE=/ephemeral/hf_cache/datasets
mkdir -p /ephemeral/hf_cache

# 1. PyTorch with CUDA 12.1 (closest available wheel to the A100's CUDA 12.2)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Inference stack — vLLM pulls in transformers, accelerate, etc.
pip install vllm

# 3. Model-specific utils
pip install qwen-vl-utils

# 4. flash-attn (speeds up attention on A100; must be installed after torch)
pip install flash-attn --no-build-isolation

# 5. plotly + kaleido (restores the library style axis in the generator)
pip install "plotly>=5.0,<6" "kaleido==0.2.1"

# 6. Verify
python3 -c "import torch; print(torch.cuda.get_device_name(0))"
python3 rendeq_generator.py   # should still say "0 bad: OK"
```

**Gate 2a:** `torch.cuda.get_device_name(0)` returns "NVIDIA A100 80GB PCIe" and generator
self-checks still pass. Then pin exact versions (`pip freeze > requirements_inference.txt`).

### 2b — Build the inference harness

The component that produces `ŷ_i` from `(image_i, question)`. Treat each VLM as a black box.

- [ ] **Verify exact model IDs** before downloading weights. At run time check HuggingFace
  for the current canonical revisions:
  - `Qwen/Qwen2.5-VL-7B-Instruct` (primary)
  - `Qwen/Qwen2.5-VL-3B-Instruct` (primary, lighter)
  - `OpenGVLab/InternVL2-8B` (second family — verify current name)
  - `lmms-lab/llava-onevision-qwen2-7b-ov` (third family — verify current name)

  Record the exact revision hash (git SHA) from the HF model card for reproducibility.

- [ ] **Answer-parsing contract** — one prompt template per question type that forces a
  machine-parseable answer. Parsing ambiguity masquerades as disagreement and silently
  inflates RFR. Fix it structurally here:
  - Categorical (comparison, extremum, trend): `Answer: <single word or label>`
  - Numeric (value read, arithmetic): `Answer: <number>` (no units, no commentary)
  - Use a strict regex/JSON parser with an explicit `UNPARSEABLE` sentinel — never silently drop.

- [ ] **Model-view manifest** — when loading `manifest.jsonl` for inference, strip the
  `answer` field structurally (load with a schema that excludes it). The harness must never
  see `answer.value` or `reads`. Ground truth is only loaded by the offline scorer.

- [ ] **Logging contract** — per `(instance_id, style_idx, model, seed)` record:
  raw LLM output, parsed `ŷ_i`, sequence log-probability (for the token-prob baseline),
  latency, and the full style config `θ_i`.

- [ ] **Batch via vLLM** — RM costs K forward passes per item. Start with K=8. Estimate
  throughput on a 10-item probe before committing to the full dataset build.

**Gate 2b:** on a 20-item probe set, parse-success ≥ 95% for every model. If parsing errors
dominate, fix the prompt/parser before spending GPU budget. Log the parse-success rate.

---

## Phase 3 — Baseline confidence signals  **[COMPLETE]**

> All outcomes recorded in `PHASE3_STATUS.md`. Summary:
> - B1 (token log-probability): from Phase-2 logprobs. 100% coverage.
> - B2 (verbalized confidence): asks model to state 0–1 conf. 100% coverage.
> - B3 (response self-consistency): K=8 at t=0.7, fixed rendering. 100% coverage.
> - B4 (Khan & Fu 2024, arXiv 2404.10193): K=8 rephrasings at t=0, fixed rendering. 100%.
>   Fix applied: removed literal `<label>` placeholder from suffix — was causing all-UNPARSEABLE.
> - B5 (prompt-ensemble): K=8 structurally diverse framings at t=0. 100% coverage.
> - Gate PASS: all five signals non-degenerate on probe (no all-same, no all-UNPARSEABLE).
> - E1 directional PASS on probe: REA (0.971) ≥ best baseline B2 (0.912) on N=20.

**Gate:** every baseline emits a per-item scalar confidence score on the probe set.

---

## Phase 4 — PILOT  **[COMPLETE]**

> All outcomes recorded in `PHASE4_STATUS.md`. Summary:
> - 1 model (Qwen2.5-VL-7B) × bar family × 50 items × K=4 × 3 seeds.
> - Parse-success: 100% on all 3 seeds (600 total predictions).
> - REA AUROC: 0.954 vs best baseline B1 (token logprob) 0.923.
> - Bootstrap CI on AUROC_REA − AUROC_B1: [−0.082, +0.136] — directional, N=50 not sufficient
>   for significance; full E1 at N=350 needed.
> - Regime-B check PASS: low-REA → acc=0.13; high-REA → acc=0.97. REA tracks accuracy.
> - RFR = 0.30: 30% of instances flip across K=4 bar styles.
> - Gate: PASS — pipeline clean, logging complete, curves sane.

**Gate:** pipeline is clean, logging is complete, curves are sane. Only then scale up.

---

## Phase 5 — E1: does REA predict correctness?  **[CONDITIONAL PASS — replication pending]**

> Outcomes recorded in `PHASE5_STATUS.md`. Summary (Qwen2.5-VL-7B, N=350, K=8, 3 seeds):
> - REA AUROC 0.837 > best baseline B1 (token logprob) 0.796 (+0.041).
> - Bootstrap 95% CI on diff: [−0.010, +0.093]; one-sided p=0.058.
> - Regime-B guard: PASS (lowest-REA decile acc=0.018, highest=0.868).
> - RM acc: 0.677 (+2.9pp vs single-render 0.648). ECE(REA)=0.181 ≈ ECE(B1)=0.186.
> - Per-family: REA wins bar+log_axis; B1 wins grouped_bar, pie, stacked_bar; line single-class.
> - **Qualified pass.** CI just overlaps zero at two-sided 95%; one-sided p<0.06.
>   Second-model replication (Phase 5b: Qwen2.5-VL-3B) needed before claiming significance.
>
> **This does NOT trigger the STOP condition** — REA is above B1, not below or equal.
> Proceeding to Phase 5b (second model) to close the significance gap.

### Phase 5b — Second-model replication  **[COMPLETE]**

> Qwen2.5-VL-3B, 350×K=8×3 seeds. REA 0.880 vs B1 0.888 (diff=−0.008, CI [−0.047,+0.030]
> — symmetric around zero, not a meaningful B1 win). Pooled 7B+3B (N=672): REA 0.867 vs
> B1 0.854, CI [−0.019,+0.046]. Regime-B clean on 3B. STOP condition not triggered.
>
> Two confounds identified:
> (1) `line` family single-class on 7B (all 50 correct → excluded from AUROC, shrinks N).
> (2) `scatter` comparison parser too strict for 3B: model outputs `'P5 (x=26.6)'`
>     (decorated label with parenthetical) which exceeds the 6-word bare-answer limit;
>     14/50 scatter instances fully unparseable on 3B, artificially suppressing 3B REA.
>
> Fix: relax parser for comparison qtype — strip trailing parentheticals before word-count.
> After fix, re-run 3B scatter inference and recompute pooled CI (~N=700). Expected to
> tighten CI enough to exclude zero.

### Phase 5c — Parser fix + re-run  **[COMPLETE]**

> Fix applied: `parse_answer()` now strips trailing parentheticals
> (`re.sub(r"\s*\([^)]*\)\s*$", "", val)`) before the 6-word bare-answer check.
> 3B scatter re-run: parse-success 100% (was 71.3%). However scatter is now single-class
> on the 3B (acc=0.00 — model systematically wrong on scatter regardless).
> 3B fixed: REA 0.830 vs B1 0.826 (+0.004, CI [−0.034,+0.044]).
> Pooled 7B+3B N=700: REA 0.834 vs B1 0.813, CI [−0.010,+0.053], one-sided p=0.089.
> CI still overlaps zero. Direction consistent; significance not yet achieved.

### Phase 5d — Third model or scoped claim  **[NEXT]**

Two options to close the CI:

**Option A — Third model (recommended):** Run InternVL2-8B or Qwen2.5-VL-7B-Chat on the
full 350-instance dataset. If REA > B1 there too, pool N=1050 — at the observed +0.022
effect size, N=1050 is expected to push the 95% CI above zero.

**Option B — Scope claim to non-degenerate families:** TRIED AND REJECTED (2026-06-24).
Restricting to 5 families (bar, log_axis, grouped_bar, stacked_bar, pie) flips the pooled
direction to B1 > REA (−0.026, CI [−0.063,+0.013]). Excluding line/scatter removes REA's
two strongest families. This is selective reporting and not a valid framing.

Pursue Option A (third model).

---

## Phase 6 — E2–E5  (only if E1 passes, 3–5 days)

- [ ] **E2 (RM accuracy):** single-render vs RM (mode/median) vs response self-consistency vs
  Chart-CoCa candidate-conditioned answering **at matched sample budget** (K=8 resampled
  responses vs K=8 renderings). Paired tests: McNemar (categorical) / paired bootstrap on
  per-item squared error (continuous). Report RFR & RER per family. *Watch:* RM "gains" must
  survive the matched-budget comparison — an unmatched budget invalidates E2.
- [ ] **E3 (error decomposition):** use intermediate reads to label each error as perception
  vs reasoning; report the split and which class RM repairs. Tie back to Analysis: RM should
  fix idiosyncratic perception errors, not systematic ones.
- [ ] **E4 (calibration):** reliability diagrams + ECE for REA vs baselines.
- [ ] **E5 (sensitivity / ablations):**
  - (a) K ∈ {2, 4, 8, 16}: plot accuracy/AUROC vs cost; find the knee.
  - (b) Single-factor ablation via `vary_one_factor` in the generator: rank style factors
    (aspect ratio, palette, gridlines, library, …) by how much disagreement they induce.

---

## Phase 7 — E6  (optional, compute-permitting)

- [ ] Fine-tune a 3–7B VLM with a **label-free** reward = cross-render agreement (no GT
  answers); hold out whole plot families to test generalization. Frame strictly as an
  extension — do not let it become the headline.

---

## Phase 8 — Write-up & pre-submission

- [ ] Replace **every** `[RESULT PLACEHOLDER]` / `--` cell with measured value + 95% CI;
  delete every `>>> TO RUN`.
- [ ] **No GT leakage** audit: confirm REA/RM never touch the answer key (only post-hoc
  scoring does).
- [ ] Fill every `{{double-brace}}` author in `rendereq.bib` from the real source;
  **verify every row of Table 1** (novelty table) against the cited paper.
- [ ] **Fresh arXiv scoop check** (fast-moving area); re-check Zoom Consistency (2604.15376)
  and Chart-CoCa (2508.11975).
- [ ] Independently verify Proposition 1 and complete the appendix proof (restrict to
  binary/modal-vs-rest if the multi-class argument is shaky).
- [ ] Swap to the ICLR 2027 template when the CFP posts; verify the deadline; anonymize;
  complete the reproducibility checklist; release generator + code + seeds with pinned versions.
- [ ] Get 2–3 independent human mock reviews; resolve every issue.

---

## Critical path & rough effort

```
Phase 0 (done) → Phase 1 (done) → Phase 2 env+harness (1–2d, GPU)
   → Phase 3 baselines (1d) → Phase 4 pilot (1d) → ── E1 ──> [GATE]
                                                       pass → E2–E5 (3–5d) → write-up
                                                       fail → re-scope (negative result)
```

Time-to-E1-answer is the number that matters — optimize to reach the E1 gate fast.

**Immediate next action:** run the Phase 2a install sequence above, then verify with
`python3 -c "import torch; print(torch.cuda.get_device_name(0))"`.

---

## The five things most likely to sink this (watch list)

1. **Parsing ambiguity inflates disagreement** → fix the answer contract in Phase 2 (gate on parse rate ≥ 95%).
2. **GT leakage into REA/RM** → keeps the core claim valid; audit structurally before trusting any number.
3. **Unmatched compute budget in E2** → RM vs self-consistency must use equal K samples or E2 is invalid.
4. **Regime-B masquerade** → high REA on systematically-wrong answers; check REA tracks accuracy, not mere agreement.
5. **Getting scooped** → re-run the novelty check right before submission; the wedge is sharp but the area moves monthly.
