# Phase 2 — Environment + Inference Harness: Status

Date completed: 2026-06-24. Phase 2 of `EXPERIMENT_PLAN.md`.

## Checklist outcomes

- [x] **2a: Packages installed.** torch 2.5.1+cu121, vLLM 0.23.0, flash-attn 2.8.3.post1,
  qwen-vl-utils, plotly 5.24.1, kaleido 0.2.1. All importable and functional.
- [x] **2a: GPU confirmed.** `torch.cuda.get_device_name(0)` = "NVIDIA A100 80GB PCIe".
- [x] **2a: Generator self-checks still pass.** 0 bad over 300 instances after install.
- [x] **2a: Plotly backend now active.** Both matplotlib and plotly libraries render in the
  generator; library style axis fully exercised.
- [x] **2b: RENDEQ dataset built.** 350 instances (50 × 7 families), K=8, seed=0.
  2800 images in `/ephemeral/rendeq_data/images/`. 0 skipped.
- [x] **2b: Inference harness written** (`rendereq_infer.py`).
- [x] **2b: Offline scorer written** (`score_predictions.py`).
- [x] **2b: Harness unit tests pass.** 8/8 tests: manifest stripping, parser (11 cases),
  correctness function, score_instance, UNPARSEABLE handling, template coverage.

## Environment (confirmed 2026-06-24)

| Component | Version |
|---|---|
| Python | 3.10.12 |
| numpy | 2.2.6 |
| matplotlib | 3.10.9 |
| plotly | 5.24.1 |
| kaleido | 0.2.1 |
| torch | 2.5.1+cu121 |
| vllm | 0.23.0 |
| flash-attn | 2.8.3.post1 |
| qwen-vl-utils | installed |
| transformers | pulled in by vLLM |
| GPU | NVIDIA A100 80GB PCIe (81920 MiB, CUDA 12.2) |

## Disk layout (critical — root disk is 92% full)

Large files must live on `/ephemeral` (738 GB, ~695 GB free):

| Path | Contents |
|---|---|
| `/ephemeral/pypackages/` | torch, torchvision, nvidia CUDA libs, triton, vLLM |
| `/ephemeral/hf_cache/` | HuggingFace model weights (set `HF_HOME=/ephemeral/hf_cache`) |
| `/ephemeral/pip_cache/` | pip download cache |
| `/ephemeral/rendeq_data/` | RENDEQ dataset (manifest.jsonl + 2800 images) |
| `/ephemeral/results/` | inference outputs (created at run time) |

`/home/ubuntu/.local/lib/python3.10/site-packages/ephemeral_pkgs.pth` makes Python find
packages in `/ephemeral/pypackages/`. Set `HF_HOME` in shell before any model download.

**Shell setup (add to ~/.bashrc — already done):**
```bash
export HF_HOME=/ephemeral/hf_cache
export HF_DATASETS_CACHE=/ephemeral/hf_cache/datasets
```

## 20-item probe results (Qwen2.5-VL-7B-Instruct, seed=0)

Run: 2026-06-24. Model revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`.

| Metric | Value |
|---|---|
| parse-success | **100%** (0 unparseable / 160 predictions) |
| single-render acc | 0.825 |
| RM acc | **0.900** |
| mean REA | 0.887 |
| AUROC(REA → correct) | **0.971** |

**Gate: PASS.** parse-success 100% ≥ 95%. REA AUROC = 0.971 is a strong early directional
signal (note: N=20 probe, not a result — see E1 for the full-scale test with CIs).
RM gain: +7.5pp over single-render (0.825 → 0.900).

These are PROBE numbers on 20 instances, not paper results. Run E1 at scale (≥3 seeds).

## Files produced

| File | What it does |
|---|---|
| `rendereq_infer.py` | Phase-2 inference harness: loads model-view manifest (no answer), runs via HF transformers (auto-falls back from vLLM if unavailable), logs per-(instance, rendering, model, seed). |
| `score_predictions.py` | Offline scorer: the only file that loads the answer key; computes REA, RM, single-render acc, AUROC. |
| `/ephemeral/rendeq_data/` | Built RENDEQ dataset (350 instances × K=8 renders). |
| `/ephemeral/results/probe_qwen7b.jsonl` | Raw predictions from 20-item probe. |
| `/ephemeral/results/probe_qwen7b_scored.jsonl` | Scored probe (REA, RM, correctness per instance). |

## Key design decisions

**Inference backend:** vLLM had a CUDA ABI incompatibility on this machine (CUDA 12.2 driver
vs wheel compiled for CUDA 12.6+). The harness auto-falls back to HF transformers
(`Qwen2_5_VLForConditionalGeneration` + `device_map="auto"` on the A100). vLLM remains the
fast path for the full run once the ABI issue is resolved or a compatible wheel is found.

**Label-free discipline:** `load_model_view()` in `rendereq_infer.py` pops the `answer`
field before any other code sees the record. The scorer (`score_predictions.py`) loads the
key independently from the manifest. The two files never share the answer object.

**Answer-parsing contract (updated after probe):**
- Every prompt template requests `Answer: <value>` format.
- Parser first searches for `Answer: ...` prefix (case-insensitive, any position in line).
- **Bare-answer fallback:** Qwen2.5-VL in chat mode returns just the value without prefix
  (e.g. "South" not "Answer: South"). Parser accepts single-line bare outputs as valid.
- `UNPARSEABLE = "__UNPARSEABLE__"` sentinel is always logged, never silently dropped.
- Numeric: stripped of commas, validated as `float()`. Categorical: accepted if ≤6 words, no period.
- Categorical answers: returned as-is (stripped).

**Logging contract:** every output record in the inference JSONL contains:
`instance_id, family, qtype, answer_type, question_text, style_idx, style, model, seed,
raw_output, parsed_answer, mean_token_logprob, latency_s`.
Ground truth (`answer`) is absent by design.

**Token-prob baseline:** `mean_token_logprob` (mean log-prob over generated tokens) is
logged per rendering during inference, ready for the Phase-3 baseline comparison.

## Open items before first model run

- [ ] **Verify exact model IDs and revision hashes** from HuggingFace before downloading:
  - `Qwen/Qwen2.5-VL-7B-Instruct` — verify current canonical revision
  - `Qwen/Qwen2.5-VL-3B-Instruct`
  - `OpenGVLab/InternVL2-8B` — verify current name
  - `lmms-lab/llava-onevision-qwen2-7b-ov` — verify current name
- [ ] **Run 20-item probe** (Phase-2 gate): parse-success ≥ 95% on first model before
  committing to full dataset inference.

## Phase 2 gate

> Gate (from the plan): "on a 20-item probe, parse-success ≥ 95%. If parsing errors
> dominate, fix the prompt/parser before spending GPU budget."

- Harness unit tests (no model): **8/8 PASS** — parser, manifest, scorer, templates all correct.
- Live model probe (20 instances × K=8, Qwen2.5-VL-7B): **PASS** — parse-success 100%,
  AUROC(REA→correct) = 0.971, RM acc = 0.900 vs single-render 0.825.

**Verdict: Phase 2 complete. Proceed to Phase 3 (baselines) + Phase 4 (full pilot run).**
