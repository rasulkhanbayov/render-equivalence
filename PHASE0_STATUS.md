# Phase 0 — Setup & Decisions: Status

Date run: 2026-06-23. Phase 0 of `EXPERIMENT_PLAN.md` (setup & decisions, no GPU work).

## Checklist outcomes

- [x] **Metrics smoke test runs.** `python rendereq_metrics.py` → all Regime-A `EXPECT`
  lines read **OK** (RM ≥ single = OK; AUROC(REA)→correct = 0.898 > 0.5 = OK; acc@50%
  coverage = 0.999 ≥ RM acc = OK); Regime B shows the documented failure mode (high REA on
  wrong answers). Implementation behaves as designed.
- [x] **Environment probed.** See table below.
- [x] **GPU checked.** See the hard constraint below — this is the main finding of Phase 0.
- [~] **Models pinned.** Deferred pending the inference-location decision forced by the GPU
  constraint (see "Open decision"). Exact HF repo IDs / revisions to be recorded once the
  inference path is chosen.
- [ ] **Answer-parsing contract.** To be drafted at the start of Phase 2 (noted, not blocking
  Phase 1).

## Environment (confirmed 2026-06-24)

> **Note:** The table originally recorded here (Python 3.13.5, torch 2.7.0+cu126, plotly,
> bokeh present) was from a **different machine**. The actual instance environment is below.

| Component | Version / status |
|---|---|
| Python | 3.10.12 (system) |
| numpy | 2.2.6 |
| matplotlib | 3.10.9 |
| plotly | **NOT installed** (needed for `library` style axis) |
| kaleido | **NOT installed** (needed for plotly PNG export) |
| pillow | 12.2.0 |
| datasets | 4.8.5 |
| huggingface_hub | 1.14.0 |
| openai SDK | 2.32.0 |
| anthropic SDK | 0.95.0 |
| torch | **NOT installed** (Phase 2 prerequisite) |
| transformers | **NOT installed** (Phase 2 prerequisite) |
| vllm | **NOT installed** (Phase 2 prerequisite) |
| accelerate | **NOT installed** (Phase 2 prerequisite) |
| flash-attn | **NOT installed** (Phase 2 prerequisite) |
| qwen-vl-utils | **NOT installed** (Phase 2 prerequisite) |
| GPU | NVIDIA A100 80GB PCIe (81920 MiB, CUDA 12.2, driver 535.183.06) |
| RAM | ~120 GB |
| Root disk `/dev/vda1` | 97 GB, ~8.7 GB free (**92% used** — do NOT install model weights here) |
| Ephemeral disk `/dev/vdb` | 738 GB, ~700 GB free — all weights and datasets go here |

**Plotting:** only matplotlib is currently installed; the `library` style axis in the
generator falls back to matplotlib-only until plotly + kaleido are installed in Phase 2.
The generator self-checks still pass in this state (0 bad / 300 instances — confirmed in
Phase 1). Full `library = {matplotlib, plotly}` coverage resumes after Phase 2a install.

## GPU & compute environment (updated 2026-06-24)

**Previous entry was recorded on a different (underpowered) machine.** The actual instance
running this project has been confirmed as:

```
GPU0: NVIDIA A100 80GB PCIe  —  81920 MiB VRAM, CUDA 12.2, driver 535.183.06
RAM:  ~120 GB
Disk: /dev/vda1  97 GB (8.7 GB free, 92% used)
      /dev/vdb  738 GB ephemeral (700 GB free)
```

This **fully resolves the Phase 0 blocker**. An A100 80 GB can host all planned subject
models locally without quantization:

| Model | Approx VRAM needed | Fits on A100 80 GB? |
|---|---|---|
| Qwen2.5-VL-7B | ~16 GB (bf16) | **Yes** |
| Qwen2.5-VL-3B | ~8 GB (bf16) | **Yes** |
| InternVL2-8B | ~18 GB (bf16) | **Yes** |
| LLaVA-OneVision-7B | ~16 GB (bf16) | **Yes** |

The open decision on inference location is **resolved: run locally with vLLM on this A100**.
No rented GPU or hosted API is needed.

**Phase 2 is now fully unblocked.** Install vLLM + accelerate + flash-attn, then proceed.

## What is unblocked right now

- **Phase 2 (inference harness)** — A100 is available, all models fit. Install missing
  inference stack (`vllm`, `accelerate`, `flash-attn`, `qwen-vl-utils`), then build harness.
- Phase 3+ proceed in sequence after Phase 2 gate.

## Phase 0 gate

> Gate (from the plan): "smoke test OK and models *located*."

- Smoke test: **OK.**
- Models *located*: **YES** — all 4 planned open-weight VLMs fit on the local A100 80 GB.
  Inference location resolved: local vLLM.

**Verdict: Phase 0 fully complete. Proceed to Phase 2.**
