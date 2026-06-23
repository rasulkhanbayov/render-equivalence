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

## Environment (pinned)

| Component | Version / status |
|---|---|
| Python | 3.13.5 |
| numpy | 2.1.3 |
| matplotlib | 3.10.0 |
| plotly | 5.24.1 |
| bokeh | 3.6.2 |
| pandas | 2.2.3 |
| Pillow | 11.1.0 |
| torch | 2.7.0+cu126 (CUDA 12.6) |
| transformers | 5.1.0 |
| openai (SDK) | 2.17.0 |
| vllm | not installed |
| accelerate | not installed |
| flash-attn | not installed |
| qwen-vl-utils | not installed |
| anthropic (SDK) | not installed |
| google-generativeai (SDK) | not installed |

**Plotting coverage is good:** matplotlib + plotly + bokeh are all present, so the *library*
style axis (a key nuisance factor in `Θ`) can be exercised immediately. Phase 1 (the RENDEQ
generator) is **fully unblocked** — it needs no GPU and no inference stack.

## Hard constraint discovered: local GPU cannot host the subject VLMs

```
torch CUDA available: True
GPU0: NVIDIA GeForce GTX 1650, 4.3 GB VRAM
```

A 4.3 GB GPU **cannot run** the planned subject models locally. For reference, Qwen2.5-VL-7B
needs ~16 GB+ even quantized; the 3B needs ~8 GB+; InternVL-8B and LLaVA-OneVision-7B are
larger still. So `vllm`/`accelerate`/`flash-attn` being absent is moot — local open-weight
inference at the planned scale is not viable on this machine.

This does **not** block Phase 1. It forces a decision before Phase 2 (inference).

## Open decision (needed before Phase 2, NOT before Phase 1)

How to run subject-model inference, given no capable local GPU:

1. **Rented GPU** (cloud A100/L4/4090 by the hour) — run the planned open-weight grid
   (Qwen2.5-VL-7B/3B, InternVL-8B, LLaVA-OneVision-7B) with vLLM. Closest to the plan as
   written; keeps open-weight reproducibility. Cost: GPU-hours.
2. **Hosted open-weight APIs** (e.g. a serverless inference provider that hosts Qwen2.5-VL /
   InternVL) — no infra, pay per call; verify the exact served checkpoint/revision so results
   are reproducible.
3. **API models as the primary slice** — the plan currently scopes API models to a *small-N
   breadth slice only* (cost). Promoting them to primary changes the contribution's framing
   ("brittle deployable open VLMs") and should not be done lightly. The `openai` SDK is
   already installed; one GPT-class model is reachable, but Claude/Gemini SDKs are not yet
   installed.

Recommendation: **option 1 (rented GPU)** to stay faithful to the plan and keep open-weight
reproducibility; fall back to option 2 if GPU rental is impractical. Either way, **pin the
exact served checkpoint/revision hash** when the path is chosen.

## What is unblocked right now

- **Phase 1 (RENDEQ generator)** — no GPU, no inference. This is the longest pole and the
  reusable artifact; it is the right next thing to build on this machine.
- Phase 2 (inference harness) and Phase 3 (baselines that need logprobs) wait on the
  inference-location decision above.

## Phase 0 gate

> Gate (from the plan): "smoke test OK and models *located*."

- Smoke test: **OK.**
- Models *located*: **partially** — the models are identified, but the local GPU cannot host
  them, so the *where-to-run* decision is open. Phase 1 proceeds regardless; the decision is
  due before Phase 2.

**Verdict: proceed to Phase 1.** Resolve the inference-location decision in parallel (it does
not block generator work).
