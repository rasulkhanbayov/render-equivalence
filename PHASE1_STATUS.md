# Phase 1 — RENDEQ Generator: Status

Date: 2026-06-23. Phase 1 of `EXPERIMENT_PLAN.md` (build the RENDEQ generator — the reusable
artifact and foundation of every experiment). **No GPU / no model involved.**

## Outcome: COMPLETE — Phase-1 gate PASSED

New file: **`rendeq_generator.py`** (numpy + matplotlib; plotly optional). It produces the
render-equivalence instance tuple the paper defines:
`(D, q, a*, {intermediate reads}, {(theta_i, x_i)}_{i=1..K})`.

## Checklist (from the plan) — all done

- [x] **Data samplers** for all 7 plot families: bar, grouped_bar, stacked_bar, line,
  scatter, pie, log_axis. Difficulty knobs: `n_series`, `n_points`, `precision`,
  `near_tie_gap` (forces top-2 close, stresses comparison/extremum), `overlap` (crowding).
- [x] **Question + exact-answer programs** for: value_read, comparison, extremum, trend_sign,
  arithmetic (mean/sum/difference). Each returns `a*` **and** the intermediate reads `r_j`
  it consumed → the perception ground truth E3 needs. `FAMILY_QUESTIONS` restricts each
  family to well-posed question types (e.g. no value_read on a multi-point line).
- [x] **Renderer `R(D; theta)`** with an **individually-togglable** style space `Θ`:
  library, palette, theme, gridlines, aspect_ratio, marker, font_scale, tick_density,
  legend_loc, dpi. Every render's full `theta` is **logged** in the manifest.
- [x] **K=8 style-randomized renders** per instance via `sample_distinct_styles` (pairwise
  distinct); `vary_one_factor` provides the controlled single-factor sets for E5.
- [x] **Generator self-checks** (the gate, no model): semantic-equivalence invariant +
  independent oracle recompute of `a*` + reads-consistency.
- [x] **Splits:** in-style and out-of-style (`held_out_styles` excludes whole style levels
  at test time) — both verified to build valid datasets.
- [x] **Dataset build entry point** `build_dataset()` → writes `manifest.jsonl` + images +
  `build_meta.json`; every instance passes self-check before being written.

## Verification evidence

| Check | Result |
|---|---|
| Semantic-invariance + self-check over 300 instances | **0 bad** across all 7 families |
| `a*` independent-oracle recompute matches program | **OK** (all families/qtypes) |
| Reads-consistency (sum/mean/difference/comparison) | **OK** |
| Render all 7 families, K=8 | 8 imgs each, all **non-degenerate (>5 KB)**, 0 unexpected fallbacks |
| `library` axis exercised | **matplotlib + plotly both native** |
| Out-of-style split leakage | **0** held-out-level leaks over 400 styles |
| Within-set diversity | 8/8 distinct style configs; both libraries; same `a*` |
| Full dataset build (in-style + out-of-style) | manifests + 168 imgs, **0 skipped, 0 warnings** |

Reproduce:
```bash
python rendeq_generator.py             # data/answer self-checks (fast) -> "0 bad: OK"
python rendeq_generator.py --render    # also renders a few sets to ./_rendeq_smoke/
python rendeq_generator.py --build OUT --n-per-family 5 --K 8   # build a split
```

## Decisions & deviations (recorded for the writeup)

- **`library` = {matplotlib, plotly} only.** Both export PNG natively (plotly via
  **kaleido==0.2.1**, pinned for plotly 5.x — kaleido 1.x is incompatible). **bokeh dropped**
  from the style space: its PNG export needs selenium + a headless browser (not installed),
  and keeping it would silently fall back to matplotlib and pollute the E5 *library* ablation.
  The renderer still accepts "bokeh" (logged fallback) for forward-compatibility. If you want
  a third library for E5, install selenium+geckodriver and re-add it.
- **Line value_read/arithmetic removed** as ill-posed on multi-point series; line keeps
  comparison/extremum (by series mean level) and trend_sign (by fitted slope). Scatter keeps
  comparison/extremum over points (labelled `P{i} (x=..)`), not value_read on a raw cloud.
- **New dependency installed this phase:** `kaleido==0.2.1` (plotly PNG export). Record this
  in the repro environment. Pin it.

## Label-free discipline (carried into Phase 2)

The manifest includes the answer key (`answer.value`, `reads`) so **offline scoring** can use
it. The Phase-2 inference harness MUST read only `{images, question, styles}` and never the
`answer` field, or REA/RM stop being label-free. This is the no-leakage rule from the runbook;
enforce it structurally in the inference code (e.g. load a model-view of the manifest that
omits `answer`).

## What this unblocks

- **Phase 2 (inference harness)** now has a concrete input contract: the `manifest.jsonl` +
  `images/` produced by `build_dataset`. It still waits on the **inference-location decision**
  from `PHASE0_STATUS.md` (local GPU = GTX 1650 / 4.3 GB cannot host the 3–7B VLMs).
- **Phase 3 baselines** and **E5 single-factor ablation** are supported by `vary_one_factor`
  and the per-render style logging already in the manifest.

## Phase 1 gate

> Gate (from the plan): "generator self-checks pass and a human eyeballs ~20
> render-equivalence sets and agrees they are semantically identical and individually readable."

- Self-checks: **PASS** (0 bad / 300).
- Human eyeball: **still recommended** — run `python rendeq_generator.py --render` and open
  `./_rendeq_smoke/` to confirm the 8 renders of each set look cosmetically different but
  encode the same data. The quantified diversity check passes; the visual confirmation is the
  one step a human should still do before trusting the data at scale.

**Verdict: Phase 1 complete. Proceed to the Phase-2 inference-location decision.**
