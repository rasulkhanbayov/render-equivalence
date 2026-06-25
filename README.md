# Render-Equivalence — paper bundle (first-draft, pre-experiment)

This bundle is a near-submission-ready **first paper** skeleton plus a runnable
reference implementation. The idea is chosen to fit your constraints: **label-free
/ auto-verifiable** (no annotation), **mid compute** (mostly inference + an optional
small fine-tune), a **clean single contribution** for a first paper, and an
**ML-venue** shape (reliability / selective prediction / test-time scaling).

Everything empirical in the paper is a **placeholder**. Your job is to run the
experiments in `rendereq_runbook.txt` and fill them in.

---

## The one-paragraph pitch

A scientific figure is drawn from data by a program, so the *same data* can be
re-rendered in many cosmetically different but semantically identical ways that
share an **exact** answer. VLMs are known to be brittle to such cosmetic changes —
that part is *not* new. The new, constructive step: use a model's **agreement
across re-renderings** as (1) a **label-free reliability signal** (abstain when it
disagrees; calibrate confidence) and (2) a **free test-time accuracy gain**
(answer = aggregate across renderings). We ship the controlled generator as a
reusable artifact and decompose error into perception vs. reasoning using
programmatic ground truth.

- **REA** (Render-Equivalence Agreement): label-free reliability score.
- **RM** (Render Marginalization): label-free aggregation (mode/median).

## Why this is (we think) open — and the delta vs the closest work

The brittleness *finding* is established (RobustCQA, "Losing the Plot", Chart-RVR,
and Zhao et al. 2026 on RL-finetuned VLMs). The training-with-verifiable-reward and
chart-synthesis spaces are crowded (ChartVerse, Chart-RL, ChartGen, Perception-R1,
PEARL). Crucially, the field is **converging on label-free consistency as a free
confidence signal** right now — so the framing must be sharp. The two closest
neighbors:

- **Zoom Consistency (2026)** — consistency as a free confidence signal, validated
  by AUROC, but for GUI grounding via a coordinate-geometry quantity in a zoom
  pipeline. Same *family*, different signal and domain.
- **Chart-CoCa (CIKM'25)** — label-free test-time accuracy gains for charts, but via
  *candidate-conditioned answering at a fixed image* (response resampling).

Our wedge changes the **axis of variation** to semantics-preserving **re-rendering
of the same data** — content-preserving and exactly verifiable, which response /
path / checkpoint consistency and content-altering pixel augmentation are not — and
gets *both* a reliability signal (REA) and a free accuracy gain (RM) from one
mechanism, on *continuous* answers with a perception/reasoning decomposition.

- vs **robustness benchmarks**: they *diagnose* brittleness; we turn agreement into
  a *label-free correctness predictor* and an *accuracy-recovery* rule.
- vs **verifiable-reward training** (Chart-RL) and **VL-Calibration (2026)**: those
  need ground-truth labels and/or training; we are label-free and training-free at
  use time.
- vs **Khan & Fu 2024 / self-consistency**: they resample *responses/paths at a
  fixed input*; we vary the *rendering of the input*.

The released artifact is **RENDEQ**: render-equivalence sets with exact ground truth,
single-style-factor controllability (for causal attribution), an out-of-style split,
a real-data anchor, and two reusable diagnostics — **RFR** (render-flip rate,
instability) and **RER** (render-equivalence robustness, style-averaged accuracy).

**Novelty is a hypothesis.** Before submitting, do the pre-submission novelty check
below.

## Files

**Paper bundle (the idea + draft):**

| File | What it is |
|---|---|
| `main.tex` | The full paper draft (ACL template, `[review]` mode). Compiles to 7 pages. |
| `rendereq.bib` | Bibliography. **Placeholder authors in `{{double braces}}` need real names.** |
| `acl.sty`, `acl_natbib.bst` | Official ACL style files (downloaded from the ACL repo). |
| `main.pdf` | Pre-built PDF so you can read it immediately. |
| `renderEq_paper_bundle.zip` | Zipped copy of the paper bundle for upload/Overleaf (redundant with the files above). |
| `rendereq_metrics.py` | numpy-only reference code: REA, RM, AUROC, risk-coverage, ECE, bootstrap CI, McNemar, paired bootstrap. Run it: `python3 rendereq_metrics.py` (synthetic smoke test). |
| `rendereq_runbook.txt` | Step-by-step experiment protocol. **Read its top box first.** |
| `README.md` | This file. |

**Execution layer (added while running the experiments — see "Status" below):**

| File | What it is |
|---|---|
| `EXPERIMENT_PLAN.md` | Phased build-and-run plan that sequences the runbook protocol (what to build, in what order, what gates each step). |
| `rendeq_generator.py` | **The RENDEQ generator** (Phase 1 artifact): produces render-equivalence sets — data → question → exact answer + intermediate reads → K styled renders — across 7 plot families. Run `python rendeq_generator.py` for self-checks, `--render` to render a sample, `--build OUT` to build a dataset. Needs `matplotlib` (+ optional `plotly`/`kaleido` for the `library` style axis). |
| `PHASE0_STATUS.md` | Phase 0 (setup) outcomes: pinned environment + GPU (A100 80GB). |
| `PHASE1_STATUS.md` | Phase 1 (generator) outcomes: self-check evidence, design decisions. |
| `PHASE2_STATUS.md` | Phase 2 (harness) outcomes: packages, probe results, design decisions. |
| `PHASE3_STATUS.md` | Phase 3 (baselines) outcomes: B1–B5 coverage, E1 probe AUROC table. |
| `rendereq_infer.py` | Phase-2 inference harness. Structurally strips `answer`; HF transformers primary. |
| `rendereq_baselines.py` | Phase-3 baseline harness: verbalized conf, self-consistency, Khan&Fu, prompt-ensemble. |
| `score_predictions.py` | Offline scorer: the ONLY file that loads the answer key; E1 comparison table. |
| `requirements.txt` | Python deps for the execution layer (generator + metrics). |

## Status (where the experiments stand)

This bundle started as a pre-experiment draft and is now mid-execution. See
`EXPERIMENT_PLAN.md` for the full plan and the `PHASE*_STATUS.md` files for what is done:

- **Phase 0 (setup):** complete. Environment pinned. GPU confirmed (2026-06-24):
  **A100 80GB PCIe** — all planned VLMs fit locally; inference-location blocker resolved.
- **Phase 1 (RENDEQ generator):** **complete and verified** (`rendeq_generator.py`;
  self-checks pass 0-bad over 300 instances; all 7 families render cleanly).
- **Phase 2 (environment + harness):** **complete (2026-06-24).** torch/HF transformers/
  flash-attn installed; RENDEQ dataset built (350 × K=8); `rendereq_infer.py` and
  `score_predictions.py` written and unit-tested. Probe (N=20): parse-success 100%,
  AUROC(REA→correct)=0.971, RM=0.900 vs single=0.825.
- **Phase 3 (baselines):** **complete (2026-06-24).** All 5 baseline signals (B1–B5) in
  `rendereq_baselines.py`; 100% coverage on probe. E1 directional PASS: REA 0.971 ≥ best
  baseline (B2 verbalized conf 0.912) on N=20. See `PHASE3_STATUS.md`.
- **Phase 4 (pilot run):** **complete (2026-06-24).** Bar family, 50 items, K=4, 3 seeds.
  Parse-success 100%, REA AUROC 0.954, Regime-B check PASS. Pipeline clean.
  See `PHASE4_STATUS.md`.
- **Phase 5 (full E1 through 5d):** **complete (2026-06-24).** 7B: REA 0.837 > B1 0.796;
  3B fixed: REA 0.830 > B1 0.826; pooled N=700: REA 0.834 vs B1 0.813, CI [−0.010,+0.053].
  Scoping to non-degenerate families reverses direction (Option B invalid). Regime-B clean
  on all analyses. REA wins on bar/log_axis; B1 wins on pie/stacked_bar. STOP condition not
  triggered. Third model needed for CI to clear zero. See `PHASE5_STATUS.md`.

Everything empirical in `main.tex` is still a **placeholder**; no results have been produced.

## How to compile

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Requires a TeX Live install with `natbib`, `hyperref`, `tikz`, `booktabs`.

## Switching to the ICLR template (when ICLR 2027 CFP is posted)

This draft uses the ACL template because the ICLR 2027 style file is not out yet
and ACL compiles cleanly today. The content is venue-agnostic. To switch:

1. Download the official `iclr2027_conference.sty` / `.bst` when released.
2. Replace `\usepackage[review]{acl}` with the ICLR class/style preamble from
   their template.
3. Move the author block to ICLR's format; keep it anonymous for review.
4. Re-run the compile sequence. The body, figures, tables, and bib should carry
   over with minimal edits (section commands and the citation macros are standard).

Target deadline: **ICLR 2027**, historically ~late September 2026 (VERIFY when the
CFP posts). NeurIPS 2026 (~mid-May 2026) has already passed.

## Run the code

```bash
python3 rendereq_metrics.py
```

You should see a **Regime A** block where `RM >= single`, `AUROC(REA) > 0.5`, and
`acc @ 50% coverage >= RM acc` all read **OK**, and a **Regime B** block that
intentionally shows the failure mode (high agreement on wrong answers). This is a
code sanity check on synthetic data — **not** a paper result.

---

## VERIFICATION CHECKLIST (do all of these before submission)

**Claims & experiments**
- [ ] Run **E1 first**. Confirm REA beats the best label-free baseline (AUROC,
      with a paired-bootstrap CI on the difference). If not, re-scope per the runbook.
- [ ] Replace every `[RESULT PLACEHOLDER]` and `--` cell with measured values + CIs.
- [ ] >= 3 seeds on every headline number.
- [ ] Match inference budgets between RM and response self-consistency in E2.
- [ ] Confirm no ground-truth leakage into REA/RM.

**Citations & related work**
- [ ] Fill in every `{{... Authors}}` / `{{... Team}}` placeholder in `rendereq.bib`
      with the real author list from the arXiv abstract page. (Verified-author
      entries already present: Khan & Fu 2024, Srinivasan et al. 2024, Snell et al.
      2024, Tong et al. 2024.)
- [ ] Verify **every row of Table 1** (the novelty table) against the actual cited
      paper. It is marked `[UNVERIFIED]` for a reason.
- [ ] Do a fresh scoop check on arXiv in the weeks before submission — this is a
      fast-moving area. Search terms: "render equivalence VLM", "label-free
      reliability chart VLM", "re-rendering consistency selective prediction",
      "test-time augmentation chart reasoning", "consistency free confidence VLM",
      "candidate-conditioned answering chart", "render-flip rate". Pay special
      attention to Zoom Consistency (2604.15376) and Chart-CoCa (2508.11975).

**Theory**
- [ ] Independently verify Proposition 1 and complete the appendix proof. Restrict
      the claim to the binary/modal-vs-rest case if the multi-class plurality
      argument is shaky. The independence assumption is an idealization — keep the
      "what this does NOT say" paragraph honest.

**Logistics**
- [ ] Verify exact subject-model names/versions before buying compute.
- [ ] Verify which public chart benchmarks expose underlying tables (for the
      real-data external-validity anchor).
- [ ] Verify the ICLR 2027 deadline and swap to the ICLR template.
- [ ] Complete the venue reproducibility checklist; release generator + code + seeds.

**Honesty**
- [ ] State RM's K× inference cost and that it cannot fix systematic errors.
- [ ] If E1 is negative, report it as a clean negative result — do not bury it.
- [ ] You are responsible for every claim; AI assisted drafting only.
