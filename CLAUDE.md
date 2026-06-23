# CLAUDE.md — 2-ACL / Render-Equivalence

Guidance for working inside this bundle. This is one research-paper bundle in the
`Rasul_research_ideas` collection (see the root `CLAUDE.md` for repo-wide conventions); the
rules below are what is specific to **Render-Equivalence**.

## What this bundle is

A *submission-shaped but results-pending* paper plus a runnable execution layer. The idea:
a scientific figure is rendered from data by a program, so the **same data** can be redrawn
in many cosmetically different but semantically identical ways that share an **exact**
answer. We turn a VLM's **agreement across re-renderings** into (1) a label-free reliability
signal (**REA**) and (2) a free test-time accuracy gain (**RM**), and ship the controlled
generator (**RENDEQ**) as a reusable artifact.

Target venue: ICLR 2027 (drafted on the ACL template because the ICLR style file is not out
yet; the body is venue-agnostic). Every empirical number in the paper is a **placeholder**
until the experiments are run.

## Files

**Paper bundle:** `main.tex` (draft), `rendereq.bib` (`{{double-brace}}` authors need real
names), `acl.sty` / `acl_natbib.bst` (style), `main.pdf` (prebuilt), `rendereq_runbook.txt`
(experiment protocol — read its top box first), `README.md` (entry point),
`renderEq_paper_bundle.zip` (redundant zipped copy).

**Execution layer (added while running the experiments):**
- `EXPERIMENT_PLAN.md` — phased build-and-run plan that sequences the runbook.
- `rendeq_generator.py` — **the RENDEQ generator** (Phase 1 artifact). Data → question →
  exact answer + intermediate reads → K styled renders, across 7 plot families.
- `rendereq_metrics.py` — numpy-only REA, RM, RFR, RER, AUROC, risk–coverage, ECE, McNemar,
  paired bootstrap.
- `PHASE0_STATUS.md`, `PHASE1_STATUS.md` — what each completed phase produced and decided.
- `requirements.txt` — Python deps for the execution layer.

## Current status (keep this in sync when you make progress)

- **Phase 0 (setup):** complete. Environment pinned. Hard constraint: the local GPU
  (GTX 1650, 4.3 GB) cannot host the 3–7B subject VLMs.
- **Phase 1 (RENDEQ generator):** **complete and verified** — self-checks pass 0-bad over
  300 instances; all 7 families render cleanly (matplotlib + plotly).
- **Phase 2+ (model inference, E1–E6):** not started — blocked on the inference-location
  decision (rented GPU / hosted inference) from `PHASE0_STATUS.md`.

## Non-negotiable rules for this bundle

1. **E1 is the make-or-break gate, run it first.** REA must beat the best label-free baseline
   at predicting correctness (AUROC, paired-bootstrap CI on the difference). If it does not,
   STOP and re-scope as a controlled testbed + honest negative result (see the runbook's
   "IF E1 FAILS"). Do not build/polish E2–E6 on a failed E1.
2. **REA and RM are label-free — never let ground truth leak in.** The generator's
   `manifest.jsonl` includes the answer key (`answer.value`, `reads`) for **offline scoring
   only**. The Phase-2 inference harness must read only `{images, question, styles}` and never
   the `answer` field. Enforce this structurally (load a model-view manifest that omits
   `answer`).
3. **Every number in `main.tex` is a placeholder until measured.** Replace each
   `[RESULT PLACEHOLDER]` / `--` with a measured value + 95% CI; ≥ 3 seeds; delete every
   `>>> TO RUN` once real. Never present synthetic smoke-test output as a result.
4. **Match compute budgets** when comparing RM vs response self-consistency (K renders vs K
   resampled responses), or E2 is invalid.
5. **Watch the Regime-B trap:** high REA on systematically-wrong answers. Verify REA tracks
   *accuracy*, not mere agreement.
6. **Cite honestly.** Fill every `{{double-brace}}` author in `rendereq.bib` from the real
   source; verify every row of the novelty table (Table 1); re-run the arXiv scoop check right
   before submission (fast-moving area; watch Zoom Consistency 2604.15376 and Chart-CoCa
   2508.11975).
7. **The human verifies and owns everything** — Proposition 1, the proof, and every claim. AI
   assisted drafting only. Keep submissions anonymous (double-blind).

## Build & run

LaTeX (needs TeX Live with `natbib`, `hyperref`, `tikz`, `booktabs`; there is **no TeX
toolchain on this machine** — verify compiles elsewhere):

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Execution layer (`pip install -r requirements.txt`):

```bash
python rendereq_metrics.py                       # metrics smoke test (synthetic; not a result)
python rendeq_generator.py                       # generator self-checks -> "0 bad: OK"
python rendeq_generator.py --render              # render a sample set to ./_rendeq_smoke/
python rendeq_generator.py --build OUT --K 8     # build a dataset (manifest.jsonl + images)
```

**Dependency note:** `kaleido` is pinned to `0.2.1` (plotly 5.x PNG export); kaleido 1.x is
incompatible with plotly 5.x. bokeh is intentionally not used (its PNG export needs
selenium + a headless browser), so the generator's `library` style axis is
{matplotlib, plotly}.

## When you finish a phase

Add/refresh a `PHASE<N>_STATUS.md` with what was built, the verification evidence, decisions
and deviations, and what it unblocks; update the "Current status" section above and the
status block in `README.md` and `EXPERIMENT_PLAN.md` so the three stay consistent.
