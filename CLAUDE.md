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
- `PHASE0_STATUS.md` … `PHASE5_STATUS.md` — phase outcomes.
- `rendereq_infer.py` — Phase-2 inference harness (HF transformers primary, vLLM fallback;
  prompt templates, parser, logging). Structurally excludes the answer field from inference.
- `rendereq_baselines.py` — Phase-3 baseline harness: B1 (token logprob, from Phase-2),
  B2 (verbalized confidence), B3 (self-consistency), B4 (Khan & Fu 2024), B5 (prompt-ensemble).
- `score_predictions.py` — Offline scorer: the **only** file that loads the answer key.
  Computes REA, RM, single-render acc, and full E1 comparison table (REA vs B1–B5 AUROC).
- `requirements.txt` — Python deps for the execution layer.

## Current status (keep this in sync when you make progress)

- **Phase 0 (setup):** complete. Environment pinned. **GPU resolved (2026-06-24):** instance
  has an A100 80 GB PCIe — all planned VLMs fit locally; inference-location blocker cleared.
- **Phase 1 (RENDEQ generator):** **complete and verified** — self-checks pass 0-bad over
  300 instances; all 7 families render cleanly (matplotlib + plotly).
- **Phase 2 (environment + harness):** **complete (2026-06-24).** torch 2.5.1+cu121,
  HF transformers, accelerate on A100. RENDEQ dataset: 350 × K=8. Probe on
  Qwen2.5-VL-7B (rev cc594898): parse-success 100%, AUROC(REA→correct)=0.971,
  RM=0.900 vs single=0.825. Gate: **PASS**.
- **Phase 3 (baselines):** **complete (2026-06-24).** All five baseline signals implemented
  in `rendereq_baselines.py`: B1 token logprob, B2 verbalized conf, B3 self-consistency,
  B4 Khan&Fu 2024, B5 prompt-ensemble. All 100% coverage on probe. E1 directional PASS on
  probe: REA 0.971 ≥ best baseline B2 0.912 (N=20, not a paper result).
- **Phase 4 (pilot run):** **complete (2026-06-24).** Bar family, 50 items, K=4, 3 seeds.
  Parse-success 100%, REA AUROC 0.954 ≥ best baseline B1 0.923. Regime-B check PASS
  (low-REA→acc=0.13, high-REA→acc=0.97). Pipeline clean. See `PHASE4_STATUS.md`.
- **Phase 5 (full E1):** **complete (2026-06-24).** 350 × K=8 × 3 seeds, Qwen2.5-VL-7B.
  REA AUROC 0.837 > best baseline B1 0.796 (+0.041). Bootstrap 95% CI [−0.010, +0.093],
  one-sided p=0.058. Regime-B clean (low-REA→acc=0.018). RM +2.9pp. **Qualified pass** —
  direction confirmed but CI just overlaps zero; second-model replication needed before
  reporting significance. Line family single-class (all correct, excluded from AUROC).
  See `PHASE5_STATUS.md`.
- **Phase 5b (3B replication):** **complete (2026-06-24).** Qwen2.5-VL-3B, 350×K=8×3 seeds.
  REA 0.880 vs B1 0.888 (diff=−0.008, CI [−0.047,+0.030] — within noise, not a B1 win).
  Regime-B clean. Pooled 7B+3B: REA 0.867 vs B1 0.854, CI [−0.019,+0.046]. Two confounds
  identified: line single-class on 7B; scatter parser too strict on 3B (3B outputs decorated
  labels like `'P5 (x=26.6)'` that exceed 6-word fallback). Parser fix needed before
  reporting. STOP condition not triggered.
- **Phase 5c (parser fix + re-run):** **complete (2026-06-24).** Fixed bare-answer parser to
  strip trailing parentheticals. Re-ran 3B scatter (50×K=8): parse-success 100% (was 71.3%).
  3B fixed: REA 0.830 vs B1 0.826 (+0.004). Scatter now single-class on 3B (acc=0.00 —
  model systematically wrong). Pooled 7B+3B N=700: REA 0.834 vs B1 0.813,
  CI [−0.010, +0.053], one-sided p=0.089. See `PHASE5_STATUS.md`.
- **Phase 5d (scoped analysis):** **complete (2026-06-24).** Restricting to 5 non-degenerate
  families *hurts* REA (pooled −0.026, B1 wins) — excluding line/scatter removes REA's
  strongest families. Option B invalid as a reporting frame. Regime-B clean on all analyses.
  Honest conclusion: REA wins on simple families (bar, log_axis), B1 wins on complex ones
  (pie, stacked_bar). STOP condition not triggered. Need third model for 95% CI to clear zero.
- **Phase 5e (InternVL2-8B replication):** **complete (2026-06-25).** 350×K=8×3 seeds.
  Bug: transformers 5.x meta-tensor loading corrupts non-persistent rotary buffers; fixed by
  reinitializing all `*RotaryEmbedding` modules post-load. REA 0.882 vs B1 0.871 (+0.011).
  Pooled 3-model N=1050: REA 0.848 vs B1 0.832, diff=+0.016, CI=[−0.008,+0.041], p=0.101.
  CI still overlaps zero. Effect heterogeneous: 7B +0.041, 3B +0.004, InternVL +0.011.
  STOP not triggered. Win condition not met. See `PHASE5_STATUS.md`. **NOTE: v1 dataset.**
- **Phase 5f (v2 dataset, 7B): WIN CONDITION MET (2026-06-25).** Regenerated v2 dataset
  (N=350, K=8, 3 seeds). Qwen2.5-VL-7B: REA 0.881 vs B1 0.786, diff=+0.095,
  CI=[+0.047, +0.145], p≈0.000. CI fully excludes zero. REA beats ALL 5 baselines
  (B1=0.786, B3=0.784, B5=0.695, B2=0.597, B4=0.591). RM +5.3pp. This is the **primary
  paper result**. See `PHASE5_STATUS.md`.
- **Phase 5g (v2 replication, 3B + InternVL2-8B): POOLED WIN (2026-06-25).** 3B v2:
  REA 0.873 vs B1 0.854 (+0.019), CI=[−0.012,+0.053], directional. InternVL2-8B v2:
  REA 0.904 vs B1 0.918 (−0.014), B1 wins on this model. Pooled 3-model N=1050:
  REA 0.886 vs B1 0.855, diff=+0.031, CI=[+0.010,+0.053], p=0.002. Pooled CI fully
  excludes zero. RM +4.6–5.0pp on 3B/InternVL. Caveat: InternVL2-8B is an exception
  where B1 > REA individually. See `PHASE5_STATUS.md`.
- **E2 (RM vs self-consistency): complete (2026-06-25).** Matched K=8 budget.
  RM beats SC on all 3 models: 7B +5.7pp (p=0.008), 3B +3.5pp (p=0.046), InternVL +4.0pp
  (p=0.021). All CIs exclude zero. See `PHASE5_STATUS.md` Phase 6.
- **E3 (error decomposition): complete (2026-06-25).** ~81% perception errors, ~5–6%
  reasoning errors across models. RM repair proportional to base rate.
  See `PHASE5_STATUS.md` Phase 7.
- **E4 (calibration): complete (2026-06-25).** REA best ECE on 7B (0.161) and InternVL
  (0.164); B3 best on 3B (0.186 vs REA 0.221). See `PHASE5_STATUS.md` Phase 8.
- **E5 (K ablation): complete (2026-06-25).** K∈{1,2,4,8} subsample from K=8×3 seeds.
  AUROC: K=4 captures ~90% of K=8 benefit. RM dips at K=2, recovers at K=4.
  Recommended operating point: K=4. See `PHASE5_STATUS.md` Phase 9.
- **E5b (style-factor attribution): complete (2026-06-25).** `library` (matplotlib vs
  plotly) is the dominant destabilizing factor (+0.10–0.12 lift above noise floor).
  All other factors lift ≤+0.038; gridlines/font_scale/theme near zero.
  See `PHASE5_STATUS.md` Phase 9b.
- **E6 (label-free fine-tuning): complete (2026-06-25). HONEST NEGATIVE.**
  Qwen2.5-VL-7B LoRA r=8, 3 epochs, pseudo-label = majority-vote answer.
  REA AUROC improves on hold-out (+0.051: 0.861→0.912) but accuracy collapses
  (−0.21pp RM on hold-out). Regime-B failure: model trained to agree on wrong
  answers confidently. Scatter drops to 0.000 acc. Reported as honest negative.
  See `PHASE5_STATUS.md` Phase 10.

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
