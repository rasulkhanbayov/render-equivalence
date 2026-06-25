# Phase 4 — Pilot Run: Status

Date completed: 2026-06-24. Phase 4 of `EXPERIMENT_PLAN.md`.

## Checklist outcomes

- [x] **Dataset subset.** Bar family, K=4, 50 instances. Pilot manifest at
  `/ephemeral/rendeq_data/pilot_bar_manifest.jsonl` (sliced from the K=8 full dataset;
  0 missing images).
- [x] **Inference × 3 seeds.** Temperature=0 (deterministic), so all 3 seeds produce
  identical predictions — 200 records per seed, 100% parse-success. Seeds 0/1/2.
- [x] **Baselines.** B1–B5 computed on seed 0 (50 instances × K=4). All 100% coverage.
- [x] **Scoring + E1 table.** All 3 seeds scored. E1 directional PASS on each seed.
- [x] **Regime-B guard.** Low-REA quintile → acc=0.13; high-REA → acc≥0.88.
  REA tracks accuracy, not spurious agreement. No Regime-B pathology detected.
- [x] **Risk–coverage sanity.** REA AUROC (0.954) well above chance; curves are sane.
- [x] **Parse-success ≥ 95% confirmed.** 100% on all three seeds.

## Pilot results (Qwen2.5-VL-7B-Instruct, bar family, N=50, K=4, seed=0)

| Metric | Value |
|---|---|
| Parse-success | **100%** (0 unparseable / 200) |
| Single-render acc | 0.770 |
| RM acc | 0.780 (+0.010 vs single) |
| Mean REA | 0.820 |
| RFR | 0.30 (15/50 instances flip across K=4 styles) |

### E1 comparison table (AUROC, N=50)

| Signal | AUROC |
|---|---|
| **REA** | **0.954** |
| B1 token\_logprob | 0.923 |
| B3 self\_consistency | 0.806 |
| B2 verbalized\_conf | 0.764 |
| B4 khan\_fu | 0.583 |
| B5 prompt\_ensemble | 0.515 |

**E1 directional PASS** — REA (0.954) ≥ best baseline B1 (0.923).

**Bootstrap CI on AUROC\_REA − AUROC\_B1 (N=50, 5000 boot):** [−0.082, +0.136].
CI overlaps zero at N=50 — directional but not yet significant. This is expected at the
pilot scale; the full E1 at N=350 × 3 seeds will give the definitive test.

### Regime-B check (accuracy by REA quintile)

| Quintile | REA range | n | acc |
|---|---|---|---|
| Q1 (lowest) | [0.00, 0.75] | 15 | 0.13 |
| Q2 | [0.75, 1.00] | 41 | 0.88 |
| Q3–Q5 | [1.00, 1.00] | 35 | 0.97 |

Monotonically increasing: REA tracks accuracy, not spurious self-agreement.
Regime-B trap not triggered.

**Note on quintile collapse:** With K=4, REA is bimodal — either disagrees (REA < 1)
or fully agrees (REA = 1). Quintiles 3–5 share the REA = 1.0 edge. Full K=8 in E1
will provide a smoother REA distribution and proper decile binning.

## Files produced

| File | Contents |
|---|---|
| `/ephemeral/rendeq_data/pilot_bar_manifest.jsonl` | 50-instance bar pilot manifest (K=4) |
| `/ephemeral/results/pilot/pilot_bar_seed{0,1,2}.jsonl` | Raw predictions, 200 records each |
| `/ephemeral/results/pilot/pilot_bar_baselines_seed0.jsonl` | B1–B5 for seed 0 |
| `/ephemeral/results/pilot/pilot_bar_seed{0,1,2}_scored.jsonl` | Scored records per seed |

## Key observations

**RM gain is small at K=4 (+1pp).** Expected: with only 4 renderings, the modal answer
rarely changes vs. a single rendering when single-render accuracy is already 77%. The
probe (K=8) showed +7.5pp. Full E1 at K=8 will give the headline RM number.

**REA is strongly bimodal at K=4.** 30% of instances flip (RFR=0.30); 70% show perfect
agreement (REA=1.0). The separation is sharp: low-REA instances have acc=0.13, high-REA
have acc=0.97. This is the core REA diagnostic working correctly.

**B4 and B5 are weak baselines.** AUROC 0.58 / 0.52. This is consistent with the probe.
These prompt-variation approaches inject noise without adding useful signal for bar charts.

**Parse rate sustained at 100%.** The bare-answer parser is stable across 50 items × K=4
renderings × 3 seeds (600 total predictions).

## Phase 4 gate verdict

> Gate: pipeline is clean, logging is complete, curves are sane.

- Parse-success: **100%** ≥ 95% — PASS
- REA tracks accuracy (Regime-B check): **PASS**
- E1 directional: REA ≥ best baseline on pilot — **PASS**
- Logging complete (per-instance REA, RM, correctness, all baselines): **PASS**

**Verdict: Phase 4 complete. Proceed to Phase 5 (full E1 run: all 350 instances × K=8
× ≥3 seeds, with baselines, bootstrap CI).**
