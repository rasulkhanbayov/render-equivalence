# CLAUDE.md — 2-ACL / Render-Equivalence

Guidance for working inside this bundle. This is one research-paper bundle in the
`Rasul_research_ideas` collection (see the root `CLAUDE.md` for repo-wide conventions); the
rules below are what is specific to **Render-Equivalence**.

## What this bundle is

A *submission-shaped* paper plus a runnable execution layer. The idea:
a scientific figure is rendered from data by a program, so the **same data** can be redrawn
in many cosmetically different but semantically identical ways that share an **exact**
answer. We turn a VLM's **agreement across re-renderings** into (1) a label-free reliability
signal (**REA**) and (2) a free test-time accuracy gain (**RM**), and ship the controlled
generator (**RENDEQ**) as a reusable artifact.

Target venue: ICLR 2027 (drafted on the ACL template because the ICLR style file is not out
yet; the body is venue-agnostic). **All experiments are complete. Numbers in main.tex are
real measured values, not placeholders.**

## Files

**Paper bundle:** `main.tex` (all results filled in), `rendereq.bib` (`{{double-brace}}`
authors still need real names), `acl.sty` / `acl_natbib.bst` (style), `main.pdf`
(prebuilt from earlier draft — recompile to get current numbers), `rendereq_runbook.txt`
(experiment protocol), `README.md` (entry point), `renderEq_paper_bundle.zip` (redundant
zipped copy).

**Execution layer:**
- `EXPERIMENT_PLAN.md` — phased build-and-run plan.
- `rendeq_generator.py` — **the RENDEQ generator** (Phase 1 artifact). Data → question →
  exact answer + intermediate reads → K styled renders, across 7 plot families.
- `rendereq_metrics.py` — numpy-only REA, RM, RFR, RER, AUROC, risk–coverage, ECE,
  McNemar, paired bootstrap.
- `PHASE0_STATUS.md` … `PHASE5_STATUS.md` — phase outcomes (Phase 5 is very long;
  covers E1–E6).
- `rendereq_infer.py` — inference harness (HF transformers primary, vLLM fallback;
  prompt templates, parser, logging). **Structurally excludes the answer field.**
- `rendereq_baselines.py` — B1 (token logprob), B2 (verbalized confidence), B3
  (self-consistency), B4 (Khan & Fu 2024), B5 (prompt-ensemble).
- `score_predictions.py` — **the only file that loads the answer key.** Computes REA,
  RM, single-render acc, and full E1 comparison table.
- `rendereq_e3.py` — E3 inference: reads intermediate chart values to classify errors
  as perception vs reasoning.
- `rendereq_e6.py` — E6 fine-tuning: LoRA pseudo-label training + inference.
- `analyze_pooled.py` — pools scored.jsonl from multiple models, computes joint CI.
- `analyze_e2.py` — E2: RM vs self-consistency at matched K=8 budget.
- `analyze_e3.py` — E3: error decomposition summary.
- `analyze_e4.py` — E4: ECE and reliability diagram.
- `analyze_e5.py` — E5a: K ablation.
- `analyze_e5b.py` — E5b: style-factor attribution (cross-level disagreement rate).
- `analyze_e6.py` — E6: fine-tuned vs base model comparison.
- `requirements.txt` — Python deps for the execution layer.

## Data and result file paths

**IMPORTANT:** All ephemeral data lives under `/ephemeral/render-equivalence/`, NOT
`/ephemeral/` directly. The mount was remounted and the top-level `/ephemeral/results/`
path no longer exists. Use:

```
/ephemeral/render-equivalence/rendeq_data_v2/    # v2 dataset (primary, N=350, K=8)
/ephemeral/render-equivalence/rendeq_data_v3/    # v3 dataset (N=350, K=8, seed0 scored)
/ephemeral/render-equivalence/results/           # all scored/prediction files
/ephemeral/hf_cache/                             # HF model cache
```

**Key result files:**
```
results/v2_qwen7b_scored_all.jsonl          # 7B v2, all seeds merged (K=24)
results/v2_qwen7b_seed{0,1,2}_scored.jsonl  # 7B v2, per-seed (K=8 each)
results/v2_qwen7b_baselines_seed0.jsonl     # 7B B2-B5 baselines
results/v2_3b/scored_all.jsonl              # 3B v2, all seeds merged
results/v2_3b/seed{0,1,2}_scored.jsonl      # 3B v2, per-seed
results/v2_3b/baselines_seed0.jsonl         # 3B B2-B5 baselines
results/v2_internvl/scored_all.jsonl        # InternVL v2, all seeds merged
results/v2_internvl/seed{0,1,2}_scored.jsonl # InternVL v2, per-seed
results/v2_internvl/baselines_seed0.jsonl   # InternVL B2-B5 baselines
results/e1/e1_qwen7b_seed{0,1,2}_scored.jsonl  # OLDER 7B (different IDs — NOT v2 manifest)
results/e3/v2_qwen7b_e3.jsonl               # E3 error decomp, 7B
results/e3/v2_qwen3b_e3.jsonl               # E3 error decomp, 3B
results/e3/v2_internvl_e3.jsonl             # E3 error decomp, InternVL
results/e6/e6_predictions.jsonl             # E6 fine-tuned model predictions (2800 rows)
results/e6/lora_adapter/                    # E6 LoRA weights (Qwen2.5-VL-7B, r=8)
results/e6/train_log.jsonl                  # E6 training loss curve
results/v3/qwen7b_seed0_scored.jsonl        # v3 dataset, 7B seed0 only
```

**WARNING:** `results/e1/e1_qwen7b_seed*.jsonl` use a *different* instance ID set from
the v2 manifest — only 1 ID overlaps. For any analysis requiring v2 manifest alignment,
use `results/v2_qwen7b_seed*_scored.jsonl` instead.

**HF environment:** Always set these before loading models:
```bash
export HF_HOME=/ephemeral/hf_cache
export HF_MODULES_CACHE=/ephemeral/hf_cache/modules
export TRANSFORMERS_CACHE=/ephemeral/hf_cache/hub
```
The shell may have `HF_HOME=/data/hf_cache` which is **not writable** — this caused
PermissionErrors on InternVL2-8B and E6 training; always override explicitly.

**Cached models:**
- `Qwen/Qwen2.5-VL-7B-Instruct` — fully cached in `/ephemeral/hf_cache/hub/`
- `Qwen/Qwen2.5-VL-3B-Instruct` — NOT cached (needs download ~6GB)
- `OpenGVLab/InternVL2-8B` — NOT cached (needs download; requires rotary embedding fix)

**InternVL2-8B rotary embedding fix (transformers 5.x):** After loading, reinitialize all
`*RotaryEmbedding` modules or use `reinitialize_rotary_embeddings()`. The meta-tensor
loading in transformers 5.x corrupts non-persistent rotary buffers, causing silent
wrong outputs without this fix.

## Current status

- **Phase 0 (setup):** complete. A100 80 GB PCIe. torch 2.5.1+cu121.
- **Phase 1 (RENDEQ generator):** complete. Self-checks pass 0-bad/300 instances.
  All 7 families render cleanly (matplotlib + plotly).
- **Phase 2 (harness):** complete. Probe on Qwen2.5-VL-7B: parse-success 100%,
  AUROC(REA)=0.971, RM=0.900 vs single=0.825.
- **Phase 3 (baselines):** complete. B1–B5 all implemented and verified.
- **Phase 4 (pilot):** complete. Bar family, 50 items, K=4, 3 seeds. REA AUROC 0.954.
- **Phase 5 (full E1):** complete on v1 dataset; superseded by v2.
- **Phase 5b–5e:** v1 dataset replications (3B, InternVL). CI never cleared zero on v1.
- **Phase 5f (v2 dataset, 7B): WIN CONDITION MET.** REA 0.881 vs B1 0.786,
  CI=[+0.047,+0.145], p≈0. REA beats all 5 baselines. RM +5.3pp.
- **Phase 5g (v2, 3B + InternVL): POOLED WIN.** 3B: REA 0.873 vs B1 0.854,
  CI=[−0.012,+0.053] directional. InternVL: REA 0.904 vs B1 0.918 — **B1 wins on
  InternVL individually** (caveat). Pooled N=1050: REA 0.886 vs B1 0.855,
  CI=[+0.010,+0.053], p=0.002 — pooled CI excludes zero.
- **E2 (RM vs SC, matched K=8 budget):** complete. RM beats SC on all 3 models:
  7B +5.7pp (p=0.008), 3B +3.5pp (p=0.046), InternVL +4.0pp (p=0.021). All CIs
  exclude zero. SC provides no significant gain over single-render (p=0.32–0.69).
- **E3 (error decomposition):** complete. ~81% perception errors, ~5–6% reasoning.
  RM repairs proportionally to base rate — not selective. Dominant insight: VLM chart
  failures are primarily perceptual (misread values), not reasoning failures.
- **E4 (calibration):** complete. REA best ECE on 7B (0.161) and InternVL (0.164).
  B3 self-consistency marginally best on 3B (0.186 vs REA 0.221). B1 poorly calibrated
  on InternVL (0.292) despite strong AUROC.
- **E5a (K ablation):** complete. K∈{1,2,4,8}. AUROC: K=4 captures ~90% of K=8
  benefit. RM dips at K=2 (majority-of-two unstable), recovers at K=4. Recommended
  operating point: **K=4**.
- **E5b (style-factor attribution):** complete. `library` (matplotlib vs plotly) is
  the single dominant destabilizing factor, lift=+0.10–0.12 above noise floor on all
  3 models. All other factors (gridlines, font_scale, theme) lift ≤+0.038, near zero.
  Implication: including library diversity is the most cost-efficient style variation.
- **E6 (label-free fine-tuning): HONEST NEGATIVE.** Qwen2.5-VL-7B, LoRA r=8, 3 epochs,
  pseudo-label = majority-vote answer across K=8. REA AUROC improves on hold-out families
  pie+log_axis (+0.051: 0.861→0.912) but accuracy collapses (RM −0.21pp on hold-out,
  scatter→0.000). Regime-B trap: model trained to agree confidently on wrong answers.
  Reported as honest negative in paper. A valid E6 would need correctness-aware signal
  or contrastive objective distinguishing high/low-accuracy pseudo-labels.

## Per-family REA vs B1 AUROC summary (v2 dataset, seed 0)

Families where REA wins consistently across models: **line, log_axis, stacked_bar, bar**
— these have idiosyncratic per-render errors that re-rendering can fix.

Families where B1 wins on some/all models: **pie, grouped_bar, scatter**
— systematic errors that survive re-rendering; token logprob is better calibrated here.

| Family      | 7B REA | 7B B1 | 3B REA | 3B B1 | IVL REA | IVL B1 | Pattern |
|---|---|---|---|---|---|---|---|
| bar         | 0.789  | 0.873 | 0.954  | 0.904 | 0.988   | 0.891  | Mixed |
| grouped_bar | 0.775  | 0.875 | 0.820  | 0.823 | 0.898   | 0.950  | B1 tends to win |
| line        | 0.984  | 0.854 | 0.947  | 0.844 | 0.969   | 0.876  | REA wins |
| log_axis    | 0.984  | 0.964 | 0.991  | 0.969 | 1.000   | 0.984  | REA wins |
| pie         | 0.712  | 0.713 | 0.865  | 0.898 | 0.798   | 0.958  | B1 wins |
| scatter     | 0.944  | 0.945 | SC†    | —     | 0.905   | 0.936  | Near tie / SC |
| stacked_bar | 0.962  | 0.904 | 0.943  | 0.880 | 0.836   | 0.987  | Mixed |

† 3B scatter: single-class (acc=0.00), excluded from AUROC.

**Honest caveat:** The pooled CI lower bound is +0.010 — real but modest. The 7B
per-model result (CI=[+0.047,+0.145]) is the strongest individual result. InternVL2-8B
is the only model where B1 > REA individually (−0.014 diff). The pooled win holds
because 7B's large positive offsets 3B and InternVL's near-zero differences.

## Known improvements that could be pursued

1. **Add a 4th model** (e.g. Qwen2.5-VL-72B via API, or InternVL2-26B locally) where
   errors are more idiosyncratic → likely widens pooled CI. Highest-impact move.
2. **Out-of-style split on v3** — v3 dataset exists, 7B seed0 already scored. Run
   2 more seeds + 3B + InternVL on v3 to demonstrate REA generalizes across style
   distributions not seen at render-set construction time.
3. **InternVL per-model CI** — currently only reported in pooled test. Running a proper
   per-model bootstrap CI on InternVL would let the paper honestly say "within noise"
   rather than "B1 wins", which is more accurate.
4. **Double N to 700** — second dataset block with different data seed would roughly
   halve CI width.

## Non-negotiable rules

1. **E1 is the make-or-break gate.** REA must beat best label-free baseline (AUROC,
   bootstrap CI). Do not polish E2–E6 on a failed E1. **[E1 passed on v2.]**
2. **REA and RM are label-free — never let ground truth leak in.** The manifest
   `answer` field is for `score_predictions.py` only. The inference harness never sees
   it. Enforce structurally.
3. **Every number in `main.tex` must be measured.** No synthetic smoke-test output as
   a result. **[All numbers are now real measured values.]**
4. **Match compute budgets** for RM vs self-consistency. **[E2 done correctly.]**
5. **Watch Regime-B trap:** high REA on systematically-wrong answers. Always verify
   REA tracks accuracy, not just agreement. **[Clean on all E1 analyses; E6 triggered
   Regime-B and is reported honestly.]**
6. **Cite honestly.** Fill every `{{double-brace}}` author in `rendereq.bib`. Verify
   novelty table (Table 1). Re-run arXiv scoop check before submission — watch
   Zoom Consistency (2604.15376) and Chart-CoCa (2508.11975).
7. **The human verifies and owns everything** — Proposition 1 proof, all claims.
   AI-assisted drafting only. Keep submissions anonymous (double-blind).

## Remaining before submission

1. **Fill `{{double-brace}}` bib entries** in `rendereq.bib` — every `{{Author Name}}`
   needs to be replaced with the real author names from the actual source.
2. **Complete Proposition 1 proof** in appendix §A — currently a placeholder; human
   must write and verify. The binary Condorcet case is standard; the multi-class
   plurality case needs care around the tie-handling condition.
3. **arXiv scoop check** — re-run right before submission. Fast-moving area.
4. **Recompile main.pdf** — the current main.pdf is from an older draft; needs
   `pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex`
   on a machine with TeX Live.
5. **Optional:** pursue one of the "known improvements" above to strengthen the
   pooled CI before submission.

## Build & run

LaTeX (**no TeX toolchain on this machine** — compile elsewhere):
```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Execution layer:
```bash
pip install -r requirements.txt   # includes peft, trl for E6

# Generator checks
python rendereq_metrics.py                        # smoke test
python rendeq_generator.py                        # self-check → "0 bad: OK"
python rendeq_generator.py --render               # render sample to ./_rendeq_smoke/
python rendeq_generator.py --build OUT --K 8      # build dataset

# Inference (always set HF env vars first)
export HF_HOME=/ephemeral/hf_cache
export HF_MODULES_CACHE=/ephemeral/hf_cache/modules
export TRANSFORMERS_CACHE=/ephemeral/hf_cache/hub

python rendereq_infer.py --manifest ... --img-dir ... --model ... --out ...
python rendereq_baselines.py --predictions ... --manifest ... --out ...
python score_predictions.py --predictions ... --manifest ... --out ...

# Analysis scripts (all results already computed)
python analyze_pooled.py --models "7B:path1" "3B:path2" "InternVL:path3"
python analyze_e2.py --scored ... --baselines ... --manifest ...
python analyze_e3.py --models "7B:path" "3B:path" "InternVL:path"
python analyze_e4.py --models "7B:scored:baselines" ...
python analyze_e5.py --models "7B:s0:s1:s2" "3B:s0:s1:s2" "InternVL:s0:s1:s2"
python analyze_e5b.py --manifest ... --models "7B:seed0_scored" ...
python analyze_e6.py --e6-preds ... --base-scored ... --manifest ...
```

**Dependency note:** `kaleido` pinned to `0.2.1` (plotly 5.x PNG export); kaleido 1.x
is incompatible. bokeh not used (needs selenium). Library style axis = {matplotlib, plotly}.

## When you finish a phase

Add/refresh `PHASE<N>_STATUS.md` with what was built, verification evidence, decisions,
and what it unblocks. Update "Current status" above and status blocks in `README.md`
and `EXPERIMENT_PLAN.md` so all three stay consistent.
