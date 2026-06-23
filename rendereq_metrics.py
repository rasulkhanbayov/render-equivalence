#!/usr/bin/env python3
"""
rendereq_metrics.py
===================
Reference implementation of the quantities in the Render-Equivalence paper:

  - REA  (Render-Equivalence Agreement): a LABEL-FREE reliability score
           computed only from a model's answers across re-renderings.
  - RM   (Render Marginalization): a LABEL-FREE aggregation rule (mode / median).
  - Evaluation utilities used ONLY for offline analysis (need ground truth):
       AUROC of a confidence score vs. correctness,
       risk-coverage curve + its AUC,
       expected calibration error (ECE),
       bootstrap confidence intervals,
       paired significance tests (McNemar for categorical, paired bootstrap).

Design notes
------------
* numpy-only (no sklearn/scipy required) so it runs anywhere.
* Nothing here asserts a result. Every function COMPUTES from inputs you pass.
* The __main__ block is a SMOKE TEST on SYNTHETIC data that demonstrates the
  *expected qualitative behavior* (e.g., REA correlates with correctness when
  errors are idiosyncratic, and RM >= single-render accuracy in that regime).
  It is a sanity check on the code, NOT an experimental result for the paper.

Author note: AI-assisted draft. Verify the math and the statistics independently
before using these numbers in a submission.
"""

from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------
# REA: label-free reliability score (no ground truth used)
# ----------------------------------------------------------------------
def rea_categorical(answers):
    """answers: 1D array-like of K categorical answers (hashable).
    Returns REA in (0, 1]: fraction agreeing with the modal answer."""
    answers = list(answers)
    if len(answers) == 0:
        raise ValueError("empty answer set")
    vals, counts = np.unique(np.array(answers, dtype=object), return_counts=True)
    return float(counts.max()) / len(answers)


def rea_numeric(answers, tau=0.05, eps=1e-9):
    """answers: 1D array of K numeric answers.
    Returns REA in (0, 1]: fraction within relative tolerance tau of the median."""
    a = np.asarray(answers, dtype=float)
    if a.size == 0:
        raise ValueError("empty answer set")
    med = np.median(a)
    rel = np.abs(a - med) / (np.abs(med) + eps)
    return float(np.mean(rel <= tau))


# ----------------------------------------------------------------------
# RM: label-free aggregation (no ground truth used)
# ----------------------------------------------------------------------
def rm_categorical(answers):
    """Modal vote over re-renderings. Ties broken by first-seen order."""
    answers = list(answers)
    vals, counts = np.unique(np.array(answers, dtype=object), return_counts=True)
    return vals[int(np.argmax(counts))]


def rm_numeric(answers):
    """Median over re-renderings."""
    return float(np.median(np.asarray(answers, dtype=float)))


# ----------------------------------------------------------------------
# RENDEQ benchmark diagnostics
# ----------------------------------------------------------------------
def render_flip_rate(answer_sets, numeric=False, tau=0.05, eps=1e-9):
    """RFR: fraction of render-equivalence sets whose answer is NOT constant
    across renderings. Label-free (no ground truth). `answer_sets` is a list of
    per-instance answer lists. For numeric answers, "constant" means all within
    relative tolerance tau of the set median."""
    flips = 0
    for ans in answer_sets:
        if numeric:
            a = np.asarray(ans, dtype=float)
            med = np.median(a)
            stable = np.all(np.abs(a - med) / (np.abs(med) + eps) <= tau)
            flips += 0 if stable else 1
        else:
            flips += 0 if len(set(map(str, ans))) == 1 else 1
    return flips / max(len(answer_sets), 1)


def render_equivalence_robustness(answer_sets, truths, numeric=False, tau=0.05, eps=1e-9):
    """RER: style-averaged accuracy = mean over instances and renderings of
    per-rendering correctness. Needs ground truth (evaluation only)."""
    accs = []
    for ans, t in zip(answer_sets, truths):
        if numeric:
            a = np.asarray(ans, dtype=float)
            correct = np.abs(a - t) / (np.abs(t) + eps) <= tau
        else:
            correct = np.array([str(x) == str(t) for x in ans])
        accs.append(correct.mean())
    return float(np.mean(accs)) if accs else 0.0


# ----------------------------------------------------------------------
# Offline evaluation utilities (THESE need ground truth / correctness labels)
# ----------------------------------------------------------------------
def auroc(scores, correct):
    """Area under ROC for using `scores` (higher = more confident) to predict
    `correct` (1=correct, 0=wrong). Implemented via the rank (Mann-Whitney) form;
    handles ties by average ranks. Returns 0.5 if only one class present."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=int)
    pos = scores[correct == 1]
    neg = scores[correct == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    avg = sums / counts
    ranks = avg[inv]
    sum_ranks_pos = ranks[correct == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def risk_coverage(scores, correct):
    """Sort by descending confidence; return (coverage, risk) arrays where
    coverage[k] = fraction answered among the top-k most confident, and
    risk[k] = error rate among those answered. Also returns the area under
    the risk-coverage curve (lower is better)."""
    scores = np.asarray(scores, dtype=float)
    err = 1 - np.asarray(correct, dtype=int)
    order = np.argsort(-scores)
    err_sorted = err[order]
    n = len(scores)
    cum_err = np.cumsum(err_sorted)
    k = np.arange(1, n + 1)
    coverage = k / n
    risk = cum_err / k
    rc_auc = float(np.sum((risk[1:] + risk[:-1]) / 2.0 * np.diff(coverage)))
    return coverage, risk, rc_auc


def ece(confidences, correct, n_bins=10):
    """Expected Calibration Error. `confidences` should be in [0,1]."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=int)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if m.sum() == 0:
            continue
        acc = correct[m].mean()
        conf = confidences[m].mean()
        e += (m.sum() / n) * abs(acc - conf)
    return float(e)


def bootstrap_ci(values, stat=np.mean, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for a statistic of a 1D sample."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    boot = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(values)), float(lo), float(hi)


def mcnemar(correct_a, correct_b):
    """McNemar test for paired binary correctness of two systems on the same items.
    Returns (b01, b10, chi2_cc) where b01 = A wrong & B right, b10 = A right & B wrong,
    and chi2_cc is the continuity-corrected statistic (df=1). Compare to a chi-square
    table; for a quick read, chi2_cc > 3.84 ~ p<0.05."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    b01 = int(np.sum((a == 0) & (b == 1)))
    b10 = int(np.sum((a == 1) & (b == 0)))
    denom = b01 + b10
    chi2 = ((abs(b01 - b10) - 1) ** 2) / denom if denom > 0 else 0.0
    return b01, b10, float(chi2)


def paired_bootstrap_diff(metric_a, metric_b, n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap CI for mean(metric_a) - mean(metric_b) over the same items
    (e.g., per-item squared error of RM vs single-render). Negative favors A."""
    a = np.asarray(metric_a, dtype=float)
    b = np.asarray(metric_b, dtype=float)
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(a[idx].mean() - b[idx].mean())
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean() - b.mean()), float(lo), float(hi)


# ----------------------------------------------------------------------
# Synthetic smoke test: demonstrates EXPECTED behavior of the code.
# This is a code sanity check, NOT a paper result.
# ----------------------------------------------------------------------
def _simulate_idiosyncratic(n_items=2000, K=8, n_classes=4, seed=1):
    """Idiosyncratic-error regime (where render-equivalence is designed to help).
    Each item i has a latent per-rendering error rate d_i ~ U(0, 0.7); errors are
    INDEPENDENT across renderings and go to a random other class. Harder items
    (high d_i) therefore have both lower agreement and lower correctness, so REA
    should predict correctness (AUROC > 0.5) and RM (modal vote) should beat a
    single rendering."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, n_classes, n_items)
    d = rng.uniform(0.0, 0.7, n_items)
    answers = np.empty((n_items, K), dtype=int)
    for i in range(n_items):
        ans = np.full(K, truth[i])
        flip = rng.random(K) < d[i]
        for k in range(K):
            if flip[k]:
                ans[k] = (truth[i] + rng.integers(1, n_classes)) % n_classes
        answers[i] = ans
    return answers, truth


def _simulate_systematic(n_items=500, K=8, n_classes=4, seed=2):
    """Systematic-error regime (the documented FAILURE mode). The model has a
    style-INVARIANT wrong bias: it returns the same wrong class on most
    renderings. Here agreement (REA) is HIGH but the answer is WRONG, and RM
    cannot fix it. This is the caveat from the paper's Analysis section."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, n_classes, n_items)
    answers = np.empty((n_items, K), dtype=int)
    for i in range(n_items):
        wrong = (truth[i] + 1) % n_classes
        answers[i] = np.where(rng.random(K) < 0.85, wrong, truth[i])
    return answers, truth


def _smoke_test():
    print("=" * 64)
    print("SMOKE TEST (synthetic; code sanity check, NOT a paper result)")
    print("=" * 64)

    # ---- Regime A: idiosyncratic errors (where REA is designed to help) ----
    answers, truth = _simulate_idiosyncratic()
    n = len(truth)
    single = answers[:, 0]
    single_correct = (single == truth).astype(int)
    rm_pred = np.array([rm_categorical(answers[i]) for i in range(n)])
    rm_correct = (rm_pred == truth).astype(int)
    rea = np.array([rea_categorical(answers[i]) for i in range(n)])

    acc_single, acc_rm = single_correct.mean(), rm_correct.mean()
    answer_sets = [answers[i].tolist() for i in range(n)]
    rfr = render_flip_rate(answer_sets)
    rer = render_equivalence_robustness(answer_sets, truth.tolist())
    print("[Regime A: idiosyncratic errors]")
    print(f"  single-render accuracy : {acc_single:.3f}")
    print(f"  RER (style-averaged)   : {rer:.3f}")
    print(f"  RFR (instability)      : {rfr:.3f}")
    print(f"  RM (modal-vote) acc    : {acc_rm:.3f}  "
          f"-> EXPECT RM >= single: {'OK' if acc_rm >= acc_single else 'CHECK'}")
    a = auroc(rea, rm_correct)
    print(f"  AUROC(REA -> correct)  : {a:.3f}  -> EXPECT > 0.5: "
          f"{'OK' if a > 0.5 else 'CHECK'}")
    cov, risk, rc_auc = risk_coverage(rea, rm_correct)
    half = len(cov) // 2
    print(f"  risk-coverage AUC      : {rc_auc:.3f} (lower better)")
    print(f"  acc @ 50% coverage     : {1 - risk[half]:.3f}  -> EXPECT >= "
          f"RM acc {acc_rm:.3f}: {'OK' if (1 - risk[half]) >= acc_rm else 'CHECK'}")
    print(f"  ECE(REA as confidence) : {ece(rea, rm_correct, 8):.3f}")
    b01, b10, chi2 = mcnemar(single_correct, rm_correct)
    print(f"  McNemar single vs RM   : b01={b01} b10={b10} chi2_cc={chi2:.2f} "
          f"({'sig@0.05' if chi2 > 3.84 else 'n.s.'})")
    m, lo, hi = bootstrap_ci(rm_correct, n_boot=1000)
    print(f"  RM accuracy 95% CI     : {m:.3f} [{lo:.3f}, {hi:.3f}]")

    # ---- Regime B: systematic errors (documented failure mode / caveat) ----
    sa, st = _simulate_systematic()
    sn = len(st)
    s_rm = np.array([rm_categorical(sa[i]) for i in range(sn)])
    s_correct = (s_rm == st).astype(int)
    s_rea = np.array([rea_categorical(sa[i]) for i in range(sn)])
    print("[Regime B: systematic errors -- KNOWN FAILURE MODE]")
    print(f"  mean REA (agreement)   : {s_rea.mean():.3f}  (HIGH)")
    print(f"  RM accuracy            : {s_correct.mean():.3f}  (LOW)")
    print("  -> High agreement on WRONG answers: REA is misleading here and RM")
    print("     cannot help. Matches the paper's Analysis caveat (Section 5).")
    print("=" * 64)
    print("If Regime-A EXPECT lines read OK, the implementation behaves as")
    print("designed. Regime B intentionally illustrates the limitation.")
    print("Real numbers come from the experiments in the runbook.")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
