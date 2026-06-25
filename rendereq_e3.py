#!/usr/bin/env python3
"""
rendereq_e3.py — E3: perception vs reasoning error decomposition.

For each instance, asks the model to read each intermediate value in `reads`
from rendering 0 (fixed image). Compares model reads to ground truth:
  - All reads correct but final answer wrong → REASONING error
  - Any read wrong → PERCEPTION error (regardless of final answer)
  - All reads correct and final answer correct → CORRECT (no error)
  - value_read: single read = final answer, so error is always perception

Reports split and which class RM repairs.

Usage:
    python3 rendereq_e3.py \
        --manifest  /ephemeral/rendeq_data_v2/manifest.jsonl \
        --img-dir   /ephemeral/rendeq_data_v2/images \
        --scored    /ephemeral/results/v2_qwen7b_e1_scored.jsonl \
        --model     Qwen/Qwen2.5-VL-7B-Instruct \
        --out       /ephemeral/results/e3/v2_qwen7b_e3.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rendereq_infer import build_engine, parse_answer, UNPARSEABLE

TAU = 0.05

READ_PROMPT = (
    "Look at the chart carefully.\n"
    "What is the value for {label}?\n\n"
    "Respond with exactly one line in this format:\n"
    "Answer: <number>\n"
    "Give only the number, no units, no explanation."
)

READ_PROMPT_CATEGORICAL = (
    "Look at the chart carefully.\n"
    "What is the value for {label}?\n\n"
    "Respond with exactly one line in this format:\n"
    "Answer: <value>\n"
    "Give only the value, exactly as it appears in the chart."
)


def read_correct(pred: str, truth: float, answer_type: str = "numeric") -> Optional[bool]:
    """Check if a single read prediction matches ground truth."""
    if pred == UNPARSEABLE or pred is None:
        return None
    try:
        p = float(str(pred).replace(",", ""))
        t = float(truth)
        if abs(t) < 1e-9:
            return abs(p - t) < 1e-6
        return abs(p - t) / abs(t) <= TAU
    except (ValueError, TypeError):
        return None


def final_correct(parsed: str, truth: Any, answer_type: str) -> Optional[bool]:
    """Check final answer correctness."""
    if parsed == UNPARSEABLE or parsed is None:
        return None
    if answer_type == "categorical":
        return str(parsed).strip().lower() == str(truth).strip().lower()
    else:
        try:
            p = float(str(parsed).replace(",", ""))
            t = float(truth)
            if abs(t) < 1e-9:
                return abs(p - t) < 1e-6
            return abs(p - t) / abs(t) <= TAU
        except (ValueError, TypeError):
            return None


def load_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_manifest(path: str) -> Dict[str, Dict]:
    recs = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            recs[r["instance_id"]] = r
    return recs


def load_scored(path: str) -> Dict[str, Dict]:
    """Load scored.jsonl, aggregate across seeds, return per-instance dict."""
    by_inst = defaultdict(list)
    for r in load_jsonl(path):
        by_inst[r["instance_id"]].append(r)
    result = {}
    for iid, recs in by_inst.items():
        saccs = [r["single_acc"] for r in recs if r.get("single_acc") is not None]
        rms   = [r["rm_correct"] for r in recs if r.get("rm_correct") is not None]
        result[iid] = {
            "single_acc": float(np.mean(saccs)) if saccs else None,
            "rm_correct": float(np.mean(rms)) if rms else None,
            "family": recs[0]["family"],
            "answer_type": recs[0].get("answer_type", "categorical"),
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest",  required=True)
    ap.add_argument("--img-dir",   required=True)
    ap.add_argument("--scored",    required=True, help="scored_all.jsonl for this model")
    ap.add_argument("--model",     required=True)
    ap.add_argument("--out",       required=True)
    ap.add_argument("--backend",   default="hf")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    manifest = load_manifest(args.manifest)
    scored   = load_scored(args.scored)

    # Only process instances where single_acc is known
    instance_ids = [iid for iid in scored if iid in manifest]
    print(f"[e3] {len(instance_ids)} instances | model={args.model}")

    os.environ.setdefault("HF_HOME", "/ephemeral/hf_cache")
    os.environ.setdefault("HF_MODULES_CACHE", "/ephemeral/hf_cache/modules")
    engine = build_engine(args.model, backend=args.backend)

    results = []
    t0 = time.perf_counter()

    for idx, iid in enumerate(instance_ids):
        rec   = manifest[iid]
        sc    = scored[iid]
        ans   = rec["answer"]
        qtype = rec["question"]["qtype"]
        reads = ans.get("reads", {})
        truth_value   = ans["value"]
        answer_type   = ans["answer_type"]
        family        = rec["family"]

        # Rendering 0 image
        img0 = os.path.join(args.img_dir, rec["renderings"][0]["image"])

        # Final answer correctness from scored file
        single_correct = sc["single_acc"] is not None and sc["single_acc"] > 0.5
        rm_correct     = sc["rm_correct"]  is not None and sc["rm_correct"]  > 0.5

        # Skip instances with no reads (shouldn't happen, but safe)
        if not reads:
            results.append({
                "instance_id": iid, "family": family, "qtype": qtype,
                "error_class": "no_reads", "single_correct": single_correct,
                "rm_correct": rm_correct, "reads_correct": None,
            })
            continue

        # For value_read: the read IS the answer; any error is perception
        if qtype == "value_read":
            label = list(reads.keys())[0]
            truth_read = float(reads[label])
            prompt = READ_PROMPT.format(label=label)
            try:
                raw, _ = engine.generate_one(prompt, img0, temperature=0.0, max_new_tokens=32)
                pred_read = parse_answer(raw, "numeric")
                read_ok = read_correct(pred_read, truth_read)
            except Exception as e:
                print(f"[e3] WARNING read error on {iid}: {e}", file=sys.stderr)
                read_ok = None

            if read_ok is None:
                error_class = "unparseable_read"
            elif read_ok:
                error_class = "correct" if single_correct else "reasoning"
            else:
                error_class = "perception"

            results.append({
                "instance_id": iid, "family": family, "qtype": qtype,
                "error_class": error_class, "single_correct": single_correct,
                "rm_correct": rm_correct, "reads_correct": read_ok,
                "n_reads": 1, "n_reads_correct": int(read_ok) if read_ok is not None else None,
            })

        else:
            # Multi-read: ask for each value in reads
            n_reads = len(reads)
            reads_ok = []
            for label, truth_read in reads.items():
                prompt = READ_PROMPT.format(label=label)
                try:
                    raw, _ = engine.generate_one(prompt, img0, temperature=0.0, max_new_tokens=32)
                    pred_read = parse_answer(raw, "numeric")
                    ok = read_correct(pred_read, float(truth_read))
                except Exception as e:
                    print(f"[e3] WARNING read error on {iid} label={label}: {e}", file=sys.stderr)
                    ok = None
                reads_ok.append(ok)

            valid_reads = [r for r in reads_ok if r is not None]
            all_correct = len(valid_reads) == n_reads and all(valid_reads)
            any_wrong   = any(r is False for r in reads_ok)

            if not valid_reads:
                error_class = "unparseable_read"
            elif all_correct:
                error_class = "correct" if single_correct else "reasoning"
            elif any_wrong:
                error_class = "perception"
            else:
                error_class = "partial_read"  # some None but no False

            results.append({
                "instance_id": iid, "family": family, "qtype": qtype,
                "error_class": error_class, "single_correct": single_correct,
                "rm_correct": rm_correct,
                "reads_correct": all_correct,
                "n_reads": n_reads,
                "n_reads_correct": sum(1 for r in reads_ok if r is True),
            })

        elapsed = time.perf_counter() - t0
        eta = elapsed / (idx + 1) * (len(instance_ids) - idx - 1)
        if (idx + 1) % 10 == 0:
            print(f"[e3] {idx+1}/{len(instance_ids)} | ETA {eta/60:.1f}min")

    # Write output
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"[e3] {len(results)} records -> {args.out}")

    # Print summary
    _summarize(results)


def _summarize(results: List[Dict]):
    from collections import Counter
    classes = Counter(r["error_class"] for r in results)
    n = len(results)

    print(f"\n=== E3 ERROR DECOMPOSITION (N={n}) ===")
    for cls, cnt in sorted(classes.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / n
        print(f"  {cls:20s}: {cnt:4d}  ({pct:.1f}%)")

    # RM repair analysis
    print(f"\n=== RM REPAIR BY CLASS ===")
    print(f"  {'Class':20s} {'n':>4} {'single_acc':>10} {'rm_acc':>8} {'RM repair':>10}")
    print("  " + "-" * 58)
    for cls in ["correct", "reasoning", "perception", "partial_read", "unparseable_read", "no_reads"]:
        recs = [r for r in results if r["error_class"] == cls]
        if not recs:
            continue
        sc = np.mean([r["single_correct"] for r in recs])
        rm_vals = [r["rm_correct"] for r in recs if r["rm_correct"] is not None]
        rm = np.mean(rm_vals) if rm_vals else float("nan")
        repair = rm - sc
        print(f"  {cls:20s} {len(recs):>4} {sc:>10.3f} {rm:>8.3f} {repair:>+10.3f}")

    # Per-family breakdown
    print(f"\n=== PER-FAMILY ERROR SPLIT ===")
    families = sorted(set(r["family"] for r in results))
    print(f"  {'Family':15s} {'n':>4} {'correct':>8} {'percept':>8} {'reason':>8} {'rm_rep_P':>9} {'rm_rep_R':>9}")
    print("  " + "-" * 70)
    for fam in families:
        recs = [r for r in results if r["family"] == fam]
        nf = len(recs)
        n_cor  = sum(1 for r in recs if r["error_class"] == "correct")
        n_perc = sum(1 for r in recs if r["error_class"] == "perception")
        n_reas = sum(1 for r in recs if r["error_class"] == "reasoning")
        # RM repair for perception errors
        p_recs = [r for r in recs if r["error_class"] == "perception"]
        r_recs = [r for r in recs if r["error_class"] == "reasoning"]
        rm_rep_p = np.mean([r["rm_correct"] for r in p_recs if r["rm_correct"] is not None]) if p_recs else float("nan")
        rm_rep_r = np.mean([r["rm_correct"] for r in r_recs if r["rm_correct"] is not None]) if r_recs else float("nan")
        print(f"  {fam:15s} {nf:>4} {n_cor/nf:>8.2f} {n_perc/nf:>8.2f} {n_reas/nf:>8.2f} {rm_rep_p:>+9.3f} {rm_rep_r:>+9.3f}")


if __name__ == "__main__":
    main()
