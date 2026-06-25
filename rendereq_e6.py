#!/usr/bin/env python3
"""
rendereq_e6.py — E6: label-free render-consistency fine-tuning.

Objective: given K renders of the same data, use the model's own majority-vote answer
as a pseudo-label and fine-tune on all K renders via cross-entropy loss. No ground
truth is used — the pseudo-label comes entirely from the model's pre-fine-tuning
predictions (loaded from scored_all.jsonl).

Training families: bar, grouped_bar, stacked_bar, line, scatter (5 families, 250 items)
Hold-out families: pie, log_axis (2 families, 100 items) — for generalization test

Architecture: Qwen2.5-VL-7B-Instruct with LoRA on q_proj/v_proj of the language model.
Training: 3 epochs, batch=1, grad_accum=8 (effective batch=8), lr=2e-4, bf16.

Usage:
    python3 rendereq_e6.py \
        --manifest   /ephemeral/rendeq_data_v2/manifest.jsonl \
        --img-dir    /ephemeral/rendeq_data_v2/images \
        --scored     /ephemeral/results/v2_qwen7b_seed0_scored.jsonl \
        --model      Qwen/Qwen2.5-VL-7B-Instruct \
        --out-dir    /ephemeral/results/e6 \
        [--epochs 3] [--lr 2e-4] [--lora-r 8] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

HOLD_OUT_FAMILIES = {"pie", "log_axis"}
TRAIN_FAMILIES    = {"bar", "grouped_bar", "stacked_bar", "line", "scatter"}
UNPARSEABLE       = "__UNPARSEABLE__"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_manifest(path: str) -> Dict[str, dict]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["instance_id"]] = r
    return out


def load_pseudo_labels(scored_path: str) -> Dict[str, str]:
    """
    Load majority-vote pseudo-label from scored file.
    Uses parsed_answers -> mode (for categorical) or median-closest (numeric).
    Falls back to rm_pred field if available.
    """
    labels = {}
    with open(scored_path) as f:
        for line in f:
            r = json.loads(line)
            iid = r["instance_id"]
            # Prefer rm_pred (already computed majority vote)
            rm = r.get("rm_pred")
            if rm and rm != UNPARSEABLE:
                labels[iid] = str(rm)
                continue
            # Fall back to mode of parsed_answers
            answers = [a for a in (r.get("parsed_answers") or [])
                       if a and a != UNPARSEABLE]
            if answers:
                labels[iid] = Counter(answers).most_common(1)[0][0]
    return labels


def build_dataset(manifest: Dict, pseudo_labels: Dict, img_dir: str,
                  families: set) -> List[dict]:
    """
    Returns list of {instance_id, family, image_path, question, pseudo_label}
    One entry per rendering per instance (K=8 × N instances).
    """
    records = []
    for iid, inst in manifest.items():
        if inst["family"] not in families:
            continue
        label = pseudo_labels.get(iid)
        if not label:
            continue
        question = inst["question"]["text"]
        for rend in inst["renderings"]:
            img_path = os.path.join(img_dir, rend["image"])
            if not os.path.exists(img_path):
                continue
            records.append({
                "instance_id":  iid,
                "family":       inst["family"],
                "image_path":   img_path,
                "question":     question,
                "pseudo_label": label,
            })
    return records


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_processor(model_name: str):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    import torch

    os.environ["HF_HOME"] = "/ephemeral/hf_cache"
    os.environ["HF_MODULES_CACHE"] = "/ephemeral/hf_cache/modules"
    os.environ["TRANSFORMERS_CACHE"] = "/ephemeral/hf_cache/hub"

    print(f"[e6] Loading model {model_name} ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def apply_lora(model, lora_r: int = 8, lora_alpha: int = 16):
    from peft import get_peft_model, LoraConfig, TaskType

    # Target the language model's attention projections
    # Qwen2.5-VL uses Qwen2VL naming internally
    target_modules = ["q_proj", "v_proj"]

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Look at the chart carefully and answer the question.\n"
    "{question}\n\n"
    "Respond with exactly one line in this format:\n"
    "Answer: <value>\n"
    "Give only the value, no explanation."
)


def make_batch(record: dict, processor, device: str):
    """
    Build a single training example: image + prompt -> pseudo_label as target.
    Returns input_ids, attention_mask, labels (with prompt tokens masked to -100).
    """
    from qwen_vl_utils import process_vision_info

    question = record["question"]
    label    = record["pseudo_label"]
    img_path = record["image_path"]

    prompt_text = PROMPT_TEMPLATE.format(question=question)
    answer_text = f"Answer: {label}"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{img_path}"},
                {"type": "text",  "text":  prompt_text},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": answer_text}],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Build labels: -100 for prompt tokens, actual ids for answer tokens
    input_ids = inputs["input_ids"][0]
    # Find where the assistant turn starts by finding the last occurrence of
    # the answer text tokens
    full_text_ids = input_ids.tolist()
    answer_ids = processor.tokenizer.encode(answer_text, add_special_tokens=False)

    # Find the answer span in full_text_ids
    labels = torch.full_like(input_ids, -100)
    for start in range(len(full_text_ids) - len(answer_ids), -1, -1):
        if full_text_ids[start:start + len(answer_ids)] == answer_ids:
            labels[start:start + len(answer_ids)] = input_ids[start:start + len(answer_ids)]
            break

    inputs["labels"] = labels.unsqueeze(0)
    return inputs


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args):
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    os.environ["HF_HOME"] = "/ephemeral/hf_cache"
    os.environ["HF_MODULES_CACHE"] = "/ephemeral/hf_cache/modules"
    os.environ["TRANSFORMERS_CACHE"] = "/ephemeral/hf_cache/hub"

    os.makedirs(args.out_dir, exist_ok=True)

    manifest      = load_manifest(args.manifest)
    pseudo_labels = load_pseudo_labels(args.scored)
    print(f"[e6] Pseudo-labels loaded: {len(pseudo_labels)} instances")

    train_data = build_dataset(manifest, pseudo_labels, args.img_dir, TRAIN_FAMILIES)
    eval_data  = build_dataset(manifest, pseudo_labels, args.img_dir, HOLD_OUT_FAMILIES)
    print(f"[e6] Train: {len(train_data)} examples ({len(TRAIN_FAMILIES)} families)")
    print(f"[e6] Eval:  {len(eval_data)} examples ({len(HOLD_OUT_FAMILIES)} families, hold-out)")

    if args.dry_run:
        print("[e6] Dry run — stopping before model load.")
        return

    model, processor = load_model_and_processor(args.model)
    device = next(model.parameters()).device

    model = apply_lora(model, lora_r=args.lora_r, lora_alpha=args.lora_r * 2)
    model.train()

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = args.epochs * len(train_data) // args.grad_accum
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    log_path  = os.path.join(args.out_dir, "train_log.jsonl")
    ckpt_path = os.path.join(args.out_dir, "lora_adapter")

    rng = np.random.default_rng(42)
    t0  = time.perf_counter()
    global_step = 0
    accum_loss  = 0.0
    accum_steps = 0

    optimizer.zero_grad()

    for epoch in range(args.epochs):
        order = rng.permutation(len(train_data)).tolist()
        epoch_loss = 0.0

        for step_in_epoch, idx in enumerate(order):
            record = train_data[idx]
            try:
                batch = make_batch(record, processor, str(device))
            except Exception as e:
                print(f"[e6] WARNING batch error: {e}", file=sys.stderr)
                continue

            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            accum_loss  += loss.item()
            accum_steps += 1
            epoch_loss  += loss.item() * args.grad_accum

            if (step_in_epoch + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 20 == 0:
                    elapsed = time.perf_counter() - t0
                    eta = elapsed / global_step * (total_steps - global_step)
                    avg_loss = accum_loss / accum_steps
                    print(f"[e6] epoch={epoch+1} step={global_step}/{total_steps} "
                          f"loss={avg_loss:.4f} eta={eta/60:.1f}min")
                    with open(log_path, "a") as f:
                        f.write(json.dumps({
                            "epoch": epoch + 1,
                            "step":  global_step,
                            "loss":  avg_loss,
                            "elapsed": elapsed,
                        }) + "\n")
                    accum_loss  = 0.0
                    accum_steps = 0

        avg_epoch_loss = epoch_loss / len(order)
        print(f"[e6] === Epoch {epoch+1} done | avg_loss={avg_epoch_loss:.4f} ===")

    # Save LoRA adapter
    model.save_pretrained(ckpt_path)
    processor.save_pretrained(ckpt_path)
    print(f"[e6] LoRA adapter saved to {ckpt_path}")


# ---------------------------------------------------------------------------
# Inference with fine-tuned model
# ---------------------------------------------------------------------------

def infer_finetuned(args):
    """Run inference on hold-out families with the fine-tuned model."""
    import torch
    from peft import PeftModel
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    ckpt_path = os.path.join(args.out_dir, "lora_adapter")
    if not os.path.exists(ckpt_path):
        print(f"[e6] No checkpoint at {ckpt_path} — skipping inference.")
        return

    os.environ["HF_HOME"] = "/ephemeral/hf_cache"
    os.environ["HF_MODULES_CACHE"] = "/ephemeral/hf_cache/modules"
    os.environ["TRANSFORMERS_CACHE"] = "/ephemeral/hf_cache/hub"

    print(f"[e6] Loading base model + LoRA adapter for inference ...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model = PeftModel.from_pretrained(base, ckpt_path)
    model.eval()
    processor = AutoProcessor.from_pretrained(ckpt_path)
    device = next(model.parameters()).device

    sys.path.insert(0, os.path.dirname(__file__))
    from rendereq_infer import parse_answer

    manifest = load_manifest(args.manifest)
    all_families = TRAIN_FAMILIES | HOLD_OUT_FAMILIES

    out_path = os.path.join(args.out_dir, "e6_predictions.jsonl")
    t0 = time.perf_counter()
    n_done = 0

    with open(out_path, "w") as fout:
        for iid, inst in manifest.items():
            family = inst["family"]
            if family not in all_families:
                continue
            question  = inst["question"]["text"]
            split     = "holdout" if family in HOLD_OUT_FAMILIES else "train"

            for rend_idx, rend in enumerate(inst["renderings"]):
                img_path = os.path.join(args.img_dir, rend["image"])
                if not os.path.exists(img_path):
                    continue

                from qwen_vl_utils import process_vision_info
                prompt_text = PROMPT_TEMPLATE.format(question=question)
                messages = [
                    {"role": "user", "content": [
                        {"type": "image", "image": f"file://{img_path}"},
                        {"type": "text",  "text":  prompt_text},
                    ]},
                ]
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, return_tensors="pt",
                )
                inputs = {k: v.to(str(device)) for k, v in inputs.items()}

                with torch.no_grad():
                    generated = model.generate(
                        **inputs, max_new_tokens=64, temperature=None,
                        do_sample=False,
                    )
                raw = processor.decode(
                    generated[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                ).strip()

                atype   = inst["answer"]["answer_type"]
                parsed  = parse_answer(raw, atype)
                style   = rend.get("style", {})

                fout.write(json.dumps({
                    "instance_id":    iid,
                    "family":         family,
                    "split":          split,
                    "style_idx":      rend_idx,
                    "seed":           0,
                    "raw_answer":     raw,
                    "parsed_answer":  parsed,
                    "mean_token_logprob": None,
                }) + "\n")
                n_done += 1

            if n_done % 100 == 0:
                elapsed = time.perf_counter() - t0
                print(f"[e6] {n_done} renders done | {elapsed/60:.1f}min")

    print(f"[e6] Predictions written to {out_path}  ({n_done} renders)")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest",   required=True)
    ap.add_argument("--img-dir",    required=True)
    ap.add_argument("--scored",     required=True,
                    help="Pre-fine-tuning scored_all.jsonl for pseudo-labels")
    ap.add_argument("--model",      default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out-dir",    default="/ephemeral/results/e6")
    ap.add_argument("--epochs",     type=int,   default=3)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--lora-r",     type=int,   default=8)
    ap.add_argument("--grad-accum", type=int,   default=8)
    ap.add_argument("--dry-run",    action="store_true")
    ap.add_argument("--infer-only", action="store_true",
                    help="Skip training; just run inference with saved adapter")
    args = ap.parse_args()

    if not args.infer_only:
        train(args)
    infer_finetuned(args)


if __name__ == "__main__":
    main()
