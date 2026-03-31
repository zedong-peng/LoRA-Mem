#!/usr/bin/env python3
"""
Per-Conversation LoRA: Train one LoRA per conversation.
Tests the UPPER BOUND of LoRA-based parametric memory by eliminating
cross-conversation interference.

If per-conv LoRA >> all-conv LoRA:
    -> Interference/capacity is a limiting factor -> need per-user LoRA in practice
If per-conv LoRA ≈ all-conv LoRA:
    -> Interference is NOT the bottleneck -> look elsewhere

At inference: for each test question, use the LoRA trained on that conversation.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo


def train_single_conv(conv_id, rows, args):
    """Train a LoRA adapter on a single conversation's QA pairs."""
    out_dir = Path(args.output_dir) / f"conv_{conv_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if (out_dir / "adapter_config.json").exists():
        print(f"[per_conv] Conv {conv_id}: already trained, skipping")
        return True

    # Write conv-specific data
    data_path = out_dir / "data.json"
    with open(data_path, 'w') as f:
        json.dump(rows, f)

    print(f"[per_conv] Training conv {conv_id}: {len(rows)} QA pairs -> {out_dir}")
    
    cmd = [
        "python", "lora_mem.py",
        "--mode", "train_only",
        "--model_name", args.model_name,
        "--output_dir", str(out_dir),
        "--max_seq_length", str(args.max_seq_length),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--num_train_epochs", str(args.num_train_epochs),
        "--learning_rate", str(args.learning_rate),
        "--lora_r", str(args.lora_r),
        "--lora_alpha", str(args.lora_alpha),
        "--lora_dropout", str(args.lora_dropout),
        "--target_modules", args.target_modules,
        "--torch_dtype", args.torch_dtype,
        "--seed", str(args.seed),
        # Train on all QA pairs (no eval split - we test on all later)
        "--train_ratio", "1.0",
        # Single-conversation data file override
        "--dataset", str(data_path),
    ]
    
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent))
    return result.returncode == 0


def eval_single_conv(conv_id, conv_rows, args):
    """Evaluate a per-conv LoRA on its conversation's QA pairs (no context)."""
    out_dir = Path(args.output_dir) / f"conv_{conv_id}"
    eval_preds_path = out_dir / "eval_preds.jsonl"
    
    if eval_preds_path.exists():
        print(f"[per_conv] Conv {conv_id}: eval already done")
        return True
    
    cmd = [
        "python", "lora_mem.py",
        "--mode", "eval_only",
        "--model_name", args.model_name,
        "--adapter_path", str(out_dir),
        "--output_dir", str(out_dir),
        "--torch_dtype", args.torch_dtype,
        "--max_new_tokens", "128",
        "--eval_backend", "hf",
        "--temperature", "0",
        "--eval_all",  # evaluate all QA pairs for this conv
        "--dataset", f"relative_work/LOCOMO/locomo/data/locomo10.json",
        "--save_eval_preds", str(eval_preds_path),
    ]
    
    result = subprocess.run(
        cmd + ["2>&1"], 
        cwd=str(Path(__file__).parent.parent),
        capture_output=False, 
        shell=False
    )
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/exp_f_per_conv_lora")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training_mode", choices=["qa_sft", "lm_chunk"], default="qa_sft",
                        help="Training mode: qa_sft or lm_chunk")
    args = parser.parse_args()

    random.seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {args.dataset}")
    all_rows = load_locomo(args.dataset, skip_adversarial=True)
    
    # Group by conversation
    from collections import defaultdict
    conv_rows = defaultdict(list)
    for row in all_rows:
        conv_rows[row['conv_id']].append(row)
    
    print(f"Found {len(conv_rows)} conversations, {len(all_rows)} total QA pairs")
    
    # Train and eval per conversation
    for conv_id in sorted(conv_rows.keys()):
        rows = conv_rows[conv_id]
        success = train_single_conv(conv_id, rows, args)
        if not success:
            print(f"[per_conv] Training failed for conv {conv_id}")
            continue
    
    # Aggregate all per-conv eval predictions
    all_preds = []
    for conv_id in sorted(conv_rows.keys()):
        eval_dir = Path(args.output_dir) / f"conv_{conv_id}"
        pred_path = eval_dir / "eval_preds.jsonl"
        if pred_path.exists():
            preds = [json.loads(l) for l in open(pred_path)]
            # Filter to only this conversation's QA pairs
            conv_preds = [p for p in preds if p.get('conv_id') == conv_id]
            all_preds.extend(conv_preds)
            print(f"Conv {conv_id}: {len(conv_preds)} predictions loaded")
    
    # Compute overall F1
    from collections import Counter
    def f1_score(prediction, reference):
        pred_tokens = str(prediction).lower().split()
        ref_tokens = str(reference).lower().split()
        if not pred_tokens or not ref_tokens:
            return 0.0
        common = Counter(pred_tokens) & Counter(ref_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        return 2 * precision * recall / (precision + recall)
    
    if all_preds:
        overall_f1 = sum(f1_score(p['prediction'], p['reference']) for p in all_preds) / len(all_preds)
        print(f"\nPer-conversation LoRA (overall, n={len(all_preds)}): F1={overall_f1*100:.2f}%")
        
        # Per category
        cats = {1: "MultiHop", 2: "Temporal", 3: "OpenDom", 4: "SingleHop"}
        for cat_id, cat_name in sorted(cats.items()):
            cat_preds = [p for p in all_preds if p.get('category') == cat_id]
            if cat_preds:
                cat_f1 = sum(f1_score(p['prediction'], p['reference']) for p in cat_preds) / len(cat_preds)
                print(f"  {cat_name}: {cat_f1*100:.2f}%  (n={len(cat_preds)})")
        
        # Save results
        result = {
            "overall_f1": overall_f1,
            "n_preds": len(all_preds),
            "lora_r": args.lora_r,
            "epochs": args.num_train_epochs,
            "mode": args.training_mode,
        }
        with open(Path(args.output_dir) / "results.json", 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {Path(args.output_dir) / 'results.json'}")


if __name__ == "__main__":
    main()
