#!/usr/bin/env python3
"""
Minimal LoRA-as-memory runner for the LOCOMO dataset.

This script fine-tunes a causal LM with LoRA on LOCOMO conversations so that
conversation facts are written into parameters (no external retrieval). It can
train and then evaluate with simple F1 / BLEU-1 metrics.

Default paths assume the dataset checked in at:
relative_work/LOCOMO/locomo/data/locomo10.json
"""

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def flatten_conversation(conv: Dict) -> str:
    """Turn sessioned conversation dict into a plain text transcript."""
    session_keys = [
        k for k, v in conv.items() if k.startswith("session_") and isinstance(v, list)
    ]
    session_keys.sort(key=lambda k: int(k.split("_")[1]))
    turns: List[str] = []
    for key in session_keys:
        for turn in conv[key]:
            speaker = turn.get("speaker", "Speaker")
            text = turn.get("text", "")
            turns.append(f"{speaker}: {text}")
    return "\n".join(turns)


def load_locomo(path: str) -> List[Dict[str, str]]:
    """Load LOCOMO and flatten into list of {conversation, question, answer}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows: List[Dict[str, str]] = []
    for sample in raw:
        conv_text = flatten_conversation(sample["conversation"])
        for qa in sample["qa"]:
            rows.append(
                {
                    "conversation": conv_text,
                    "question": qa["question"],
                    "answer": str(qa["answer"]),
                    "category": qa.get("category"),
                }
            )
    return rows


def split_train_eval(
    rows: List[Dict[str, str]], train_ratio: float, seed: int
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    shuffled = rows.copy()
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * train_ratio))
    return shuffled[:cut], shuffled[cut:] or shuffled[-max(1, len(shuffled) // 5) :]


def build_prompt(row: Dict[str, str], include_context: bool) -> str:
    context_block = (
        f"Conversation:\n{row['conversation']}\n\n" if include_context else ""
    )
    return (
        "You are a helpful assistant with long-term memory.\n"
        f"{context_block}"
        f"Question: {row['question']}\n"
        "Answer:"
    )


def tokenize_examples(
    rows: List[Dict[str, str]],
    tokenizer,
    max_length: int,
) -> List[Dict[str, List[int]]]:
    formatted = []
    for row in rows:
        prompt = build_prompt(row, include_context=True)
        text = f"{prompt} {row['answer']}"
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        formatted.append(tokenized)
    return formatted


def f1_score(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu1_score(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    match = sum(min(ref_counts[tok], 1) for tok in pred_tokens)
    return match / max(len(pred_tokens), 1)


@torch.inference_mode()
def evaluate(
    model,
    tokenizer,
    rows: List[Dict[str, str]],
    max_new_tokens: int,
    include_context: bool,
    temperature: float,
) -> Dict[str, float]:
    device = next(model.parameters()).device
    f1_scores: List[float] = []
    bleu_scores: List[float] = []
    by_cat: Dict[int, Dict[str, List[float]]] = {}

    for row in rows:
        prompt = build_prompt(row, include_context=include_context)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
        )[0]
        answer_tokens = generated[inputs["input_ids"].shape[1] :]
        prediction = tokenizer.decode(
            answer_tokens, skip_special_tokens=True
        ).strip()
        reference = str(row["answer"])
        cat = row.get("category")
        f1_scores.append(f1_score(prediction, reference))
        bleu_scores.append(bleu1_score(prediction, reference))
        if cat is not None:
            bucket = by_cat.setdefault(cat, {"f1": [], "bleu": []})
            bucket["f1"].append(f1_scores[-1])
            bucket["bleu"].append(bleu_scores[-1])

    return {
        "f1": sum(f1_scores) / len(f1_scores),
        "bleu1": sum(bleu_scores) / len(bleu_scores),
        "n": len(rows),
        "by_category": {
            k: {
                "f1": sum(v["f1"]) / len(v["f1"]),
                "bleu1": sum(v["bleu"]) / len(v["bleu"]),
                "n": len(v["f1"]),
            }
            for k, v in by_cat.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="LoRA-as-memory baseline on LOCOMO."
    )
    parser.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
        help="Path to LOCOMO JSON file.",
    )
    parser.add_argument(
        "--model_name",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Causal LM name or path (defaults to Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/lora_mem",
        help="Directory to store checkpoints.",
    )
    parser.add_argument(
        "--mode",
        choices=["train_eval", "train_only", "eval_only"],
        default="train_eval",
        help="Whether to train then eval, or just one phase.",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument(
        "--max_new_tokens", type=int, default=1000, help="Match A-Mem gen length."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated target modules for LoRA.",
    )
    parser.add_argument(
        "--eval_with_context",
        action="store_true",
        help="If set, include conversation text at eval (otherwise rely on learned memory).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (A-Mem defaults to 0.7).",
    )
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = load_locomo(args.dataset)
    train_rows, eval_rows = split_train_eval(rows, args.train_ratio, args.seed)
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_eval_samples:
        eval_rows = eval_rows[: args.max_eval_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules.split(","),
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    if args.mode in ("train_eval", "train_only"):
        tokenized_train = tokenize_examples(train_rows, tokenizer, args.max_seq_length)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        )
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.num_train_epochs,
            per_device_train_batch_size=args.per_device_train_batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            fp16=torch.cuda.is_available(),
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
        trainer.train()
        trainer.save_model(args.output_dir)

    if args.mode in ("train_eval", "eval_only"):
        metrics = evaluate(
            model,
            tokenizer,
            eval_rows,
            max_new_tokens=args.max_new_tokens,
            include_context=args.eval_with_context,
            # For alignment with A-Mem-style inference.
            temperature=args.temperature,
        )

        cat_map = {
            2: "SingleHop",
            1: "MultiHop",
            4: "OpenDom",
            3: "Temporal",
            5: "Adversarial",
        }
        table_rows = []
        for cat_id in [2, 1, 4, 3]:
            stats = metrics["by_category"].get(cat_id)
            if stats:
                table_rows.append(
                    {
                        "category": cat_map.get(cat_id, str(cat_id)),
                        "f1": round(stats["f1"], 4),
                        "bleu1": round(stats["bleu1"], 4),
                        "n": stats["n"],
                    }
                )

        output = {
            "eval_samples": metrics["n"],
            "overall_f1": round(metrics["f1"], 4),
            "overall_bleu1": round(metrics["bleu1"], 4),
            "eval_with_context": args.eval_with_context,
            "by_category": table_rows,
        }
        print(json.dumps(output, indent=2))

        # Convenience: emit a markdown table row for README.
        def cat_stat(name: str, key: str) -> float:
            for row in table_rows:
                if row["category"] == name:
                    return row[key]
            return None

        def fmt(val: float) -> str:
            return "-" if val is None else f"{val*100:.2f}"

        single_f1 = fmt(cat_stat("SingleHop", "f1"))
        single_bleu = fmt(cat_stat("SingleHop", "bleu1"))
        multi_f1 = fmt(cat_stat("MultiHop", "f1"))
        multi_bleu = fmt(cat_stat("MultiHop", "bleu1"))
        open_f1 = fmt(cat_stat("OpenDom", "f1"))
        open_bleu = fmt(cat_stat("OpenDom", "bleu1"))
        temp_f1 = fmt(cat_stat("Temporal", "f1"))
        temp_bleu = fmt(cat_stat("Temporal", "bleu1"))

        markdown_row = (
            "| LoRA-Mem | "
            f"{single_f1} | {single_bleu} | "
            f"{multi_f1} | {multi_bleu} | "
            f"{open_f1} | {open_bleu} | "
            f"{temp_f1} | {temp_bleu} |"
        )
        print("\n# Markdown row for README\n" + markdown_row)


if __name__ == "__main__":
    main()
