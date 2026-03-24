#!/usr/bin/env python3
"""
Quick token length report for LOCOMO prompts.

Helps detect truncation risk by counting tokens of prompts (question + optional
conversation context) and answers. Mirrors lora_mem.py prompt formatting.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer
import numpy as np


def flatten_conversation(conv: Dict) -> str:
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


def build_prompt(row: Dict[str, str], include_context: bool) -> str:
    context_block = f"Conversation:\n{row['conversation']}\n\n" if include_context else ""
    return (
        "You are a helpful assistant with long-term memory.\n"
        f"{context_block}"
        f"Question: {row['question']}\n"
        "Answer:"
    )


def load_locomo_rows(path: Path) -> List[Dict[str, str]]:
    raw = json.load(path.open("r", encoding="utf-8"))
    rows: List[Dict[str, str]] = []
    for sample in raw:
        conv_text = flatten_conversation(sample["conversation"])
        for qa in sample["qa"]:
            answer = qa.get("answer") or qa.get("adversarial_answer")
            if answer is None:
                continue
            rows.append(
                {
                    "conversation": conv_text,
                    "question": qa["question"],
                    "answer": str(answer),
                    "category": qa.get("category"),
                }
            )
    return rows


def describe(lengths: List[int], label: str, max_seq_length: int):
    arr = np.array(lengths, dtype=np.int32)
    pct = np.percentile(arr, [50, 90, 95, 99, 100])
    over = int((arr > max_seq_length).sum())
    print(f"\n== {label} ==")
    print(f"count: {len(arr)} | mean: {arr.mean():.1f} | max: {arr.max()} | min: {arr.min()}")
    print(
        "percentiles p50/p90/p95/p99/p100:",
        " / ".join(str(int(x)) for x in pct),
    )
    print(f"over max_seq_length({max_seq_length}): {over}")


def main():
    ap = argparse.ArgumentParser(description="Token length stats for LOCOMO prompts.")
    ap.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
        help="Path to LOCOMO JSON file.",
    )
    ap.add_argument(
        "--model_name",
        default="./model/Qwen2.5-1.5B-Instruct",
        help="Tokenizer name or path (should match base model).",
    )
    ap.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Training/eval max length to check truncation risk.",
    )
    ap.add_argument(
        "--include_context",
        action="store_true",
        help="Count prompt tokens with conversation context (upper bound setting).",
    )
    args = ap.parse_args()

    rows = load_locomo_rows(Path(args.dataset))
    print(f"Loaded {len(rows)} QA rows from {args.dataset}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_lens: List[int] = []
    prompt_plus_answer_lens: List[int] = []
    ctx_lens: List[int] = []

    for row in rows:
        prompt = build_prompt(row, include_context=args.include_context)
        prompt_len = len(tokenizer(prompt)["input_ids"])
        prompt_lens.append(prompt_len)
        prompt_plus_answer_lens.append(
            len(tokenizer(prompt + " " + row["answer"])["input_ids"])
        )
        if args.include_context:
            ctx_lens.append(len(tokenizer(row["conversation"])["input_ids"]))

    describe(prompt_lens, "Prompt", args.max_seq_length)
    describe(prompt_plus_answer_lens, "Prompt + answer", args.max_seq_length)
    if ctx_lens:
        describe(ctx_lens, "Conversation only", args.max_seq_length)


if __name__ == "__main__":
    main()
