#!/usr/bin/env python3
"""
Answer-Only SFT: Gradient flows ONLY through the answer tokens.
This is the theoretically cleanest parametric memory training:
  - Full context (system + conversation + question) is provided as input
  - Loss is computed ONLY on the answer portion
  - Model learns: given Q+context, predict A
  - At inference: no context, model recalls from LoRA parameters

Key difference from QA-SFT (exp_c):
  QA-SFT labels = input_ids (supervises everything)
  Answer-Only: labels = [-100, ..., -100, answer_tokens]
"""
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
    Trainer, TrainingArguments
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo, build_messages


def build_answer_only_examples(rows: List[Dict], tokenizer, max_length: int) -> List[Dict]:
    """Build training examples where labels are -100 except for answer tokens."""
    examples = []
    use_chat_tpl = hasattr(tokenizer, "chat_template") and tokenizer.chat_template
    skipped = 0

    for row in rows:
        # Build full text (prompt + answer)
        if use_chat_tpl:
            messages = build_messages(row, include_context=True)
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            full_messages = build_messages(row, include_context=True)
            full_messages.append({"role": "assistant", "content": str(row["answer"])})
            full_text = tokenizer.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False
            )
        else:
            from lora_mem import build_prompt
            prompt_text = build_prompt(row, include_context=True)
            full_text = f"{prompt_text} {row['answer']}"

        # Tokenize prompt only WITHOUT truncation to get the true length
        prompt_ids_full = tokenizer(
            prompt_text,
            truncation=False,
            return_tensors=None,
        )["input_ids"]

        full_ids_untrunc = tokenizer(
            full_text,
            truncation=False,
            return_tensors=None,
        )["input_ids"]

        # Answer token length (before truncation)
        answer_len = len(full_ids_untrunc) - len(prompt_ids_full)
        if answer_len <= 0:
            skipped += 1
            continue

        # We truncate from the LEFT (context side) to fit in max_length
        # while always keeping the answer tokens
        # Strategy: keep last (max_length - answer_len) tokens of prompt + all answer tokens
        available_prompt = max_length - answer_len
        if available_prompt <= 0:
            # Answer itself is too long - truncate answer
            answer_len = max_length - 10
            available_prompt = 10

        # Build final sequences: truncated prompt + answer
        prompt_tokens_kept = prompt_ids_full[-available_prompt:] if available_prompt > 0 else []
        answer_tokens = full_ids_untrunc[len(prompt_ids_full):][:answer_len]

        combined = prompt_tokens_kept + answer_tokens
        full_ids = combined[:max_length]
        prompt_len = len(prompt_tokens_kept)
        full_len = len(full_ids)

        # Build labels: -100 for prompt, actual tokens for answer
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        assert len(labels) == full_len

        # Pad to max_length
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_length - full_len
        input_ids_padded = full_ids + [pad_id] * pad_len
        attention_mask = [1] * full_len + [0] * pad_len
        labels_padded = labels + [-100] * pad_len

        examples.append({
            "input_ids": input_ids_padded[:max_length],
            "attention_mask": attention_mask[:max_length],
            "labels": labels_padded[:max_length],
        })

    print(f"Built {len(examples)} answer-only examples (skipped {skipped} where answer was truncated)")
    n_answer_tokens = sum(
        sum(1 for l in ex["labels"] if l != -100) for ex in examples
    ) / max(len(examples), 1)
    print(f"Average answer tokens per example: {n_answer_tokens:.1f}")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/exp_e_answer_only")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {args.dataset}")
    rows = load_locomo(args.dataset, skip_adversarial=True)
    # Use all data for training (memory learning task - we want to memorize all)
    # But keep a tiny eval split for loss monitoring
    random.shuffle(rows)
    train_rows = rows  # train on ALL - we're measuring memorization
    print(f"Training on all {len(train_rows)} QA pairs")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float32)

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Important for seq2seq-style training

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype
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
    model.enable_input_require_grads()  # Required for gradient checkpointing with PEFT
    model.print_trainable_parameters()

    print("Building answer-only training examples...")
    train_dataset = build_answer_only_examples(train_rows, tokenizer, args.max_seq_length)
    print(f"Training examples: {len(train_dataset)}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        fp16=False,
        gradient_checkpointing=True,
        remove_unused_columns=False,
    )

    from transformers import default_data_collator
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=default_data_collator,
    )

    print("Start training (answer-only supervision)...")
    trainer.train()
    print("Done training, saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
