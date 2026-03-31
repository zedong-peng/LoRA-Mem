#!/usr/bin/env python3
"""
CORRECT QA-SFT: Proper training with answer preserved via LEFT context truncation.

The CRITICAL FIX vs. naive QA-SFT (exp_c):
  - Naive QA-SFT: truncates from RIGHT -> loses question+answer (93% of samples!)
  - Correct QA-SFT: truncates CONTEXT from LEFT, always keeps question+answer

This is the ACTUAL training-inference aligned approach:
  Training: [system] + [truncated_context] + [question] -> [answer]
  Inference: [system] + [question] -> model recalls answer from LoRA

Labels = input_ids (supervise on all tokens: context + question + answer)
"""
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
    Trainer, TrainingArguments
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo, build_messages


def build_correct_qa_examples(rows: List[Dict], tokenizer, max_length: int) -> List[Dict]:
    """
    Build QA training examples that ALWAYS include the answer.

    Strategy:
    1. Tokenize full text WITHOUT truncation to find token positions
    2. Find answer token boundary (end of prompt)
    3. Truncate CONTEXT from LEFT to fit: max_length = context_tokens + question + answer
    4. labels = input_ids (supervise on everything)
    """
    examples = []
    skipped = 0
    use_chat_tpl = hasattr(tokenizer, "chat_template") and tokenizer.chat_template

    for row in rows:
        if use_chat_tpl:
            # Build prompt (with context) and full text (with answer)
            prompt_messages = build_messages(row, include_context=True)
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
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

        # Tokenize without truncation to find boundaries
        prompt_ids_full = tokenizer(prompt_text, truncation=False, return_tensors=None)["input_ids"]
        full_ids_full = tokenizer(full_text, truncation=False, return_tensors=None)["input_ids"]

        answer_len = len(full_ids_full) - len(prompt_ids_full)
        if answer_len <= 0:
            skipped += 1
            continue

        # How much prompt can we fit?
        available_prompt = max_length - answer_len
        if available_prompt <= 0:
            # Answer is too long - truncate it
            answer_len = max_length - 10
            available_prompt = 10

        # Truncate prompt from LEFT (keep the end, which has the question)
        prompt_kept = prompt_ids_full[-available_prompt:] if available_prompt > 0 else []
        answer_tokens = full_ids_full[len(prompt_ids_full):][:answer_len]

        combined = prompt_kept + answer_tokens
        full_ids = combined[:max_length]
        full_len = len(full_ids)

        # labels = input_ids (supervise on everything: context + question + answer)
        labels = full_ids.copy()

        # Pad to max_length
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_length - full_len
        input_ids_padded = full_ids + [pad_id] * pad_len
        attention_mask = [1] * full_len + [0] * pad_len
        labels_padded = labels + [-100] * pad_len  # Don't supervise on padding

        examples.append({
            "input_ids": input_ids_padded[:max_length],
            "attention_mask": attention_mask[:max_length],
            "labels": labels_padded[:max_length],
        })

    n_answer = sum(
        sum(1 for l in ex["labels"] if l != -100) for ex in examples
    ) / max(len(examples), 1)
    print(f"Built {len(examples)} correct QA examples (skipped {skipped})")
    print(f"Average supervised tokens per example: {n_answer:.1f} (includes context + Q + A)")

    # Verify: check answer presence
    verified = 0
    for i, (row, ex) in enumerate(zip(rows[:min(100, len(rows))], examples[:100])):
        decoded = tokenizer.decode([t for t in ex['labels'] if t != -100])
        if str(row['answer']).lower() in decoded.lower():
            verified += 1
    print(f"Answer verification (first 100): {verified}/100 have answer in labels")

    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/exp_g_correct_qa_sft")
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
    parser.add_argument("--filter_conv_id", type=int, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {args.dataset}")
    rows = load_locomo(args.dataset, skip_adversarial=True)
    if args.filter_conv_id is not None:
        rows = [r for r in rows if r['conv_id'] == args.filter_conv_id]
        print(f"Filtered to conv_id={args.filter_conv_id}: {len(rows)} rows")

    # Train on all rows (full memorization task)
    random.shuffle(rows)
    train_rows = rows  # Train on ALL - memorization task
    print(f"Training on {len(train_rows)} QA pairs")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float32)

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Important: right padding for training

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

    print("Building CORRECT QA training examples (left-truncated context)...")
    train_dataset = build_correct_qa_examples(train_rows, tokenizer, args.max_seq_length)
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

    print("Start training (correct QA-SFT with left-truncated context)...")
    trainer.train()
    print("Done training, saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
