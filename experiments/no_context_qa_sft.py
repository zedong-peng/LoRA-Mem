#!/usr/bin/env python3
"""
No-Context QA-SFT: Train on system + question + answer only (zero context).

Purpose: ablation to isolate pure Q->A memorization, with no context at all.
Compare to:
  - Correct QA-SFT (13.24%): system + truncated_context + Q + A
  - Answer-only SFT (36.66%, invalid): system + truncated_context + Q, labels only on A

If no-context QA-SFT ≈ correct QA-SFT, then context contributes nothing.
If no-context QA-SFT ≈ answer-only SFT, then the gain is pure memorization not context.
"""
import argparse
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
from lora_mem import load_locomo


def build_no_context_examples(rows: List[Dict], tokenizer, max_length: int) -> List[Dict]:
    """Build training examples with ONLY system + question + answer (no context)."""
    examples = []
    skipped = 0

    for row in rows:
        # Build messages WITHOUT context
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": str(row["question"])},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_messages = messages + [{"role": "assistant", "content": str(row["answer"])}]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = tokenizer(prompt_text, truncation=False, return_tensors=None)["input_ids"]
        full_ids = tokenizer(full_text, truncation=False, return_tensors=None)["input_ids"]

        answer_len = len(full_ids) - len(prompt_ids)
        if answer_len <= 0:
            skipped += 1
            continue

        # No context means sequences are short — should fit in max_length easily
        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), max_length)
        else:
            prompt_len = len(prompt_ids)

        full_len = len(full_ids)

        # Supervise on answer tokens only (same as answer-only SFT, but no context in input)
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        assert len(labels) == full_len

        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_length - full_len
        examples.append({
            "input_ids": full_ids + [pad_id] * pad_len,
            "attention_mask": [1] * full_len + [0] * pad_len,
            "labels": labels + [-100] * pad_len,
        })

    avg_ans = sum(
        sum(1 for l in ex["labels"] if l != -100) for ex in examples
    ) / max(len(examples), 1)
    print(f"Built {len(examples)} no-context QA examples (skipped {skipped})")
    print(f"Average answer tokens per example: {avg_ans:.1f}")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output_dir", default="outputs/exp_noctx_qa_sft/r4_ep3")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--torch_dtype", default="float16")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    rows = load_locomo(args.dataset, skip_adversarial=True)
    print(f"Training on all {len(rows)} QA pairs (no context)")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_dataset = build_no_context_examples(rows, tokenizer, args.max_seq_length)

    from torch.utils.data import Dataset
    class ListDataset(Dataset):
        def __init__(self, data): self.data = data
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            return {k: torch.tensor(v) for k, v in self.data[i].items()}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=50,
        save_strategy="no",
        fp16=(args.torch_dtype == "float16"),
        bf16=(args.torch_dtype == "bfloat16"),
        gradient_checkpointing=True,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_dataset),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
    )

    trainer.train()

    print("Done training, saving model...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
