#!/usr/bin/env python3
"""
Hybrid Memory: Two-stage training combining LM-chunk + Self-Distillation.

Key idea: Self-distillation alone (Module 2) improved from 8.06% to 9.95%.
But it starts the LoRA from scratch — only seeing QA-format signal.

This module hypothesizes:
  Stage 1 (LM-chunk warmup): encode conversational facts broadly into LoRA weights.
  Stage 2 (Self-distill finetune): align the fact-encoded LoRA to the QA inference format.

Why this might work:
  - Stage 1 gives the LoRA a rich factual vocabulary and grounding
  - Stage 2 then shapes those representations toward QA retrieval
  - The LoRA starts Stage 2 with better fact coverage than random init
  - Analogous to "pretrain then finetune" — here "fact-encode then QA-align"

Compare:
  - LM-chunk: 8.06% (fact-encode only)
  - Self-distill: 9.95% (QA-align only, random init)
  - Hybrid: ? (fact-encode → QA-align)
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
    DataCollatorForSeq2Seq, Trainer, TrainingArguments
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo, build_messages, chunk_conversations


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided conversation. "
    "If the question involves timing, use the conversation date for reference. "
    "Provide the shortest possible answer. "
    "Use words directly from the conversation when possible. "
    "Avoid using subjects in your answer. "
    "Do not explain your reasoning."
)


def build_distill_examples(
    distill_rows: List[Dict], tokenizer, max_length: int
) -> List[Dict]:
    """Build training examples: (Q, oracle_A) pairs WITHOUT context."""
    examples = []
    skipped = 0

    for row in distill_rows:
        answer = row['generated_answer']
        if not answer or len(answer.split()) > 50:
            skipped += 1
            continue

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {row['question']}"},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_messages = messages + [{"role": "assistant", "content": answer}]
        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        prompt_ids = tokenizer(prompt_text, truncation=False, return_tensors=None)["input_ids"]
        full_ids = tokenizer(full_text, truncation=False, return_tensors=None)["input_ids"]

        answer_len = len(full_ids) - len(prompt_ids)
        if answer_len <= 0:
            skipped += 1
            continue

        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), max_length)
        else:
            prompt_len = len(prompt_ids)

        full_len = len(full_ids)
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        assert len(labels) == full_len

        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_length - full_len
        examples.append({
            "input_ids": full_ids + [pad_id] * pad_len,
            "attention_mask": [1] * full_len + [0] * pad_len,
            "labels": labels + [-100] * pad_len,
        })

    print(f"Built {len(examples)} distillation examples (skipped {skipped})")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output_dir", default="outputs/exp_hybrid_memory/r4_ep3")
    parser.add_argument("--distill_cache", default="data/self_distill_answers.json",
                        help="Path to oracle predictions (from self_distill.py or base_upper eval)")
    # LoRA config
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    # Stage 1: LM-chunk warmup
    parser.add_argument("--stage1_epochs", type=int, default=2,
                        help="Epochs for Stage 1 LM-chunk warmup")
    # Stage 2: Self-distill finetune
    parser.add_argument("--stage2_epochs", type=int, default=3,
                        help="Epochs for Stage 2 self-distill alignment")
    parser.add_argument("--stage2_lr", type=float, default=5e-5,
                        help="Lower LR for Stage 2 to preserve Stage 1 knowledge")
    # Common
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float32)

    print("Loading tokenizer and model...")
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
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ─── STAGE 1: LM-chunk warmup ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STAGE 1: LM-chunk warmup ({args.stage1_epochs} epochs)")
    print(f"{'='*60}")

    rows = load_locomo(args.dataset, skip_adversarial=True, memory_format="raw_dialogue")
    lm_chunks = chunk_conversations(rows, tokenizer, args.max_seq_length)
    print(f"Stage 1 chunks: {len(lm_chunks)}")

    from torch.utils.data import Dataset
    class ListDataset(Dataset):
        def __init__(self, data): self.data = data
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            return {k: torch.tensor(v) for k, v in self.data[i].items()}

    stage1_args = TrainingArguments(
        output_dir=args.output_dir + "/stage1_ckpt",
        num_train_epochs=args.stage1_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=20,
        save_strategy="no",
        fp16=(args.torch_dtype == "float16"),
        bf16=(args.torch_dtype == "bfloat16"),
        gradient_checkpointing=True,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer1 = Trainer(
        model=model,
        args=stage1_args,
        train_dataset=ListDataset(lm_chunks),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    print("Running Stage 1 LM-chunk warmup...")
    trainer1.train()
    print("Stage 1 complete.")

    # ─── STAGE 2: Self-distill QA alignment ──────────────────────────────────
    print(f"\n{'='*60}")
    print(f"STAGE 2: Self-distill QA alignment ({args.stage2_epochs} epochs, lr={args.stage2_lr})")
    print(f"{'='*60}")

    # Load oracle distillation targets
    if not Path(args.distill_cache).exists():
        raise FileNotFoundError(
            f"Distillation cache not found: {args.distill_cache}\n"
            f"Run self_distill.py first to generate oracle answers."
        )
    print(f"Loading oracle answers from {args.distill_cache}")
    distill_rows = json.load(open(args.distill_cache))
    print(f"Loaded {len(distill_rows)} oracle QA pairs")

    distill_examples = build_distill_examples(distill_rows, tokenizer, args.max_seq_length)

    stage2_args = TrainingArguments(
        output_dir=args.output_dir + "/stage2_ckpt",
        num_train_epochs=args.stage2_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.stage2_lr,  # Lower LR to preserve Stage 1 knowledge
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

    trainer2 = Trainer(
        model=model,
        args=stage2_args,
        train_dataset=ListDataset(distill_examples),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
    )

    print("Running Stage 2 self-distill QA alignment...")
    trainer2.train()
    print("Stage 2 complete.")

    # ─── Save final model ─────────────────────────────────────────────────────
    print(f"\nSaving final hybrid model to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")
    print(f"\nHybrid Memory training complete!")
    print(f"  Stage 1: {args.stage1_epochs} epochs LM-chunk ({len(lm_chunks)} chunks)")
    print(f"  Stage 2: {args.stage2_epochs} epochs self-distill ({len(distill_examples)} pairs)")


if __name__ == "__main__":
    main()
