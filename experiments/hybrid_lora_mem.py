#!/usr/bin/env python3
"""
Hybrid LoRA-Mem Training:
Combines two training signals:
  1. LM chunk training: next-token prediction on raw conversation text
     -> Forces LoRA to memorize conversation facts into weights
  2. QA supervision: instruction-following on (question -> answer) pairs WITH context
     -> Aligns the model to retrieve facts when asked in QA format

The key insight: LM training memorizes; QA supervision teaches the model
HOW to access and express those memories in the correct format.

At inference: model receives question only (no context), must recall from LoRA weights.
"""
import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import (
    flatten_conversation, load_locomo, _chunk_text, build_messages, f1_score, bleu1_score
)


class HybridDataset(Dataset):
    """Interleaves LM chunks and QA supervision examples."""

    def __init__(
        self,
        lm_chunks: List[Dict],
        qa_examples: List[Dict],
        lm_weight: float = 0.5,
        seed: int = 42,
    ):
        self.lm_chunks = lm_chunks
        self.qa_examples = qa_examples
        self.lm_weight = lm_weight
        self.rng = random.Random(seed)

        # Interleave: for each epoch step, randomly pick LM or QA
        n = max(len(lm_chunks), len(qa_examples))
        self.items = []
        for _ in range(n):
            if self.rng.random() < lm_weight:
                self.items.append(("lm", self.rng.randint(0, len(lm_chunks) - 1)))
            else:
                self.items.append(("qa", self.rng.randint(0, len(qa_examples) - 1)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        kind, i = self.items[idx]
        if kind == "lm":
            item = self.lm_chunks[i]
            return {
                "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(item["labels"], dtype=torch.long),
            }
        else:
            item = self.qa_examples[i]
            return {
                "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(item["labels"], dtype=torch.long),
            }


def build_qa_examples(rows: List[Dict], tokenizer, max_length: int) -> List[Dict]:
    """Build supervised QA training examples WITH conversation context.

    Format: [System] + Conversation + Question -> Answer
    The model learns: given Q+context, produce A.
    This trains the correct retrieval behavior.
    """
    examples = []
    use_chat_tpl = hasattr(tokenizer, "chat_template") and tokenizer.chat_template
    for row in rows:
        if use_chat_tpl:
            messages = build_messages(row, include_context=True)
            messages.append({"role": "assistant", "content": str(row["answer"])})
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            from lora_mem import build_prompt
            prompt = build_prompt(row, include_context=True)
            text = f"{prompt} {row['answer']}"

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )
        # Only supervise on the answer portion - mask out prompt tokens
        # Find where answer starts by tokenizing prompt only
        if use_chat_tpl:
            prompt_messages = build_messages(row, include_context=True)
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
        else:
            from lora_mem import build_prompt
            prompt_text = build_prompt(row, include_context=True)

        prompt_ids = tokenizer(
            prompt_text, truncation=True, max_length=max_length, return_tensors=None
        )["input_ids"]
        prompt_len = len(prompt_ids)

        labels = [-100] * min(prompt_len, max_length) + \
                 tokenized["input_ids"][prompt_len:]
        labels = labels[:max_length]
        # Pad labels
        if len(labels) < max_length:
            labels = labels + [-100] * (max_length - len(labels))

        examples.append({
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
        })
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output_dir", default="outputs/hybrid_lora_mem")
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
    parser.add_argument("--lm_weight", type=float, default=0.5,
                        help="Fraction of steps using LM chunk training (1-lm_weight uses QA)")
    parser.add_argument("--qa_weight", type=float, default=0.5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {args.dataset}")
    rows = load_locomo(args.dataset, skip_adversarial=True)
    print(f"Total rows: {len(rows)}")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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
    model.print_trainable_parameters()
    model.to(device)
    model.train()
    model.enable_input_require_grads()

    # Build LM chunks from raw conversations
    seen = set()
    convs = []
    for row in rows:
        cid = row["conv_id"]
        if cid not in seen:
            seen.add(cid)
            convs.append(row["conversation"])
    lm_chunks = []
    for conv in convs:
        lm_chunks.extend(_chunk_text(conv, tokenizer, args.max_seq_length))
    print(f"LM chunks: {len(lm_chunks)} from {len(convs)} conversations")

    # Build QA supervision examples (WITH context, supervising only on answer)
    qa_examples = build_qa_examples(rows, tokenizer, args.max_seq_length)
    print(f"QA supervision examples: {len(qa_examples)}")

    # Create hybrid dataset
    dataset = HybridDataset(lm_chunks, qa_examples, lm_weight=args.lm_weight, seed=args.seed)
    print(f"Hybrid dataset size (per epoch): {len(dataset)}")

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
        }

    loader = DataLoader(
        dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    total_steps = len(loader) * args.num_train_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # Training loop
    global_step = 0
    for epoch in range(args.num_train_epochs):
        total_loss = 0.0
        n_steps = 0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{args.num_train_epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_steps += 1
            global_step += 1

            if global_step % 50 == 0:
                avg = total_loss / n_steps
                lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else args.learning_rate
                print(f"  step={global_step} loss={avg:.4f} lr={lr:.2e}")

        print(f"Epoch {epoch+1} avg loss: {total_loss/max(n_steps,1):.4f}")

    print("Saving adapter...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
