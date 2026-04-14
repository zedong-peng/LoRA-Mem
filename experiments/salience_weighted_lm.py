#!/usr/bin/env python3
"""
Salience-Weighted LM: Focus gradient on salient fact sentences.

Key idea: Most conversation text is filler (greetings, small talk, etc.).
Only ~30% of sentences contain factual information relevant to QA.

Standard LM-chunk trains uniformly on all tokens.
Salience-Weighted LM assigns:
  - loss_weight = HIGH (3.0) to tokens in salient fact sentences
  - loss_weight = LOW (0.1) to tokens in non-salient sentences

This forces gradient to flow primarily through fact tokens, making the
parametric memory more fact-focused without discarding conversational context.

Compare:
  - LM-chunk (raw_dialogue): 7.67% (uniform loss)
  - fact_memory: 7.79% (structured format, uniform loss)
  - salience_weighted: ? (raw format, weighted loss)
"""
import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo
from memory_views import (
    build_memory_view, iter_sessions, split_sentences, is_salient_sentence
)


def build_salience_weighted_chunks(
    conversations: List[str],
    raw_texts: List[str],
    tokenizer,
    max_length: int,
    salient_weight: float = 3.0,
    nonsalient_weight: float = 0.1,
) -> List[Dict]:
    """Build training chunks where salient sentences have higher loss weight.

    Uses token-level loss weights (via labels masking trick):
    - Salient tokens: label = token_id (normal loss)
    - Non-salient tokens: label = -100 * (1-weight) — can't do fractional weights

    Since HF trainer uses fixed labels, we use a different approach:
    We create N_salient copies of salient-only chunks and N_nonsalient copies
    of full text chunks, effectively upsampling the salient signal.

    Simple implementation: oversample salient sentences by repeating them.
    """
    all_chunks = []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    for raw_text in raw_texts:
        # Split into salient and non-salient sentence groups
        lines = raw_text.split('\n')

        salient_lines = []
        nonsalient_lines = []

        for line in lines:
            if ':' in line and not line.startswith('['):
                # Dialogue turn
                speaker, _, content = line.partition(':')
                sentences = split_sentences(content.strip())
                for sent in sentences:
                    if is_salient_sentence(sent):
                        salient_lines.append(f"{speaker}: {sent}")
                    else:
                        nonsalient_lines.append(f"{speaker}: {sent}")
            else:
                # Session header or other line
                salient_lines.append(line)

        # Strategy: train on full text once + salient text N_extra times
        # This effectively gives salient sentences higher gradient weight
        texts_to_train = [raw_text]  # full text (weight=1)

        if salient_lines:
            salient_text = '\n'.join(salient_lines)
            # Add salient text 2 more times (total weight ~3x)
            texts_to_train.extend([salient_text, salient_text])

        for text in texts_to_train:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            for start in range(0, len(token_ids), max_length):
                chunk_ids = token_ids[start: start + max_length]
                if not chunk_ids:
                    continue
                pad_len = max_length - len(chunk_ids)
                all_chunks.append({
                    "input_ids": chunk_ids + [pad_id] * pad_len,
                    "attention_mask": [1] * len(chunk_ids) + [0] * pad_len,
                    "labels": chunk_ids + [-100] * pad_len,
                })

    return all_chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output_dir", default="outputs/exp_salience_weighted/r4_ep3")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--salient_weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    # Load dataset and build conversations
    print(f"Loading dataset from {args.dataset}")
    rows = load_locomo(args.dataset, skip_adversarial=True, memory_format="raw_dialogue")

    # Get unique conversations
    seen = set()
    conversations = []
    for row in rows:
        cid = row.get('conv_id', 0)
        if cid not in seen:
            seen.add(cid)
            conversations.append(row['conversation'])

    print(f"Building salience-weighted chunks from {len(conversations)} conversations...")
    train_chunks = build_salience_weighted_chunks(
        conversations, conversations, tokenizer, args.max_seq_length,
        salient_weight=args.salient_weight
    )

    print(f"Total training chunks: {len(train_chunks)}")
    print(f"  (vs LM-chunk: ~{len(conversations)*5} chunks with standard approach)")
    print(f"  Salient upsampling: ~3x for salient sentences")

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

    from transformers import DataCollatorForLanguageModeling
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_chunks),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
