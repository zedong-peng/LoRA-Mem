#!/usr/bin/env python3
"""
SynQA-LM: Synthetic QA Generation from Conversation

Key idea: Bridge the semantic gap between conversation text and QA format
by generating synthetic QA pairs from the conversation itself.

Approach:
1. For each conversation, use Qwen2.5-1.5B-Instruct to generate QA pairs
2. Train LoRA on these synthetic QA pairs (answer-only supervision)
3. At inference: no context, model must recall from parameters

This is "honest" - we only use conversation text, not test QA pairs.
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
from lora_mem import load_locomo


def generate_qa_pairs_from_conversation(
    conversation: str, model, tokenizer, n_pairs: int = 10
) -> List[Dict[str, str]]:
    """Generate synthetic QA pairs from conversation using the model."""
    # Split conversation into chunks (to fit in context)
    chunks = []
    lines = conversation.split('\n')
    current_chunk = []
    current_len = 0

    for line in lines:
        line_len = len(line.split())
        if current_len + line_len > 500:  # ~500 words per chunk
            if current_chunk:
                chunks.append('\n'.join(current_chunk))
            current_chunk = [line]
            current_len = line_len
        else:
            current_chunk.append(line)
            current_len += line_len

    if current_chunk:
        chunks.append('\n'.join(current_chunk))

    # Generate QA pairs from each chunk
    all_qa_pairs = []
    for chunk in chunks[:5]:  # Limit to first 5 chunks to save time
        prompt = f"""Given this conversation excerpt, generate {min(3, n_pairs)} question-answer pairs about specific facts mentioned.

Format each pair as:
Q: [question]
A: [short answer, 1-5 words]

Focus on: names, dates, events, relationships, preferences, and factual details.
Keep answers SHORT and SPECIFIC.

Conversation:
{chunk[:1000]}

Generated QA pairs:
Q:"""

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        # Parse generated QA pairs
        lines = generated.strip().split('\n')
        current_q = None
        for line in lines:
            line = line.strip()
            if line.startswith('Q:'):
                current_q = line[2:].strip()
            elif line.startswith('A:') and current_q:
                answer = line[2:].strip()
                if answer and len(answer.split()) <= 15:  # Filter out too-long answers
                    all_qa_pairs.append({'question': current_q, 'answer': answer})
                current_q = None

        if len(all_qa_pairs) >= n_pairs:
            break

    return all_qa_pairs[:n_pairs]


def build_syn_qa_examples(rows: List[Dict], tokenizer, max_length: int) -> List[Dict]:
    """Build training examples from synthetic QA pairs (answer-only supervision)."""
    examples = []
    skipped = 0

    for row in rows:
        # Build messages WITHOUT context (same as noctx_qa_sft)
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions concisely."},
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

        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]
            prompt_len = min(len(prompt_ids), max_length)
        else:
            prompt_len = len(prompt_ids)

        full_len = len(full_ids)

        # Supervise on answer tokens only
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        assert len(labels) == full_len

        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        pad_len = max_length - full_len
        examples.append({
            "input_ids": full_ids + [pad_id] * pad_len,
            "attention_mask": [1] * full_len + [0] * pad_len,
            "labels": labels + [-100] * pad_len,
        })

    print(f"Built {len(examples)} SynQA examples (skipped {skipped})")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output_dir", default="outputs/exp_syn_qa/r4_ep3")
    parser.add_argument("--syn_qa_cache", default="data/syn_qa_pairs.json")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--torch_dtype", default="float16")
    parser.add_argument("--n_qa_per_conv", type=int, default=50, help="Number of QA pairs to generate per conversation")
    parser.add_argument("--skip_generation", action="store_true", help="Skip QA generation, use cached file")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.syn_qa_cache).parent.mkdir(parents=True, exist_ok=True)

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Step 1: Generate synthetic QA pairs (or load from cache)
    if args.skip_generation and Path(args.syn_qa_cache).exists():
        print(f"Loading cached synthetic QA pairs from {args.syn_qa_cache}")
        with open(args.syn_qa_cache, 'r') as f:
            syn_qa_rows = json.load(f)
    else:
        print("Generating synthetic QA pairs from conversations...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, trust_remote_code=True, torch_dtype=dtype, device_map="auto"
        )
        model.eval()

        # Load conversations
        rows = load_locomo(args.dataset, skip_adversarial=True)
        conv_map = {}
        for row in rows:
            cid = row['conv_id']
            if cid not in conv_map:
                conv_map[cid] = row['conversation']

        # Generate QA pairs for each conversation
        syn_qa_rows = []
        for cid, conversation in conv_map.items():
            print(f"  Generating QA pairs for conversation {cid}...")
            qa_pairs = generate_qa_pairs_from_conversation(
                conversation, model, tokenizer, n_pairs=args.n_qa_per_conv
            )
            print(f"    Generated {len(qa_pairs)} QA pairs")
            for qa in qa_pairs:
                syn_qa_rows.append({
                    'conv_id': cid,
                    'question': qa['question'],
                    'answer': qa['answer'],
                })

        # Save to cache
        with open(args.syn_qa_cache, 'w') as f:
            json.dump(syn_qa_rows, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(syn_qa_rows)} synthetic QA pairs to {args.syn_qa_cache}")

        # Free memory
        del model
        torch.cuda.empty_cache()

    print(f"Total synthetic QA pairs: {len(syn_qa_rows)}")

    # Step 2: Train LoRA on synthetic QA pairs
    print("Training LoRA on synthetic QA pairs...")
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

    train_dataset = build_syn_qa_examples(syn_qa_rows, tokenizer, args.max_seq_length)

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

    print("Saving model...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
