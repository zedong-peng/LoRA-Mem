#!/usr/bin/env python3
"""
Self-Distill: Distill context-dependent knowledge into LoRA parameters.

Key idea: Use the base model WITH context to generate answers, then train
a LoRA adapter to reproduce those answers WITHOUT context.

This is "honest" because:
- We don't use gold test answers
- We use the model's own predictions from context as training targets
- The training signal comes from the model's own understanding

Why this might work better than LM-chunk:
- LM-chunk trains on raw text (no Q->A alignment)
- Self-distill trains on (Q, model_generated_A) pairs
- The generated answers are in the model's own style -> easier to memorize
- The Q->A format is preserved -> better inference alignment

Compare to:
- LM-chunk: 7.67% (trains on conversation text, no QA format)
- NoCTX-QA-SFT: 17.48% (trains on gold QA pairs - data leakage)
- Self-distill: trains on model-generated QA pairs (honest, QA-aligned)
"""
import argparse
import json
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


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided conversation. "
    "If the question involves timing, use the conversation date for reference. "
    "Provide the shortest possible answer. "
    "Use words directly from the conversation when possible. "
    "Avoid using subjects in your answer. "
    "Do not explain your reasoning."
)


def generate_answers_with_context(
    rows: List[Dict], model, tokenizer, max_new_tokens: int = 64
) -> List[Dict]:
    """Generate answers for all QA pairs using the model WITH context."""
    results = []
    model.eval()

    for i, row in enumerate(rows):
        if i % 100 == 0:
            print(f"  Generating answer {i}/{len(rows)}...")

        # Build prompt WITH context
        messages = build_messages(row, include_context=True)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=3072
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True
        ).strip()

        results.append({
            'question': row['question'],
            'generated_answer': generated,
            'gold_answer': row['answer'],
            'category': row['category'],
            'conv_id': row['conv_id'],
        })

    return results


def build_distill_examples(
    distill_rows: List[Dict], tokenizer, max_length: int
) -> List[Dict]:
    """Build training examples: (Q, generated_A) pairs WITHOUT context."""
    examples = []
    skipped = 0

    for row in distill_rows:
        answer = row['generated_answer']
        if not answer or len(answer.split()) > 50:
            # Skip empty or very long generated answers
            skipped += 1
            continue

        # Build messages WITHOUT context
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
    parser.add_argument("--output_dir", default="outputs/exp_self_distill/r4_ep3")
    parser.add_argument("--distill_cache", default="data/self_distill_answers.json")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--torch_dtype", default="float16")
    parser.add_argument("--skip_generation", action="store_true")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.distill_cache).parent.mkdir(parents=True, exist_ok=True)

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Step 1: Generate answers with context (or load from cache)
    if args.skip_generation and Path(args.distill_cache).exists():
        print(f"Loading cached distillation answers from {args.distill_cache}")
        with open(args.distill_cache, 'r') as f:
            distill_rows = json.load(f)
    else:
        print("Generating answers with context (self-distillation)...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, trust_remote_code=True, torch_dtype=dtype, device_map="auto"
        )
        model.eval()

        rows = load_locomo(args.dataset, skip_adversarial=True)
        print(f"Generating answers for {len(rows)} QA pairs with context...")
        distill_rows = generate_answers_with_context(rows, model, tokenizer)

        with open(args.distill_cache, 'w') as f:
            json.dump(distill_rows, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(distill_rows)} distillation answers to {args.distill_cache}")

        del model
        torch.cuda.empty_cache()

    # Check quality of generated answers
    from collections import Counter
    def f1(p, r):
        pt, rt = str(p).lower().split(), str(r).lower().split()
        if not pt or not rt: return 0.0
        common = Counter(pt) & Counter(rt)
        n = sum(common.values())
        if n == 0: return 0.0
        return 2*n/len(pt)*n/len(rt)/(n/len(pt)+n/len(rt))

    scores = [f1(r['generated_answer'], r['gold_answer']) for r in distill_rows]
    print(f"Generated answer quality (F1 vs gold): {sum(scores)/len(scores)*100:.2f}%")
    print(f"This is the teacher quality — training target ceiling")

    # Step 2: Train LoRA on (Q, generated_A) pairs WITHOUT context
    print("Training LoRA on distilled QA pairs (no context)...")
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

    train_dataset = build_distill_examples(distill_rows, tokenizer, args.max_seq_length)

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
