#!/usr/bin/env python3
"""
Distill context locally using the base model itself (self-distillation).
No API needed, runs on local GPU.
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo


def distill_with_local_model(conversation: str, model, tokenizer, max_length=512) -> str:
    """Use local model to extract key facts."""
    prompt = f"""Extract the key facts from this conversation in a concise bullet list.
Focus on: names, dates, events, relationships, and important details.

Conversation:
{conversation[:4000]}

Key facts:
-"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return "- " + generated.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output", default="data/locomo10_distilled.json")
    parser.add_argument("--model", default="./model/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    print("Loading dataset...")
    rows = load_locomo(args.dataset, skip_adversarial=True)

    # Group by conversation
    conv_map = {}
    for row in rows:
        cid = row['conv_id']
        if cid not in conv_map:
            conv_map[cid] = {'conversation': row['conversation'], 'rows': []}
        conv_map[cid]['rows'].append(row)

    print(f"Distilling {len(conv_map)} conversations...")
    distilled_convs = {}
    for cid, data in conv_map.items():
        print(f"  Conv {cid}...", end=" ")
        distilled = distill_with_local_model(data['conversation'], model, tokenizer)
        distilled_convs[cid] = distilled
        print(f"{len(data['conversation'])} -> {len(distilled)} chars")

    # Create new dataset
    new_rows = []
    for row in rows:
        new_row = row.copy()
        new_row['conversation'] = distilled_convs[row['conv_id']]
        new_rows.append(new_row)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(new_rows, f, indent=2, ensure_ascii=False)

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
