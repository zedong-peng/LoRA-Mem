#!/usr/bin/env python3
"""
Snippet recall test: measures whether LoRA has memorized conversation text verbatim.

We take N random snippets from conversations, feed the first half as prompt,
and measure whether the model can complete the second half accurately.

This tests RAW MEMORIZATION CAPACITY independent of instruction-following ability.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import flatten_conversation, f1_score, bleu1_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--base_only", action="store_true", help="Test base model without adapter")
    parser.add_argument("--output", default="snippet_recall.json")
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--n_snippets", type=int, default=100)
    parser.add_argument("--snippet_tokens", type=int, default=50, help="Tokens per snippet half")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load conversations
    with open(args.dataset) as f:
        raw = json.load(f)
    conversations = [flatten_conversation(s["conversation"]) for s in raw]

    # Build snippet pairs: (prompt_prefix, expected_continuation)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    snippet_pairs = []
    for conv_idx, conv_text in enumerate(conversations):
        token_ids = tokenizer.encode(conv_text, add_special_tokens=False)
        # Sample multiple non-overlapping windows from each conversation
        n_per_conv = max(1, args.n_snippets // len(conversations))
        total_tokens = len(token_ids)
        step = args.snippet_tokens * 2
        for i in range(n_per_conv):
            start = random.randint(0, max(0, total_tokens - step - 10))
            prefix_ids = token_ids[start : start + args.snippet_tokens]
            cont_ids = token_ids[start + args.snippet_tokens : start + step]
            if len(cont_ids) < 10:
                continue
            snippet_pairs.append({
                "conv_id": conv_idx,
                "prefix": tokenizer.decode(prefix_ids, skip_special_tokens=True),
                "expected": tokenizer.decode(cont_ids, skip_special_tokens=True),
                "prefix_ids": prefix_ids,
                "expected_ids": cont_ids,
            })

    snippet_pairs = snippet_pairs[: args.n_snippets]
    print(f"Testing {len(snippet_pairs)} snippet pairs")

    # Load model
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype
    )
    if args.adapter_path and not args.base_only:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        print(f"Loaded adapter from {args.adapter_path}")
    model.to(device)
    model.eval()

    results = []
    with torch.inference_mode():
        for pair in tqdm(snippet_pairs, desc="Snippet recall"):
            prefix = pair["prefix"]
            expected = pair["expected"]

            inputs = tokenizer(
                prefix, return_tensors="pt", truncation=True, max_length=512
            ).to(device)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=len(pair["expected_ids"]) + 5,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
            )[0]
            new_tokens = gen_ids[inputs["input_ids"].shape[1]:]
            prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            results.append({
                "conv_id": pair["conv_id"],
                "prefix": prefix[:100] + "...",
                "expected": expected,
                "prediction": prediction,
                "f1": f1_score(prediction, expected),
                "bleu1": bleu1_score(prediction, expected),
            })

    overall_f1 = sum(r["f1"] for r in results) / len(results)
    overall_bleu = sum(r["bleu1"] for r in results) / len(results)
    by_conv = {}
    for r in results:
        cid = r["conv_id"]
        by_conv.setdefault(cid, []).append(r["f1"])

    summary = {
        "n_snippets": len(results),
        "overall_f1": round(overall_f1, 4),
        "overall_bleu1": round(overall_bleu, 4),
        "by_conv_f1": {k: round(sum(v)/len(v), 4) for k, v in by_conv.items()},
        "samples": results[:10],  # save first 10 for inspection
    }
    print(f"\nSnippet Recall: F1={overall_f1:.4f}  BLEU={overall_bleu:.4f}")
    print("By conversation:", {k: round(sum(v)/len(v), 4) for k, v in by_conv.items()})

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
