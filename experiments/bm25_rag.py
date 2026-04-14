#!/usr/bin/env python3
"""
BM25-RAG Baseline for LOCOMO.

Method:
  1. For each conversation, chunk the text into ~200-token windows (stride 100).
  2. Build a BM25 index over all chunks per conversation.
  3. For each question, retrieve top-3 chunks from the corresponding conversation.
  4. Feed retrieved chunks + question to the base model and generate an answer.
  5. Evaluate with the same token-level F1 metric as other experiments.

This is an honest RAG baseline that does NOT require GPU for retrieval,
only for generation. Expected F1: 15–25%.

Usage:
    python3 experiments/bm25_rag.py
    python3 experiments/score_preds.py outputs/bm25_rag/eval_preds.jsonl
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict
import sys

import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo, SYSTEM_PROMPT


# ─── Text chunking ────────────────────────────────────────────────────────────
def chunk_text_by_tokens(
    text: str, tokenizer, chunk_tokens: int = 200, stride_tokens: int = 100
) -> List[str]:
    """Split text into overlapping chunks of approximately chunk_tokens tokens."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    start = 0
    while start < len(token_ids):
        end = min(start + chunk_tokens, len(token_ids))
        chunk_ids = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        if chunk_text.strip():
            chunks.append(chunk_text.strip())
        if end >= len(token_ids):
            break
        start += stride_tokens
    return chunks


# ─── BM25 retrieval ───────────────────────────────────────────────────────────
def tokenize_for_bm25(text: str) -> List[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    return text.lower().split()


def build_bm25_index(chunks: List[str]) -> BM25Okapi:
    tokenized = [tokenize_for_bm25(c) for c in chunks]
    return BM25Okapi(tokenized)


def retrieve_top_k(
    query: str, chunks: List[str], bm25_index: BM25Okapi, k: int = 3
) -> List[str]:
    query_tokens = tokenize_for_bm25(query)
    scores = bm25_index.get_scores(query_tokens)
    top_k_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    # Sort by original position to preserve document order
    top_k_idx_sorted = sorted(top_k_idx)
    return [chunks[i] for i in top_k_idx_sorted]


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="./model/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output_dir", default="outputs/bm25_rag")
    parser.add_argument("--chunk_tokens", type=int, default=200,
                        help="Approximate token size per chunk")
    parser.add_argument("--stride_tokens", type=int, default=100,
                        help="Stride between chunks (overlap = chunk_tokens - stride_tokens)")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Number of chunks to retrieve per question")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_context_tokens", type=int, default=2048,
                        help="Max tokens for retrieved context + question prompt")
    parser.add_argument("--torch_dtype", default="float32")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output_dir) / "eval_preds.jsonl"

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map.get(args.torch_dtype, torch.float16)

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype, device_map="auto"
    )
    model.eval()

    print("Loading LOCOMO dataset...")
    rows = load_locomo(args.dataset, skip_adversarial=True)
    print(f"Loaded {len(rows)} QA pairs")

    # Build per-conversation BM25 index
    print("Building BM25 indices per conversation...")
    conv_chunks: Dict[int, List[str]] = {}
    conv_bm25: Dict[int, BM25Okapi] = {}
    seen_convs = set()

    for row in rows:
        cid = row["conv_id"]
        if cid not in seen_convs:
            seen_convs.add(cid)
            chunks = chunk_text_by_tokens(
                row["conversation"], tokenizer,
                chunk_tokens=args.chunk_tokens,
                stride_tokens=args.stride_tokens
            )
            conv_chunks[cid] = chunks
            conv_bm25[cid] = build_bm25_index(chunks)
            print(f"  Conv {cid}: {len(chunks)} chunks from {len(row['conversation'].split())} words")

    # Run retrieval + generation
    print("\nRunning BM25 retrieval + generation...")
    predictions = []
    total = len(rows)

    with open(output_path, "w", encoding="utf-8") as writer:
        for i, row in enumerate(rows):
            if i % 100 == 0:
                print(f"  [{i}/{total}]")

            cid = row["conv_id"]
            question = row["question"]

            # Retrieve top-k chunks
            retrieved = retrieve_top_k(
                question,
                conv_chunks[cid],
                conv_bm25[cid],
                k=args.top_k,
            )
            retrieved_context = "\n---\n".join(retrieved)

            # Build prompt with retrieved context
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"Relevant conversation excerpts:\n{retrieved_context}\n\n"
                    f"Question: {question}"
                )},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_context_tokens,
            ).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                )

            prediction = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

            record = {
                "question": question,
                "prediction": prediction,
                "reference": str(row["answer"]),
                "category": row["category"],
                "conv_id": cid,
                "retrieved_chunks": len(retrieved),
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions.append(record)

    print(f"\nSaved {len(predictions)} predictions to {output_path}")

    # Quick F1 summary
    from collections import Counter, defaultdict
    def f1(p, r):
        pt, rt = str(p).lower().split(), str(r).lower().split()
        if not pt or not rt: return 0.0
        common = Counter(pt) & Counter(rt)
        n = sum(common.values())
        if n == 0: return 0.0
        return 2 * n / (len(pt) + len(rt))

    CAT_NAMES = {1: "SingleHop", 2: "MultiHop", 3: "Temporal", 4: "OpenDom"}
    by_cat = defaultdict(list)
    for rec in predictions:
        score = f1(rec["prediction"], rec["reference"])
        by_cat[rec["category"]].append(score)

    all_scores = [s for ss in by_cat.values() for s in ss]
    overall = sum(all_scores) / len(all_scores)
    print(f"\n=== BM25-RAG Results ===")
    print(f"Overall F1: {overall*100:.2f}% ({len(all_scores)} samples)")
    for cat in sorted(by_cat):
        scores = by_cat[cat]
        name = CAT_NAMES.get(cat, f"Cat{cat}")
        print(f"  {name}: {sum(scores)/len(scores)*100:.2f}% ({len(scores)} samples)")


if __name__ == "__main__":
    main()
