#!/usr/bin/env python3
"""
Materialize strict-honest memory views for audit and inspection.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_views import MEMORY_FORMATS, build_memory_view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
    )
    parser.add_argument(
        "--memory_format",
        choices=list(MEMORY_FORMATS),
        required=True,
    )
    parser.add_argument(
        "--model_name",
        default="./model/Qwen2.5-1.5B-Instruct",
        help="Tokenizer source for token-count statistics.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=3,
        help="How many transformed conversations to include in preview.json.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.dataset, "r", encoding="utf-8") as f:
        data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    previews: List[Dict] = []
    summary_rows: List[Dict] = []
    aggregate = {
        "conversations": 0,
        "raw_tokens": 0,
        "view_tokens": 0,
        "turns": 0,
        "sentences": 0,
        "kept_sentences": 0,
        "lines": 0,
    }

    for idx, sample in enumerate(data):
        raw_view = build_memory_view(sample["conversation"], memory_format="raw_dialogue")
        target_view = build_memory_view(
            sample["conversation"], memory_format=args.memory_format
        )
        raw_tokens = len(tokenizer.encode(raw_view.text, add_special_tokens=False))
        view_tokens = len(tokenizer.encode(target_view.text, add_special_tokens=False))
        row = {
            "conv_id": idx,
            "sample_id": sample.get("sample_id"),
            "memory_format": args.memory_format,
            "raw_tokens": raw_tokens,
            "view_tokens": view_tokens,
            **target_view.stats,
        }
        summary_rows.append(row)
        aggregate["conversations"] += 1
        aggregate["raw_tokens"] += raw_tokens
        aggregate["view_tokens"] += view_tokens
        aggregate["turns"] += target_view.stats["turns"]
        aggregate["sentences"] += target_view.stats["sentences"]
        aggregate["kept_sentences"] += target_view.stats["kept_sentences"]
        aggregate["lines"] += target_view.stats["lines"]

        if len(previews) < args.max_samples:
            previews.append(
                {
                    "conv_id": idx,
                    "sample_id": sample.get("sample_id"),
                    "raw_dialogue": raw_view.text,
                    "memory_view": target_view.text,
                    "stats": row,
                }
            )

    summary = {
        "memory_format": args.memory_format,
        "aggregate": {
            **aggregate,
            "avg_raw_tokens": round(aggregate["raw_tokens"] / max(aggregate["conversations"], 1), 2),
            "avg_view_tokens": round(aggregate["view_tokens"] / max(aggregate["conversations"], 1), 2),
            "compression_ratio": round(
                aggregate["view_tokens"] / max(aggregate["raw_tokens"], 1), 4
            ),
            "sentence_keep_ratio": round(
                aggregate["kept_sentences"] / max(aggregate["sentences"], 1), 4
            ),
        },
        "by_conversation": summary_rows,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(out_dir / "preview.json", "w", encoding="utf-8") as f:
        json.dump(previews, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary["aggregate"], indent=2, ensure_ascii=False))
    print(f"Saved memory views to {out_dir}")


if __name__ == "__main__":
    main()
