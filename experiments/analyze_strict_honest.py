#!/usr/bin/env python3
"""
Strict-honest evaluation analysis with deltas vs existing baselines.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lora_mem import f1_score, load_locomo


CAT_NAMES = {
    1: "MultiHop",
    2: "Temporal",
    3: "OpenDom",
    4: "SingleHop",
}


def load_preds(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def compute_metrics(rows: List[Dict], preds: List[Dict]) -> Dict:
    assert len(rows) == len(preds), (
        f"Row/pred length mismatch: {len(rows)} rows vs {len(preds)} predictions"
    )
    scores = []
    by_cat = defaultdict(list)
    by_conv = defaultdict(list)
    enriched = []

    for row, pred in zip(rows, preds):
        score = f1_score(pred["prediction"], row["answer"])
        scores.append(score)
        by_cat[row["category"]].append(score)
        by_conv[row["conv_id"]].append(score)
        enriched.append(
            {
                "conv_id": row["conv_id"],
                "category": row["category"],
                "question": row["question"],
                "prediction": pred["prediction"],
                "reference": row["answer"],
                "f1": score,
            }
        )

    return {
        "overall_f1": sum(scores) / len(scores),
        "macro_f1": sum(sum(v) / len(v) for v in by_cat.values()) / len(by_cat),
        "by_category": {
            CAT_NAMES[cat]: {
                "f1": sum(values) / len(values),
                "n": len(values),
            }
            for cat, values in sorted(by_cat.items())
        },
        "by_conversation": {
            str(conv_id): {
                "f1": sum(values) / len(values),
                "n": len(values),
            }
            for conv_id, values in sorted(by_conv.items())
        },
        "items": enriched,
    }


def build_delta_report(
    rows: List[Dict],
    preds: List[Dict],
    baseline_preds: Optional[List[Dict]],
    baseline_name: str,
) -> Optional[Dict]:
    if baseline_preds is None:
        return None
    deltas = []
    by_cat = defaultdict(list)
    by_conv = defaultdict(list)
    for row, pred, base in zip(rows, preds, baseline_preds):
        cur = f1_score(pred["prediction"], row["answer"])
        ref = f1_score(base["prediction"], row["answer"])
        delta = cur - ref
        deltas.append(
            {
                "conv_id": row["conv_id"],
                "category": row["category"],
                "question": row["question"],
                "delta_f1": delta,
                "baseline_prediction": base["prediction"],
                "prediction": pred["prediction"],
                "reference": row["answer"],
            }
        )
        by_cat[row["category"]].append(delta)
        by_conv[row["conv_id"]].append(delta)

    deltas.sort(key=lambda item: item["delta_f1"], reverse=True)
    return {
        "baseline": baseline_name,
        "overall_delta_f1": sum(item["delta_f1"] for item in deltas) / len(deltas),
        "by_category": {
            CAT_NAMES[cat]: round(sum(values) / len(values), 4)
            for cat, values in sorted(by_cat.items())
        },
        "by_conversation": {
            str(conv_id): round(sum(values) / len(values), 4)
            for conv_id, values in sorted(by_conv.items())
        },
        "top_improvements": deltas[:20],
        "top_regressions": list(reversed(deltas[-20:])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
    )
    parser.add_argument("--preds", required=True)
    parser.add_argument("--base_preds", default=None)
    parser.add_argument("--reference_preds", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = load_locomo(args.dataset, skip_adversarial=True)
    preds = load_preds(args.preds)
    base_preds = load_preds(args.base_preds) if args.base_preds else None
    reference_preds = load_preds(args.reference_preds) if args.reference_preds else None

    current = compute_metrics(rows, preds)
    report = {
        "current": {
            "overall_f1": round(current["overall_f1"], 4),
            "macro_f1": round(current["macro_f1"], 4),
            "by_category": current["by_category"],
            "by_conversation": current["by_conversation"],
        },
        "delta_vs_base": build_delta_report(rows, preds, base_preds, "base_lower"),
        "delta_vs_reference": build_delta_report(
            rows, preds, reference_preds, "lora_mem_all_r4_ep3"
        ),
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report["current"], indent=2, ensure_ascii=False))
    if report["delta_vs_base"]:
        print(
            f"Delta vs base_lower: {report['delta_vs_base']['overall_delta_f1']:+.4f}"
        )
    if report["delta_vs_reference"]:
        print(
            "Delta vs lora_mem_all_r4_ep3: "
            f"{report['delta_vs_reference']['overall_delta_f1']:+.4f}"
        )
    print(f"Saved analysis to {args.output}")


if __name__ == "__main__":
    main()
