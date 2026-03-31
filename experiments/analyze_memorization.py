#!/usr/bin/env python3
"""
Analyze memorization experiment results.
Compares:
  - No-context QA (LoRA memory only)
  - With-context QA (LoRA + retrieval - upper bound for this adapter)
  - Snippet recall (raw verbatim memorization)
  - Base model snippet recall (control)
"""
import argparse
import json
from collections import Counter


def f1_score(prediction: str, reference: str) -> float:
    from collections import Counter as C
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = C(pred_tokens) & C(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def load_preds(path):
    return [json.loads(l) for l in open(path)]


def analyze_preds(preds, label):
    cat_map = {1: "MultiHop", 2: "Temporal", 3: "OpenDom", 4: "SingleHop"}
    overall_f1 = sum(f1_score(p["prediction"], p["reference"]) for p in preds) / len(preds)
    by_cat = {}
    for p in preds:
        cat = cat_map.get(p.get("category"), "Unknown")
        by_cat.setdefault(cat, []).append(f1_score(p["prediction"], p["reference"]))
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"  Overall F1: {overall_f1:.4f} ({overall_f1*100:.2f}%)")
    for cat, scores in sorted(by_cat.items()):
        print(f"  {cat}: {sum(scores)/len(scores)*100:.2f}% (n={len(scores)})")
    return {"label": label, "overall_f1": round(overall_f1, 4),
            "by_category": {k: round(sum(v)/len(v), 4) for k, v in by_cat.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_all", required=True)
    parser.add_argument("--eval_ctx", required=False, default=None)
    parser.add_argument("--snippet_recall", required=False, default=None)
    parser.add_argument("--base_snippet_recall", required=False, default=None)
    parser.add_argument("--output", default="memorization_analysis.json")
    args = parser.parse_args()

    analysis = {}

    preds_all = load_preds(args.eval_all)
    analysis["no_context"] = analyze_preds(preds_all, "LoRA-Mem (no context)")

    if args.eval_ctx:
        import os
        if os.path.exists(args.eval_ctx):
            preds_ctx = load_preds(args.eval_ctx)
            analysis["with_context"] = analyze_preds(preds_ctx, "LoRA-Mem (WITH context, adapter upper bound)")

    if args.snippet_recall:
        import os
        if os.path.exists(args.snippet_recall):
            with open(args.snippet_recall) as f:
                sr = json.load(f)
            print(f"\n{'='*50}")
            print(f"  Snippet Recall (verbatim memorization test)")
            print(f"  F1: {sr['overall_f1']:.4f}  BLEU: {sr['overall_bleu1']:.4f}")
            print(f"  By conv: {sr['by_conv_f1']}")
            analysis["snippet_recall"] = {"overall_f1": sr["overall_f1"],
                                           "overall_bleu1": sr["overall_bleu1"],
                                           "by_conv": sr["by_conv_f1"]}

    if args.base_snippet_recall:
        import os
        if os.path.exists(args.base_snippet_recall):
            with open(args.base_snippet_recall) as f:
                bsr = json.load(f)
            print(f"\n{'='*50}")
            print(f"  BASE Snippet Recall (no adapter, control)")
            print(f"  F1: {bsr['overall_f1']:.4f}  BLEU: {bsr['overall_bleu1']:.4f}")
            analysis["base_snippet_recall"] = {"overall_f1": bsr["overall_f1"]}

    # Key diagnosis
    print(f"\n{'='*50}")
    print("  DIAGNOSIS SUMMARY")
    if "no_context" in analysis and "with_context" in analysis:
        gap = analysis["with_context"]["overall_f1"] - analysis["no_context"]["overall_f1"]
        print(f"  Context gap (retrieval benefit): +{gap:.4f} ({gap*100:.2f} pts)")
        print(f"  -> Large gap means: retrieval/alignment is bottleneck, not memorization")
    if "snippet_recall" in analysis:
        recall_f1 = analysis["snippet_recall"]["overall_f1"]
        if recall_f1 > 0.3:
            print(f"  Snippet recall F1={recall_f1:.3f} -> LoRA DID memorize text verbatim!")
            print(f"  -> Problem is retrieval/alignment at inference time")
        elif recall_f1 > 0.1:
            print(f"  Snippet recall F1={recall_f1:.3f} -> Partial memorization")
        else:
            print(f"  Snippet recall F1={recall_f1:.3f} -> LoRA did NOT memorize text")
            print(f"  -> Fundamental capacity failure")
    print(f"{'='*50}\n")

    with open(args.output, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Analysis saved to {args.output}")


if __name__ == "__main__":
    main()
