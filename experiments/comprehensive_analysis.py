#!/usr/bin/env python3
"""
Comprehensive analysis of all experiments for paper writing.
Run after all experiments complete.
"""
import json
import os
from pathlib import Path


def f1_score(prediction, reference):
    from collections import Counter
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def load_preds(path):
    if not os.path.exists(path):
        return None
    return [json.loads(l) for l in open(path)]


def avg_f1(preds, cat=None):
    if preds is None:
        return None
    filtered = [p for p in preds if cat is None or p.get('category') == cat]
    if not filtered:
        return None
    return sum(f1_score(p['prediction'], p['reference']) for p in filtered) / len(filtered)


def print_table(rows, headers):
    col_w = [max(len(h), max(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:{w}}}" for w in col_w)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in col_w))
    for row in rows:
        print(fmt.format(*[str(x) for x in row]))


def main():
    cat_map = {1: "Multi", 2: "Temp", 3: "Open", 4: "Single"}

    print("="*70)
    print("COMPREHENSIVE RESULTS ANALYSIS")
    print("="*70)

    # Baselines
    base_lower = load_preds("outputs/base_lower/eval_preds.jsonl")
    base_upper = load_preds("outputs/base_upper/eval_preds.jsonl")

    print("\n## BASELINES")
    if base_lower:
        print(f"Base (no context):   F1={avg_f1(base_lower)*100:.2f}%")
        for cid, name in sorted(cat_map.items()):
            print(f"  {name}: {avg_f1(base_lower, cid)*100:.2f}%")
    if base_upper:
        print(f"Base (with context): F1={avg_f1(base_upper)*100:.2f}%")
        for cid, name in sorted(cat_map.items()):
            print(f"  {name}: {avg_f1(base_upper, cid)*100:.2f}%")

    print("\n## EXPERIMENT A: LoRA-Mem-All (LM-chunk, sweep)")
    sweep = json.load(open("outputs/lora_mem_all/sweep_results.json"))
    rows = []
    for r in sweep:
        rows.append([
            f"r={r['lora_r']},ep={r['epochs']}",
            f"{r['overall_f1']*100:.2f}%",
            f"{r['overall_bleu1']*100:.2f}%",
        ])
    print_table(rows, ["Config", "F1", "BLEU"])

    print("\n## EXPERIMENT B: Memorization Diagnosis")
    # LoRA adapter with context
    lora_with_ctx = load_preds("outputs/exp_b_memorization/eval_with_context_preds.jsonl")
    lora_no_ctx = load_preds("outputs/lora_mem_all/r4_ep3/eval_preds.jsonl")
    if lora_with_ctx and lora_no_ctx:
        print(f"LoRA (r=4,ep=3) no context:   F1={avg_f1(lora_no_ctx)*100:.2f}%")
        print(f"LoRA (r=4,ep=3) WITH context: F1={avg_f1(lora_with_ctx)*100:.2f}%")
        print(f"*** LoRA breaks instruction following by {(avg_f1(base_upper)-avg_f1(lora_with_ctx))*100:.2f} pts ***")

    # Snippet recall
    if os.path.exists("outputs/exp_b_memorization/snippet_recall_adapter.json"):
        sr = json.load(open("outputs/exp_b_memorization/snippet_recall_adapter.json"))
        sr_base = json.load(open("outputs/exp_b_memorization/snippet_recall_base.json"))
        print(f"Snippet recall - Base: F1={sr_base['overall_f1']*100:.1f}%")
        print(f"Snippet recall - LoRA: F1={sr['overall_f1']*100:.1f}% (+{(sr['overall_f1']-sr_base['overall_f1'])*100:.1f}%)")
        print(f"  -> LoRA DOES memorize text (+{(sr['overall_f1']-sr_base['overall_f1'])/sr_base['overall_f1']*100:.0f}% relative)")
        print(f"  -> But QA inference can't access it (alignment damage)")

    print("\n## EXPERIMENT C: QA-SFT (key fix)")
    results_path = "outputs/exp_c_qa_sft/results.json"
    if os.path.exists(results_path):
        qa_sft = json.load(open(results_path))
        lm_chunk_map = {(r['lora_r'], r['epochs']): r for r in sweep}
        rows = []
        for r in qa_sft:
            key = (r['lora_r'], r['epochs'])
            lm = lm_chunk_map.get(key)
            delta = (r['overall_f1'] - lm['overall_f1'])*100 if lm else None
            rows.append([
                f"r={r['lora_r']},ep={r['epochs']}",
                f"{r['overall_f1']*100:.2f}%",
                f"{lm['overall_f1']*100:.2f}%" if lm else "N/A",
                f"{delta:+.2f}%" if delta is not None else "N/A",
            ])
        print_table(rows, ["Config", "QA-SFT F1", "LM-chunk F1", "Delta"])
    else:
        print("  (not yet complete)")

    print("\n## EXPERIMENT D: Hybrid Training")
    results_path = "outputs/exp_d_hybrid/results.json"
    if os.path.exists(results_path):
        hybrid = json.load(open(results_path))
        rows = []
        for r in hybrid:
            rows.append([f"r={r['lora_r']},ep={r['epochs']}", f"{r['overall_f1']*100:.2f}%"])
        print_table(rows, ["Config", "Hybrid F1"])
    else:
        print("  (not yet complete)")

    print("\n## SUMMARY TABLE (for paper)")
    print()
    all_results = []
    all_results.append(("Base (no context)", avg_f1(base_lower)*100 if base_lower else None, "lower bound"))
    all_results.append(("Base (with context)", avg_f1(base_upper)*100 if base_upper else None, "upper bound"))

    # Best LM-chunk
    best_lm = max(sweep, key=lambda x: x['overall_f1'])
    all_results.append((f"LoRA-Mem-All best (r={best_lm['lora_r']},ep={best_lm['epochs']})",
                        best_lm['overall_f1']*100, "LM-chunk"))

    if os.path.exists("outputs/exp_c_qa_sft/results.json"):
        qa_sft = json.load(open("outputs/exp_c_qa_sft/results.json"))
        best_qa = max(qa_sft, key=lambda x: x['overall_f1'])
        all_results.append((f"QA-SFT best (r={best_qa['lora_r']},ep={best_qa['epochs']})",
                            best_qa['overall_f1']*100, "fix train-inference mismatch"))

    if os.path.exists("outputs/exp_d_hybrid/results.json"):
        hybrid = json.load(open("outputs/exp_d_hybrid/results.json"))
        best_h = max(hybrid, key=lambda x: x['overall_f1'])
        all_results.append((f"Hybrid best (r={best_h['lora_r']},ep={best_h['epochs']})",
                            best_h['overall_f1']*100, "LM+QA"))

    for name, f1, note in all_results:
        if f1:
            print(f"  {name:45s}: {f1:.2f}%  [{note}]")


if __name__ == "__main__":
    main()
