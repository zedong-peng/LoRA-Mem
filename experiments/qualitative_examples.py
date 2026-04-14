#!/usr/bin/env python3
"""
Qualitative output curation.

Parses existing eval_preds.jsonl from multiple methods and selects
representative examples in specific categories:
  1. LoRA win: Self-Distill/Hybrid clearly better than no_context
  2. LoRA fail (confabulation): LoRA confidently gives wrong answer
  3. All-fail: no method gets it right (hard questions)
  4. MultiHop fail: compositional questions that all methods miss
  5. Temporal win: questions where LoRA does well on time-anchored facts
  6. Oracle win: full_context is far better than all parametric methods

Output: formatted table suitable for the blog post.

Usage:
    python3 experiments/qualitative_examples.py
"""
import json
import random
from collections import Counter
from pathlib import Path


# ─── F1 helper ────────────────────────────────────────────────────────────────
def f1(pred: str, ref: str) -> float:
    pt = str(pred).lower().split()
    rt = str(ref).lower().split()
    if not pt or not rt:
        return 0.0
    common = Counter(pt) & Counter(rt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    return 2 * n / (len(pt) + len(rt))


CAT_NAMES = {1: "SingleHop", 2: "MultiHop", 3: "Temporal", 4: "OpenDom"}


def load_preds(path: str) -> list:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def main():
    random.seed(42)

    paths = {
        "no_context":    "outputs/base_lower/eval_preds.jsonl",
        "lm_chunk":      "outputs/lora_mem_all/r4_ep3/eval_preds.jsonl",
        "self_distill":  "outputs/exp_self_distill/r4_ep3/eval_preds.jsonl",
        "hybrid":        "outputs/exp_hybrid_memory/r4_ep2_3/eval_preds.jsonl",
        "full_context":  "outputs/base_upper/eval_preds.jsonl",
    }

    data = {name: load_preds(p) for name, p in paths.items() if Path(p).exists()}
    print(f"Loaded: {', '.join(data.keys())}")

    # Use self_distill as reference (all preds are aligned by row order)
    ref_name = "self_distill"
    ref_preds = data[ref_name]
    n = len(ref_preds)

    # Build unified rows
    rows = []
    for i in range(n):
        row = {
            "idx": i,
            "question": ref_preds[i]["question"],
            "reference": ref_preds[i]["reference"],
            "category": ref_preds[i].get("category", 0),
        }
        for name, preds in data.items():
            if i < len(preds):
                row[f"{name}_pred"] = preds[i].get("prediction", "")
                row[f"{name}_f1"] = f1(preds[i].get("prediction", ""), row["reference"])
        rows.append(row)

    # ─── Category selection ──────────────────────────────────────────────────

    def sel(rows, condition, max_n=3, sort_key=None, reverse=True):
        matches = [r for r in rows if condition(r)]
        if sort_key:
            matches = sorted(matches, key=sort_key, reverse=reverse)
        return matches[:max_n]

    # 1. LoRA win: self_distill significantly better than no_context, not just noise
    lora_wins = sel(
        rows,
        lambda r: (
            r.get("self_distill_f1", 0) > 0.3 and
            r.get("no_context_f1", 0) < 0.1 and
            r.get("self_distill_f1", 0) - r.get("no_context_f1", 0) > 0.25
        ),
        max_n=4,
        sort_key=lambda r: r.get("self_distill_f1", 0) - r.get("no_context_f1", 0),
    )

    # 2. LoRA confabulation: self_distill gives a confident wrong answer
    # (wrong = F1 < 0.1, but non-empty, reference has multiple words)
    lora_fails = sel(
        rows,
        lambda r: (
            r.get("self_distill_f1", 0) < 0.05 and
            r.get("no_context_f1", 0) < 0.1 and
            len(r.get("self_distill_pred", "").split()) >= 3 and
            len(r["reference"].split()) >= 2
        ),
        max_n=4,
        sort_key=lambda r: len(r.get("self_distill_pred", "").split()),
    )

    # 3. All-fail: no method gets it right (genuinely hard)
    all_fails = sel(
        rows,
        lambda r: all(r.get(f"{m}_f1", 0) < 0.1 for m in ["no_context", "self_distill", "hybrid", "full_context"]),
        max_n=3,
        sort_key=lambda r: r.get("full_context_f1", 0),
        reverse=False,
    )

    # 4. MultiHop fail: category 2, all methods struggle
    multihop_fails = sel(
        rows,
        lambda r: (
            r.get("category") == 2 and
            r.get("full_context_f1", 0) < 0.3 and
            r.get("hybrid_f1", 0) < 0.15
        ),
        max_n=3,
        sort_key=lambda r: r.get("full_context_f1", 0) - r.get("hybrid_f1", 0),
    )

    # 5. Temporal win: category 3, self_distill or hybrid does well
    temporal_wins = sel(
        rows,
        lambda r: (
            r.get("category") == 3 and
            r.get("self_distill_f1", 0) > 0.3 and
            r.get("no_context_f1", 0) < 0.15
        ),
        max_n=3,
        sort_key=lambda r: r.get("self_distill_f1", 0),
    )

    # 6. Oracle win: full_context clearly better, parametric memory fails
    oracle_wins = sel(
        rows,
        lambda r: (
            r.get("full_context_f1", 0) > 0.5 and
            r.get("hybrid_f1", 0) < 0.15 and
            r.get("category") == 4  # OpenDom where oracle excels
        ),
        max_n=3,
        sort_key=lambda r: r.get("full_context_f1", 0) - r.get("hybrid_f1", 0),
    )

    # ─── Print examples ──────────────────────────────────────────────────────
    sections = [
        ("LoRA Wins — Self-Distill Retrieves the Fact", lora_wins, "✅"),
        ("LoRA Confabulates — Confident Wrong Answers", lora_fails, "❌"),
        ("All Methods Fail — Genuinely Hard Questions", all_fails, "🤷"),
        ("MultiHop Failure — Compositional Reasoning Required", multihop_fails, "🔗"),
        ("Temporal Win — Time-Anchored Facts Encoded Well", temporal_wins, "📅"),
        ("Oracle Win — Context Window Matters for OpenDomain", oracle_wins, "📖"),
    ]

    all_examples = []

    for section_title, examples, icon in sections:
        print(f"\n{'='*70}")
        print(f"{icon} {section_title}")
        print(f"{'='*70}")

        if not examples:
            print("  (no examples meeting criteria)")
            continue

        for j, ex in enumerate(examples):
            cat_name = CAT_NAMES.get(ex["category"], f"Cat{ex['category']}")
            print(f"\n  Example {j+1} [{cat_name}]")
            print(f"  Q:  {ex['question']}")
            print(f"  Ref: {ex['reference']}")

            for method in ["no_context", "self_distill", "hybrid", "full_context"]:
                pred = ex.get(f"{method}_pred", "(n/a)")
                score = ex.get(f"{method}_f1", 0)
                bar = "█" * int(score * 20)
                print(f"  {method:<15}: {pred[:60]:<60} F1={score:.2f} {bar}")

            all_examples.append({
                "section": section_title,
                "icon": icon,
                "category": cat_name,
                "question": ex["question"],
                "reference": ex["reference"],
                "no_context": ex.get("no_context_pred", ""),
                "self_distill": ex.get("self_distill_pred", ""),
                "hybrid": ex.get("hybrid_pred", ""),
                "full_context": ex.get("full_context_pred", ""),
                "no_context_f1": ex.get("no_context_f1", 0),
                "self_distill_f1": ex.get("self_distill_f1", 0),
                "hybrid_f1": ex.get("hybrid_f1", 0),
                "full_context_f1": ex.get("full_context_f1", 0),
            })

    # ─── Save JSON ───────────────────────────────────────────────────────────
    output_path = "outputs/qualitative_examples.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_examples, f, indent=2, ensure_ascii=False)
    print(f"\n\nSaved {len(all_examples)} qualitative examples to {output_path}")

    # ─── Markdown table snippet ───────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("MARKDOWN TABLE SNIPPETS FOR BLOG POST")
    print(f"{'='*70}")

    for section_title, examples, icon in sections:
        if not examples:
            continue
        print(f"\n### {icon} {section_title}\n")
        print("| Question | Reference | no_context | Self-Distill | Hybrid | full_context |")
        print("|----------|-----------|------------|--------------|--------|--------------|")
        for ex in examples[:2]:  # Keep blog post concise
            q = ex["question"][:50].replace("|", "\\|")
            ref = ex["reference"][:30].replace("|", "\\|")
            nc = ex.get("no_context_pred", "")[:25].replace("|", "\\|")
            sd = ex.get("self_distill_pred", "")[:25].replace("|", "\\|")
            hy = ex.get("hybrid_pred", "")[:25].replace("|", "\\|")
            fc = ex.get("full_context_pred", "")[:25].replace("|", "\\|")
            print(f"| {q} | {ref} | {nc} | {sd} | {hy} | {fc} |")


if __name__ == "__main__":
    main()
