#!/usr/bin/env python3
"""
Oracle Gap Analysis.

Compares oracle (full_context) vs student (self-distill r=4) predictions
to understand where the teacher-student gap goes.

Analysis:
  1. Token overlap: where oracle gets it right and student doesn't
  2. Breakdown by category: which categories drive the gap
  3. Answer-length distribution of gap cases
  4. Common failure patterns

Usage:
    python3 experiments/oracle_gap_analysis.py
    # or with specific files:
    python3 experiments/oracle_gap_analysis.py \
        --oracle outputs/base_upper/eval_preds.jsonl \
        --student outputs/exp_self_distill/r4_ep3/eval_preds.jsonl
"""
import argparse
import json
from collections import Counter, defaultdict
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", default="outputs/base_upper/eval_preds.jsonl")
    parser.add_argument("--student", default="outputs/exp_self_distill/r4_ep3/eval_preds.jsonl")
    parser.add_argument("--hybrid", default="outputs/exp_hybrid_memory/r4_ep2_3/eval_preds.jsonl")
    parser.add_argument("--baseline", default="outputs/base_lower/eval_preds.jsonl")
    parser.add_argument("--output_json", default="outputs/oracle_gap_analysis.json")
    args = parser.parse_args()

    oracle_preds = load_preds(args.oracle)
    student_preds = load_preds(args.student)
    hybrid_preds = load_preds(args.hybrid)
    baseline_preds = load_preds(args.baseline)

    assert len(oracle_preds) == len(student_preds) == len(hybrid_preds) == len(baseline_preds), \
        f"Prediction counts differ: oracle={len(oracle_preds)}, student={len(student_preds)}"

    # ─── Per-sample analysis ─────────────────────────────────────────────────
    gap_rows = []          # oracle wins but student loses
    student_wins = []      # student wins but oracle loses (rare)
    both_correct = []      # both correct
    both_wrong = []        # both wrong
    cat_gap = defaultdict(list)   # gap per category
    cat_oracle = defaultdict(list)
    cat_student = defaultdict(list)
    cat_hybrid = defaultdict(list)
    cat_baseline = defaultdict(list)

    THRESHOLD = 0.3   # F1 > 0.3 → "correct"

    for o, s, h, b in zip(oracle_preds, student_preds, hybrid_preds, baseline_preds):
        ref = o["reference"]
        cat = o.get("category", 0)

        o_f1 = f1(o["prediction"], ref)
        s_f1 = f1(s["prediction"], ref)
        h_f1 = f1(h["prediction"], ref)
        b_f1 = f1(b["prediction"], ref)

        cat_oracle[cat].append(o_f1)
        cat_student[cat].append(s_f1)
        cat_hybrid[cat].append(h_f1)
        cat_baseline[cat].append(b_f1)
        cat_gap[cat].append(o_f1 - s_f1)

        o_correct = o_f1 >= THRESHOLD
        s_correct = s_f1 >= THRESHOLD

        rec = {
            "question": o["question"],
            "reference": ref,
            "oracle_pred": o["prediction"],
            "student_pred": s["prediction"],
            "hybrid_pred": h["prediction"],
            "oracle_f1": o_f1,
            "student_f1": s_f1,
            "hybrid_f1": h_f1,
            "baseline_f1": b_f1,
            "gap": o_f1 - s_f1,
            "category": cat,
            "ref_len": len(ref.split()),
        }

        if o_correct and not s_correct:
            gap_rows.append(rec)
        elif s_correct and not o_correct:
            student_wins.append(rec)
        elif o_correct and s_correct:
            both_correct.append(rec)
        else:
            both_wrong.append(rec)

    total = len(oracle_preds)
    print(f"\n=== Oracle–Student Gap Analysis ===")
    print(f"Total samples: {total}")
    print(f"")
    print(f"Oracle only correct  (gap cases): {len(gap_rows):5d} ({len(gap_rows)/total*100:.1f}%)")
    print(f"Student only correct (wins):      {len(student_wins):5d} ({len(student_wins)/total*100:.1f}%)")
    print(f"Both correct:                     {len(both_correct):5d} ({len(both_correct)/total*100:.1f}%)")
    print(f"Both wrong:                       {len(both_wrong):5d} ({len(both_wrong)/total*100:.1f}%)")

    print(f"\n=== Per-Category F1 Breakdown ===")
    print(f"{'Category':<15} {'Baseline':>10} {'Student':>10} {'Hybrid':>10} {'Oracle':>10} {'Gap(O-S)':>10}")
    print("-" * 67)
    for cat in sorted(cat_oracle.keys()):
        name = CAT_NAMES.get(cat, f"Cat{cat}")
        b_avg = sum(cat_baseline[cat]) / len(cat_baseline[cat]) * 100
        s_avg = sum(cat_student[cat]) / len(cat_student[cat]) * 100
        h_avg = sum(cat_hybrid[cat]) / len(cat_hybrid[cat]) * 100
        o_avg = sum(cat_oracle[cat]) / len(cat_oracle[cat]) * 100
        gap_avg = sum(cat_gap[cat]) / len(cat_gap[cat]) * 100
        print(f"{name:<15} {b_avg:>9.2f}% {s_avg:>9.2f}% {h_avg:>9.2f}% {o_avg:>9.2f}% {gap_avg:>9.2f}pp")

    all_baseline = [s for ss in cat_baseline.values() for s in ss]
    all_student = [s for ss in cat_student.values() for s in ss]
    all_hybrid = [s for ss in cat_hybrid.values() for s in ss]
    all_oracle = [s for ss in cat_oracle.values() for s in ss]
    print(f"{'OVERALL':<15} {sum(all_baseline)/len(all_baseline)*100:>9.2f}% "
          f"{sum(all_student)/len(all_student)*100:>9.2f}% "
          f"{sum(all_hybrid)/len(all_hybrid)*100:>9.2f}% "
          f"{sum(all_oracle)/len(all_oracle)*100:>9.2f}% "
          f"{(sum(all_oracle)-sum(all_student))/len(all_oracle)*100:>9.2f}pp")

    print(f"\n=== Gap Distribution by Category ===")
    total_gap_pp = sum(sum(cat_gap[c]) for c in cat_gap)
    for cat in sorted(cat_gap.keys()):
        name = CAT_NAMES.get(cat, f"Cat{cat}")
        cat_total_gap = sum(cat_gap[cat])
        pct_of_total = cat_total_gap / total_gap_pp * 100 if total_gap_pp != 0 else 0
        print(f"  {name:<12}: {cat_total_gap*100:>7.2f}pp total gap, "
              f"{pct_of_total:.1f}% of overall gap")

    print(f"\n=== Gap Cases by Answer Length ===")
    length_buckets = defaultdict(list)
    for rec in gap_rows:
        bkt = min(rec["ref_len"] // 3, 5)  # 0-2, 3-5, 6-8, 9-11, 12-14, 15+
        length_buckets[bkt].append(rec["gap"])
    bucket_labels = ["1-2 words", "3-5 words", "6-8 words", "9-11 words", "12-14 words", "15+ words"]
    for bkt in sorted(length_buckets.keys()):
        gaps = length_buckets[bkt]
        lbl = bucket_labels[bkt] if bkt < len(bucket_labels) else f"{bkt*3}+"
        print(f"  {lbl:<15}: {len(gaps)} gap cases, mean gap {sum(gaps)/len(gaps)*100:.2f}pp")

    print(f"\n=== Top-10 Largest Gap Cases (Oracle wins big) ===")
    top_gaps = sorted(gap_rows, key=lambda x: x["gap"], reverse=True)[:10]
    for i, rec in enumerate(top_gaps):
        cat = CAT_NAMES.get(rec["category"], f"Cat{rec['category']}")
        print(f"\n  [{i+1}] Gap={rec['gap']*100:.1f}pp | Cat={cat}")
        print(f"       Q: {rec['question'][:80]}")
        print(f"       Ref:     {rec['reference'][:60]}")
        print(f"       Oracle:  {rec['oracle_pred'][:60]}")
        print(f"       Student: {rec['student_pred'][:60]}")

    print(f"\n=== Student Wins (where student > oracle) ===")
    top_wins = sorted(student_wins, key=lambda x: abs(x["student_f1"] - x["oracle_f1"]), reverse=True)[:5]
    for i, rec in enumerate(top_wins):
        cat = CAT_NAMES.get(rec["category"], f"Cat{rec['category']}")
        print(f"\n  [{i+1}] Δ={abs(rec['student_f1']-rec['oracle_f1'])*100:.1f}pp | Cat={cat}")
        print(f"       Q: {rec['question'][:80]}")
        print(f"       Ref:     {rec['reference'][:60]}")
        print(f"       Oracle:  {rec['oracle_pred'][:60]}")
        print(f"       Student: {rec['student_pred'][:60]}")

    # ─── Save JSON ───────────────────────────────────────────────────────────
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "total": total,
        "oracle_only_correct": len(gap_rows),
        "student_only_correct": len(student_wins),
        "both_correct": len(both_correct),
        "both_wrong": len(both_wrong),
        "per_category": {
            CAT_NAMES.get(c, f"cat{c}"): {
                "baseline_f1": sum(cat_baseline[c]) / len(cat_baseline[c]),
                "student_f1": sum(cat_student[c]) / len(cat_student[c]),
                "hybrid_f1": sum(cat_hybrid[c]) / len(cat_hybrid[c]),
                "oracle_f1": sum(cat_oracle[c]) / len(cat_oracle[c]),
                "mean_gap": sum(cat_gap[c]) / len(cat_gap[c]),
                "n": len(cat_oracle[c]),
            }
            for c in sorted(cat_oracle.keys())
        },
        "top_gap_examples": top_gaps[:5],
    }
    with open(args.output_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved analysis to {args.output_json}")


if __name__ == "__main__":
    main()
