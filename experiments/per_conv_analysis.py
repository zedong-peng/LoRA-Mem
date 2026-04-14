#!/usr/bin/env python3
"""
Per-conversation F1 breakdown.

Groups predictions by conversation ID and computes per-conversation F1
for multiple methods: no_context, LM-chunk, Self-Distill r=4, Hybrid r=4, full_context.
Outputs a summary table to stdout and saves a CSV.

Usage:
    python3 experiments/per_conv_analysis.py
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo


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


# ─── Build question → conv_id map ─────────────────────────────────────────────
def build_q2conv(dataset_path: str) -> dict:
    """Return a dict: question_text → conv_id.
    For duplicate questions that span multiple conversations, keep the first occurrence.
    """
    rows = load_locomo(dataset_path, skip_adversarial=True)
    q2conv = {}
    for r in rows:
        if r["question"] not in q2conv:
            q2conv[r["question"]] = r["conv_id"]
    return q2conv


# ─── Load predictions ─────────────────────────────────────────────────────────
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


# ─── Per-conversation F1 ──────────────────────────────────────────────────────
def per_conv_f1(preds: list, q2conv: dict) -> dict:
    """Returns {conv_id: mean_f1}."""
    by_conv = defaultdict(list)
    unmapped = 0
    for row in preds:
        q = row.get("question", "")
        cid = q2conv.get(q)
        if cid is None:
            unmapped += 1
            continue
        score = f1(row.get("prediction", ""), row.get("reference", ""))
        by_conv[cid].append(score)
    if unmapped:
        print(f"  Warning: {unmapped} predictions had no conv_id mapping", file=sys.stderr)
    return {cid: sum(scores) / len(scores) for cid, scores in by_conv.items() if scores}


# ─── Main ─────────────────────────────────────────────────────────────────────
METHODS = [
    ("no_context",     "outputs/base_lower/eval_preds.jsonl"),
    ("LM-chunk r=4",   "outputs/lora_mem_all/r4_ep3/eval_preds.jsonl"),
    ("Self-Distill r=4", "outputs/exp_self_distill/r4_ep3/eval_preds.jsonl"),
    ("Hybrid r=4",     "outputs/exp_hybrid_memory/r4_ep2_3/eval_preds.jsonl"),
    ("full_context",   "outputs/base_upper/eval_preds.jsonl"),
]

DATASET = "relative_work/LOCOMO/locomo/data/locomo10.json"
OUTPUT_CSV = "outputs/per_conv_f1.csv"


def main():
    print("Building question → conv_id map …")
    q2conv = build_q2conv(DATASET)
    print(f"Mapped {len(q2conv)} unique questions across 10 conversations")

    results = {}   # method_name → {conv_id: f1}
    overall = {}   # method_name → overall_f1

    for method, path in METHODS:
        if not Path(path).exists():
            print(f"  SKIP (not found): {path}")
            continue
        preds = load_preds(path)
        conv_f1 = per_conv_f1(preds, q2conv)
        results[method] = conv_f1
        all_scores = [s for ss in conv_f1.values() for s in [ss]]  # already mean per conv
        # Recompute overall as micro-average over individual samples
        all_sample_scores = []
        for row in preds:
            all_sample_scores.append(f1(row.get("prediction", ""), row.get("reference", "")))
        overall[method] = sum(all_sample_scores) / len(all_sample_scores) if all_sample_scores else 0.0
        print(f"  Loaded: {method}  ({len(preds)} preds, overall {overall[method]*100:.2f}%)")

    # ─── Print table ─────────────────────────────────────────────────────────
    methods_found = [m for m, _ in METHODS if m in results]
    conv_ids = sorted(set().union(*[set(results[m].keys()) for m in methods_found]))

    col_w = 18
    header = f"{'Conv':>5} | " + " | ".join(f"{m[:col_w]:>{col_w}}" for m in methods_found)
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    table_rows = []
    for cid in conv_ids:
        row_vals = []
        for m in methods_found:
            val = results[m].get(cid, float("nan"))
            row_vals.append(val)
        row_str = f"{cid:>5} | " + " | ".join(
            f"{v*100:>{col_w}.2f}%" if not __import__('math').isnan(v) else f"{'—':>{col_w}}"
            for v in row_vals
        )
        print(row_str)
        table_rows.append([cid] + [f"{v*100:.4f}" for v in row_vals])

    # Overall row
    print(sep)
    overall_str = f"{'ALL':>5} | " + " | ".join(
        f"{overall.get(m, 0)*100:>{col_w}.2f}%" for m in methods_found
    )
    print(overall_str)
    print(sep)

    # ─── Save CSV ────────────────────────────────────────────────────────────
    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["conv_id"] + methods_found)
        for row in table_rows:
            writer.writerow(row)
        writer.writerow(["overall"] + [f"{overall.get(m, 0)*100:.4f}" for m in methods_found])

    print(f"\nSaved per-conversation CSV to {OUTPUT_CSV}")

    # ─── Variance / spread summary ────────────────────────────────────────────
    print("\n=== Per-Conversation Variance Summary ===")
    for m in methods_found:
        vals = [results[m].get(cid, 0) for cid in conv_ids]
        mn = min(vals) * 100
        mx = max(vals) * 100
        mean = sum(vals) / len(vals) * 100
        print(f"  {m:<25} min={mn:.2f}%  max={mx:.2f}%  mean={mean:.2f}%  spread={mx-mn:.2f}pp")


if __name__ == "__main__":
    main()
