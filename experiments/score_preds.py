#!/usr/bin/env python3
"""Compute per-category F1 from eval_preds.jsonl."""
import json
import sys
from collections import Counter, defaultdict

def f1(p, r):
    pt = str(p).lower().split()
    rt = str(r).lower().split()
    if not pt or not rt: return 0.0
    common = Counter(pt) & Counter(rt)
    n = sum(common.values())
    if n == 0: return 0.0
    return 2 * n / (len(pt) + len(rt))

CAT_NAMES = {1: "SingleHop", 2: "MultiHop", 3: "Temporal", 4: "OpenDom"}

def analyze(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                rows.append(json.loads(line))
            except:
                pass

    by_cat = defaultdict(list)
    for row in rows:
        score = f1(row.get("prediction", ""), row.get("reference", ""))
        by_cat[row.get("category", 0)].append(score)

    all_scores = [s for scores in by_cat.values() for s in scores]
    overall = sum(all_scores) / len(all_scores) if all_scores else 0

    print(f"File: {path}")
    print(f"Overall F1: {overall*100:.2f}% ({len(all_scores)} samples)")
    for cat in sorted(by_cat):
        scores = by_cat[cat]
        name = CAT_NAMES.get(cat, f"Cat{cat}")
        print(f"  {name} (cat{cat}): {sum(scores)/len(scores)*100:.2f}% ({len(scores)} samples)")
    print()

if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
