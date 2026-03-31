#!/usr/bin/env python3
"""
Comprehensive results analysis for the LoRA-Mem paper.
Run after experiments complete to get formatted tables.
"""
import json
from collections import Counter
from pathlib import Path

def f1_score(p, r):
    """Counter-based token-level F1."""
    pt, rt = str(p).lower().split(), str(r).lower().split()
    if not pt or not rt: return 0.0
    common = Counter(pt) & Counter(rt)
    n = sum(common.values())
    if n == 0: return 0.0
    return 2*n/len(pt)*n/len(rt)/(n/len(pt)+n/len(rt))

def load_preds(path):
    p = Path(path)
    if not p.exists(): return None
    return [json.loads(l) for l in p.open()]

def compute_metrics(preds, cats=None):
    """Compute micro F1 and per-category F1."""
    if not preds: return None
    if cats is None: cats = {1, 2, 3, 4}
    micro = sum(f1_score(p['prediction'], p['reference']) for p in preds) / len(preds)
    cat_f1s = {}
    for c in sorted(cats):
        cp = [p for p in preds if p.get('category') == c]
        cat_f1s[c] = sum(f1_score(p['prediction'], p['reference']) for p in cp) / len(cp) if cp else 0.0
    macro = sum(cat_f1s.values()) / len(cat_f1s)
    return {"micro": micro, "macro": macro, "by_cat": cat_f1s, "n": len(preds)}

CAT_NAMES = {1: "MultiHop", 2: "Temporal", 3: "OpenDom", 4: "SingleHop"}


def print_row(name, m, width=45):
    if m is None:
        print(f"  {name:<{width}} N/A")
        return
    cats = m['by_cat']
    print(f"  {name:<{width}} "
          f"{m['micro']*100:>6.2f}%  "
          f"{m['macro']*100:>6.2f}%  "
          f"{cats.get(1,0)*100:>6.2f}%  "
          f"{cats.get(2,0)*100:>6.2f}%  "
          f"{cats.get(3,0)*100:>6.2f}%  "
          f"{cats.get(4,0)*100:>6.2f}%")


def header(width=45):
    print(f"  {'System':<{width}} "
          f"{'Micro':>7}  {'Macro':>7}  {'MHop':>7}  {'Temp':>7}  {'Open':>7}  {'SHop':>7}")
    print("  " + "-" * (width + 56))


print("=" * 120)
print("LoRA-Mem: Complete Results Analysis")
print("=" * 120)

# 1. Baselines
print("\n## 1. BASELINES")
header()
print_row("Base (no context)", compute_metrics(load_preds("outputs/base_lower/eval_preds.jsonl")))
print_row("Oracle (with context, session)", compute_metrics(load_preds("outputs/base_upper/eval_preds.jsonl")))

# A-mem (recompute with our metric)
amem_path = "relative_work/A-mem/A-mem/results_qwen1.5b_t0.json"
if Path(amem_path).exists():
    amem_data = json.load(open(amem_path))
    amem_preds = [{"prediction": r["prediction"], "reference": r["reference"], "category": r["category"]}
                  for r in amem_data["individual_results"] if r["category"] != 5]
    print_row("A-Mem* (RAG, our metric)", compute_metrics(amem_preds))

# 2. LM-chunk (all-conv)
print("\n## 2. LM-CHUNK (All Conversations)")
header()
for r in [4, 8, 16]:
    for ep in [1, 3, 5]:
        p = load_preds(f"outputs/lora_mem_all/r{r}_ep{ep}/eval_preds.jsonl")
        if p: print_row(f"LM-chunk r={r} ep={ep}", compute_metrics(p))

# LM-chunk with context (alignment damage)
p = load_preds("outputs/exp_b_memorization/eval_with_context_preds.jsonl")
if p: print_row("LM-chunk r=4,ep=3 WITH context", compute_metrics(p))

# 3. LM-chunk per-conv
print("\n## 3. LM-CHUNK (Per-Conversation)")
header()
p = load_preds("outputs/lora_mem_conv/eval_preds.jsonl")
if p: print_row("LM-chunk per-conv r=8 (sess-bnd)", compute_metrics(p))
for r, ep in [(4, 3), (8, 3), (8, 10)]:
    p = load_preds(f"outputs/lora_mem_conv/r_{r}_ep_{ep}/eval_preds.jsonl")
    if p: print_row(f"LM-chunk per-conv r={r} ep={ep}", compute_metrics(p))

# 4. QA-SFT
print("\n## 4. QA-SFT (Experiment C)")
header()
for r in [4, 8, 16]:
    for ep in [3, 5, 10]:
        p = load_preds(f"outputs/exp_c_qa_sft/r{r}_ep{ep}/eval_preds.jsonl")
        if p:
            print_row(f"QA-SFT r={r} ep={ep} (no ctx)", compute_metrics(p))
            # With context
            pc = load_preds(f"outputs/exp_c_qa_sft/r{r}_ep{ep}/eval_ctx_preds.jsonl")
            if pc: print_row(f"QA-SFT r={r} ep={ep} (WITH ctx)", compute_metrics(pc))

# 5. Answer-Only SFT
print("\n## 5. ANSWER-ONLY SFT (Experiment E)")
header()
for r in [4, 8, 16]:
    for ep in [3, 5, 10]:
        p = load_preds(f"outputs/exp_e_answer_only_sft/r{r}_ep{ep}/eval_preds.jsonl")
        if p: print_row(f"Ans-Only r={r} ep={ep}", compute_metrics(p))

# 6. Hybrid
print("\n## 6. HYBRID (Experiment D)")
header()
for r in [4, 8, 16]:
    for ep in [3, 5]:
        p = load_preds(f"outputs/exp_d_hybrid/r{r}_ep{ep}/eval_preds.jsonl")
        if p: print_row(f"Hybrid r={r} ep={ep}", compute_metrics(p))

# 7. Per-Conv QA-SFT
print("\n## 7. PER-CONV QA-SFT (Experiment F)")
header()
for r in [4, 8]:
    for ep in [3, 5]:
        p = load_preds(f"outputs/exp_f_per_conv/r{r}_ep{ep}/combined_eval_preds.jsonl")
        if p: print_row(f"Per-Conv QA-SFT r={r} ep={ep}", compute_metrics(p))

# 8. Key comparisons
print("\n## 8. KEY COMPARISONS (2x2 TABLE)")
print()
print("Training Format vs Inference Context:")
print()
print(f"  {'':35s} | No Context | With Context")
print(f"  {'-'*60}")

base_no_ctx = compute_metrics(load_preds("outputs/base_lower/eval_preds.jsonl"))
base_ctx = compute_metrics(load_preds("outputs/base_upper/eval_preds.jsonl"))
lm_no_ctx = compute_metrics(load_preds("outputs/lora_mem_all/r4_ep3/eval_preds.jsonl"))
lm_ctx = compute_metrics(load_preds("outputs/exp_b_memorization/eval_with_context_preds.jsonl"))
qa_no_ctx = compute_metrics(load_preds("outputs/exp_c_qa_sft/r4_ep3/eval_preds.jsonl"))
qa_ctx = compute_metrics(load_preds("outputs/exp_c_qa_sft/r4_ep3/eval_ctx_preds.jsonl"))

def fmt(m):
    return f"{m['micro']*100:.2f}%" if m else "N/A"

print(f"  {'Base (no training)':<35s} | {fmt(base_no_ctx):>10} | {fmt(base_ctx):>12}")
print(f"  {'LM-chunk r=4,ep=3':<35s} | {fmt(lm_no_ctx):>10} | {fmt(lm_ctx):>12}")
print(f"  {'QA-SFT r=4,ep=3':<35s} | {fmt(qa_no_ctx):>10} | {fmt(qa_ctx):>12}")

