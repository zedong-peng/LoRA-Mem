#!/usr/bin/env python3
"""
Final Analysis Script for LoRA-Mem experiments.
Generates comprehensive results tables for paper.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lora_mem import f1_score

CAT_MAP = {1: 'SingleHop', 2: 'MultiHop', 3: 'Temporal', 4: 'OpenDom'}
CAT_NAMES = ['SingleHop', 'MultiHop', 'Temporal', 'OpenDom']


def analyze_preds(preds_file):
    """Compute micro-F1 per category from predictions file."""
    if not os.path.exists(preds_file):
        return None
    preds = [json.loads(l) for l in open(preds_file)]
    if not preds:
        return None

    scores = [f1_score(p['prediction'], p['reference']) for p in preds]
    micro = sum(scores) / len(scores)

    by_cat = {}
    for cat_id, cat_name in CAT_MAP.items():
        cp = [p for p in preds if p['category'] == cat_id]
        if cp:
            cs = [f1_score(p['prediction'], p['reference']) for p in cp]
            by_cat[cat_name] = (len(cp), sum(cs) / len(cs))

    # Macro F1 (unweighted average of categories)
    macro = sum(by_cat[c][1] for c in CAT_NAMES if c in by_cat) / len(
        [c for c in CAT_NAMES if c in by_cat]
    )

    return {'micro': micro, 'macro': macro, 'by_cat': by_cat, 'n': len(preds)}


def print_table(results_dict, title="Results"):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")
    header = f"{'Method':28s} {'Micro':8s} {'Macro':8s} {'SH':8s} {'MH':8s} {'Temp':8s} {'OD':8s}"
    print(header)
    print('-' * 80)
    for name, data in results_dict.items():
        if data is None:
            print(f"{name:28s} {'N/A':>8s}")
            continue
        bc = data['by_cat']
        sh = bc.get('SingleHop', (0, 0))[1]
        mh = bc.get('MultiHop', (0, 0))[1]
        te = bc.get('Temporal', (0, 0))[1]
        od = bc.get('OpenDom', (0, 0))[1]
        print(f"{name:28s} {data['micro']:.4f}   {data['macro']:.4f}   "
              f"{sh:.4f}   {mh:.4f}   {te:.4f}   {od:.4f}")


def main():
    base_dir = 'outputs'
    results = {}

    # ── Baselines ──
    results['No-Context (base)'] = analyze_preds(f'{base_dir}/base_lower/eval_preds.jsonl')
    results['Full-Context (oracle)'] = analyze_preds(f'{base_dir}/base_upper/eval_preds.jsonl')
    results['Conv-Context'] = analyze_preds(f'{base_dir}/base_upper_conv/eval_preds.jsonl')

    print_table({k: v for k, v in results.items() if v}, "Baselines")

    # ── LM-chunk (all conv) ──
    lm_results = {}
    for r in [4, 8, 16]:
        for ep in [1, 3, 5]:
            tag = f'r{r}_ep{ep}'
            data = analyze_preds(f'{base_dir}/lora_mem_all/{tag}/eval_preds.jsonl')
            if data:
                lm_results[f'LM-chunk {tag}'] = data

    print_table(lm_results, "LM-chunk Training (all conversations)")

    # Best LM-chunk
    if lm_results:
        best_lm = max(lm_results.items(), key=lambda x: x[1]['micro'])
        print(f"\n  Best LM-chunk: {best_lm[0]} -> micro={best_lm[1]['micro']:.4f}")

    # ── CT-LM (Chat-Template LM, exp_c) ──
    ct_results = {}
    for r in [4, 8, 16]:
        for ep in [3, 5, 10]:
            tag = f'r{r}_ep{ep}'
            data = analyze_preds(f'{base_dir}/exp_c_qa_sft/{tag}/eval_preds.jsonl')
            if data:
                ct_results[f'CT-LM {tag}'] = data

    if ct_results:
        print_table(ct_results, "CT-LM (Chat-Template LM, RIGHT truncation, exp_c)")

    # ── Correct QA-SFT (exp_g) ──
    qa_results = {}
    for r in [4, 8, 16]:
        for ep in [3, 5, 10]:
            tag = f'r{r}_ep{ep}'
            data = analyze_preds(f'{base_dir}/exp_g_correct_qa_sft/{tag}/eval_preds.jsonl')
            if data:
                qa_results[f'Correct QA-SFT {tag}'] = data

    if qa_results:
        print_table(qa_results, "Correct QA-SFT (LEFT truncation, exp_g)")
        best_qa = max(qa_results.items(), key=lambda x: x[1]['micro'])
        print(f"\n  Best Correct QA-SFT: {best_qa[0]} -> micro={best_qa[1]['micro']:.4f}")

    # ── Answer-Only SFT (exp_e) ──
    ao_results = {}
    for r in [4, 8, 16]:
        for ep in [3, 5, 10]:
            tag = f'r{r}_ep{ep}'
            data = analyze_preds(f'{base_dir}/exp_e_answer_only_sft/{tag}/eval_preds.jsonl')
            if data:
                ao_results[f'Answer-Only SFT {tag}'] = data

    if ao_results:
        print_table(ao_results, "Answer-Only SFT (exp_e)")

    # ── Summary comparison ──
    print(f"\n{'='*80}")
    print("  SUMMARY: Best config per method")
    print(f"{'='*80}")
    summary = {}
    summary['No-Context (base)'] = results.get('No-Context (base)')
    summary['Full-Context (oracle)'] = results.get('Full-Context (oracle)')
    if lm_results:
        best = max(lm_results.items(), key=lambda x: x[1]['micro'])
        summary[f'Best LM-chunk ({best[0].split()[-1]})'] = best[1]
    if ct_results:
        best = max(ct_results.items(), key=lambda x: x[1]['micro'])
        summary[f'Best CT-LM ({best[0].split()[-1]})'] = best[1]
    if qa_results:
        best = max(qa_results.items(), key=lambda x: x[1]['micro'])
        summary[f'Best Correct QA-SFT ({best[0].split()[-1]})'] = best[1]
    if ao_results:
        best = max(ao_results.items(), key=lambda x: x[1]['micro'])
        summary[f'Best Answer-Only SFT ({best[0].split()[-1]})'] = best[1]

    print_table({k: v for k, v in summary.items() if v}, "")

    # ── Improvement over base ──
    base_micro = results.get('No-Context (base)', {}).get('micro', 0.0691)
    print(f"\n  Improvement over no-context base ({base_micro:.4f}):")
    for name, data in summary.items():
        if data and name != 'No-Context (base)':
            delta = data['micro'] - base_micro
            pct = delta / base_micro * 100
            print(f"    {name:40s}: +{delta:.4f} ({pct:+.1f}%)")


if __name__ == '__main__':
    main()
