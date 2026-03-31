#!/usr/bin/env bash
# Experiment C: QA-SFT overfit upper bound
#
# KEY QUESTION: If we train directly on the QA pairs (question->answer, with conversation context),
# how well does the model memorize them? This gives us the maximum possible F1 if LoRA
# perfectly memorizes all facts. We train with high epochs and evaluate on TRAINING SET.
#
# This is NOT cheating - it's measuring memorization capacity as an upper bound analysis.
# EXPECTED: if LoRA can store QA facts, train F1 should approach 100%; test F1 depends on generalization.
#
# We also run: eval on test set (no context) to separate:
#   - memorization capacity (train F1)
#   - generalization (test F1)

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
OUT=outputs/exp_c_qa_overfit
mkdir -p "${OUT}"

echo "=========================================================="
echo "  Exp C: QA-SFT overfit - memorization upper bound"
echo "=========================================================="

# Train on QA pairs with many epochs to measure memorization capacity
# Use train_ratio=1.0 equivalent by training on all data
# Note: lora_mem.py uses train_ratio=0.8 by default; we use --eval_all for eval
# For training we need ALL data as train -> use a large r to maximize capacity

R=16
LORA_ALPHA=32
EP=20  # many epochs to force memorization

if [ ! -f "${OUT}/train_done" ]; then
  python lora_mem.py \
      --mode train_only \
      --model_name "${MODEL_PATH}" \
      --output_dir "${OUT}" \
      --max_seq_length 2048 \
      --per_device_train_batch_size 2 \
      --num_train_epochs "${EP}" \
      --learning_rate 2e-4 \
      --lora_r "${R}" \
      --lora_alpha "${LORA_ALPHA}" \
      --lora_dropout 0.0 \
      --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
      --torch_dtype float32 \
      --seed 42 \
      --temperature 0 \
      2>&1 | tee "${OUT}/train_log.txt"
  touch "${OUT}/train_done"
fi

# Eval on ALL data (no context) - tests if model can recall facts from weights
echo ""
echo "--- Eval ALL (no context) - tests parametric recall ---"
if [ ! -f "${OUT}/eval_nocontext_log.txt" ]; then
  python lora_mem.py \
      --mode eval_only \
      --model_name "${MODEL_PATH}" \
      --adapter_path "${OUT}" \
      --output_dir "${OUT}" \
      --torch_dtype float32 \
      --max_new_tokens 128 \
      --eval_backend hf \
      --temperature 0 \
      --eval_all \
      --save_eval_preds "${OUT}/eval_nocontext_preds.jsonl" \
      2>&1 | tee "${OUT}/eval_nocontext_log.txt"
fi

echo ""
echo "=========================================================="
echo "  Exp C done. Summarizing..."
echo "=========================================================="
python3 -c "
import json, re

def parse_f1(logfile):
    try:
        text = open(logfile).read()
        idx = text.find('\"eval_samples\"')
        if idx == -1: return None
        start = text.rfind('{', 0, idx)
        depth = 0; end = start
        for i, ch in enumerate(text[start:], start):
            if ch == '{': depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0: end = i; break
        data = json.loads(text[start:end+1])
        return data
    except: return None

nc = parse_f1('${OUT}/eval_nocontext_log.txt')
if nc:
    print(f'QA-SFT overfit (ep=20, r=16, NO context):')
    print(f'  Overall F1: {nc[\"overall_f1\"]}')
    for cat in nc.get(\"by_category\", []):
        print(f'  {cat[\"category\"]}: F1={cat[\"f1\"]}  n={cat[\"n\"]}')
" 2>/dev/null
