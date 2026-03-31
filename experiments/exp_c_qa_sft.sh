#!/usr/bin/env bash
# Experiment C v2: QA-SFT with reasonable epochs (3, 5, 10)
# Train directly on QA pairs (question + context -> answer)
# This is the key ablation: does aligning training with inference format help?
#
# CRITICAL: At inference time, NO context is provided.
# The model must recall the answer from its LoRA weights.
# The only difference from LoRA-Mem-All is:
#   LoRA-Mem-All: train on raw conversation text (LM objective)
#   QA-SFT:       train on QA pairs WITH context (supervised objective)

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/exp_c_qa_sft
RESULTS_JSON="${BASE_OUT}/results.json"
mkdir -p "${BASE_OUT}"

declare -a RS=(4 8 16)
declare -a EPS=(3 5 10)

for R in "${RS[@]}"; do
  for EP in "${EPS[@]}"; do
    TAG="r${R}_ep${EP}"
    OUT="${BASE_OUT}/${TAG}"
    LORA_ALPHA=$((R * 2))

    if [ -f "${OUT}/eval_log.txt" ] && grep -q '"eval_samples"' "${OUT}/eval_log.txt" 2>/dev/null; then
      echo "[exp_c] Skipping ${TAG} (already done)"
      python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
      continue
    fi

    mkdir -p "${OUT}"
    echo "========================================================"
    echo "  QA-SFT: r=${R} ep=${EP} -> ${OUT}"
    echo "========================================================"

    # Train on QA pairs (NO --train_on_conversation flag)
    # Default lora_mem.py without --train_on_conversation trains on QA pairs with context
    if ! python lora_mem.py \
        --mode train_only \
        --model_name "${MODEL_PATH}" \
        --output_dir "${OUT}" \
        --max_seq_length 2048 \
        --per_device_train_batch_size 2 \
        --num_train_epochs "${EP}" \
        --learning_rate 2e-4 \
        --lora_r "${R}" \
        --lora_alpha "${LORA_ALPHA}" \
        --lora_dropout 0.05 \
        --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
        --torch_dtype float32 \
        --seed 42 \
        --temperature 0; then
      echo "[exp_c] ERROR: training failed for ${TAG}"
      continue
    fi

    # Eval on ALL data WITHOUT context - tests if QA format training helps recall
    if ! python lora_mem.py \
        --mode eval_only \
        --model_name "${MODEL_PATH}" \
        --adapter_path "${OUT}" \
        --output_dir "${OUT}" \
        --torch_dtype float32 \
        --max_new_tokens 128 \
        --eval_backend hf \
        --temperature 0 \
        --eval_all \
        --save_eval_preds "${OUT}/eval_preds.jsonl" \
        2>&1 | tee "${OUT}/eval_log.txt"; then
      echo "[exp_c] ERROR: eval failed for ${TAG}"
      continue
    fi

    # ALSO eval with context - this fills the 2x2 table
    # Tests: does QA-SFT preserve instruction-following? (unlike LM-chunk which damaged it)
    if [ ! -f "${OUT}/eval_ctx_log.txt" ]; then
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
          --eval_with_context \
          --eval_max_length 2048 \
          --eval_truncation_side left \
          --save_eval_preds "${OUT}/eval_ctx_preds.jsonl" \
          2>&1 | tee "${OUT}/eval_ctx_log.txt" || echo "[exp_c] WARNING: ctx eval failed for ${TAG}"
    fi

    python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
  done
done

echo ""
echo "=========================================================="
echo "  Exp C (QA-SFT) done. Results: ${RESULTS_JSON}"
echo "=========================================================="
python3 -c "
import json
try:
    with open('${RESULTS_JSON}') as f:
        results = json.load(f)
    # Also load LM-chunk results for comparison
    lm_results = json.load(open('outputs/lora_mem_all/sweep_results.json'))
    lm_map = {(r['lora_r'], r['epochs']): r for r in lm_results}

    print(f'QA-SFT vs LM-chunk comparison:')
    print(f'{\"Config\":20s} {\"QA-SFT F1\":12s} {\"LM-chunk F1\":12s} {\"Delta\":8s}')
    print('-'*55)
    for r in results:
        key = (r['lora_r'], r['epochs'])
        lm = lm_map.get(key)
        lm_f1 = lm['overall_f1'] if lm else None
        delta = r['overall_f1'] - lm_f1 if lm_f1 else None
        delta_str = f'+{delta:.4f}' if delta and delta > 0 else (f'{delta:.4f}' if delta else 'N/A')
        print(f'r={r[\"lora_r\"]} ep={r[\"epochs\"]:2d}:          {r[\"overall_f1\"]:.4f}       {lm_f1 or \"N/A\":12}  {delta_str}')
except Exception as e:
    print(f'Error: {e}')
" 2>/dev/null || true
