#!/usr/bin/env bash
# Experiment D: Hybrid Training - LM chunk memorization + QA supervision
#
# HYPOTHESIS: Combining raw LM training (for context memorization) with QA supervision
# (for proper instruction-following at retrieval time) bridges the train-inference gap.
#
# Training objective:
#   50% of batches: next-token prediction on conversation chunks (memorize facts)
#   50% of batches: QA pairs with conversation context (learn to answer from memory)
#
# At inference: no context, model answers from LoRA-stored knowledge.
#
# This requires a new training script (hybrid_lora_mem.py)

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/exp_d_hybrid
RESULTS_JSON="${BASE_OUT}/results.json"
mkdir -p "${BASE_OUT}"

declare -a RS=(4 8 16)
declare -a EPS=(3 5)

for R in "${RS[@]}"; do
  for EP in "${EPS[@]}"; do
    TAG="r${R}_ep${EP}"
    OUT="${BASE_OUT}/${TAG}"
    LORA_ALPHA=$((R * 2))

    if [ -f "${OUT}/eval_log.txt" ] && grep -q '"eval_samples"' "${OUT}/eval_log.txt" 2>/dev/null; then
      echo "[exp_d] Skipping ${TAG} (already done)"
      python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
      continue
    fi

    mkdir -p "${OUT}"
    echo "========================================================"
    echo "  Hybrid: r=${R} ep=${EP} -> ${OUT}"
    echo "========================================================"

    if ! python experiments/hybrid_lora_mem.py \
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
        --lm_weight 0.5 \
        --qa_weight 0.5; then
      echo "[exp_d] ERROR: training failed for ${TAG}"
      continue
    fi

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
      echo "[exp_d] ERROR: eval failed for ${TAG}"
      continue
    fi

    python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
  done
done

echo ""
echo "=========================================================="
echo "  Exp D (Hybrid) done. Results: ${RESULTS_JSON}"
echo "=========================================================="
python3 -c "
import json
try:
    with open('${RESULTS_JSON}') as f:
        results = json.load(f)
    print(f'Collected {len(results)} results:')
    for r in results:
        print(f'  r={r[\"lora_r\"]} ep={r[\"epochs\"]}: F1={r[\"overall_f1\"]}  BLEU={r[\"overall_bleu1\"]}')
except: pass
" 2>/dev/null || true
