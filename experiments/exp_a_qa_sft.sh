#!/usr/bin/env bash
# Experiment A: QA-SFT - train on QA pairs (fix train-inference mismatch)
# Instead of raw LM on conversation text, train with question->answer supervision
# This directly aligns training objective with evaluation task
#
# Hypothesis: if mismatch is the main failure, QA-SFT should significantly outperform LM-chunk

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/exp_a_qa_sft
RESULTS_JSON="${BASE_OUT}/results.json"
mkdir -p "${BASE_OUT}"

# Grid: r in {4, 8, 16} x ep in {3, 5, 10}
declare -a RS=(4 8 16)
declare -a EPS=(3 5 10)

for R in "${RS[@]}"; do
  for EP in "${EPS[@]}"; do
    TAG="r${R}_ep${EP}"
    OUT="${BASE_OUT}/${TAG}"
    LORA_ALPHA=$((R * 2))

    if [ -f "${OUT}/eval_log.txt" ] && grep -q '"eval_samples"' "${OUT}/eval_log.txt" 2>/dev/null; then
      echo "[exp_a] Skipping ${TAG} (already done)"
      python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
      continue
    fi

    mkdir -p "${OUT}"
    echo "========================================================"
    echo "  QA-SFT: r=${R} ep=${EP} -> ${OUT}"
    echo "========================================================"

    # Train on QA pairs (NOT --train_on_conversation)
    # Uses full conversation as context in each QA training example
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
      echo "[exp_a] ERROR: training failed for ${TAG}"
      continue
    fi

    # Eval on ALL data (no context - memory from LoRA)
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
      echo "[exp_a] ERROR: eval failed for ${TAG}"
      continue
    fi

    python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
  done
done

echo ""
echo "=========================================================="
echo "  Exp A (QA-SFT) done. Results: ${RESULTS_JSON}"
echo "=========================================================="
python3 -c "
import json
with open('${RESULTS_JSON}') as f:
    results = json.load(f)
print(f'Collected {len(results)} results:')
for r in results:
    print(f'  r={r[\"lora_r\"]} ep={r[\"epochs\"]}: F1={r[\"overall_f1\"]}  BLEU={r[\"overall_bleu1\"]}')
" 2>/dev/null || true
