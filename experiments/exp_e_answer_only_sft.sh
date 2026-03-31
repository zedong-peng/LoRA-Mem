#!/usr/bin/env bash
# Experiment E: Answer-Only SFT
# Trains with gradient ONLY on answer portion (not conversation context)
# This is the theoretically cleanest version of QA-based memory training

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/exp_e_answer_only_sft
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
      echo "[exp_e] Skipping ${TAG} (already done)"
      python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
      continue
    fi

    mkdir -p "${OUT}"
    echo "========================================================"
    echo "  Answer-Only SFT: r=${R} ep=${EP} -> ${OUT}"
    echo "========================================================"

    if ! python experiments/answer_only_sft.py \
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
        --seed 42; then
      echo "[exp_e] ERROR: training failed for ${TAG}"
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
      echo "[exp_e] ERROR: eval failed for ${TAG}"
      continue
    fi

    python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
  done
done
