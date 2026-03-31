#!/usr/bin/env bash
# Grid sweep: LoRA-Mem-All with r in {4,8,16} x epochs in {1,3,5}
# Each run gets its own output dir; results saved to outputs/lora_mem_all/sweep_results.json

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/lora_mem_all
RESULTS_JSON="${BASE_OUT}/sweep_results.json"

declare -a RS=(4 8 16)
declare -a EPS=(1 3 5)

mkdir -p "${BASE_OUT}"

for R in "${RS[@]}"; do
  for EP in "${EPS[@]}"; do
    TAG="r${R}_ep${EP}"
    OUT="${BASE_OUT}/${TAG}"
    LORA_ALPHA=$((R * 2))

    # Skip if already evaluated (eval_log.txt exists and has results)
    if [ -f "${OUT}/eval_log.txt" ] && grep -q '"eval_samples"' "${OUT}/eval_log.txt" 2>/dev/null; then
      echo "[sweep] Skipping ${TAG} (already done)"
      python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"
      continue
    fi

    echo "========================================================"
    echo "  Training: lora_r=${R}  epochs=${EP}  -> ${OUT}"
    echo "========================================================"

    if ! python lora_mem.py \
        --mode train_only \
        --model_name "${MODEL_PATH}" \
        --output_dir "${OUT}" \
        --train_on_conversation \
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
      echo "[sweep] ERROR: training failed for ${TAG}"
      continue
    fi

    echo "========================================================"
    echo "  Evaluating: lora_r=${R}  epochs=${EP}  -> ${OUT}"
    echo "========================================================"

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
      echo "[sweep] ERROR: eval failed for ${TAG}"
      continue
    fi

    python3 extract_eval_result.py "${OUT}/eval_log.txt" "${R}" "${EP}" "${RESULTS_JSON}"

  done
done

echo ""
echo "========================================================"
echo "  All experiments done."
echo "  Results: ${RESULTS_JSON}"
echo "========================================================"
python3 -c "
import json
with open('${RESULTS_JSON}') as f:
    results = json.load(f)
print(f'Collected {len(results)} results:')
for r in results:
    print(f'  r={r[\"lora_r\"]} ep={r[\"epochs\"]}: F1={r[\"overall_f1\"]}  BLEU={r[\"overall_bleu1\"]}')
"
