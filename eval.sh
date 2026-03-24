#!/usr/bin/env bash
set -e

# Evaluate LoRA-Mem: load trained adapter, answer questions WITHOUT context.
# The model should recall facts from its LoRA-memorized conversation weights.
# NOTE: must use float32 for HF inference — Qwen2.5 weights overflow in float16.

BASE_MODEL=${BASE_MODEL:-./model/Qwen2.5-1.5B-Instruct}
ADAPTER_PATH=${ADAPTER_PATH:-outputs/lora_mem}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}

python lora_mem.py \
    --mode eval_only \
    --model_name "${BASE_MODEL}" \
    --adapter_path "${ADAPTER_PATH}" \
    --output_dir "${ADAPTER_PATH}" \
    --torch_dtype float32 \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_backend hf \
    --temperature 0 \
    --eval_all \
    --save_eval_preds "${ADAPTER_PATH}/eval_preds.jsonl"
