#!/usr/bin/env bash
set -e

# LoRA-Mem-Conv Evaluation: route each QA to its conversation's LoRA adapter.
# Answers WITHOUT any context — facts should be recalled from LoRA weights.
# NOTE: must use float32 for HF inference — Qwen2.5 weights overflow in float16.

BASE_MODEL=${BASE_MODEL:-./model/Qwen2.5-1.5B-Instruct}
ADAPTER_DIR=${ADAPTER_DIR:-outputs/lora_mem_conv/r_8_ep_10}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}

python lora_mem.py \
    --mode eval_only \
    --per_conv_lora \
    --model_name "${BASE_MODEL}" \
    --adapter_path "${ADAPTER_DIR}" \
    --output_dir "${ADAPTER_DIR}" \
    --torch_dtype float32 \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_backend hf \
    --temperature 0 \
    --eval_all \
    --save_eval_preds "${ADAPTER_DIR}/eval_preds.jsonl"
