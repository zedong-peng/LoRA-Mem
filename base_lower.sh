#!/usr/bin/env bash
set -e

BASE_MODEL=${BASE_MODEL:-./model/Qwen2.5-1.5B-Instruct}
TORCH_DTYPE=${TORCH_DTYPE:-float16}          # stable precision for zero-shot lower bound
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}        # shorter generation to save memory/time
# Lower-tier baseline: keep context moderate to avoid unnecessary memory usage.
EVAL_MAX_LENGTH=${EVAL_MAX_LENGTH:-2048}
EVAL_TRUNC_SIDE=${EVAL_TRUNC_SIDE:-left}
EVAL_BACKEND=${EVAL_BACKEND:-vllm}           # use vLLM for faster eval
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-$EVAL_MAX_LENGTH}
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.8}

python lora_mem.py \
    --mode eval_only \
    --model_name "${BASE_MODEL}" \
    --output_dir outputs/base_lower \
    --torch_dtype "${TORCH_DTYPE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_max_length "${EVAL_MAX_LENGTH}" \
    --eval_truncation_side "${EVAL_TRUNC_SIDE}" \
    --eval_backend "${EVAL_BACKEND}" \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}" \
    --temperature 0 \
    --eval_all \
    --save_eval_preds outputs/base_lower/eval_preds.jsonl
