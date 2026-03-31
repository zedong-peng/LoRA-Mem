#!/usr/bin/env bash
set -e

BASE_MODEL=${BASE_MODEL:-./model/Qwen2.5-1.5B-Instruct}
TORCH_DTYPE=${TORCH_DTYPE:-float16}          # float16 to save memory; override to float32 if needed
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}        # shorter generation to avoid OOM with long contexts
EVAL_MAX_LENGTH=${EVAL_MAX_LENGTH:-24000}    # keep full conversation (LOCOMO max ~21.4k)
EVAL_TRUNC_SIDE=${EVAL_TRUNC_SIDE:-left}      # keep tail of conversation
EVAL_BACKEND=${EVAL_BACKEND:-vllm}            # use vLLM for long-context eval to avoid OOM
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-24200}   # must exceed EVAL_MAX_LENGTH to leave room for output tokens
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.8}

# If CUDA is not visible, exit to avoid slow/invalid CPU fp16 runs.
if ! python - <<'PY' >/dev/null 2>&1
import torch, sys
sys.exit(0 if torch.cuda.is_available() else 1)
PY
then
  echo "CUDA not available; aborting base_upper.sh (requires GPU for long-context eval)." 1>&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:256"

python lora_mem.py \
    --mode eval_only \
    --model_name "${BASE_MODEL}" \
    --output_dir outputs/base_upper \
    --eval_with_context \
    --torch_dtype "${TORCH_DTYPE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_max_length "${EVAL_MAX_LENGTH}" \
    --eval_truncation_side "${EVAL_TRUNC_SIDE}" \
    --eval_backend "${EVAL_BACKEND}" \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}" \
    --temperature 0 \
    --eval_all \
    --save_eval_preds outputs/base_upper/eval_preds.jsonl
