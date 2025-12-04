#!/usr/bin/env bash
set -e

MODEL_PATH=${MODEL_PATH:-/home/user/zedongpeng/workspace/GiT/zedong/Code-Verification/Qwen/Qwen2.5-Coder-1.5B-Instruct}

python lora_mem.py \
    --mode eval_only \
    --model_name "${MODEL_PATH}" \
    --output_dir outputs/lora_mem_qwen \
    --eval_with_context False \
    --max_new_tokens 1000 \
    --temperature 0.7
