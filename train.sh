#!/usr/bin/env bash
set -e

MODEL_PATH=${MODEL_PATH:-/home/user/zedongpeng/workspace/GiT/zedong/Code-Verification/Qwen/Qwen2.5-Coder-1.5B-Instruct}

python lora_mem.py \
    --mode train_eval \
    --model_name "${MODEL_PATH}" \
    --output_dir outputs/lora_mem_qwen \
    --max_seq_length 2048 \
    --per_device_train_batch_size 1 \
    --num_train_epochs 1 \
    --learning_rate 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --eval_with_context False \
    --max_new_tokens 1000 \
    --temperature 0.7
