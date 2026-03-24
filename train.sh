#!/usr/bin/env bash
set -e

# LoRA-Mem Training: memorize conversations into LoRA weights via chunked LM training.
# After training, run: bash eval.sh (no context — memory comes from LoRA weights).
# NOTE: model loaded in float32 because Qwen2.5 weights overflow in float16.

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/lora_mem}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-2048}
EPOCHS=${EPOCHS:-3}
LR=${LR:-2e-4}
BATCH_SIZE=${BATCH_SIZE:-2}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}

python lora_mem.py \
    --mode train_only \
    --model_name "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --train_on_conversation \
    --max_seq_length "${MAX_SEQ_LEN}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --num_train_epochs "${EPOCHS}" \
    --learning_rate "${LR}" \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout 0.05 \
    --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --torch_dtype float32 \
    --seed 42 \
    --temperature 0
