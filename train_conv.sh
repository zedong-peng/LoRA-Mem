#!/usr/bin/env bash
set -e

# LoRA-Mem-Conv Training: one separate LoRA adapter per conversation.
# Each adapter memorises only its own conversation as a single session sample (no cross-session chunking).
# Adapters are saved to OUTPUT_DIR/conv_0/, conv_1/, ..., conv_9/
# After training, run: bash eval_conv.sh
# NOTE: model loaded in float32 because Qwen2.5 weights overflow in float16.

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/lora_mem_conv/r_8_ep_10}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-1500}
EPOCHS=${EPOCHS:-10}
LR=${LR:-2e-4}
BATCH_SIZE=${BATCH_SIZE:-2}
LORA_R=${LORA_R:-8}
LORA_ALPHA=${LORA_ALPHA:-16}

python lora_mem.py \
    --mode train_only \
    --per_conv_lora \
    --model_name "${MODEL_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_seq_length "${MAX_SEQ_LEN}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --num_train_epochs "${EPOCHS}" \
    --learning_rate "${LR}" \
    --lora_r "${LORA_R}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout 0.0 \
    --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --torch_dtype float32 \
    --seed 42
