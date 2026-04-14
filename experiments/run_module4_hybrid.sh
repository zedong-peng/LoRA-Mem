#!/bin/bash
# Module 4: Hybrid Memory (LM-chunk warmup → Self-distill QA alignment)
# Stage 1: 2 epochs LM-chunk factual encoding
# Stage 2: 3 epochs self-distill QA alignment at lower LR (5e-5)

set -e
cd "$(dirname "$0")/.."

echo "=== Module 4: Hybrid Memory ==="
echo "Stage 1: LM-chunk warmup (2 epochs, lr=2e-4)"
echo "Stage 2: Self-distill QA alignment (3 epochs, lr=5e-5)"
echo ""

python3 experiments/hybrid_memory.py \
    --model_name ./model/Qwen2.5-1.5B-Instruct \
    --dataset relative_work/LOCOMO/locomo/data/locomo10.json \
    --output_dir outputs/exp_hybrid_memory/r4_ep2_3 \
    --distill_cache data/self_distill_answers.json \
    --lora_r 4 \
    --lora_alpha 8 \
    --stage1_epochs 2 \
    --stage2_epochs 3 \
    --learning_rate 2e-4 \
    --stage2_lr 5e-5 \
    --per_device_train_batch_size 2 \
    --max_seq_length 2048 \
    --torch_dtype float32 \
    --seed 42

echo ""
echo "=== Evaluating Module 4 ==="
python3 lora_mem.py \
    --mode eval_only \
    --adapter_path outputs/exp_hybrid_memory/r4_ep2_3 \
    --torch_dtype float32 \
    --eval_backend hf \
    --temperature 0.0 \
    --max_new_tokens 128 \
    --eval_all \
    --save_eval_preds outputs/exp_hybrid_memory/r4_ep2_3/eval_preds.jsonl

echo "=== Module 4 complete ==="
