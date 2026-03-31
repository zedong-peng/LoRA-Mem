#!/usr/bin/env bash
# Experiment B: Memorization Test
#
# KEY RESEARCH QUESTION:
#   Does LoRA actually "remember" conversation facts after training?
#   We evaluate the BEST checkpoint (r=4, ep=3) on:
#     (1) The same QA pairs evaluated at inference (sanity check = current results)
#     (2) Train-set QA pairs that were CONSTRUCTED from the conversations we trained on
#
# If train-QA F1 >> test-QA F1: generalization is the bottleneck (expected for memorization)
# If train-QA F1 ~= test-QA F1 ~= low: capacity / training failure (fundamental problem)
# If train-QA F1 is high: LoRA CAN store facts; problem is retrieval/alignment at inference
#
# We reuse the existing best adapter (r=4, ep=3 from LoRA-Mem-All sweep)
#
# Additionally: we measure a "oracle recall" - can the model reproduce conversation snippets
# verbatim given partial prompts? This tests raw memorization capacity.

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
ADAPTER_PATH=outputs/lora_mem_all/r4_ep3
OUT=outputs/exp_b_memorization
mkdir -p "${OUT}"

echo "=========================================================="
echo "  Exp B: Memorization test using adapter ${ADAPTER_PATH}"
echo "=========================================================="

# Step 1: Eval on ALL QA (existing, already have results)
echo ""
echo "--- Step 1: Eval ALL QA (no context) ---"
if [ ! -f "${OUT}/eval_all_log.txt" ]; then
  python lora_mem.py \
      --mode eval_only \
      --model_name "${MODEL_PATH}" \
      --adapter_path "${ADAPTER_PATH}" \
      --output_dir "${OUT}" \
      --torch_dtype float32 \
      --max_new_tokens 128 \
      --eval_backend hf \
      --temperature 0 \
      --eval_all \
      --save_eval_preds "${OUT}/eval_all_preds.jsonl" \
      2>&1 | tee "${OUT}/eval_all_log.txt"
else
  echo "[skip] eval_all_log.txt exists"
fi

# Step 2: Now evaluate with CONTEXT (upper bound for this adapter)
echo ""
echo "--- Step 2: Eval ALL QA WITH context (upper bound for this adapter) ---"
if [ ! -f "${OUT}/eval_with_context_log.txt" ]; then
  python lora_mem.py \
      --mode eval_only \
      --model_name "${MODEL_PATH}" \
      --adapter_path "${ADAPTER_PATH}" \
      --output_dir "${OUT}" \
      --torch_dtype float32 \
      --max_new_tokens 128 \
      --eval_backend hf \
      --temperature 0 \
      --eval_all \
      --eval_with_context \
      --eval_max_length 2048 \
      --eval_truncation_side left \
      --save_eval_preds "${OUT}/eval_with_context_preds.jsonl" \
      2>&1 | tee "${OUT}/eval_with_context_log.txt"
else
  echo "[skip] eval_with_context_log.txt exists"
fi

# Step 3: Snippet recall test - can model complete conversation fragments?
echo ""
echo "--- Step 3: Snippet recall test (verbatim memorization) ---"
python3 experiments/snippet_recall_test.py \
    --model_name "${MODEL_PATH}" \
    --adapter_path "${ADAPTER_PATH}" \
    --output "${OUT}/snippet_recall.json" \
    --torch_dtype float32 \
    --n_snippets 100

echo ""
echo "=========================================================="
echo "  Exp B done. Analyzing results..."
echo "=========================================================="
python3 experiments/analyze_memorization.py \
    --eval_all "${OUT}/eval_all_preds.jsonl" \
    --eval_ctx "${OUT}/eval_with_context_preds.jsonl" \
    --snippet_recall "${OUT}/snippet_recall.json" \
    --output "${OUT}/memorization_analysis.json"
