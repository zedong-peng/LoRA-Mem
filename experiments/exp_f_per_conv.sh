#!/usr/bin/env bash
# Experiment F: Per-Conversation LoRA with QA-SFT training
# Tests whether cross-conversation interference limits performance.
# Key ablation: one LoRA per conversation vs shared LoRA for all conversations.
#
# If per-conv F1 >> shared F1 -> interference/capacity is the bottleneck
# If per-conv F1 ≈ shared F1 -> format mismatch is the bottleneck (QA-SFT fixes it)

set -e
cd "$(dirname "$0")/.."

MODEL_PATH=${MODEL_PATH:-./model/Qwen2.5-1.5B-Instruct}
BASE_OUT=outputs/exp_f_per_conv
RESULTS_JSON="${BASE_OUT}/results.json"
mkdir -p "${BASE_OUT}"

declare -a RS=(4 8)
declare -a EPS=(3 5)

for R in "${RS[@]}"; do
  for EP in "${EPS[@]}"; do
    TAG="r${R}_ep${EP}"
    OUT="${BASE_OUT}/${TAG}"
    LORA_ALPHA=$((R * 2))

    COMBINED_PREDS="${OUT}/combined_eval_preds.jsonl"
    
    if [ -f "${COMBINED_PREDS}" ]; then
      echo "[exp_f] Skipping ${TAG} (already done)"
      continue
    fi

    mkdir -p "${OUT}"
    > "${COMBINED_PREDS}"  # create/clear combined preds file

    echo "========================================================"
    echo "  Per-Conv LoRA: r=${R} ep=${EP} -> ${OUT}"
    echo "========================================================"

    for CONV_ID in 0 1 2 3 4 5 6 7 8 9; do
      CONV_OUT="${OUT}/conv_${CONV_ID}"
      CONV_PREDS="${CONV_OUT}/eval_preds.jsonl"
      
      # Train if needed
      if [ ! -d "${CONV_OUT}" ] || [ ! -f "${CONV_OUT}/adapter_config.json" ]; then
        mkdir -p "${CONV_OUT}"
        echo "[exp_f] Training conv ${CONV_ID}..."
        if ! python lora_mem.py \
            --mode train_only \
            --model_name "${MODEL_PATH}" \
            --output_dir "${CONV_OUT}" \
            --max_seq_length 2048 \
            --per_device_train_batch_size 2 \
            --num_train_epochs "${EP}" \
            --learning_rate 2e-4 \
            --lora_r "${R}" \
            --lora_alpha "${LORA_ALPHA}" \
            --lora_dropout 0.05 \
            --target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
            --torch_dtype float32 \
            --seed 42 \
            --filter_conv_id "${CONV_ID}" \
            --train_ratio 1.0; then
          echo "[exp_f] ERROR: training failed for conv ${CONV_ID}"
          continue
        fi
      fi
      
      # Eval if needed
      if [ ! -f "${CONV_PREDS}" ]; then
        echo "[exp_f] Evaluating conv ${CONV_ID}..."
        if ! python lora_mem.py \
            --mode eval_only \
            --model_name "${MODEL_PATH}" \
            --adapter_path "${CONV_OUT}" \
            --output_dir "${CONV_OUT}" \
            --torch_dtype float32 \
            --max_new_tokens 128 \
            --eval_backend hf \
            --temperature 0 \
            --eval_all \
            --filter_conv_id "${CONV_ID}" \
            --save_eval_preds "${CONV_PREDS}" \
            2>&1 | tee "${CONV_OUT}/eval_log.txt"; then
          echo "[exp_f] ERROR: eval failed for conv ${CONV_ID}"
          continue
        fi
      fi
      
      # Append to combined
      cat "${CONV_PREDS}" >> "${COMBINED_PREDS}"
    done
    
    # Compute overall metrics
    python3 << PYEOF
import json
from collections import Counter
from pathlib import Path

def f1_score(p, r):
    pt, rt = str(p).lower().split(), str(r).lower().split()
    if not pt or not rt: return 0.0
    common = Counter(pt) & Counter(rt)
    n = sum(common.values())
    if n == 0: return 0.0
    return 2*n/len(pt)*n/len(rt)/(n/len(pt)+n/len(rt))

preds = [json.loads(l) for l in open("${COMBINED_PREDS}")]
if not preds:
    print("No predictions found!")
    exit(1)

overall_f1 = sum(f1_score(p['prediction'], p['reference']) for p in preds) / len(preds)
print(f"Per-Conv LoRA (r=${R}, ep=${EP}): Overall F1={overall_f1*100:.2f}%  (n={len(preds)})")
cats = {1: 'MultiHop', 2: 'Temporal', 3: 'OpenDom', 4: 'SingleHop'}
for cid, cname in sorted(cats.items()):
    cp = [p for p in preds if p.get('category') == cid]
    if cp:
        f1 = sum(f1_score(p['prediction'], p['reference']) for p in cp) / len(cp)
        print(f"  {cname}: {f1*100:.2f}%  (n={len(cp)})")

results = []
try:
    results = json.load(open("${RESULTS_JSON}"))
except: pass
results.append({"overall_f1": overall_f1, "lora_r": ${R}, "epochs": ${EP}, "n_preds": len(preds)})
with open("${RESULTS_JSON}", 'w') as f:
    json.dump(results, f, indent=2)
PYEOF

  done
done

echo ""
echo "=========================================================="
echo "  Exp F (Per-Conv LoRA) done."
echo "=========================================================="
python3 -c "
import json
try:
    results = json.load(open('${RESULTS_JSON}'))
    print('Results:')
    for r in results:
        print(f'  r={r[\"lora_r\"]} ep={r[\"epochs\"]}: F1={r[\"overall_f1\"]*100:.2f}%')
except Exception as e:
    print(f'Error: {e}')
" 2>/dev/null || true
