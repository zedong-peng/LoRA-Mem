## Table 1: LOCOMO Performance Comparison

LoRA-Mem (parameterized memory) on LOCOMO using Qwen2.5-1.5B-Instruct.
Two variants are explored:
- **LoRA-Mem-All** (`train.sh` / `eval.sh`): all 10 conversations memorised into **one shared LoRA** adapter via chunked LM training.
- **LoRA-Mem-Conv** (`train_conv.sh` / `eval_conv.sh`): each conversation gets its **own dedicated LoRA** adapter; at eval each QA is routed to its conversation's adapter.

Both solve the 24 k-token OOM problem by chunking long conversations into fixed-length segments or session-boundary segments for training.

All methods below are tracked under the Qwen2.5-1.5B-Instruct setting:

| Method | SingleHop F1 | MultiHop F1 | OpenDom F1 | Temporal F1 | F1 Avg | SingleHop BLEU | MultiHop BLEU | OpenDom BLEU | Temporal BLEU | BLEU Avg |
|--------|--------------|-------------|------------|-------------|--------|----------------|---------------|--------------|---------------|----------|
| Base (no context, lower bound) | 8.56 | 5.50 | 9.67 | 3.03 | 6.69 | 7.76 | 6.09 | 9.82 | 2.57 | 6.56 |
| LoCoMo | 11.15 | 9.05 | 9.91 | 4.25 | 8.59 | 8.67 | 6.55 | 8.50 | 4.04 | 6.94 |
| ReadAgent | 10.13 | 6.61 | 5.31 | 2.55 | 6.15 | 7.54 | 4.93 | 12.24 | 2.51 | 6.80 |
| MemoryBank | 13.42 | 11.14 | 8.05 | 4.46 | 9.27 | 11.01 | 8.25 | 6.21 | 2.87 | 7.08 |
| MemGPT | 9.56 | 10.44 | 13.42 | 4.21 | 9.41 | 7.34 | 7.61 | 11.64 | 3.89 | 7.62 |
| A-Mem | 23.63 | 18.23 | 16.48 | 24.32 | 20.66 | 19.23 | 11.94 | 14.31 | 19.74 | 16.30 |
| A-Mem* | 26.66 | 19.23 | 11.66 | 22.77 | 20.08 | 19.82 | 13.95 | 10.99 | 18.86 | 15.90 |
| LoRA-Mem-All (r=16, ep=3) | 9.65 | 6.46 | 8.13 | 2.01 | 6.56 | 7.89 | 6.11 | 6.60 | 1.46 | 5.52 |
| LoRA-Mem-Conv fixed-chunk (r=4, ep=5) | 9.16 | 6.72 | 8.87 | 2.30 | 6.76 | 7.83 | 6.98 | 8.56 | 1.93 | 6.33 |
| LoRA-Mem-Conv fixed-chunk (r=8, ep=10) | 10.44 | 7.05 | 8.64 | 2.54 | 7.17 | 8.56 | 7.38 | 8.01 | 2.04 | 6.50 |
| LoRA-Mem-Conv session-boundary (r=4, ep=3) | 8.86 | 6.40 | 10.29 | 2.43 | 6.99 | 7.72 | 6.75 | 9.24 | 2.11 | 6.45 |
| LoRA-Mem-Conv session-boundary (r=8, ep=3) | 8.95 | 6.45 | 10.16 | 2.51 | 7.02 | 7.83 | 6.76 | 9.11 | 2.16 | 6.47 |
| LoRA-Mem-Conv session-boundary (r=8, ep=10) | 8.78 | 6.21 | 9.53 | 2.43 | 7.03 | 7.60 | 6.54 | 8.95 | 2.11 | 6.35 |
| Base (with context, upper bound) | 28.33 | 14.90 | 14.72 | 8.94 | 16.72 | 24.51 | 16.53 | 15.37 | 10.05 | 16.62 |

model path: ./model/Qwen2.5-1.5B-Instruct

### Merge LoRA into Base Model

If you want to run evaluation as a plain Hugging Face model instead of loading a
separate adapter at inference time, merge the LoRA weights first:

```bash
python merge_lora.py \
  --adapter_path outputs/lora_mem \
  --output_path outputs/lora_mem_merged \
  --safe_serialization
```

The script will read `base_model_name_or_path` from
`adapter_config.json` by default. After merging, point eval to the new model
directory and leave `ADAPTER_PATH` empty:

```bash
BASE_MODEL=outputs/lora_mem_merged ADAPTER_PATH= bash eval.sh
```

### LOCOMO Category Mapping
- Category 1 = **MultiHop** (282 QAs) — requires reasoning across multiple turns
- Category 2 = **Temporal** (321 QAs) — time-related questions
- Category 3 = **OpenDom** / Commonsense (96 QAs) — world knowledge
- Category 4 = **SingleHop** (841 QAs) — direct factual recall
- Category 5 = **Adversarial** (446 QAs) — skipped in eval, following mem0/A-Mem protocol

## Table 2: General Benchmark Evaluation (LoRA-Mem vs Base)

Evaluating whether LoRA-Mem training degrades general LLM capabilities.
Model: Qwen2.5-1.5B-Instruct. LoRA merged into base before eval (`merge_lora.py`).
Each benchmark sampled at 500 examples via OpenCompass (PPL mode).

| Benchmark | Base | LoRA-Mem (merged) | Delta |
|-----------|------|-------------------|-------|
| ARC-e | 58.55 | 62.00 | +3.45 |
| ARC-c | 40.00 | 43.73 | +3.73 |
| HellaSwag | 50.00 | 51.80 | +1.80 |
| PIQA | 77.00 | 77.40 | +0.40 |

No performance degradation observed. LoRA-Mem shows slight improvements across all benchmarks, suggesting the memory training does not harm general reasoning ability.

### Dataset quick stats
- File: `relative_work/LOCOMO/locomo/data/locomo10.json`
- Conversations: 10, QA pairs: 1,986 total → 1,540 after skipping adversarial
- Per-conversation / per-session token distribution is saved at `data/locomo_token_stats.json`.
- Token lengths (Qwen2.5 tokenizer):
  - Prompt without context: mean 26, max 46 (no truncation risk at 2k).
  - Prompt+answer without context: mean 33, max 91.
  - Prompt with full conversation: mean ~18.5k, max ~21.4k (all exceed 2k → must truncate/stride for "upper-bound" runs).
