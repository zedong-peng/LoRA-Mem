## Table 1: LOCOMO Performance Comparison

LoRA-Mem (parameterized memory) on LOCOMO using Qwen2.5-Coder-1.5B-Instruct with LoRA slots (single-slot baseline; multi-slot strategy TBD). Training writes the full dialogue context + QA into LoRA weights; evaluation answers without external retrieval.

Qwen2.5 1.5B
| Method      | SingleHop F1 | SingleHop BLEU | MultiHop F1 | MultiHop BLEU | OpenDom F1 | OpenDom BLEU | Temporal F1 | Temporal BLEU |
|-------------|--------------|--------------|--------------|--------------|-------------|-------------|--------------|--------------|
| LoCoMo      | 11.15        | 8.67         | 9.05        | 6.55        | 9.91        | 8.50        | 4.25        | 4.04        |
| ReadAgent   | 10.13        | 7.54         | 6.61        | 4.93        | 5.31        | 12.24       | 2.55        | 2.51        |
| MemoryBank  | 13.42        | 11.01        | 11.14       | 8.25        | 8.05        | 6.21        | 4.46        | 2.87        |
| MemGPT      | 9.56         | 7.34         | 10.44       | 7.61        | 13.42       | 11.64       | 4.21        | 3.89        |
| A-Mem       | 23.63    | 19.23    | 18.23    | 11.94    | 16.48    | 14.31    | 24.32    | 19.74    |
| LoRA-Mem     |- |-| - |- |- |- |- |- |- |


model path: /home/user/zedongpeng/workspace/GiT/zedong/Code-Verification/Qwen/Qwen2.5-Coder-1.5B-Instruct
