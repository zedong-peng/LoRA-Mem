# LoRA-Mem: Parametric Memory for Long-Context QA via LoRA

> **Status: Archived.** This project is no longer active.
> The core hypothesis — that LoRA fine-tuning can serve as parametric memory for long-conversation QA — did not pan out. This README documents what was tried, what was learned, and why the project was abandoned.

---

## The Idea

Standard retrieval-based memory systems (A-Mem, MemGPT, etc.) store conversation facts externally and retrieve them at inference time. We asked: **can LoRA fine-tuning on a conversation serve as implicit parametric memory**, so the model answers questions about the conversation without needing the context at inference?

Model: `Qwen2.5-1.5B-Instruct`
Benchmark: [LOCOMO](https://github.com/snap-research/locomo) (10 long conversations, 1540 QA pairs, 4 categories)

---

## What Was Tried

### Training Approaches

| Method | Description | Micro F1 |
|--------|-------------|----------|
| Base (no context) | No fine-tuning, no context | 6.91% |
| LM-chunk | Next-token prediction on raw conversation chunks | 7.67% |
| CT-LM | LM with chat template, right truncation | 6.89% |
| Correct QA-SFT | Full-sequence SFT, LEFT truncation to preserve answers | 13.24% |
| Answer-only SFT | SFT with labels=-100 on context/question, only supervise answer tokens | **36.66%\*** |
| A-Mem (SOTA, retrieval) | Retrieval-based, zero-shot, no fine-tuning | 23.55% |
| Oracle (full context) | Base model with full conversation as context | 20.98% |

\* **Answer-only SFT result is invalid** — see failure analysis below.

### Failure Modes Discovered

**1. Format mismatch**
LM-chunk trains on raw text, but inference uses chat template. This formatting gap alone suppresses performance significantly. Fixing it (CT-LM) was necessary but not sufficient.

**2. Right truncation kills answers**
Naive QA-SFT with right truncation at 2048 tokens loses ~93% of answers, since the conversation context fills the window. Fixed by LEFT truncation that preserves the answer.

**3. Supervision mismatch**
Full-sequence LM on conversation text provides no direct Q→A supervision signal. The model learns language patterns, not fact retrieval.

**4. Data leakage in answer-only SFT**
The apparent breakthrough (36.66%) was the result of training directly on the test QA pairs. This violates the LOCOMO evaluation protocol entirely — the benchmark provides conversations as input, not question-answer pairs for training. The 36.66% number means nothing: it only shows the model can memorize Q→A pairs it was explicitly trained on, which is trivial and unrelated to the task.

**5. The fundamental issue**
Even the "correct" setting (Correct QA-SFT, 13.24%) is conceptually wrong. LOCOMO tests whether a model can *understand a conversation and answer questions about it*. The questions are meant to be answered using the conversation as context — not by memorizing answers during fine-tuning. Fine-tuning on test QA pairs is not parametric memory; it's answer memorization.

**6. LM-chunk is the only honest setting — and it barely works**
The only setup where we don't touch the QA pairs at all is LM-chunk: train on conversation text, evaluate on QA. Result: 7.67% vs 6.91% baseline — essentially no improvement. This is the real answer: LoRA fine-tuning on conversation text does not transfer to question answering about that conversation.

---

## Why This Doesn't Work

The semantic gap between how facts appear in conversation text and how questions ask about them is too large for a 1.5B model to bridge via parametric fine-tuning.

Example:
- Conversation: *"Tom told me his son Jack just started college."*
- Question: *"What is the relationship between Tom and Jack?"*

Next-token prediction on the conversation text teaches the model nothing about answering this question. The model would need to learn deep semantic understanding — not just memorize token sequences.

Additionally, LoRA's parameter budget (rank 4–16) is severely constrained for encoding the semantic content of 14k-token conversations.

---

## Honest Comparison with A-Mem

A-Mem (23.55%) is a zero-shot retrieval system — it processes the conversation at inference time, builds a memory index, retrieves relevant facts, and answers the question. It never trains on QA pairs.

Our best honest result (LM-chunk, 7.67%) is far below this. There is no evidence that parametric memory via LoRA is a viable alternative to retrieval-based approaches on this benchmark.

---

## Results Table (Full)

### LOCOMO Performance (Qwen2.5-1.5B-Instruct)

| Method | SingleHop | MultiHop | Temporal | OpenDom | F1 Avg |
|--------|-----------|----------|----------|---------|--------|
| Base (no context) | 8.56 | 5.50 | 9.67 | 3.03 | 6.91 |
| LM-chunk (r=4, ep=3) | 9.78 | 7.20 | 8.81 | 2.19 | 7.67 |
| CT-LM (r=4, ep=3) | 8.70 | 5.72 | 9.44 | 2.42 | 6.89 |
| Correct QA-SFT (r=4, ep=3) | 13.69 | 8.73 | 14.01 | 14.73 | 13.24 |
| A-Mem (retrieval, SOTA) | 26.66 | 19.23 | 22.77 | 11.66 | 23.55 |
| Base (full context, oracle) | 28.33 | 14.90 | 14.72 | 8.94 | 20.98 |

### General Benchmark (LoRA-Mem vs Base, merged)

| Benchmark | Base | LoRA-Mem | Delta |
|-----------|------|----------|-------|
| ARC-e | 58.55 | 62.00 | +3.45 |
| ARC-c | 40.00 | 43.73 | +3.73 |
| HellaSwag | 50.00 | 51.80 | +1.80 |
| PIQA | 77.00 | 77.40 | +0.40 |

No general capability degradation from LoRA fine-tuning on conversation data.

---

## Takeaways

1. **Parametric memory via LoRA does not work for long-conversation QA** at 1.5B scale on LOCOMO.
2. **Training supervision matters enormously**: the jump from LM-chunk (7.67%) to Correct QA-SFT (13.24%) shows that Q→A format alignment is critical — but this already crosses into data leakage territory.
3. **Working memory is the deeper problem**: LLMs struggle not because they lack storage capacity, but because they cannot bridge the semantic gap between how facts are stated and how questions are asked. This points toward a more fundamental research direction in LLM working memory and state tracking.
4. **Retrieval-based approaches remain strong**: A-Mem's 23.55% with zero training outperforms everything we tried with fine-tuning, suggesting parametric approaches have a long way to go.

---

## Repo Structure

```
lora_mem.py              # Main training/eval script (LM-chunk, baselines)
experiments/
  correct_qa_sft.py      # Correct QA-SFT with LEFT truncation
  answer_only_sft.py     # Answer-only SFT (invalid — data leakage)
  final_analysis.py      # Aggregate results analysis
  per_conv_lora.py       # Per-conversation LoRA variant
outputs/                 # Experiment outputs (not committed)
relative_work/
  LOCOMO/                # LOCOMO benchmark
  A-mem/                 # A-Mem baseline
model/                   # Qwen2.5-1.5B-Instruct (not committed)
```

---

## Citation

If you want to reference the LOCOMO benchmark:

```bibtex
@inproceedings{maharana2024evaluating,
  title={Evaluating Very Long-Term Conversational Memory of LLM Agents},
  author={Maharana, Adyasha and others},
  booktitle={ACL},
  year={2024}
}
```
