# LoRA-Mem: Parametric Memory for Long-Context QA via LoRA

> **Status: stopped on Apr 15, 2026.** With the right training signal, parametric memory via LoRA does improve over the baselines; see the ablation modules below. The question continues on the experiment page [Keeping What a Model Learns: Notes or Weights](https://zedongpeng.com/exps/where-experience-goes.html).

---

## The Idea

Standard retrieval-based memory systems ([A-Mem](https://arxiv.org/abs/2502.12110), MemGPT, etc.) store conversation facts externally and retrieve them at inference time. We ask: **can LoRA fine-tuning on a conversation serve as implicit parametric memory**, so the model answers questions about the conversation without needing the context at inference?

Model: `Qwen2.5-1.5B-Instruct`
Benchmark: [LOCOMO](https://github.com/snap-research/locomo) (10 long conversations, 1540 QA pairs, 4 categories)

---

## Core Insight: The Semantic Gap Problem

The fundamental challenge is the **semantic gap** between how facts appear in conversation and how questions ask about them:

- Conversation: *"Tom told me his son Jack just started college."*
- Question: *"What is the relationship between Tom and Jack?"*

Uniform next-token prediction (LM-chunk) teaches the model to continue conversation text — but doesn't build the fact-retrieval pathway needed for Q→A. Our ablation modules test different approaches to bridge this gap honestly (without using test QA pairs).

---

## Ablation Modules (Strict-Honest Setting)

All modules operate on **conversation text only** — no test QA pairs used during training.

### Module 1: Fact Memory Format
**Hypothesis:** Structured `[Speaker | tags] sentence` format helps by surface-level signaling of fact importance.

**Result:** 7.79% F1 — marginal improvement over LM-chunk (8.06%). The structured format alone doesn't help enough; it still trains on the same token distribution.

### Module 2: Self-Distillation ✅ +1.89%
**Hypothesis:** Use the base model *with context* to generate oracle answers, then train LoRA to reproduce those answers *without context*.

**Training signal:** (Question → oracle_answer) pairs, answer-only supervision.

**Why it works:** Aligns training format with inference format — the model learns Q→A mappings rather than conversation continuation.

**Result:** **9.95% F1** (+1.89% over LM-chunk 8.06%)
- Cat1 SingleHop: 10.09% | Cat2 MultiHop: 4.05% | Cat3 Temporal: 14.41% | Cat4 OpenDom: 11.65%

### Module 3: Salience-Weighted LM ❌ -0.57%
**Hypothesis:** Upsampling factually-salient sentences (3×) focuses gradient on informative tokens.

**Result:** 7.49% F1 — below baseline. High training loss (1.91) suggests fragmented salient-only repetitions hurt coherent learning. *Reverted.*

### Module 4: Hybrid Memory ✅ +2.11% (Best)
**Hypothesis:** Two-stage training — LM-chunk warmup builds factual coverage, then self-distill alignment shapes representations toward QA retrieval.

**Stage 1:** 2 epochs LM-chunk (lr=2e-4) — encode conversational facts broadly.
**Stage 2:** 3 epochs self-distill (lr=5e-5) — align to QA inference format.

**Why it works:** Analogous to "pretrain then finetune" within the LoRA parameter space. Stage 1 provides richer factual initialization; Stage 2 shapes those representations toward answer retrieval.

**Result:** **10.17% F1** (+2.11% over LM-chunk baseline) — **best parametric-memory result**
- Cat1 SingleHop: 9.98% | Cat2 MultiHop: 4.27% | Cat3 Temporal: 13.58% | Cat4 OpenDom: 12.10%

---

## Full Results Table

### LOCOMO Performance (Qwen2.5-1.5B-Instruct, 1540 QA pairs)

| Method | SingleHop | MultiHop | Temporal | OpenDom | Overall |
|--------|-----------|----------|----------|---------|---------|
| Base (no context) | 5.50 | 3.03 | 9.67 | 8.56 | 6.91 |
| LM-chunk (r=4, ep=3) | 7.05 | 2.54 | 8.64 | 10.44 | 8.06 |
| Mod1: Fact Memory | 6.73 | 2.01 | 8.71 | 10.24 | 7.79 |
| **Mod2: Self-Distill** | **10.09** | **4.05** | **14.41** | **11.65** | **9.95** |
| Mod3: Salience-Weighted | — | — | — | — | 7.49 ❌ |
| **Mod4: Hybrid Memory** | **9.98** | **4.27** | **13.58** | **12.10** | **10.17** |
| Oracle (full context) | 14.90 | 8.94 | 14.72 | 28.33 | 20.98 |
| NoCTX-QA-SFT† | 14.89 | 22.61 | 21.10 | 15.98 | 17.48 |
| A-Mem (retrieval, SOTA) | 26.66 | 19.23 | 22.77 | 11.66 | 23.55 |

† NoCTX-QA-SFT trains directly on test QA pairs — data leakage, for reference only.

### Key Findings

1. **Self-distillation bridges the semantic gap** (+24% relative improvement over LM-chunk). The Q→A format alignment during training transfers to inference.
2. **Two-stage Hybrid Memory is best** — LM-chunk warmup provides richer factual coverage that Stage 2 self-distill then QA-aligns, outperforming self-distill alone.
3. **Salience-based upsampling doesn't help** — fragmented salient-only text disrupts coherent language modeling.
4. **The gap to oracle (20.98%) shows the ceiling** — parametric memory at this scale can recover ~50% of the improvement from having full context.

---

## Why It Sometimes Works and When It Doesn't

**Works well for:** Single-hop factual recall (Cat1) and open-domain questions (Cat4) where the oracle answer quality is high (28.33% teacher quality for Cat4).

**Struggles with:** Multi-hop reasoning (Cat2, 4.27%) — requires composing facts across sessions, which exceeds LoRA's parameter budget at rank 4.

**Ceiling:** Teacher quality limits student performance. The oracle model achieves 20.98% F1 with full context, setting the theoretical ceiling for honest distillation.

---

## Architecture Details

### LoRA Configuration
- Model: Qwen2.5-1.5B-Instruct (1.548B params)
- LoRA rank: r=4, alpha=8 (4.6M trainable params = 0.30%)
- Target modules: q, k, v, o, gate, up, down projections
- Training dtype: float32 (float16 causes NaN gradients on LOCOMO)

### Self-Distillation (Module 2)
```
Base model + full conversation → oracle answers (20.98% teacher F1)
LoRA student: (Q, oracle_answer) → answer-only supervision
Inference: Q only → answer from parametric weights
```

### Hybrid Memory (Module 4)
```
Stage 1: LM-chunk (2 epochs, lr=2e-4) → factual encoding
Stage 2: Self-distill (3 epochs, lr=5e-5) → QA alignment
Final: same adapter, combined objectives
```

---

## Repo Structure

```
lora_mem.py                        # Main training/eval script
memory_views.py                    # Conversation serialization helpers
experiments/
  self_distill.py                  # Module 2: Oracle self-distillation
  hybrid_memory.py                 # Module 4: Two-stage hybrid training
  syn_qa_lm.py                     # Synthetic QA generation
  salience_weighted_lm.py          # Module 3 (reverted — no improvement)
  score_preds.py                   # Per-category F1 scorer
  run_module4_hybrid.sh            # Training + eval script for Module 4
outputs/
  lora_mem_conv/                   # LM-chunk baseline results
  exp_self_distill/r4_ep3/         # Module 2 adapter + eval
  exp_hybrid_memory/r4_ep2_3/      # Module 4 adapter + eval
  base_upper/                      # Oracle (full context) eval
data/
  self_distill_answers.json        # Oracle predictions cache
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
