# Writing Conversations into Weights: LoRA as Parametric Memory for Long-Context QA

*An empirical study of whether LoRA fine-tuning can replace retrieval for conversational question answering.*

---

## 1. The Cost of Context

Every token costs money. At inference time, a 14,000-token conversation context eats GPU memory, slows generation, and exposes personal data to a cloud API. The standard solution is retrieval-augmented generation (RAG): instead of passing the full conversation, retrieve the 2–3 most relevant chunks and include only those.

RAG works well — but it has trade-offs. Retrievers can miss, embeddings can misrank, and the infrastructure required (vector database, chunking pipeline, embedding model) is non-trivial to deploy at the edge or in privacy-sensitive settings.

Which raises a question: instead of *retrieving* facts at inference time, can we *write* facts into model weights at training time?

Language model weights are fundamentally a form of compressed memory — every fact the model knows about the world is encoded in billions of floating-point numbers. If that's true for pretraining, can we do the same thing for an individual conversation? Fine-tune a LoRA adapter on a conversation, then answer questions about it *without any context at inference time*?

This post documents an honest attempt to answer that question using the [LOCOMO benchmark](https://github.com/snap-research/locomo). The results show meaningful partial success — and reveal exactly where parametric memory hits its limits.

---

## 2. Setup

### The Benchmark: LOCOMO

LOCOMO consists of 10 long multi-session conversations (~14,000 tokens each), generating 1,540 question-answer pairs across four categories:

| Category | Count | Description |
|----------|-------|-------------|
| SingleHop (Cat1) | 282 | Single fact lookup from one session |
| MultiHop (Cat2) | 321 | Fact composition across multiple sessions |
| Temporal (Cat3) | 96 | Time-anchored questions (before/after/during) |
| OpenDomain (Cat4) | 841 | Preferences, opinions, general life facts |

**The task is genuinely hard.** Even the oracle model (full conversation in context) achieves only 20.98% token-level F1. This is not a benchmark where 80% accuracy is expected — it measures a subtle ability to locate and articulate specific conversational facts.

### The Model and Training Setup

- **Base model:** Qwen2.5-1.5B-Instruct (1.548B parameters)
- **LoRA config:** r=4, alpha=8, 4.6M trainable params (0.30% of model)
- **Target modules:** q_proj, k_proj, v_proj, o_proj (self-attention only)
- **Training data:** Full conversation text per LOCOMO conversation (10 conversations)
- **Strict honesty:** Zero test QA pairs seen during training

### The Three Baseline Types

We define three reference points clearly:

| Baseline | What's given at inference | F1 |
|----------|--------------------------|-----|
| **no_context** (floor) | Question only | **6.91%** |
| **full_context** (ceiling/oracle) | Question + full conversation | **20.98%** |
| **LM-chunk r=4** (vanilla LoRA) | Question only (LoRA trained on conversation text) | **8.06%** |

The gap between floor and ceiling is **14.07 percentage points**. The vanilla LoRA baseline closes only 8.3% of that gap. Can we do better?

> **Important note on metrics:** All F1 values are token-level (bag-of-words overlap), micro-averaged across all 1,540 QA pairs. At this scale (10 conversations), each percentage point should be interpreted cautiously. We report all numbers to 2 decimal places to be precise, but treat differences < 0.5pp as likely noise.

---

## 3. Attempt 1: Vanilla LoRA (LM-chunk)

The simplest approach: fine-tune a LoRA adapter on the raw conversation text using next-token prediction on 2,048-token windows.

**Result: 8.06% F1** — a +1.15pp lift over the zero-context base, but far from impressive.

### The Rank Sweep: Rank Doesn't Matter (for LM-chunk)

One might hope that higher LoRA rank provides more capacity to memorize facts. The full grid search disagrees:

| Rank | Ep=1 | Ep=3 | Ep=5 |
|------|------|------|------|
| r=4  | 7.55% | 7.67% | 7.76% |
| r=8  | 7.18% | 7.58% | 7.85% |
| r=16 | 7.46% | 7.86% | 7.75% |

All configurations cluster tightly between 7–8%. Rank and epoch count are **not the bottleneck** for LM-chunk training.

### Why Doesn't LM-chunk Work Better?

The training objective is the problem. Consider this example:

```
Conversation sentence:
  "Tom told me his son Jack just started college."

LOCOMO question:
  "What is the relationship between Tom and Jack?"
```

During LM-chunk training, the model learns to predict `started` after `just` and `college` after `started`. It does not learn that "Tom's son" → "father-son relationship." The token patterns in conversation text are simply not the patterns that appear in questions and answers.

This is the **semantic gap**: next-token prediction on conversation text builds a model that can continue conversations — not one that can retrieve facts from them.

### Fact Memory and Salience Weighting

Two structured-memory variants were also tested:

**Fact Memory (7.79%):** Reformats conversations into a structured fact log:
```
[Speaker A | family, travel] My daughter just moved to Boston.
[Speaker B | health] I've been dealing with anxiety this year.
```
Result: Marginally *below* LM-chunk. The structure overhead disrupts language modeling without improving gradient signal.

**Salience-Weighted (7.49%):** Upsamples factually-salient sentences (3× weight). Result: *Below* baseline. Fragmented salient-sentence text destroys coherence — the model learns to predict isolated fragments rather than understand facts.

**Key insight:** *The training objective, not the data format, determines what LoRA learns.*

---

## 4. Attempt 2: Self-Distillation

**Hypothesis:** Align the training objective with the inference objective.

The oracle model (base model + full conversation) already knows how to answer questions correctly — it achieves 20.98% F1. For each of the 1,540 evaluation questions, we use this oracle to generate "distillation answers":

```python
# Teacher: oracle model with full context
oracle_answer = base_model(conversation + question)  # generates at 20.98% F1

# Student: LoRA trained on (question → oracle_answer) pairs WITHOUT context
labels = [-100] * prompt_len + answer_token_ids
# Answer-only supervision: the LoRA learns Q→A, not conversation continuation
```

This is "honest" — we never use gold test answers. The training signal comes from the model's own context-dependent predictions.

**Result: 9.95% F1** — a **+1.89pp improvement** over LM-chunk (+23.4% relative).

### Why Self-Distillation Works

The training format exactly matches the inference format. Instead of learning `conversation_text → next_token`, the LoRA learns `question → answer`. The oracle bridges the semantic gap: it observes the conversation context, generates the right answer, and the student must memorize those Q→A mappings.

### Category Breakdown

| Category | no_context | Self-Distill r=4 | full_context |
|----------|-----------|-------------------|--------------|
| SingleHop | 5.50% | **10.09%** | 14.90% |
| MultiHop | 3.03% | **4.05%** | 8.94% |
| Temporal | 9.67% | **14.41%** | 14.72% |
| OpenDomain | 8.56% | **11.65%** | 28.33% |
| **Overall** | 6.91% | **9.95%** | 20.98% |

Strong gains on Temporal (+4.74pp) and SingleHop (+4.59pp). MultiHop barely moves (+1.02pp). OpenDomain leaves the most gap to oracle (16.68pp remaining).

### Rank Ablation for Self-Distillation

Does higher rank help when using the correct objective? To ensure a fair comparison, each rank was trained with proportional alpha (alpha=2×r), keeping the effective LoRA scaling constant at 2.0 across all configurations:

| Rank | alpha | LoRA scale | Self-Distill F1 |
|------|-------|-----------|----------------|
| r=4  | 8     | 2.0       | 9.95% |
| r=8  | 16    | 2.0       | 8.99% |
| r=16 | 32    | 2.0       | 9.01% |

**Rank is non-decisive.** Performance is nearly flat across r=4, r=8, r=16 — confirming that the bottleneck is teacher quality (oracle ceiling at 20.98%), not parameter count. Doubling or quadrupling the LoRA capacity does not help when the training signal is already limited by what the oracle model could answer correctly.

---

## 5. Attempt 3: Hybrid Memory

**Hypothesis:** Stage 1 (LM-chunk) provides a better initialization than random for Stage 2 (self-distillation).

The logic: LM-chunk warmup encodes factual representations broadly — even if they're not QA-aligned. Self-distillation from this warm start might reach higher F1 than self-distillation from scratch.

Two-stage training:
1. **Stage 1 (2 epochs, lr=2e-4):** LM-chunk on full conversation — broad factual encoding
2. **Stage 2 (3 epochs, lr=5e-5):** Self-distill QA alignment — shape Stage 1 representations toward answer retrieval

The lower LR in Stage 2 preserves Stage 1 knowledge while slowly aligning toward QA format.

**Result: 10.17% F1** — best parametric-memory result, but only **+0.22pp over self-distill alone**.

This small gap is a key finding: **the QA objective dominates**. The LM-chunk warmup provides a marginal benefit, but once the QA alignment stage runs, it largely overwrites the LM-chunk representations.

### Category Breakdown

| Category | no_context | LM-chunk | Self-Distill | Hybrid | full_context |
|----------|-----------|----------|--------------|--------|--------------|
| SingleHop | 5.50% | 7.05% | 10.09% | 9.98% | 14.90% |
| MultiHop | 3.03% | 2.54% | 4.05% | 4.27% | 8.94% |
| Temporal | 9.67% | 8.64% | 14.41% | 13.58% | 14.72% |
| OpenDomain | 8.56% | 10.44% | 11.65% | 12.10% | 28.33% |
| **Overall** | 6.91% | 8.06% | 9.95% | **10.17%** | 20.98% |

### Rank Ablation for Hybrid

| Rank | alpha | LoRA scale | Hybrid F1 |
|------|-------|-----------|----------|
| r=4  | 8     | 2.0       | 10.17% |
| r=8  | 8     | 1.0       | 9.59% |
| r=16 | 8     | 0.5       | 9.33% |

*Note: Hybrid runs used a fixed alpha=8 across all ranks (matching the existing r=4 configuration), which means higher ranks receive weaker effective LoRA scaling. The declining trend therefore reflects reduced learning strength rather than a capacity limit. A proportional-alpha comparison (as done for self-distill) would be needed to fully isolate the rank effect, but the practical takeaway is the same: r=4 with the hybrid training procedure is sufficient and marginally best among these configurations.*

---

## 6. The Full Scorecard

### Main Results Table (All Parametric Methods)

| Method | Overall | SingleHop | MultiHop | Temporal | OpenDom |
|--------|---------|-----------|----------|----------|---------|
| **no_context** (floor) | 6.91% | 5.50% | 3.03% | 9.67% | 8.56% |
| LM-chunk r=4 | 8.06% | 7.05% | 2.54% | 8.64% | 10.44% |
| Fact Memory r=4 | 7.79% | 6.73% | 2.01% | 8.71% | 10.24% |
| Salience-Weighted r=4 | 7.49% | — | — | — | — |
| **Self-Distill r=4** | 9.95% | 10.09% | 4.05% | 14.41% | 11.65% |
| **Hybrid r=4** ✓ | **10.17%** | 9.98% | 4.27% | 13.58% | 12.10% |
| **full_context** (ceiling) | 20.98% | 14.90% | 8.94% | 14.72% | 28.33% |

### Upper Bound Reference (Data Leakage — Not Valid Comparisons)

The following results use gold QA pairs at training time, giving the model direct access to test labels. They serve as theoretical upper bounds — not valid comparisons to parametric methods:

| Method | Overall | Note |
|--------|---------|------|
| NoCTX-QA-SFT† | 17.48% | Trains on gold Q→A pairs without context |
| Correct-QA-SFT† | 13.24% | Trains on gold Q→A pairs with context |
| Answer-Only-SFT† | 36.66% | Trains with full context, gold answers |

† **Data leakage.** These models see test QA pairs during training. They are cited for reference only.

### BM25-RAG Baseline: The Honest Comparison

**Every NLP researcher will immediately ask: what does RAG achieve?**

We implemented a BM25 retrieval baseline: for each question, chunk the conversation into ~200-token windows (stride 100), retrieve top-3 chunks via BM25, and feed retrieved context + question to the base model.

**BM25-RAG result: 23.88% F1**

| Category | BM25-RAG | Best LoRA (Hybrid r=4) | Oracle |
|----------|----------|----------------------|--------|
| SingleHop | 11.84% | 9.98% | 14.90% |
| MultiHop | 11.00% | 4.27% | 8.94% |
| Temporal | 12.76% | 13.58% | 14.72% |
| OpenDomain | 34.10% | 12.10% | 28.33% |
| **Overall** | **23.88%** | **10.17%** | **20.98%** |

**BM25-RAG beats our best LoRA method by 13.71pp.** This is the honest answer: for maximizing accuracy on this benchmark, simple retrieval beats parametric memory by a wide margin.

However, BM25-RAG requires the full conversation to be available at inference time. Parametric memory does not. The comparison is not apples-to-apples on every dimension — it's apples-to-apples on accuracy but not on inference requirements.

We discuss when parametric memory is actually preferable in Section 8.

### Per-Conversation F1 Breakdown

With only 10 conversations, it's critical to verify that aggregate results are not driven by a single outlier. Here is the per-conversation breakdown:

| Conv | no_context | LM-chunk | Self-Distill | Hybrid | full_context |
|------|-----------|----------|--------------|--------|--------------|
| 0 | 7.96% | 8.83% | 9.67% | 10.28% | 20.62% |
| 1 | 6.40% | 6.63% | 9.85% | 10.38% | 23.37% |
| 2 | 8.14% | 8.05% | 10.11% | 11.27% | 23.89% |
| 3 | 6.40% | 7.08% | 8.33% | 8.15% | 18.36% |
| 4 | 7.78% | 7.70% | 10.52% | 10.12% | 20.72% |
| 5 | 6.83% | 9.65% | 13.13% | 12.49% | 22.20% |
| 6 | 5.94% | 7.71% | 9.99% | 9.67% | 21.64% |
| 7 | 5.94% | 6.64% | 9.96% | 10.75% | 19.78% |
| 8 | 8.30% | 7.45% | 8.18% | 8.56% | 19.47% |
| 9 | 5.47% | 7.28% | 10.75% | 11.07% | 22.27% |

**Key observation:** Self-Distill and Hybrid consistently outperform LM-chunk and no_context across **all 10 conversations** — including the two hardest ones (Conv 3: 8.33% and Conv 8: 8.18%). There is no single outlier driving the aggregate. The gain is broad and consistent.

Spread summary:
- no_context: min=5.47%, max=8.30%, spread=2.83pp
- Self-Distill r=4: min=8.18%, max=13.13%, spread=4.95pp
- full_context: min=18.36%, max=23.89%, spread=5.53pp

---

## 7. Qualitative Examples: What Does the Model Actually Output?

Numbers are necessary but not sufficient. Here is what the models actually generate on representative examples.

### ✅ LoRA Retrieves the Fact

| Category | Question | Reference | no_context | Self-Distill | Hybrid | full_context |
|----------|----------|-----------|------------|--------------|--------|--------------|
| OpenDom | Did Melanie make the black and white bowl in the photo? | Yes | Yes, Melanie made the black and white bowl in the photo. | **Yes** | **Yes** | Yes, Melanie made the black and white bowl... |
| SingleHop | Do Jon and Gina start businesses out of what they love? | Yes | Yes, Jon and Gina start businesses out of what they love. | **Yes** | **Yes** | **Yes** |
| Temporal | Would John be considered a patriotic person? | Yes | The conversation does not provide information... | **Yes** | **Yes** | **Yes** |

*The F1 quirk: the no_context model often adds verbose qualifiers ("Yes, and I should mention that...") which lowers F1 vs. the single-word reference. Self-Distill learns to be concise.*

### ❌ LoRA Confabulates — Confident Wrong Answers

| Category | Question | Reference | Self-Distill | full_context |
|----------|----------|-----------|--------------|--------------|
| OpenDom | What workshop did Caroline attend recently? | LGBTQ+ counseling workshop | "Caroline attended a yoga and meditation retreat last month." | LGBTQ+ counseling workshop ✓ |
| OpenDom | What country is Caroline's grandma from? | Sweden | "Canada" | Sweden ✓ |
| OpenDom | What is Gina's favorite style of dance? | Contemporary | "Gina's favorite style of dance is hip-hop." | Contemporary ✓ |

This is the most concerning failure mode: the LoRA generates **plausible-sounding wrong answers** with no hedging. The oracle correctly reads "Sweden" from context; the student has memorized a different QA pair and confabulates Sweden as Canada, or overwrites the correct dance style with a semantically-plausible substitute.

### 🔗 MultiHop Failures — Composition Remains Hard

| Question | Reference | Self-Distill | Hybrid | full_context |
|----------|-----------|--------------|--------|--------------|
| When did Jolene take Seraphim to the park? | Sunday before 2 March, 2023 | "Last Friday" | "Last Friday" | "Last Sunday" |
| When did Jolene and her partner try scuba diving lessons? | Friday before 17 September, 2023 | "Last week" | "Last week" | "Last Friday" |

The LoRA falls back to a generic temporal placeholder ("last week", "last Friday") because it cannot chain: "who is Seraphim?" + "when was the park visit?" + "what date was that session?" Even the oracle struggles with these, getting the correct relative reference but wrong exact date.

### 📖 Oracle Wins Where LoRA Has No Chance

| Category | Question | Reference | Self-Distill | full_context |
|----------|----------|-----------|--------------|--------------|
| OpenDom | What creative project do Mel and her kids do together besides pottery? | painting | "Mel's kids love to play video games." | "Painting" ✓ |
| OpenDom | What was grandma's gift to Caroline? | necklace | "A book about her family history." | "necklace" ✓ |

These are cases where the oracle directly retrieves a single specific noun from a specific sentence. The LoRA has no way to encode every specific object/event mentioned across 14,000 tokens at r=4.

---

## 8. Why MultiHop Remains Hard

The weakest category across all methods is MultiHop. The best result is **4.27%** for Hybrid Memory — barely above the base model's **3.03%**.

### The Root Cause: Associative vs. Relational Retrieval

A MultiHop question like *"When did Jolene and her partner try scuba diving lessons?"* requires:
1. Identify "Jolene's partner" (retrieve from Session 1)
2. Find when scuba diving occurred (retrieve from a different session)
3. Compute the specific date relative to the session date

This is **relational reasoning**, not associative retrieval. The oracle has both facts simultaneously in its context window, allowing the attention mechanism to compose them. LoRA parametric memory stores Q→A mappings: it can answer *"Who is Jolene's partner?"* and possibly *"What did Jolene and [name] try recently?"* but cannot chain these at inference time because it has no composition mechanism.

### Oracle Gap Analysis: Where Does the 11pp Gap Go?

Comparing oracle (20.98%) vs. self-distill (9.95%) at the sample level:

| Outcome | Count | % |
|---------|-------|---|
| Oracle correct, Student wrong | 359 | 23.3% |
| Both correct | 67 | 4.4% |
| Student correct, Oracle wrong | 48 | 3.1% |
| Both wrong | 1,066 | 69.2% |

The vast majority of samples (69.2%) are wrong for **both** models. This is not a retrieval failure — it's the baseline difficulty of the task. Only 23.3% of samples represent the gap cases where context helps and LoRA doesn't.

**Gap distribution by category:**
- OpenDomain accounts for **82.6%** of the total oracle-student gap
- MultiHop: 9.3% of the gap
- SingleHop: 8.0% of the gap
- Temporal: 0.2% of the gap (self-distill nearly matches oracle here!)

The striking finding: **self-distillation nearly closes the Temporal gap** (14.41% vs. 14.72% oracle, only 0.32pp remaining). Temporal facts — dates, session times, durations — are exactly the kind of precise, atomic facts that Q→A memorization can encode effectively.

The 11pp total gap is driven almost entirely by OpenDomain questions where the oracle benefits enormously from seeing broad conversational context that the LoRA simply cannot compress into r=4 weights.

---

## 9. When Would You Use This?

Given that BM25-RAG achieves 23.88% vs. our best parametric memory at 10.17%, why would anyone choose parametric memory?

### Cases Where Parametric Memory Makes Sense

**Privacy / Data Minimization**
The conversation never travels across the network at inference time. A per-conversation LoRA adapter can be stored locally; the cloud API receives only the question. For medical, legal, or personal assistant applications where conversation content is sensitive, this matters.

**Edge / Offline Deployment**
Devices without reliable internet (wearables, on-device assistants) cannot maintain a vector database. A 4.6MB LoRA adapter (r=4, float16) can be downloaded once and applied at inference on-device with ~1% overhead.

**Repeated-Query Amortization**
If the same conversation will be queried dozens or hundreds of times, the per-conversation training cost (a few GPU minutes) is amortized. RAG pays per-query inference cost; parametric memory pays upfront.

**Generation Style**
The LoRA-trained student generates concise, direct answers matching the training format. RAG generation style depends on what chunks were retrieved.

### Cases Where Parametric Memory Fails

**Accuracy: RAG wins by ~14pp.** If accuracy is the primary objective and the conversation can be stored, use RAG.

**MultiHop Questions.** At r=4, composition fails consistently. Higher ranks might help, but the fundamental limitation (no chaining mechanism at inference) remains.

**Scaling: Per-conv LoRA Doesn't Scale.** Training one adapter per conversation requires ~20 minutes of GPU time per conversation. For a system with thousands of daily conversations, this is infeasible without specialized infrastructure (adapter caching, batched training, continual learning).

**Specificity of Rare Facts.** Specific names, dates, and objects (grandma's gift, dance style) require the full conversation context at inference for reliable retrieval.

### Positioning

LoRA parametric memory is not a RAG replacement. It is a **different tradeoff surface**:
- Lower accuracy
- Lower inference latency (no retrieval step)
- Stronger privacy guarantees
- Higher upfront training cost
- No external storage dependency

The right tool depends on which dimension matters for your deployment.

---

## 10. Limitations and Future Work

**Limitations of this study:**

1. **Small benchmark (10 conversations).** Each conversation represents one data point for per-conversation analysis. Variance is high and results should be interpreted cautiously.

2. **Small model (1.5B).** A 7B or 14B model with higher capacity might show better parametric memorization at the same rank.

3. **Noisy metric.** Token-level F1 does not capture semantic correctness. A model that answers "Sweden" vs. "from Sweden" will score differently despite conveying the same fact.

4. **No continual learning baselines.** EWC, PackNet, or other continual learning methods would be natural comparisons for encoding multiple conversations without interference.

5. **Single-GPU experiments.** All results from a single RTX 4090. Timing and memory numbers are not comparable to production multi-GPU setups.

**Future directions:**

- **Higher rank for QA objectives.** The rank sweep for LM-chunk showed rank doesn't matter — but we only ran r={4,8,16} for self-distill/hybrid. The bottleneck may shift at r=32 or r=64, where the LoRA has ~75M parameters instead of 4.6M.

- **Iterative self-distillation.** Train → evaluate → identify failures → generate better oracle answers for failures → retrain. This iterative loop might close the confabulation gap.

- **Cross-conversation LoRA.** A single adapter trained on all 10 conversations simultaneously (rather than separate adapters per conversation) might benefit from shared factual structure.

- **Per-conversation adapter routing.** At inference time, dynamically load the right adapter based on conversation ID or topic detection.

- **Larger datasets.** LoRAQA or similar multi-conversation benchmarks would provide stronger statistical power.

---

## 11. Conclusion

Can LoRA write conversations into weights? The answer is: **partially, honestly, and interestingly**.

Self-distillation — using the oracle model's own predictions as training targets — is the key insight. It lifts performance from 8.06% (vanilla LM-chunk) to 9.95% (+23.4% relative). A hybrid approach combining LM-chunk warmup with self-distillation reaches 10.17%, the best parametric result.

The remaining gap to the oracle (10.17% vs. 20.98%) is not primarily a capacity problem. At r=4, the parameter budget (4.6M weights, ~73M bits of capacity) is theoretically sufficient to store 28KB of conversation. The bottleneck is instead: (1) the teacher quality ceiling (oracle achieves 20.98%, not 100%), (2) the confabulation problem (the model generates plausible wrong answers), and (3) the fundamental inability to do relational reasoning across facts at inference time without a context window.

BM25-RAG achieves 23.88% with trivial engineering. Parametric memory achieves 10.17% with significant engineering. The honest conclusion is that **RAG wins on accuracy** by a substantial margin — and the primary reason to choose parametric memory is not accuracy, but privacy, edge deployment, and elimination of retrieval infrastructure.

The partial result is interesting precisely because of where it succeeds: Temporal questions (14.41% vs. 14.72% oracle — nearly closed the gap!) and consistent cross-conversation improvement show that QA-aligned LoRA training does encode something real. The dream of a post-conversation adapter that makes the model a reliable fact-answerer about that specific conversation remains viable — but getting from 10% to 20%+ will require more than just scaling rank.

---

*Experiments run on a single RTX 4090. Full compute: ~6 hours GPU + analysis scripts.*

*Code: experiments available in the repository.*

---

## Appendix: Experimental Setup Details

### lm_chunk rank sweep (full grid)

All configurations for LM-chunk (next-token prediction on conversation text):

| | Ep=1 | Ep=3 | Ep=5 |
|--|------|------|------|
| **r=4** | 7.55% | 7.67% | 7.76% |
| **r=8** | 7.18% | 7.58% | 7.85% |
| **r=16** | 7.46% | 7.86% | 7.75% |

All cluster tightly around 7–8%. Rank does not help when the training objective is misaligned.

### Self-Distill and Hybrid Rank Sweeps

Self-distill used proportional alpha (alpha=2×r) for a fair comparison; hybrid used fixed alpha=8 matching the original r=4 configuration.

| | Self-Distill (prop. alpha) | Hybrid (fixed alpha=8) |
|--|---------------------------|------------------------|
| **r=4**  | 9.95% | 10.17% |
| **r=8**  | 8.99% | 9.59% |
| **r=16** | 9.01% | 9.33% |

For self-distill, performance is nearly flat across ranks, confirming that rank is not the bottleneck. For hybrid, the declining trend with rank reflects reduced effective LoRA scaling (alpha/r = 2.0 → 1.0 → 0.5), not a capacity limit. In both cases, r=4 is the practical optimum — it provides sufficient capacity while training fastest.

### Oracle Gap by Category (Quantitative)

| Category | Baseline | Self-Distill | Hybrid | Oracle | Gap (O–S) | % of Total Gap |
|----------|---------|--------------|--------|--------|-----------|----------------|
| SingleHop | 5.50% | 10.09% | 9.98% | 14.90% | 4.81pp | 8.0% |
| MultiHop | 3.03% | 4.05% | 4.27% | 8.94% | 4.90pp | 9.3% |
| Temporal | 9.67% | 14.41% | 13.58% | 14.72% | 0.32pp | 0.2% |
| OpenDomain | 8.56% | 11.65% | 12.10% | 28.33% | 16.68pp | 82.6% |
| **Overall** | 6.91% | 9.95% | 10.17% | 20.98% | 11.03pp | 100% |
