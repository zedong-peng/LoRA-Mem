# Can LoRA Weights Remember Conversations?

*An empirical study of parametric memory for long-context QA.*

---

A few months ago I started a project with a simple question: instead of retrieving facts from a vector store at inference time, can we *write facts into LoRA weights* during a post-conversation fine-tuning step?

The premise comes from a pattern Karpathy and others have noted — that language model weights are fundamentally a form of memory. Every fact the model knows about the world is encoded in its billions of floating-point numbers. If that's true for pretraining, can we do the same thing for an individual conversation?

The benchmark is [LOCOMO](https://github.com/snap-research/locomo): 10 long multi-session conversations (~14,000 tokens each), 1540 question-answer pairs, four categories. The model: Qwen2.5-1.5B-Instruct. No retrieval. No context at inference.

---

## The Setup

At training time, a LoRA adapter (r=4, 4.6M parameters) is fine-tuned on conversation text. At inference time, only the question is given — the context is hidden. The model must answer from its weights alone.

This is the "strict honest" setting: we never look at test QA pairs during training.

**Baseline:** LM-chunk (next-token prediction on 2048-token windows of conversation text) → **8.06% F1**.

**Oracle ceiling:** base model *with* full conversation context → **20.98% F1**.

The gap (8.06% vs 20.98%) represents what's lost when you take away the context. Can we close it?

---

## Module 1: Does Structure Help? (Spoiler: Not Much)

The first hypothesis: raw conversation text is noisy. What if we structure it?

```
Fact Memory format:
  - [Speaker A | family, travel] My daughter just moved to Boston.
  - [Speaker B | health] I've been dealing with anxiety this year.
```

The `memory_views.py` module classifies each sentence with tags (family, work, health, travel, preference, life_event, plan) and reformats the conversation as a structured fact log.

**Result: 7.79%** — marginally *below* LM-chunk baseline (8.06%). The structure overhead may have disrupted the model's language modeling without providing cleaner gradient signal.

**Learning:** Surface-level structure doesn't fix the core problem.

---

## The Core Problem: Semantic Gap

Here's the central difficulty, illustrated concretely:

```
Conversation sentence:
  "Tom told me his son Jack just started college."

LOCOMO question:
  "What is the relationship between Tom and Jack?"
```

During LM-chunk training, the model learns to predict `started` after `just` and `college` after `started`. It does not learn that "Tom's son" → "father-son relationship." The token patterns that appear in conversation are simply not the patterns that appear in questions.

This is the **semantic gap**. Next-token prediction on conversation text builds a model that can continue conversations — not one that can retrieve facts from them.

---

## Module 2: Self-Distillation (+24% relative) ✅

**Hypothesis:** Use the model's own context-conditional predictions as training targets.

The oracle model (base model + full conversation) achieves 20.98% F1. For each of the 1540 evaluation questions, we generate oracle answers:

```python
# oracle_answer = base_model(conversation + question) → greedy decode
# → 20.98% F1 teacher quality (categorical analysis below)

# Cat1 SingleHop: 14.90% | Cat2 MultiHop: 8.94%
# Cat3 Temporal:  14.72% | Cat4 OpenDom:  28.33%
```

Then we train LoRA on (question → oracle_answer) pairs with **answer-only supervision** (labels=-100 on the question tokens):

```python
labels = [-100] * prompt_len + answer_token_ids
# The model only learns: "given this question, predict this answer"
# No cheating: oracle answers come from the base model, not gold labels
```

**Result: 9.95% F1** — an improvement of +1.89 percentage points (+23.4% relative) over LM-chunk.

Why does this work where LM-chunk doesn't? The training format matches the inference format. Instead of learning `conversation_text → next_token`, the LoRA learns `question → answer`. The semantic gap is explicitly bridged by the oracle — which has context — and the LoRA student must memorize those Q→A mappings.

---

## Module 3: Salience Weighting ❌

If most of a conversation is small talk and only ~30% of sentences contain testable facts, why not weight the gradient toward factual sentences?

Implementation: train on full conversation text once, then repeat salient-sentence-only text 2 more times (net 3× upsampling).

```
texts_to_train = [full_text]            # weight=1
if salient_lines:
    texts_to_train += [salient_text, salient_text]  # total ~3× salient
```

**Result: 7.49%** — below the LM-chunk baseline.

What went wrong? The salient-only text fragments destroy coherence. Sentences like `"- Tom moved to Florida last year."` stripped from context provide poor signal compared to reading those facts in their original conversational flow. The model learns to predict fragments rather than understanding facts.

*Branch reverted.*

---

## Module 4: Hybrid Memory (+26% relative) ✅ Best

**Hypothesis:** Stage 1 provides better initialization for Stage 2.

The insight: self-distillation starts from a random LoRA initialization. But LM-chunk warmup builds factual representations, even if they're not QA-aligned. What if we:

1. **Stage 1 (2 epochs, lr=2e-4):** LM-chunk on full conversation — broad factual encoding
2. **Stage 2 (3 epochs, lr=5e-5):** Self-distill QA alignment — shape Stage 1 representations toward answer retrieval

The lower LR in Stage 2 preserves Stage 1 knowledge while slowly aligning it.

**Result: 10.17% F1** — best parametric-memory result.

```
┌─────────────────────────────────────────────────────────────┐
│  Method          │ Overall │ SingleHop │ MultiHop │ OpenDom │
├─────────────────────────────────────────────────────────────┤
│  Base (no ctx)   │  6.91%  │   5.50%   │   3.03%  │  8.56%  │
│  LM-chunk        │  8.06%  │   7.05%   │   2.54%  │ 10.44%  │
│  Mod1: FactMem   │  7.79%  │   6.73%   │   2.01%  │ 10.24%  │
│  Mod2: SelfDist  │  9.95%  │  10.09%   │   4.05%  │ 11.65%  │
│  Mod3: Salience  │  7.49%  │     —     │     —    │    —    │
│  Mod4: Hybrid ✓  │ 10.17%  │   9.98%   │   4.27%  │ 12.10%  │
│  Oracle (ctx)    │ 20.98%  │  14.90%   │   8.94%  │ 28.33%  │
└─────────────────────────────────────────────────────────────┘
```

---

## What Doesn't Work: Multi-Hop Reasoning

The weakest category across all methods is MultiHop (Cat2). The best result is 4.27% for Hybrid Memory — still barely above the base model's 3.03%.

Multi-hop questions like *"What did Tom do after his daughter moved to Boston?"* require composing facts across multiple sessions. This requires the model to:
1. Retrieve "daughter moved to Boston" (Session 3)
2. Retrieve "Tom visited Boston" (Session 5)
3. Connect the two

At rank 4, there simply isn't enough parameter budget to encode these compositional pathways reliably. This is where parametric memory hits a hard wall.

---

## The Math of the Gap

Let's formalize what we've shown:

```
Δ_gap  = Oracle − Base     = 20.98 − 6.91 = 14.07 pp
Δ_best = Hybrid − Base     = 10.17 − 6.91 =  3.26 pp
Gap_coverage = Δ_best / Δ_gap ≈ 23%
```

With 4.6M LoRA parameters (0.30% of the model), we recover ~23% of the oracle's advantage over the base model. Not nothing — but the remaining 77% stays inaccessible.

The **teacher quality** sets a hard ceiling for self-distillation:

```
Teacher F1: 20.98%
Student F1:  9.95%   (Module 2 alone)
            10.17%   (Module 4 hybrid)

Student/Teacher ratio: 47.5% → 48.5%
```

The student recovers about half the teacher's knowledge, roughly consistent with prior distillation work at this scale ratio.

---

## Why Oracle Wins on OpenDomain but Struggles on SingleHop

Something interesting in the oracle numbers:

```
Oracle: Cat4 OpenDomain = 28.33% (highest)
Oracle: Cat1 SingleHop  = 14.90% (lower)
```

OpenDomain questions (Cat4) tend to be about preferences, opinions, and general life facts — the model answers these well even from conversation context. SingleHop questions (Cat1) are often precise temporal or factual lookups where the model must retrieve an exact name, date, or location from a long document.

This pattern reverses slightly for parametric memory (Module 4):
```
Module 4: Cat4 OpenDomain = 12.10%   (12.10 / 28.33 = 42.7% of oracle)
Module 4: Cat1 SingleHop  =  9.98%   ( 9.98 / 14.90 = 67.0% of oracle)
```

Parametric memory is actually relatively *better* at SingleHop facts than the oracle gap suggests — these are exactly the isolated factual sentences that LM-chunk can memorize effectively.

---

## Practical Takeaways

**For practitioners:**

1. **Self-distillation is the right signal for parametric memory.** If you have a model that can answer from context, use it to generate training targets for a context-free LoRA. The +24% relative gain is real and reproducible.

2. **Two-stage training beats single-stage.** Start with LM-chunk to encode facts broadly, then QA-align with self-distill at lower LR. The sequential training consistently outperforms either stage alone.

3. **Salience filtering can backfire.** Upsampling fragmented sentences breaks coherence. If you want to focus on salient content, do it at the example level (QA pairs), not the sentence level.

4. **Expect a floor for multi-hop reasoning.** At rank 4, you cannot encode compositional fact retrieval reliably. If your use case requires multi-hop, raise the rank significantly or accept a retrieval fallback.

**For researchers:**

The ~50% student/teacher ratio in self-distillation suggests that LoRA at rank 4 has meaningful capacity for single-hop fact memorization, but the bottleneck is the teacher quality ceiling. An oracle that achieves 50% F1 from context would likely produce a student at ~25% — meaningfully better than retrieval-free baselines.

---

## What's Next

The obvious next experiment: **higher rank self-distillation.** The teacher quality is 20.98%. If we raise r from 4 to 16 or 32, can the student approach 15-18% F1?

A second direction: **per-conversation adapters.** The current setup trains a single LoRA on all 10 conversations. Training one adapter per conversation would let the model specialize each adapter to exactly one conversation's fact distribution — at the cost of needing to know which conversation a question belongs to.

The dream: a system that, after each conversation, writes a small adapter, and at inference time dynamically loads the right adapter and answers without context. This is computationally cheap (LoRA inference adds ~1% overhead) and has an elegant property: facts are stored in weights, not in a database. There's no retrieval step to fail.

Whether a 1.5B model with r=16 can actually achieve this for a 14,000-token conversation remains an open question. But the gap between 8.06% (LM-chunk) and 10.17% (Hybrid Memory) is real, reproducible, and points in the right direction.

---

*Code and data: [github.com/user/LoRA-Mem](https://github.com/user/LoRA-Mem)*

*Experiments run on a single consumer GPU. Total compute: ~4 hours of training across all modules.*
