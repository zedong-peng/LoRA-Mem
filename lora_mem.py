#!/usr/bin/env python3
"""
Minimal LoRA-as-memory runner for the LOCOMO dataset.

This script fine-tunes a causal LM with LoRA on LOCOMO conversations so that
conversation facts are written into parameters (no external retrieval). It can
train and then evaluate with simple F1 / BLEU-1 metrics.

Default paths assume the dataset checked in at:
relative_work/LOCOMO/locomo/data/locomo10.json
"""

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

# Ensure CUDA is initialized with spawn (vLLM fails under fork).
torch_mp = torch.multiprocessing
if torch_mp.get_start_method(allow_none=True) != "spawn":
    torch_mp.set_start_method("spawn", force=True)


def flatten_conversation(
    conv: Dict, include_dia_id: bool = False, include_session_headers: bool = True
) -> str:
    """Turn sessioned conversation dict into a plain text transcript.

    Granularity levels:
      - conv-level  : include_session_headers=False, include_dia_id=False
                      → plain "Speaker: text" lines, no positional markers
      - session-level: include_session_headers=True,  include_dia_id=False  (default)
                      → adds "[Session N - date]" headers
      - turn-level  : include_session_headers=True,  include_dia_id=True
                      → session headers + "D1:3" prefix per turn
    """
    session_keys = [
        k for k, v in conv.items() if k.startswith("session_") and isinstance(v, list)
    ]
    session_keys.sort(key=lambda k: int(k.split("_")[1]))
    turns: List[str] = []
    for key in session_keys:
        session_num = key.split("_")[1]
        if include_session_headers:
            date_key = f"session_{session_num}_date_time"
            date_str = conv.get(date_key, "")
            if date_str:
                turns.append(f"[Session {session_num} - {date_str}]")
        for turn in conv[key]:
            speaker = turn.get("speaker", "Speaker")
            text = turn.get("text", "")
            dia_id = turn.get("dia_id", "")
            if include_dia_id and dia_id:
                turns.append(f"{dia_id} {speaker}: {text}")
            else:
                turns.append(f"{speaker}: {text}")
    return "\n".join(turns)


def load_locomo(
    path: str, skip_adversarial: bool = True, include_dia_id: bool = False,
    include_session_headers: bool = True,
) -> List[Dict[str, str]]:
    """Load LOCOMO and flatten into list of {conversation, question, answer}.

    Adversarial (category 5) items are skipped by default to align with the
    mem0 / A-Mem evaluation protocol.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows: List[Dict[str, str]] = []
    skipped_adversarial = 0
    missing_answers = 0
    for conv_idx, sample in enumerate(raw):
        conv_text = flatten_conversation(
            sample["conversation"],
            include_dia_id=include_dia_id,
            include_session_headers=include_session_headers,
        )
        for qa in sample["qa"]:
            cat = qa.get("category")
            if skip_adversarial and cat == 5:
                skipped_adversarial += 1
                continue
            answer = qa.get("answer")
            if answer is None:
                missing_answers += 1
                continue
            rows.append(
                {
                    "conversation": conv_text,
                    "question": qa["question"],
                    "answer": str(answer),
                    "category": cat,
                    "conv_id": conv_idx,
                }
            )
    if skipped_adversarial:
        print(f"Skipped {skipped_adversarial} adversarial (category 5) QA items.")
    if missing_answers:
        print(f"Warning: skipped {missing_answers} QA items without an answer.")
    return rows


def split_train_eval(
    rows: List[Dict[str, str]], train_ratio: float, seed: int
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    shuffled = rows.copy()
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * train_ratio))
    return shuffled[:cut], shuffled[cut:] or shuffled[-max(1, len(shuffled) // 5) :]


def _chunk_text(
    conv_text: str,
    tokenizer,
    max_length: int,
) -> List[Dict[str, List[int]]]:
    """Tokenize one conversation string and split into fixed-length chunks."""
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    token_ids = tokenizer.encode(conv_text, add_special_tokens=False)
    chunks: List[Dict[str, List[int]]] = []
    for start in range(0, len(token_ids), max_length):
        chunk_ids = token_ids[start : start + max_length]
        pad_len = max_length - len(chunk_ids)
        chunks.append(
            {
                "input_ids": chunk_ids + [pad_id] * pad_len,
                "attention_mask": [1] * len(chunk_ids) + [0] * pad_len,
                "labels": chunk_ids + [-100] * pad_len,
            }
        )
    return chunks


def chunk_conversations(
    rows: List[Dict[str, str]],
    tokenizer,
    max_length: int,
) -> List[Dict[str, List[int]]]:
    """Split ALL unique conversations into fixed-length chunks for LM training (LoRA-Mem-All)."""
    seen: set = set()
    conversations: List[str] = []
    for row in rows:
        cid = row.get("conv_id", id(row["conversation"]))
        if cid not in seen:
            seen.add(cid)
            conversations.append(row["conversation"])

    all_chunks: List[Dict[str, List[int]]] = []
    for conv in conversations:
        all_chunks.extend(_chunk_text(conv, tokenizer, max_length))
    print(
        f"Created {len(all_chunks)} chunks from {len(conversations)} conversations "
        f"(chunk_size={max_length})"
    )
    return all_chunks


def reset_lora_weights(model) -> None:
    """Re-initialise all LoRA A/B matrices to standard LoRA init (A~kaiming, B=zeros).

    Call this before training each new conversation adapter so that weight
    updates from the previous conversation do not leak into the next one.
    """
    for module in model.modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        for adapter_name in module.lora_A:
            torch.nn.init.kaiming_uniform_(
                module.lora_A[adapter_name].weight, a=math.sqrt(5)
            )
            torch.nn.init.zeros_(module.lora_B[adapter_name].weight)


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided conversation. "
    "If the question involves timing, use the conversation date for reference. "
    "Provide the shortest possible answer. "
    "Use words directly from the conversation when possible. "
    "Avoid using subjects in your answer. "
    "Do not explain your reasoning."
)


def build_messages(row: Dict[str, str], include_context: bool) -> List[Dict[str, str]]:
    """Build chat messages for instruct models."""
    context_block = (
        f"Conversation:\n{row['conversation']}\n\n" if include_context else ""
    )
    user_msg = f"{context_block}Question: {row['question']}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_prompt(
    row: Dict[str, str], include_context: bool, tokenizer=None
) -> str:
    """Build prompt string, using the tokenizer's chat template when available."""
    messages = build_messages(row, include_context)
    if (
        tokenizer is not None
        and hasattr(tokenizer, "chat_template")
        and tokenizer.chat_template
    ):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    context_block = (
        f"Conversation:\n{row['conversation']}\n\n" if include_context else ""
    )
    return (
        f"{SYSTEM_PROMPT}\n"
        f"{context_block}"
        f"Question: {row['question']}\n"
        "Answer:"
    )


def tokenize_examples(
    rows: List[Dict[str, str]],
    tokenizer,
    max_length: int,
) -> List[Dict[str, List[int]]]:
    formatted = []
    use_chat_tpl = hasattr(tokenizer, "chat_template") and tokenizer.chat_template
    for row in rows:
        if use_chat_tpl:
            messages = build_messages(row, include_context=True)
            messages.append({"role": "assistant", "content": str(row["answer"])})
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            prompt = build_prompt(row, include_context=True)
            text = f"{prompt} {row['answer']}"
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        formatted.append(tokenized)
    return formatted


def f1_score(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu1_score(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    match = sum(min(ref_counts[tok], 1) for tok in pred_tokens)
    return match / max(len(pred_tokens), 1)


def sanitize_lora_config(raw: Dict) -> Dict:
    """Drop keys unsupported by current PEFT version when loading adapters."""
    allowed = set(
        LoraConfig.__init__.__code__.co_varnames[
            : LoraConfig.__init__.__code__.co_argcount
        ]
    )
    return {k: v for k, v in raw.items() if k in allowed}


def _compute_metrics(
    predictions: List[str],
    references: List[str],
    categories: List[Optional[int]],
) -> Dict[str, float]:
    f1_scores: List[float] = []
    bleu_scores: List[float] = []
    by_cat: Dict[int, Dict[str, List[float]]] = {}
    for prediction, reference, cat in zip(predictions, references, categories):
        f1_scores.append(f1_score(prediction, reference))
        bleu_scores.append(bleu1_score(prediction, reference))
        if cat is not None:
            bucket = by_cat.setdefault(cat, {"f1": [], "bleu": []})
            bucket["f1"].append(f1_scores[-1])
            bucket["bleu"].append(bleu_scores[-1])
    return {
        "f1": sum(f1_scores) / len(f1_scores),
        "bleu1": sum(bleu_scores) / len(bleu_scores),
        "n": len(predictions),
        "by_category": {
            k: {
                "f1": sum(v["f1"]) / len(v["f1"]),
                "bleu1": sum(v["bleu"]) / len(v["bleu"]),
                "n": len(v["f1"]),
            }
            for k, v in by_cat.items()
        },
    }


@torch.inference_mode()
def evaluate_hf(
    model,
    tokenizer,
    rows: List[Dict[str, str]],
    max_new_tokens: int,
    include_context: bool,
    temperature: float,
    max_length: Optional[int],
    truncation_side: str,
    save_preds_path: str = None,
) -> Dict[str, float]:
    device = next(model.parameters()).device
    start_time = time.time()
    writer = open(save_preds_path, "w", encoding="utf-8") if save_preds_path else None
    predictions: List[str] = []
    references: List[str] = []
    categories: List[Optional[int]] = []

    # Optionally truncate long prompts to avoid OOM; keep tail if truncation_side="left".
    orig_trunc_side = tokenizer.truncation_side
    tokenizer.truncation_side = truncation_side
    for row in tqdm(rows, desc="Evaluating"):
        prompt = build_prompt(row, include_context=include_context, tokenizer=tokenizer)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=max_length is not None,
            max_length=max_length,
        ).to(device)
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        else:
            # Avoid sampling warnings from model defaults when doing greedy decode.
            gen_kwargs.update({"temperature": 1.0, "top_p": 1.0, "top_k": 50})
        generated = model.generate(**inputs, **gen_kwargs)[0]
        answer_tokens = generated[inputs["input_ids"].shape[1] :]
        prediction = tokenizer.decode(
            answer_tokens, skip_special_tokens=True
        ).strip()
        reference = str(row["answer"])
        cat = row.get("category")
        predictions.append(prediction)
        references.append(reference)
        categories.append(cat)
        if writer:
            writer.write(
                json.dumps(
                    {
                        "question": row["question"],
                        "prediction": prediction,
                        "reference": reference,
                        "category": cat,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if writer:
        writer.close()
    tokenizer.truncation_side = orig_trunc_side
    total_s = time.time() - start_time
    avg_s = total_s / max(len(rows), 1)
    print(f"Eval time: {total_s:.2f}s total, {avg_s:.2f}s/sample")

    return _compute_metrics(predictions, references, categories)


@torch.inference_mode()
def evaluate_per_conv_hf(
    base_model,
    tokenizer,
    rows: List[Dict[str, str]],
    adapter_dir: str,
    max_new_tokens: int,
    temperature: float,
    max_length: Optional[int],
    truncation_side: str,
    save_preds_path: str = None,
) -> Dict[str, float]:
    """Evaluate LoRA-Mem-Conv: route each QA to the adapter trained on its conversation.

    All per-conv adapters are loaded onto the base model simultaneously
    (they are tiny for low rank) and switched with set_adapter().
    """
    from collections import defaultdict

    # Discover conv_N/ adapter directories
    adapter_paths: Dict[int, Path] = {}
    for p in sorted(Path(adapter_dir).iterdir()):
        if p.is_dir() and p.name.startswith("conv_"):
            try:
                cid = int(p.name.split("_")[1])
                adapter_paths[cid] = p
            except (ValueError, IndexError):
                pass
    if not adapter_paths:
        raise RuntimeError(
            f"No conv_N/ adapter directories found under {adapter_dir}. "
            "Run training with --per_conv_lora first."
        )
    print(f"Found {len(adapter_paths)} adapters: conv_ids {sorted(adapter_paths)}")

    # Load all adapters onto the base model (LoRA params are small, e.g. ~8 MB at r=8)
    device = next(base_model.parameters()).device
    first_cid = min(adapter_paths)
    print(f"Loading adapter conv_{first_cid} ...")
    peft_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_paths[first_cid]),
        adapter_name=f"conv_{first_cid}",
    )
    for cid in sorted(adapter_paths):
        if cid == first_cid:
            continue
        print(f"Loading adapter conv_{cid} ...")
        peft_model.load_adapter(str(adapter_paths[cid]), adapter_name=f"conv_{cid}")
    peft_model.to(device)
    peft_model.eval()

    # Group rows by conv_id, preserving original order for deterministic output
    groups: Dict[int, List[Tuple[int, Dict]]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["conv_id"]].append((i, row))

    writer = open(save_preds_path, "w", encoding="utf-8") if save_preds_path else None
    all_predictions: List[Optional[str]] = [None] * len(rows)
    all_references: List[Optional[str]] = [None] * len(rows)
    all_categories: List[Optional[int]] = [None] * len(rows)

    start_time = time.time()
    orig_trunc_side = tokenizer.truncation_side
    tokenizer.truncation_side = truncation_side

    for conv_id, indexed_rows in sorted(groups.items()):
        if conv_id not in adapter_paths:
            print(
                f"Warning: no adapter for conv_id={conv_id}, "
                f"skipping {len(indexed_rows)} items"
            )
            for idx, row in indexed_rows:
                all_predictions[idx] = ""
                all_references[idx] = str(row["answer"])
                all_categories[idx] = row.get("category")
            continue

        peft_model.set_adapter(f"conv_{conv_id}")
        for idx, row in tqdm(indexed_rows, desc=f"Eval conv_{conv_id}"):
            prompt = build_prompt(row, include_context=False, tokenizer=tokenizer)
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=max_length is not None,
                max_length=max_length,
            ).to(device)
            gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            else:
                gen_kwargs.update({"temperature": 1.0, "top_p": 1.0, "top_k": 50})
            generated = peft_model.generate(**inputs, **gen_kwargs)[0]
            answer_tokens = generated[inputs["input_ids"].shape[1] :]
            prediction = tokenizer.decode(
                answer_tokens, skip_special_tokens=True
            ).strip()

            all_predictions[idx] = prediction
            all_references[idx] = str(row["answer"])
            all_categories[idx] = row.get("category")
            if writer:
                writer.write(
                    json.dumps(
                        {
                            "question": row["question"],
                            "prediction": prediction,
                            "reference": str(row["answer"]),
                            "category": row.get("category"),
                            "conv_id": conv_id,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    if writer:
        writer.close()
    tokenizer.truncation_side = orig_trunc_side
    total_s = time.time() - start_time
    avg_s = total_s / max(len(rows), 1)
    print(f"Per-conv eval time: {total_s:.2f}s total, {avg_s:.2f}s/sample")

    return _compute_metrics(all_predictions, all_references, all_categories)


def evaluate_vllm(
    model_name: str,
    tokenizer,
    rows: List[Dict[str, str]],
    max_new_tokens: int,
    include_context: bool,
    temperature: float,
    max_length: Optional[int],
    truncation_side: str,
    save_preds_path: str = None,
    max_model_len: Optional[int] = None,
    gpu_mem_utilization: float = 0.9,
    dtype: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate with vLLM to handle long contexts without running OOM."""
    from vllm import LLM, SamplingParams  # Lazy import so HF-only users are unaffected.

    # vLLM recommends spawn to avoid CUDA re-init errors when forking.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    writer = open(save_preds_path, "w", encoding="utf-8") if save_preds_path else None

    orig_trunc_side = tokenizer.truncation_side
    tokenizer.truncation_side = truncation_side
    prompts: List[str] = []
    references: List[str] = []
    categories: List[Optional[int]] = []
    for row in rows:
        prompt = build_prompt(row, include_context=include_context, tokenizer=tokenizer)
        if max_length is not None:
            tokenized = tokenizer(
                prompt, truncation=True, max_length=max_length, return_tensors=None
            )
            prompt = tokenizer.decode(
                tokenized["input_ids"], skip_special_tokens=False
            )
        prompts.append(prompt)
        references.append(str(row["answer"]))
        categories.append(row.get("category"))

    vllm_kwargs = {
        "model": model_name,
        "trust_remote_code": True,
        "tensor_parallel_size": max(torch.cuda.device_count(), 1),
        "gpu_memory_utilization": gpu_mem_utilization,
    }
    if dtype is not None:
        vllm_kwargs["dtype"] = dtype
    if max_model_len is not None:
        vllm_kwargs["max_model_len"] = max_model_len
    print(f"Start vLLM engine with args: {vllm_kwargs}")
    llm = LLM(**vllm_kwargs)

    stop_strs = []
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        stop_strs = ["<|im_end|>", "<|endoftext|>"]
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
        top_p=1.0,
        top_k=-1 if temperature == 0 else 50,
        stop=stop_strs or None,
    )

    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params=sampling_params)
    predictions: List[str] = []
    for row, output in zip(rows, outputs):
        text = output.outputs[0].text.strip() if output.outputs else ""
        predictions.append(text)
        if writer:
            writer.write(
                json.dumps(
                    {
                        "question": row["question"],
                        "prediction": text,
                        "reference": str(row["answer"]),
                        "category": row.get("category"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if writer:
        writer.close()
    tokenizer.truncation_side = orig_trunc_side
    total_s = time.time() - start_time
    avg_s = total_s / max(len(rows), 1)
    print(f"vLLM eval time: {total_s:.2f}s total, {avg_s:.2f}s/sample")

    return _compute_metrics(predictions, references, categories)


def main():
    parser = argparse.ArgumentParser(
        description="LoRA-as-memory baseline on LOCOMO."
    )
    parser.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
        help="Path to LOCOMO JSON file.",
    )
    parser.add_argument(
        "--model_name",
        default="./model/Qwen2.5-1.5B-Instruct",
        help="Causal LM name or path (defaults to ./model/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/lora_mem",
        help="Directory to store checkpoints.",
    )
    parser.add_argument(
        "--adapter_path",
        default=None,
        help="Optional path to a saved LoRA adapter (used for eval_only).",
    )
    parser.add_argument(
        "--mode",
        choices=["train_eval", "train_only", "eval_only"],
        default="train_eval",
        help="Whether to train then eval, or just one phase.",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument(
        "--filter_conv_id",
        type=int,
        default=None,
        help="If set, only use QA pairs from this conversation ID (0-indexed). "
             "Used for per-conversation LoRA experiments.",
    )
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument(
        "--max_new_tokens", type=int, default=1000, help="Match A-Mem gen length."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated target modules for LoRA.",
    )
    parser.add_argument(
        "--eval_with_context",
        action="store_true",
        help="If set, include conversation text at eval (otherwise rely on learned memory).",
    )
    parser.add_argument(
        "--include_dia_id",
        action="store_true",
        help="Prefix each turn with its dia_id (e.g. 'D1:3') for turn-level context granularity.",
    )
    parser.add_argument(
        "--no_session_headers",
        action="store_true",
        help="Omit [Session N - date] headers for conv-level context (plain Speaker: text).",
    )
    parser.add_argument(
        "--train_on_conversation",
        action="store_true",
        help="Train on chunked conversation text (LM memorization) instead of QA pairs.",
    )
    parser.add_argument(
        "--per_conv_lora",
        action="store_true",
        help=(
            "Train / evaluate a separate LoRA adapter per conversation (LoRA-Mem-Conv). "
            "Training saves one adapter per conv under output_dir/conv_N/. "
            "Evaluation routes each QA to the matching adapter. "
            "Requires --mode train_only or eval_only (not train_eval)."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (A-Mem defaults to 0.7).",
    )
    parser.add_argument(
        "--eval_max_length",
        type=int,
        default=None,
        help="Optional max length for eval prompt; enables truncation to fit GPU memory.",
    )
    parser.add_argument(
        "--eval_truncation_side",
        choices=["left", "right"],
        default="right",
        help="Truncation side for eval prompts when --eval_max_length is set.",
    )
    parser.add_argument(
        "--eval_backend",
        choices=["hf", "vllm"],
        default="hf",
        help="Choose HF generate (default) or vLLM for long-context eval.",
    )
    parser.add_argument(
        "--vllm_max_model_len",
        type=int,
        default=None,
        help="Optional vLLM max_model_len; falls back to eval_max_length when set.",
    )
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.9,
        help="vLLM gpu_memory_utilization; lower if you still hit OOM.",
    )
    parser.add_argument(
        "--save_eval_preds",
        default=None,
        help="Optional path to save eval predictions as JSONL.",
    )
    parser.add_argument(
        "--torch_dtype",
        default=None,
        choices=["auto", "bfloat16", "float16", "float32", None],
        help="Override torch dtype for model load (default: auto-select GPU-friendly).",
    )
    parser.add_argument(
        "--eval_all",
        action="store_true",
        help="Evaluate on ALL data (no train/eval split). Use for baselines.",
    )
    parser.add_argument(
        "--include_adversarial",
        action="store_true",
        help="Include adversarial (category 5) QA items; by default they are skipped.",
    )
    args = parser.parse_args()

    if args.eval_backend == "vllm" and args.adapter_path:
        raise ValueError(
            "vLLM eval backend currently supports the base model only; "
            "please omit --adapter_path or use --eval_backend hf."
        )
    if args.per_conv_lora and args.mode == "train_eval":
        raise ValueError(
            "--per_conv_lora requires separate train and eval steps. "
            "Use --mode train_only to train, then --mode eval_only to evaluate."
        )
    if args.per_conv_lora and args.mode == "eval_only" and not args.adapter_path:
        raise ValueError(
            "--per_conv_lora eval_only requires --adapter_path pointing to the "
            "directory that contains conv_0/, conv_1/, ... subdirectories."
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Start load dataset from {args.dataset}")
    rows = load_locomo(
        args.dataset,
        skip_adversarial=not args.include_adversarial,
        include_dia_id=args.include_dia_id,
        include_session_headers=not args.no_session_headers,
    )
    print(f"Done load dataset, total rows: {len(rows)}")
    if args.filter_conv_id is not None:
        rows = [r for r in rows if r["conv_id"] == args.filter_conv_id]
        print(f"Filtered to conv_id={args.filter_conv_id}: {len(rows)} rows")
    if args.eval_all and args.mode == "eval_only":
        train_rows: List[Dict[str, str]] = []
        eval_rows = rows
    else:
        train_rows, eval_rows = split_train_eval(rows, args.train_ratio, args.seed)
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_eval_samples:
        eval_rows = eval_rows[: args.max_eval_samples]
    print(f"Split rows -> train: {len(train_rows)}, eval: {len(eval_rows)}")

    print("Start load tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("Done load tokenizer")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    needs_hf_model = args.mode in ("train_eval", "train_only") or args.eval_backend == "hf"
    model = None
    torch_dtype: Optional[torch.dtype] = None

    if needs_hf_model:
        # Choose dtype: user override > auto select BF16/FP16 on CUDA.
        if args.torch_dtype in (None, "auto"):
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                torch_dtype = torch.bfloat16
            elif torch.cuda.is_available():
                torch_dtype = torch.float16
            else:
                torch_dtype = None
        elif args.torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif args.torch_dtype == "float16":
            torch_dtype = torch.float16
        elif args.torch_dtype == "float32":
            torch_dtype = torch.float32
        else:
            torch_dtype = None

        print(
            f"Start load base model (target device: {device}, dtype: {torch_dtype or 'default'})"
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        print("Done load base model")
        if args.per_conv_lora and args.mode == "eval_only":
            # Keep base model clean; per-conv adapters are loaded inside evaluate_per_conv_hf.
            pass
        elif args.mode == "eval_only" and args.adapter_path:
            print(f"Loading adapter from {args.adapter_path}")
            adapter_config_path = Path(args.adapter_path) / "adapter_config.json"
            if adapter_config_path.exists():
                with open(adapter_config_path, "r", encoding="utf-8") as f:
                    adapter_cfg = json.load(f)
                lora_cfg = LoraConfig(**sanitize_lora_config(adapter_cfg))
                model = PeftModel.from_pretrained(
                    model, args.adapter_path, config=lora_cfg
                )
            else:
                model = PeftModel.from_pretrained(model, args.adapter_path)
            print("Done load adapter")
        else:
            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=args.target_modules.split(","),
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(model, lora_config)
        model.to(device)
        model.eval()
        print(f"End load LLM; model device: {next(model.parameters()).device}")

    if args.mode in ("train_eval", "train_only"):
        if model is None:
            raise RuntimeError("HF model must be loaded for training.")
        model.train()
        model.enable_input_require_grads()

        if args.per_conv_lora:
            # ── LoRA-Mem-Conv: one adapter per conversation ──────────────────
            conv_map: Dict[int, str] = {}
            for row in rows:
                cid = row["conv_id"]
                if cid not in conv_map:
                    conv_map[cid] = row["conversation"]
            print(
                f"\nLoRA-Mem-Conv: training {len(conv_map)} separate adapters "
                f"(chunk_size={args.max_seq_length}, epochs={args.num_train_epochs})"
            )
            for conv_id, conv_text in sorted(conv_map.items()):
                save_dir = Path(args.output_dir) / f"conv_{conv_id}"
                save_dir.mkdir(parents=True, exist_ok=True)
                print(f"\n=== Conversation {conv_id}: resetting LoRA weights ===")
                reset_lora_weights(model)
                # Encode the whole session as a single sample (no chunking across session boundaries)
                pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
                token_ids = tokenizer.encode(conv_text, add_special_tokens=False)[:args.max_seq_length]
                pad_len = args.max_seq_length - len(token_ids)
                session_sample = [{
                    "input_ids": token_ids + [pad_id] * pad_len,
                    "attention_mask": [1] * len(token_ids) + [0] * pad_len,
                    "labels": token_ids + [-100] * pad_len,
                }]
                print(f"  1 session sample, {len(token_ids)} tokens (max_seq_length={args.max_seq_length})")
                per_conv_args = TrainingArguments(
                    output_dir=str(save_dir),
                    num_train_epochs=args.num_train_epochs,
                    per_device_train_batch_size=args.per_device_train_batch_size,
                    learning_rate=args.learning_rate,
                    seed=args.seed,
                    logging_steps=1,
                    save_strategy="no",
                    report_to="none",
                    fp16=False,
                    gradient_checkpointing=True,
                )
                Trainer(
                    model=model,
                    args=per_conv_args,
                    train_dataset=session_sample,
                    data_collator=default_data_collator,
                    tokenizer=tokenizer,
                ).train()
                model.save_pretrained(str(save_dir))
                print(f"  Saved adapter → {save_dir}")
            print(f"\nDone training all {len(conv_map)} adapters")

        elif args.train_on_conversation:
            # ── LoRA-Mem-All: all conversations into one adapter ─────────────
            print("Creating conversation chunks for LM memorization training (LoRA-Mem-All)")
            tokenized_train = chunk_conversations(rows, tokenizer, args.max_seq_length)
            collator = default_data_collator
            sample = tokenized_train[0]
            n_valid = sum(1 for lbl in sample["labels"] if lbl != -100)
            print(
                f"  Chunk 0: {n_valid}/{len(sample['input_ids'])} valid tokens, "
                f"first 30 decoded: "
                f"{tokenizer.decode(sample['input_ids'][:30], skip_special_tokens=False)!r}"
            )
            training_args = TrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.num_train_epochs,
                per_device_train_batch_size=args.per_device_train_batch_size,
                learning_rate=args.learning_rate,
                seed=args.seed,
                logging_steps=10,
                save_strategy="no",
                report_to="none",
                fp16=False,
                gradient_checkpointing=True,
            )
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                data_collator=collator,
                tokenizer=tokenizer,
            )
            print("Start training")
            trainer.train()
            print("Done training, saving model")
            trainer.save_model(args.output_dir)

        else:
            # ── QA-pair training ─────────────────────────────────────────────
            print("Start tokenizing train set (QA pairs)")
            tokenized_train = tokenize_examples(train_rows, tokenizer, args.max_seq_length)
            collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
            training_args = TrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.num_train_epochs,
                per_device_train_batch_size=args.per_device_train_batch_size,
                learning_rate=args.learning_rate,
                seed=args.seed,
                logging_steps=10,
                save_strategy="no",
                report_to="none",
                fp16=False,
                gradient_checkpointing=True,
            )
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                data_collator=collator,
                tokenizer=tokenizer,
            )
            print("Start training")
            trainer.train()
            print("Done training, saving model")
            trainer.save_model(args.output_dir)

    if args.mode in ("train_eval", "eval_only"):
        print("Start evaluation")
        if args.per_conv_lora and args.mode == "eval_only":
            metrics = evaluate_per_conv_hf(
                model,
                tokenizer,
                eval_rows,
                adapter_dir=args.adapter_path,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                max_length=args.eval_max_length,
                truncation_side=args.eval_truncation_side,
                save_preds_path=args.save_eval_preds,
            )
        elif args.eval_backend == "vllm":
            vllm_dtype = (
                None if args.torch_dtype in (None, "auto") else args.torch_dtype
            )
            metrics = evaluate_vllm(
                args.model_name,
                tokenizer,
                eval_rows,
                max_new_tokens=args.max_new_tokens,
                include_context=args.eval_with_context,
                temperature=args.temperature,
                max_length=args.eval_max_length,
                truncation_side=args.eval_truncation_side,
                save_preds_path=args.save_eval_preds,
                max_model_len=args.vllm_max_model_len or args.eval_max_length,
                gpu_mem_utilization=args.vllm_gpu_memory_utilization,
                dtype=vllm_dtype,
            )
        else:
            metrics = evaluate_hf(
                model,
                tokenizer,
                eval_rows,
                max_new_tokens=args.max_new_tokens,
                include_context=args.eval_with_context,
                # For alignment with A-Mem-style inference.
                temperature=args.temperature,
                max_length=args.eval_max_length,
                truncation_side=args.eval_truncation_side,
                save_preds_path=args.save_eval_preds,
            )
        print("Done evaluation")
        if args.save_eval_preds:
            print(f"Saved eval predictions to {args.save_eval_preds}")

        cat_map = {
            4: "SingleHop",
            1: "MultiHop",
            3: "OpenDom",
            2: "Temporal",
            5: "Adversarial",
        }
        table_rows = []
        for cat_id in [4, 1, 3, 2]:
            stats = metrics["by_category"].get(cat_id)
            if stats:
                table_rows.append(
                    {
                        "category": cat_map.get(cat_id, str(cat_id)),
                        "f1": round(stats["f1"], 4),
                        "bleu1": round(stats["bleu1"], 4),
                        "n": stats["n"],
                    }
                )

        output = {
            "eval_samples": metrics["n"],
            "overall_f1": round(metrics["f1"], 4),
            "overall_bleu1": round(metrics["bleu1"], 4),
            "eval_with_context": args.eval_with_context,
            "by_category": table_rows,
        }
        print(json.dumps(output, indent=2))

        # Convenience: emit a markdown table row for README.
        def cat_stat(name: str, key: str) -> float:
            for row in table_rows:
                if row["category"] == name:
                    return row[key]
            return None

        def fmt(val: float) -> str:
            return "-" if val is None else f"{val*100:.2f}"

        single_f1 = fmt(cat_stat("SingleHop", "f1"))
        single_bleu = fmt(cat_stat("SingleHop", "bleu1"))
        multi_f1 = fmt(cat_stat("MultiHop", "f1"))
        multi_bleu = fmt(cat_stat("MultiHop", "bleu1"))
        open_f1 = fmt(cat_stat("OpenDom", "f1"))
        open_bleu = fmt(cat_stat("OpenDom", "bleu1"))
        temp_f1 = fmt(cat_stat("Temporal", "f1"))
        temp_bleu = fmt(cat_stat("Temporal", "bleu1"))

        if args.per_conv_lora:
            method_label = "LoRA-Mem-Conv"
        elif args.train_on_conversation:
            method_label = "LoRA-Mem-All"
        else:
            method_label = "LoRA-Mem"
        markdown_row = (
            f"| {method_label} | "
            f"{single_f1} | {single_bleu} | "
            f"{multi_f1} | {multi_bleu} | "
            f"{open_f1} | {open_bleu} | "
            f"{temp_f1} | {temp_bleu} |"
        )
        print("\n# Markdown row for README\n" + markdown_row)


if __name__ == "__main__":
    main()
