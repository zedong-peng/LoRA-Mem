#!/usr/bin/env python3
"""
Merge a LoRA adapter into its base causal LM and save a standalone model.
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_base_model_name(
    adapter_path: Path, explicit_base_model: Optional[str]
) -> str:
    if explicit_base_model:
        return explicit_base_model

    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.exists():
        raise FileNotFoundError(
            f"Missing adapter config: {adapter_config_path}. "
            "Please pass --base_model explicitly."
        )

    with open(adapter_config_path, "r", encoding="utf-8") as f:
        adapter_config = json.load(f)

    base_model_name = adapter_config.get("base_model_name_or_path")
    if not base_model_name:
        raise ValueError(
            "adapter_config.json does not contain base_model_name_or_path. "
            "Please pass --base_model explicitly."
        )
    return base_model_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a PEFT LoRA adapter into a base Hugging Face causal LM."
    )
    parser.add_argument(
        "--adapter_path",
        required=True,
        help="Path to the LoRA adapter directory.",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="Directory to save the merged model.",
    )
    parser.add_argument(
        "--base_model",
        default=None,
        help="Optional base model path/name. If omitted, read from adapter_config.json.",
    )
    parser.add_argument(
        "--torch_dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Torch dtype used while loading the base model.",
    )
    parser.add_argument(
        "--device_map",
        default=None,
        help="Optional Hugging Face device_map, for example 'auto'.",
    )
    parser.add_argument(
        "--safe_serialization",
        action="store_true",
        help="Save merged weights as safetensors.",
    )
    parser.add_argument(
        "--max_shard_size",
        default="10GB",
        help="Maximum shard size passed to save_pretrained.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_path = Path(args.adapter_path)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    base_model_name = resolve_base_model_name(adapter_path, args.base_model)

    dtype_map = {
        "auto": (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else None
        ),
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.torch_dtype]

    print(f"Base model: {base_model_name}")
    print(f"Adapter path: {adapter_path}")
    print(f"Output path: {output_path}")
    print(f"Load dtype: {torch_dtype or 'default'}")

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map=args.device_map,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=True,
    )

    print("Loading LoRA adapter")
    peft_model = PeftModel.from_pretrained(model, adapter_path)

    print("Merging adapter into base model")
    merged_model = peft_model.merge_and_unload()

    print("Saving merged model")
    merged_model.save_pretrained(
        output_path,
        safe_serialization=args.safe_serialization,
        max_shard_size=args.max_shard_size,
    )
    tokenizer.save_pretrained(output_path)

    # Preserve generation config if the base model exposes it.
    if getattr(merged_model, "generation_config", None) is not None:
        merged_model.generation_config.save_pretrained(output_path)

    print("Merge completed")


if __name__ == "__main__":
    main()
