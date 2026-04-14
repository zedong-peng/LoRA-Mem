#!/usr/bin/env python3
"""
Shared driver for strict-honest LoRA-Mem ablations.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


MODULE_TO_MEMORY_FORMAT = {
    "baseline": "raw_dialogue",
    "session_memory": "session_memory",
    "fact_memory": "fact_memory",
    "salience_memory": "salience_memory",
}


def run_cmd(cmd, workdir: Path) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=workdir, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--module",
        choices=sorted(MODULE_TO_MEMORY_FORMAT),
        required=True,
    )
    parser.add_argument(
        "--dataset",
        default="relative_work/LOCOMO/locomo/data/locomo10.json",
    )
    parser.add_argument(
        "--model_name",
        default="./model/Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--output_root",
        default="outputs/strict_honest",
    )
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--torch_dtype", default="float32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--skip_analysis", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even if outputs already exist.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    memory_format = MODULE_TO_MEMORY_FORMAT[args.module]
    tag = f"r{args.lora_r}_ep{args.num_train_epochs}"
    module_dir = Path(args.output_root) / args.module / tag
    artifacts_dir = module_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    preview_json = artifacts_dir / "preview.json"
    preds_path = module_dir / "eval_preds.jsonl"
    metrics_path = module_dir / "eval_metrics.json"
    analysis_path = module_dir / "analysis.json"

    if args.force or not preview_json.exists():
        run_cmd(
            [
                sys.executable,
                "experiments/build_memory_views.py",
                "--dataset",
                args.dataset,
                "--memory_format",
                memory_format,
                "--model_name",
                args.model_name,
                "--output_dir",
                str(artifacts_dir),
            ],
            repo_root,
        )

    adapter_exists = (module_dir / "adapter_config.json").exists()
    if not args.skip_train and (args.force or not adapter_exists):
        run_cmd(
            [
                sys.executable,
                "lora_mem.py",
                "--mode",
                "train_only",
                "--train_on_conversation",
                "--dataset",
                args.dataset,
                "--model_name",
                args.model_name,
                "--output_dir",
                str(module_dir),
                "--memory_format",
                memory_format,
                "--max_seq_length",
                str(args.max_seq_length),
                "--per_device_train_batch_size",
                str(args.per_device_train_batch_size),
                "--num_train_epochs",
                str(args.num_train_epochs),
                "--learning_rate",
                str(args.learning_rate),
                "--lora_r",
                str(args.lora_r),
                "--lora_alpha",
                str(args.lora_r * 2),
                "--torch_dtype",
                args.torch_dtype,
                "--seed",
                str(args.seed),
            ],
            repo_root,
        )

    if not args.skip_eval and (args.force or not preds_path.exists()):
        run_cmd(
            [
                sys.executable,
                "lora_mem.py",
                "--mode",
                "eval_only",
                "--dataset",
                args.dataset,
                "--model_name",
                args.model_name,
                "--adapter_path",
                str(module_dir),
                "--output_dir",
                str(module_dir),
                "--memory_format",
                memory_format,
                "--torch_dtype",
                args.torch_dtype,
                "--eval_backend",
                args.eval_backend,
                "--temperature",
                str(args.temperature),
                "--max_new_tokens",
                "128",
                "--eval_all",
                "--save_eval_preds",
                str(preds_path),
                "--save_eval_metrics",
                str(metrics_path),
            ],
            repo_root,
        )

    if not args.skip_analysis:
        if not preds_path.exists():
            raise FileNotFoundError(
                f"Cannot analyze because predictions do not exist: {preds_path}"
            )
        run_cmd(
            [
                sys.executable,
                "experiments/analyze_strict_honest.py",
                "--dataset",
                args.dataset,
                "--preds",
                str(preds_path),
                "--base_preds",
                "outputs/base_lower/eval_preds.jsonl",
                "--reference_preds",
                "outputs/lora_mem_all/r4_ep3/eval_preds.jsonl",
                "--output",
                str(analysis_path),
            ],
            repo_root,
        )

    result = {
        "module": args.module,
        "memory_format": memory_format,
        "artifacts": str(module_dir),
    }
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        result["overall_f1"] = metrics["overall_f1"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
