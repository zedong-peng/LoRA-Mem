#!/usr/bin/env python3
"""Extract eval JSON from a log file and append to sweep_results.json."""
import sys, json, re

log_path, r, ep, results_path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]

with open(log_path) as f:
    text = f.read()

# Find the start of the JSON block
idx = text.find('"eval_samples"')
if idx == -1:
    print(f"[sweep] WARNING: could not find eval_samples in {log_path}")
    sys.exit(0)

# Walk back to find opening brace
start = text.rfind('{', 0, idx)
if start == -1:
    print(f"[sweep] WARNING: could not find opening brace for r={r} ep={ep}")
    sys.exit(0)

# Walk forward matching braces
depth = 0
end = start
for i, ch in enumerate(text[start:], start):
    if ch == '{':
        depth += 1
    elif ch == '}':
        depth -= 1
        if depth == 0:
            end = i
            break

data = json.loads(text[start:end+1])

summary = {
    "lora_r": r,
    "epochs": ep,
    "overall_f1": data.get("overall_f1"),
    "overall_bleu1": data.get("overall_bleu1"),
    "by_category": data.get("by_category", []),
}

try:
    with open(results_path) as f:
        all_results = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    all_results = []

all_results = [x for x in all_results if not (x["lora_r"] == r and x["epochs"] == ep)]
all_results.append(summary)
all_results.sort(key=lambda x: (x["lora_r"], x["epochs"]))

with open(results_path, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"[sweep] r={r} ep={ep} -> overall_f1={summary['overall_f1']}  overall_bleu1={summary['overall_bleu1']}")
