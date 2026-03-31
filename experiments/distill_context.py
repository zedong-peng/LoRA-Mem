#!/usr/bin/env python3
"""
Distill conversation context using a strong LLM before training.
Goal: Extract key facts to improve memorization quality.
"""
import argparse
import json
import os
from pathlib import Path
from typing import List, Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from lora_mem import load_locomo


def distill_conversation_with_api(conversation: str, api_key: str = None) -> str:
    """
    Use OpenAI API to distill conversation into key facts.
    """
    import openai

    if api_key:
        openai.api_key = api_key
    elif os.getenv('OPENAI_API_KEY'):
        openai.api_key = os.getenv('OPENAI_API_KEY')
    else:
        raise ValueError("Need OPENAI_API_KEY")

    prompt = f"""Extract key facts from this conversation as a concise summary.
Focus on: names, dates, events, relationships, preferences, and factual details.
Keep it under 500 tokens.

Conversation:
{conversation[:8000]}  # Limit input length

Key facts:"""

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",  # Cheap and fast
        messages=[
            {"role": "system", "content": "You extract key facts from conversations."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=500
    )

    return response.choices[0].message.content.strip()


def distill_conversations(dataset_path: str, output_path: str, api_key: str = None):
    """
    Distill all conversations and save to new dataset.
    """
    rows = load_locomo(dataset_path, skip_adversarial=True)

    # Group by conversation
    conv_map = {}
    for row in rows:
        cid = row['conv_id']
        if cid not in conv_map:
            conv_map[cid] = {
                'conversation': row['conversation'],
                'rows': []
            }
        conv_map[cid]['rows'].append(row)

    print(f"Found {len(conv_map)} conversations")

    # Distill each conversation
    distilled_convs = {}
    for cid, data in conv_map.items():
        print(f"Distilling conversation {cid}...")
        try:
            distilled = distill_conversation_with_api(data['conversation'], api_key)
            distilled_convs[cid] = distilled
            print(f"  Original: {len(data['conversation'])} chars")
            print(f"  Distilled: {len(distilled)} chars")
        except Exception as e:
            print(f"  ERROR: {e}")
            distilled_convs[cid] = data['conversation']  # Fallback

    # Create new dataset with distilled context
    new_rows = []
    for row in rows:
        new_row = row.copy()
        new_row['conversation'] = distilled_convs[row['conv_id']]
        new_rows.append(new_row)

    # Save
    with open(output_path, 'w') as f:
        json.dump(new_rows, f, indent=2, ensure_ascii=False)

    print(f"Saved distilled dataset to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="relative_work/LOCOMO/locomo/data/locomo10.json")
    parser.add_argument("--output", default="data/locomo10_distilled.json")
    parser.add_argument("--api_key", default=None)
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    distill_conversations(args.dataset, args.output, args.api_key)


if __name__ == "__main__":
    main()
