#!/usr/bin/env python3
"""
从指定路径的JSON文件中随机采样，动态添加文件直到达到目标token数量
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Random sample to reach target token count")
    parser.add_argument("--input_dir", required=True, help="Directory containing JSON part files")
    parser.add_argument("--output_file", required=True, help="Output JSONL file path")
    parser.add_argument("--target_tokens", type=int, default=5_000_000_000, help="Target token count (default: 5B)")
    parser.add_argument("--tokenizer", default="/root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct", help="Tokenizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--batch_files", type=int, default=50, help="Number of files to process per batch")
    parser.add_argument("--concat_src_tgt", action="store_true", help="Concatenate src and tgt fields with \\n\\n instead of using content field")
    parser.add_argument("--text_field", default="content", help="Field name to use as text content (default: content)")
    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    input_dir = Path(args.input_dir)
    output_path = Path(args.output_file)

    # Find all JSON part files
    json_files = sorted([f for f in input_dir.glob("part-*.json")])
    if not json_files:
        json_files = sorted([f for f in input_dir.glob("*.json") if f.name != "_SUCCESS"])
    if not json_files:
        # Try files without extension (like part-00000)
        json_files = sorted([f for f in input_dir.glob("part-*") if f.is_file()])
    if not json_files:
        # Try all files in directory
        json_files = sorted([f for f in input_dir.iterdir() if f.is_file() and not f.name.startswith("_")])

    print(f"Found {len(json_files)} JSON files in {input_dir}")

    # Shuffle files for random sampling
    random.shuffle(json_files)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)

    total_tokens = 0
    total_samples = 0
    file_idx = 0

    print(f"Starting sampling to reach {args.target_tokens:,} tokens...")

    with output_path.open("w") as out_f:
        while total_tokens < args.target_tokens and file_idx < len(json_files):
            # Get next batch of files
            batch_end = min(file_idx + args.batch_files, len(json_files))
            batch_files = json_files[file_idx:batch_end]

            if not batch_files:
                break

            print(f"\nProcessing batch {file_idx//args.batch_files + 1}: files {file_idx} to {batch_end-1}")

            # Read all lines from batch
            batch_lines = []
            for json_file in tqdm(batch_files, desc="Reading files", leave=False):
                try:
                    with json_file.open("r") as f:
                        lines = [line.strip() for line in f if line.strip()]
                        batch_lines.extend(lines)
                except Exception as e:
                    tqdm.write(f"Error reading {json_file}: {e}")

            # Shuffle lines
            random.shuffle(batch_lines)

            # Process lines
            for line in tqdm(batch_lines, desc="Sampling", leave=False):
                if total_tokens >= args.target_tokens:
                    break

                try:
                    data = json.loads(line)
                    if args.concat_src_tgt:
                        src = data.get("src", "")
                        tgt = data.get("tgt", "")
                        content = src + "\n\n" + tgt if src and tgt else src or tgt
                    else:
                        content = data.get(args.text_field, "")

                    if not content:
                        continue

                    # Count tokens
                    tokens = len(tokenizer(content, add_special_tokens=False)["input_ids"])

                    # Write to output
                    output_data = {
                        "id": data.get("data_id", ""),
                        "source_uuid": data.get("md5_digest", ""),
                        "source_doc_id": data.get("data_md5", ""),
                        "text": content,
                        "tokens": tokens,
                    }

                    out_f.write(json.dumps(output_data, ensure_ascii=False) + "\n")

                    total_tokens += tokens
                    total_samples += 1

                except json.JSONDecodeError:
                    continue
                except Exception:
                    continue

            # Progress update
            progress = (total_tokens / args.target_tokens) * 100
            print(f"Progress: {progress:.2f}% | Samples: {total_samples:,} | Tokens: {total_tokens:,}")

            file_idx = batch_end

    print("\n" + "=" * 50)
    print(f"Sampling completed!")
    print(f"Target tokens: {args.target_tokens:,}")
    print(f"Actual tokens: {total_tokens:,}")
    print(f"Total samples: {total_samples:,}")
    print(f"Files processed: {file_idx}")
    print(f"Output file: {output_path}")
    if output_path.exists():
        print(f"Output file size: {output_path.stat().st_size / (1024**3):.2f} GB")
    print("=" * 50)


if __name__ == "__main__":
    main()
