#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from streaming import MDSWriter
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Convert assembled 128K JSONL to MosaicML Streaming format")
    parser.add_argument("--input_jsonl", required=True, help="Path to the assembled JSONL file")
    parser.add_argument("--output_dir", required=True, help="Output directory for the MDS dataset")
    parser.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct", help="Hugging Face tokenizer name or path")
    parser.add_argument("--max_length", type=int, default=131072, help="Maximum sequence length after tokenization")
    parser.add_argument("--min_length", type=int, default=120000, help="Minimum sequence length to keep")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional limit for debugging/smoke tests")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output_dir if it exists")
    return parser.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)

    columns = {
        "id": "str",
        "source_uuid": "str",
        "source_doc_id": "str",
        "input_ids": "ndarray:uint32",
        "length": "int64",
    }

    processed = 0
    kept = 0
    dropped_empty = 0
    dropped_short = 0
    truncated = 0

    with MDSWriter(out=str(output_dir), columns=columns) as writer:
        with input_path.open("r") as f:
            for line in f:
                if args.max_samples is not None and processed >= args.max_samples:
                    break

                processed += 1
                record = json.loads(line)
                text = record.get("text", "")
                if not text:
                    dropped_empty += 1
                    continue

                input_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                if not input_ids:
                    dropped_empty += 1
                    continue

                if len(input_ids) > args.max_length:
                    input_ids = input_ids[:args.max_length]
                    truncated += 1

                length = len(input_ids)
                if length < args.min_length:
                    dropped_short += 1
                    continue

                writer.write({
                    "id": record.get("id", ""),
                    "source_uuid": record.get("source_uuid", ""),
                    "source_doc_id": record.get("source_doc_id", ""),
                    "input_ids": np.asarray(input_ids, dtype=np.uint32),
                    "length": length,
                })
                kept += 1

                if processed % 100 == 0:
                    print(
                        f"processed={processed} kept={kept} dropped_empty={dropped_empty} "
                        f"dropped_short={dropped_short} truncated={truncated}",
                        flush=True,
                    )

    print("Conversion finished", flush=True)
    print(f"input_jsonl={input_path}")
    print(f"output_dir={output_dir}")
    print(f"processed={processed}")
    print(f"kept={kept}")
    print(f"dropped_empty={dropped_empty}")
    print(f"dropped_short={dropped_short}")
    print(f"truncated={truncated}")


if __name__ == "__main__":
    main()
