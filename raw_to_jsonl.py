#!/usr/bin/env python3
"""Convert raw plaintext files to JSONL format for convert_assembled_128k_to_mds.py."""
import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Convert raw plaintext files to JSONL")
    parser.add_argument(
        "--input_dir",
        default="datasets/paper_packed_output_ordered_cleaned",
        help="Directory containing raw plaintext files",
    )
    parser.add_argument("--output_file", required=True, help="Output JSONL file path")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_path = Path(args.output_file)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for filepath in sorted(input_dir.iterdir()):
            if not filepath.is_file():
                continue

            text = filepath.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                skipped += 1
                continue

            record = {
                "id": filepath.name,
                "text": text,
                "source_uuid": "",
                "source_doc_id": "",
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1

            if total % 10000 == 0:
                print(f"processed={total} skipped={skipped}", flush=True)

    print(f"\nDone. total_written={total} skipped_empty={skipped}")
    print(f"output_file={output_path}")
    if output_path.exists():
        print(f"output_size={output_path.stat().st_size / (1024**3):.2f} GB")


if __name__ == "__main__":
    main()
