#!/usr/bin/env python3
"""Pack short MDS samples into 128K-token sequences with document boundary indices.

Reads an unpacked MDS dataset (one document per sample), greedily concatenates
consecutive documents into packed sequences up to --max_length tokens, and writes
a new MDS dataset with an `indices` column recording document boundaries.

The output format is compatible with the DataCollator in training/dataset.py,
which iterates `for a, b in item["indices"]` to extract per-document subsequences.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from streaming import MDSWriter
from streaming.base.format.mds.reader import MDSReader
import json


def parse_args():
    parser = argparse.ArgumentParser(description="Pack short MDS samples into 128K sequences")
    parser.add_argument("--input_dir", required=True, help="Path to the unpacked MDS dataset")
    parser.add_argument("--output_dir", required=True, help="Output directory for the packed MDS dataset")
    parser.add_argument("--max_length", type=int, default=131072, help="Maximum tokens per packed sequence")
    parser.add_argument("--size_limit", type=int, default=67108864, help="Max shard file size in bytes (default 64MB)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output_dir if it exists")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional limit on input samples to read")
    return parser.parse_args()


def read_all_samples(input_dir: Path):
    """Generator that yields all samples from an MDS dataset by reading shards directly."""
    index_path = input_dir / "index.json"
    with open(index_path, "r") as f:
        index = json.load(f)

    shards = index["shards"]
    dirname = str(input_dir)
    for shard_info in shards:
        num_samples = shard_info["samples"]
        reader = MDSReader.from_json(dirname, split="", obj=shard_info)
        for idx in range(num_samples):
            data = reader.get_sample_data(idx)
            sample = reader.decode_sample(data)
            yield sample


class PackingBuffer:
    """Accumulates short documents and flushes them as a single packed sequence."""

    def __init__(self, max_length: int):
        self.max_length = max_length
        self.chunks = []
        self.token_count = 0

    def can_fit(self, length: int) -> bool:
        return self.token_count + length <= self.max_length

    def add(self, input_ids: np.ndarray):
        self.chunks.append(input_ids)
        self.token_count += len(input_ids)

    def flush(self) -> dict:
        indices = []
        offset = 0
        for chunk in self.chunks:
            end = offset + len(chunk)
            indices.append([offset, end])
            offset = end

        return {
            "input_ids": np.concatenate(self.chunks).astype(np.uint32),
            "indices": np.array(indices, dtype=np.uint32),
            "length": self.token_count,
        }

    @property
    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    def reset(self):
        self.chunks = []
        self.token_count = 0


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not (input_dir / "index.json").is_file():
        raise FileNotFoundError(f"No index.json found in {input_dir}")

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    columns = {
        "input_ids": "ndarray:uint32",
        "indices": "ndarray:uint32",
        "length": "int64",
    }

    buffer = PackingBuffer(args.max_length)
    read_count = 0
    written_count = 0
    truncated_count = 0
    total_input_tokens = 0
    total_output_tokens = 0

    with MDSWriter(out=str(output_dir), columns=columns, size_limit=args.size_limit) as writer:
        for sample in read_all_samples(input_dir):
            if args.max_samples is not None and read_count >= args.max_samples:
                break

            read_count += 1
            input_ids = sample["input_ids"]
            length = len(input_ids)
            total_input_tokens += length

            # Handle oversized documents: flush buffer, then emit truncated standalone
            if length >= args.max_length:
                if not buffer.is_empty:
                    packed = buffer.flush()
                    writer.write(packed)
                    written_count += 1
                    total_output_tokens += packed["length"]
                    buffer.reset()

                input_ids = input_ids[:args.max_length]
                writer.write({
                    "input_ids": input_ids.astype(np.uint32),
                    "indices": np.array([[0, args.max_length]], dtype=np.uint32),
                    "length": args.max_length,
                })
                written_count += 1
                truncated_count += 1
                total_output_tokens += args.max_length
                continue

            # Flush buffer if current doc doesn't fit
            if not buffer.can_fit(length):
                packed = buffer.flush()
                writer.write(packed)
                written_count += 1
                total_output_tokens += packed["length"]
                buffer.reset()

            buffer.add(input_ids)

            if read_count % 10000 == 0:
                fill_rate = total_output_tokens / (max(written_count, 1) * args.max_length) * 100
                print(
                    f"read={read_count} written={written_count} "
                    f"input_tokens={total_input_tokens:,} output_tokens={total_output_tokens:,} "
                    f"truncated={truncated_count} fill_rate={fill_rate:.1f}%",
                    flush=True,
                )

        # Flush remaining buffer
        if not buffer.is_empty:
            packed = buffer.flush()
            writer.write(packed)
            written_count += 1
            total_output_tokens += packed["length"]

    fill_rate = total_output_tokens / (max(written_count, 1) * args.max_length) * 100
    avg_docs = read_count / max(written_count, 1)

    print("\n=== Packing Complete ===")
    print(f"input_dir:        {input_dir}")
    print(f"output_dir:       {output_dir}")
    print(f"samples_read:     {read_count:,}")
    print(f"sequences_written: {written_count:,}")
    print(f"compression:      {read_count / max(written_count, 1):.1f}x ({read_count:,} -> {written_count:,})")
    print(f"input_tokens:     {total_input_tokens:,}")
    print(f"output_tokens:    {total_output_tokens:,}")
    print(f"truncated:        {truncated_count}")
    print(f"avg_docs/seq:     {avg_docs:.1f}")
    print(f"avg_fill_rate:    {fill_rate:.1f}%")


if __name__ == "__main__":
    main()
