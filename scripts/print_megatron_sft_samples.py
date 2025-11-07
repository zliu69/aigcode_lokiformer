#!/usr/bin/env python3
"""Print samples from a Megatron indexed dataset.

This script reads a dataset produced by the conversation SFT preprocessors
(e.g., tools/preprocess_math_data_conversations_sft.py or
tools/preprocess_data_conversations_sft.py), which typically store each
example as a concatenation of input_ids and label_ids where label padding
uses -100. It decodes and prints a few examples for quick inspection.

Usage example:
  python scripts/print_megatron_sft_samples.py \
      --data-prefix /path/to/dataset_prefix \
      --tokenizer /workspace/zimoliu/models/Qwen2.5-1.5B-Instruct-tokenizer \
      --num-samples 3 --start-index 0 --show-token-ids
"""

from __future__ import annotations

import argparse
from typing import Optional
import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),
                                             os.path.pardir)))


import numpy as np
from megatron.core.datasets import indexed_dataset
from transformers import AutoTokenizer

def load_readers(data_prefix: str):
    mmap_file = indexed_dataset._MMapBinReader(data_prefix + ".bin")
    idx_file = indexed_dataset._IndexReader(data_prefix + ".idx", False)
    return mmap_file, idx_file


def read_item(mmap_file, idx_file, index: int) -> np.ndarray:
    length = idx_file.sequence_lengths[index]
    ptr = idx_file.sequence_pointers[index]
    return mmap_file.read(idx_file.dtype, length, ptr)


def split_input_and_labels(token_ids: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Best-effort split into (inputs, labels).

    Many SFT preprocessors in this repo store each example as
    [input_ids ...] + [label_ids ...] concatenated. We detect this by a simple
    half split and checking if the second half contains -100 paddings.
    If no sign of label padding is found, return None to indicate a single
    sequence should be treated as plain input_ids.
    """
    if token_ids.size < 2:
        return None
    half = token_ids.size // 2
    input_ids = token_ids[:half]
    label_ids = token_ids[half:]
    # Heuristic: label segment should contain -100 sometimes (ignored labels)
    if (label_ids < 0).any() or (-100 in set(label_ids.tolist())):
        return input_ids, label_ids
    # Also accept equal-length halves as a signal, even if no -100 was kept
    if token_ids.size % 2 == 0:
        return input_ids, label_ids
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Megatron dataset samples")
    parser.add_argument(
        "--data-prefix",
        type=str,
        required=True,
        help="Path prefix to dataset (without .bin/.idx)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="HF model/tokenizer path or name for decoding",
    )
    parser.add_argument("--num-samples", type=int, default=3, help="How many samples to show")
    parser.add_argument("--start-index", type=int, default=0, help="Start dataset index")
    parser.add_argument(
        "--show-token-ids",
        action="store_true",
        help="Print raw token id arrays before decoding",
    )
    parser.add_argument(
        "--skip-special-tokens",
        action="store_true",
        help="Pass skip_special_tokens=True to the tokenizer",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    mmap_file, idx_file = load_readers(args.data_prefix)

    total = idx_file.sequence_count
    print("=" * 80)
    print(f"Dataset: {args.data_prefix} | total sequences: {total}")
    print("=" * 80)

    end = min(args.start_index + args.num_samples, total)
    for i in range(args.start_index, end):
        token_ids = read_item(mmap_file, idx_file, i)
        print("-" * 80)
        print(f"Sample {i} | length: {len(token_ids)}")
        if args.show_token_ids:
            print("token_ids:")
            print(token_ids)
        print("-"*80)

        split = split_input_and_labels(token_ids)
        if split is None:
            text = tokenizer.decode(token_ids.tolist(), skip_special_tokens=args.skip_special_tokens)
            print("Decoded (single sequence):\n" + text)
        else:
            input_ids, label_ids = split
            label_ids_for_decode = label_ids.copy()
            # Replace ignore index -100 with a valid pad for decoding visualization
            if (label_ids_for_decode < 0).any():
                label_ids_for_decode[label_ids_for_decode == -100] = 0
            input_text = tokenizer.decode(
                input_ids.tolist(), skip_special_tokens=args.skip_special_tokens
            )
            label_text = tokenizer.decode(
                label_ids_for_decode.tolist(), skip_special_tokens=args.skip_special_tokens
            )
            print("Decoded input: \n" + input_text)
            print("Decoded labels (-100 -> 0 for view):\n" + label_text)

        print("-" * 80)
if __name__ == "__main__":
    main()

