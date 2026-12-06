#!/usr/bin/env python3
"""
Subset a Remora/Basehugger chunks .npz by read IDs, preserving alignment across per-read arrays.

Usage:
  python subset_chunks_by_read_id.py \
      --input /path/to/input_chunks.npz \
      --output /path/to/output_subset.npz \
      --read-ids-file /path/to/read_ids.txt

Or provide IDs inline (comma-separated):
  python subset_chunks_by_read_id.py \
      --input /path/to/input_chunks.npz \
      --output /path/to/output_subset.npz \
      --read-ids abc,def,ghi

The script detects per-read arrays by matching their first dimension to the length of 'read_ids'.
Non per-read arrays/metadata are copied as-is.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import argparse
import os
import sys
from typing import List, Set, Dict, Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Subset chunks .npz by read IDs")
    parser.add_argument("--input", required=True, help="Path to input .npz chunk file")
    parser.add_argument("--output", required=True, help="Path to output .npz subset file")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read-ids", help="Comma-separated list of read IDs")
    group.add_argument("--read-ids-file", help="Path to newline-delimited read IDs text file")
    group.add_argument("--first-n", type=int, help="Select the first N unique read IDs from input file")

    parser.add_argument("--keep-order", action="store_true",
                        help="Preserve original order; otherwise order follows input IDs if provided")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print extracted read IDs and summary")
    return parser.parse_args()


def load_read_ids_from_args_or_file(args: argparse.Namespace) -> List[str]:
    if args.read_ids_file:
        with open(args.read_ids_file, "r") as f:
            ids = [line.strip() for line in f if line.strip()]
        return ids
    if args.read_ids:
        ids = [x.strip() for x in args.read_ids.split(",") if x.strip()]
        return ids
    return []


def get_first_n_unique_ids(input_path: str, n: int) -> List[str]:
    data = np.load(input_path, allow_pickle=True)
    if 'read_ids' not in data:
        raise RuntimeError("Input .npz missing 'read_ids' array")
    read_ids = data['read_ids']
    seen = set()
    out: List[str] = []
    for rid in read_ids:
        if rid in seen:
            continue
        seen.add(rid)
        out.append(rid)
        if len(out) >= n:
            break
    return out


def is_per_read_array(value: Any, total_reads: int) -> bool:
    try:
        if isinstance(value, np.ndarray):
            return value.ndim >= 1 and value.shape[0] == total_reads
        if isinstance(value, (list, tuple)):
            return len(value) == total_reads
    except Exception:
        return False
    return False


def subset_npz_by_read_ids(input_path: str, output_path: str, target_ids: List[str], keep_order: bool, verbose: bool = False) -> List[str]:
    data = np.load(input_path, allow_pickle=True)

    if 'read_ids' not in data:
        raise RuntimeError("Input .npz missing 'read_ids' array")

    read_ids = data['read_ids']
    total = len(read_ids)

    # Build mapping from read_id -> indices (support duplicates safely)
    id_to_indices: Dict[str, List[int]] = {}
    for i, rid in enumerate(read_ids):
        id_to_indices.setdefault(rid, []).append(i)

    # Build index list according to requested order
    requested_ids = target_ids
    selected_indices: List[int] = []
    if keep_order:
        # Preserve original order of appearance in the file
        keep_set: Set[str] = set(requested_ids)
        for i, rid in enumerate(read_ids):
            if rid in keep_set:
                selected_indices.append(i)
    else:
        # Follow the order of requested IDs; include all occurrences
        for rid in requested_ids:
            if rid in id_to_indices:
                selected_indices.extend(id_to_indices[rid])

    if not selected_indices:
        raise RuntimeError("No matching read IDs found in input file")

    selected_indices = np.array(selected_indices, dtype=int)

    # Prepare output dict, subsetting per-read arrays
    out: Dict[str, Any] = {}
    for key in data.files:
        value = data[key]
        if key == 'read_ids':
            out[key] = value[selected_indices]
            continue

        if is_per_read_array(value, total):
            if isinstance(value, np.ndarray):
                out[key] = value[selected_indices]
            else:
                vv = np.array(value, dtype=object)
                out[key] = vv[selected_indices]
        else:
            out[key] = value

    # Optionally print extracted read IDs (unique, in-order of output)
    read_ids_out = out.get('read_ids', data['read_ids'][selected_indices])
    unique_extracted: List[str] = []
    seen = set()
    for rid in read_ids_out:
        if rid in seen:
            continue
        seen.add(rid)
        unique_extracted.append(rid)

    if verbose:
        print(f"Extracting {len(read_ids_out)} items across {len(unique_extracted)} unique read IDs")
        for rid in unique_extracted:
            print(f"EXTRACTED_READ_ID\t{rid}")

    # Ensure parent directory exists
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    np.savez(output_path, **out)
    return unique_extracted


def main() -> None:
    args = parse_args()
    # Determine target IDs
    if args.first_n is not None:
        target_ids = get_first_n_unique_ids(args.input, args.first_n)
        method_label = f"first_n:{args.first_n}"
    else:
        target_ids = load_read_ids_from_args_or_file(args)
        if args.read_ids_file:
            method_label = f"read_ids_file:{args.read_ids_file}"
        elif args.read_ids:
            method_label = "read_ids_inline"
        else:
            method_label = "unknown"

    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    try:
        # Always print which filtering method is used
        print(f"FILTER_METHOD\t{method_label}")
        extracted = subset_npz_by_read_ids(args.input, args.output, target_ids, args.keep_order, args.verbose)
        print(f"Wrote subset file: {args.output}  (requested IDs: {len(target_ids)}, extracted unique: {len(extracted)})")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()



