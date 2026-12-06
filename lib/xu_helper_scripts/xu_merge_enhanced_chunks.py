#!/usr/bin/env python3
"""
xu_merge_enhanced_chunks.py

A script to merge enhanced chunk files produced by xu_gen_enhanced_chunks.py.
Only merges entries where enh_basecalls is not null for memory efficiency.

Usage:
    python xu_merge_enhanced_chunks.py input_chunks1.npz input_chunks2.npz output_chunks.npz

Args:
    input_chunks1: Path to first enhanced chunk file (.npz)
    input_chunks2: Path to second enhanced chunk file (.npz)  
    output_chunks: Path for merged output file (.npz)

Features:
    - Memory efficient: only processes entries with non-null enh_basecalls
    - Proper error handling and validation
    - Progress reporting
    - Preserves all chunk data structure

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import numpy as np
import pandas as pd
import os
import sys
import argparse
from pathlib import Path
import time

def _print_first_entry_keys(data, name):
    """
    Print all keys and the type/shape of the first per-read entry (index 0),
    or mark as [meta] for non per-read fields.
    Supports np.load npz (NpzFile) and dicts.
    """
    try:
        print(f"\n[DEBUG] Keys for {name}")
        # Access keys compatibly
        keys = list(getattr(data, 'files', [])) or list(data.keys())
        # Determine total reads if possible
        total_reads = None
        try:
            rid = data['read_ids'] if isinstance(data, dict) else data['read_ids']
            total_reads = len(rid)
        except Exception:
            pass
        for k in keys:
            v = data[k]
            is_per_read = False
            try:
                if isinstance(v, np.ndarray):
                    if v.ndim >= 1 and total_reads is not None and v.shape[0] == total_reads:
                        is_per_read = True
                elif isinstance(v, (list, tuple)) and total_reads is not None and len(v) == total_reads:
                    is_per_read = True
            except Exception:
                is_per_read = False
            if is_per_read:
                try:
                    entry = v[0]
                    if isinstance(entry, np.ndarray):
                        print(f"  {k} [per-read]: np.ndarray dtype={entry.dtype} shape={entry.shape}")
                    else:
                        tname = type(entry).__name__
                        shape = getattr(entry, 'shape', None)
                        print(f"  {k} [per-read]: {tname} shape={shape}")
                except Exception as e:
                    print(f"  {k} [per-read]: <error reading first entry: {e}>")
            else:
                # Meta field
                if isinstance(v, np.ndarray):
                    print(f"  {k} [meta]: np.ndarray ndim={v.ndim} shape={v.shape} dtype={v.dtype}")
                else:
                    tname = type(v).__name__
                    print(f"  {k} [meta]: {tname}")
    except Exception as _:
        pass

def _print_subset_samples(subset, name, n=2):
    """
    Print diagnostics for the first n entries of key fields to compare structures.
    """
    try:
        total = len(subset.get('read_ids', [])) if isinstance(subset.get('read_ids', []), (list, np.ndarray)) else 'NA'
        print(f"[SAMPLES] {name}: showing up to {n} of {total}")
        for idx in range(min(n, len(subset.get('read_ids', [])) if isinstance(subset.get('read_ids', []), (list, np.ndarray)) else 0)):
            print(f"  [entry {idx}]")
            for key in ['read_ids', 'labels', 'seq_lens', 'seq_mappings', 'seq_array', 'sig_tensor', 'enh_basecalls', 'enh_soft_basecalls', 'enh_model']:
                if key in subset and len(subset[key]) > idx:
                    val = subset[key][idx]
                    if isinstance(val, np.ndarray):
                        print(f"    {key}: type=np.ndarray, dtype={val.dtype}, shape={val.shape}")
                    else:
                        tname = type(val).__name__
                        shape = getattr(val, 'shape', None)
                        print(f"    {key}: type={tname}, shape={shape}")
    except Exception as _:
        pass

def validate_input_files(input_chunks1, input_chunks2, mmap=True):
    """
    Validate that input files exist and are valid .npz files.
    
    Args:
        input_chunks1: Path to first input file
        input_chunks2: Path to second input file
    
    Returns:
        tuple: (chunks1_data, chunks2_data) if valid, None if invalid
    """
    print("Validating input files...")
    
    # Check if files exist
    if not os.path.exists(input_chunks1):
        print(f"ERROR: Input file 1 not found: {input_chunks1}")
        print("Please provide a valid path to the first enhanced chunk file.")
        return None, None
    
    if not os.path.exists(input_chunks2):
        print(f"ERROR: Input file 2 not found: {input_chunks2}")
        print("Please provide a valid path to the second enhanced chunk file.")
        return None, None
    
    # Check file extensions
    if not input_chunks1.endswith('.npz'):
        print(f"ERROR: Input file 1 must be a .npz file: {input_chunks1}")
        return None, None
    
    if not input_chunks2.endswith('.npz'):
        print(f"ERROR: Input file 2 must be a .npz file: {input_chunks2}")
        return None, None
    
    try:
        # Try to load the files
        print(f"Loading {input_chunks1}...")
        chunks1 = np.load(input_chunks1, allow_pickle=True, mmap_mode='r' if mmap else None)
        
        print(f"Loading {input_chunks2}...")
        chunks2 = np.load(input_chunks2, allow_pickle=True, mmap_mode='r' if mmap else None)
        
        # Validate required fields
        required_fields = ['read_ids', 'sig_tensor', 'seq_array', 'labels']
        for field in required_fields:
            if field not in chunks1:
                print(f"ERROR: Required field '{field}' missing from {input_chunks1}")
                return None, None
            if field not in chunks2:
                print(f"ERROR: Required field '{field}' missing from {input_chunks2}")
                return None, None
        
        # Check for enhanced data
        if 'enh_basecalls' not in chunks1:
            print(f"WARNING: No enhanced data found in {input_chunks1}")
        if 'enh_basecalls' not in chunks2:
            print(f"WARNING: No enhanced data found in {input_chunks2}")
        
        print("Input files validated successfully")
        return chunks1, chunks2
        
    except Exception as e:
        print(f"ERROR: Failed to load input files: {str(e)}")
        print("Please ensure the files are valid .npz files created by xu_gen_enhanced_chunks.py")
        return None, None

def get_enhanced_read_indices(chunks_data):
    """
    Get indices of reads that have non-null enhanced basecalls.
    
    Args:
        chunks_data: Loaded chunk data
    
    Returns:
        list: List of indices with enhanced data
    """
    if 'enh_basecalls' not in chunks_data:
        return []
    enh_bc = chunks_data['enh_basecalls']
    try:
        # Robust, non-deprecated None check across object arrays
        mask = np.vectorize(lambda x: x is not None, otypes=[bool])(enh_bc)
        return np.nonzero(mask)[0].tolist()
    except Exception:
        return [i for i, x in enumerate(enh_bc) if x is not None]

def subset_chunk_data(chunks_data, enhanced_indices, mode="full"):
    """
    Subset chunk data to only include entries with enhanced data.
    
    Args:
        chunks_data: Full chunk data
        enhanced_indices: List of indices to keep
    
    Returns:
        dict: Subsetted chunk data
    """
    print(f"Subsetting chunk data to {len(enhanced_indices)} enhanced entries...")
    # Diagnostics: pre-subset sizes
    try:
        pre_total = len(chunks_data['read_ids']) if 'read_ids' in chunks_data else 'NA'
        pre_enh = (len([x for x in chunks_data['enh_basecalls'] if x is not None])
                   if 'enh_basecalls' in chunks_data else 'NA')
        print(f"[DIAG] Pre-subset: total_reads={pre_total}, reads_with_enh={pre_enh}")
    except Exception as _:
        pass
    
    subset_data = {}
    idx = np.array(enhanced_indices, dtype=np.int64)
    total_reads = None
    try:
        total_reads = len(chunks_data['read_ids'])
    except Exception:
        pass

    # Decide which fields to include: in full mode, include all per-read fields; in minimal, skip heavy
    heavy_fields = {'sig_tensor', 'seq_array'}
    keys = list(getattr(chunks_data, 'files', [])) or list(chunks_data.keys())
    for field in keys:
        # Always keep metadata untouched
        if field in ['chunk_context', 'kmer_context_bases', 'enh_params']:
            subset_data[field] = chunks_data[field]
            continue
        if mode == 'minimal' and field in heavy_fields:
            continue
        src = chunks_data[field]
        # Determine if this is a per-read field by matching length
        is_per_read = False
        try:
            if isinstance(src, np.ndarray):
                # 1D or >1D arrays: check first dimension
                if src.ndim >= 1 and total_reads is not None and src.shape[0] == total_reads:
                    is_per_read = True
            elif isinstance(src, (list, tuple)) and total_reads is not None and len(src) == total_reads:
                is_per_read = True
        except Exception:
            is_per_read = False

        if is_per_read:
            try:
                if isinstance(src, np.ndarray):
                    sliced = src[idx]
                    # Only convert enh_* to object arrays; keep all other fields unchanged
                    if field in ['enh_basecalls', 'enh_soft_basecalls'] and sliced.dtype != object:
                        subset_data[field] = np.array(list(sliced), dtype=object)
                    else:
                        subset_data[field] = sliced
                else:
                    # Python sequence source
                    sliced_list = [src[i] for i in idx]
                    if field in ['enh_basecalls', 'enh_soft_basecalls']:
                        subset_data[field] = np.array(sliced_list, dtype=object)
                    else:
                        # Preserve as list to avoid implicit conversion
                        subset_data[field] = sliced_list
            except Exception:
                # Fallback safe path: preserve type semantics
                sliced_list = [src[i] for i in idx]
                subset_data[field] = np.array(sliced_list, dtype=object) if field in ['enh_basecalls', 'enh_soft_basecalls'] else sliced_list
        else:
            # Non per-read field: copy as-is
            subset_data[field] = src
    # Diagnostics: post-subset sizes
    try:
        post_total = len(subset_data.get('read_ids', []))
        post_enh = len([x for x in subset_data.get('enh_basecalls', []) if x is not None])
        print(f"[DIAG] Post-subset: total_reads={post_total}, reads_with_enh={post_enh}")
    except Exception as _:
        pass

    return subset_data

def merge_chunk_data(subset1, subset2, verbose=False):
    """
    Merge two subsetted chunk datasets.
    
    Args:
        subset1: First subsetted chunk data
        subset2: Second subsetted chunk data
    
    Returns:
        dict: Merged chunk data
    """
    print("Merging chunk data...")
    
    merged_data = {}

    # Determine per-read lengths for each subset
    try:
        total_reads_1 = len(subset1.get('read_ids', []))
    except Exception:
        total_reads_1 = None
    try:
        total_reads_2 = len(subset2.get('read_ids', []))
    except Exception:
        total_reads_2 = None

    def _is_per_read(arr, total_reads):
        try:
            if isinstance(arr, np.ndarray):
                return arr.ndim >= 1 and total_reads is not None and arr.shape[0] == total_reads
            if isinstance(arr, (list, tuple)):
                return total_reads is not None and len(arr) == total_reads
        except Exception:
            return False
        return False

    # Union of all keys
    all_keys = set(subset1.keys()) | set(subset2.keys())
    for field in all_keys:
        in1 = field in subset1
        in2 = field in subset2
        if in1 and in2:
            a = subset1[field]
            b = subset2[field]
            # Concatenate strictly along the read dimension preserving array types; do not coerce
            if field == 'read_ids':
                merged_data[field] = list(a) + list(b)
            elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                # Decide per-read vs meta by first dimension matching total reads
                a_per_read = _is_per_read(a, total_reads_1)
                b_per_read = _is_per_read(b, total_reads_2)
                if a_per_read and b_per_read:
                    # Per-read: concatenate along axis 0
                    if field in ['enh_basecalls', 'enh_soft_basecalls']:
                        if a.dtype != object:
                            a = np.array(list(a), dtype=object)
                        if b.dtype != object:
                            b = np.array(list(b), dtype=object)
                    merged_data[field] = np.concatenate([a, b], axis=0)
                else:
                    # Meta: do NOT concatenate; prefer first, warn if different
                    try:
                        equal = np.array_equal(a, b)
                    except Exception:
                        equal = False
                    if not equal and verbose:
                        print(f"[WARN] Meta field '{field}' differs between files; keeping first")
                    merged_data[field] = a
            elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                # Decide per-read vs meta by lengths
                a_per_read = _is_per_read(a, total_reads_1)
                b_per_read = _is_per_read(b, total_reads_2)
                if a_per_read and b_per_read:
                    concatenated = list(a) + list(b)
                    if field in ['enh_basecalls', 'enh_soft_basecalls']:
                        merged_data[field] = np.array(concatenated, dtype=object)
                    else:
                        # Preserve list for non-enhanced per-read to avoid coercion
                        merged_data[field] = concatenated
                else:
                    # Meta: prefer first
                    if verbose and a != b:
                        print(f"[WARN] Meta field '{field}' differs between files (lists); keeping first")
                    merged_data[field] = a
            else:
                # Metadata/scalars or mismatched: prefer first without conversion
                merged_data[field] = a
        elif in1:
            merged_data[field] = subset1[field]
        else:
            merged_data[field] = subset2[field]
    
    # Add merge metadata
    merged_data['merge_info'] = {
        'merged_from': [subset1.get('read_ids', []), subset2.get('read_ids', [])],
        'merge_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_enhanced_reads': len(merged_data.get('read_ids', [])),
        'source_files': ['file1', 'file2']  # Will be updated with actual filenames
    }
    
    return merged_data

def save_merged_chunks(merged_data, output_path):
    """
    Save merged chunk data to file.
    
    Args:
        merged_data: Merged chunk data
        output_path: Path to save the merged file
    """
    print(f"Saving merged chunks to {output_path}...")
    
    try:
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Normalize ragged fields to object arrays
        for key in ['enh_basecalls', 'enh_soft_basecalls']:
            if key in merged_data:
                v = merged_data[key]
                if isinstance(v, list):
                    merged_data[key] = np.array(v, dtype=object)
                elif isinstance(v, np.ndarray) and v.dtype != object:
                    merged_data[key] = np.array(list(v), dtype=object)
        # Save as provided (np.savez supports object arrays; consumers must load with allow_pickle=True)
        np.savez(output_path, **merged_data)
        
        print(f"Successfully saved merged chunks to {output_path}")
        
        # Print summary
        total_reads = len(merged_data.get('read_ids', []))
        enhanced_reads = len([x for x in merged_data.get('enh_basecalls', []) if x is not None])
        
        print(f"\n=== Merge Summary ===")
        print(f"Total reads in merged file: {total_reads}")
        print(f"Reads with enhanced data: {enhanced_reads}")
        print(f"Output file: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Failed to save merged chunks: {str(e)}")
        return False

def main():
    """
    Main function to merge enhanced chunk files.
    """
    parser = argparse.ArgumentParser(
        description="Merge enhanced chunk files produced by xu_gen_enhanced_chunks.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python xu_merge_enhanced_chunks.py chunk1_enh.npz chunk2_enh.npz merged_chunks.npz
    python xu_merge_enhanced_chunks.py /path/to/chunk1.npz /path/to/chunk2.npz /path/to/merged.npz
        """
    )
    
    parser.add_argument('input_chunks1', 
                       help='Path to first enhanced chunk file (.npz)')
    parser.add_argument('input_chunks2', 
                       help='Path to second enhanced chunk file (.npz)')
    parser.add_argument('output_chunks', 
                       help='Path for merged output file (.npz)')
    parser.add_argument('--mode', choices=['minimal', 'full'], default='full',
                       help='Subsetting mode: minimal keeps only lightweight fields; full includes heavy arrays')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    print("=== Enhanced Chunk Merger ===")
    print(f"Input file 1: {args.input_chunks1}")
    print(f"Input file 2: {args.input_chunks2}")
    print(f"Output file: {args.output_chunks}")
    print()
    
    # Validate input files
    chunks1, chunks2 = validate_input_files(args.input_chunks1, args.input_chunks2)
    if chunks1 is None or chunks2 is None:
        print("\nERROR: Input validation failed. Please check the file paths and try again.")
        sys.exit(1)
    
    try:
        if args.verbose:
            _print_first_entry_keys(chunks1, "Input File 1 (pre-subset)")
            _print_first_entry_keys(chunks2, "Input File 2 (pre-subset)")
        # Get enhanced read indices for both files
        print("\nStep 1: Identifying enhanced reads...")
        enhanced_indices1 = get_enhanced_read_indices(chunks1)
        enhanced_indices2 = get_enhanced_read_indices(chunks2)
        
        print(f"File 1: {len(enhanced_indices1)} reads with enhanced data out of {len(chunks1['read_ids'])} total")
        print(f"File 2: {len(enhanced_indices2)} reads with enhanced data out of {len(chunks2['read_ids'])} total")
        
        if len(enhanced_indices1) == 0 and len(enhanced_indices2) == 0:
            print("WARNING: No enhanced data found in either file!")
            print("The merged file will be empty. Please check if the input files contain enhanced data.")
            sys.exit(1)
        
        # Subset both files to only enhanced entries
        print("\nStep 2: Subsetting chunk data...")
        subset1 = subset_chunk_data(chunks1, enhanced_indices1, mode=args.mode) if enhanced_indices1 else {}
        subset2 = subset_chunk_data(chunks2, enhanced_indices2, mode=args.mode) if enhanced_indices2 else {}
        if args.verbose:
            _print_first_entry_keys(subset1, "Subset 1 (post-subset)")
            _print_first_entry_keys(subset2, "Subset 2 (post-subset)")

        # Print sample of subset to compare
        _print_subset_samples(subset1, "Subset1")
        _print_subset_samples(subset2, "Subset2")
        
        # Merge the subsetted data
        print("\nStep 3: Merging chunk data...")
        merged_data = merge_chunk_data(subset1, subset2)
        if args.verbose:
            _print_first_entry_keys(merged_data, "Merged Data (pre-save)")
        
        # Update merge info with actual filenames
        merged_data['merge_info']['source_files'] = [args.input_chunks1, args.input_chunks2]
        
        # Save merged chunks
        print("\nStep 4: Saving merged chunks...")
        success = save_merged_chunks(merged_data, args.output_chunks)
        
        if success:
            print("\n=== Merge Complete ===")
            print("Enhanced chunk files successfully merged!")
        else:
            print("\nERROR: Failed to save merged chunks")
            sys.exit(1)
            
    except Exception as e:
        print(f"\nERROR: Unexpected error during merge: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

