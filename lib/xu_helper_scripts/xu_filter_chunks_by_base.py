#!/usr/bin/env python3
"""
Fast filter of Remora/Basehugger chunks .npz by canonical base, with mmap + block-parallelism.

Key speedups:
  - Block-based multiprocessing (e.g., 10k reads per task) -> low IPC overhead
  - mmap_mode='r' so each worker memory-maps the NPZ once
  - Optional vectorized precheck to prune reads that never contain the base
  - Alive-progress bar + detailed printouts

Usage:
  python filter_chunks_by_base_blocked.py \
      --input in.npz --output out.npz --base C \
      [--use-center-idx] [--anywhere] \
      [--workers 8] [--block-size 10000] [--precheck] [-v]

Install:
  pip install alive-progress

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import argparse, os, sys, math, time
from typing import Any, Dict, List, Tuple
import numpy as np
from multiprocessing import Pool, cpu_count
from alive_progress import alive_bar

IDX_TO_BASE = {0:'A',1:'C',2:'G',3:'T',4:'X'}
BASE_TO_IDX = {v:k for k,v in IDX_TO_BASE.items()}

# ------------------ Args ------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fast base filter for chunks NPZ (mmap + block-parallel)")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base", required=True, help="A/C/G/T/X (case-insensitive)")
    p.add_argument("--use-center-idx", action="store_true",
                   help="Prefer refine_kmer_center_idx when valid; else map signal center")
    p.add_argument("--anywhere", action="store_true",
                   help="Keep reads that contain the base anywhere (skip focus logic)")
    p.add_argument("--precheck", action="store_true",
                   help="Fast vectorized prefilter: drop reads that never contain the base anywhere")
    p.add_argument("--workers", type=int, default=min(8, cpu_count()))
    p.add_argument("--block-size", type=int, default=10000, help="Reads per worker task")
    p.add_argument("-v","--verbose", action="store_true")
    return p.parse_args()

# ---------------- Utilities ----------------

def is_per_read_array(value: Any, total_reads: int) -> bool:
    try:
        if isinstance(value, np.ndarray):
            return value.ndim >= 1 and value.shape[0] == total_reads
        if isinstance(value, (list, tuple)):
            return len(value) == total_reads
    except Exception:
        return False
    return False

def validate_inputs(z: np.lib.npyio.NpzFile, desired_base: str) -> int:
    print("[INFO] Validating inputs...")
    for k in ("read_ids","seq_array","seq_lens","seq_mappings","sig_tensor"):
        if k not in z:
            raise RuntimeError(f"Missing required array '{k}'")
    desired_base = desired_base.upper()
    if desired_base not in BASE_TO_IDX:
        raise ValueError(f"Invalid --base '{desired_base}'. Choose from {list(BASE_TO_IDX.keys())}")
    n = len(z["read_ids"])
    print(f"[INFO] File has {n} reads.")
    return n

def subset_and_write(z: np.lib.npyio.NpzFile, out_path: str, keep_idx: np.ndarray):
    if keep_idx.size == 0:
        raise RuntimeError("No reads matched; refusing to write empty subset.")
    print(f"[WRITE] Writing {keep_idx.size} reads to {out_path} ...")
    t0 = time.time()
    total = len(z["read_ids"])
    out: Dict[str, Any] = {}
    for k in z.files:
        v = z[k]
        if k == "read_ids":
            out[k] = v[keep_idx]
        elif is_per_read_array(v, total):
            if isinstance(v, np.ndarray):
                out[k] = v[keep_idx]
            else:
                out[k] = np.array(v, dtype=object)[keep_idx]
        else:
            out[k] = v
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(out_path, **out)
    print(f"[DONE] Wrote {out_path} in {time.time()-t0:.2f}s")

# -------------- Vectorized fast paths --------------

def fast_anywhere_mask(z: np.lib.npyio.NpzFile, desired_idx: int, verbose: bool) -> Tuple[bool, np.ndarray]:
    sa = z["seq_array"]
    if not (isinstance(sa, np.ndarray) and sa.ndim == 2):
        return False, None
    t0 = time.time()
    mask = (sa.astype(np.int64) == desired_idx).any(axis=1)
    if verbose:
        print(f"[FAST] anywhere mask built: {int(mask.sum())} matches in {time.time()-t0:.2f}s")
    return True, mask

def fast_center_idx_mask(z: np.lib.npyio.NpzFile, desired_idx: int, verbose: bool) -> Tuple[bool, np.ndarray]:
    if "refine_kmer_center_idx" not in z.files:
        return False, None
    sa = z["seq_array"]
    ci = z["refine_kmer_center_idx"]
    sl = z["seq_lens"]
    if not (isinstance(sa, np.ndarray) and sa.ndim == 2):
        return False, None
    if len(ci) != len(sa) or len(sl) != len(sa):
        return False, None
    t0 = time.time()
    ci = ci.astype(np.int64, copy=False)
    sl = sl.astype(np.int64, copy=False)
    valid = (ci >= 0) & (ci < sl)
    rows = np.arange(len(sa), dtype=np.int64)
    gathered = np.full(len(sa), -1, dtype=np.int64)
    gathered[valid] = sa[rows[valid], ci[valid]].astype(np.int64, copy=False)
    mask = (gathered == desired_idx) & valid
    if verbose:
        print(f"[FAST] center-idx mask: valid={int(valid.sum())}, matches={int(mask.sum())}, "
              f"time={time.time()-t0:.2f}s")
    return True, mask

# -------------- Block-parallel fallback --------------

# Worker globals (per process)
_W_PATH = None
_W_MODE = None         # "anywhere" or "focus"
_W_DES = None          # desired base idx (int)
_W_PREF_CENTER = None  # prefer refine_kmer_center_idx

def _init_worker(path: str, mode: str, desired_idx: int, prefer_center: bool):
    # Memory-map the NPZ once per worker
    global _W_PATH, _W_MODE, _W_DES, _W_PREF_CENTER
    _W_PATH = path
    _W_MODE = mode
    _W_DES = int(desired_idx)
    _W_PREF_CENTER = bool(prefer_center)

def _process_block(start_end: Tuple[int, int]) -> np.ndarray:
    """Return kept indices within [start, end) for this block."""
    if not hasattr(_process_block, "_z"):
        # Note: mmap_mode='r' massively reduces startup time/RAM
        _process_block._z = np.load(_W_PATH, allow_pickle=True, mmap_mode='r')
    z = _process_block._z
    start, end = start_end
    keep_local = []

    if _W_MODE == "anywhere":
        sa = z["seq_array"]
        for i in range(start, end):
            if np.any(sa[i].astype(np.int64) == _W_DES):
                keep_local.append(i)
        return np.asarray(keep_local, dtype=np.int64)

    # focus mode
    sa = z["seq_array"]
    sl = z["seq_lens"]
    sm_all = z["seq_mappings"]
    use_center = _W_PREF_CENTER and ("refine_kmer_center_idx" in z.files)
    if use_center:
        ci = z["refine_kmer_center_idx"]

    for i in range(start, end):
        try:
            seq_len = int(sl[i])
            if seq_len <= 0:
                continue
            if use_center:
                cidx = int(ci[i])
                if 0 <= cidx < seq_len:
                    if int(sa[i][cidx]) == _W_DES:
                        keep_local.append(i)
                    continue  # handled
            sm = sm_all[i][: seq_len + 1]
            if len(sm) < 2:
                continue
            center_sample = int(sm[-1]) // 2
            pos = int(np.searchsorted(sm, center_sample, side="right") - 1)
            if pos < 0: pos = 0
            elif pos >= seq_len: pos = seq_len - 1
            if int(sa[i][pos]) == _W_DES:
                keep_local.append(i)
        except Exception:
            # skip on error
            continue

    return np.asarray(keep_local, dtype=np.int64)

def build_blocks(n: int, block_size: int, indices: np.ndarray = None) -> List[Tuple[int, int]]:
    """Create contiguous [start,end) blocks. If 'indices' is provided (precheck),
    we re-chunk those into blocks of similar size for balanced work."""
    if indices is None:
        blocks = []
        for s in range(0, n, block_size):
            e = min(s + block_size, n)
            blocks.append((s, e))
        return blocks
    # Re-chunk a list of candidate indices into pseudo-contiguous batches
    # (not strictly contiguous, but grouped for fewer tasks)
    blocks = []
    for s in range(0, len(indices), block_size):
        e = min(s + block_size, len(indices))
        # Store as a dense mini-range by packing start/end plus the actual slice
        # We’ll remap in worker by iterating the specific indices
        blocks.append((s, e))
    # We’ll handle remapping in a dedicated worker if we go with index-list mode.
    # Simpler alternative: return list of numpy arrays of indices; implement a separate worker.
    return blocks

# A separate worker for candidate-index lists (when --precheck prunes set)
def _process_index_slice(args: Tuple[np.ndarray, int, int]) -> np.ndarray:
    """Process a slice [s:e) over a candidate index array, return kept index values."""
    cand_idx, s, e = args
    if not hasattr(_process_index_slice, "_z"):
        _process_index_slice._z = np.load(_W_PATH, allow_pickle=True, mmap_mode='r')
    z = _process_index_slice._z

    keep_local = []
    sa = z["seq_array"]
    sl = z["seq_lens"]
    sm_all = z["seq_mappings"]
    use_center = _W_PREF_CENTER and ("refine_kmer_center_idx" in z.files)
    if use_center:
        ci = z["refine_kmer_center_idx"]

    sub = cand_idx[s:e]
    if _W_MODE == "anywhere":
        for i in sub:
            if np.any(sa[i].astype(np.int64) == _W_DES):
                keep_local.append(int(i))
        return np.asarray(keep_local, dtype=np.int64)

    for i in sub:
        try:
            seq_len = int(sl[i])
            if seq_len <= 0: continue
            if use_center:
                cidx = int(ci[i])
                if 0 <= cidx < seq_len:
                    if int(sa[i][cidx]) == _W_DES:
                        keep_local.append(int(i))
                    continue
            sm = sm_all[i][: seq_len + 1]
            if len(sm) < 2: continue
            center_sample = int(sm[-1]) // 2
            pos = int(np.searchsorted(sm, center_sample, side="right") - 1)
            if pos < 0: pos = 0
            elif pos >= seq_len: pos = seq_len - 1
            if int(sa[i][pos]) == _W_DES:
                keep_local.append(int(i))
        except Exception:
            continue
    return np.asarray(keep_local, dtype=np.int64)

# ------------------ Main ------------------

def main():
    args = parse_args()
    if not os.path.exists(args.input):
        sys.exit("Input file not found")

    t0 = time.time()
    print(f"[LOAD] Opening {args.input} (header only)...")
    # Header-only open (no mmap) just to inspect shapes quickly
    z_hdr = np.load(args.input, allow_pickle=True)
    n = validate_inputs(z_hdr, args.base)
    desired_idx = BASE_TO_IDX[args.base.upper()]
    print(f"[LOAD] Header read in {time.time()-t0:.2f}s")

    # Try fast vectorized paths upfront when appropriate
    selected_mask = None
    if args.anywhere:
        ok, mask = fast_anywhere_mask(z_hdr, desired_idx, args.verbose)
        if ok:
            selected_mask = mask
    elif args.use_center_idx:
        ok, mask = fast_center_idx_mask(z_hdr, desired_idx, args.verbose)
        if ok:
            selected_mask = mask

    if selected_mask is not None:
        selected = np.nonzero(selected_mask)[0]
        print(f"[RESULT] Vectorized selection kept {selected.size} / {n} reads")
        subset_and_write(z_hdr, args.output, selected)
        print("[COMPLETE] Done (vectorized).")
        return

    # Optional vectorized precheck to shrink the work
    candidate_idx = None
    if args.precheck and not args.anywhere:
        ok, mask = fast_anywhere_mask(z_hdr, desired_idx, args.verbose)
        if ok:
            candidate_idx = np.nonzero(mask)[0]
            print(f"[PRECHECK] Pruned to {candidate_idx.size} candidates (from {n}).")

    # Parallel block processing with mmap
    mode = "anywhere" if args.anywhere else "focus"
    workers = max(1, args.workers)
    block = max(1000, args.block_size)

    print(f"[PARALLEL] Starting: mode={mode}, workers={workers}, block_size={block}")
    start = time.time()

    kept_parts: List[np.ndarray] = []
    with Pool(processes=workers, initializer=_init_worker,
              initargs=(args.input, mode, desired_idx, args.use_center_idx)) as pool:

        if candidate_idx is None:
            # Plain contiguous blocks over [0..n)
            tasks = [(s, min(s+block, n)) for s in range(0, n, block)]
            total_units = len(tasks)
            with alive_bar(total_units, title="Filtering (blocks)") as bar:
                for kept in pool.imap_unordered(_process_block, tasks, chunksize=1):
                    kept_parts.append(kept)
                    bar()
        else:
            # Work only on candidate indices
            total = candidate_idx.size
            slices = [(candidate_idx, s, min(s+block, total)) for s in range(0, total, block)]
            total_units = len(slices)
            with alive_bar(total_units, title="Filtering (candidates)") as bar:
                for kept in pool.imap_unordered(_process_index_slice, slices, chunksize=1):
                    kept_parts.append(kept)
                    bar()

    if kept_parts:
        selected = np.unique(np.concatenate(kept_parts).astype(np.int64))
    else:
        selected = np.empty((0,), dtype=np.int64)

    dur = time.time() - start
    rate = (selected.size / dur) if dur > 0 else 0.0
    print(f"[PARALLEL DONE] Kept {selected.size} reads in {dur:.2f}s "
          f"({rate:.1f} kept/s; processed ~{n/dur:.1f} reads/s overall).")

    # Write output using the already-open header handle
    subset_and_write(z_hdr, args.output, selected)
    print("[COMPLETE] Done.")

if __name__ == "__main__":
    main()

