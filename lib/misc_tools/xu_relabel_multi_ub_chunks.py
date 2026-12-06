#!/usr/bin/env python
"""Collapse multi-UB Remora chunk labels so every UB is label 1.

Why: `remora dataset merge` gives each modified base its own label, in
alphabetical order of `mod_bases` (e.g. 'BP' -> B=1, P=2). Basehugger datasets
(`use_five_class`) map only label 1 to X (class 4); any other label becomes the
basecalled center base, so the second UB is scored as DNA in `label`,
`reference_base`, `reference_basepair`, `ln_lr_vs_ref` and the confusion
matrices. Predictions, probabilities and odds are not affected.

This writes a NEW .npz with every label >= 1 set to 1 (0 = canonical is kept).
All other arrays (signal, sequence, read ids, mod_bases, refine params, ...)
are copied unchanged. The input file is never modified.

Usage:
  python lib/misc_tools/xu_relabel_multi_ub_chunks.py IN.npz OUT.npz
  python lib/misc_tools/xu_relabel_multi_ub_chunks.py IN.npz OUT.npz --compare REFERENCE.npz

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""
import argparse
import os
import sys

import numpy as np


def relabel(src, dst, overwrite=False):
    if os.path.abspath(src) == os.path.abspath(dst):
        sys.exit('Refusing to overwrite the input file; choose a different output path.')
    if os.path.exists(dst) and not overwrite:
        sys.exit(f'{dst} exists; pass --overwrite to replace it.')
    with np.load(src, allow_pickle=True) as d:
        arrays = {k: d[k] for k in d.files}
    labels = arrays['labels']
    before = dict(zip(*np.unique(labels, return_counts=True)))
    new = labels.copy()
    new[new >= 1] = 1
    arrays['labels'] = new.astype(labels.dtype)
    after = dict(zip(*np.unique(arrays['labels'], return_counts=True)))
    tmp = dst + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, dst)
    print(f'{os.path.basename(src)}: mod_bases={arrays.get("mod_bases")} labels {before} -> {after}')
    print(f'wrote {dst}')
    return arrays


def compare(arrays, ref):
    with np.load(ref, allow_pickle=True) as r:
        ok = set(r.files) == set(arrays)
        for k in r.files:
            same = np.array_equal(np.asarray(r[k]), np.asarray(arrays[k]))
            ok &= same
            if not same:
                print(f'  differs: {k}')
    print('compare:', 'IDENTICAL to reference' if ok else 'DIFFERENT from reference')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--overwrite', action='store_true', help='replace an existing OUTPUT (never the input)')
    ap.add_argument('--compare', metavar='REF.npz', help='check every array equals a reference file')
    a = ap.parse_args()
    arr = relabel(a.input, a.output, a.overwrite)
    if a.compare and not compare(arr, a.compare):
        sys.exit(1)
