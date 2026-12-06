"""
memory_management.py

Unified memory-efficient training utilities for Basehugger pipelines.

Shared functions (pipeline-agnostic):
  - get_chunk_files         -- resolve training_chunks to a flat list of .npz paths
  - scan_labels_distribution -- fast class-count scan of a chunk file
  - group_chunks_balanced   -- per-epoch chunk shuffling (isolated RNG)
  - compute_chunk_splits    -- stable train/val split indices (called once before training)
  - load_chunk_group_data   -- load/mmap a list of chunk files into data dicts

Pipeline-specific DataLoader builders:
  - prep_chunk_group        -- Xu / Transformer pipeline (CE loss, 5-class)
  - prep_chunk_group_ctc    -- Seabream / CTC-LSTM pipeline (CTC + focus head)

By: J. R. Sumabat, G. M. Loia
Updated: 12/6/26
"""

import os
import glob
import numpy as np
import torch
import zipfile
from torch.utils.data import DataLoader, Subset, ConcatDataset


# ── Shared Utilities ──────────────────────────────────────────────────────────

def get_chunk_files(path):
    """Resolve training_chunks to a flat list of .npz file paths.
    Accepts a single path (file or dir), or a list of paths (files and/or dirs).
    """
    if isinstance(path, list):
        chunk_files = []
        for item in path:
            if os.path.isdir(item):
                chunk_files.extend(glob.glob(os.path.join(item, '*.npz')))
            else:
                chunk_files.append(item)
        return chunk_files
    if os.path.isdir(path):
        return glob.glob(os.path.join(path, '*.npz'))
    return [path]


def scan_labels_distribution(chunk_file):
    """Fast scan of the labels array to determine class distribution."""
    data = np.load(chunk_file)
    labels = data['labels']
    classes = np.unique(labels)
    counts = {int(c): int(np.sum(labels == c)) for c in classes}
    return counts


# ── Chunk Subsampling Helpers ─────────────────────────────────────────────────

def _proportional_allocate(file_counts, total_budget):
    """Distribute total_budget reads proportionally across files by their count.

    Uses largest-remainder (Hamilton) rounding so sum(allocations) == total_budget
    exactly. Files whose actual count is less than their allocation are capped at
    their count; the freed slots are redistributed among the remaining files.

    Args:
        file_counts: dict {file_path: int}  — label count per file.
        total_budget: int — global target number of reads for this label class.

    Returns:
        dict {file_path: int}  — per-file allocation (always <= file_counts[f]).
    """
    total = sum(file_counts.values())
    if total == 0 or total_budget <= 0:
        return {f: 0 for f in file_counts}

    # If total available is less than the budget, just use everything.
    if total <= total_budget:
        return dict(file_counts)

    # Iterative largest-remainder to handle files capped below their quota.
    remaining_budget = total_budget
    remaining_files = dict(file_counts)  # files still being allocated
    allocation = {f: 0 for f in file_counts}

    while remaining_budget > 0 and remaining_files:
        total_rem = sum(remaining_files.values())
        # Exact (fractional) quota for each remaining file
        quotas = {f: (cnt / total_rem) * remaining_budget for f, cnt in remaining_files.items()}
        floors = {f: int(q) for f, q in quotas.items()}
        remainder_slots = remaining_budget - sum(floors.values())

        # Award remainder slots to files with largest fractional parts
        fracs = sorted(quotas.keys(), key=lambda f: quotas[f] - floors[f], reverse=True)
        for f in fracs[:remainder_slots]:
            floors[f] += 1

        # Apply caps and identify capped files for redistribution
        newly_capped = {}
        for f, alloc in floors.items():
            capped = min(alloc, remaining_files[f])
            allocation[f] += capped
            if capped < alloc:
                newly_capped[f] = capped  # used less than allocated

        if not newly_capped:
            break  # no caps hit — allocation is final

        # Redistribute unspent budget from capped files
        spent = sum(allocation[f] for f in remaining_files)
        remaining_budget = total_budget - spent
        # Remove fully allocated or capped files
        remaining_files = {
            f: cnt for f, cnt in remaining_files.items()
            if allocation[f] < cnt
        }

    return allocation


def _subsample_chunk_indices(labels, label0_budget, label1_budget, rng):
    """Randomly subsample row indices from a labels array by binary class.

    Treats label==0 as class-0 (DNA/unmodified) and label!=0 as class-1
    (XNA/modified). Budgets are applied independently per class.

    Args:
        labels:        np.ndarray  — 1-D integer label array for one file.
        label0_budget: int or None — max rows to keep for label-0. None = keep all.
        label1_budget: int or None — max rows to keep for label-1. None = keep all.
        rng:           np.random.Generator — seeded, caller-owned.

    Returns:
        np.ndarray — sorted array of kept row indices (dtype int64).
    """
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels != 0)[0]

    if label0_budget is not None and len(idx0) > label0_budget:
        idx0 = rng.choice(idx0, size=int(label0_budget), replace=False)
    if label1_budget is not None and len(idx1) > label1_budget:
        idx1 = rng.choice(idx1, size=int(label1_budget), replace=False)

    return np.sort(np.concatenate([idx0, idx1]))


def group_chunks_balanced(chunk_files, group_size, epoch_num=0, base_seed=0):
    """Shuffle chunk files into groups of group_size using a dedicated per-epoch
    generator (isolated from global RNG). Keeps dropout / augmentation RNG state
    identical to the standard script which has no equivalent call.
    """
    epoch_gen = torch.Generator()
    epoch_gen.manual_seed(base_seed + epoch_num)
    idx = torch.randperm(len(chunk_files), generator=epoch_gen).tolist()
    chunk_files = [chunk_files[i] for i in idx]
    groups = [chunk_files[i:i + group_size] for i in range(0, len(chunk_files), group_size)]
    return groups


def compute_chunk_splits(chunk_files, hp, pipeline_tag="Basehugger"):
    """Pre-compute stable train/val split indices for each chunk file.

    Called ONCE before training begins to prevent data leakage between epochs.
    Optionally applies global per-label subsampling (max_label0_chunks /
    max_label1_chunks in hp) using a two-pass proportional allocation strategy:

      Pass 1 — scan label counts across all files (labels array only, no signal
               data) and compute per-file allocations proportional to each file's
               share of the global label pool.

      Pass 2 — randomly sample the allocated number of rows within each file,
               then draw the train/val split from that kept universe.

    When max_label0_chunks and max_label1_chunks are both None (default), the
    function behaves identically to the original implementation — no scan
    overhead, all indices used.

    Args:
        chunk_files:  List of .npz file paths.
        hp:           Hyperparams module (xu_hyperparams or sb_hyperparams).
                      Must expose hp.torch_seed and hp.validation_split_ratio.
                      Optional: hp.max_label0_chunks, hp.max_label1_chunks,
                      hp.subsample_seed.
        pipeline_tag: String prefix for log messages (default 'Basehugger').

    Returns:
        dict: {chunk_file_path: (train_indices, val_indices)}
              Indices are NumPy int64 arrays pointing into the original .npz row
              space (so downstream Subset / mmap access is unchanged).
    """
    max_l0 = getattr(hp, 'max_label0_chunks', None)
    max_l1 = getattr(hp, 'max_label1_chunks', None)
    sub_seed = getattr(hp, 'subsample_seed', None)
    if sub_seed is None:
        sub_seed = hp.torch_seed
    rng = np.random.default_rng(int(sub_seed))

    # ── Pass 1: label count scan (only when subsampling is requested) ─────────
    per_file_l0_budget = {f: None for f in chunk_files}
    per_file_l1_budget = {f: None for f in chunk_files}

    if max_l0 is not None or max_l1 is not None:
        print(f"[{pipeline_tag}] - Chunk subsampling enabled: "
              f"max_label0={max_l0}, max_label1={max_l1} (subsample_seed={sub_seed})")
        l0_counts = {}
        l1_counts = {}
        for f in chunk_files:
            try:
                labels = np.load(f, allow_pickle=True)['labels']
                l0_counts[f] = int(np.sum(labels == 0))
                l1_counts[f] = int(np.sum(labels != 0))
                print(f"   {os.path.basename(f)}: "
                      f"{l0_counts[f]:,} label-0  |  {l1_counts[f]:,} label-1")
            except Exception as e:
                print(f"[{pipeline_tag}] Warning: Could not scan labels for {f}: {e}")
                l0_counts[f] = 0
                l1_counts[f] = 0

        total_l0 = sum(l0_counts.values())
        total_l1 = sum(l1_counts.values())
        print(f"[{pipeline_tag}] - Total across all files: "
              f"{total_l0:,} label-0  |  {total_l1:,} label-1")

        if max_l0 is not None:
            per_file_l0_budget = _proportional_allocate(l0_counts, int(max_l0))
        if max_l1 is not None:
            per_file_l1_budget = _proportional_allocate(l1_counts, int(max_l1))

        print(f"[{pipeline_tag}] - Per-file allocations after proportional split:")
        for f in chunk_files:
            l0_alloc = per_file_l0_budget.get(f)
            l1_alloc = per_file_l1_budget.get(f)
            l0_str = f"{l0_alloc:,}" if l0_alloc is not None else "all"
            l1_str = f"{l1_alloc:,}" if l1_alloc is not None else "all"
            print(f"   {os.path.basename(f)} → label-0: {l0_str}  |  label-1: {l1_str}")

    # ── Pass 2: stable train/val splits over the kept index universe ──────────
    split_seed = hp.torch_seed
    torch.manual_seed(split_seed)
    print(f"[{pipeline_tag}] - Pre-computing stable train/val splits "
          f"(split seed={split_seed}) for all chunk files...")

    splits = {}
    for f in chunk_files:
        try:
            data = np.load(f, allow_pickle=True)
            labels = data['labels']

            l0_budget = per_file_l0_budget.get(f)
            l1_budget = per_file_l1_budget.get(f)

            # Subsampling active for this file — compute kept index universe
            if l0_budget is not None or l1_budget is not None:
                kept = _subsample_chunk_indices(labels, l0_budget, l1_budget, rng)
            else:
                kept = np.arange(len(labels), dtype=np.int64)

            dataset_len = len(kept)
            train_size = int((1 - hp.validation_split_ratio) * dataset_len)
            perm = torch.randperm(dataset_len)
            # Map permuted positions back to original .npz row indices
            splits[f] = (kept[perm[:train_size].numpy()],
                         kept[perm[train_size:].numpy()])

            data.close() if hasattr(data, 'close') else None
        except Exception as e:
            print(f"[{pipeline_tag}] Warning: Could not pre-compute split for {f}: {e}")

    print(f"[{pipeline_tag}] - Stable splits computed for {len(splits)} chunk files.")
    return splits


def summarize_chunk_splits(chunk_splits, pipeline_tag="Basehugger"):
    """Report the train/val read counts (by label class) for the active chunk splits.

    Loads only the labels array from each file — no signal data touched.
    Works whether or not subsampling is enabled; always reflects the actual
    index population that DataLoaders will iterate over.

    Args:
        chunk_splits: dict returned by compute_chunk_splits —
                      {file_path: (train_indices, val_indices)}.
        pipeline_tag: String prefix for log messages.

    Returns:
        dict with keys:
            total_train, total_val,
            train_label0, train_label1,
            val_label0,   val_label1
    """
    total_train_l0 = total_train_l1 = 0
    total_val_l0   = total_val_l1   = 0

    print(f"\n[{pipeline_tag}] ── Dataset Split Summary ─────────────────────────────")
    print(f"  {'File':<45}  {'Train-0':>10}  {'Train-1':>10}  {'Val-0':>10}  {'Val-1':>10}")
    print(f"  {'-'*45}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

    for f, (train_idx, val_idx) in chunk_splits.items():
        try:
            labels = np.load(f, allow_pickle=True)['labels']
            tr_labels = labels[train_idx]
            va_labels = labels[val_idx]

            tl0 = int(np.sum(tr_labels == 0))
            tl1 = int(np.sum(tr_labels != 0))
            vl0 = int(np.sum(va_labels == 0))
            vl1 = int(np.sum(va_labels != 0))

            total_train_l0 += tl0
            total_train_l1 += tl1
            total_val_l0   += vl0
            total_val_l1   += vl1

            basename = os.path.basename(f)[:45]
            print(f"  {basename:<45}  {tl0:>10,}  {tl1:>10,}  {vl0:>10,}  {vl1:>10,}")
        except Exception as e:
            print(f"  [{pipeline_tag}] Warning: could not summarize {f}: {e}")

    total_train = total_train_l0 + total_train_l1
    total_val   = total_val_l0   + total_val_l1

    print(f"  {'-'*45}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'TOTAL':<45}  {total_train_l0:>10,}  {total_train_l1:>10,}  {total_val_l0:>10,}  {total_val_l1:>10,}")
    print(f"  Train reads: {total_train:,}   Val reads: {total_val:,}   "
          f"Total: {total_train + total_val:,}")
    print(f"[{pipeline_tag}] ─────────────────────────────────────────────────────\n")

    return {
        'total_train':   total_train,
        'total_val':     total_val,
        'train_label0':  total_train_l0,
        'train_label1':  total_train_l1,
        'val_label0':    total_val_l0,
        'val_label1':    total_val_l1,
    }


def load_chunk_group_data(group_files, hp, pipeline_tag="Basehugger"):
    """Load a list of chunk files into data dicts (mmap or RAM).

    Shared loading logic used by both prep_chunk_group and prep_chunk_group_ctc.
    Returns (group_data_dicts, group_files_loaded) where group_data_dicts is a
    list of dict-like objects (mmap dicts or NpzFile objects).

    Args:
        group_files: List of .npz file paths to load.
        hp: Hyperparams module. Must expose hp.memory_efficient_training and
            hp.memory_efficient_temp_dir.
        pipeline_tag: String prefix for log messages.

    Returns:
        (group_data_dicts, group_files_loaded)
    """
    group_data_dicts = []
    group_files_loaded = []

    if hp.memory_efficient_training:
        os.makedirs(hp.memory_efficient_temp_dir, exist_ok=True)
        for f in group_files:
            try:
                # Use a deterministic folder name based on the npz file name
                base_name = os.path.splitext(os.path.basename(f))[0]
                chunk_temp = os.path.join(hp.memory_efficient_temp_dir, base_name)

                # Only extract if the folder doesn't exist or is empty
                if not os.path.exists(chunk_temp) or not os.listdir(chunk_temp):
                    os.makedirs(chunk_temp, exist_ok=True)
                    print(f"   - [Cache] Extracting {base_name}...")
                    with zipfile.ZipFile(f, 'r') as z:
                        z.extractall(path=chunk_temp)
                else:
                    print(f"   - [Cache] Reusing existing {base_name}")

                file_dict = {}
                for npy_file in glob.glob(os.path.join(chunk_temp, '*.npy')):
                    key_name = os.path.basename(npy_file).split('.npy')[0]
                    file_dict[key_name] = np.load(npy_file, mmap_mode='r')
                group_data_dicts.append(file_dict)
                group_files_loaded.append(f)
            except Exception as e:
                print(f"Error processing {f}: {e}")
    else:
        print(f"\n[{pipeline_tag}] Loading {len(group_files)} chunks directly into RAM (memory_efficient_training=False)...")
        for f in group_files:
            try:
                group_data_dicts.append(np.load(f))
                group_files_loaded.append(f)
            except Exception as e:
                print(f"Error loading {f}: {e}")

    return group_data_dicts, group_files_loaded


# ── Pipeline-Specific DataLoader Builders ─────────────────────────────────────

def prep_chunk_group(group_files, ModelDataset, use_five_class, chunk_splits, dataloader_g, hp):
    """Prepare DataLoaders for a group of chunk files — Xu / Transformer pipeline.

    Uses standard CE loss with 5-class labels. No CTC collation. No Dorado kwargs.

    Args:
        group_files: List of .npz file paths in this chunk group.
        ModelDataset: Transformer_w_kmer.ModelDataset class.
        use_five_class: Whether to use 5-class labels.
        chunk_splits: Pre-computed {file: (train_idx, val_idx)} from compute_chunk_splits.
        dataloader_g: Persistent torch.Generator for shuffle reproducibility.
        hp: Hyperparams module (xu_hyperparams).

    Returns:
        (train_loader, val_loader, temp_folder, group_data_dicts)
    """
    group_data_dicts, group_files_loaded = load_chunk_group_data(group_files, hp)
    temp_folder = None

    train_datasets = []
    val_datasets = []

    for f, c_data in zip(group_files_loaded, group_data_dicts):
        dataset_len = len(c_data['labels'])

        if f in chunk_splits:
            train_indices, val_indices = chunk_splits[f]
        else:
            print(f"[Basehugger] Warning: No pre-computed split for {f}, computing now.")
            train_size = int((1 - hp.validation_split_ratio) * dataset_len)
            indices = torch.randperm(dataset_len)
            train_indices, val_indices = indices[:train_size], indices[train_size:]

        ds_train = ModelDataset(c_data, use_five_class, training=True, noise_level=hp.augmentation_noise_level, mask_focus_base=hp.model_mask_focus_base)
        ds_val = ModelDataset(c_data, use_five_class, training=False, mask_focus_base=hp.model_mask_focus_base)

        train_datasets.append(Subset(ds_train, train_indices))
        val_datasets.append(Subset(ds_val, val_indices))

    combo_train = ConcatDataset(train_datasets)
    combo_val = ConcatDataset(val_datasets)

    num_workers = min(hp.device_num_workers, os.cpu_count() or 1)
    pin_memory = True if torch.cuda.is_available() else False

    # Read shuffle state from hyperparams, default to True
    shuffle = getattr(hp, "training_shuffle", True)

    # Use a single persistent generator (passed from caller) so its state
    # advances naturally epoch-to-epoch, mirroring the standard script's
    # single persistent DataLoader. Zero memory overhead.
    train_loader = DataLoader(combo_train, batch_size=hp.batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory, drop_last=True, prefetch_factor=hp.device_prefetch_factor, generator=dataloader_g, persistent_workers=(num_workers > 0))

    val_loader = DataLoader(combo_val, batch_size=hp.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=(num_workers > 0))

    return train_loader, val_loader, temp_folder, group_data_dicts


def prep_chunk_group_ctc(
    group_files,
    ModelDataset,
    ctc_collate_fn,
    use_five_class,
    chunk_splits,
    dorado_aug_kwargs,
    hp,
    focus_aug_scale_shared=None,
    nonfocus_aug_scale_shared=None,
    dataloader_g=None,
):
    """Prepare DataLoaders for a group of chunk files — Seabream / CTC-LSTM pipeline.

    Unlike prep_chunk_group, this function:
    - Passes Dorado corruption kwargs to ModelDataset
    - Passes mp.Value shared curriculum scales for worker-safe augmentation
    - Uses ctc_collate_fn for variable-length CTC targets

    Args:
        group_files: List of .npz file paths in this chunk group.
        ModelDataset: CTC_LSTM.ModelDataset class.
        ctc_collate_fn: CTC collation function from the model module.
        use_five_class: Whether to use 5-class labels.
        chunk_splits: Pre-computed {file: (train_idx, val_idx)} from compute_chunk_splits.
        dorado_aug_kwargs: Dict of Dorado augmentation kwargs from resolve_ctc_dorado_augmentation_kwargs.
        hp: Hyperparams module (sb_hyperparams).
        focus_aug_scale_shared: mp.Value for cross-worker focus curriculum.
        nonfocus_aug_scale_shared: mp.Value for cross-worker non-focus curriculum.
        dataloader_g: Persistent torch.Generator for shuffle reproducibility.

    Returns:
        (train_loader, val_loader, temp_folder, group_data_dicts)
    """
    group_data_dicts, group_files_loaded = load_chunk_group_data(group_files, hp, pipeline_tag="Seabream")
    temp_folder = None

    train_datasets = []
    val_datasets = []

    for f, c_data in zip(group_files_loaded, group_data_dicts):
        dataset_len = len(c_data['labels'])

        if f in chunk_splits:
            train_indices, val_indices = chunk_splits[f]
        else:
            print(f"[Seabream] Warning: No pre-computed split for {f}, computing now.")
            train_size = int((1 - hp.validation_split_ratio) * dataset_len)
            indices = torch.randperm(dataset_len)
            train_indices, val_indices = indices[:train_size], indices[train_size:]

        # Training dataset: augmentation + noise + shared curriculum scales
        ds_train = ModelDataset(
            c_data,
            use_five_class,
            training=True,
            noise_level=hp.augmentation_noise_level,
            mask_focus_base=hp.model_mask_focus_base,
            focus_aug_scale_shared=focus_aug_scale_shared,
            nonfocus_aug_scale_shared=nonfocus_aug_scale_shared,
            **dorado_aug_kwargs,
        )
        # Validation dataset: no augmentation
        ds_val = ModelDataset(
            c_data,
            use_five_class,
            training=False,
            mask_focus_base=hp.model_mask_focus_base,
            **dorado_aug_kwargs,
        )

        train_datasets.append(Subset(ds_train, train_indices))
        val_datasets.append(Subset(ds_val, val_indices))

    combo_train = ConcatDataset(train_datasets)
    combo_val = ConcatDataset(val_datasets)

    num_workers = min(hp.device_num_workers, os.cpu_count() or 1)
    pin_memory = True if torch.cuda.is_available() else False

    # Read shuffle state from hyperparams, default to True
    shuffle = getattr(hp, "training_shuffle", True)

    train_loader = DataLoader(
        combo_train,
        batch_size=hp.batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        prefetch_factor=hp.device_prefetch_factor,
        generator=dataloader_g,
        persistent_workers=(num_workers > 0),
        collate_fn=ctc_collate_fn,
    )

    val_loader = DataLoader(
        combo_val,
        batch_size=hp.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=ctc_collate_fn,
    )

    return train_loader, val_loader, temp_folder, group_data_dicts
