"""
sb_train.py

Train and evaluate deep learning models for base modification or classification tasks using nanopore sequencing data.

This script supports:
- Automatic class weight computation for imbalanced datasets
- High-confidence prediction filtering (e.g., confidence-based loss weighting)
- Adaptive loss weighting based on per-class performance gaps
- Gradient clipping and rolling median absolute deviation (MAD) stabilization
- Internal and external validation support with detailed metrics and plots
- Cosine annealing learning rate scheduler (Remora-style)
- Saving of training metadata and model checkpoints
- Optional layer freezing for fine-tuning from pretrained checkpoints

Key Features:
- Modular dataset loading via `ModelDataset`
- Masking and augmentation support (noise injection, sequence masking)
- Per-read prediction output for downstream analysis
- Configurable from `sb_hyperparams.py`, enabling flexible experiment control

T-then-V Epoch Structure:
  Unlike the legacy loop which interleaved training and validation per shard:
    [shard A: train → val] → [shard B: train → val] → ...
  This script separates all training from all validation within each epoch:
    Training pass:   [shard A: load → train → unload] → [shard B: load → train → unload] → ...
    Validation pass: [shard A: load → val   → unload] → [shard B: load → val   → unload] → ...
  Per-shard train/val read assignments are still pre-computed once and held stable
  across epochs (via chunk_splits), so reloading a shard for validation yields the
  exact same val-assigned reads with no data leakage.

To run:
    Set experiment-specific hyperparameters and paths in `sb_hyperparams.py`, then execute:
        python sb_train.py

Dependencies:
    - PyTorch, NumPy, scikit-learn, matplotlib, seaborn
    - tqdm, pandas, and a user-defined model interface in `sb_infer.py`
"""

import numpy as np
import torch

from itertools import islice
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
import multiprocessing as mp
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import glob
import gc
import shutil
import zipfile
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # must be before pyplot import
import matplotlib.pyplot as plt
from sb_hyperparams import *
import warnings
from sklearn.exceptions import UndefinedMetricWarning  # Correct import location
from sklearn.preprocessing import LabelBinarizer
import importlib.util
import pandas as pd
import sys
import argparse
import json
import types
from torch.cuda.amp import autocast, GradScaler  # Add this import
from tqdm import tqdm
from sb_infer import save_predictions_to_tsv_ctc, predict_dataset_filtered_ctc, load_model, plot_confusion_matrix
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

from lib.xu_helper_scripts.xu_dynamic_parameter_utils import create_dynamic_parser, apply_dynamic_overrides, show_available_params
from lib.xu_helper_scripts.xu_run_id_utils import get_or_generate_run_id, construct_output_path, resolve_model_file
from lib.sb_data_augment import resolve_ctc_dorado_augmentation_kwargs


# ── Batch Diagnostics and Metrics ─────────────────────────────────────────────
from lib.xu_helper_scripts.xu_batch_logging import (
    open_batch_log, 
    log_rng_state, 
    log_model_checksum, 
    log_batch_metrics, 
    compute_filtered_metrics, 
    calculate_per_class_metrics
)
from lib.xu_helper_scripts.xu_config_generation import save_configuration_snapshot
from lib.xu_helper_scripts.xu_config_generation import save_configuration_snapshot

# ── Memory Management Helper Functions ───────────────────────────────────────
from lib.memory_management import (
    get_chunk_files,
    compute_chunk_splits,
    summarize_chunk_splits,
    group_chunks_balanced,
    prep_chunk_group_ctc,
)
import sb_hyperparams


# Remove warning
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)


# To see exactly what parameters we have:
def count_parameters(model, debug_mode = False):
    """Count and print the number of trainable parameters in the model."""
    for name, param in model.named_parameters():  # Use named_parameters() instead
        if param.requires_grad and debug_mode==True:
            print(f"{name}: {param.shape}, params: {param.numel()}")
    
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Basehugger] - Total trainable parameters: {total}")


def _unwrap_dataset(dset):
    """Return underlying Dataset when wrapped by torch.utils.data.Subset."""
    while isinstance(dset, Subset):
        dset = dset.dataset
    return dset


def ctc_greedy_decode_batch(log_probs, blank_idx=0):
    # log_probs: (T,B,C)
    frame_tokens = torch.argmax(log_probs, dim=2).transpose(0, 1)  # (B,T)
    decoded = []
    for row in frame_tokens.tolist():
        out = []
        prev = None
        for t in row:
            if t != blank_idx and t != prev:
                out.append(t)
            prev = t
        decoded.append(out)
    return decoded

def _logsumexp(a, b):
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def ctc_beam_decode_batch(log_probs, beam_width=8, blank_idx=0):
    """
    log_probs: (T,B,C) torch tensor (already log-softmaxed)
    returns: List[List[int]] decoded token ids per batch item
    """
    T, B, C = log_probs.shape
    decoded = []

    # Decode each sample independently
    for b in range(B):
        lp = log_probs[:, b, :].detach().cpu().numpy()  # (T,C)

        # prefix -> (p_blank, p_nonblank) in log space
        beams = {(): (0.0, -float("inf"))}  # log(1), log(0)

        for t in range(T):
            next_beams = {}

            for prefix, (p_b, p_nb) in beams.items():
                # 1) extend with blank
                p = lp[t, blank_idx]
                nb_p_b, nb_p_nb = next_beams.get(prefix, (-float("inf"), -float("inf")))
                nb_p_b = _logsumexp(nb_p_b, p_b + p)
                nb_p_b = _logsumexp(nb_p_b, p_nb + p)
                next_beams[prefix] = (nb_p_b, nb_p_nb)

                # 2) extend with symbols
                for c in range(C):
                    if c == blank_idx:
                        continue
                    p = lp[t, c]
                    last = prefix[-1] if len(prefix) else None
                    new_prefix = prefix + (c,)

                    if c == last:
                        # stay on same prefix from blank only
                        n_p_b, n_p_nb = next_beams.get(prefix, (-float("inf"), -float("inf")))
                        n_p_nb = _logsumexp(n_p_nb, p_b + p)
                        next_beams[prefix] = (n_p_b, n_p_nb)

                        # extend repeated char only from nonblank via new prefix
                        n2_p_b, n2_p_nb = next_beams.get(new_prefix, (-float("inf"), -float("inf")))
                        n2_p_nb = _logsumexp(n2_p_nb, p_nb + p)
                        next_beams[new_prefix] = (n2_p_b, n2_p_nb)
                    else:
                        n_p_b, n_p_nb = next_beams.get(new_prefix, (-float("inf"), -float("inf")))
                        n_p_nb = _logsumexp(n_p_nb, p_b + p)
                        n_p_nb = _logsumexp(n_p_nb, p_nb + p)
                        next_beams[new_prefix] = (n_p_b, n_p_nb)

            # prune
            beams = dict(
                sorted(
                    next_beams.items(),
                    key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
                    reverse=True
                )[:max(1, int(beam_width))]
            )

        best_prefix = max(beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]))[0]
        decoded.append(list(best_prefix))

    return decoded


def ctc_decode_batch(log_probs, mode="greedy", beam_width=8, blank_idx=0):
    mode = str(mode).lower()
    if mode == "beam":
        return ctc_beam_decode_batch(log_probs, beam_width=beam_width, blank_idx=blank_idx)
    return ctc_greedy_decode_batch(log_probs, blank_idx=blank_idx)

def split_ctc_targets(targets, target_lengths):
    # targets: 1D concat, target_lengths: (B,)
    out = []
    off = 0
    for L in target_lengths.tolist():
        out.append(targets[off:off + L].tolist())
        off += L
    return out

def focal_cross_entropy(logits, targets, gamma=2.0, weight=None, reduction="mean"):
    """
    logits: (N, C)
    targets: (N,) class indices
    gamma: focal focusing parameter (gamma=0 => cross entropy)
    """
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)  # pt = p(true class)
    loss = ((1.0 - pt) ** float(gamma)) * ce

    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    return loss.mean()

def save_focus_confusion_matrix(y_true, y_pred, out_path, title, normalize_rows=False):
    labels = [1, 4, 3, 2, 5, 0]  # A, T, G, C, X, DEL
    names = ["A", "T", "G", "C", "X", "DEL"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize_rows:
        cm_f = cm.astype(np.float64)
        row_sums = cm_f.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0  # avoid divide-by-zero for empty classes
        cm_plot = (cm_f / row_sums) * 100.0
        fmt = ".1f"
    else:
        cm_plot = cm.astype(np.int64)
        fmt = "d"


    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        cbar=False,
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted focus base")
    ax.set_ylabel("True focus base")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# Training loop 
def train_model(
    model,
    chunk_files,
    ModelDataset,
    ctc_collate_fn,
    criterion,
    optimizer,
    num_epochs,
    device,
    use_five_class=True,
    dorado_aug_kwargs=None,
    focus_aug_scale_shared=None,
    nonfocus_aug_scale_shared=None,
    focus_loss_lambda=0.0,
    decode_mode="greedy",
    beam_width=8,
    decode_train_every=1,
    scheduler=None,
    warmup_epochs=0,
    high_conf_filter=True,
    initial_history=None,
    train_log_path=None,
    val_log_path=None,
    augmentation_curriculum_scale_fn=None,
    focus_curriculum_delay_epochs=0,
    focus_curriculum_ramp_epochs=0,
    nonfocus_curriculum_delay_epochs=0,
    nonfocus_curriculum_ramp_epochs=0,
):
    if dorado_aug_kwargs is None:
        dorado_aug_kwargs = {}

    # Initialize Rolling mads calculation and grad clipping
    nparams = len([p for p in model.parameters() if p.requires_grad]) #Might be useful to print out parameters

    #Rolling MADS and gradient threshold
    rolling_mads = RollingMAD(nparams, n_mads=3) if nparams > 0 else None 
    grad_max_threshs = None if rolling_mads is None else [float('inf')] * nparams

    # Initialize history from checkpoint or create new
    if initial_history:
        history = initial_history
        print(f"[Basehugger] - Continuing training from epoch {len(history['train_loss']) + 1}")
    else:
        history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'filt_acc': [], 'filt_thresh': []
        }
    
    # Initialize epoch metrics for adaptive loss
    epoch_metrics = {}
    current_adaptive_weights = None

    # Initialize high confidence filtering parameters
    conf_thresh = learning_filter_confidence_threshold  
    max_conf_thresh = learning_filter_max_confidence_threshold  
    max_frac_skip = learning_filter_max_fraction_skip
    
    # Adaptive confidence threshold - starts lower, increases as model improves
    adaptive_conf_threshold = conf_thresh
    initial_conf_threshold = conf_thresh
    adaptive_max_frac_skip = max_frac_skip  # Initialize adaptive max fraction skip

    #Early stopping
    breached = False     # Track if accuracy threshold has been breached
    early_stop_epochs = 0

    #Focus threshold for output plots
    focus_conf_threshold = 0.90

    # Focal gamma for auxiliary focus loss (0.0 => plain CE)
    focus_focal_gamma = float(globals().get("model_ctc_focus_focal_gamma", 0.0))

    if augmentation_curriculum_scale_fn is None:
        def augmentation_curriculum_scale_fn(epoch_idx, delay_ep, ramp_ep):
            return 1.0

    fc_delay = int(max(0, focus_curriculum_delay_epochs))
    fc_ramp = int(max(0, focus_curriculum_ramp_epochs))
    nfc_delay = int(max(0, nonfocus_curriculum_delay_epochs))
    nfc_ramp = int(max(0, nonfocus_curriculum_ramp_epochs))

    # Class weights for focus head CE/focal (order must match targets: A,C,G,T,X)
    _raw_w = globals().get("model_class_weights_base", [1.0, 1.0, 1.0, 1.0, 1.0])
    focus_class_weights = torch.tensor(_raw_w[:5], dtype=torch.float32, device=device)

    # Enable cuDNN benchmarking for faster training (allows slight hardware-level variance)
    torch.backends.cudnn.benchmark = True

    # Mixed precision scaler (enabled on CUDA only)
    use_amp = torch.cuda.is_available()
    scaler = GradScaler(enabled=use_amp)

    # Pre-compute stable train/val splits ONCE before training begins.
    chunk_splits = compute_chunk_splits(chunk_files, hp=sb_hyperparams)

    # Print dataset summary (always shown, subsampling on or off)
    split_summary = summarize_chunk_splits(chunk_splits, pipeline_tag="Seabream")

    # Single persistent DataLoader generator — state advances naturally across
    # epochs, matching the standard script's persistent DataLoader behavior.
    dataloader_g = torch.Generator()
    dataloader_g.manual_seed(torch_seed)

    # Dedicated seed for chunk sharding — isolated from global RNG.
    group_seed = torch_seed

    # Global iteration counter for batch.log (persists across shards)
    global_iteration = 0

    # Track last per-class metrics for saving with final checkpoint
    last_val_per_class_metrics = None
    last_train_per_class_metrics = None

    #Warmup 
    warmup_epochs = int(max(0, warmup_epochs))
    base_lrs = [float(pg['lr']) for pg in optimizer.param_groups]

    # Pin the global RNG to a dedicated training seed immediately before the epoch loop.
    # training_rng_seed = torch_seed
    # torch.manual_seed(training_rng_seed)
    # print(f"[Basehugger] - Using training loop seed {training_rng_seed} for reproducible dropout.")

    if training_batch_log:
        batch_fp = open(os.path.join(output_dir, 'batch.log'), 'w', buffering=1)
        batch_fp.write("Iteration\tShard\tLoss\n")

    for epoch in range(num_epochs):
        # --- Chunk sharding for memory-efficient loading ---
        if len(chunk_files) == 1:
            grouped_chunks = [chunk_files]
        else:
            grouped_chunks = group_chunks_balanced(chunk_files, concurrent_chunk_loading, epoch_num=epoch, base_seed=group_seed)

        n_shards = len(grouped_chunks)

        # Augmentation curriculum (shared scales update)
        fs = float(augmentation_curriculum_scale_fn(epoch, fc_delay, fc_ramp))
        nfs = float(augmentation_curriculum_scale_fn(epoch, nfc_delay, nfc_ramp))
        # Update shared mp.Value scales so DataLoader workers pick up the change
        if focus_aug_scale_shared is not None:
            focus_aug_scale_shared.value = max(0.0, min(1.0, fs))
        if nonfocus_aug_scale_shared is not None:
            nonfocus_aug_scale_shared.value = max(0.0, min(1.0, nfs))
        if fc_delay > 0 or fc_ramp > 0 or nfc_delay > 0 or nfc_ramp > 0:
            print(
                f"[Basehugger] - epoch {epoch + 1}/{num_epochs} "
                f"focus_aug_scale={fs:.4f} nonfocus_aug_scale={nfs:.4f}"
            )

        model.train()
        train_seq_correct = 0
        train_seq_total = 0
        train_xna_correct = 0
        train_xna_total = 0
        train_focus_true = []
        train_focus_pred = []
        train_focus_conf = []
        train_loss = 0
        train_total = 0

        # Epoch-level val accumulators (across all shards)
        epoch_val_loss = 0
        epoch_val_total = 0
        epoch_val_seq_correct = 0
        epoch_val_seq_total = 0
        epoch_val_xna_correct = 0
        epoch_val_xna_total = 0
        epoch_val_focus_true = []
        epoch_val_focus_pred = []
        epoch_val_focus_conf = []

        # Linear warmup for first warmup_epochs
        if warmup_epochs > 0 and (epoch + 1) <= warmup_epochs:
            warm_frac = float(epoch + 1) / float(max(1, warmup_epochs))
            for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                pg['lr'] = base_lr * warm_frac

        print(f"\nEpoch {epoch+1}/{num_epochs} — {n_shards} shard(s) of {concurrent_chunk_loading} chunk(s) each.")

        # Independently shuffle shard visit order for each pass using isolated generators.
        _trn_gen = torch.Generator()
        _trn_gen.manual_seed(group_seed + epoch * 2)
        train_shard_order = torch.randperm(n_shards, generator=_trn_gen).tolist()

        _val_gen = torch.Generator()
        _val_gen.manual_seed(group_seed + epoch * 2 + 1)
        val_shard_order = torch.randperm(n_shards, generator=_val_gen).tolist()

        print(f"  Train shard order: {[i+1 for i in train_shard_order]}")
        print(f"  Val   shard order: {[i+1 for i in val_shard_order]}")

        # --- Training pass: iterate all shards ---
        print(f"\n[Epoch {epoch+1}] Training pass ({n_shards} shard(s))")
        for pass_idx, group_idx in enumerate(train_shard_order):
            chunk_group = grouped_chunks[group_idx]
            print(f"\n--- Shard {group_idx+1}/{n_shards} [Train] (pass {pass_idx+1}/{n_shards}) ---")
            train_loader, val_loader, temp_folder, group_data_dicts = prep_chunk_group_ctc(
                chunk_group, ModelDataset, ctc_collate_fn, use_five_class, chunk_splits,
                dorado_aug_kwargs,
                hp=sb_hyperparams,
                focus_aug_scale_shared=focus_aug_scale_shared,
                nonfocus_aug_scale_shared=nonfocus_aug_scale_shared,
                dataloader_g=dataloader_g,
            )

            batches_per_epoch = len(train_loader)

            model.train()
            train_pbar = tqdm(
                islice(train_loader, batches_per_epoch),
                desc=f'Epoch {epoch+1} Shard {group_idx+1} [Train]',
                total=batches_per_epoch
            )

            # Training Loop
            for batch_idx, batch in enumerate(train_pbar):
                if batch_idx == 0:
                    torch.manual_seed(torch_seed + epoch + group_idx)

                # Move batch to device
                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                        for k, v in batch.items()}

                optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=use_amp):
                    out = model(batch)
                    logits = out["ctc_logits"]          # (T,B,C)
                    focus_logits = out["focus_logits"]  # (B,5)

                    log_probs = F.log_softmax(logits, dim=2)

                    T, B, _ = log_probs.shape
                    frame_probs = torch.softmax(logits, dim=2)  # (T,B,C)
                    center_frame_conf = frame_probs[T // 2].max(dim=1).values.detach().cpu().tolist()

                    input_lengths = torch.full(
                        (B,), T, dtype=torch.long, device=log_probs.device
                    )

                    targets = batch["targets"]
                    target_lengths = batch["target_lengths"]

                    ctc_loss = criterion(log_probs, targets, input_lengths, target_lengths)

                    # focus_target_token is 1..5 (A,T,G,C,X), 0 means invalid/missing
                    focus_toks = batch["focus_target_token"]
                    focus_mask = (focus_toks >= 1) & (focus_toks <= 5)

                    if focus_loss_lambda > 0.0 and torch.any(focus_mask):
                        focus_targets = (focus_toks[focus_mask] - 1).long()  # map 1..5 -> 0..4
                        if focus_focal_gamma > 0.0:
                            focus_loss = focal_cross_entropy(
                                focus_logits[focus_mask],
                                focus_targets,
                                gamma=focus_focal_gamma,
                                weight=focus_class_weights,
                                reduction="mean",
                            )
                        else:
                            focus_loss = F.cross_entropy(
                                focus_logits[focus_mask],
                                focus_targets,
                                weight=focus_class_weights,
                            )
                    else:
                        focus_loss = torch.tensor(0.0, device=log_probs.device)

                    loss = ctc_loss + (focus_loss_lambda * focus_loss)

                # Sequence-level exact-match accuracy (sampled decode for speed)
                decode_every = max(1, int(decode_train_every))
                should_decode = (batch_idx % decode_every == 0)

                if should_decode:
                    with torch.no_grad():
                        decoded = ctc_decode_batch(
                            log_probs,
                            mode=decode_mode,
                            beam_width=beam_width,
                            blank_idx=0,
                        )
                        target_seqs = split_ctc_targets(targets, target_lengths)
                        focus_idx_batch = batch["focus_target_index"].detach().cpu().tolist()

                        for i, (pred, tgt) in enumerate(zip(decoded, target_seqs)):
                            ok = (pred == tgt)
                            train_seq_correct += int(ok)
                            train_seq_total += 1
                            if 5 in tgt:  # token 5 == X
                                train_xna_correct += int(ok)
                                train_xna_total += 1
                            fidx = int(focus_idx_batch[i])
                            if fidx >= 0 and fidx < len(tgt):
                                true_tok = int(tgt[fidx])
                                pred_tok = int(pred[fidx]) if fidx < len(pred) else 0
                                if true_tok in (1, 2, 3, 4, 5):
                                    train_focus_true.append(true_tok)
                                    train_focus_pred.append(pred_tok if pred_tok in (1, 2, 3, 4, 5) else 0)
                                    train_focus_conf.append(float(center_frame_conf[i]))

                # Backward pass (scaled for AMP)
                scaler.scale(loss).backward()

                if use_amp and (training_batch_log or model_enable_grad_clipping is not False):
                    scaler.unscale_(optimizer)

                if training_batch_log:
                    log_batch_metrics(epoch, batch_idx, model, batch['label'], batch, loss.item(), grad_computed=True, shard=group_idx+1)

                # Grad clipping (must unscale before clipping)
                if model_enable_grad_clipping is not False:
                    grad_maxs = apply_clipping(model, grad_max_threshs)

                    # Optional - Apply rolling MADS
                    if model_enable_rolling_mads is not None:
                        grad_max_threshs = rolling_mads.update(grad_maxs)

                # Optimizer step
                scaler.step(optimizer)
                scaler.update()

                if training_batch_log:
                    batch_fp.write(f"{(epoch * 1000) + batch_idx}\t{group_idx+1}\t{loss.detach().cpu():.6f}\n")

                # Update training metrics (CTC: track loss only)
                global_iteration += 1
                train_total += 1
                train_loss += loss.item()

                postfix_dict = {
                    'loss': f'{loss.item():.4f}',
                    'ctc': f'{ctc_loss.item():.4f}',
                    'focus': f'{focus_loss.item():.4f}',
                }

                train_pbar.set_postfix(postfix_dict)

            # Fully unload shard - train_loader, val_loader, and data dicts.
            del train_loader
            del val_loader
            del group_data_dicts
            gc.collect()
            torch.cuda.empty_cache()

        # --- Validation pass: iterate all shards, no weight updates ---
        print(f"\n[Epoch {epoch+1}] Validation pass ({n_shards} shard(s))")
        model.eval()
        for pass_idx, group_idx in enumerate(val_shard_order):
            chunk_group = grouped_chunks[group_idx]
            print(f"\n--- Shard {group_idx+1}/{n_shards} [Val] (pass {pass_idx+1}/{n_shards}) ---")
            train_loader, val_loader, temp_folder, group_data_dicts = prep_chunk_group_ctc(
                chunk_group, ModelDataset, ctc_collate_fn, use_five_class, chunk_splits,
                dorado_aug_kwargs,
                hp=sb_hyperparams,
                focus_aug_scale_shared=focus_aug_scale_shared,
                nonfocus_aug_scale_shared=nonfocus_aug_scale_shared,
                dataloader_g=dataloader_g,
            )

            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} Shard {group_idx+1} [Val]', leave=False)
            with torch.no_grad():
                for batch in val_pbar:
                    batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                            for k, v in batch.items()}

                    with autocast(enabled=use_amp):
                        out = model(batch)
                        logits = out["ctc_logits"]          # (T,B,C)
                        focus_logits = out["focus_logits"]  # (B,5)

                        log_probs = F.log_softmax(logits, dim=2)
                        T, B, _ = log_probs.shape
                        frame_probs = torch.softmax(logits, dim=2)  # (T,B,C)
                        center_frame_conf = frame_probs[T // 2].max(dim=1).values.detach().cpu().tolist()
                        input_lengths = torch.full((B,), T, dtype=torch.long, device=log_probs.device)
                        targets = batch["targets"]
                        target_lengths = batch["target_lengths"]

                        ctc_loss = criterion(log_probs, targets, input_lengths, target_lengths)

                        focus_toks = batch["focus_target_token"]
                        focus_mask = (focus_toks >= 1) & (focus_toks <= 5)

                        if focus_loss_lambda > 0.0 and torch.any(focus_mask):
                            focus_targets = (focus_toks[focus_mask] - 1).long()
                            focus_loss = F.cross_entropy(
                                focus_logits[focus_mask],
                                focus_targets,
                                weight=focus_class_weights,
                            )
                        else:
                            focus_loss = torch.tensor(0.0, device=log_probs.device)

                        batch_loss = ctc_loss + (focus_loss_lambda * focus_loss)

                        decoded = ctc_decode_batch(
                            log_probs,
                            mode=decode_mode,
                            beam_width=beam_width,
                            blank_idx=0,
                        )

                        target_seqs = split_ctc_targets(targets, target_lengths)
                        focus_idx_batch = batch["focus_target_index"].detach().cpu().tolist()
                        for i, (pred, tgt) in enumerate(zip(decoded, target_seqs)):
                            ok = (pred == tgt)
                            epoch_val_seq_correct += int(ok)
                            epoch_val_seq_total += 1
                            if 5 in tgt:
                                epoch_val_xna_correct += int(ok)
                                epoch_val_xna_total += 1
                            fidx = int(focus_idx_batch[i])
                            if fidx >= 0 and fidx < len(tgt):
                                true_tok = int(tgt[fidx])
                                pred_tok = int(pred[fidx]) if fidx < len(pred) else 0
                                if true_tok in (1, 2, 3, 4, 5):
                                    epoch_val_focus_true.append(true_tok)
                                    epoch_val_focus_pred.append(pred_tok if pred_tok in (1, 2, 3, 4, 5) else 0)
                                    epoch_val_focus_conf.append(float(center_frame_conf[i]))
                        epoch_val_loss += batch_loss.item() * B
                        epoch_val_total += B
                        val_pbar.set_postfix({
                            'loss': f'{epoch_val_loss/max(epoch_val_total,1):.4f}',
                            'ctc': f'{ctc_loss.item():.4f}',
                            'focus': f'{focus_loss.item():.4f}',
                        })

            # Fully unload shard after validation.
            del train_loader
            del val_loader
            del group_data_dicts
            gc.collect()
            torch.cuda.empty_cache()


        # --- End of Epoch Logic (after all shards) ---
        val_loss = epoch_val_loss / max(epoch_val_total, 1)

        train_loss = train_loss / max(train_total, 1)
        train_acc = 100.0 * train_seq_correct / max(train_seq_total, 1)
        val_acc = 100.0 * epoch_val_seq_correct / max(epoch_val_seq_total, 1)

        train_xna_acc = 100.0 * train_xna_correct / max(train_xna_total, 1)
        val_xna_acc = 100.0 * epoch_val_xna_correct / max(epoch_val_xna_total, 1)

        filt_acc = 0.0
        filt_thr = 0.0

        train_per_class_metrics = []
        val_per_class_metrics = []

        # Persist placeholders for checkpoint compatibility
        last_train_per_class_metrics = train_per_class_metrics
        last_val_per_class_metrics = val_per_class_metrics

        # Step scheduler after warmup (Cosine scheduler is epoch-based, no val arg)
        if scheduler is not None and (epoch + 1) > warmup_epochs:
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']


        # Adaptive high-confidence filtering
        if learning_high_confidence_filter and epoch > 5:
            # Gradually increase confidence threshold as model improves
            progress_ratio = min(1.0, epoch / num_epochs)
            target_conf = initial_conf_threshold + (0.3 * progress_ratio)  # Increase by up to 0.3
            adaptive_conf_threshold = min(max_conf_thresh, target_conf)  # Cap at max_conf_thresh
            
            # Adjust max fraction skip based on validation accuracy
            if val_acc > 90:
                adaptive_max_frac_skip = max(0.05, max_frac_skip * 0.8)  # Reduce focus
            elif val_acc < 80:
                adaptive_max_frac_skip = min(0.3, max_frac_skip * 1.2)   # Increase focus
            else:
                adaptive_max_frac_skip = max_frac_skip
        else:
            adaptive_conf_threshold = conf_thresh
            adaptive_max_frac_skip = max_frac_skip

        # Optional adaptive logic for CTC (loss-based)
        adaptive_conf_threshold = conf_thresh
        adaptive_max_frac_skip = max_frac_skip


        # Add to your history updates
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['filt_acc'].append(filt_acc * 100)  # Remove .item()
        history['filt_thresh'].append(filt_thr)

        pass

        if len(train_focus_true) > 0:
            print("\n[Focus Base Metrics - Train]")
            print(classification_report(
                train_focus_true, train_focus_pred,
                labels=[1, 4, 3, 2, 5, 0],
                target_names=["A", "T", "G", "C", "X", "DEL"],
                digits=3, zero_division=0,
            ))

            # Unfiltered (overwrite each epoch)
            save_focus_confusion_matrix(
                train_focus_true, train_focus_pred,
                os.path.join(output_dir, "focus_confusion_train_current.png"),
                "Focus Base Confusion (Train) - Current",
                normalize_rows=False,
            )
            save_focus_confusion_matrix(
                train_focus_true, train_focus_pred,
                os.path.join(output_dir, "focus_confusion_train_current_normalized_pct.png"),
                "Focus Base Confusion % of All Reads (Train) - Current",
                normalize_rows=True,
            )

            # Filtered by confidence
            tr_idx = [i for i, c in enumerate(train_focus_conf) if c >= focus_conf_threshold]
            tr_true_f = [train_focus_true[i] for i in tr_idx]
            tr_pred_f = [train_focus_pred[i] for i in tr_idx]
            if len(tr_true_f) > 0:
                save_focus_confusion_matrix(
                    tr_true_f, tr_pred_f,
                    os.path.join(output_dir, "focus_confusion_train_current_filtered.png"),
                    f"Focus Base Confusion (Train, conf>={focus_conf_threshold:.2f}) - Current",
                    normalize_rows=False,
                )
                save_focus_confusion_matrix(
                    tr_true_f, tr_pred_f,
                    os.path.join(output_dir, "focus_confusion_train_current_filtered_normalized_pct.png"),
                    f"Focus Base Confusion % of Filtered Reads (Train, conf>={focus_conf_threshold:.2f}) - Current",
                    normalize_rows=True,
                )

        if len(epoch_val_focus_true) > 0:
            print("\n[Focus Base Metrics - Val]")
            print(classification_report(
                epoch_val_focus_true, epoch_val_focus_pred,
                labels=[1, 4, 3, 2, 5, 0],
                target_names=["A", "T", "G", "C", "X", "DEL"],
                digits=3, zero_division=0,
            ))

            # Unfiltered (overwrite each epoch)
            save_focus_confusion_matrix(
                epoch_val_focus_true, epoch_val_focus_pred,
                os.path.join(output_dir, "focus_confusion_val_current.png"),
                "Focus Base Confusion (Val) - Current",
                normalize_rows=False,
            )
            save_focus_confusion_matrix(
                epoch_val_focus_true, epoch_val_focus_pred,
                os.path.join(output_dir, "focus_confusion_val_current_normalized_pct.png"),
                "Focus Base Confusion % of All Reads (Val) - Current",
                normalize_rows=True,
            )

            # Filtered by confidence
            va_idx = [i for i, c in enumerate(epoch_val_focus_conf) if c >= focus_conf_threshold]
            va_true_f = [epoch_val_focus_true[i] for i in va_idx]
            va_pred_f = [epoch_val_focus_pred[i] for i in va_idx]
            if len(va_true_f) > 0:
                save_focus_confusion_matrix(
                    va_true_f, va_pred_f,
                    os.path.join(output_dir, "focus_confusion_val_current_filtered.png"),
                    f"Focus Base Confusion (Val, conf>={focus_conf_threshold:.2f}) - Current",
                    normalize_rows=False,
                )
                save_focus_confusion_matrix(
                    va_true_f, va_pred_f,
                    os.path.join(output_dir, "focus_confusion_val_current_filtered_normalized_pct.png"),
                    f"Focus Base Confusion % of Filtered Reads (Val, conf>={focus_conf_threshold:.2f}) - Current",
                    normalize_rows=True,
                )


        
        # Log CTC epoch metrics using the seven-column schema created by
        # setup_training_logs. Accuracy is sequence-level exact match. The
        # confusion matrices summarize focus-token calls in A,T,G,C,X,DEL
        # order; training uses the decoded sample controlled by
        # decode_train_every, while validation decodes every sequence.
        if train_log_path and val_log_path:
            focus_labels = [1, 4, 3, 2, 5, 0]
            train_cm = confusion_matrix(
                train_focus_true, train_focus_pred, labels=focus_labels
            )
            val_cm = confusion_matrix(
                epoch_val_focus_true, epoch_val_focus_pred, labels=focus_labels
            )
            with open(val_log_path, "a") as fp:
                fp.write(
                    f"val\t{epoch}\t{global_iteration}\t{val_acc / 100.0:.6f}\t"
                    f"{val_loss:.6f}\t{epoch_val_seq_total}\t{val_cm.tolist()}\n"
                )
            with open(train_log_path, "a") as fp:
                fp.write(
                    f"trn\t{epoch}\t{global_iteration}\t{train_acc / 100.0:.6f}\t"
                    f"{train_loss:.6f}\t{train_seq_total}\t{train_cm.tolist()}\n"
                )
        
        # Stability monitoring (Remora-style)
        if breached:
            if val_acc/100 <= learning_regression_threshold :
                print(f'Warning: Training becoming unstable. Validation accuracy dropped below {learning_regression_threshold *100}%')
        else:
            if val_acc/100 >= learning_breach_threshold :
                breached = True
                print(f'Breached {learning_breach_threshold *100}% accuracy threshold!')
        
            # Early stopping check on validation loss (lower is better)
            if epoch == 0:
                best_val_loss = val_loss

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_epochs = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_file': model_file,
                    'model_config': model_config,
                    'history': history,
                    'val_loss': val_loss,
                    'best_val_loss': best_val_loss,
                }, os.path.join(output_dir, 'best_model_checkpoint.pth'))
            else:
                early_stop_epochs += 1
                if early_stop_epochs >= learning_patience:
                    print(f'No val-loss improvement for {learning_patience} epochs. Stopping early.')
                    break

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'model_file': model_file,
                'model_config': model_config,
                'history': history,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }, os.path.join(output_dir, 'current_model_checkpoint.pth'))
        # Periodic checkpoint saving based on parameter
        if 'model_checkpoint_save_interval' in globals() and isinstance(model_checkpoint_save_interval, int):
            if model_checkpoint_save_interval > 0 and ((epoch + 1) % model_checkpoint_save_interval == 0):
                epoch_ckpt_dir = os.path.join(output_dir, 'epoch_checkpoints')
                os.makedirs(epoch_ckpt_dir, exist_ok=True)
                epoch_ckpt_path = os.path.join(epoch_ckpt_dir, f'epoch_{epoch+1}_checkpoint.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_file': model_file,
                    'model_config': model_config,
                    'history': history,
                    'val_loss': val_loss,
                    'best_val_loss': best_val_loss,
                }, epoch_ckpt_path)


        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Seq Exact: {train_acc:.2f}% | Train XNA Exact: {train_xna_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Seq Exact: {val_acc:.2f}% | Val XNA Exact: {val_xna_acc:.2f}%")
        print(f"Learning Rate: {current_lr:.2e}")
        print("-" * 50)

    if training_batch_log:
        batch_fp.close()
            
    return history

def apply_clipping(model, grad_max_threshs):
    """Apply gradient clipping to model parameters."""
    parameters = [p for p in model.parameters() if p.requires_grad]

    # Keep fixed length; parameters with no grad contribute 0.0
    grad_maxs = []
    for p in parameters:
        if p.grad is None:
            grad_maxs.append(0.0)
        else:
            grad_maxs.append(float(torch.max(torch.abs(p.grad.detach()))))

    if model_enable_grad_clipping == True:
        for grp_gm, grp_gmt, grp_params in zip(grad_maxs, grad_max_threshs, parameters):
            if grp_params.grad is None:
                continue
            if grp_gm > grp_gmt:
                grp_params.grad.data.clamp_(min=-grp_gmt, max=grp_gmt)

    return grad_maxs


class RollingMAD:
    """Calculate rolling median absolute deviation cap over a specified
    window for a vector of values"""
    def __init__(self, nparams, n_mads=0, window=3000, default_to=None):
        self.n_mads = n_mads
        self.default_to = default_to
        self._window_data = np.empty((nparams, window), dtype="f4")
        self._curr_iter = 0
        self.scaling_factor = 1.4826  # To match standard deviation for normal distribution
        self._window = window  # Store window size explicitly

    def update(self, vals):
        if self._curr_iter < self._window:  # Use _window instead of self.window
            self._window_data[:, self._curr_iter] = vals
            self._curr_iter += 1
            if self.default_to is not None:
                return [self.default_to] * len(vals)
            return vals

        self._window_data = np.roll(self._window_data, -1, axis=1)
        self._window_data[:, -1] = vals

        meds = np.median(self._window_data[:, :self._curr_iter], axis=1)
        mads = self.scaling_factor * np.median(
            np.abs(self._window_data[:, :self._curr_iter] - meds[:, np.newaxis]), 
            axis=1
        )
        return meds + (self.n_mads * mads)

    # Optional: Keep the property for external access
    @property
    def window(self):
        return self._window
    
def generate_evaluation_report(inference_res, classes, output_dir, dataset_name, plot_confusion=True):
    """
    Generate evaluation report including confusion matrix and classification metrics
    
    Args:
        inference_res (dict): Dictionary containing prediction results with 'filtered' and 'unfiltered' data
        classes (list): List of class names
        output_dir (str): Directory to save output files
        dataset_name (str): Name of the dataset (used for file naming)
        plot_confusion (bool): Whether to generate confusion matrix plots (default: True)
    
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    results = {}
    
    # Plot confusion matrices if requested
    if plot_confusion:
        # Unfiltered confusion matrix
        confusion_matrix_path = os.path.join(output_dir, f'confusion_matrix_{dataset_name}.pdf')
        plot_confusion_matrix(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            classes,
            confusion_matrix_path
        )
        
        # Filtered confusion matrix (if filtered results exist)
        if len(inference_res['filtered']['labels']) > 0:
            filtered_cm_path = os.path.join(output_dir, f'confusion_matrix_{dataset_name}_filtered.pdf')
            plot_confusion_matrix(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                classes,
                filtered_cm_path
            )
    
    # Generate classification reports
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
        all_labels = np.arange(len(classes))
        
        # Unfiltered results
        unfiltered_report = classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=classes,
            labels=all_labels,
            zero_division=0,
            output_dict=True  # Return as dictionary
        )
        results['unfiltered'] = unfiltered_report
        
        # Print unfiltered results
        print(f"\nClassification Report for {dataset_name} (unfiltered):")
        print(classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=classes,
            labels=all_labels,
            zero_division=0
        ))
        
        # Filtered results (if they exist)
        if len(inference_res['filtered']['labels']) > 0:
            filtered_report = classification_report(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                target_names=classes,
                labels=all_labels,
                zero_division=0,
                output_dict=True
            )
            results['filtered'] = filtered_report
            
            # Print filtered results
            print(f"\nClassification Report for {dataset_name} (filtered):")
            print(classification_report(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                target_names=classes,
                labels=all_labels,
                zero_division=0
            ))
    
    return results

def plot_training_history(history, output_dir):
    """Plot training history."""
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.pdf'))
    plt.close()

def setup_training_logs(output_dir, num_classes):
    """Setup training log files with appropriate headers."""
    # Create training log file
    train_log_path = os.path.join(output_dir, 'training_log.tsv')
    val_log_path = os.path.join(output_dir, 'validation_log.tsv')
    
    # Write headers
    with open(train_log_path, 'w') as f:
        f.write("Val_Type\tEpoch\tIteration\tAccuracy\tLoss\tNum_Calls\tConfusion_Matrix\n")
    
    with open(val_log_path, 'w') as f:
        f.write("Val_Type\tEpoch\tIteration\tAccuracy\tLoss\tNum_Calls\tConfusion_Matrix\n")
    
    return train_log_path, val_log_path

def collect_runtime_hyperparams(scope):
    """
    scope: usually globals()
    Returns JSON-serializable dict of user hyperparams.
    """
    out = {}
    skip_prefixes = ("__",)
    skip_names = {
        "np", "pd", "torch", "os", "sys", "argparse",
        "Dataset", "DataLoader", "Adam", "AdamW",
    }

    for k, v in scope.items():
        if k in skip_names:
            continue
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        if callable(v):
            continue

        # keep simple JSON-safe types
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, dict, tuple)):
            out[k] = v
        else:
            # fallback string representation for odd types
            out[k] = str(v)

    return out

def save_metadata(output_dir, model, checkpoint_path = None):
    """Save run parameters to a metadata file."""
    print('Saving parameter information to metadata file')
    # Get model parameters and architecture details
    model_params = {
        'total_params': sum(p.numel() for p in model.parameters()),
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'architecture': str(model),  # This will print the model's structure
        'state_dict_keys': list(model.state_dict().keys())  # List all layers
    }

    all_params = collect_runtime_hyperparams(globals())

    metadata = {
        'Model Architecture': model_params,

        "Run Info": {
            "run_id": run_id,
            "model_file": model_file,
            "checkpoint_path": checkpoint_path,
            "output_directory": output_dir,
        },
        "All Hyperparameters": all_params,
    }
    
    with open(os.path.join(output_dir, 'metadata.txt'), 'w') as f:
        for section, params in metadata.items():
            f.write(f"\n{section}:\n")
            f.write("-" * 50 + "\n")
            for param_name, param_value in params.items():
                f.write(f"{param_name}: {param_value}\n")

def resolve_checkpoint_path(checkpoint_path, output_working_directory, checkpoint_type="final"):
    """
    Resolves the checkpoint path, handling both absolute paths and directory names.
    
    Args:
        checkpoint_path: Either an absolute path ending in .pth or a directory name in UUID format
        output_working_directory: Base directory for model checkpoints
        checkpoint_type: Type of checkpoint to load - "best" (best_model_checkpoint.pth) or "final" (model_checkpoint.pth)
    
    Returns:
        str: The absolute path to the checkpoint file, or None if checkpoint_path is None or file doesn't exist
    """
    if not checkpoint_path:
        return None
        
    # If it's already a .pth file path, verify it exists
    if checkpoint_path.endswith('.pth'):
        if os.path.isfile(checkpoint_path):
            return checkpoint_path
        else:
            print(f"[Warning] Checkpoint file not found at: {checkpoint_path}")
            return None
    
    # Determine checkpoint filename based on type
    if checkpoint_type == "best":
        checkpoint_filename = 'best_model_checkpoint.pth'
    elif checkpoint_type == "final":
        checkpoint_filename = 'model_checkpoint.pth'
    else:
        print(f"[Warning] Invalid checkpoint_type: {checkpoint_type}. Using 'final' as default.")
        checkpoint_filename = 'model_checkpoint.pth'
        
    # Otherwise, construct and verify the full path from the directory
    full_path = os.path.join(output_working_directory, checkpoint_path, checkpoint_filename)
    if os.path.isfile(full_path):
        return full_path
    else:
        print(f"[Warning] Checkpoint file not found at: {full_path}")
        
        # If "best" was requested but not found, try "final" as fallback
        if checkpoint_type == "best":
            fallback_path = os.path.join(output_working_directory, checkpoint_path, 'model_checkpoint.pth')
            if os.path.isfile(fallback_path):
                print(f"[Info] Best checkpoint not found, using final checkpoint as fallback: {fallback_path}")
                return fallback_path
            else:
                print(f"[Warning] Neither best nor final checkpoint found. Tried:")
                print(f"  - {full_path}")
                print(f"  - {fallback_path}")
        
        return None

def load_checkpoint(model, optimizer, checkpoint_path, device, load_optimizer=False):
    """
    Load model and training state from checkpoint if it exists.
    
    Args:
        model: The model instance to load weights into
        optimizer: The optimizer instance to load state into
        checkpoint_path: Path to the checkpoint file
        device: The device to load the model onto
        load_optimizer: Whether to load optimizer state (default: False)
                       Set to False for fine-tuning with different parameters
    
    Returns:
        tuple: (success_flag, initial_history)
            - success_flag (bool): Whether checkpoint was loaded successfully
            - initial_history (dict): Training history from checkpoint, or None
    """
    if not checkpoint_path:
        return False, None
    
    try:
        print(f"\n[Basehugger] - Loading model from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state only if specifically requested
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            print("[Basehugger] - Loading optimizer state from checkpoint")
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        else:
            print("[Basehugger] - Reinitializing optimizer state for fine-tuning")
        
        # For fine-tuning, we typically don't want to continue the training history
        initial_history = None if not load_optimizer else checkpoint.get('history', None)
        
        print("[Basehugger] - Checkpoint loaded successfully")
        if initial_history and load_optimizer:
            print(f"[Basehugger] - Resuming from epoch {len(initial_history['train_loss']) + 1}")
        else:
            print("[Basehugger] - Reinitializing training history for fine-tuning")
        
        return True, initial_history
        
    except Exception as e:
        print(f"[Basehugger] - Error loading checkpoint: {str(e)}")
        return False, None
    
def evaluate_external_dataset(model, chunk_file, device, output_dir, classes, use_five_class, batch_size, confidence_threshold=0):
    # Create dataset and loader for this file
    dataset_name = os.path.splitext(os.path.basename(chunk_file))[0]
    # Create per-dataset subdirectory
    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    _aug = resolve_ctc_dorado_augmentation_kwargs(globals())
    external_val_dataset = ModelDataset(
        chunk_file,
        use_five_class,
        mask_focus_base=model_mask_focus_base,
        **_aug,
    )
    external_val_loader = DataLoader(
        external_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ctc_collate_fn,   # important for CTC batches
    )

    print("-" * 50)
    print(f"\nExternal Validation Results for {dataset_name}:")

    # 1) Run inference first
    inference_res = predict_dataset_filtered_ctc(
        model,
        external_val_loader,
        device,
        confidence_threshold=confidence_threshold,
        decode_mode=str(globals().get("model_ctc_decode_mode", "greedy")).lower(),
        beam_width=int(globals().get("model_ctc_beam_width", 4)),
    )
    evaluation_results = generate_evaluation_report(
        inference_res=inference_res,
        classes=classes,
        output_dir=dataset_output_dir,
        dataset_name=dataset_name,
    )

    save_predictions_to_tsv_ctc(
        inference_res,
        os.path.join(dataset_output_dir, f"per-read_modifications_{dataset_name}.tsv"),
        "unfiltered",
    )
    save_predictions_to_tsv_ctc(
        inference_res,
        os.path.join(dataset_output_dir, f"per-read_modifications_{dataset_name}_filtered.tsv"),
        "filtered",
    )

    return True

if __name__ == "__main__":
    experiment_tracker = None
    try: 
        # Argument parsing with parameter overrides and common inference options
        parser = argparse.ArgumentParser(description='Basehugger training script')
        
        # Parameter override arguments
        parser.add_argument('--params-override', type=str,
                           help='JSON file containing parameter overrides')
        parser.add_argument('--params', type=str,
                           help='JSON-formatted parameter dictionary to override any parameter')
        
        # Common inference-specific arguments (optional)
        parser.add_argument('--output-dir', type=str,
                           help='Override output_working_directory')
        parser.add_argument('--run-id', type=str,
                           help='Run ID to use (generates new one if not provided)')
        
        args = parser.parse_args()

        # Apply parameter overrides if provided
        if args.params_override or args.params:
            apply_dynamic_overrides(args)
            print(f"[Basehugger] - Parameter overrides applied")

        # --output-dir takes precedence over output_working_directory (also over --params/--params-override)
        if args.output_dir:
            globals()['output_working_directory'] = args.output_dir

        # Set random seed for reproducibility
        torch.manual_seed(torch_seed)
        # Same as xu_train.py: disable strict determinism, re-enable cuDNN benchmark
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

        # Resolve training chunks to flat list of .npz file paths
        chunk_files = get_chunk_files(training_chunks)
        print(f"[Seabream] - Found {len(chunk_files)} chunk files for training")

        # Get or generate run_id
        run_id = get_or_generate_run_id(args.run_id)

        #Set output directory
        output_dir = os.path.join(output_working_directory, run_id)
        os.makedirs(output_dir, exist_ok=True)

        # Save xu-style config.json + hyperparams script copy
        save_configuration_snapshot(output_dir, sys.modules['sb_hyperparams'], hyperparams_path='sb_hyperparams.py')

        # Initialize the TSV Parity Log
        if training_batch_log:
            open_batch_log(output_dir)

        # Load model class dynamically
        model_file = resolve_model_file(model_file)
        ModelClass, ModelDataset, ctc_collate_fn = load_model(model_file)
        print(f"\n[Basehugger] - loading pytorch model from {model_file}...")

        # Explicitly expose the module for fetching curriculum metadata later
        model_module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("loaded_model_module", model_file))
        importlib.util.spec_from_file_location("loaded_model_module", model_file).loader.exec_module(model_module)
        #Binary of base-specific classification  
        if classification_type == 'base':
            use_five_class = True
            model_num_classes = 5
            model_class_weights = model_class_weights_base
        else: 
            use_five_class = False
            model_num_classes = 2
            model_class_weights = model_class_weights_binary

        _dorado_aug = resolve_ctc_dorado_augmentation_kwargs(globals())

        # Shared scales so DataLoader worker processes see curriculum updates each epoch
        focus_aug_scale_shared = mp.Value("d", 1.0)
        nonfocus_aug_scale_shared = mp.Value("d", 1.0)

        print(f"[Seabream] - Memory efficient training: {memory_efficient_training}")
        print(f"[Seabream] - Concurrent chunk loading: {concurrent_chunk_loading}")

        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        model_config = {
            'num_classes': model_num_classes,
            'conv_channels': model_conv_channels,

            # Core temporal stack (currently missing wiring)
            'lstm_dim': model_lstm_size,
            'lstm_num_layers': model_lstm_layers,
            'lstm_bidirectional': model_lstm_bidirectional,

            'sequence_mask': augmention_mask_sequence_features,
            'dropout': model_dropout,
            'debug_verbose': False,

            'sig_kernel_size': model_sig_kernel_size,
            'sig_res_blocks': model_sig_res_blocks,

            'dorado_embed_dim': model_dorado_embed_dim,
            'dorado_hidden': model_dorado_hidden,
            'dorado_vocab_size': model_dorado_vocab_size,
            'dorado_attn_heads': model_dorado_attn_heads,

            'zero_seq_input_branch': model_ctc_zero_seq_input_branch,
            'ctc_vocab_size': model_ctc_vocab_size,
        }
        # Initialize model with pinned seed (same scheme as xu_train.py)
        # model_init_seed = torch_seed
        # torch.manual_seed(model_init_seed)
        # print(f"[Basehugger] - Using model init seed {model_init_seed} for reproducible weight initialization.")
        model = ModelClass(model_config).to(device)

        # Count paramters: 
        count_parameters(model)

        # CTC does not use class weights from scalar labels
        if auto_compute_weights:
            print("[Basehugger] - auto_compute_weights ignored for CTC training")

        criterion = nn.CTCLoss(blank=0, zero_infinity=True)
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=learning_weight_decay)
        # Print adaptive loss status
        if learning_adaptive_loss:
            print(f"\n[Basehugger] - Adaptive loss weighting ENABLED")
            print(f"Will automatically adjust class weights based on performance gaps")
            print(f"Starting after epoch 1 (needs previous epoch metrics)")
        else:
            print(f"\n[Basehugger] - Using standard loss weighting")

        #Converts checkpoint directory to absolute path for load_checkpoint function, if required - otherwise returns None 
        checkpoint_path = resolve_checkpoint_path(model_checkpoint, output_working_directory, inference_checkpoint)

        # Load checkpoint without optimizer state for fine-tuning
        checkpoint_loaded, initial_history = load_checkpoint(
            model=model,
            optimizer=optimizer,
            checkpoint_path=checkpoint_path,
            device=device,
            load_optimizer=(not model_checkpoint_finetune)  # Invert flag - loading optimier uses prior optimizer rather than reinitialize one
        )

        # Freeze layers after loading checkpoint
        if model_freeze_layers and checkpoint_loaded and model_checkpoint_finetune:
            freeze_layers(model, model_freeze_layers, model_freeze_layers_verbose)

        # Warmup + cosine scheduler (CTC)
        warmup_epochs = int(globals().get("learning_warmup_epochs", 2))

        if learning_rate_scheduler_enabled:
            t_max = max(1, int(num_epochs) - warmup_epochs)
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=t_max,
                eta_min=learning_rate_eta_min,
            )
        else:
            scheduler = None

        # Save metadata
        save_metadata(output_dir, model, checkpoint_path)

        # CTC run: class labels from classification path are not used
        classes = None

        ####### Generate a pre-training report (optional)
        if gen_pretraining_report:
            print("\nSkipping classification-style pretraining report for CTC model.")

        ####### Train model
        # Setup training log files
        train_log_path, val_log_path = setup_training_logs(output_dir, model_num_classes)
        
        # Set up CTC losses + decode mode
        focus_loss_lambda = float(globals().get("model_ctc_focus_loss_lambda", 0.0))
        decode_mode = str(globals().get("model_ctc_decode_mode", "greedy")).lower()
        beam_width = int(globals().get("model_ctc_beam_width", 8))
        decode_train_every = int(globals().get("model_ctc_decode_train_every", 8))


        if decode_mode not in ("greedy", "beam"):
            print(f"[Basehugger] - WARNING: unknown model_ctc_decode_mode='{decode_mode}', defaulting to greedy")
            decode_mode = "greedy"

        print(f"[Basehugger] - ctc_focus_loss_lambda={focus_loss_lambda}")
        print(f"[Basehugger] - ctc_decode_mode={decode_mode} beam_width={beam_width}")

        _curriculum_fn = getattr(
            model_module, "compute_augmentation_curriculum_scale", None
        ) or getattr(model_module, "compute_focus_curriculum_scale", None)
        if _curriculum_fn is None:
            def _curriculum_fn(epoch_idx, delay_ep, ramp_ep):
                return 1.0

        _fc_delay = int(globals().get("model_ctc_focus_curriculum_delay_epochs", 0))
        _fc_ramp = int(globals().get("model_ctc_focus_curriculum_ramp_epochs", 0))
        _nfc_delay = int(globals().get("model_ctc_nonfocus_curriculum_delay_epochs", 0))
        _nfc_ramp = int(globals().get("model_ctc_nonfocus_curriculum_ramp_epochs", 0))

        # Train model using chunk-streamed data and internal validation
        history = train_model(
            model,
            chunk_files,
            ModelDataset,
            ctc_collate_fn,
            criterion,
            optimizer,
            num_epochs,
            device,
            use_five_class=use_five_class,
            dorado_aug_kwargs=_dorado_aug,
            focus_aug_scale_shared=focus_aug_scale_shared,
            nonfocus_aug_scale_shared=nonfocus_aug_scale_shared,
            focus_loss_lambda=focus_loss_lambda,
            decode_mode=decode_mode,
            beam_width=beam_width,
            decode_train_every=decode_train_every,
            scheduler=scheduler,
            warmup_epochs=warmup_epochs,
            initial_history=initial_history,
            train_log_path=train_log_path,
            val_log_path=val_log_path,
            augmentation_curriculum_scale_fn=_curriculum_fn,
            focus_curriculum_delay_epochs=_fc_delay,
            focus_curriculum_ramp_epochs=_fc_ramp,
            nonfocus_curriculum_delay_epochs=_nfc_delay,
            nonfocus_curriculum_ramp_epochs=_nfc_ramp,
        )

        # Plot training history
        plot_training_history(history, output_dir)


        ####### Generate Final Internal Validation Report
        print("Skipping classification-style internal validation report for CTC model.")

        ####### Generate Final Internal Validation Report
        print("[Seabream] - Generating external validation reports.")
        if external_validation_chunks:
            for chunk_file in external_validation_chunks:
                ctc_classes = ["A", "C", "G", "T", "X", "DEL"]

                evaluate_external_dataset(
                    model=model,
                    chunk_file=chunk_file,
                    device=device,
                    output_dir=output_dir,
                    classes=ctc_classes,   # <- pass here
                    use_five_class=use_five_class,
                    batch_size=batch_size,
                    confidence_threshold=learning_filter_confidence_threshold,
                )

        # Save last checkpoint of model
        if model_save_final_checkpoint == True: 
            checkpoint_data = {
                'epoch': num_epochs,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
                'model_file': model_file,
                'model_config': model_config, 
                
            }
            
            # Add per-class metrics if they exist (with safety check)
            if 'last_val_per_class_metrics' in globals() and last_val_per_class_metrics is not None:
                checkpoint_data['val_per_class_metrics'] = last_val_per_class_metrics
            else:
                print("Warning: val_per_class_metrics not available for final checkpoint")
                
            if 'last_train_per_class_metrics' in globals() and last_train_per_class_metrics is not None:
                checkpoint_data['train_per_class_metrics'] = last_train_per_class_metrics
            else:
                print("Warning: train_per_class_metrics not available for final checkpoint")
            
            torch.save(checkpoint_data, os.path.join(output_dir, 'model_checkpoint.pth'))
            print("Confusion matrix and training history plots have been saved.")
            print("\nTraining completed. Model saved as 'model_checkpoint.pth'")

            
    finally:
        # ── End-of-training dataset summary ──────────────────────────────────
        if 'split_summary' in locals():
            print("\n[Seabream] ── Training Complete ───────────────────────────────────")
            print(f"  Epochs run : {len(history['train_acc'])}")
            print(f"  Best val acc : {max(history['val_acc']):.2f}%")
            print(f"  Train reads  : {split_summary['total_train']:,}  "
                  f"(label-0: {split_summary['train_label0']:,}  label-1: {split_summary['train_label1']:,})")
            print(f"  Val reads    : {split_summary['total_val']:,}  "
                  f"(label-0: {split_summary['val_label0']:,}  label-1: {split_summary['val_label1']:,})")
            print("[Seabream] ──────────────────────────────────────────────────\n")
        pass
        # Clean up memory-efficient temp directory
        try:
            if memory_efficient_training and os.path.exists(memory_efficient_temp_dir):
                shutil.rmtree(memory_efficient_temp_dir, ignore_errors=True)
                print(f"[Seabream] - Cleaned up temp dir: {memory_efficient_temp_dir}")
        except Exception:
            pass
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
