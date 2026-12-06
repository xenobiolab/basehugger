"""
xu_train.py
Description: 
Standard basehugger training script using the Train-then-Validate training loop.

This script supports:
- Automatic class weight computation for imbalanced datasets
- Gradient clipping and rolling median absolute deviation (MAD) stabilization
- Internal and external validation support with detailed metrics and plots
- Cosine annealing learning rate scheduler (Remora-style)
- Saving of training metadata and model checkpoints
- Optional layer freezing for fine-tuning from pretrained checkpoints
- Per-class accuracy and F1 tracking every epoch

Key Features:
- Memory-efficient disk-streaming for massive chunk files (`memory_efficient_training`)
- Stable per-chunk train/val splits (no data leakage across epochs)
- Modular dataset loading via `ModelDataset`
- Config snapshotting (`config.json`) saved at run start
- Masking and augmentation support (noise injection, sequence masking)
- Per-read prediction output for downstream analysis
- Configurable from `xu_hyperparams.py` (with dynamic CLI overrides)

T-then-V Epoch Structure:
  Unlike xu_train.py which interleaves training and validation per shard:
    [shard A: train → val] → [shard B: train → val] → ...
  This script separates all training from all validation within each epoch:
    Training pass:   [shard A: load → train → unload] → [shard B: load → train → unload] → ...
    Validation pass: [shard A: load → val   → unload] → [shard B: load → val   → unload] → ...
  Per-shard train/val read assignments are still pre-computed once and held stable
  across epochs (via chunk_splits), so reloading a shard for validation yields the
  exact same val-assigned reads with no data leakage.

Intended Use:
- Training basecall modification detection models (2-class or 5-class) for XNA/DNA data
- Integration into XU sequencing pipelines for aptamer discovery or general XNA basecalling

Written by: J Sumabat, J Marchand
Updated: 12/6/2026
"""

import numpy as np
import torch
from itertools import islice
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torch.optim import Adam, AdamW
import os
import glob
import random
import tempfile
import zipfile
import shutil
import gc
from torch.nn import CrossEntropyLoss
from sklearn.metrics import classification_report, confusion_matrix

import sys
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

# Import layer freezing utilities
try:
    from lib.xu_helper_scripts.xu_layer_freezing import freeze_layers
except ImportError:
    # Fallback to simple freezing if module not available
    def freeze_layers(model, freeze_strategy, freeze_layers_verbose=False):
        """Simple fallback freezing function"""
        if isinstance(freeze_strategy, int):
            print(f"\n[Basehugger] - Freezing first {freeze_strategy} layers (legacy mode)")
            for i, (name, param) in enumerate(model.named_parameters()):
                if i < freeze_strategy:
                    param.requires_grad = False
                    if freeze_layers_verbose: 
                        print(f"Frozen layer {i}: {name}")
                else:
                    param.requires_grad = True
                    if freeze_layers_verbose: 
                        print(f"Trainable layer {i}: {name}")
            return {'frozen': freeze_strategy, 'trainable': sum(1 for _ in model.named_parameters()) - freeze_strategy}
        else:
            print(f"\n[Basehugger] - Advanced freezing not available. Using legacy mode with freeze_strategy=10")
            return freeze_layers(model, 10, freeze_layers_verbose)

# Non-interactive backend: avoids TkAgg/tkinter crashes with DataLoader workers.
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import matplotlib.pyplot as plt
from xu_hyperparams import *
import importlib.util
import pandas as pd
import sys
import argparse
import warnings
from sklearn.exceptions import UndefinedMetricWarning
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from xu_infer import save_predictions_to_tsv, predict_dataset_filtered, load_model, plot_confusion_matrix
from lib.xu_helper_scripts.xu_dynamic_parameter_utils import create_dynamic_parser, apply_dynamic_overrides, show_available_params
from lib.xu_helper_scripts.xu_run_id_utils import get_or_generate_run_id, construct_output_path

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

# ── Memory Management Helper Functions ───────────────────────────────────────
from lib.memory_management import (
    get_chunk_files,
    scan_labels_distribution,
    group_chunks_balanced,
    compute_chunk_splits,
    summarize_chunk_splits,
    prep_chunk_group
)
import xu_hyperparams


# Original Warning Filter
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

def compute_class_weights(dataset):
    """Efficiently compute class weights using batch processing"""
    # Use DataLoader to process dataset in batches
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4)
    class_counts = torch.zeros(model_num_classes, dtype=torch.long)
    
    print("Computing class weights...")
    with tqdm(total=len(loader)) as pbar:
        for batch in loader:
            labels = batch['label']
            # Update counts
            counts = torch.bincount(labels, minlength=model_num_classes)
            class_counts += counts
            pbar.update(1)
    
    total_samples = class_counts.sum()
    weights = total_samples / (len(class_counts) * class_counts.float())
    
    # Print class distribution
    print("\nClass distribution:")
    for i, count in enumerate(class_counts):
        print(f"Class {i}: {count} samples ({count/total_samples*100:.2f}%)")
    
    print("\nComputed weights:")
    for i, weight in enumerate(weights):
        print(f"Class {i}: {weight:.4f}")
    
    return weights.tolist()





# To see exactly what parameters we have:
def count_parameters(model, debug_mode = False):
    """Count and print the number of trainable parameters in the model."""
    for name, param in model.named_parameters():  # Use named_parameters() instead
        if param.requires_grad and debug_mode==True:
            print(f"{name}: {param.shape}, params: {param.numel()}")
    
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Basehugger] - Total trainable parameters: {total}")

# Training loop 
def train_model(model, chunk_files, ModelDataset, criterion, optimizer, num_epochs, device, use_five_class, classes, high_conf_filter=True, initial_history=None, train_log_path=None, val_log_path=None):
    # Initialize Rolling mads calculation and grad clipping
    nparams = len([p for p in model.parameters() if p.requires_grad])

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
    
    #Initialize
    best_val_acc = 0

    #Early stopping
    breached = False
    early_stop_epochs = 0

    # Optimization over parity: re-enable cuDNN benchmarking
    torch.backends.cudnn.benchmark = True

    # Pre-compute stable train/val splits ONCE before training begins.
    # This prevents data leakage where a read could be in 'val' one epoch
    # and 'train' the next if splits were re-randomized per epoch.
    chunk_splits = compute_chunk_splits(chunk_files, hp=xu_hyperparams)

    # Print dataset summary (always shown, subsampling on or off)
    split_summary = summarize_chunk_splits(chunk_splits, pipeline_tag="Basehugger")

    # Single persistent DataLoader generator — state advances naturally across
    # epochs, matching the standard script's persistent DataLoader behavior.
    dataloader_g = torch.Generator()
    dataloader_g.manual_seed(torch_seed)

    if training_batch_log:
        batch_fp = open(os.path.join(output_dir, 'batch.log'), 'w', buffering=1)
        batch_fp.write("Iteration\tShard\tLoss\n")

    # Track last per-class metrics for saving with final checkpoint
    last_val_per_class_metrics = None
    last_train_per_class_metrics = None


    # Pin the global RNG to a dedicated training seed immediately before the epoch loop.
    # This makes the global torch RNG state (used for dropout) independent of any
    # RNG-consuming ops that ran before (e.g. compute_chunk_splits).
    training_rng_seed = torch_seed
    torch.manual_seed(training_rng_seed)
    print(f"[Basehugger] - Using training loop seed {training_rng_seed} for reproducible dropout.")
    log_rng_state("before_epoch_loop")

    # Dedicated seed for chunk grouping — isolated from global RNG.
    group_seed = torch_seed
    # T-then-V does not use a cached single-shard loader because every shard is
    # fully unloaded between the training and validation passes.

    for epoch in range(num_epochs):
        if len(chunk_files) == 1:
            grouped_chunks = [chunk_files]
        else:
            grouped_chunks = group_chunks_balanced(chunk_files, concurrent_chunk_loading, epoch_num=epoch, base_seed=group_seed)

        n_shards = len(grouped_chunks)

        epoch_train_loss = 0.0
        epoch_train_correct = 0
        epoch_train_total = 0

        epoch_val_loss = 0.0
        epoch_val_correct = 0
        epoch_val_total = 0

        all_val_outputs = []
        all_val_labels = []

        train_conf_mat = np.zeros((model.num_classes, model.num_classes), dtype=int)

        print(f"\nEpoch {epoch+1}/{num_epochs} — {n_shards} shard(s) of {concurrent_chunk_loading} chunk(s) each.")

        # Independently shuffle shard visit order for each pass using isolated generators.
        # Using different seeds for train vs val ensures the two passes visit shards in
        # different orders. Both orders are reproducible given the same torch_seed.
        _trn_gen = torch.Generator()
        _trn_gen.manual_seed(group_seed + epoch * 2)
        train_shard_order = torch.randperm(n_shards, generator=_trn_gen).tolist()

        _val_gen = torch.Generator()
        _val_gen.manual_seed(group_seed + epoch * 2 + 1)
        val_shard_order = torch.randperm(n_shards, generator=_val_gen).tolist()

        print(f"  Train shard order: {[i+1 for i in train_shard_order]}")
        print(f"  Val   shard order: {[i+1 for i in val_shard_order]}")

        print(f"\n[Epoch {epoch+1}] Training pass ({n_shards} shard(s))")
        for pass_idx, group_idx in enumerate(train_shard_order):
            chunk_group = grouped_chunks[group_idx]
            print(f"\n--- Shard {group_idx+1}/{n_shards} [Train] (pass {pass_idx+1}/{n_shards}) ---")
            train_loader, val_loader, temp_folder, group_data_dicts = prep_chunk_group(
                chunk_group, ModelDataset, use_five_class, chunk_splits,
                dataloader_g=dataloader_g,  # persistent generator, state advances each shard load
                hp=xu_hyperparams,
            )

            batches_per_epoch = len(train_loader)

            model.train()
            train_pbar = tqdm(
                islice(train_loader, batches_per_epoch),
                desc=f'Epoch {epoch+1} Shard {group_idx+1} [Train]',
                total=batches_per_epoch
            )

            for batch_idx, batch in enumerate(train_pbar):
                if batch_idx == 0:
                    # Forcefully sync global torch RNG state at the start of the FIRST BATCH
                    # of every shard. This bypasses any desync caused by DataLoader worker
                    # spawning mechanics.
                    torch.manual_seed(torch_seed + epoch + group_idx)

                labels = batch['label']
                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                         for k, v in batch.items()}

                if batch_idx % 100 == 0:
                    torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)

                outputs = model(batch)

                with torch.no_grad():
                    preds = outputs.argmax(dim=1).cpu().numpy()
                    labels_np = labels.numpy()
                    for i in range(len(preds)):
                        train_conf_mat[labels_np[i], preds[i]] += 1

                loss = criterion(outputs, labels.to(device))

                loss.backward()

                # ── Batch log: state after backward, before optimizer step ──
                if training_batch_log:
                    log_batch_metrics(epoch, batch_idx, model, labels, batch, loss.item(), grad_computed=True, shard=group_idx+1)

                if model_enable_grad_clipping is not False:
                    grad_maxs = apply_clipping(model, grad_max_threshs)
                    if model_enable_rolling_mads is not None:
                        grad_max_threshs = rolling_mads.update(grad_maxs)

                optimizer.step()

                batch_fp.write(f"{(epoch * 1000) + batch_idx}\t{group_idx+1}\t{loss.detach().cpu():.6f}\n")

                with torch.no_grad():
                    _, predicted = torch.max(outputs.data, 1)
                    epoch_train_total += labels.size(0)
                    epoch_train_correct += (predicted.cpu() == labels).sum().item()
                    epoch_train_loss += loss.item() * labels.size(0)

                train_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * epoch_train_correct / epoch_train_total:.2f}%'
                })

            # Fully unload shard — train_loader, val_loader, and data dicts.
            # val_loader is discarded here; it will be rebuilt from disk (using the
            # same stable chunk_splits indices) during the validation pass below.
            del train_loader
            del val_loader
            # Deleting the list itself drops the refcount of every contained dict to
            # zero, which closes all mmap file descriptors before the next shard load.
            del group_data_dicts
            gc.collect()
            torch.cuda.empty_cache()

        # ── Validation pass: iterate all shards, no weight updates ─────────────
        # chunk_splits is stable, so reloading each shard gives the same pre-assigned
        # val indices — no data leakage between train and val sets.
        print(f"\n[Epoch {epoch+1}] Validation pass ({n_shards} shard(s))")
        model.eval()
        for pass_idx, group_idx in enumerate(val_shard_order):
            chunk_group = grouped_chunks[group_idx]
            print(f"\n--- Shard {group_idx+1}/{n_shards} [Val] (pass {pass_idx+1}/{n_shards}) ---")
            train_loader, val_loader, temp_folder, group_data_dicts = prep_chunk_group(
                chunk_group, ModelDataset, use_five_class, chunk_splits,
                dataloader_g=dataloader_g,
                hp=xu_hyperparams,
            )

            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} Shard {group_idx+1} [Val]', leave=False)
            with torch.no_grad():
                for batch in val_pbar:
                    batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                             for k, v in batch.items()}
                    labels_gpu = batch['label']  # Already moved to device
                    labels = labels_gpu.cpu()
                    outputs = model(batch)

                    all_val_outputs.append(outputs.cpu())
                    all_val_labels.append(labels)

                    batch_loss = criterion(outputs, labels_gpu)

                    epoch_val_loss += batch_loss.item() * labels_gpu.size(0)
                    _, predicted = outputs.max(1)
                    epoch_val_total += labels_gpu.size(0)
                    epoch_val_correct += predicted.eq(labels_gpu).sum().item()

                    if epoch_val_total > 0:
                        val_pbar.set_postfix({'loss': f'{epoch_val_loss/epoch_val_total:.4f}'})

            # Fully unload shard after validation.
            del train_loader
            del val_loader
            del group_data_dicts
            gc.collect()
            torch.cuda.empty_cache()

        # --- End of Epoch Logic ---
        train_loss = epoch_train_loss / epoch_train_total if epoch_train_total > 0 else 0
        train_acc = 100. * epoch_train_correct / epoch_train_total if epoch_train_total > 0 else 0
        
        val_loss = epoch_val_loss / epoch_val_total if epoch_val_total > 0 else 0
        val_acc = 100. * epoch_val_correct / epoch_val_total if epoch_val_total > 0 else 0

        # Computer filtered metrics across all val chunks
        all_outputs_tensor = torch.cat(all_val_outputs)
        all_labels_tensor = torch.cat(all_val_labels)
        filt_acc, filt_conf_mat, filt_thr = compute_filtered_metrics(all_outputs_tensor, all_labels_tensor, filt_frac=model_filt_frac)

        train_per_class_metrics = calculate_per_class_metrics(train_conf_mat, classes)
        
        val_preds = all_outputs_tensor.argmax(dim=1).numpy()
        val_labels_np = all_labels_tensor.numpy()
        val_conf_mat_epoch = confusion_matrix(val_labels_np, val_preds, labels=range(model.num_classes))
        val_per_class_metrics = calculate_per_class_metrics(val_conf_mat_epoch, classes)

        last_train_per_class_metrics = train_per_class_metrics
        last_val_per_class_metrics = val_per_class_metrics

        if scheduler:
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['filt_acc'].append(filt_acc * 100)
        history['filt_thresh'].append(filt_thr)
        
        # Store latest confusion matrices so they can be plotted at the end
        history['val_conf_mat'] = val_conf_mat_epoch
        history['train_conf_mat'] = train_conf_mat
        
        if train_log_path and val_log_path:
            log_training_metrics(val_log_path, 'val', epoch, epoch, val_acc / 100.0, val_conf_mat_epoch, val_loss, epoch_val_total)
            log_training_metrics(train_log_path, 'trn', epoch, epoch, train_acc / 100.0, train_conf_mat, train_loss, epoch_train_total)
        
        if breached:
            if val_acc/100 <= learning_regression_threshold :
                print(f'Warning: Training becoming unstable. Validation accuracy dropped below {learning_regression_threshold *100}%')
        else:
            if val_acc/100 >= learning_breach_threshold :
                breached = True
                print(f'Breached {learning_breach_threshold *100}% accuracy threshold!')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stop_epochs = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'model_file': model_file,
                'model_config': model_config, 
                'history': history,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'val_per_class_metrics': val_per_class_metrics,
                'train_per_class_metrics': train_per_class_metrics,
            }, os.path.join(output_dir, 'best_model_checkpoint.pth'))
        else:
            early_stop_epochs += 1
            if early_stop_epochs >= learning_patience:
                print(f'No improvement for {learning_patience} epochs. Stopping early.')
                break

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'model_file': model_file,
            'model_config': model_config, 
            'history': history,
            'val_acc': val_acc,
            'best_val_acc': best_val_acc,
            'val_per_class_metrics': val_per_class_metrics,
            'train_per_class_metrics': train_per_class_metrics,
        }, os.path.join(output_dir, 'current_model_checkpoint.pth'))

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
                    'val_acc': val_acc,
                    'best_val_acc': best_val_acc,
                    'val_per_class_metrics': val_per_class_metrics,
                    'train_per_class_metrics': train_per_class_metrics,
                }, epoch_ckpt_path)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Filtered Val Acc: {filt_acc*100:.2f}% (threshold: {filt_thr:.3f})")
        print(f"Learning Rate: {current_lr:.2e}")
        
        print("\nPer-Class Metrics:")
        print("Class\t\tTrain Acc\tVal Acc\t\tTrain F1\tVal F1")
        print("-" * 60)
        for i, class_name in enumerate(classes):
            train_acc_class = train_per_class_metrics[i]['accuracy'] * 100
            val_acc_class = val_per_class_metrics[i]['accuracy'] * 100
            train_f1 = train_per_class_metrics[i]['f1_score']
            val_f1 = val_per_class_metrics[i]['f1_score']
            print(f"{class_name:<12}\t{train_acc_class:>7.2f}%\t{val_acc_class:>7.2f}%\t{train_f1:>8.3f}\t{val_f1:>8.3f}")
        
        print("-" * 50)

    # ── End-of-training dataset summary ──────────────────────────────────────
    print("\n[Basehugger] ── Training Complete ───────────────────────────────────")
    print(f"  Epochs run : {len(history['train_acc'])}")
    print(f"  Best val acc : {max(history['val_acc']):.2f}%")
    print(f"  Train reads  : {split_summary['total_train']:,}  "
          f"(label-0: {split_summary['train_label0']:,}  label-1: {split_summary['train_label1']:,})")
    print(f"  Val reads    : {split_summary['total_val']:,}  "
          f"(label-0: {split_summary['val_label0']:,}  label-1: {split_summary['val_label1']:,})")
    print("[Basehugger] ─────────────────────────────────────────────────────\n")

    return history
def apply_clipping(model, grad_max_threshs):
    """Apply gradient clipping to model parameters."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad_maxs = [
        float(torch.max(torch.abs(param_group.grad.detach())))
        for param_group in parameters
    ]
    if model_enable_grad_clipping == True:
        for grp_gm, grp_gmt, grp_params in zip(
            grad_maxs, grad_max_threshs, parameters
        ):
            if grp_gm > grp_gmt:
                # clip norm by value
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

def log_training_metrics(log_path, val_type, epoch, iteration, accuracy, confusion_matrix, loss, num_calls):
    """Log a single training/validation metric row to the specified log file."""
    # Convert confusion matrix to string format
    cm_str = str(confusion_matrix.tolist())
    
    with open(log_path, 'a') as f:
        f.write(f"{val_type}\t{epoch}\t{iteration}\t{accuracy:.6f}\t{loss:.6f}\t{num_calls}\t{cm_str}\n")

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
    metadata = {
        'Model Architecture': model_params,

        'Training Parameters': {
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'num_epochs': num_epochs,
            'training_chunks': training_chunks,
            'validation_split_ratio': validation_split_ratio,
            'torch_seed': torch_seed,
            'learning_patience': learning_patience,
            'learning_breach_threshold': learning_breach_threshold,
            'learning_regression_threshold': learning_regression_threshold,
            'learning_weight_decay': learning_weight_decay,
            'learning_rate_scheduler_enabled': learning_rate_scheduler_enabled,
            'learning_weight_low_confidence': learning_weight_low_confidence,
            'learning_weight_misclassification': learning_weight_misclassification,
            'learning_rate_eta_min': learning_rate_eta_min,
            'learning_high_confidence_filter': learning_high_confidence_filter,
            'learning_filter_confidence_threshold': learning_filter_confidence_threshold,
            'learning_filter_max_confidence_threshold': learning_filter_max_confidence_threshold,
            # Optional/advanced parameters (not present in every configuration)
            'learning_filter_max_fraction_skip': globals().get('learning_filter_max_fraction_skip', None),
        },
        'Model Parameters (from xu_hyperparams.py)': {
            'model_file': model_file,
            'model_checkpoint': model_checkpoint, 
            'model_checkpoint_path': checkpoint_path, 
            'model_checkpoint_finetune': model_checkpoint_finetune,
            'model_freeze_layers': model_freeze_layers,
            'model_freeze_layers_verbose': model_freeze_layers_verbose,
            'num_classes': model_num_classes,
            'conv_channels': model_conv_channels,
            'fc_hidden_size': model_fc_hidden_size,
            'dropout': model_dropout,
            'lstm_num_layers': model_lstm_layers,
            'lstm_bidirectional': model_lstm_bidirectional,
            'lstm_size': model_lstm_size,
            'lstm_attention_channel': model_lstm_attention_channel,
            'lstm_attention_kernel_size': model_lstm_attention_kernel_size,
            'lstm_size': model_lstm_attention_layers,
            'lstm_attention_layers':  model_transformer_layers,
            'transformer_size': model_transformer_size,
            'transformer_num_heads': model_transformer_num_heads,
            'recycle_num': model_recycle_num,
            'class_weights': model_class_weights,
            'mask_focus_base': model_mask_focus_base,
            'enable_grad_clipping': model_enable_grad_clipping,
            'enable_rolling_mads': model_enable_rolling_mads,
            'filt_frac': model_filt_frac
        },
        'Data Augmentation Parameters': {
            'noise_level': augmentation_noise_level,
            'mask_focus_base': model_mask_focus_base,
            'mask_sequence_features': augmention_mask_sequence_features,
            'auto_compute_weights': auto_compute_weights
        },
        'Output Parameters': {
            'run_id': run_id,
            'output_working_directory': output_working_directory,
            'inference_high_conf_filter_threshold': inference_high_conf_filter_threshold,
            'model_save_final_checkpoint': model_save_final_checkpoint,
            'gen_pretraining_report': gen_pretraining_report,
            'external_validation_chunks': external_validation_chunks,
            # Optional checkpointing controls
            'model_checkpoint_save_interval': globals().get('model_checkpoint_save_interval', None),
        },
        'System Parameters': {
            'device': str(device),
            'output_directory': output_dir,
            'num_workers': device_num_workers,
            'prefetch_factor': device_prefetch_factor
        },
        'Classification Parameters': {
            'classification_type': classification_type,
            'model_class_weights_binary': model_class_weights_binary,
            'model_class_weights_base': model_class_weights_base
        }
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
    

# Move external validation into its own function
def evaluate_external_dataset(model, chunk_file, ModelDataset, device, output_dir, classes, use_five_class, batch_size, confidence_threshold = 0):
    # Create dataset and loader for this file

    '''
    will overwrite external validation set name if chunk files have same name (e.g., two external validation chunk files called 'mod_chunks.npz'
    '''
    dataset_name = os.path.splitext(os.path.basename(chunk_file))[0]  # Get filename without extension
    external_val_dataset = ModelDataset(chunk_file, use_five_class, mask_focus_base = model_mask_focus_base) #bug fix, model did not have masking applied to external validation sets
    external_val_loader = DataLoader(external_val_dataset, batch_size=batch_size)

    print("-" * 50)
    print(f"\nExternal Validation Results for {dataset_name}:")
    inference_res = predict_dataset_filtered(
        model, 
        external_val_loader, 
        device, 
        confidence_threshold=confidence_threshold  
    )

    evaluation_results = generate_evaluation_report(
        inference_res=inference_res,
        classes=classes,
        output_dir=output_dir,
        dataset_name=dataset_name
    )

    #output per-read analysis of external validation set
    save_predictions_to_tsv(inference_res, os.path.join(output_dir, f'per-read_modifications_{dataset_name}.tsv'), 'unfiltered')
    save_predictions_to_tsv(inference_res, os.path.join(output_dir,f'per-read_modifications_{dataset_name}_filtered.tsv'), 'filtered')

    return True

# --- Ready to run script ---



if __name__ == "__main__":
    try: 
        parser = argparse.ArgumentParser(description='Basehugger training script (Memory Efficient)')
        parser.add_argument('--params-override', type=str, help='JSON file containing parameter overrides')
        parser.add_argument('--params', type=str, help='JSON-formatted parameter dictionary to override any parameter')
        parser.add_argument('--output-dir', type=str, help='Override output_working_directory')
        parser.add_argument('--run-id', type=str, help='Run ID to use (generates new one if not provided)')
        args = parser.parse_args()

        if args.params_override or args.params:
            apply_dynamic_overrides(args)
            print(f"[Basehugger] - Parameter overrides applied")

        # --output-dir takes precedence over output_working_directory (also over --params/--params-override)
        if args.output_dir:
            globals()['output_working_directory'] = args.output_dir

        if memory_efficient_training and os.path.exists(memory_efficient_temp_dir):
            print(f"\n[Basehugger] Purging stale memory cache directory: {memory_efficient_temp_dir}")
            shutil.rmtree(memory_efficient_temp_dir, ignore_errors=True)
            os.makedirs(memory_efficient_temp_dir, exist_ok=True)

        torch.manual_seed(torch_seed)
        # Optimization over parity: Re-enable benchmark and disable strict determinism
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

        chunk_files = get_chunk_files(training_chunks)
        print(f"[Basehugger] Found {len(chunk_files)} chunk files to process.")

        run_id = get_or_generate_run_id(args.run_id)
        output_dir = os.path.join(output_working_directory, run_id)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save a copy of the hyperparameters used for this run
        save_configuration_snapshot(output_dir, xu_hyperparams)
            
        # Initialize the TSV Parity Log
        if training_batch_log:
            open_batch_log(output_dir)

        ModelClass, ModelDataset = load_model(model_file)
        
        if classification_type == 'base':
            use_five_class = True
            model_num_classes = 5
            model_class_weights = model_class_weights_base
        else: 
            use_five_class = False
            model_num_classes = 2
            model_class_weights = model_class_weights_binary

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_config = {
            'num_classes': model_num_classes,
            'conv_channels': model_conv_channels,
            'fc_hidden': model_fc_hidden_size,
            'transformer_dim': model_transformer_size,
            'transformer_num_layers': model_transformer_layers,
            'num_recycle': model_recycle_num,
            'lstm_dim': model_lstm_size,
            'lstm_num_layers': model_lstm_layers,
            'lstm_bidirectional': model_lstm_bidirectional,
            'lstm_attention_channel ':model_lstm_attention_channel ,
            'lstm_attention_kernel_size': model_lstm_attention_kernel_size,
            'lstm_attention_layers': model_lstm_attention_layers,
            'sequence_mask': augmention_mask_sequence_features,
            'dropout': model_dropout,
            'transformer_num_heads': model_transformer_num_heads, 
            'debug_verbose': False,
        }

        # Initialize model with pinned seed
        model_init_seed = torch_seed
        torch.manual_seed(model_init_seed)
        print(f"[Basehugger] - Using model init seed {model_init_seed} for reproducible weight initialization.")
        model = ModelClass(model_config).to(device)
        count_parameters(model)
        log_model_checksum(model, "after_init")
        log_rng_state("after_model_init")

        # Auto compute weights if enabled based on label distribution
        if auto_compute_weights == True:
            print("[Basehugger] - Auto-computing class weights from TRAIN split only...")
            class_weight_multiplier = model_class_weights  # from params, used as multiplier

            # Compute stable splits first so we can restrict weight computation to train rows only.
            # Weights come from the post-split train subset (70%); using the full file (100%)
            # would let validation chunks influence the weights.
            weight_splits = compute_chunk_splits(chunk_files, hp=xu_hyperparams)

            all_weight_datasets = []
            for f in chunk_files:
                try:
                    wd_full = ModelDataset(f, use_five_class, training=False, mask_focus_base=model_mask_focus_base)
                    if f in weight_splits:
                        train_idx, _ = weight_splits[f]
                        all_weight_datasets.append(Subset(wd_full, train_idx))
                    else:
                        all_weight_datasets.append(wd_full)  # fallback
                except Exception as e:
                    print(f"[Basehugger] Warning: Could not load {f} for weight computation: {e}")
            if all_weight_datasets:
                combined_weight_ds = ConcatDataset(all_weight_datasets)
                computed_class_weights = compute_class_weights(combined_weight_ds)
                model_class_weights = [w * m for w, m in zip(computed_class_weights, class_weight_multiplier)]
                print(f'[Basehugger] - Final weights calculated {model_class_weights}')
            else:
                print("[Basehugger] Warning: No datasets available for weight computation, using hardcoded weights.")

        class_weights = torch.tensor(model_class_weights).to(device)
        criterion = CrossEntropyLoss(weight=class_weights)
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=learning_weight_decay)
        
        checkpoint_path = resolve_checkpoint_path(model_checkpoint, output_working_directory, inference_checkpoint)
        checkpoint_loaded, initial_history = load_checkpoint(
            model=model, optimizer=optimizer, checkpoint_path=checkpoint_path,
            device=device, load_optimizer=(not model_checkpoint_finetune)
        )

        if model_freeze_layers and checkpoint_loaded and model_checkpoint_finetune:
            freeze_layers(model, model_freeze_layers, model_freeze_layers_verbose)

        if learning_rate_scheduler_enabled:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=num_epochs,
                eta_min=learning_rate_eta_min,
            )
        else:
            scheduler = None

        save_metadata(output_dir, model, checkpoint_path)
        classes = ['Not Modified', 'Modified'] if model.num_classes == 2 else [str(i) for i in range(model.num_classes)]

        train_log_path, val_log_path = setup_training_logs(output_dir, model_num_classes)
        
        history = train_model(
            model, chunk_files, ModelDataset, criterion, optimizer, num_epochs, device, 
            use_five_class, classes,
            initial_history=initial_history, train_log_path=train_log_path, val_log_path=val_log_path
        )

        plot_training_history(history, output_dir)

        # ----- ADDITION: Save Final Epoch Confusion Matrices -----
        print("\n[Basehugger] - Saving final epoch confusion matrices...")
        try:      
            def plot_precomputed_confusion_matrix(cm, classes, output_dir_file):
                if len(classes) == 2:
                    idx_to_base = {0: 'N', 1: 'X'}
                else:
                    idx_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
                base_labels = [idx_to_base.get(i, str(i)) for i in range(len(classes))]
                
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=base_labels, yticklabels=base_labels)
                plt.title('Confusion Matrix')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.savefig(output_dir_file)
                plt.close()
                
                # Normalized
                cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
                cm_normalized = np.nan_to_num(cm_normalized)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=base_labels, yticklabels=base_labels)
                plt.title('Normalized Confusion Matrix')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.savefig(output_dir_file.replace('.pdf','_norm.pdf'))
                plt.close()

            if 'val_conf_mat' in history:
                plot_precomputed_confusion_matrix(history['val_conf_mat'], classes, os.path.join(output_dir, 'final_epoch_validation_cm.pdf'))
            if 'train_conf_mat' in history:
                plot_precomputed_confusion_matrix(history['train_conf_mat'], classes, os.path.join(output_dir, 'final_epoch_training_cm.pdf'))
            print("[Basehugger] Confusion matrix and training history plots have been saved.")
        except Exception as e:
            print(f"[Basehugger] - Warning: Unable to generate confusion matrix graphics - {e}")

        # Skip final monolithic validation generation to save time/complexity on massive chunks, or just run on last group
        # (Already documented and saved during loop).
        
        if model_save_final_checkpoint == True: 
            checkpoint_data = {
                'epoch': num_epochs,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
                'model_file': model_file,
                'model_config': model_config, 
            }
            torch.save(checkpoint_data, os.path.join(output_dir, 'model_checkpoint.pth'))
            print("\nTraining completed. Model saved as 'model_checkpoint.pth'")
            
        ####### Generate External Output Report
        # Evaluate external validation chunks 
        # Evaluate external validation chunks 
        if external_validation_chunks:

            print("\n[Basehugger] Running final evaluations on external validation chunks...")
            external_chunks_list = get_chunk_files(external_validation_chunks)
            
            # Evaluate each external validation file
            for chunk_file in external_chunks_list:
                dataset_name = os.path.splitext(os.path.basename(chunk_file))[0]
                dataset_output_dir = os.path.join(output_dir, dataset_name)
                os.makedirs(dataset_output_dir, exist_ok=True)
                
                evaluate_external_dataset(
                    model, 
                    chunk_file, 
                    ModelDataset,
                    device, 
                    dataset_output_dir, 
                    classes, 
                    use_five_class, 
                    batch_size,
                    confidence_threshold = inference_high_conf_filter_threshold
                )
            
    finally:
        if memory_efficient_training and os.path.exists(memory_efficient_temp_dir):
            print(f"\n[Basehugger] Clean up: Purging memory cache directory...")
            shutil.rmtree(memory_efficient_temp_dir, ignore_errors=True)
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
