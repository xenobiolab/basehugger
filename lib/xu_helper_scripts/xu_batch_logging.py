"""
xu_batch_logging.py

Per-batch training diagnostic logging utilities (writes `batch_log.tsv`).

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import torch
import os
from sklearn.metrics import confusion_matrix

_batch_fp = None  # Module-level handle; opened once before training

BATCH_HEADER = "epoch\tbatch\tshard\trng_cksum\tparam_sum\tlabel_sum\tsig_sum\tloss\tgrad_norm\n"

def open_batch_log(output_dir):
    """Open (or overwrite) batch_log.tsv in the run output directory."""
    global _batch_fp
    path = os.path.join(output_dir, "batch_log.tsv")
    _batch_fp = open(path, "w", buffering=1)
    _batch_fp.write(BATCH_HEADER)
    print(f"[Basehugger] Writing per-batch diagnostics to {path}")
    return _batch_fp

def log_rng_state(label):
    """Print a compact fingerprint of the global PyTorch RNG state."""
    state = torch.get_rng_state()
    print(f"[RNG {label}] checksum={torch.sum(state.float()):.6f}")

def _rng_cksum():
    return float(torch.sum(torch.get_rng_state().float()).item())

def _param_sum(model):
    with torch.no_grad():
        return sum(p.float().sum().item() for p in model.parameters())

def log_model_checksum(model, label="model"):
    """Print a checksum over all model parameters for cross-script comparison."""
    print(f"[CKSUM {label}] param_sum={_param_sum(model):.8f}")

def log_batch_metrics(epoch, batch_idx, model, labels, batch, loss, grad_computed=False, shard=None):
    """
    Write one TSV row capturing the state of this training step.
    Columns: epoch, batch, shard, rng_cksum, param_sum, label_sum, sig_sum, loss, grad_norm
    grad_norm is -1 if called before loss.backward().
    shard is the 1-indexed shard number, or -1 if not applicable.
    """
    if _batch_fp is None:
        return
    rng = _rng_cksum()
    params = _param_sum(model)
    label_sum = float(labels.float().sum().item())
    sig = batch.get('signal')
    sig_sum = float(sig.float().sum().item()) if sig is not None else -1.0
    if grad_computed:
        with torch.no_grad():
            grad_norm = sum(
                p.grad.float().norm().item() ** 2
                for p in model.parameters() if p.grad is not None
            ) ** 0.5
    else:
        grad_norm = -1.0
    shard_val = shard if shard is not None else -1
    _batch_fp.write(
        f"{epoch}\t{batch_idx}\t{shard_val}\t{rng:.4f}\t{params:.8f}\t"
        f"{label_sum:.2f}\t{sig_sum:.4f}\t{loss:.8f}\t{grad_norm:.8f}\n"
    )

def compute_filtered_metrics(outputs, labels, filt_frac=0.1):
    # Ensure outputs are float32
    outputs = outputs.float()
    
    # Calculate probabilities
    probs = torch.softmax(outputs, dim=1)
    pred_probs, preds = torch.max(probs, dim=1)
    
    # Convert to float32 and ensure filt_frac is a float tensor on the correct device
    pred_probs = pred_probs.float()  # Ensure float32
    filt_frac = torch.tensor(filt_frac, dtype=torch.float32, device=pred_probs.device)
    
    # Get confidence threshold
    filt_thr = torch.quantile(pred_probs, filt_frac)
    
    # Filter high confidence predictions
    mask = pred_probs > filt_thr
    filt_preds = preds[mask]
    filt_labels = labels[mask]
    
    # Compute metrics (ensure everything is on CPU for sklearn)
    filt_acc = (filt_preds == filt_labels).float().mean().item()
    filt_conf_mat = confusion_matrix(
        filt_labels.cpu(), 
        filt_preds.cpu(), 
        labels=range(outputs.shape[1])
    )
    
    return filt_acc, filt_conf_mat, filt_thr.item()

def calculate_per_class_metrics(confusion_matrix, class_names):
    """
    Calculate per-class metrics from confusion matrix.
    
    Args:
        confusion_matrix: numpy array of shape (n_classes, n_classes)
        class_names: list of class names
    
    Returns:
        list: List of dictionaries containing per-class metrics
    """
    n_classes = len(class_names)
    per_class_metrics = []
    
    for i in range(n_classes):
        # Calculate TP, FP, FN, TN for this class
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        tn = confusion_matrix.sum() - tp - fp - fn
        
        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / confusion_matrix.sum() if confusion_matrix.sum() > 0 else 0.0
        
        # Calculate class-specific accuracy (accuracy when this class is predicted)
        class_accuracy = tp / confusion_matrix[i, :].sum() if confusion_matrix[i, :].sum() > 0 else 0.0
        
        per_class_metrics.append({
            'class_name': class_names[i],
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': class_accuracy,  # This is the per-class accuracy
            'support': confusion_matrix[i, :].sum()
        })
    
    return per_class_metrics
