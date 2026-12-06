"""
sb_infer.py

Runs model inference on prepared chunk files using a trained Basehugger
checkpoint, computes evaluation metrics/plots, and writes per-read prediction
TSVs.

Key CLI arguments (also configurable via `sb_hyperparams.py`):
- `--input-chunks`: One or more input chunk files/directories
- `--model`: Path to the trained model checkpoint (`.pt`)
- `--output-dir` / `--run-id`: Output directory and optional run identifier
- `--batch-size`, `--confidence-threshold`
- `--params` / `--params-override`: JSON string or file for parameter overrides

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/2026
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
import os
import importlib.util
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import UndefinedMetricWarning
from sb_hyperparams import *
import json
import argparse
import sys
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

from lib.xu_helper_scripts.xu_dynamic_parameter_utils import apply_dynamic_overrides
from lib.xu_helper_scripts.xu_run_id_utils import get_or_generate_run_id, construct_output_path, resolve_model_file
from lib.memory_management import get_chunk_files
from lib.sb_data_augment import resolve_ctc_dorado_augmentation_kwargs
import shutil
# Remove warning
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

def load_model(model_path):
    """
    Dynamically load ModelClass from a .py file

    Args:
        model_path: Path to the .py file containing ModelClass
    """
    model_path = resolve_model_file(model_path)
    spec = importlib.util.spec_from_file_location("model_module", model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collate_fn = getattr(module, "ctc_collate_fn", None)
    return module.ModelClass, module.ModelDataset, collate_fn

def _ctc_greedy_decode_batch(log_probs, blank_idx=0):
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

def predict_dataset_filtered_ctc(model, data_loader, device, confidence_threshold=0.0, decode_mode="greedy", beam_width=4):
    """
    Output class space/order for TSV:
      0=A, 1=C, 2=G, 3=T, 4=X, 5=DEL
    class_probs columns are in exactly that order.
    class_pred = argmax(class_probs).
    """
    model.eval()

    def focus_tok_to_out(v):
        # focus_target_token: 1=A,2=C,3=G,4=T,5=X, 0 invalid/DEL
        if v == 1: return 0
        if v == 2: return 1
        if v == 3: return 2
        if v == 4: return 3
        if v == 5: return 4
        return 5  # DEL

    def raw_center_to_out(v):
        # raw center from seq encoding: 0=A,1=C,2=G,3=T,4=X, -1 missing
        if v in (0, 1, 2, 3, 4):
            return int(v)
        return 5  # DEL

    all_read_ids, all_focus_bases = [], []
    all_labels, all_preds, all_conf, all_probs, all_raw_center = [], [], [], [], []

    fil_read_ids, fil_focus_bases = [], []
    fil_labels, fil_preds, fil_conf, fil_probs, fil_raw_center = [], [], [], [], []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="CTC Inference", leave=True):
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}

            out = model(batch)
            logits = out["ctc_logits"]          # (T,B,C), C=6 => [blank,A,C,G,T,X]
            focus_logits = out["focus_logits"]  # (B,5), [A,C,G,T,X]
            T, B, C = logits.shape

            # Decode full CTC path; focus-base prediction is read from decoded sequence.
            log_probs = torch.log_softmax(logits, dim=2)
            mode = str(decode_mode).lower()
            if mode != "greedy":
                # Keep inference stable and fast until a dedicated beam decoder is added here.
                mode = "greedy"
            decoded = _ctc_greedy_decode_batch(log_probs, blank_idx=0)

            # class_probs/confidence come from auxiliary focus head (A,C,G,T,X).
            probs5 = torch.softmax(focus_logits, dim=1)  # (B,5)
            del_col = torch.zeros((B, 1), device=probs5.device, dtype=probs5.dtype)
            probs_out = torch.cat([probs5, del_col], dim=1)  # (B,6): [A,C,G,T,X,DEL]
            conf_out = torch.max(probs5, dim=1).values

            # Metadata
            read_ids = batch["read_id"]
            focus_bases = batch["read_focus_base"].detach().cpu().tolist()
            focus_true_tok = batch["focus_target_token"].detach().cpu().tolist()
            focus_idx = batch["focus_target_index"].detach().cpu().tolist()
            raw_center_tok = batch["raw_basecall_center_base"].detach().cpu().tolist()

            conf_out = conf_out.detach().cpu().tolist()
            probs_out = probs_out.detach().cpu().numpy()

            for i in range(B):
                label_out = focus_tok_to_out(int(focus_true_tok[i]))
                raw_out = raw_center_to_out(int(raw_center_tok[i]))
                fidx = int(focus_idx[i])
                pred_tok = int(decoded[i][fidx]) if (fidx >= 0 and fidx < len(decoded[i])) else 0
                pred_cls = focus_tok_to_out(pred_tok)
                conf = float(conf_out[i])
                probs_vec = probs_out[i]

                all_read_ids.append(read_ids[i])
                all_focus_bases.append(int(focus_bases[i]))
                all_labels.append(label_out)
                all_preds.append(pred_cls)
                all_conf.append(conf)
                all_probs.append(probs_vec)
                all_raw_center.append(raw_out)

                if conf >= confidence_threshold:
                    fil_read_ids.append(read_ids[i])
                    fil_focus_bases.append(int(focus_bases[i]))
                    fil_labels.append(label_out)
                    fil_preds.append(pred_cls)
                    fil_conf.append(conf)
                    fil_probs.append(probs_vec)
                    fil_raw_center.append(raw_out)

    return {
        "unfiltered": {
            "read_ids": np.array(all_read_ids),
            "focus_bases": np.array(all_focus_bases),
            "labels": np.array(all_labels),
            "preds": np.array(all_preds),
            "confidences": np.array(all_conf),
            "probs": np.array(all_probs),
            "raw_center_bases": np.array(all_raw_center),
        },
        "filtered": {
            "read_ids": np.array(fil_read_ids),
            "focus_bases": np.array(fil_focus_bases),
            "labels": np.array(fil_labels),
            "preds": np.array(fil_preds),
            "confidences": np.array(fil_conf),
            "probs": np.array(fil_probs),
            "raw_center_bases": np.array(fil_raw_center),
        },
    }


def save_predictions_to_tsv_ctc(results, output_file, result_type="unfiltered"):
    selected = results[result_type]
    df = pd.DataFrame({
        "read_id": selected["read_ids"],
        "read_focus_base": selected["focus_bases"],
        "label": selected["labels"],  # 0=A,1=C,2=G,3=T,4=X,5=DEL
        "class_pred": selected["preds"],  # same mapping
        "class_probs": [",".join(map(str, p)) for p in selected["probs"]],  # order: A,C,G,T,X,DEL
        "raw_basecall_center_base": selected["raw_center_bases"],  # same mapping
    })
    df.to_csv(output_file, sep="\t", index=False)
    print(f"{result_type.capitalize()} CTC predictions saved to {output_file}")
def _resolve_labels_and_names(y_true, y_pred, classes=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if classes is None:
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
        names = [str(x) for x in labels]
        return labels, names

    # classes can be dict: {label_int: "name"}
    if isinstance(classes, dict):
        labels = sorted(classes.keys())
        names = [str(classes[k]) for k in labels]
        return labels, names

    # classes can be list/tuple
    classes = list(classes)
    if len(classes) == 0:
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())
        names = [str(x) for x in labels]
        return labels, names

    # If user passed names like ["A","C","G","T","X","DEL"], map to 0..N-1
    if all(isinstance(c, str) for c in classes):
        labels = list(range(len(classes)))
        names = classes
        return labels, names

    # If user passed numeric label list
    labels = [int(c) for c in classes]
    names = [str(c) for c in labels]
    return labels, names


def plot_confusion_matrix(y_true, y_pred, classes, output_dir_file):
    """Plot confusion matrix; works with classes=None, names list, numeric labels, or dict."""
    labels, names = _resolve_labels_and_names(y_true, y_pred, classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Regular confusion matrix
    plt.figure(figsize=(8, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=names, yticklabels=names, square=True
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_dir_file)
    plt.close()

    # Row-normalized confusion matrix (%)
    cm_f = cm.astype(np.float64)
    row_sums = cm_f.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    cm_norm = (cm_f / row_sums) * 100.0

    plt.figure(figsize=(8, 8))
    sns.heatmap(
        cm_norm, annot=True, fmt='.1f', cmap='Blues',
        xticklabels=names, yticklabels=names, square=True
    )
    plt.title('Normalized Confusion Matrix (%)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_dir_file.replace('.pdf', '_norm.pdf'))
    plt.close()

def generate_evaluation_report(inference_res, classes, output_dir, dataset_name):
    """Generate evaluation report including confusion matrix and classification metrics"""
    results = {}
    
    # Plot confusion matrices
    confusion_matrix_path = os.path.join(output_dir, f'confusion_matrix_{dataset_name}.pdf')
    plot_confusion_matrix(
        inference_res['unfiltered']['labels'],
        inference_res['unfiltered']['preds'],
        classes,
        confusion_matrix_path
    )
    
    # Generate classification reports
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
        labels, target_names = _resolve_labels_and_names(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            classes
        )
        all_labels = labels        
        # Unfiltered results
        unfiltered_report = classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=target_names,
            labels=all_labels,
            zero_division=0,
            output_dict=True
        )
        results['unfiltered'] = unfiltered_report
        
        print(f"\nClassification Report for {dataset_name} (unfiltered):")
        print(classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=target_names,
            labels=all_labels,
            zero_division=0
        ))
        
        # Filtered results
        if len(inference_res['filtered']['labels']) > 0:
            filtered_report = classification_report(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                target_names=target_names,
                labels=all_labels,
                zero_division=0,
                output_dict=True
            )
            results['filtered'] = filtered_report
            
            print(f"\nClassification Report for {dataset_name} (filtered):")
            print(classification_report(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                target_names=target_names,
                labels=all_labels,
                zero_division=0
            ))
    
    return results

def save_metadata(output_dir, inference_model, checkpoint_path, model_file, external_validation_chunks):
    """Save metadata about the inference run"""
    metadata = {
        'inference_model': inference_model,
        'checkpoint_path': checkpoint_path,
        'model_file': model_file,
        'input_datasets': external_validation_chunks if isinstance(external_validation_chunks, list) else [external_validation_chunks]
    }
    
    metadata_file = os.path.join(output_dir, 'inference_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved to {metadata_file}")

    metadata_file_txt = os.path.join(output_dir, 'inference_metadata.txt')
    with open(metadata_file_txt, 'w') as f:
        f.write(f"Inference Model: {inference_model}\n")
        f.write(f"Checkpoint Path: {checkpoint_path}\n")
        f.write(f"Model File: {model_file}\n")
        datasets = external_validation_chunks if isinstance(external_validation_chunks, list) else [external_validation_chunks]
        f.write(f"Input Datasets: {', '.join(datasets)}\n")


def resolve_checkpoint_path(checkpoint_path, output_working_directory, checkpoint_type="final"):
    """
    Resolves the checkpoint path, handling both absolute paths and directory names.
    
    Args:
        checkpoint_path: Either an absolute path ending in .pth or a directory name in UUID format
        output_working_directory: Base directory for model checkpoints
        checkpoint_type: Type of checkpoint to load - "best" (best_model_checkpoint.pth) or "final" (model_checkpoint.pth)
                        This parameter is ignored if checkpoint_path is a direct .pth file path
    
    Returns:
        str: The absolute path to the checkpoint file, or None if checkpoint_path is None or file doesn't exist
    """
    if not checkpoint_path:
        return None
        
    # If it's already a .pth file path, verify it exists and return it directly
    # (ignore checkpoint_type parameter when direct file path is provided)
    if checkpoint_path.endswith('.pth'):
        if os.path.isfile(checkpoint_path):
            print(f"[Info] Using direct checkpoint file: {checkpoint_path}")
            return checkpoint_path
        else:
            print(f"[Warning] Checkpoint file not found at: {checkpoint_path}")
            return None
    
    # For directory-based paths, determine checkpoint filename based on type
    if checkpoint_type == "best":
        checkpoint_filename = 'best_model_checkpoint.pth'
    elif checkpoint_type == "final":
        checkpoint_filename = 'model_checkpoint.pth'
    elif checkpoint_type == "current":
        checkpoint_filename = 'current_model_checkpoint.pth'
    else:
        print(f"[Warning] Invalid checkpoint_type: {checkpoint_type}. Using 'final' as default.")
        checkpoint_filename = 'model_checkpoint.pth'
        
    # Construct and verify the full path from the directory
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
        # If "current" was requested but not found, try "best" then "final" as fallback
        elif checkpoint_type == "current":
            # Try best checkpoint first
            best_fallback = os.path.join(output_working_directory, checkpoint_path, 'best_model_checkpoint.pth')
            if os.path.isfile(best_fallback):
                print(f"[Info] Current checkpoint not found, using best checkpoint as fallback: {best_fallback}")
                return best_fallback
            # Try final checkpoint second
            final_fallback = os.path.join(output_working_directory, checkpoint_path, 'model_checkpoint.pth')
            if os.path.isfile(final_fallback):
                print(f"[Info] Current checkpoint not found, using final checkpoint as fallback: {final_fallback}")
                return final_fallback
            else:
                print(f"[Warning] Current checkpoint not found, and no fallbacks available. Tried:")
                print(f"  - {full_path}")
                print(f"  - {best_fallback}")
                print(f"  - {final_fallback}")
        
        return None


if __name__ == "__main__":
    try:
        # Argument parsing with parameter overrides and common inference options
        parser = argparse.ArgumentParser(description='Basehugger inference script')
        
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
        parser.add_argument('--input-chunks', type=str, nargs='+',
                           help='Override inference_chunks (space-separated list of .npz files)')
        parser.add_argument('--model', type=str,
                           help='Override inference_model (UUID or path to .pth file)')
        parser.add_argument('--batch-size', type=int,
                           help='Override batch_size')
        parser.add_argument('--confidence-threshold', type=float,
                           help='Override inference_high_conf_filter_threshold')
        
        args = parser.parse_args()
        
        # Apply parameter overrides if provided
        if args.params_override or args.params:
            apply_dynamic_overrides(args)
            print(f"[Basehugger] - Parameter overrides applied")
        
        # Handle inference-specific argument overrides
        if args.output_dir:
            output_working_directory = args.output_dir
        if args.input_chunks:
            inference_chunks = args.input_chunks
        if args.model:
            inference_model = args.model
        if args.batch_size:
            batch_size = args.batch_size
        if args.confidence_threshold:
            inference_high_conf_filter_threshold = args.confidence_threshold
        
        # Get or generate run_id
        run_id = get_or_generate_run_id(args.run_id)
        
        # Construct output directory
        output_dir = construct_output_path(output_working_directory, run_id, '-i')
        os.makedirs(output_dir, exist_ok=True)
        
        # Print parameter information
        print(f"[Basehugger] - Script: xu_infer")
        print(f"[Basehugger] - Output directory: {output_working_directory}")
        print(f"[Basehugger] - Run ID: {run_id}")
        print(f"[Basehugger] - Full output path: {output_dir}")
        print(f"[Basehugger] - Inference model: {inference_model}")
        print(f"[Basehugger] - Checkpoint type: {inference_checkpoint}")
        print(f"[Basehugger] - Batch size: {batch_size}")
        print(f"[Basehugger] - Confidence threshold: {inference_high_conf_filter_threshold}")
        print(f"[Basehugger] - Input chunks: {inference_chunks}")
        
        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        #Load inference chunks from sb_hyperparams
        external_validation_chunks = inference_chunks 

        # Resolve checkpoint first so we can locate the model directory for config inheritance
        checkpoint_path = resolve_checkpoint_path(inference_model, output_working_directory, inference_checkpoint)
        if not checkpoint_path:
            raise ValueError(f"Could not resolve checkpoint path from: {inference_model}")
        print(f"[Seabream] - Loading checkpoint from: {checkpoint_path}")

        # Cache inference settings that the user configured locally for THIS inference run.
        # These are NEVER overwritten by the training config — the user's values win.
        protected_inference_vars = {
            'inference_chunks': inference_chunks,
            'external_validation_chunks': external_validation_chunks,
            'output_working_directory': output_working_directory,
            'inference_model': inference_model,
            'inference_checkpoint': inference_checkpoint,
            'batch_size': batch_size,
            'inference_high_conf_filter_threshold': inference_high_conf_filter_threshold,
            'device_num_workers': device_num_workers,
            'device_prefetch_factor': device_prefetch_factor,
            # Training-only params that must never bleed into inference
            'training_chunks': None,
            'training_batch_log': None,
            'num_epochs': None,
        }

        # Overwrite globals with the run's saved hyperparams to ensure matching
        # architecture, masking bounds, and augmentation kwargs.
        model_dir = os.path.dirname(checkpoint_path)
        config_path = os.path.join(model_dir, 'config.json')
        model_hyperparams_path = os.path.join(model_dir, 'sb_hyperparams.py')

        if os.path.isfile(config_path):
            print(f"[Seabream] - Loading run-specific configuration from {config_path}")
            try:
                shutil.copy(config_path, os.path.join(output_dir, 'config.json'))
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                for var_name, value in config_data.items():
                    # Import variables from the model's history UNLESS they are in the
                    # protected local inference group.
                    if var_name not in protected_inference_vars:
                        globals()[var_name] = value
                print(f"[Seabream] - Configuration inherited and preserved to {output_dir}")
            except Exception as e:
                print(f"[Seabream] - Warning: Could not load configuration snapshot - {e}")
        elif os.path.isfile(model_hyperparams_path):
            print(f"[Seabream] - Loading run-specific hyperparameters from legacy {model_hyperparams_path}")
            try:
                shutil.copy(model_hyperparams_path, os.path.join(output_dir, 'sb_hyperparams.py'))
                print(f"[Seabream] - Saved model inheritance hyperparameters to {output_dir}")
            except Exception as e:
                print(f"[Seabream] - Warning: Could not preserve inherited hyperparameters - {e}")

            spec = importlib.util.spec_from_file_location("run_hyperparams", model_hyperparams_path)
            run_hp_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(run_hp_module)
            for var_name in dir(run_hp_module):
                if not var_name.startswith("__") and var_name not in protected_inference_vars:
                    globals()[var_name] = getattr(run_hp_module, var_name)

            # Re-apply CLI parameter overrides (in case user passed --params specific to architecture)
            if args.params_override or args.params:
                apply_dynamic_overrides(args)
        else:
            print(f"[Seabream] - Warning: No config.json or sb_hyperparams.py found in {model_dir}. "
                  f"Using current sb_hyperparams.py values — ensure model architecture parameters match.")

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)


        model_file = checkpoint['model_file']
        print(model_file)
        # Load model class and dataset, and fetch the CTC collate function
        ModelClass, ModelDataset, ctc_collate_fn = load_model(model_file)
        if ctc_collate_fn is None:
            print("[Warning] No ctc_collate_fn found in model module. Using default_collate (may crash on variable sequence lengths).")

        try: 
            print(f"\n[Basehugger] - Loading pytorch model from {model_file}...")
        except: 
            print(f"\n[Basehugger] - Error - could not locate or load pytorch model: {model_file}...")
            raise ValueError(f'Exiting...')

        # Save metadata
        save_metadata(output_dir, inference_model, checkpoint_path, model_file, external_validation_chunks)
        
        # Initialize model with saved configuration
        model = ModelClass(checkpoint['model_config']).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        
        # CTC models have a static vocabulary size mapped to A,C,G,T,X + Blank
        # classes = ["A", "C", "G", "T", "X", "DEL"]
        
        # Process each external validation file
        external_validation_chunks = get_chunk_files(external_validation_chunks)
            
        for chunk_file in external_validation_chunks:
            dataset_name = os.path.splitext(os.path.basename(chunk_file))[0]
            dataset_output_dir = os.path.join(output_dir, dataset_name)
            os.makedirs(dataset_output_dir, exist_ok=True)

            _inf_aug = resolve_ctc_dorado_augmentation_kwargs(globals())
            dataset = ModelDataset(
                chunk_file,
                training=False,
                mask_focus_base=model_mask_focus_base,
                **_inf_aug,
            )
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=device_num_workers,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=ctc_collate_fn if ctc_collate_fn else torch.utils.data.dataloader.default_collate
            )
            
            print(f"\nProcessing dataset: {dataset_name}")
            inference_res = predict_dataset_filtered_ctc(
                model,
                dataloader,
                device,
                confidence_threshold=inference_high_conf_filter_threshold
            )
            
            classes = ["A", "C", "G", "T", "X", "DEL"]

            evaluation_results = generate_evaluation_report(
                inference_res=inference_res,
                classes=classes,   # <- pass here
                output_dir=dataset_output_dir,
                dataset_name=dataset_name
            )
            
            # Save per-read predictions
            unfiltered_per_read_modifications = os.path.join(dataset_output_dir, f'per-read_modifications_{dataset_name}.tsv')
            save_predictions_to_tsv_ctc(
                inference_res,
                unfiltered_per_read_modifications,
                'unfiltered'
            )
            filtered_per_read_modifications = os.path.join(dataset_output_dir, f'per-read_modifications_{dataset_name}_filtered.tsv')
            save_predictions_to_tsv_ctc(
                inference_res,
                filtered_per_read_modifications,
                'filtered'
            )
            

    finally:
        # Clean up CUDA memory if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
