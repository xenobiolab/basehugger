"""
xu_infer.py

Runs model inference on prepared chunk files using a trained Basehugger
checkpoint, computes evaluation metrics/plots, and writes per-read prediction
TSVs.

Key CLI arguments (also configurable via `xu_hyperparams.py`):
- `--input-chunks`: One or more input chunk files/directories
- `--model`: Path to the trained model checkpoint (`.pt`)
- `--output-dir` / `--run-id`: Output directory and optional run identifier
- `--batch-size`, `--confidence-threshold`, `--num-workers`, `--torch-threads`
- `--params` / `--params-override`: JSON string or file for parameter overrides

By: J R. Sumabat, G. M. Loia, and J A. Marchand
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
# Non-interactive backend: avoids TkAgg/tkinter crashes with DataLoader workers
# ("main thread is not in main loop", Tcl_AsyncDelete).
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import UndefinedMetricWarning
from xu_hyperparams import *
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
    return module.ModelClass, module.ModelDataset


def checkpoint_model_config(checkpoint):
    """Return model config reconciled with the serialized model structure.

    Historical Transformer_w_kmer checkpoints recorded a requested layer count
    of two under ``transformer_num_layers``, while the model formerly looked up
    a different key and therefore created one layer. Deriving the count from
    the state dict keeps those checkpoints loadable after fixing the key name.
    """
    config = dict(checkpoint['model_config'])
    state_dict = checkpoint.get('model_state_dict', {})
    prefix = 'transformer_encoder.layers.'
    layer_indices = {
        int(key[len(prefix):].split('.', 1)[0])
        for key in state_dict
        if key.startswith(prefix) and key[len(prefix):].split('.', 1)[0].isdigit()
    }
    if layer_indices:
        actual_layers = max(layer_indices) + 1
        configured_layers = config.get('transformer_num_layers')
        if configured_layers != actual_layers:
            print(
                '[Basehugger] - Correcting checkpoint Transformer layer metadata: '
                f'{configured_layers} -> {actual_layers} (derived from saved weights)'
            )
        config['transformer_num_layers'] = actual_layers
    return config

def predict_dataset_filtered(model, data_loader, device, confidence_threshold=0.8):
    """
    Returns both filtered and unfiltered predictions in a single pass
    """
    if not 0 <= confidence_threshold <= 1:
        raise ValueError(f"Confidence threshold must be between 0 and 1, got {confidence_threshold}")
    
    model.eval()

    # Unfiltered lists
    all_preds = []
    all_labels = []
    all_probs = []
    all_confidences = []
    all_read_ids = []
    all_focus_bases = []
    all_center_bases = []
    
    # Filtered lists
    filtered_preds = []
    filtered_labels = []
    filtered_probs = []
    filtered_confidences = []
    filtered_read_ids = []
    filtered_focus_bases = []
    filtered_center_bases = []
    
    pbar = tqdm(data_loader, desc='Model Inference', leave=True)
    
    with torch.no_grad():
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v 
                    for k, v in batch.items()}
            #labels = batch['label'].to(device, non_blocking=True)
            predictions, probabilities = model.predict(batch)
            # Get confidence scores
            confidences, _ = torch.max(probabilities, dim=1)
            
            
            # Store unfiltered predictions
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(batch['label'].cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
            all_read_ids.extend(batch['read_id'])
            # Move focus_base to CPU if it's a tensor
            focus_bases = batch['read_focus_base'].cpu() if torch.is_tensor(batch['read_focus_base']) else batch['read_focus_base']
            all_focus_bases.extend(focus_bases)
            
            # Handle center bases - check if basecalled_center_base exists in the batch
            if 'basecalled_center_base' in batch:
                center_bases = batch['basecalled_center_base'].cpu() if torch.is_tensor(batch['basecalled_center_base']) else batch['basecalled_center_base']
                all_center_bases.extend(center_bases)
            # Fallback to read_center_base if available (for backward compatibility)
            elif 'read_center_base' in batch:
                center_bases = batch['read_center_base'].cpu() if torch.is_tensor(batch['read_center_base']) else batch['read_center_base']
                all_center_bases.extend(center_bases)
            else:
                # If neither field exists, add -1 for each sample
                all_center_bases.extend([-1] * len(batch['label']))

            # Apply confidence filtering
            conf_mask = confidences >= confidence_threshold
            filtered_preds.extend(predictions[conf_mask].cpu().numpy())
            filtered_labels.extend(batch['label'][conf_mask].cpu().numpy())
            filtered_probs.extend(probabilities[conf_mask].cpu().numpy())
            filtered_confidences.extend(confidences[conf_mask].cpu().numpy())
            filtered_read_ids.extend([rid for rid, m in zip(batch['read_id'], conf_mask.cpu()) if m])
            # Handle filtered focus bases
            filtered_focus_bases.extend([fb for fb, m in zip(focus_bases, conf_mask.cpu()) if m])
            
            # Handle filtered center bases
            if 'basecalled_center_base' in batch:
                filtered_center_bases.extend([cb for cb, m in zip(center_bases, conf_mask.cpu()) if m])
            elif 'read_center_base' in batch:
                filtered_center_bases.extend([cb for cb, m in zip(center_bases, conf_mask.cpu()) if m])
            else:
                # If neither field exists, add -1 for each filtered sample
                filtered_center_bases.extend([-1] * conf_mask.sum().item())

            # Update progress bar
            pbar.set_postfix({
                'batch_size': len(predictions),
                'kept': f'{100 * conf_mask.sum() / len(predictions):.1f}%'
            })
    
    # Convert to numpy arrays
    results = {
        'unfiltered': {
            'preds': np.array(all_preds),
            'labels': np.array(all_labels),
            'probs': np.array(all_probs),
            'confidences': np.array(all_confidences),
            'read_ids': np.array(all_read_ids),
            'focus_bases': np.array(all_focus_bases),
            'center_bases': np.array(all_center_bases)
        },
        'filtered': {
            'preds': np.array(filtered_preds),
            'labels': np.array(filtered_labels),
            'probs': np.array(filtered_probs),
            'confidences': np.array(filtered_confidences),
            'read_ids': np.array(filtered_read_ids),
            'focus_bases': np.array(filtered_focus_bases),
            'center_bases': np.array(filtered_center_bases)
        }
    }

    # Print summary statistics
    print("-" * 50)
    print(f"\nConfidence Filtering Summary:")
    print(f"Confidence threshold: {confidence_threshold}")
    print(f"Total samples: {len(all_preds)}")
    #print(f"Samples retained: {len(filtered_preds)} ({100 * len(filtered_preds) / len(all_preds):.1f}%)")
    if len(filtered_confidences) > 0:
        print(f"Average confidence of retained samples: {np.mean(filtered_confidences):.3f}")
    
    return results

def save_predictions_to_tsv(results, output_file, result_type='filtered'):
    """
    Save predictions to a TSV file in the specified format.
    
    Parameters:
        results (dict): The output from predict_dataset_filtered function.
        output_file (str): Path to save the TSV file.
        result_type (str): Either 'filtered' or 'unfiltered' to specify which results to save.
    """
    # Validate result_type
    if result_type not in ['filtered', 'unfiltered']:
        raise ValueError(f"Invalid result_type: {result_type}. Must be 'filtered' or 'unfiltered'.")

    # Extract the specified results
    selected_results = results[result_type]

    # Create a DataFrame with the required columns
    data = {
        'read_id': selected_results['read_ids'],
        'read_focus_base': selected_results['focus_bases'],
        'label': selected_results['labels'],
        'class_pred': selected_results['preds'],
        'class_probs': [','.join(map(str, probs)) for probs in selected_results['probs']]
    }
    
    # Add center_base if available, otherwise use -1
    if 'center_bases' in selected_results:
        data['raw_basecall_center_base'] = selected_results['center_bases']
    else:
        data['raw_basecall_center_base'] = [-1] * len(selected_results['read_ids'])

    df = pd.DataFrame(data)

    # Save DataFrame to a TSV file
    df.to_csv(output_file, sep='\t', index=False)

    print(f"{result_type.capitalize()} predictions saved to {output_file}")

def plot_confusion_matrix(y_true, y_pred, classes, output_dir_file):
    """Plot confusion matrix"""
    if len(classes) == 2:
        idx_to_base = {0: 'N', 1: 'X'}
    else:
        idx_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
    
    base_labels = [idx_to_base[i] for i in range(len(classes))]
    
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    
    # Plot regular confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=base_labels, yticklabels=base_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(output_dir_file)
    plt.close()
    
    # Plot normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    cm_normalized = np.nan_to_num(cm_normalized)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=base_labels, yticklabels=base_labels)
    plt.title('Normalized Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(output_dir_file.replace('.pdf','_norm.pdf'))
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
        all_labels = np.arange(len(classes))
        
        # Unfiltered results
        unfiltered_report = classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=classes,
            labels=all_labels,
            zero_division=0,
            output_dict=True
        )
        results['unfiltered'] = unfiltered_report
        
        print(f"\nClassification Report for {dataset_name} (unfiltered):")
        print(classification_report(
            inference_res['unfiltered']['labels'],
            inference_res['unfiltered']['preds'],
            target_names=classes,
            labels=all_labels,
            zero_division=0
        ))
        
        # Filtered results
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
            
            print(f"\nClassification Report for {dataset_name} (filtered):")
            print(classification_report(
                inference_res['filtered']['labels'],
                inference_res['filtered']['preds'],
                target_names=classes,
                labels=all_labels,
                zero_division=0
            ))
    
    return results

def save_metadata(output_dir, inference_model, checkpoint_path, model_file, inference_chunks):
    """Save metadata about the inference run"""
    metadata = {
        'inference_model': inference_model,
        'checkpoint_path': checkpoint_path,
        'model_file': model_file,
        'input_datasets': inference_chunks if isinstance(inference_chunks, list) else [inference_chunks]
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
        datasets = inference_chunks if isinstance(inference_chunks, list) else [inference_chunks]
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
        parser.add_argument('--num-workers', type=int,
                           help='Override DataLoader worker count (0 disables multiprocessing).')
        parser.add_argument('--torch-threads', type=int,
                           help='Override PyTorch intra-op CPU thread count.')
        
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
        if args.num_workers is not None:
            device_num_workers = args.num_workers
        if args.torch_threads is not None:
            if args.torch_threads < 1:
                raise ValueError('--torch-threads must be at least 1')
            torch.set_num_threads(args.torch_threads)
            torch.set_num_interop_threads(1)
        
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

        # Resolve and load checkpoint
        checkpoint_path = resolve_checkpoint_path(inference_model, output_working_directory, inference_checkpoint)
        if not checkpoint_path:
            raise ValueError(f"Could not resolve checkpoint path from: {inference_model}")
        print(f"[Basehugger] - Loading checkpoint from: {checkpoint_path}")
        
        # Cache inference settings that the user likely configured locally for THIS inference run
        protected_inference_vars = {
            'inference_chunks': inference_chunks,
            'output_working_directory': output_working_directory,
            'inference_model': inference_model,
            'inference_checkpoint': inference_checkpoint,
            'batch_size': batch_size,
            'inference_high_conf_filter_threshold': inference_high_conf_filter_threshold,
            'device_num_workers': device_num_workers,
            'device_prefetch_factor': device_prefetch_factor
        }
        
        # Overwrite globals with the run's saved hyperparams to ensure matching architecture & masking bounds
        model_dir = os.path.dirname(checkpoint_path)
        config_path = os.path.join(model_dir, 'config.json')
        model_hyperparams_path = os.path.join(model_dir, 'xu_hyperparams.py')

        if os.path.isfile(config_path):
            print(f"[Basehugger] - Loading run-specific configuration from {config_path}")
            try:
                shutil.copy(config_path, os.path.join(output_dir, 'config.json'))
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                for var_name, value in config_data.items():
                    # Import variables from the model's history UNLESS they are in the protected local inference group
                    if var_name not in protected_inference_vars:
                        globals()[var_name] = value
                print(f"[Basehugger] - Configuration inherited and preserved to {output_dir}")
            except Exception as e:
                print(f"[Basehugger] - Warning: Could not load configuration snapshot - {e}")
        elif os.path.isfile(model_hyperparams_path):
            print(f"[Basehugger] - Loading run-specific hyperparameters from legacy {model_hyperparams_path}")
            try:
                shutil.copy(model_hyperparams_path, os.path.join(output_dir, 'xu_hyperparams.py'))
                print(f"[Basehugger] - Saved model inheritance hyperparameters to {output_dir}")
            except Exception as e:
                print(f"[Basehugger] - Warning: Could not preserve inherited hyperparameters - {e}")
                
            spec = importlib.util.spec_from_file_location("run_hyperparams", model_hyperparams_path)
            run_hp_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(run_hp_module)
            for var_name in dir(run_hp_module):
                # Import variables from the model's history UNLESS they are in the protected local inference group
                if not var_name.startswith("__") and var_name not in protected_inference_vars:
                    globals()[var_name] = getattr(run_hp_module, var_name)
                    
            # Re-apply CLI parameter overrides (in case user passed --params specific to architecture)
            if args.params_override or args.params:
                apply_dynamic_overrides(args)
                
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)


        print(checkpoint['model_file'])
        # Load model class and dataset
        ModelClass, ModelDataset = load_model(checkpoint['model_file'])


        try: 
            print(f"\n[Basehugger] - Loading pytorch model from {model_file}...")
        except: 
            print(f"\n[Basehugger] - Error - could not locate or load pytorch model: {model_file}...")
            raise ValueError(f'Exiting...')

        # Save metadata
        save_metadata(output_dir, inference_model, checkpoint_path, checkpoint['model_file'], inference_chunks)
        
        # Initialize model with saved configuration
        model = ModelClass(checkpoint_model_config(checkpoint)).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        
        # Set classification parameters from the model
        if not hasattr(model, 'num_classes'):
            raise AttributeError(
                "Loaded ModelClass object has no attribute 'num_classes'. "
                "This model appears to be a CTC/Seabream model. Please run 'sb_infer.py' instead of 'xu_infer.py'."
            )
        use_five_class = model.num_classes == 5
        classes = ['Not Modified', 'Modified'] if model.num_classes == 2 else [str(i) for i in range(model.num_classes)]
        
        
        # Process each external validation file
        inference_chunks = get_chunk_files(inference_chunks)
            
        for chunk_file in inference_chunks:
            dataset_name = os.path.splitext(os.path.basename(chunk_file))[0]
            dataset_output_dir = os.path.join(output_dir, dataset_name)
            os.makedirs(dataset_output_dir, exist_ok=True)

            dataset = ModelDataset(chunk_file, use_five_class, training=False, mask_focus_base = model_mask_focus_base)
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=device_num_workers,
                pin_memory=True if torch.cuda.is_available() else False
            )
            
            print(f"\nProcessing dataset: {dataset_name}")
            inference_res = predict_dataset_filtered(
                model,
                dataloader,
                device,
                confidence_threshold=inference_high_conf_filter_threshold
            )
            
            # Generate evaluation report
            evaluation_results = generate_evaluation_report(
                inference_res=inference_res,
                classes=classes,
                output_dir= dataset_output_dir,
                dataset_name=dataset_name
            )
            
            # Save per-read predictions
            unfiltered_per_read_modifications = os.path.join(dataset_output_dir, f'per-read_modifications_{dataset_name}.tsv')
            save_predictions_to_tsv(
                inference_res,
                unfiltered_per_read_modifications,
                'unfiltered'
            )
            filtered_per_read_modifications = os.path.join(dataset_output_dir, f'per-read_modifications_{dataset_name}_filtered.tsv')
            save_predictions_to_tsv(
                inference_res,
                filtered_per_read_modifications,
                'filtered'
            )
            

    finally:
        # Clean up CUDA memory if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
