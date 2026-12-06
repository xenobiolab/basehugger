"""
xu_run_id_utils.py

Utilities for managing run_id generation and path construction across Basehugger scripts.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import uuid
import os
import glob
from typing import Optional

def generate_run_id() -> str:
    """
    Generate a new run ID in the standard format.
    
    Returns:
        str: Run ID in format XXXX-XXXX-XXXX-XXXX
    """
    return f"{uuid.uuid4().hex[:4]}-{uuid.uuid4().hex[:4]}-{uuid.uuid4().hex[:4]}-{uuid.uuid4().hex[:4]}"

def construct_output_path(base_output_dir: str, run_id: str, suffix: str = "") -> str:
    """
    Construct the full output path for a script.
    
    Args:
        base_output_dir: Base output directory (e.g., 'results')
        run_id: Run ID to use
        suffix: Optional suffix to append (e.g., '-i' for inference)
        
    Returns:
        str: Full output path
    """
    return os.path.join(base_output_dir, run_id + suffix)

def get_or_generate_run_id(provided_run_id: Optional[str] = None) -> str:
    """
    Get run_id from parameter or generate new one.
    
    Args:
        provided_run_id: Run ID provided as parameter
        
    Returns:
        str: The run ID to use
    """
    if provided_run_id:
        print(f"[Basehugger] - Using provided run_id: {provided_run_id}")
        return provided_run_id
    else:
        new_run_id = generate_run_id()
        print(f"[Basehugger] - Generated new run_id: {new_run_id}")
        return new_run_id

def resolve_model_file(model_file: str) -> str:
    """
    Find a model .py file recorded in a checkpoint or hyperparams file.

    Checkpoints store the model path used at training time (e.g. 'models/CTC_LSTM.py').
    If that path does not exist or points outside this repo (another checkout), use the
    file with the same name under this repo's models/ folder.

    Args:
        model_file: Model path as recorded

    Returns:
        str: A path that exists, or model_file unchanged if no unique match was found
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    in_repo = os.path.abspath(model_file).startswith(repo_root + os.sep)
    if os.path.exists(model_file) and in_repo:
        return model_file
    models_dir = os.path.join(repo_root, 'models')
    matches = glob.glob(os.path.join(models_dir, '**', os.path.basename(model_file)), recursive=True)
    current = [m for m in matches if 'deprecated' not in os.path.relpath(m, models_dir)]
    candidates = current if current else matches
    if len(candidates) == 1:
        reason = "is outside this repo" if os.path.exists(model_file) else "not found"
        print(f"[Basehugger] - Model file {model_file} {reason}; using {candidates[0]}")
        return candidates[0]
    return model_file
