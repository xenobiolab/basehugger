"""
xu_config_generation.py

Saves a clean, deduplicated `config.json` snapshot of active hyperparameters.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
import json
import shutil
import types

def save_clean_config(output_dir, params_module):
    """
    Saves a clean, deduplicated version of all parameters to a JSON file.
    Always reflects the final, active values accurately.
    """
    config_path = os.path.join(output_dir, 'config.json')
    clean_config = {}
    
    # Extract all variables that are not internal Python attributes or modules/functions
    for key, value in vars(params_module).items():
        if not key.startswith('__') and not isinstance(value, (types.ModuleType, types.FunctionType)):
            # We also skip built-in types that aren't serializable
            try:
                json.dumps({key: value}) # test serialization
                clean_config[key] = value
            except (TypeError, OverflowError):
                continue
                
    with open(config_path, 'w') as f:
        json.dump(clean_config, f, indent=4)
    print(f"[Basehugger] - Clean configuration snapshot saved to {config_path}")

def save_configuration_snapshot(output_dir, params_module, hyperparams_path='xu_hyperparams.py'):
    """
    Saves the JSON configuration snapshot and copies the actual hyperparams script 
    to the output directory.
    """
    save_clean_config(output_dir, params_module)
    try:
        # hyperparams files live in xu_scripts/ and sb_scripts/, so prefer the loaded module's real path
        if not os.path.exists(hyperparams_path) and getattr(params_module, '__file__', None):
            hyperparams_path = params_module.__file__
        dest_filename = os.path.basename(hyperparams_path)
        shutil.copy(hyperparams_path, os.path.join(output_dir, dest_filename))
        print(f"[Basehugger] Saved records to {output_dir}")
    except Exception as e:
        print(f"[Basehugger] Warning: Could not save configuration snapshot - {e}")
