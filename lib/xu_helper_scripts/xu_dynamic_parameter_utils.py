"""
xu_dynamic_parameter_utils.py

Fully dynamic parameter management - no hardcoded parameters.
This version automatically discovers all parameters from xu_hyperparams.py.
Supports `--params` (JSON string) and `--params-override` (JSON file) CLI flags.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import argparse
import json
import sys
import os
from typing import Dict, Any, Optional


# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

# Import xu_hyperparams module
import xu_hyperparams

def get_params_dict(module_name: str = 'xu_hyperparams') -> Dict[str, Any]:
    """
    Automatically collect all module-level variables into a dictionary.
    
    This function returns all non-private, non-callable variables defined at the 
    module level as a dictionary. This allows scripts to access parameters without
    manually listing them.
    
    Args:
        module_name: Name of the module to extract parameters from (default: 'xu_hyperparams')
    
    Returns:
        dict: Dictionary containing all parameters with variable names as keys
    """
    import sys
    target_module = sys.modules[module_name]
    
    # Collect all variables that are:
    # 1. Not private (don't start with '_')
    # 2. Not callable (not functions)
    # 3. Not built-in Python attributes
    params = {}
    for key, value in target_module.__dict__.items():
        if (not key.startswith('_') and 
            not callable(value) and 
            not key.startswith('__')):
            params[key] = value
    
    return params


def update_params_dict(updates: Dict[str, Any], module_name: str = 'xu_hyperparams') -> None:
    """
    Update parameters with new values.
    
    Args:
        updates (dict): Dictionary of parameter updates {param_name: new_value}
        module_name: Name of the module to update (default: 'xu_hyperparams')
    """
    import sys
    target_module = sys.modules[module_name]
    
    for key, value in updates.items():
        if hasattr(target_module, key):
            setattr(target_module, key, value)
        else:
            print(f"Warning: Parameter '{key}' not found in {module_name}")


def load_params_from_dict(params_dict: Dict[str, Any], module_name: str = 'xu_hyperparams') -> None:
    """
    Load parameters from a dictionary, updating existing values.
    
    Args:
        params_dict (dict): Dictionary of parameters to load
        module_name: Name of the module to update (default: 'xu_hyperparams')
    """
    update_params_dict(params_dict, module_name)


def save_params_to_dict(module_name: str = 'xu_hyperparams') -> Dict[str, Any]:
    """
    Get current parameters as a dictionary (alias for get_params_dict).
    
    Args:
        module_name: Name of the module to extract parameters from (default: 'xu_hyperparams')
    
    Returns:
        dict: Dictionary containing all current parameters
    """
    return get_params_dict(module_name)


def create_dynamic_parser(script_name: str, description: str) -> argparse.ArgumentParser:
    """
    Create a completely dynamic argument parser that discovers all parameters.
    No hardcoded parameters - everything is automatic.
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  # Use default parameters from xu_hyperparams.py
  python {script_name}
  
  # Override parameters via JSON file
  python {script_name} --params-override configs/my_config.json
  
  # Override parameters via command line dictionary (RECOMMENDED)
  python {script_name} --params '{{"batch_size": 256, "learning_rate": 0.0005}}'
  
  # Override any parameter dynamically
  python {script_name} --params '{{"model_conv_channels": 32, "model_dropout": 0.2}}'
        """
    )
    
    # JSON parameter override file
    parser.add_argument(
        '--params-override', 
        type=str,
        help='JSON file containing parameter overrides'
    )
    
    # Direct parameter dictionary from command line
    parser.add_argument(
        '--params',
        type=str,
        help='JSON-formatted parameter dictionary to override any parameter'
    )
    
    return parser

def apply_dynamic_overrides(args: argparse.Namespace) -> None:
    """
    Apply parameter overrides dynamically - no hardcoded parameter names.
    """
    overrides = {}
    cli_keys = set()
    
    # Load JSON override file if provided
    if args.params_override:
        try:
            with open(args.params_override, 'r') as f:
                json_overrides = json.load(f)
                overrides.update(json_overrides)
                print(f"[Basehugger] - Loaded parameter overrides from: {args.params_override}")
        except Exception as e:
            print(f"[Warning] Failed to load parameter override file: {e}")
    
    # Parse direct parameter dictionary from command line
    if args.params:
        try:
            cli_dict_overrides = json.loads(args.params)
            overrides.update(cli_dict_overrides)
            cli_keys.update(cli_dict_overrides)
            print(f"[Basehugger] - Loaded parameter overrides from command line: {len(cli_dict_overrides)} parameters")
        except json.JSONDecodeError as e:
            print(f"[Error] Invalid JSON in --params argument: {e}")
            print("Example format: --params '{\"batch_size\": 256, \"learning_rate\": 0.0005}'")
            sys.exit(1)
        except Exception as e:
            print(f"[Warning] Failed to parse --params argument: {e}")
    
    # Apply overrides if any exist
    if overrides:
        print(f"[Basehugger] - Applying {len(overrides)} parameter overrides:")
        for key, value in overrides.items():
            print(f"  {key}: {value}")
        
        # Update the calling script's globals and every loaded hyperparams module
        # (sb_ scripts read some values through the sb_hyperparams module itself)
        targets = [sys.modules['__main__']] + [sys.modules[m] for m in ('xu_hyperparams', 'sb_hyperparams') if m in sys.modules]
        for key, value in overrides.items():
            found = False
            for target in targets:
                if hasattr(target, key):
                    setattr(target, key, value)
                    found = True
            # A model's config.json also records settings of side tools that training does not
            # use; only flag unknown names typed in --params (likely typos).
            if not found and key in cli_keys:
                print(f"Warning: Parameter '{key}' not found in hyperparams")

        print("[Basehugger] - Parameter overrides applied successfully")

def show_available_params() -> None:
    """
    Show all available parameters that can be overridden (flat, sorted list).
    """
    all_params = get_params_dict('xu_hyperparams')
    print(f"\n[Basehugger] - Available parameters ({len(all_params)} total):\n")
    for param in sorted(all_params.keys()):
        value = all_params[param]
        # Truncate long values for readability
        if isinstance(value, str) and len(str(value)) > 80:
            value = str(value)[:77] + "..."
        print(f"  {param}: {value}")

def setup_parameter_overrides(script_name: str, description: str, 
                            additional_args: Optional[list] = None) -> argparse.Namespace:
    """
    Set up parameter overrides for any Basehugger script.
    
    This is a convenience function that combines argument parsing and parameter override
    application in one call. Use this in your main() function.
    
    Args:
        script_name: Name of the script (e.g., "xu_infer")
        description: Description of the script
        additional_args: Optional list of (arg_name, arg_kwargs) tuples for additional arguments
        
    Returns:
        argparse.Namespace: Parsed arguments with parameter overrides applied
        
    Example:
        def main():
            args = setup_parameter_overrides(
                script_name="xu_infer",
                description="Inference script for XNA basecalling",
                additional_args=[
                    ("--input", {"type": str, "required": True, "help": "Input file"}),
                    ("--output", {"type": str, "required": True, "help": "Output directory"})
                ]
            )
            # Now use args.input, args.output, and all parameters from xu_hyperparams are overridden
    """
    # Create parser with parameter override support
    parser = create_dynamic_parser(script_name, description)
    
    # Add any additional script-specific arguments
    if additional_args:
        for arg_tuple in additional_args:
            if len(arg_tuple) == 2:
                # Single argument name: (arg_name, arg_kwargs)
                arg_name, arg_kwargs = arg_tuple
                parser.add_argument(arg_name, **arg_kwargs)
            elif len(arg_tuple) == 3:
                # Short and long argument names: (short_name, long_name, arg_kwargs)
                short_name, long_name, arg_kwargs = arg_tuple
                parser.add_argument(short_name, long_name, **arg_kwargs)
            else:
                raise ValueError(f"Invalid argument tuple: {arg_tuple}. Expected (arg_name, arg_kwargs) or (short_name, long_name, arg_kwargs)")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Apply parameter overrides
    apply_dynamic_overrides(args)
    
    return args

def setup_simple_parameter_overrides(script_name: str, description: str) -> argparse.Namespace:
    """
    Set up parameter overrides for simple scripts that don't need additional arguments.
    
    Args:
        script_name: Name of the script
        description: Description of the script
        
    Returns:
        argparse.Namespace: Parsed arguments with parameter overrides applied
        
    Example:
        def main():
            args = setup_simple_parameter_overrides("xu_binary_plotting", "Binary plotting script")
            # All parameters from xu_hyperparams are now overridden
    """
    return setup_parameter_overrides(script_name, description) 
