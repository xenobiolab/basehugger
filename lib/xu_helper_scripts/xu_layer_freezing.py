"""
xu_layer_freezing.py

Layer freezing utilities for fine-tuning XNA basecalling models.
This module provides sophisticated layer freezing strategies that can be used
to selectively freeze parts of the model during fine-tuning.

Usage:
    from xu_layer_freezing import freeze_layers
    
    # Use predefined strategy
    freeze_layers(model, 's_optimization', verbose=True)
    
    # Use custom strategy
    freeze_layers(model, {'freeze_groups': ['signal_pathway', 'classification_head']}, verbose=True)

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import torch
from collections import defaultdict
import torch
from collections import defaultdict.nn as nn
from typing import Union, Dict, List, Optional

# Define layer groups for different strategies
LAYER_GROUPS = {
    'signal_pathway': [
        'sig_conv1.weight', 'sig_conv1.bias',
        'sig_bn1.weight', 'sig_bn1.bias', 'sig_bn1.running_mean', 'sig_bn1.running_var',
        'sig_conv2.weight', 'sig_conv2.bias',
        'sig_bn2.weight', 'sig_bn2.bias', 'sig_bn2.running_mean', 'sig_bn2.running_var',
        'sig_conv3.weight', 'sig_conv3.bias',
        'sig_bn3.weight', 'sig_bn3.bias', 'sig_bn3.running_mean', 'sig_bn3.running_var'
    ],
    'sequence_pathway': [
        'seq_conv1.weight', 'seq_conv1.bias',
        'seq_bn1.weight', 'seq_bn1.bias', 'seq_bn1.running_mean', 'seq_bn1.running_var',
        'seq_conv2.weight', 'seq_conv2.bias',
        'seq_bn2.weight', 'seq_bn2.bias', 'seq_bn2.running_mean', 'seq_bn2.running_var'
    ],
    'merge_pathway': [
        'merge_conv1.weight', 'merge_conv1.bias',
        'merge_bn.weight', 'merge_bn.bias', 'merge_bn.running_mean', 'merge_bn.running_var'
    ],
    'transformer_layers': [
        'transformer_encoder.layers.0.self_attn.in_proj_weight', 'transformer_encoder.layers.0.self_attn.in_proj_bias',
        'transformer_encoder.layers.0.self_attn.out_proj.weight', 'transformer_encoder.layers.0.self_attn.out_proj.bias',
        'transformer_encoder.layers.0.linear1.weight', 'transformer_encoder.layers.0.linear1.bias',
        'transformer_encoder.layers.0.linear2.weight', 'transformer_encoder.layers.0.linear2.bias',
        'transformer_encoder.layers.0.norm1.weight', 'transformer_encoder.layers.0.norm1.bias',
        'transformer_encoder.layers.0.norm2.weight', 'transformer_encoder.layers.0.norm2.bias',
        'transformer_encoder.layers.1.self_attn.in_proj_weight', 'transformer_encoder.layers.1.self_attn.in_proj_bias',
        'transformer_encoder.layers.1.self_attn.out_proj.weight', 'transformer_encoder.layers.1.self_attn.out_proj.bias',
        'transformer_encoder.layers.1.linear1.weight', 'transformer_encoder.layers.1.linear1.bias',
        'transformer_encoder.layers.1.linear2.weight', 'transformer_encoder.layers.1.linear2.bias',
        'transformer_encoder.layers.1.norm1.weight', 'transformer_encoder.layers.1.norm1.bias',
        'transformer_encoder.layers.1.norm2.weight', 'transformer_encoder.layers.1.norm2.bias',
        'transformer_encoder.layers.2.self_attn.in_proj_weight', 'transformer_encoder.layers.2.self_attn.in_proj_bias',
        'transformer_encoder.layers.2.self_attn.out_proj.weight', 'transformer_encoder.layers.2.self_attn.out_proj.bias',
        'transformer_encoder.layers.2.linear1.weight', 'transformer_encoder.layers.2.linear1.bias',
        'transformer_encoder.layers.2.linear2.weight', 'transformer_encoder.layers.2.linear2.bias',
        'transformer_encoder.layers.2.norm1.weight', 'transformer_encoder.layers.2.norm1.bias',
        'transformer_encoder.layers.2.norm2.weight', 'transformer_encoder.layers.2.norm2.bias',
        'transformer_encoder.layers.3.self_attn.in_proj_weight', 'transformer_encoder.layers.3.self_attn.in_proj_bias',
        'transformer_encoder.layers.3.self_attn.out_proj.weight', 'transformer_encoder.layers.3.self_attn.out_proj.bias',
        'transformer_encoder.layers.3.linear1.weight', 'transformer_encoder.layers.3.linear1.bias',
        'transformer_encoder.layers.3.linear2.weight', 'transformer_encoder.layers.3.linear2.bias',
        'transformer_encoder.layers.3.norm1.weight', 'transformer_encoder.layers.3.norm1.bias',
        'transformer_encoder.layers.3.norm2.weight', 'transformer_encoder.layers.3.norm2.bias'
    ],
    'transformer_norms': [
        'pre_transformer_norm.weight', 'pre_transformer_norm.bias',
        'post_transformer_norm.weight', 'post_transformer_norm.bias'
    ],
    'classification_head': [
        'fc.weight', 'fc.bias',
        'fc1.weight', 'fc1.bias',
        'fc2.weight', 'fc2.bias'
    ],
    'positional_encoding': [
        'pos_encoder.pe'
    ]
}

# Predefined strategies
PREDEFINED_STRATEGIES = {
    'signal_only': {
        'description': 'Freeze only signal pathway layers',
        'freeze_groups': ['signal_pathway'],
        'use_case': 'When you want to preserve signal processing but train everything else'
    },
    'sequence_only': {
        'description': 'Freeze only sequence pathway layers', 
        'freeze_groups': ['sequence_pathway'],
        'use_case': 'When you want to preserve k-mer processing but train everything else'
    },
    'transformer_only': {
        'description': 'Freeze everything except transformer layers',
        'freeze_groups': ['signal_pathway', 'sequence_pathway', 'merge_pathway', 'classification_head'],
        'use_case': 'Focus on long-range dependencies (good for S bases)'
    },
    'classification_only': {
        'description': 'Freeze everything except classification head',
        'freeze_groups': ['signal_pathway', 'sequence_pathway', 'merge_pathway', 'transformer_layers', 'transformer_norms'],
        'use_case': 'Only adjust final decision boundaries'
    },
    'feature_extraction': {
        'description': 'Freeze feature extraction layers (signal + sequence + merge)',
        'freeze_groups': ['signal_pathway', 'sequence_pathway', 'merge_pathway'],
        'use_case': 'Preserve local feature extraction, train higher-level processing'
    },
    's_optimization': {
        'description': 'Optimized for S base fine-tuning - freeze feature extraction and norms',
        'freeze_groups': ['signal_pathway', 'sequence_pathway', 'merge_pathway', 'transformer_norms'],
        'use_case': 'RECOMMENDED for S fine-tuning - preserves T/G/C knowledge while learning S patterns'
    },
    'conservative_s': {
        'description': 'Conservative S fine-tuning - only train classification head',
        'freeze_groups': ['signal_pathway', 'sequence_pathway', 'merge_pathway', 'transformer_layers'],
        'use_case': 'Safest approach - minimal risk to T/G/C performance'
    },
    'aggressive_s': {
        'description': 'Aggressive S fine-tuning - train everything except classification',
        'freeze_groups': ['classification_head'],
        'use_case': 'Maximum S learning but higher risk to T/G/C performance'
    }
}

def get_available_strategies() -> Dict[str, Dict]:
    """Get all available freezing strategies."""
    return PREDEFINED_STRATEGIES.copy()

def print_available_strategies():
    """Print all available freezing strategies."""
    print("=" * 80)
    print("AVAILABLE FREEZING STRATEGIES")
    print("=" * 80)
    
    for strategy_name, strategy in PREDEFINED_STRATEGIES.items():
        print(f"\n{strategy_name.upper()}:")
        print(f"  Description: {strategy['description']}")
        print(f"  Freeze Groups: {', '.join(strategy['freeze_groups'])}")
        print(f"  Use Case: {strategy['use_case']}")
    
    print(f"\n" + "=" * 50)
    print("RECOMMENDATION FOR S FINE-TUNING")
    print("=" * 50)
    print("1. Start with 's_optimization' - best balance for your use case")
    print("2. If T/G/C performance degrades, switch to 'conservative_s'")
    print("3. If S recall is still poor, try 'aggressive_s' but monitor closely")
    print("4. Use 'transformer_only' if you want to focus specifically on long-range patterns")

def freeze_layers(model: nn.Module, 
                 freeze_strategy: Union[int, str, Dict], 
                 verbose: bool = False) -> Dict[str, int]:
    """
    Freeze layers based on a sophisticated strategy
    
    Args:
        model: The PyTorch model
        freeze_strategy: Can be:
            - int: Freeze first N layers (legacy behavior)
            - str: Predefined strategy name
            - dict: Custom strategy with specific layer groups
        verbose: Whether to print detailed information
    
    Returns:
        dict: Summary of freezing results with counts
    """
    
    if isinstance(freeze_strategy, int):
        # Legacy behavior - freeze first N layers
        print(f"\n[Layer Freezing] - Freezing first {freeze_strategy} layers (legacy mode)")
        frozen_count = 0
        trainable_count = 0
        
        for i, (name, param) in enumerate(model.named_parameters()):
            if i < freeze_strategy:
                param.requires_grad = False
                frozen_count += 1
                if verbose: 
                    print(f"Frozen layer {i}: {name}")
            else:
                param.requires_grad = True
                trainable_count += 1
                if verbose: 
                    print(f"Trainable layer {i}: {name}")
        
        return {'frozen': frozen_count, 'trainable': trainable_count}
    
    # Determine which groups to freeze
    if isinstance(freeze_strategy, str):
        if freeze_strategy in PREDEFINED_STRATEGIES:
            groups_to_freeze = PREDEFINED_STRATEGIES[freeze_strategy]['freeze_groups']
            print(f"\n[Layer Freezing] - Using predefined strategy: '{freeze_strategy}'")
            print(f"Description: {PREDEFINED_STRATEGIES[freeze_strategy]['description']}")
        else:
            print(f"\n[Layer Freezing] - Unknown predefined strategy: '{freeze_strategy}'. Using 's_optimization' as default.")
            groups_to_freeze = PREDEFINED_STRATEGIES['s_optimization']['freeze_groups']
    elif isinstance(freeze_strategy, dict):
        groups_to_freeze = freeze_strategy.get('freeze_groups', [])
        print(f"\n[Layer Freezing] - Using custom strategy with {len(groups_to_freeze)} groups")
    else:
        print(f"\n[Layer Freezing] - Invalid freeze_strategy type. Using 's_optimization' as default.")
        groups_to_freeze = PREDEFINED_STRATEGIES['s_optimization']['freeze_groups']
    
    # Create set of all parameter names to freeze
    params_to_freeze = set()
    for group in groups_to_freeze:
        if group in LAYER_GROUPS:
            params_to_freeze.update(LAYER_GROUPS[group])
        else:
            print(f"[Warning] Unknown layer group: {group}")
    
    # Apply freezing
    frozen_count = 0
    trainable_count = 0
    
    for name, param in model.named_parameters():
        if name in params_to_freeze:
            param.requires_grad = False
            frozen_count += 1
            if verbose:
                print(f"Frozen: {name}")
        else:
            param.requires_grad = True
            trainable_count += 1
            if verbose:
                print(f"Trainable: {name}")
    
    print(f"\n[Layer Freezing] - Freezing complete: {frozen_count} frozen, {trainable_count} trainable parameters")
    
    # Print summary of what was frozen
    if verbose:
        print("\nFrozen layer groups:")
        for group in groups_to_freeze:
            if group in LAYER_GROUPS:
                print(f"  - {group}: {len(LAYER_GROUPS[group])} parameters")
            else:
                print(f"  - {group}: Unknown group")
    
    return {'frozen': frozen_count, 'trainable': trainable_count}

def analyze_model_architecture(model: nn.Module) -> Dict:
    """
    Analyze model architecture and return detailed information about layer groups.
    
    Args:
        model: The PyTorch model to analyze
        
    Returns:
        dict: Analysis results with layer groups and parameter counts
    """
    layer_info = []
    total_params = 0
    trainable_params = 0
    
    # Group parameters by layer type
    layer_groups = defaultdict(list)
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        if param.requires_grad:
            trainable_params += param_count
        
        # Determine layer type
        if 'sig_conv' in name or 'sig_bn' in name:
            layer_type = 'signal_pathway'
        elif 'seq_conv' in name or 'seq_bn' in name:
            layer_type = 'sequence_pathway'
        elif 'merge' in name:
            layer_type = 'merge_pathway'
        elif 'transformer_encoder' in name:
            layer_type = 'transformer_layers'
        elif 'norm' in name and ('pre_transformer' in name or 'post_transformer' in name):
            layer_type = 'transformer_norms'
        elif 'fc' in name:
            layer_type = 'classification_head'
        elif 'pos_encoder' in name:
            layer_type = 'positional_encoding'
        else:
            layer_type = 'other'
        
        layer_groups[layer_type].append((name, param_count, param.requires_grad))
        
        layer_info.append({
            'name': name,
            'shape': list(param.shape),
            'params': param_count,
            'type': layer_type,
            'trainable': param.requires_grad
        })
    
    return {
        'layer_info': layer_info,
        'layer_groups': dict(layer_groups),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': total_params - trainable_params
    }

def suggest_strategy_for_s_finetuning(analysis: Dict) -> str:
    """
    Suggest the best freezing strategy for S fine-tuning based on model analysis.
    
    Args:
        analysis: Model architecture analysis from analyze_model_architecture()
        
    Returns:
        str: Recommended strategy name
    """
    # Calculate parameter distribution
    transformer_params = 0
    classification_params = 0
    
    if 'transformer_layers' in analysis['layer_groups']:
        transformer_params = sum(layer[1] for layer in analysis['layer_groups']['transformer_layers'])
    
    if 'classification_head' in analysis['layer_groups']:
        classification_params = sum(layer[1] for layer in analysis['layer_groups']['classification_head'])
    
    total_params = analysis['total_params']
    
    # Decision logic
    if transformer_params > total_params * 0.3:  # Transformer is a large part of the model
        return 's_optimization'  # Good balance
    elif classification_params < total_params * 0.1:  # Small classification head
        return 'conservative_s'  # Safe approach
    else:
        return 's_optimization'  # Default recommendation

if __name__ == "__main__":
    # When run directly, show available strategies
    print_available_strategies()

