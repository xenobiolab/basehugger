"""
xu_inspect_per-read_basecalls.py

Generates consensus-level metrics by aggregating position-normalized per-read
basecall results across sampled reads, writes a summary TSV, and optionally
produces X-fraction, chromatogram, and basecall-fraction heatmap plots.

CLI arguments:
- `-i` / `--input`: Path to input normalized per-read TSV file (required)
- `-o` / `--output_dir`: Output path for the consensus TSV file (required)
- `-num_reads`: Number of random reads to analyze (default: 200)
- `--confidence_threshold`, `--adaptive_threshold_percentile`
- `--params` / `--params-override`: JSON string or file for parameter overrides

By: J R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/2026
"""


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
import logomaker
import seaborn as sns
from collections import Counter, OrderedDict
from abc import ABC, abstractmethod
import argparse
import subprocess
import re
import os
import sys
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

from lib.xu_helper_scripts import xu_consensus_plots as xcp
from xu_hyperparams import *
from lib.xu_helper_scripts.xu_dynamic_parameter_utils import apply_dynamic_overrides

def parse_args():
    parser = argparse.ArgumentParser(
        description='Analyze nanopore basecall data from a normalized per-read TSV file'
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                        metavar='TSV_FILE',
                        help='Path to input normalized per-read TSV file')
    parser.add_argument('-o', '--output_dir', type=str, required=True,
                        metavar='OUTPUT_FILE',
                        help='Desired output directory for consensus.TSV file')
    parser.add_argument('-num_reads', type=int, default=200, required=False,
                        metavar='NUM_READS',
                        help='Number of random reads to analyze (default: 200)')
    
    # Add parameter override arguments
    parser.add_argument('--params-override', type=str,
                       help='JSON file containing parameter overrides')
    parser.add_argument('--params', type=str,
                       help='JSON-formatted parameter dictionary to override any parameter')
    parser.add_argument('--adaptive_threshold_percentile', type=float, default=0.1, required=False,
                        metavar='ADAPTIVE_THRESHOLD_PERCENTILE',
                        help='Percentile to use for adaptive threshold (default: 0.1)')
    parser.add_argument('--confidence_threshold', type=float, default=0.90, required=False,
                        metavar='CONFIDENCE_THRESHOLD',
                        help='Confidence threshold (default: 0.90)')
    args = parser.parse_args()

    # Apply parameter overrides
    apply_dynamic_overrides(args)
        
    return args

def load_nanopore_data(input_file):
    """
    Load and validate nanopore data from TSV file
    
    Args:
        input_file: Path to TSV file
        
    Returns:
        DataFrame containing read data
    """
    print(f"Reading data from {input_file}...")
    df = pd.read_csv(input_file, sep='\t')
    
    # Verify required columns exist
    required_columns = [
        'read_id', 
        'normalized_read_focus_base',
        'class_pred',
        'raw_basecall_center_base',
        'prob_0', 'prob_1', 'prob_2', 'prob_3', 'prob_4'
    ]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
        
    return df

def get_raw_basecall_sequence(read_data, positions):
    """
    Generate a sequence from raw basecall data using majority vote at each position
    """
    sequence = []
    for pos in positions:
        # Convert to 1-indexed for comparison with normalized_read_focus_base
        pos_data = read_data[read_data['normalized_read_focus_base'] == (pos + 1)]
        if len(pos_data) == 0:
            sequence.append(0)  # Default to A if no data
            continue
            
        # Get majority vote from raw basecalls
        raw_calls = pos_data['raw_basecall_center_base'].value_counts()
        if len(raw_calls) > 0:
            sequence.append(raw_calls.index[0])  # Most common base call
        else:
            sequence.append(0)  # Default to A if no calls
            
    return sequence


def get_raw_basecall_distribution(read_data, positions):
    """
    Calculate raw basecall distribution for each position
    
    Args:
        read_data: DataFrame containing read data
        positions: List of positions to analyze
        
    Returns:
        DataFrame with raw basecall distributions (columns: A,C,G,T)
    """
    raw_distributions = []
    for pos in positions:
        pos_data = read_data[read_data['position'] == pos]
        raw_counts = pos_data['raw_basecall_center_base'].value_counts().to_dict()
        total_reads = len(pos_data)
        
        # Convert numerical indices to bases
        raw_dist = {
            'A': raw_counts.get(0, 0) / total_reads,
            'C': raw_counts.get(1, 0) / total_reads,
            'G': raw_counts.get(2, 0) / total_reads,
            'T': raw_counts.get(3, 0) / total_reads
        }
        raw_distributions.append(raw_dist)
    
    return pd.DataFrame(raw_distributions, index=positions)

def enforce_global_constraints(sequence, prob_array, x_spacing=3, x_window=5):
    """
    Apply global constraints to any sequence, regardless of how it was generated.
    This acts as a top-level filter that all methods must respect.
    
    Args:
        sequence: The optimized sequence to constrain
        prob_array: The original probability array
        x_spacing: Minimum number of non-X bases between X calls
        x_window: Window size in which only one X is allowed
        
    Returns:
        Sequence with constraints enforced
    """
    if not ENFORCE_GLOBAL_CONSTRAINTS:
        return sequence
        
    constrained = sequence.copy()
    num_positions = len(sequence)
    
    # First pass: identify most confident X positions
    x_positions = [i for i, base in enumerate(sequence) if base == 4]
    x_confidences = [prob_array[i, 4] for i in x_positions]
    
    # Sort X positions by their confidence (highest first)
    sorted_x_indices = [x for _, x in sorted(zip(x_confidences, x_positions), reverse=True)]
    
    # Start with all X's removed
    for pos in x_positions:
        # Change to most likely non-X base
        non_x_probs = prob_array[pos, :4]  # Just A,C,G,T
        constrained[pos] = np.argmax(non_x_probs)
    
    # Then add back X's one by one, respecting constraints
    for pos in sorted_x_indices:
        # Check if adding an X here would violate spacing constraint
        spacing_violation = False
        window_violation = False
        
        # Check spacing constraint
        for i in range(max(0, pos - x_spacing), min(num_positions, pos + x_spacing + 1)):
            if i != pos and constrained[i] == 4:
                spacing_violation = True
                break
                
        # Check window constraint
        if not spacing_violation:
            window_start = max(0, pos - x_window + 1)
            window_end = min(num_positions, pos + x_window)
            window = constrained[window_start:window_end]
            if 4 in window:  # If there's already an X in this window
                window_violation = True
        
        # If no violations, restore this X
        if not spacing_violation and not window_violation:
            constrained[pos] = 4
    
    return constrained

def calculate_adaptive_confidence_threshold(read_data, positions, percentile=0.1):
    """
    Calculate an adaptive confidence threshold for each position based on
    a percentile of the argmax probabilities at that position.
    
    Args:
        read_data: DataFrame with all read data
        positions: List of positions to analyze
        percentile: Percentile to use (0.1 = top 10%)
        
    Returns:
        Array of thresholds for each position
    """
    adaptive_thresholds = []
    
    for pos in positions:
        pos_data = read_data[read_data['position'] == pos]
        if len(pos_data) == 0:
            adaptive_thresholds.append(CONFIDENCE_THRESHOLD)  # Use default if no data
            continue
            
        # Get the max probability at each read for this position
        max_probs = []
        for _, row in pos_data.iterrows():
            probs = [row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'], row['prob_4']]
            max_probs.append(max(probs))
        
        # Calculate the threshold as the specified percentile
        if len(max_probs) > 0:
            # Calculate threshold that represents the top percentile of max probabilities
            threshold = np.quantile(max_probs, 1.0 - percentile)
            adaptive_thresholds.append(threshold)
        else:
            adaptive_thresholds.append(CONFIDENCE_THRESHOLD)  # Default
    
    return adaptive_thresholds

def analyze_nanopore_reads_by_position(read_data, num_reads, output_path):
    """
    Analyze reads from nanopore sequencing data and generate consensus data.
    
    Returns:
        tuple: (set of selected read IDs, DataFrame with all analysis data)
    """
    print(f"[DEBUG] - analyze_nanopore_reads_by_position using CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
    print(f"[DEBUG] - analyze_nanopore_reads_by_position using ADAPTIVE_THRESHOLD_PERCENTILE: {ADAPTIVE_THRESHOLD_PERCENTILE}")
    # Get unique read IDs
    unique_reads = read_data['read_id'].unique()
    if len(unique_reads) == 0:
        print("No reads found in the data!")
        return set(), pd.DataFrame()
    
    # Only select random reads if num_reads is specified and less than total reads
    if num_reads is not None and num_reads < len(unique_reads):
        selected_reads = set(random.sample(list(unique_reads), num_reads))
        read_data = read_data[read_data['read_id'].isin(selected_reads)].copy()
        print(f"Selected {num_reads} random reads for analysis")
    else:
        selected_reads = set(unique_reads)
        read_data = read_data.copy()
        print(f"Using all {len(unique_reads)} reads for analysis")
    
    if len(read_data) == 0:
        print("No data found for the selected reads!")
        return set(), pd.DataFrame()
        
    print(f"Found {len(read_data)} total positions across {num_reads} reads")
    
    # Get positions directly from normalized_read_focus_base, converting to 0-indexed
    positions = sorted(read_data['normalized_read_focus_base'].apply(lambda x: x - 1).unique())
    
    # Create a temporary column for 0-indexed positions
    read_data = read_data.copy()
    read_data['position'] = read_data['normalized_read_focus_base'] - 1
    
    # Map class predictions to letters
    class_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
    base_to_class = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'X': 4}
    
    # Define standard color scheme for DNA bases
    color_scheme = {
        'A': 'green',
        'C': 'blue',
        'G': 'orange',
        'T': 'red',
        'X': 'gray'
    }
    base_colors = ['green', 'blue', 'orange', 'red', 'gray']  # Colors for A, C, G, T, X
    
    read_data = read_data.copy()  # Create a copy to avoid SettingWithCopyWarning
    read_data.loc[:, 'base_pred'] = read_data['class_pred'].map(class_to_base)
    
    # Apply top-level filter by position call if enabled
    if ENABLE_FILTER_READS_BY_POSITION_CALL:
        # Find reads that have any of the specified calls at their respective positions
        reads_to_filter = set()
        for pos, call in FILTER_POSITIONS:
            filtered_positions = read_data[
                (read_data['position'] == pos) & 
                (read_data['raw_basecall_center_base'] == call)
            ]
            reads_to_filter.update(filtered_positions['read_id'].unique())
        
        # Get the read IDs to keep (those that DON'T have any of the specified calls)
        reads_to_keep = set(read_data['read_id'].unique()) - reads_to_filter
        
        # Filter read_data to include only the reads to keep
        original_read_count = len(read_data['read_id'].unique())
        read_data = read_data[read_data['read_id'].isin(reads_to_keep)]
        filtered_read_count = len(read_data['read_id'].unique())
        
        # Print filtering summary
        filter_summary = ", ".join([f"{class_to_base[call]} at position {pos}" for pos, call in FILTER_POSITIONS])
        print(f"Position-based filtering: Removed {original_read_count - filtered_read_count} reads with {filter_summary}")
        print(f"Continuing with {filtered_read_count} reads")
        
        # If no reads remain after filtering, return early
        if len(read_data) == 0:
            print("No reads remain after position-based filtering!")
            return set(), pd.DataFrame()
    
    # Continue with the rest of the function as before
    # Group data by position
    positions = sorted(read_data['position'].unique())
    
    # Create a DataFrame to store basecall fractions by position
    fractions_df = pd.DataFrame(index=positions, columns=['A', 'C', 'G', 'T', 'X'])
    
    # Create a DataFrame to store average probabilities by position
    prob_df = pd.DataFrame(index=positions, columns=['prob_0', 'prob_1', 'prob_2', 'prob_3', 'prob_4'])
    
    # Create a DataFrame to store read counts by position
    read_count_df = pd.DataFrame(index=positions, columns=['read_count'])
    
    # Create a DataFrame to store raw basecall distributions
    raw_basecall_df = pd.DataFrame(index=positions, columns=['raw_A', 'raw_C', 'raw_G', 'raw_T'])
    
    # Calculate fractions and averages for each position
    for pos in positions:
        pos_data = read_data[read_data['position'] == pos]
        
        # Store read count
        read_count_df.loc[pos, 'read_count'] = len(pos_data)
        
        # Calculate basecall fractions
        base_counts = pos_data['base_pred'].value_counts()
        total = len(pos_data)
        
        for base in ['A', 'C', 'G', 'T', 'X']:
            if base in base_counts:
                fractions_df.loc[pos, base] = base_counts[base] / total
            else:
                fractions_df.loc[pos, base] = 0
        
        # Calculate raw basecall distributions if column exists
        if 'raw_basecall_center_base' in pos_data.columns:
            raw_counts = pos_data['raw_basecall_center_base'].value_counts()
            for i, base in enumerate(['A', 'C', 'G', 'T']):
                if i in raw_counts:
                    raw_basecall_df.loc[pos, f'raw_{base}'] = raw_counts[i] / total
                else:
                    raw_basecall_df.loc[pos, f'raw_{base}'] = 0
        
        # Calculate average probabilities
        prob_df.loc[pos, 'prob_0'] = pos_data['prob_0'].mean()
        prob_df.loc[pos, 'prob_1'] = pos_data['prob_1'].mean()
        prob_df.loc[pos, 'prob_2'] = pos_data['prob_2'].mean()
        prob_df.loc[pos, 'prob_3'] = pos_data['prob_3'].mean()
        prob_df.loc[pos, 'prob_4'] = pos_data['prob_4'].mean()
    
    # Convert probability dataframe to numpy array for optimization
    prob_array = prob_df[['prob_0', 'prob_1', 'prob_2', 'prob_3', 'prob_4']].values
    
    # Always calculate max_class (used in multiple places even if not displayed)
    max_class = np.argmax(prob_array, axis=1)

    # Initialize result DataFrames dictionary
    all_sequences = OrderedDict()
    
    # Add raw basecall sequence BEFORE creating the figure
    if 'raw_basecall_center_base' in read_data.columns:
        raw_sequence = get_raw_basecall_sequence(read_data, positions)
        
        # Convert numeric sequence to bases and print
        base_map = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}
        sequence_string = ''.join([base_map[base] for base in raw_sequence])
        
        all_sequences['Raw Basecall Sequence'] = np.array(raw_sequence)
    
    # If requested, add original basecalls for comparison
    if SHOW_ORIGINAL_BASECALLS and 'base_pred' in read_data.columns:
        original_basecalls = []
        for pos in positions:
            pos_data = read_data[read_data['position'] == pos]
            base_counts = pos_data['base_pred'].value_counts()
            if len(base_counts) > 0:
                original_basecalls.append(base_to_class.get(base_counts.idxmax(), 0))
            else:
                original_basecalls.append(0)  # Default to A if no data

        all_sequences['Original Basecalls'] = np.array(original_basecalls)
    
    # If requested, add naive max probability approach
    if SHOW_NAIVE_MAX_PROB:
        # Pure naive max probability (no constraints)
        naive_max_unconstrained = max_class.copy()
        all_sequences['Naive Max Prob Unconstrained'] = naive_max_unconstrained
        
        # Naive max probability with global constraints applied
        naive_max_constrained = max_class.copy()
        if ENFORCE_GLOBAL_CONSTRAINTS:
            naive_max_constrained = enforce_global_constraints(
                naive_max_constrained, 
                prob_array,
                GLOBAL_X_SPACING,
                GLOBAL_X_WINDOW
            )
        all_sequences['Naive Max Prob Constrained'] = naive_max_constrained
        
        # Add naive max prob fixed threshold basecall (unconstrained)
        fixed_threshold_max_unconstrained = []
        for pos in positions:
            pos_data = read_data[read_data['position'] == pos]
            if len(pos_data) > 0:
                # Get high confidence reads for this position
                high_conf_data = pos_data[pos_data.apply(
                    lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                   row['prob_3'], row['prob_4']) >= CONFIDENCE_THRESHOLD,
                    axis=1
                )]
                
                if len(high_conf_data) > 0:
                    # Calculate average probabilities for high confidence reads
                    avg_probs = [
                        high_conf_data['prob_0'].mean(),
                        high_conf_data['prob_1'].mean(),
                        high_conf_data['prob_2'].mean(),
                        high_conf_data['prob_3'].mean(),
                        high_conf_data['prob_4'].mean()
                    ]
                    fixed_threshold_max_unconstrained.append(np.argmax(avg_probs))
                else:
                    fixed_threshold_max_unconstrained.append(0)  # Default to A if no high confidence reads
            else:
                fixed_threshold_max_unconstrained.append(0)  # Default to A if no data
        
        all_sequences['Naive Max Prob Fixed Threshold Unconstrained'] = fixed_threshold_max_unconstrained
        
        # Add placeholder for constrained sequence (will be updated after results_df is created)
        all_sequences['Naive Max Prob Fixed Threshold Constrained'] = fixed_threshold_max_unconstrained.copy()
        
        
        # Add naive max prob adaptive threshold basecall (unconstrained)
        adaptive_threshold_max_unconstrained = []
        for pos_idx, pos in enumerate(positions):
            pos_data = read_data[read_data['position'] == pos]
            if len(pos_data) > 0:
                # Get adaptive threshold for this position
                if ADAPTIVE_THRESHOLD_PERCENTILE > 0:
                    # Calculate max probabilities for each read at this position
                    max_probs = pos_data.apply(
                        lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                      row['prob_3'], row['prob_4']),
                        axis=1
                    )
                    threshold = np.quantile(max_probs, 1.0 - ADAPTIVE_THRESHOLD_PERCENTILE)
                else:
                    threshold = CONFIDENCE_THRESHOLD
                
                # Get high confidence reads using adaptive threshold
                high_conf_data = pos_data[pos_data.apply(
                    lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                   row['prob_3'], row['prob_4']) >= threshold,
                    axis=1
                )]
                
                if len(high_conf_data) > 0:
                    # Calculate average probabilities for high confidence reads
                    avg_probs = [
                        high_conf_data['prob_0'].mean(),
                        high_conf_data['prob_1'].mean(),
                        high_conf_data['prob_2'].mean(),
                        high_conf_data['prob_3'].mean(),
                        high_conf_data['prob_4'].mean()
                    ]
                    adaptive_threshold_max_unconstrained.append(np.argmax(avg_probs))
                else:
                    adaptive_threshold_max_unconstrained.append(0)  # Default to A if no high confidence reads
            else:
                adaptive_threshold_max_unconstrained.append(0)  # Default to A if no data
        
        all_sequences['Naive Max Prob Adaptive Threshold Unconstrained'] = adaptive_threshold_max_unconstrained
        
        # Add placeholder for constrained sequence (will be updated after results_df is created)
        all_sequences['Naive Max Prob Adaptive Threshold Constrained'] = adaptive_threshold_max_unconstrained.copy()
        
    
    # Initialize dictionaries to store X confidence data if enabled
    consensus_frequency = []
    dropout_consensus_frequency = []
    adaptive_consensus_frequency = []
    adaptive_thresholds = []
    
    # Add arrays to track denominators for each ratio
    fixed_threshold_total_reads = []
    adaptive_threshold_total_reads = []
    
    # Initialize arrays to store distribution data for high confidence reads
    fixed_threshold_A = []
    fixed_threshold_C = []
    fixed_threshold_G = []
    fixed_threshold_T = []
    fixed_threshold_X = []
    
    adaptive_threshold_A = []
    adaptive_threshold_C = []
    adaptive_threshold_G = []
    adaptive_threshold_T = []
    adaptive_threshold_X = []
    
    # Add X confidence ratio analysis if enabled
    if SHOW_X_CONFIDENCE_RATIO:
        # Calculate adaptive thresholds
        adaptive_thresholds = calculate_adaptive_confidence_threshold(
            read_data, positions, percentile=ADAPTIVE_THRESHOLD_PERCENTILE
        )
        
        # Add columns for high confidence flags
        read_data['x_confidence_dropout'] = read_data.apply(
            lambda row: row['prob_4'] > max(row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'])
            if max(row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'], row['prob_4']) >= CONFIDENCE_THRESHOLD else 0,
            axis=1
        )
        read_data['high_confidence_dropout'] = read_data.apply(
            lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'], row['prob_4']) >= CONFIDENCE_THRESHOLD,
            axis=1
        )
        
        # Calculate consensus frequencies at each position
        for pos_idx, pos in enumerate(positions):
            pos_data = read_data[read_data['position'] == pos]
            if len(pos_data) > 0:
                # Dropout ratio consensus - FIXED CALCULATION
                high_confidence_count = pos_data['high_confidence_dropout'].sum()
                fixed_threshold_total_reads.append(high_confidence_count)
                
                # Get high confidence reads for this position
                high_conf_data = pos_data[pos_data.apply(
                    lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                   row['prob_3'], row['prob_4']) >= CONFIDENCE_THRESHOLD,
                    axis=1
                )]
                
                # Calculate base distribution for fixed threshold
                if high_confidence_count > 0:
                    # Calculate fractions for each base
                    for i, base in enumerate(['A', 'C', 'G', 'T', 'X']):
                        # Count reads where this base has highest probability
                        base_count = high_conf_data.apply(
                            lambda row: np.argmax([row['prob_0'], row['prob_1'], row['prob_2'], 
                                                 row['prob_3'], row['prob_4']]) == i,
                            axis=1
                        ).sum()
                        frac = base_count / high_confidence_count
                        
                        # Store in the appropriate array
                        if i == 0:
                            fixed_threshold_A.append(frac)
                        elif i == 1:
                            fixed_threshold_C.append(frac)
                        elif i == 2:
                            fixed_threshold_G.append(frac)
                        elif i == 3:
                            fixed_threshold_T.append(frac)
                        elif i == 4:
                            fixed_threshold_X.append(frac)
                else:
                    # If no high confidence reads, append zeros
                    fixed_threshold_A.append(0)
                    fixed_threshold_C.append(0)
                    fixed_threshold_G.append(0)
                    fixed_threshold_T.append(0)
                    fixed_threshold_X.append(0)
                
                if high_confidence_count > 0:
                    print(f"Position: {str(pos)} - Num of read-pos: {str(len(pos_data))}, confident read-pos: {str(pos_data['high_confidence_dropout'].sum())}, confident X calls: {str(pos_data['x_confidence_dropout'].sum())}, adaptive threshold: {str(adaptive_thresholds[pos_idx])} ")
                    dropout_freq = (pos_data['x_confidence_dropout'].sum() / high_confidence_count) * 100
                else:
                    dropout_freq = 0
                dropout_consensus_frequency.append(dropout_freq)
                
                # Calculate adaptive threshold consensus
                # Get the threshold for this position
                pos_threshold = adaptive_thresholds[pos_idx]
                
                # Count high confidence reads using adaptive threshold
                high_conf_adaptive = pos_data.apply(
                    lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                 row['prob_3'], row['prob_4']) >= pos_threshold,
                    axis=1
                ).sum()
                
                adaptive_threshold_total_reads.append(high_conf_adaptive)
                
                # Get the high confidence reads using adaptive threshold
                adaptive_high_conf_data = pos_data[pos_data.apply(
                    lambda row: max(row['prob_0'], row['prob_1'], row['prob_2'], 
                                   row['prob_3'], row['prob_4']) >= pos_threshold,
                    axis=1
                )]
                
                # Calculate base distribution for adaptive threshold
                if high_conf_adaptive > 0:
                    # Calculate fractions for each base
                    for i, base in enumerate(['A', 'C', 'G', 'T', 'X']):
                        # Count reads where this base has highest probability
                        base_count = adaptive_high_conf_data.apply(
                            lambda row: np.argmax([row['prob_0'], row['prob_1'], row['prob_2'], 
                                                 row['prob_3'], row['prob_4']]) == i,
                            axis=1
                        ).sum()
                        frac = base_count / high_conf_adaptive
                        
                        # Store in the appropriate array
                        if i == 0:
                            adaptive_threshold_A.append(frac)
                        elif i == 1:
                            adaptive_threshold_C.append(frac)
                        elif i == 2:
                            adaptive_threshold_G.append(frac)
                        elif i == 3:
                            adaptive_threshold_T.append(frac)
                        elif i == 4:
                            adaptive_threshold_X.append(frac)
                else:
                    # If no high confidence reads, append zeros
                    adaptive_threshold_A.append(0)
                    adaptive_threshold_C.append(0)
                    adaptive_threshold_G.append(0)
                    adaptive_threshold_T.append(0)
                    adaptive_threshold_X.append(0)
                
                # Count high confidence reads where X > other bases
                x_higher_adaptive = pos_data.apply(
                    lambda row: (row['prob_4'] > max(row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'])) and
                             max(row['prob_0'], row['prob_1'], row['prob_2'], row['prob_3'], row['prob_4']) >= pos_threshold,
                    axis=1
                ).sum()
                
                # Calculate percentage
                if high_conf_adaptive > 0:
                    adaptive_freq = (x_higher_adaptive / high_conf_adaptive) * 100
                else:
                    adaptive_freq = 0
                    
                adaptive_consensus_frequency.append(adaptive_freq)
            else:
                dropout_consensus_frequency.append(0)
                adaptive_consensus_frequency.append(0)
                fixed_threshold_total_reads.append(0)
                adaptive_threshold_total_reads.append(0)
                
                # Add zeros for base distributions
                fixed_threshold_A.append(0)
                fixed_threshold_C.append(0)
                fixed_threshold_G.append(0)
                fixed_threshold_T.append(0)
                fixed_threshold_X.append(0)
                
                adaptive_threshold_A.append(0)
                adaptive_threshold_C.append(0)
                adaptive_threshold_G.append(0)
                adaptive_threshold_T.append(0)
                adaptive_threshold_X.append(0)

    # Note: Consensus sequence calculation removed as it duplicates naive max prob adaptive threshold sequence
    
    # Create a comprehensive results DataFrame
    results_df = pd.DataFrame({'position': positions})
    
    # Add read counts
    results_df['read_count'] = read_count_df['read_count'].values
    
    # Add reference base if it exists in read_data
    for ref_col in ['reference_base', 'ref_base', 'ref']:
        if ref_col in read_data.columns:
            pos_to_ref = read_data.groupby('position')[ref_col].first().to_dict()
            results_df['reference_base'] = results_df['position'].map(pos_to_ref)
            break
            
    # Add base fractions
    for base in ['A', 'C', 'G', 'T', 'X']:
        results_df[f'fraction_{base}'] = fractions_df[base].values
    
    # Add raw basecall distributions if available
    if 'raw_basecall_center_base' in read_data.columns:
        for base in ['A', 'C', 'G', 'T']:
            results_df[f'raw_{base}'] = raw_basecall_df[f'raw_{base}'].values
        
        # Make sure all columns are numeric before using idxmax
        for col in raw_basecall_df.columns:
            raw_basecall_df[col] = pd.to_numeric(raw_basecall_df[col], errors='coerce')
        
        try:
            # Add the dominant raw basecall at each position
            results_df['raw_dominant_base'] = raw_basecall_df.idxmax(axis=1).apply(lambda x: x[4:] if isinstance(x, str) and len(x) > 4 else 'A')
            
            # Add the fraction of the dominant raw basecall
            results_df['raw_dominant_fraction'] = raw_basecall_df.max(axis=1)
        except Exception as e:
            print(f"Warning: Could not determine dominant raw basecall: {e}")
            # Fallback method: manually find the max for each row
            dominant_bases = []
            dominant_fractions = []
            
            for idx, row in raw_basecall_df.iterrows():
                try:
                    max_val = 0
                    max_base = 'A'  # Default to A
                    for base in ['A', 'C', 'G', 'T']:
                        col = f'raw_{base}'
                        if col in row and pd.notnull(row[col]) and row[col] > max_val:
                            max_val = row[col]
                            max_base = base
                    dominant_bases.append(max_base)
                    dominant_fractions.append(max_val)
                except:
                    dominant_bases.append('A')
                    dominant_fractions.append(0)
            
            # Add the results to the DataFrame
            results_df['raw_dominant_base'] = dominant_bases
            results_df['raw_dominant_fraction'] = dominant_fractions
    
    # Add probabilities
    for i in range(5):
        results_df[f'prob_{i}'] = prob_df[f'prob_{i}'].values
    
    # Add sequences from all methods
    for name, sequence in all_sequences.items():
        # Add 'sequence' to the column name to ensure it's found by the plotting function
        column_name = f"{name.replace(' ', '_').lower()}_sequence"
        results_df[column_name] = sequence
    
    # Add X confidence data if available
    if SHOW_X_CONFIDENCE_RATIO:
        # Convert from percentages to fractions by dividing by 100
        results_df['fixed_threshold_x_fraction'] = [x/100 for x in dropout_consensus_frequency]
        results_df['adaptive_threshold_x_fraction'] = [x/100 for x in adaptive_consensus_frequency]
        
        # Add the denominator counts
        results_df['fixed_threshold_total_reads'] = fixed_threshold_total_reads
        results_df['adaptive_threshold_total_reads'] = adaptive_threshold_total_reads
        
        # Add absolute counts of confident X calls (numerators)
        if len(fixed_threshold_total_reads) > 0:
            results_df['fixed_threshold_x_count'] = [int(ratio * total / 100) for ratio, total in zip(dropout_consensus_frequency, fixed_threshold_total_reads)]
            results_df['adaptive_threshold_x_count'] = [int(ratio * total / 100) for ratio, total in zip(adaptive_consensus_frequency, adaptive_threshold_total_reads)]
    
    # Add base distributions for fixed threshold
    results_df['fixed_threshold_A'] = fixed_threshold_A
    results_df['fixed_threshold_C'] = fixed_threshold_C
    results_df['fixed_threshold_G'] = fixed_threshold_G
    results_df['fixed_threshold_T'] = fixed_threshold_T
    results_df['fixed_threshold_X'] = fixed_threshold_X
    
    # Add base distributions for adaptive threshold
    results_df['adaptive_threshold_A'] = adaptive_threshold_A
    results_df['adaptive_threshold_C'] = adaptive_threshold_C
    results_df['adaptive_threshold_G'] = adaptive_threshold_G
    results_df['adaptive_threshold_T'] = adaptive_threshold_T
    results_df['adaptive_threshold_X'] = adaptive_threshold_X
    
    results_df['adaptive_threshold_value'] = adaptive_thresholds
    
    # Add filtered probability columns for downstream analysis
    if SHOW_X_CONFIDENCE_RATIO:
        # Calculate filtered probability arrays for fixed threshold
        fixed_threshold_prob_array = np.array([
            results_df['fixed_threshold_A'].values,
            results_df['fixed_threshold_C'].values,
            results_df['fixed_threshold_G'].values,
            results_df['fixed_threshold_T'].values,
            results_df['fixed_threshold_X'].values
        ]).T
        
        # Calculate filtered probability arrays for adaptive threshold
        adaptive_threshold_prob_array = np.array([
            results_df['adaptive_threshold_A'].values,
            results_df['adaptive_threshold_C'].values,
            results_df['adaptive_threshold_G'].values,
            results_df['adaptive_threshold_T'].values,
            results_df['adaptive_threshold_X'].values
        ]).T
        
        # Add individual probability columns for fixed threshold
        base_names = ['A', 'C', 'G', 'T', 'X']
        for i, base in enumerate(base_names):
            results_df[f'fixed_threshold_prob_{base}'] = fixed_threshold_prob_array[:, i]
        
        # Add individual probability columns for adaptive threshold
        for i, base in enumerate(base_names):
            results_df[f'adaptive_threshold_prob_{base}'] = adaptive_threshold_prob_array[:, i]
        
        print(f"Added filtered probability columns for downstream analysis")
    
    # Apply global constraints to the constrained sequences now that results_df is available
    if ENFORCE_GLOBAL_CONSTRAINTS and SHOW_NAIVE_MAX_PROB:
        # Apply constraints to naive max prob fixed threshold sequence
        if 'naive_max_prob_fixed_threshold_constrained_sequence' in results_df.columns:
            fixed_threshold_prob_array = np.array([
                results_df['fixed_threshold_A'].values,
                results_df['fixed_threshold_C'].values,
                results_df['fixed_threshold_G'].values,
                results_df['fixed_threshold_T'].values,
                results_df['fixed_threshold_X'].values
            ]).T
            
            constrained_fixed = enforce_global_constraints(
                results_df['naive_max_prob_fixed_threshold_unconstrained_sequence'].values,
                fixed_threshold_prob_array,
                GLOBAL_X_SPACING,
                GLOBAL_X_WINDOW
            )
            results_df['naive_max_prob_fixed_threshold_constrained_sequence'] = constrained_fixed
        
        # Apply constraints to naive max prob adaptive threshold sequence
        if 'naive_max_prob_adaptive_threshold_constrained_sequence' in results_df.columns:
            adaptive_threshold_prob_array = np.array([
                results_df['adaptive_threshold_A'].values,
                results_df['adaptive_threshold_C'].values,
                results_df['adaptive_threshold_G'].values,
                results_df['adaptive_threshold_T'].values,
                results_df['adaptive_threshold_X'].values
            ]).T
            
            constrained_adaptive = enforce_global_constraints(
                results_df['naive_max_prob_adaptive_threshold_unconstrained_sequence'].values,
                adaptive_threshold_prob_array,
                GLOBAL_X_SPACING,
                GLOBAL_X_WINDOW
            )
            results_df['naive_max_prob_adaptive_threshold_constrained_sequence'] = constrained_adaptive
    
    # Make sure to return both the selected read IDs and the results DataFrame
    return selected_reads, results_df

def main():
    """Main function implementing the full pipeline"""    
    args = parse_args()
        
    # Handle both -i/--input and -o/--output_dir arguments
    input_path = args.input if hasattr(args, 'input') else None
    output_file = args.output_dir if hasattr(args, 'output_dir') else None
    num_reads = args.num_reads if hasattr(args, 'num_reads') else 200
    
    # Priority 1: Command line arguments
    # Priority 2: Hyperparams file (if not blank/None)
    # Priority 3: Default values
    
    # Handle CONFIDENCE_THRESHOLD - set global variable
    global CONFIDENCE_THRESHOLD
    # Check if command line argument was actually provided (not just default)
    if hasattr(args, 'confidence_threshold') and '--confidence_threshold' in sys.argv:
        CONFIDENCE_THRESHOLD = args.confidence_threshold
        print(f"[DEBUG] - Using command line CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
    elif 'CONFIDENCE_THRESHOLD' in globals() and globals()['CONFIDENCE_THRESHOLD'] is not None:
        # Use value from hyperparams file (already imported)
        print(f"[DEBUG] - Using hyperparams CONFIDENCE_THRESHOLD: {globals()['CONFIDENCE_THRESHOLD']}")
        pass  # CONFIDENCE_THRESHOLD is already set from import
    else:
        CONFIDENCE_THRESHOLD = 0.90
        print(f"[DEBUG] - Using default CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
    
    # Handle ADAPTIVE_THRESHOLD_PERCENTILE - set global variable
    global ADAPTIVE_THRESHOLD_PERCENTILE
    # Check if command line argument was actually provided (not just default)
    if hasattr(args, 'adaptive_threshold_percentile') and '--adaptive_threshold_percentile' in sys.argv:
        ADAPTIVE_THRESHOLD_PERCENTILE = args.adaptive_threshold_percentile
        print(f"[DEBUG] - Using command line ADAPTIVE_THRESHOLD_PERCENTILE: {ADAPTIVE_THRESHOLD_PERCENTILE}")
    elif 'ADAPTIVE_THRESHOLD_PERCENTILE' in globals() and globals()['ADAPTIVE_THRESHOLD_PERCENTILE'] is not None:
        # Use value from hyperparams file (already imported)
        print(f"[DEBUG] - Using hyperparams ADAPTIVE_THRESHOLD_PERCENTILE: {globals()['ADAPTIVE_THRESHOLD_PERCENTILE']}")
        pass  # ADAPTIVE_THRESHOLD_PERCENTILE is already set from import
    else:
        ADAPTIVE_THRESHOLD_PERCENTILE = 0.1
        print(f"[DEBUG] - Using default ADAPTIVE_THRESHOLD_PERCENTILE: {ADAPTIVE_THRESHOLD_PERCENTILE}")
        
    # Print parameter override information
    print(f"[Basehugger] - Script: xu_inspect_per-read_basecalls")
    print(f"[Basehugger] - ENFORCE_GLOBAL_CONSTRAINTS: {ENFORCE_GLOBAL_CONSTRAINTS}")
    print(f"[Basehugger] - Input file: {input_path}")
    print(f"[Basehugger] - Output file: {output_file}")
    print(f"[Basehugger] - Number of reads: {num_reads}")
    print(f"[Basehugger] - CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
    print(f"[Basehugger] - ADAPTIVE_THRESHOLD_PERCENTILE: {ADAPTIVE_THRESHOLD_PERCENTILE}")

    # 0 make sure output path exists
    output_path = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(output_path, exist_ok=True)

    # 1. Load and analyze forward strand
    print(f"\nAnalyzing and calculating consensus metrics for {input_path}")
    per_read_df = load_nanopore_data(input_path)
    positions = sorted(per_read_df['normalized_read_focus_base'].apply(lambda x: x - 1).unique())
    
    # Generate visualization for analyzed strand and get selected read IDs and results DataFrame
    reads, results_df = analyze_nanopore_reads_by_position(per_read_df, num_reads, output_path)
    
    # Save the results to CSV
    print(f"Saving results to {output_file}")
    results_df.to_csv(output_file, sep='\t')
    
    # Plots: X fraction with sequence logo, chromatogram and basecall fraction heatmap.
    # The consensus FASTA is written by xu_analyze_consensus.py (strand likelihood).
    if SHOW_PLOT or SAVE_FIGURES:
        print("\nGenerating visualizations...")
        ub = xcp.ub_from_path(input_path)
        labels = per_read_df.groupby(per_read_df['normalized_read_focus_base'] - 1)['label'].agg(
            lambda values: values.mode().iloc[0] if len(values.mode()) else -1)
        reference = ['ACGTX'[int(labels[p])] if p in labels.index and 0 <= int(labels[p]) < 5 else ''
                     for p in results_df.sort_values('position')['position']]
        for plot in (xcp.plot_x_fraction, xcp.plot_chromatogram, xcp.plot_fraction_heatmap):
            plot(results_df, output_path, OUTPUT_PREFIX, ub=ub, reference=reference)
        print(f"Visualizations saved to {output_path}")

# Update the script execution
if __name__ == "__main__":
    main()
    
