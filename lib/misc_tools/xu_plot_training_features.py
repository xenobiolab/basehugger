#!/usr/bin/env python3
"""
xu_plot_training_features.py

Extracts training features from chunk files and creates plots and CSV exports.
Extracts raw signal, expected signal, signal difference, kmer sequences, and encoded kmers.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
import sys
from typing import Tuple, Optional
from dataclasses import dataclass
from typing import Dict, List
import logging

# Suppress findfont warnings when generating on headless servers/Ubuntu
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

try:
    from lib.xu_helper_scripts.xu_font_utils import setup_editable_fonts
except ImportError:
    try:
        from ..xu_font_utils import setup_editable_fonts
    except ImportError:
        from xu_font_utils import setup_editable_fonts

# Base mapping
IDX_TO_BASE = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
BASE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'X': 4}

# Add parent directory to path to import kmer model functions
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
try:
    from models.Transformer_scripts.Transformer_kmer_scripts.Transformer_w_kmer_diff import (
        KmerModel, load_kmer_table, get_kmer_levels, generate_expected_signal
    )
except ImportError:
    # Fallback: define functions locally if import fails
    @dataclass
    class KmerModel:
        """Simple container for kmer model data"""
        levels: Dict[str, float]
        kmer_len: int
        center_idx: int = 6
        kmer_idx_stats: List[float] = None
    
    def load_kmer_table(filename: str) -> KmerModel:
        """Load kmer model from file"""
        levels = {}
        with open(filename) as f:
            kmer_len = len(f.readline().split()[0])
            f.seek(0)
            for line in f:
                kmer, level = line.split()
                kmer = kmer.upper()
                levels[kmer] = float(level)
        return KmerModel(levels=levels, kmer_len=kmer_len)
    
    def get_kmer_levels(sequence: str, kmer_model: KmerModel, signal_seq_offset: int = None) -> np.ndarray:
        """Convert sequence to array of expected levels using kmer model"""
        levels = []
        pad_left = kmer_model.center_idx 
        pad_right = kmer_model.kmer_len - kmer_model.center_idx - 1
        if signal_seq_offset is None:
            signal_seq_offset = 0
        padded_seq = 'N' * pad_left + sequence + 'N' * pad_right
        for i in range(signal_seq_offset + pad_left, len(padded_seq) - pad_right):
            kmer = padded_seq[i - pad_left:i + pad_right + 1]
            level = kmer_model.levels.get(kmer, np.nan)
            levels.append(level)
        return np.array(levels, dtype=np.float32)
    
    def generate_expected_signal(sequence: str, seq_to_sig_map: np.ndarray,
                                 kmer_model: KmerModel, signal_length: int = None) -> np.ndarray:
        """Generate expected signal values from kmer model"""
        levels = get_kmer_levels(sequence, kmer_model)
        if signal_length is None:
            signal_length = seq_to_sig_map[-1]
        expected_signal = np.zeros(signal_length)
        valid_mask = ~np.isnan(levels)
        valid_indices = np.where(valid_mask)[0]
        valid_levels = levels[valid_mask]
        for i in range(len(valid_levels)-2):
            if not np.isnan(valid_levels[i]):
                start = seq_to_sig_map[i+2]
                end = seq_to_sig_map[i + 3]
                expected_signal[start:end] = valid_levels[i]
        return expected_signal


def extract_kmer_sequence(seq_array: np.ndarray, seq_pos: int, 
                         before_context: int, after_context: int) -> str:
    """Extract kmer sequence string centered at seq_pos.
    
    Args:
        seq_array: Sequence array with integer encoding
        seq_pos: Center position in sequence
        before_context: Number of bases before center
        after_context: Number of bases after center
    Returns:
        Kmer sequence string
    """
    kmer_start = seq_pos
    kmer_end = seq_pos + before_context + after_context + 1
    
    if kmer_end > len(seq_array):
        return None
    
    kmer_bases = []
    for i in range(kmer_start, kmer_end):
        base_idx = seq_array[i]
        if base_idx == -1:
            return None
        kmer_bases.append(IDX_TO_BASE[base_idx])
    
    return ''.join(kmer_bases)


def get_encoded_kmer_vector(seq_array: np.ndarray, seq_pos: int,
                            before_context: int, after_context: int,
                            signal_pos: int, enc_kmers: Optional[np.ndarray] = None) -> np.ndarray:
    """Get encoded kmer vector for a signal position.
    
    Args:
        seq_array: Sequence array
        seq_pos: Sequence position
        before_context: Bases before center
        after_context: Bases after center
        signal_pos: Signal position
        enc_kmers: Pre-computed encoded kmers array (optional)
    Returns:
        Encoded kmer vector (flattened)
    """
    kmer_len = before_context + after_context + 1
    enc_kmer_len = 4 * kmer_len
    
    if enc_kmers is not None:
        # Extract from pre-computed encoded kmers
        return enc_kmers[:, signal_pos]
    else:
        # Reconstruct encoding
        enc_vector = np.zeros(enc_kmer_len, dtype=np.float32)
        kmer_start = seq_pos
        kmer_end = seq_pos + kmer_len
        
        if kmer_end > len(seq_array):
            return enc_vector
        
        for k_pos, base_idx in enumerate(seq_array[kmer_start:kmer_end]):
            if base_idx == -1 or base_idx == 4:
                continue
            enc_offset = 4 * k_pos
            enc_vector[enc_offset + base_idx] = 1.0
        
        return enc_vector


def map_expected_to_signal_space(refine_kmer_levels: np.ndarray,
                                 seq_mappings: np.ndarray,
                                 seq_len: int,
                                 signal_length: int) -> np.ndarray:
    """Map expected levels from sequence space to signal space.
    
    Args:
        refine_kmer_levels: Expected levels per base position (length = seq_len)
        seq_mappings: Mapping from sequence positions to signal positions
        seq_len: Sequence length
        signal_length: Total signal length
    Returns:
        Expected signal array (length = signal_length)
    """
    expected_signal = np.full(signal_length, np.nan, dtype=np.float32)
    
    # Ensure refine_kmer_levels is a proper array
    if not isinstance(refine_kmer_levels, np.ndarray):
        refine_kmer_levels = np.asarray(refine_kmer_levels, dtype=np.float32)
    
    # If empty array, return all NaN
    if len(refine_kmer_levels) == 0:
        return expected_signal
    
    valid_mappings = seq_mappings[:seq_len + 1]
    
    for i in range(seq_len):
        if i >= len(refine_kmer_levels):
            continue
        
        start = valid_mappings[i]
        end = valid_mappings[i + 1]
        
        if start < signal_length and end <= signal_length:
            level = refine_kmer_levels[i]
            if not np.isnan(level):
                expected_signal[start:end] = level
    
    return expected_signal


def extract_training_features(data: dict, read_idx: int) -> pd.DataFrame:
    """Extract all training features for a single read.
    
    Args:
        data: Loaded chunk file data
        read_idx: Index of read to process
    Returns:
        DataFrame with columns: signal_position, raw_signal, expected_signal,
        signal_difference, kmer_sequence, encoded_kmer (as string)
    """
    # Get basic data
    raw_signal = data['sig_tensor'][read_idx].flatten()
    signal_length = len(raw_signal)
    seq_array = data['seq_array'][read_idx]
    seq_mappings = data['seq_mappings'][read_idx]
    seq_len = data['seq_lens'][read_idx]
    read_id = data['read_ids'][read_idx]
    
    # Get kmer context
    before_context, after_context = data['kmer_context_bases']
    kmer_len = before_context + after_context + 1
    
    # Generate expected signal the same way the training code does
    # Convert sequence array to string (including kmer context)
    full_sequence = ''.join([
        IDX_TO_BASE[x] for x in seq_array[:seq_len + before_context + after_context]
        if x != -1
    ])
    
    # Load kmer model (same way training code does)
    try:
        # Try to get kmer_table_path from xu_hyperparams if available
        import xu_hyperparams
        kmer_table_path = getattr(xu_hyperparams, 'kmer_table_path', None)
        if kmer_table_path:
            if not os.path.isabs(kmer_table_path):
                # Make absolute path relative to basehugger root
                basehugger_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                kmer_table_path = os.path.join(basehugger_root, kmer_table_path)
        else:
            # Fallback to default kmer table
            basehugger_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            kmer_table_path = os.path.join(basehugger_root, 'kmers', '9mer_10.4.1.csv')
    except:
        # Fallback to default kmer table
        basehugger_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        kmer_table_path = os.path.join(basehugger_root, 'kmers', '9mer_10.4.1.csv')
    
    # Load kmer model and generate expected signal
    try:
        kmer_model = load_kmer_table(kmer_table_path)
        expected_signal = generate_expected_signal(
            sequence=full_sequence,
            seq_to_sig_map=seq_mappings[:seq_len + 1],
            kmer_model=kmer_model,
            signal_length=signal_length
        )
    except Exception as e:
        print(f"Warning: Could not generate expected signal for read {read_idx}: {e}")
        expected_signal = np.full(signal_length, np.nan, dtype=np.float32)
    
    # Get encoded kmers if available
    enc_kmers = None
    if 'enc_kmers' in data.files:
        enc_kmers = data['enc_kmers'][read_idx]
    
    # Calculate difference
    signal_difference = raw_signal - expected_signal
    
    # Prepare lists for DataFrame
    signal_positions = []
    raw_signals = []
    expected_signals = []
    differences = []
    kmer_sequences = []
    encoded_kmer_strings = []
    
    valid_mappings = seq_mappings[:seq_len + 1]
    
    # For each signal position, find which base it belongs to
    for sig_pos in range(signal_length):
        # Find which base this signal position belongs to
        base_idx = None
        for i in range(len(valid_mappings) - 1):
            if valid_mappings[i] <= sig_pos < valid_mappings[i + 1]:
                base_idx = i
                break
        
        if base_idx is None or base_idx >= seq_len:
            # Signal position outside valid sequence
            signal_positions.append(sig_pos)
            raw_signals.append(raw_signal[sig_pos])
            expected_signals.append(np.nan)
            differences.append(np.nan)
            kmer_sequences.append(None)
            encoded_kmer_strings.append(None)
            continue
        
        # Extract kmer sequence centered at this base
        kmer_seq = extract_kmer_sequence(seq_array, base_idx, before_context, after_context)
        
        # Get encoded kmer
        enc_vector = get_encoded_kmer_vector(
            seq_array, base_idx, before_context, after_context, sig_pos, enc_kmers
        )
        enc_str = ','.join([str(x) for x in enc_vector])
        
        signal_positions.append(sig_pos)
        raw_signals.append(raw_signal[sig_pos])
        expected_signals.append(expected_signal[sig_pos] if not np.isnan(expected_signal[sig_pos]) else None)
        differences.append(signal_difference[sig_pos] if not np.isnan(signal_difference[sig_pos]) else None)
        kmer_sequences.append(kmer_seq)
        encoded_kmer_strings.append(enc_str)
    
    # Create DataFrame
    df = pd.DataFrame({
        'read_id': [read_id] * signal_length,
        'signal_position': signal_positions,
        'raw_signal': raw_signals,
        'expected_signal': expected_signals,
        'signal_difference': differences,
        'kmer_sequence': kmer_sequences,
        'encoded_kmer': encoded_kmer_strings
    })
    
    return df


def plot_signal_features(df: pd.DataFrame, output_path: str, read_id: str):
    """Create a single combined plot with all signal features as subplots.
    
    Args:
        df: DataFrame with signal data
        output_path: Base path for output files (without extension)
        read_id: Read ID for title
    """
    # Set font for all text
    setup_editable_fonts()
    
    # Filter out NaN values for plotting
    df_plot = df.dropna(subset=['raw_signal'])
    
    # Convert columns to numeric (converts None to np.nan)
    df_plot['expected_signal'] = pd.to_numeric(df_plot['expected_signal'], errors='coerce')
    df_plot['signal_difference'] = pd.to_numeric(df_plot['signal_difference'], errors='coerce')
    
    signal_pos = df_plot['signal_position'].values
    raw_sig = df_plot['raw_signal'].values
    expected_sig = df_plot['expected_signal'].values
    diff_sig = df_plot['signal_difference'].values
    
    # Determine y-axis limits (handle None/NaN properly)
    valid_expected = expected_sig[~pd.isna(expected_sig)]
    valid_diff = diff_sig[~pd.isna(diff_sig)]
    all_signals = np.concatenate([raw_sig, valid_expected, valid_diff])
    y_min = np.nanmin(all_signals) - 0.5
    y_max = np.nanmax(all_signals) + 0.5
    
    # Create figure with 4 subplots (or 3 if expected/diff are all NaN)
    has_expected = not df_plot['expected_signal'].isna().all()
    has_diff = not df_plot['signal_difference'].isna().all()
    
    # Count number of subplots
    num_subplots = 1  # Always have raw signal
    if has_expected:
        num_subplots += 1
    if has_diff:
        num_subplots += 1
    num_subplots += 1  # Always have combined plot
    
    # Create figure with subplots (square aspect ratio for each subplot)
    fig, axes = plt.subplots(num_subplots, 1, figsize=(8, 8 * num_subplots), facecolor='white')
    
    # Handle case where there's only one subplot
    if num_subplots == 1:
        axes = [axes]
    
    subplot_idx = 0
    
    # 1. Raw Signal Plot
    ax = axes[subplot_idx]
    ax.plot(signal_pos, raw_sig, color='#0055CC', linewidth=2.5, zorder=2)
    ax.set_xlim(signal_pos.min(), signal_pos.max())
    ax.set_ylim(y_min, y_max)
    # Make subplot square by setting box aspect
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        # Fallback for older matplotlib versions
        x_range = signal_pos.max() - signal_pos.min()
        y_range = y_max - y_min
        if x_range > 0 and y_range > 0:
            ax.set_aspect(x_range / y_range)
    ax.set_xlabel('Signal Position', fontsize=16, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel('Raw Signal', fontsize=16, fontweight='bold', fontfamily='Arial')
    ax.set_title(f'Raw Signal - Read {read_id[:8]}...', fontsize=14, fontweight='bold', 
                fontfamily='Arial', pad=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
    ax.tick_params(axis='both', which='major', length=8, width=2, labelsize=14)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
        label.set_fontfamily('Arial')
    subplot_idx += 1
    
    # 2. Expected Signal Plot
    if has_expected:
        ax = axes[subplot_idx]
        valid_mask = ~pd.isna(expected_sig)
        ax.plot(signal_pos[valid_mask], expected_sig[valid_mask], 
                color='#CC8F1C', linewidth=2.5, zorder=2)
        ax.set_xlim(signal_pos.min(), signal_pos.max())
        ax.set_ylim(y_min, y_max)
        try:
            ax.set_box_aspect(1)
        except AttributeError:
            x_range = signal_pos.max() - signal_pos.min()
            y_range = y_max - y_min
            if x_range > 0 and y_range > 0:
                ax.set_aspect(x_range / y_range)
        ax.set_xlabel('Signal Position', fontsize=16, fontweight='bold', fontfamily='Arial')
        ax.set_ylabel('Expected Signal', fontsize=16, fontweight='bold', fontfamily='Arial')
        ax.set_title(f'Expected Signal - Read {read_id[:8]}...', fontsize=14, fontweight='bold',
                    fontfamily='Arial', pad=10)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2)
        ax.tick_params(axis='both', which='major', length=8, width=2, labelsize=14)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily('Arial')
        subplot_idx += 1
    
    # 3. Signal Difference Plot
    if has_diff:
        ax = axes[subplot_idx]
        valid_mask = ~pd.isna(diff_sig)
        ax.plot(signal_pos[valid_mask], diff_sig[valid_mask], 
                color='#CC0000', linewidth=2.5, zorder=2)
        ax.set_xlim(signal_pos.min(), signal_pos.max())
        # For difference, center around 0
        diff_range = max(abs(np.nanmin(diff_sig[valid_mask])), abs(np.nanmax(diff_sig[valid_mask])))
        ax.set_ylim(-diff_range - 0.5, diff_range + 0.5)
        try:
            ax.set_box_aspect(1)
        except AttributeError:
            x_range = signal_pos.max() - signal_pos.min()
            y_range = (diff_range + 0.5) * 2
            if x_range > 0 and y_range > 0:
                ax.set_aspect(x_range / y_range)
        ax.set_xlabel('Signal Position', fontsize=16, fontweight='bold', fontfamily='Arial')
        ax.set_ylabel('Signal Difference', fontsize=16, fontweight='bold', fontfamily='Arial')
        ax.set_title(f'Signal Difference (Raw - Expected) - Read {read_id[:8]}...', 
                    fontsize=14, fontweight='bold', fontfamily='Arial', pad=10)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2)
        ax.tick_params(axis='both', which='major', length=8, width=2, labelsize=14)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily('Arial')
        subplot_idx += 1
    
    # 4. Combined Plot
    ax = axes[subplot_idx]
    ax.plot(signal_pos, raw_sig, color='#0055CC', linewidth=2.5, label='Raw Signal', zorder=2)
    if has_expected:
        valid_mask = ~pd.isna(expected_sig)
        ax.plot(signal_pos[valid_mask], expected_sig[valid_mask], 
                color='#CC8F1C', linewidth=2.5, label='Expected Signal', zorder=2)
    if has_diff:
        valid_mask = ~pd.isna(diff_sig)
        ax.plot(signal_pos[valid_mask], diff_sig[valid_mask], 
                color='#CC0000', linewidth=2.5, label='Signal Difference', zorder=2, alpha=0.7)
    ax.set_xlim(signal_pos.min(), signal_pos.max())
    ax.set_ylim(y_min, y_max)
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        x_range = signal_pos.max() - signal_pos.min()
        y_range = y_max - y_min
        if x_range > 0 and y_range > 0:
            ax.set_aspect(x_range / y_range)
    ax.set_xlabel('Signal Position', fontsize=16, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel('Signal Value', fontsize=16, fontweight='bold', fontfamily='Arial')
    ax.set_title(f'Combined Signal Features - Read {read_id[:8]}...', 
                fontsize=14, fontweight='bold', fontfamily='Arial', pad=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
    ax.tick_params(axis='both', which='major', length=8, width=2, labelsize=14)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
        label.set_fontfamily('Arial')
    legend = ax.legend(fontsize=12, frameon=True, loc='best', 
                      edgecolor='black', framealpha=1.0)
    for text in legend.get_texts():
        text.set_fontweight('bold')
        text.set_fontfamily('Arial')
    
    # Add overall title
    fig.suptitle(f'Signal Features Analysis - Read {read_id[:8]}...', 
                fontsize=16, fontweight='bold', fontfamily='Arial', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])  # Leave space for suptitle
    plt.savefig(f'{output_path}_all_signals.pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Extract training features from chunk files and create plots/CSV'
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Path to input chunk file (.npz)')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='Output directory for plots and CSV')
    parser.add_argument('-r', '--read-idx', type=int, default=None,
                        help='Specific read index to process (default: process first read)')
    parser.add_argument('-n', '--num-reads', type=int, default=1,
                        help='Number of reads to process (default: 1)')
    parser.add_argument('--read-id', type=str, default=None,
                        help='Process read by ID instead of index')
    
    args = parser.parse_args()
    
    # Load chunk file
    print(f"Loading chunk file: {args.input}")
    data = np.load(args.input, allow_pickle=True)
    
    print(f"Available keys: {data.files}")
    print(f"Total reads: {len(data['read_ids'])}")
    
    # Determine which reads to process
    read_indices = []
    
    if args.read_id:
        # Find read by ID
        read_ids = data['read_ids']
        matching = np.where(read_ids == args.read_id)[0]
        if len(matching) == 0:
            print(f"Error: Read ID '{args.read_id}' not found")
            return
        read_indices = [matching[0]]
    elif args.read_idx is not None:
        read_indices = [args.read_idx]
    else:
        # Process first N reads
        read_indices = list(range(min(args.num_reads, len(data['read_ids']))))
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Process each read
    all_dfs = []
    for read_idx in read_indices:
        if read_idx >= len(data['read_ids']):
            print(f"Warning: Read index {read_idx} out of range. Skipping.")
            continue
        
        read_id = data['read_ids'][read_idx]
        print(f"\nProcessing read {read_idx}: {read_id}")
        
        # Extract features
        df = extract_training_features(data, read_idx)
        all_dfs.append(df)
        
        # Create plots
        output_base = os.path.join(args.output, f'read_{read_idx}_{read_id[:8]}')
        plot_signal_features(df, output_base, read_id)
        print(f"Plots saved to {args.output}")
    
    # Combine all DataFrames and save CSV
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        csv_path = os.path.join(args.output, 'training_features.csv')
        combined_df.to_csv(csv_path, index=False)
        print(f"\nCSV saved to: {csv_path}")
        print(f"Total rows: {len(combined_df)}")
        print(f"Columns: {', '.join(combined_df.columns)}")
    else:
        print("No data extracted.")


if __name__ == '__main__':
    main()

