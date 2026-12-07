
"""
xu_realign.py

Filters per-read basecall TSV data to valid reads, splits class probabilities
into per-class columns, normalizes read_focus_base positions (using common_range
or per_read_fixed mode), and writes the normalized per-read TSV.

CLI arguments:
- `input_file`: Path to input per-read TSV file (positional)
- `output_file`: Path to output normalized TSV file (positional)
- `bed_file`: Optional BED file defining the focus interval (positional)
- `--normalization-mode`: `common_range` (default) or `per_read_fixed`
- `--expected-position-count`, `--position-origin`, `--expected-x-position`,
  `--x-class-index`, `--skip-x-anchor-validation` (for `per_read_fixed` mode)

By: J R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/2026
"""

# imports
import pandas as pd
import sys
import os
import argparse
from pathlib import Path

# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

# If needed, your parameters:
# from xu_hyperparams import *
from lib.xu_helper_scripts.xu_dynamic_parameter_utils import setup_parameter_overrides  
########################################################################

def load_data(file_path):
    """
    Load the TSV file into a DataFrame.
    
    Parameters:
    - file_path: str, the path to the input TSV file
    
    Returns:
    - df: pandas DataFrame, the loaded data
    """
    return pd.read_csv(file_path, sep='\t')

def tally_unique_read_positions(df):
    """
    Tally the count of unique 'read_focus_base' positions for each 'read_id'.
    
    Parameters:
    - df: pandas DataFrame, the input data
    
    Returns:
    - tally_counts: pandas Series, counts of unique positions (value_counts of unique counts per read)
    
    This function does NOT filter, it only summarizes how many unique positions each read covers.
    """
    unique_counts = df.groupby('read_id')['read_focus_base'].nunique()
    print(f"[INFO] Example unique position counts per read_id: {unique_counts.head().to_dict()}")
    tally_counts = unique_counts.value_counts()
    print(f"[INFO] Distribution of unique position counts (number of reads with each count):\n{tally_counts.sort_index()}")
    return tally_counts

def generate_focus_base_distribution_log(df, output_file):
    """
    Generate a detailed TSV log file with per-read focus base distribution information.
    
    Parameters:
    - df: pandas DataFrame, the input data
    - output_file: str, path to the main output file (log will be saved in same directory)
    
    Returns:
    - None (saves a TSV file)
    
    The log file contains:
    - Tally_Count: number of unique focus base positions per read
    - Read_ID: the read identifier
    - Focus_Base_List: sorted list of unique focus base positions for that read
    - Min_Focus_Base: minimum focus base value
    - Max_Focus_Base: maximum focus base value
    - Range_Span: max - min + 1 (actual range span)
    - cigar_string: CIGAR string (if available in input)
    - ref_start_pos: reference start position (if available in input)
    """
    # Check which optional columns are available
    has_cigar = 'cigar_string' in df.columns
    has_ref_start = 'ref_start_pos' in df.columns
    
    # Group by read_id and collect information
    log_data = []
    
    for read_id, group in df.groupby('read_id'):
        focus_bases = sorted(group['read_focus_base'].unique())
        tally_count = len(focus_bases)
        min_base = focus_bases[0]
        max_base = focus_bases[-1]
        range_span = max_base - min_base + 1
        
        # Convert list to comma-separated string for TSV
        focus_base_list_str = ','.join(map(str, focus_bases))
        
        # Build log entry with base columns
        log_entry = {
            'Tally_Count': tally_count,
            'Read_ID': read_id,
            'Focus_Base_List': focus_base_list_str,
            'Min_Focus_Base': min_base,
            'Max_Focus_Base': max_base,
            'Range_Span': range_span
        }
        
        # Add optional columns if available (take first value since they should be constant per read_id)
        if has_cigar:
            log_entry['cigar_string'] = group['cigar_string'].iloc[0] if not group['cigar_string'].isna().all() else None
        if has_ref_start:
            log_entry['ref_start_pos'] = group['ref_start_pos'].iloc[0] if not group['ref_start_pos'].isna().all() else None
        
        log_data.append(log_entry)
    
    # Create DataFrame and sort by Tally_Count for easier inspection
    log_df = pd.DataFrame(log_data)
    log_df = log_df.sort_values(['Tally_Count', 'Read_ID'], ascending=[False, True])
    
    # Determine output directory and create log file path
    output_path = Path(output_file)
    log_file = output_path.parent / 'focus_base_distribution_logs.tsv'
    
    # Save to TSV
    log_df.to_csv(log_file, sep='\t', index=False)
    print(f"[INFO] Focus base distribution log saved to: {log_file}")
    print(f"[INFO] Log contains {len(log_df)} reads")
    if has_cigar or has_ref_start:
        optional_cols = []
        if has_cigar:
            optional_cols.append('cigar_string')
        if has_ref_start:
            optional_cols.append('ref_start_pos')
        print(f"[INFO] Log includes optional columns: {', '.join(optional_cols)}")

def detect_focus_range(tally_counts):
    """
    Detect the focus range based on the most frequent unique count.
    
    Parameters:
    - tally_counts: pandas Series, counts of unique positions (from tally_unique_read_positions)
    
    Returns:
    - focus_range: int, the most frequent unique count
    
    This value is used to filter reads to those with the most common number of unique positions.
    """
    focus_range = tally_counts.idxmax()
    print(f"[INFO] Most common unique position count (focus_range) to be used for filtering: {focus_range}")
    return focus_range

def bed_interval_length(bed_path):
    """
    Compute the length of a single BED interval from a BED file.

    BED format is 0-based, half-open:
      - start is inclusive
      - end is exclusive

    Length = end - start

    Assumes the BED file contains exactly one valid entry.
    Ignores empty lines and comment lines starting with '#'.
    """

    bed_path = Path(bed_path)

    with bed_path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            fields = line.split()
            if len(fields) < 3:
                raise ValueError("BED entry must have at least 3 columns")

            start = int(fields[1])
            end = int(fields[2])

            if end < start:
                raise ValueError("BED end coordinate must be >= start")

            focus_range = end-start
            print(f'[Info] Extracted range from bed file = {focus_range}')
            return focus_range

    raise ValueError("No valid BED entry found in file")

def filter_valid_reads(df, focus_range):
    """
    Filter out read_ids that do not have exactly 'focus_range' unique 'read_focus_base' values.
    
    Parameters:
    - df: pandas DataFrame, the input data
    - focus_range: int, the target number of unique positions
    
    Returns:
    - df_filtered: pandas DataFrame, the filtered data
    
    This is a COUNT-based filter: only reads with exactly focus_range unique positions are kept.
    """
    read_focus_base_counts = df.groupby('read_id')['read_focus_base'].nunique()
    valid_read_ids = read_focus_base_counts[read_focus_base_counts == focus_range].index
    before = df['read_id'].nunique()
    df_filtered = df[df['read_id'].isin(valid_read_ids)]
    after = df_filtered['read_id'].nunique()
    print(f"[INFO] Filtering reads by unique position count: kept {after} of {before} reads (count == {focus_range})")
    return df_filtered

def split_class_probs(df):
    """
    Split the comma-separated 'class_probs' string into dynamically generated 
    'prob_n' columns (e.g., prob_0, prob_1, prob_2, ...).

    Example:
      If 'class_probs' has 5 values like "0.12,0.01,0.55,0.32,0.00", 
      we create columns prob_0, prob_1, prob_2, prob_3, prob_4.

    Parameters:
    - df: pandas DataFrame, the input data with a 'class_probs' column

    Returns:
    - df: pandas DataFrame, with new 'prob_n' columns appended.
    """
    df = df.copy()
    
    # Split 'class_probs' on commas. Each row might produce N columns of float values
    prob_df = df['class_probs'].str.split(',', expand=True).astype(float)
    # Rename the columns to prob_0, prob_1, prob_2, ...
    prob_df.columns = [f'prob_{i}' for i in range(prob_df.shape[1])]

    # Join these new columns to the original DataFrame
    df = pd.concat([df.drop(columns=['class_probs']), prob_df], axis=1)
    return df

def normalize_read_focus_base(df):
    """
    Normalize 'read_focus_base' for each 'read_id', then filter out read_ids that
    do not fall within the most common range of bases analyzed.
    
    Parameters:
    - df: pandas DataFrame, the input data
    
    Returns:
    - df_filtered: pandas DataFrame, the data with normalized 'read_focus_base' 
                   and filtered read_ids
    
    This is a RANGE-based filter: only reads whose (min, max) range matches the most common (min, max) are kept.
    """
    df = df.copy()
    # Normalize so each read starts at 1
    df['normalized_read_focus_base'] = df.groupby('read_id')['read_focus_base'].transform(lambda x: x - x.min() + 1)
    # Calculate min and max for each read
    ranges = df.groupby('read_id')['read_focus_base'].agg(['min', 'max'])
    # Count frequency of each (min, max) pair
    range_counts = ranges.value_counts().reset_index(name='count')
    # Find the most common (min, max) range
    most_common_range = range_counts.loc[range_counts['count'].idxmax(), ['min', 'max']]
    min_val = most_common_range['min']
    max_val = most_common_range['max']
    valid_read_ids = ranges[(ranges['min'] == min_val) & (ranges['max'] == max_val)].index
    before = df['read_id'].nunique()
    df_filtered = df[df['read_id'].isin(valid_read_ids)]
    after = df_filtered['read_id'].nunique()
    print(f"[INFO] Filtering reads by (min, max) range: kept {after} of {before} reads (range == ({min_val}, {max_val}))")
    print(f"[INFO] Example normalized positions after range filtering:\n{df_filtered[['read_id', 'read_focus_base', 'normalized_read_focus_base']].head()}")
    return df_filtered


def normalize_per_read_fixed(
    df,
    expected_position_count=41,
    position_origin=0,
    expected_x_position=20,
    x_class_index=4,
    output_file=None,
):
    """Normalize each read independently by the rank of its focus positions.

    Unlike :func:`normalize_read_focus_base`, this mode never compares raw
    ``(min, max)`` coordinates between different reads.  It is intended for
    matched-range datasets where every valid read contributes the same fixed
    number of ordered positions but those positions may come from unrelated
    reference coordinates.
    """
    df = df.copy()
    per_read = df.groupby('read_id')['read_focus_base'].agg(
        unique_count='nunique', min_focus='min', max_focus='max'
    )
    per_read['range_span'] = per_read['max_focus'] - per_read['min_focus'] + 1
    per_read['valid_count'] = per_read['unique_count'] == expected_position_count

    valid_ids = per_read.index[per_read['valid_count']]
    before = df['read_id'].nunique()
    df = df[df['read_id'].isin(valid_ids)].copy()
    print(
        "[INFO] Fixed per-read normalization count check: kept "
        f"{len(valid_ids)} of {before} reads (unique positions == {expected_position_count})"
    )

    if df.empty:
        raise ValueError(
            f"No reads have exactly {expected_position_count} unique focus positions."
        )

    # Dense rank is stable for arbitrary raw coordinate origins and yields the
    # requested zero- or one-based position range.
    df['normalized_read_focus_base'] = (
        df.groupby('read_id')['read_focus_base'].rank(method='dense').astype(int)
        - 1
        + position_origin
    )

    expected_end = position_origin + expected_position_count - 1
    observed_bounds = df.groupby('read_id')['normalized_read_focus_base'].agg(['min', 'max'])
    valid_bounds = observed_bounds[
        (observed_bounds['min'] == position_origin)
        & (observed_bounds['max'] == expected_end)
    ].index
    df = df[df['read_id'].isin(valid_bounds)].copy()

    per_read['valid_x_anchor'] = False
    if expected_x_position is not None:
        if 'label' not in df.columns:
            raise ValueError(
                "--expected-x-position requires a 'label' column in the input TSV."
            )
        x_rows = df[df['label'] == x_class_index]
        x_summary = x_rows.groupby('read_id')['normalized_read_focus_base'].agg(
            x_count='size', x_position='first'
        )
        valid_x_ids = x_summary[
            (x_summary['x_count'] == 1)
            & (x_summary['x_position'] == expected_x_position)
        ].index
        before_anchor = df['read_id'].nunique()
        df = df[df['read_id'].isin(valid_x_ids)].copy()
        per_read.loc[per_read.index.intersection(valid_x_ids), 'valid_x_anchor'] = True
        print(
            "[INFO] Fixed per-read X-anchor check: kept "
            f"{len(valid_x_ids)} of {before_anchor} reads "
            f"(one label {x_class_index} at normalized position {expected_x_position})"
        )
        if df.empty:
            raise ValueError(
                "No reads passed the expected XNA anchor validation "
                f"(class {x_class_index} at position {expected_x_position})."
            )
    else:
        per_read.loc[per_read.index.intersection(valid_bounds), 'valid_x_anchor'] = True

    if output_file:
        validation_path = Path(output_file).parent / 'fixed_normalization_validation.tsv'
        per_read.reset_index().to_csv(validation_path, sep='\t', index=False)
        print(f"[INFO] Fixed-normalization validation log saved to: {validation_path}")

    print(
        f"[INFO] Fixed per-read normalized range: {position_origin} to {expected_end}; "
        f"final reads: {df['read_id'].nunique()}"
    )
    return df


def normalize_to_common_focus_range(df):
    """
    Normalize 'read_focus_base' using the most common (min, max) range across all read_ids.
    Rows outside this common range are removed. 

    Parameters:
    - df: pandas DataFrame, the input data

    Returns:
    - df_filtered: pandas DataFrame, normalized and filtered to the common range
    """
    df = df.copy()

    # Step 1: Get (min, max) range for each read_id
    ranges = df.groupby('read_id')['read_focus_base'].agg(['min', 'max'])

    # Step 2: Find the most common (min, max) range
    range_counts = ranges.value_counts().reset_index(name='count')
    most_common_range = range_counts.loc[range_counts['count'].idxmax(), ['min', 'max']]
    common_min = most_common_range['min']
    common_max = most_common_range['max']

    # Step 3: Filter rows within the common range
    df_filtered = df[(df['read_focus_base'] >= common_min) & (df['read_focus_base'] <= common_max)].copy()

    # Step 4: Normalize read_focus_base to start at 1
    df_filtered.loc[:, 'normalized_read_focus_base'] = df_filtered['read_focus_base'] - common_min + 1

    # Step 5: Print count of observations per normalized position
    pos_counts = df_filtered['normalized_read_focus_base'].value_counts().sort_index()
    pd.set_option('display.max_rows', None)
    print(pos_counts)
    pd.reset_option('display.max_rows')
    return df_filtered



def save_data(df, output_file):
    """
    Save the DataFrame to a TSV file.
    
    Parameters:
    - df: pandas DataFrame, the data to be saved
    - output_file: str, the path to save the file
    
    Returns:
    - None
    """
    df.to_csv(output_file, sep='\t', index=False)
    print(f"Basehugger [STATUS] - Position normalization complete - per-read results saved to {output_file}")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Normalize per-read focus positions.")
    parser.add_argument('input_file')
    parser.add_argument('output_file')
    # Preserve the historical optional third positional BED argument.
    parser.add_argument('bed_file', nargs='?', default=None)
    parser.add_argument(
        '--normalization-mode',
        choices=('common_range', 'per_read_fixed'),
        default='common_range',
        help="Normalization algorithm; default preserves historical behavior.",
    )
    parser.add_argument('--expected-position-count', type=int, default=41)
    parser.add_argument('--position-origin', type=int, default=0)
    parser.add_argument('--expected-x-position', type=int, default=20)
    parser.add_argument('--x-class-index', type=int, default=4)
    parser.add_argument(
        '--skip-x-anchor-validation',
        action='store_true',
        help="Do not require one X-class label at --expected-x-position.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """
    Main function to orchestrate the data processing steps.
    """
    # Load input/output paths
    args = parse_args(argv)
    input_file = args.input_file
    output_file = args.output_file
    bed_file = args.bed_file
    print("Input file:", input_file)
    print("Output file:", output_file)
    print("Normalization mode:", args.normalization_mode)

    # 1. Load the input data
    df = load_data(input_file)

    if args.normalization_mode == 'per_read_fixed' and bed_file:
        raise ValueError("A BED interval cannot be combined with per_read_fixed normalization.")

    if args.normalization_mode == 'per_read_fixed':
        tally_counts = tally_unique_read_positions(df)
        print(f'Tally of unique positions: {tally_counts}')
        print(f'Number of unique reads prior to filtering: {df["read_id"].nunique()}')
        generate_focus_base_distribution_log(df, output_file)
        # Keep all reads until normalize_per_read_fixed builds its validation
        # table, so rejected reads remain visible in the audit log.
        df_filtered = split_class_probs(df)
        df_filtered = normalize_per_read_fixed(
            df_filtered,
            expected_position_count=args.expected_position_count,
            position_origin=args.position_origin,
            expected_x_position=(
                None if args.skip_x_anchor_validation else args.expected_x_position
            ),
            x_class_index=args.x_class_index,
            output_file=output_file,
        )
        save_data(df_filtered, output_file)
        return

    # Historical common-range behavior follows unchanged below.
    #Conditional for two methods to find analyzed positions
    if bed_file:
        focus_range = bed_interval_length(bed_file)
    else:
        # 2. Tally unique read positions
        tally_counts = tally_unique_read_positions(df)
        print(f'Tally of unique positions: {tally_counts}')
        print(f'Number of unique reads prior to filtering: {df["read_id"].nunique()}')

        # 2a. Generate focus base distribution log
        generate_focus_base_distribution_log(df, output_file)

        # 3. Detect the focus range
        focus_range = detect_focus_range(tally_counts)
    print(f'Using focus range {focus_range}')

    # 4. Filter the data based on focus range
    df_filtered = filter_valid_reads(df, focus_range)

    # 5. Split 'class_probs' into multiple 'prob_n' columns
    df_filtered = split_class_probs(df_filtered)

    # 6. Normalize 'read_focus_base'
    df_filtered = normalize_read_focus_base(df_filtered)
    #df_filtered = normalize_to_common_focus_range(df_filtered)

    # 7. Save the processed data to a TSV file
    save_data(df_filtered, output_file)

    # Optionally, re-tally the counts after filtering (for debugging)
    # final_tally_counts = tally_unique_read_positions(df_filtered)
    # print(final_tally_counts)

if __name__ == "__main__":
    main()
