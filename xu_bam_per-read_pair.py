"""
xu_bam_per-read_pair.py
Basehugger alignment correction script

This script adds alignment metadata to per-read inference outputs, and adjusts
the analyzed position (`read_focus_base`) using soft clipping and reference
start position. Optionally filters out reads containing indels.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/2026
"""

# imports 
import pysam
import pandas as pd
import re
import os
import sys
import time
import argparse
from tqdm import tqdm
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

from lib.xu_helper_scripts.xu_dynamic_parameter_utils import setup_parameter_overrides
from xu_hyperparams import filter_indels  # user-defined toggle for filtering indels
try:
    from xu_hyperparams import filter_focus_indels
except ImportError:
    filter_focus_indels = False  # Default to False if not defined

#progress bar for pandas operations
tqdm.pandas()

def get_primary_alignments(bam_file):
    """
    Extracts primary alignments from a BAM file, including reference lengths.
    Returns a dictionary: {read_id: {alignment fields...}}
    """
    pysam.set_verbosity(0)
    try:
        bam = pysam.AlignmentFile(bam_file, "rb")
    except FileNotFoundError:
        raise FileNotFoundError(f"BAM file {bam_file} does not exist.")
    except ValueError:
        raise ValueError(f"Unable to parse the BAM file {bam_file}.")

    read_to_info = {}
    for read in bam:
        if not read.is_secondary and not read.is_supplementary:
            read_id = read.query_name
            ref_name = bam.get_reference_name(read.reference_id)
            read_to_info[read_id] = {
                'reference_sequence': ref_name,
                'cigar_string': read.cigarstring,
                'basecalled_sequence': read.query_sequence,
                'q_score': read.query_qualities,
                'ref_start_pos': read.reference_start,
                'flag': read.flag,
                'reference_length': bam.lengths[read.reference_id]
            }

    bam.close()
    pysam.set_verbosity(1)
    return read_to_info


def adjust_focus_base(row):
    cigar = row['cigar_string']
    focus_base = row['read_focus_base']
    flag = row['flag']

    if pd.isna(cigar) or pd.isna(focus_base) or pd.isna(flag):
        return focus_base

    start_clip = 0
    end_clip = 0

    start_match = re.match(r'^(\d+)S', cigar)
    if start_match:
        start_clip = int(start_match.group(1))

    end_match = re.search(r'(\d+)S$', cigar)
    if end_match:
        end_clip = int(end_match.group(1))

    if not (flag & 16):
        return focus_base - start_clip
    else:
        return focus_base - end_clip


def adjust_for_ref_start_pos(row):
    focus_base = row['read_focus_base']
    ref_start_pos = row['ref_start_pos']
    if pd.notna(focus_base) and pd.notna(ref_start_pos) and ref_start_pos > 0:
        return focus_base + ref_start_pos
    return focus_base


def parse_cigar_to_indel_positions(cigar_string, flag):
    """
    Parse CIGAR string to find query positions (0-indexed) that have indels.
    
    Returns a set of query indices where:
    - Insertion (I): all query positions covered by the insertion
    - Deletion (D): the query position at the boundary where deletion occurs
    
    Soft-clipped (S) regions are accounted for but not marked as indel positions.
    """
    if pd.isna(cigar_string):
        return set()
    
    indel_positions = set()
    query_idx = 0
    
    # Parse CIGAR string: e.g., "5S10M2I8M3D5M2S"
    cigar_ops = re.findall(r'(\d+)([MIDNSHPX=])', cigar_string)
    
    for length_str, op in cigar_ops:
        length = int(length_str)
        
        if op == 'M' or op == '=' or op == 'X':  # Match/Mismatch
            query_idx += length
        elif op == 'I':  # Insertion
            # Mark all inserted query bases as indel positions
            for k in range(length):
                indel_positions.add(query_idx + k)
            query_idx += length
        elif op == 'D':  # Deletion
            # Mark the boundary at current query index as deletion
            indel_positions.add(query_idx)
            # Deletion does not consume query bases
        elif op == 'S':  # Soft clip
            # Soft clip consumes query but is not an alignment indel; skip marking
            query_idx += length
        elif op == 'H' or op == 'P' or op == 'N':  # Hard clip, Padding, Skipped region
            # Do not consume query
            continue
    
    return indel_positions


def ref_to_query_coord(ref_pos, ref_start_pos, cigar_string):
    """
    Convert reference coordinate to query coordinate by parsing CIGAR string.
    Accounts for deletions (which skip reference bases) and insertions (which skip query bases).
    
    Parameters:
    - ref_pos: Reference position (0-indexed)
    - ref_start_pos: Reference start position of the alignment
    - cigar_string: CIGAR string
    
    Returns:
    - Query position (0-indexed), or None if ref_pos is outside alignment
    """
    if pd.isna(cigar_string) or pd.isna(ref_pos) or pd.isna(ref_start_pos):
        return None
    
    # Calculate relative reference position within the alignment
    ref_pos_in_aln = ref_pos - ref_start_pos
    
    if ref_pos_in_aln < 0:
        return None  # Before alignment start
    
    query_idx = 0
    ref_idx = 0
    
    # Parse CIGAR string
    cigar_ops = re.findall(r'(\d+)([MIDNSHPX=])', cigar_string)
    
    for length_str, op in cigar_ops:
        length = int(length_str)
        
        if op == 'M' or op == '=' or op == 'X':  # Match/Mismatch - consumes both
            # Check if our target ref position is in this block
            if ref_idx <= ref_pos_in_aln < ref_idx + length:
                # Target is in this match block
                offset = ref_pos_in_aln - ref_idx
                return query_idx + offset
            query_idx += length
            ref_idx += length
        elif op == 'I':  # Insertion - consumes query only
            query_idx += length
        elif op == 'D':  # Deletion - consumes reference only
            # Check if our target ref position is in this deletion
            if ref_idx <= ref_pos_in_aln < ref_idx + length:
                # Target is in deletion - return the query position before deletion
                return query_idx
            ref_idx += length
        elif op == 'S':  # Soft clip - consumes query only
            query_idx += length
        elif op == 'H' or op == 'P' or op == 'N':  # Hard clip, Padding, Skipped region
            if op == 'N':  # Skipped region (splice) - consumes reference only
                if ref_idx <= ref_pos_in_aln < ref_idx + length:
                    return None  # In skipped region
                ref_idx += length
            # H and P don't consume either
            continue
    
    # If we get here, ref_pos is beyond the alignment
    return None


def has_indel_in_focus_region(row, focus_positions_by_read, indel_window=0):
    """
    Check if any focus position (or positions within window) for this read has an indel.
    
    Parameters:
    - row: DataFrame row with 'read_id', 'cigar_string', 'flag', 'read_focus_base'
    - focus_positions_by_read: dict mapping read_id to list of focus positions (query coordinates)
    - indel_window: window size around focus positions to check (default 0 = exact match only)
    
    Returns True if indel found in focus region, False otherwise.
    """
    read_id = row['read_id']
    cigar_string = row['cigar_string']
    
    if pd.isna(cigar_string) or read_id not in focus_positions_by_read:
        return False
    
    # Get indel positions from CIGAR
    indel_positions = parse_cigar_to_indel_positions(cigar_string, row.get('flag', 0))
    
    if not indel_positions:
        return False
    
    # Get focus positions for this read (already in query coordinates)
    focus_positions = focus_positions_by_read[read_id]
    
    # Check if any focus position (or within window) has an indel
    for focus_pos in focus_positions:
        if indel_window == 0:
            # Exact match only
            if focus_pos in indel_positions:
                return True
        else:
            # Check window around focus position
            for q in range(focus_pos - indel_window, focus_pos + indel_window + 1):
                if q >= 0 and q in indel_positions:
                    return True
    
    return False


def add_per_read_mapping(
    primary_alignments,
    per_read_modifications,
    output_file,
    bc_anchor,
    filter_indels=False,
    filter_focus_indels_enabled=None,
):
    """
    Merges alignment metadata into per-read TSV and adjusts read_focus_base
    using soft clipping and reference position.
    """
    # Load per-read Remora TSV
    t0 = time.time()
    df = pd.read_csv(per_read_modifications, delimiter='\t')
    t1 = time.time()
    print(f"Basehugger [TIME] - Loaded per-read file in {t1 - t0:.2f} seconds")

    # Convert alignment dictionary to DataFrame and merge
    print("Basehugger [STATUS] - Merging BAM metadata with per-read file")
    t2 = time.time()
    primary_df = pd.DataFrame.from_dict(primary_alignments, orient='index')
    primary_df.index.name = 'read_id'
    primary_df.reset_index(inplace=True)
    df = df.merge(primary_df, how='left', on='read_id')
    t3 = time.time()
    print(f"Basehugger [TIME] - BAM metadata merge took {t3 - t2:.2f} seconds")

    missing = df['reference_sequence'].isna().sum()
    if missing > 0:
        print(f"Basehugger [WARNING] - {missing} read_ids had no match in BAM file")

    # Filter indels if specified
    if filter_indels:
        print("Basehugger [STATUS] - Filtering reads with insertions or deletions")
        t_indel_start = time.time()
        before = df['read_id'].nunique()
        df = df[~df['cigar_string'].str.contains(r'[ID]', na=False)] 
        after = df['read_id'].nunique()
        t_indel_end = time.time()
        print(f"Basehugger [INFO] - Removed {before - after} reads containing indels")
        print(f"Basehugger [TIME] - Indel filtering took {t_indel_end - t_indel_start:.2f} seconds")

    if filter_focus_indels_enabled is None:
        filter_focus_indels_enabled = filter_focus_indels

    if filter_focus_indels_enabled:
        print("Basehugger [STATUS] - Filtering reads with insertions or deletions in focus regions")
        t_indel_start = time.time()
        before = df['read_id'].nunique()
        
        # Build dictionary of focus positions by read_id
        # Convert focus positions to query coordinates (accounting for ref_start_pos and soft clipping)
        print("Basehugger [STATUS] - Building focus positions index")
        focus_positions_by_read = {}
        for read_id, group in df.groupby('read_id'):
            focus_positions = []
            # Get ref_start_pos and CIGAR info from first row (same for all rows of same read)
            sample_row = group.iloc[0]
            ref_start_pos = sample_row.get('ref_start_pos', 0)
            cigar = sample_row.get('cigar_string', '')
            flag = sample_row.get('flag', 0)
            
            for _, row in group.iterrows():
                if pd.notna(row['read_focus_base']):
                    focus_base = int(row['read_focus_base'])
                    
                    # Convert reference coordinate to query coordinate using CIGAR string
                    # This properly accounts for deletions and insertions in the alignment
                    query_pos = ref_to_query_coord(focus_base, ref_start_pos, cigar)
                    
                    if query_pos is not None:
                        focus_positions.append(query_pos)
                    # If query_pos is None, the focus position is outside the alignment or in a skipped region
                    # Skip it (or could log a warning)
            
            if focus_positions:
                focus_positions_by_read[read_id] = list(set(focus_positions))  # Remove duplicates
        
        # Filter reads that have indels in their focus regions (±1 base window)
        print("Basehugger [STATUS] - Checking indels in focus regions (±1 base window)")
        # Group by read_id and check if any row for that read has indel in focus region
        read_ids_to_keep = set()
        for read_id, group in df.groupby('read_id'):
            # Check the first row (all rows for same read have same CIGAR)
            sample_row = group.iloc[0]
            if not has_indel_in_focus_region(sample_row, focus_positions_by_read, indel_window=1):
                read_ids_to_keep.add(read_id)
        
        df = df[df['read_id'].isin(read_ids_to_keep)]
        
        after = df['read_id'].nunique()
        t_indel_end = time.time()
        print(f"Basehugger [INFO] - Removed {before - after} reads containing indels in focus regions")
        if before > 0:
            print(f"Basehugger [INFO] - Reads kept: {after} / {before} ({after/before*100:.2f}%)")
        else:
            print(f"Basehugger [INFO] - Reads kept: {after} / {before}")
        print(f"Basehugger [TIME] - Focus region indel filtering took {t_indel_end - t_indel_start:.2f} seconds")


    # Apply correction steps
    if bc_anchor:
        print("Basehugger [STATUS] - Adjusting read_focus_base for soft clipping")
        t_clip_start = time.time()
        df['read_focus_base'] = df.progress_apply(adjust_focus_base, axis=1)
        t_clip_end = time.time()
        print(f"Basehugger [TIME] - Soft clipping adjustment took {t_clip_end - t_clip_start:.2f} seconds")

        print("Basehugger [STATUS] - Applying reference start position offset")
        t_ref_start = time.time()
        df['read_focus_base'] = df.progress_apply(adjust_for_ref_start_pos, axis=1)
        t_ref_end = time.time()
        print(f"Basehugger [TIME] - Reference position correction took {t_ref_end - t_ref_start:.2f} seconds")

        df.sort_values(by=['read_id', 'read_focus_base'], inplace=True)

    # Write output
    print(f"Basehugger [STATUS] - Writing output to {output_file}")
    t_write_start = time.time()
    df.to_csv(output_file, sep='\t', index=False)
    t_write_end = time.time()
    print(f"Basehugger [TIME] - Output write took {t_write_end - t_write_start:.2f} seconds")

    return output_file

def resolve_indel_filter_mode(mode):
    """Resolve a CLI mode to per-invocation filter booleans.

    ``config`` preserves the values imported from xu_hyperparams.py.  The
    remaining modes override those values for this process only.
    """
    if mode == 'config':
        return bool(filter_indels), bool(filter_focus_indels)
    if mode == 'global':
        return True, False
    if mode == 'focus':
        return False, True
    if mode == 'none':
        return False, False
    if mode == 'both':
        return True, True
    raise ValueError(f"Unknown indel filter mode: {mode}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Pair per-read predictions with BAM alignment metadata."
    )
    parser.add_argument('per_read_tsv')
    parser.add_argument('bam_file')
    parser.add_argument('output_file')
    parser.add_argument(
        '--indel-filter-mode',
        choices=('config', 'global', 'focus', 'none', 'both'),
        default='config',
        help=("Indel filtering for this invocation. 'config' (default) uses "
              "xu_hyperparams.py; other values override it without editing config."),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    global_indels, focus_indels = resolve_indel_filter_mode(args.indel_filter_mode)

    print(
        "Basehugger [INFO] - Indel filter mode: "
        f"{args.indel_filter_mode} (global={global_indels}, focus={focus_indels})"
    )

    print("Basehugger [STATUS] - Extracting primary alignments from BAM file")
    basecall_info = get_primary_alignments(args.bam_file)

    print("Basehugger [STATUS] - Processing and correcting per-read TSV")
    updated_per_read = add_per_read_mapping(
        basecall_info,
        args.per_read_tsv,
        args.output_file,
        bc_anchor=True,
        filter_indels=global_indels,
        filter_focus_indels_enabled=focus_indels,
    )


if __name__ == "__main__":
    main()
