"""
xu_bed_gen.py

Generates BED files for basehugger chunk generation.

CLI arguments:
- `--fasta` / `-f`: Input FASTA file
- `--output` / `-o`: Output BED file
- `--range` / `-r`: Window range around target position
- `--shift`: Optional position shift

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import argparse
import json
import os
import sys
from Bio import SeqIO

# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

# xr_* helpers live in lib/xr_scripts/
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'xr_scripts'))

from xu_tools import fetch_xna_pos, xna_base_rc
from xu_hyperparams import xna_base_pairs, default_strand
from xr_fasta2x_rc import convert_fasta_to_xfasta

def generate_output_paths(output_dir, xna_base):
    """
    Generate standardized output file paths for downstream scripts.
    
    Parameters:
    output_dir (str): Base output directory
    xna_base (str): XNA base being processed
    
    Returns:
    dict: Dictionary with standardized file paths
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    paths = {
        'xfasta_file': os.path.join(output_dir, f"xfasta.fasta"),
        'bed_file': os.path.join(output_dir, f"{xna_base}_bed.bed"),
        'rc_fasta_file': os.path.join(output_dir, f"xfasta_rc.fasta"),
        'ref_lengths_file': os.path.join(output_dir, f"ref_lengths.json"),
        'output_summary': os.path.join(output_dir, f"bed_gen_summary.json")
    }
    
    return paths

#check fasta file if XNAs are present in the sequences 
def check_fasta(fasta_file, xna_base_pairs):
    """
    check_fasta looks at the inputted FASTA file and checks for the presence of 
    XNAs based on the list provided in xna_base_pairs. Each pair represents
    a non-standard base, and the function returns True if any XNA is found in the sequences.

    Parameters:
    fasta_file (str): Path to the input FASTA file.
    xna_base_pairs (list of str): List of XNA base pairs, where each pair represents a combination of non-standard nucleobases. from xr_params

    Returns:
    bool: True if an XNA base is found in any of the sequences, False otherwise.
    """
    
    print('Basehugger [STATUS] - Checking inputted fasta file for XNAs')
    print(f'Basehugger [DEBUG] - Looking for XNAs: {xna_base_pairs}')
    
    # Convert the xna_base_pairs to a set of individual XNA characters
    xna_bases = set(''.join(xna_base_pairs))
    print(f'Basehugger [DEBUG] - Individual XNA bases: {xna_bases}')
    
    try:
        # Parse the FASTA file
        with open(fasta_file, "r") as fh:
            for record in SeqIO.parse(fh, "fasta"):
                sequence = set(str(record.seq).upper())  # Convert sequence to a set of unique bases
                print(f'Basehugger [DEBUG] - Sequence {record.id}: unique bases = {sequence}')
                
                # Check if any XNA base is present in the sequence
                intersection = xna_bases.intersection(sequence)
                if intersection:
                    print(f'Basehugger [STATUS] - XNA found in input fasta: {intersection}, performing hardswap')
                    return True  # Return True if there is any intersection (XNA found)
        
        # If no XNA is found after checking all sequences
        print('Basehugger [STATUS] - No XNA found in input fasta, performing all base validation')
        return False
        
    except Exception as e:
        print(f'Basehugger [ERROR] - Error checking FASTA file: {e}')
        return None

#Step 0: FASTA to xFASTA conversion
def xfasta_conversion(fasta_file, ref_dir):
    """
    xfasta_conversion takes an XNA containing FASTA file and generates an 
    xFASTA formatted file by calling the convert_fasta_to_xfasta function
    
    Parameters: 
    fasta_file - file pathway to XNA containing fasta file 
    ref_dir - desired reference/output directory for the xFASTA file 
    
    Returns:
    xfasta_filepath - filepath to generated xFASTA file.
    """
    if os.path.isfile(os.path.expanduser(fasta_file)):
    
        xfasta_filepath = os.path.join(ref_dir, 'x'+os.path.basename(fasta_file))
        # Use the imported function directly for better Databricks compatibility
        convert_fasta_to_xfasta(os.path.expanduser(fasta_file), xfasta_filepath)
        return xfasta_filepath
    else: 
        print('Basehugger  [ERROR] - Reference fasta xna file not file. Please check file exist or file path.')
        sys.exit()

def copy_fasta(ref_fasta, ref_dir):
    """
    Copies the inputted FASTA file to the ref_dir, generates a reverse complement
    version, and returns the file path along with a dictionary of sequence names and lengths.
    
    Parameters:
    ref_fasta (str): Path to the input FASTA file.
    ref_dir (str): Directory where the copied and reverse complement files will be saved.
    
    Returns:
    copied_fasta_path (str): Path to the copied FASTA file.
    ref_lengths (dict): Dictionary where keys are sequence names and values are sequence lengths.
    """
    
    # Ensure the directory exists
    if not os.path.exists(ref_dir):
        os.makedirs(ref_dir)
    
    copied_fasta_path = os.path.join(ref_dir, os.path.basename(ref_fasta))
    rc_fasta_path = os.path.join(ref_dir, 'rc_' + os.path.basename(ref_fasta))
    
    ref_lengths = {}
    
    with open(copied_fasta_path, 'w') as copy_fh, open(rc_fasta_path, 'w') as rc_fh:
        # Parse the input FASTA file and process sequences
        for record in SeqIO.parse(ref_fasta, "fasta"):
            # Write the original sequence
            SeqIO.write(record, copy_fh, "fasta")
            
            # Calculate and store the length of the sequence
            ref_lengths[record.id] = len(record.seq)
            
            # Create reverse complement sequence
            rc_seq = record.seq.reverse_complement()
            rc_record = record
            rc_record.seq = rc_seq
            rc_record.id = record.id + "_rc"  # Append '_rc' to the ID for reverse complement
            
            # Write the reverse complement sequence
            SeqIO.write(rc_record, rc_fh, "fasta")
    
    return copied_fasta_path, ref_lengths

def xfasta_bed_gen(input_fasta, xna_base, sub_base, chunk_range, chunk_shift): 
    """
    bed_gen takes in an xFASTA file, xna base, a base to substitute with the 
    xna base, region for analysis around focus, and shift from focus to generate 
    BED files with the regions to perform Remora chunk generation on both forward 
    and reverse strands.
    
    Case 1: If xFASTA formatted file

    Parameters:
    input_fasta - xFASTA file path 
    xna_base - XNA of interest
    sub_base - base to substitute
    chunk_range - integer +/- around focus to analyze 
    chunk_shift - integer with how many bases to move the focus region
    
    Returns:
    bed_paths - list containing 2 file paths, containing forward and reverse bed path
    bed_file - string for single bed otput 
    """

    if os.stat(input_fasta).st_size == 0: 
        print('Basehugger [ERROR] - Empty xFASTA file generated. Check that XNA bases were present in the sequence of input fasta file.')
        sys.exit()

    else:
        output_bed = os.path.join(os.path.dirname(input_fasta), xna_base+'.bed')
        with open(output_bed, "w") as bed_fh:
            with open(os.path.expanduser(input_fasta), "r") as fo:
                for line in fo: 
                    if 'GAP' not in line.upper(): 
                        if line[0] == '>':
                            header = line[1:].strip()  # Sequence header
                            x_pos_base = fetch_xna_pos(header)  # Fetch XNA positions

                            for x in x_pos_base: 
                                x_base = x[0]  # Base letter
                                x_pos = int(''.join(filter(str.isdigit, x[1])))  # Base position

                                # Write the bed line
                                if x_base == xna_base:
                                #if default_strand == '+':
                                    bed_line = f'{header}\t{x_pos - chunk_range + chunk_shift}\t{x_pos + chunk_range + 1 + chunk_shift}\t{xna_base}\t0\t+\n'
                                    bed_fh.write(bed_line)
                                elif x_base == xna_base_rc(xna_base,xna_base_pairs):
                                #elif default_strand == '-':
                                    bed_line = f"{header}\t{x_pos - chunk_range - chunk_shift}\t{x_pos + chunk_range - chunk_shift + 1}\t{xna_base}\t0\t-\n"
                                    bed_fh.write(bed_line)
                                else: 
                                    print('Basehugger [ERROR] - Default_strand parameter is not set to "+" or "-". Please check lib/xr_params.py')
                                    sys.exit()
        return output_bed

def xfasta_bed_gen_span(input_fasta, xna_base, sub_base, chunk_range, chunk_shift):
    """
    EDITED VERSION OF xfasta_bed_gen TO HANDLE MULTIPLE XNAs OF THE SAME TYPE
    
    Improved version: For each reference sequence, if multiple XNAs of the same type are present,
    create a single BED entry spanning from the first to last XNA (with chunk_range extension).
    Handles both forward and reverse strands.
    """
    if os.stat(input_fasta).st_size == 0:
        print('Basehugger [ERROR] - Empty xFASTA file generated. Check that XNA bases were present in the sequence of input fasta file.')
        sys.exit()
    else:
        output_bed = os.path.join(os.path.dirname(input_fasta), xna_base + '_span.bed')
        with open(output_bed, "w") as bed_fh:
            with open(os.path.expanduser(input_fasta), "r") as fo:
                for line in fo:
                    if 'GAP' not in line.upper():
                        if line[0] == '>':
                            header = line[1:].strip()  # Sequence header
                            x_pos_base = fetch_xna_pos(header)  # Fetch XNA positions

                            # Collect all positions for the specified xna_base and its reverse complement
                            fwd_positions = [int(''.join(filter(str.isdigit, x[1]))) for x in x_pos_base if x[0] == xna_base]
                            rev_positions = [int(''.join(filter(str.isdigit, x[1]))) for x in x_pos_base if x[0] == xna_base_rc(xna_base, xna_base_pairs)]

                            # Forward strand
                            if fwd_positions:
                                start = min(fwd_positions) - chunk_range + chunk_shift
                                end = max(fwd_positions) + chunk_range + 1 + chunk_shift  # BED end is exclusive
                                bed_line = f'{header}\t{start}\t{end}\t{xna_base}\t0\t+\n'
                                bed_fh.write(bed_line)
                            # Reverse strand
                            if rev_positions:
                                start = min(rev_positions) - chunk_range - chunk_shift
                                end = max(rev_positions) + chunk_range + 1 - chunk_shift
                                bed_line = f"{header}\t{start}\t{end}\t{xna_base}\t0\t-\n"
                                bed_fh.write(bed_line)
        return output_bed

def full_read_bed(ref_lengths, xna_base, sub_base, ref_dir, mod_chunk_range=0, mod_chunk_shift=0):
    """
    Generates a single BED file with one line for each reference sequence.

    Parameters:
    ref_lengths (dict): Dictionary with reference names and their lengths.
    xna_base (str): The XNA base of interest.
    sub_base (str): The base to substitute the XNA with.
    ref_dir (str): The directory where the BED file will be saved.
    mod_chunk_range (int, optional): Range around the center for chunking. Defaults to 0.
    mod_chunk_shift (int, optional): Shift applied to the chunk. Defaults to 0.

    Returns:
    bed_file (str): Path to the generated BED file.
    """

    bed_file = os.path.join(ref_dir, f'{xna_base}.bed')

    with open(bed_file, 'w') as bed_fh:
        for ref_name, length in ref_lengths.items():
            read_center = round(length / 2)

            if mod_chunk_range >=0:
                '''
                this shift is going to have a bug on the - strand 
                '''
                if default_strand == '+':
                    bed_line = f"{ref_name}\t{read_center - mod_chunk_range + mod_chunk_shift}\t{read_center + mod_chunk_range + mod_chunk_shift + 1}\t{xna_base}\t0\t{default_strand}\n"
                    bed_fh.write(bed_line)
                elif default_strand == '-':
                    bed_line = f"{ref_name}\t{read_center - mod_chunk_range - mod_chunk_shift}\t{read_center + mod_chunk_range - mod_chunk_shift + 1}\t{xna_base}\t0\t{default_strand}\n"
                    bed_fh.write(bed_line)
                else: 
                    print('Basehugger [ERROR] - Default_strand parameter is not set to "+" or "-". Please check lib/xr_params.py')
                    sys.exit()
            else:
                #Full sequence 
                bed_line = f"{ref_name}\t0\t{length}\t{xna_base}\t{sub_base}\t{default_strand}\n"
                bed_fh.write(bed_line)
    return bed_file
def main():
    parser = argparse.ArgumentParser(description="Generate BED files for basehugger chunk generation")
    parser.add_argument("--input_fasta", "-i", type=str, required=True, help="Input FASTA file")
    parser.add_argument("--output_dir", "-o", type=str, required=True, help="Output directory for generated files")
    parser.add_argument("--xna_base", "-x", type=str, default="X", help="XNA base of interest")
    parser.add_argument("--sub_base", "-s", type=str, default="N", help="Base to substitute")
    parser.add_argument("--chunk_range", "-r", type=int, default=30, help="Chunk range")
    parser.add_argument("--chunk_shift", "-c", type=int, default=0, help="Chunk shift")
    args = parser.parse_args()
    
    # Generate standardized output paths
    output_paths = generate_output_paths(args.output_dir, args.xna_base)
    


    # Check FASTA file for XNA. If found, perform hard swap (method 1). If none found, perform full read inference (method 2) 
    xna_present = check_fasta(args.input_fasta, xna_base_pairs) # xna_base_pairs present in xr_params

    results = {
        'input_fasta': args.input_fasta,
        'output_dir': args.output_dir,
        'xna_base': args.xna_base,
        'sub_base': args.sub_base,
        'chunk_range': args.chunk_range,
        'chunk_shift': args.chunk_shift,
        'xna_present': xna_present,
        'generated_files': {}
    }
    
    if xna_present is True:
        # Method 1 - XNA hardswap
        print("Using Method 1: XNA hardswap")
        # xFASTA generation
        fasta_file = xfasta_conversion(args.input_fasta, args.output_dir)
        # Generate BED file
        #bed_file = xfasta_bed_gen(fasta_file, args.xna_base, args.sub_base, args.chunk_range, args.chunk_shift)
        bed_file = xfasta_bed_gen_span(fasta_file, args.xna_base, args.sub_base, args.chunk_range, args.chunk_shift)
        results['generated_files'] = {
            'xfasta_file': fasta_file,
            'bed_file': bed_file,
            'method': 'xfasta_hardswap'
        }
        print(f"BED file generated: {bed_file}")
    elif xna_present is False:
        # Method 2 - Full reference analysis
        print("Using Method 2: Full reference analysis")
        fasta_file, ref_lengths = copy_fasta(args.input_fasta, args.output_dir)
        # Generate full read BED file
        bed_file = full_read_bed(ref_lengths, args.xna_base, args.sub_base, args.output_dir, args.chunk_range, args.chunk_shift)
        results['generated_files'] = {
            'fasta_file': fasta_file,
            'bed_file': bed_file,
            'ref_lengths': ref_lengths,
            'method': 'full_reference_analysis'
        }
        print(f"Full read BED file generated: {bed_file}")
    else:
        # Error case - xna_present is None or unexpected value
        print(f'Basehugger [ERROR] - Unexpected xna_present value: {xna_present}')
        print('This indicates an error in the check_fasta function.')
        sys.exit(1)
    
    # Save summary for downstream scripts
    with open(output_paths['output_summary'], 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Summary saved to: {output_paths['output_summary']}")
    print(f"Generated files: {list(results['generated_files'].keys())}")

if __name__ == "__main__":
    main()