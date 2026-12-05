########################################################################
"""
xr_all_context_functions.py 

Title: Unpublished work

By: H. Kawabe, N. Kaplan, J. Sumabat, J. A. Marchand

Updated: 5/29/24

xr_all_context_methods.py contains the shared functions for xr_train_all.py &
xr_basecall_all.py. This allows for changes in the functions to apply to both 
scripts (do not need to copy paste changes). 


Note - Reference file need not be the same format for basecalling. 
In fact, you can use an unmasked reference file. 
Goal of a reference file is to just suggest position of modification. 


Change log: 
- 5/29: find_xna_positions function was changed to remove reads where XNA position wasn't found. Number of reads removed is now a print statement 
- 5/7: in 'generate_bed_file', added chunk range and shifts as inputs, instead of calling global variables 
- 5/7: added reference directory as an input into function 
-Removed calculation of purine/pyrimidine labels. Labels are never used downstream. Not needed. 
    labels also hardcode structural information that is not necessarily relevant 
-Changed variable name "basecall" to "raw_basecall" 
-Changed other variable name "basecall" to "regenerate basecall"
-Fixed pod5 files not overwriting, resulting in odd behavior if you re run analysis
-Fixed chunk files not overwriting, resulting in odd behavior if you re run analysis
-Added print output to terminal 
-Added chunk position ranges
-Added chunk position shifts 
-Moved execution of pod5 merging/fast5 conversion to merge_convert_reads function, rather than merge_pod_command (deprecated)
-Added versbose output flag 
"""
########################################################################
########################Imports####################################

import os
import glob
import sys
from pathlib import Path
import re
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
import csv
from collections import Counter
import shutil
from alive_progress import alive_bar
from xr_tools  import *

# Shared all-context settings used by functions in this module. Keeping them
# here makes the runtime source explicit and avoids wildcard parameter imports.
standard_base_pairs = ['AT', 'GC', 'NN']

def _setup_dorado_paths():
    """Dorado binary and model saved by `basehugger.py setup` (basehugger_config.json)."""
    import json
    config = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'basehugger_config.json')
    try:
        with open(config) as handle:
            saved = json.load(handle)
        return saved.get('dorado'), saved.get('dorado_model')
    except (OSError, ValueError):
        return None, None


dorado_path, dorado_model = _setup_dorado_paths()
dorado_path = dorado_path or '/path/to/dorado/bin/dorado'
dorado_model = dorado_model or '/path/to/dorado_models/dna_r10.4.1_e8.2_400bps_sup@v5.0.0'
max_reads = 0
min_qscore = 7
min_map_score = 0

############################################################
#####################Functions##############################

#Step 1: If input file type is fast5, generate temporary pod5 then basecall, if pod5 start iteratively basecalling 
# 240408: Actually not sure if it should be temporary? Need to send a pod5 file into Remora at the end. Maybe just do a merge at end right before training?

#ls input_folder/*.fast5 | guppy_basecaller --save_path output_folder/basecall --config dna_r9.4.1_450bps.cfg, confirmed this command lets you iterate through, is it even worth converting to pod5???? 

def validate_read_directory(reads_dir):
    directory_exists = os.path.isdir(reads_dir)
    homogenous_files = True
    filetype = ""
    if directory_exists:
        directory_files = os.listdir(reads_dir)
        ext_list = []
        for file in directory_files:
            ext = file.split('.')[-1]
            ext_list.append(ext)
        uniques = list(set(ext_list))
        if (len(uniques) != 1):
            homogenous_files = False
            print('Xemora [STATUS] - Passed reads directory not homogenous. Filetypes found: {}'.format(uniques))
        else:
            filetype = uniques[0]
            
    return filetype
    
def merge_convert_reads(reads_dir, filetype, target_dir_path, file_index, files_to_process):
    """
    merge_convert_reads takes in a fast5/pod5 directory, the filetype in that directory,
    an output directory, and desired output name to generate and run a command to 
    generate a single merged pod5 file in the desired target directory.
    """
    # Initialize subcommand and os_command variables
    subcommand = ""
    os_command = ""
    # Create the output filename using the provided file index
    output_filename = os.path.join(target_dir_path, f"{file_index}.pod5")

    # Determine the subcommand based on the file type
    if filetype == 'fast5':
        subcommand = 'convert fast5'
    elif filetype == 'pod5':
        subcommand = 'merge'
    
    # Combine the list of files to process into a single command string
    os_command = ' '.join(files_to_process)

    # Create the final command for merging/converting files, always using force-overwrite
    cmd = f"pod5 {subcommand} {os_command} -o {output_filename} --force-overwrite"

    # Execute the command
    os.system(cmd)

    return True
    
def single_convert_copy_reads(reads_dir, filetype, target_dir_path):
    """
    single_convert_copy takes in a fast5/pod5 directory and does either single
    fast5 to pod5 conversion or copies the individual pod5 files to the target_dir_path
    directory. The output files are renamed sequentially.
    """
    # Initialize file counter for sequential naming
    file_counter = 1
    # Loop through all files in the reads directory
    for filename in os.listdir(reads_dir):
        source_file_path = os.path.join(reads_dir, filename)  # Full path to the source file
        
        # Check if the file is a fast5 file
        if filetype == 'fast5' and filename.endswith('.fast5'):
            # Create the target file path with sequential naming
            target_file_path = os.path.join(target_dir_path, f"{file_counter}.pod5")
            # Create the command to convert the fast5 file to a pod5 file
            cmd = f"pod5 convert fast5 {source_file_path} -o {target_file_path} --force-overwrite"
            # Execute the command
            os.system(cmd)
 
            # Increment the file counter
            file_counter += 1
        # Check if the file is a pod5 file
        elif filetype == 'pod5' and filename.endswith('.pod5'):
            # Create the target file path with sequential naming
            target_file_path = os.path.join(target_dir_path, f"{file_counter}.pod5")
            # Copy the pod5 file to the target directory
            shutil.copy(source_file_path, target_file_path)
            # Increment the file counter
            file_counter += 1

def process_reads(reads_dir, filetype, target_dir_path, pod_merge):
    """
    process_reads manages the conversion and merging process based on the pod_merge variable.
    """
    # Handle the case where pod_merge is 1 (single convert/copy)
    if pod_merge == 1:
        print('Xemora [STATUS] - Copying/converting files')
        single_convert_copy_reads(reads_dir, filetype, target_dir_path)
        print('Xemora [STATUS] - Files copied/converted')
    # Handle the case where pod_merge is 'all' (merge all files)
    elif pod_merge == 'all':
        print('Xemora [STATUS] - Merging all files')
        merge_convert_reads(reads_dir, filetype, target_dir_path, 1, [os.path.join(reads_dir, f) for f in os.listdir(reads_dir) if f.endswith(f'.{filetype}')])
    # Handle the case where pod_merge is an integer (batch processing)
    else:
        print('Xemora [STATUS] - Merging', pod_merge, 'files per batch')
        try:
            num_files = int(pod_merge)  # Convert pod_merge to an integer
            files = [os.path.join(reads_dir, f) for f in os.listdir(reads_dir) if f.endswith(f'.{filetype}')]  # List of files to process
            total_files = len(files)  # Total number of files
            # Process files in batches
            for i in range(0, total_files, num_files):
                batch_files = files[i:i+num_files]  # Get the current batch of files
                file_index = i // num_files + 1  # Calculate the file index for naming
                merge_convert_reads(reads_dir, filetype, target_dir_path, file_index, batch_files)  # Call the merge/convert function
        except ValueError:
            # Print an error message if pod_merge is not a valid integer
            print("Invalid value for pod_merge. It must be 1, 'all', or an integer.")

def list_raw_data(raw_data_dir):
    """
    list_raw_data takes in a file path to a fast5/pod5 dataset and outputs a 
    list containing the file name for every file in the directory.
    
    This will be used to single fast5 file basecalling/processing using Guppy
    """
    file_list = []
    # Iterate over all files in the directory
    for file in os.listdir(raw_data_dir):
            file_list.append(file)
    return file_list
    
def preprocessing_reads_single(
    raw_data_file,
    ref_fasta,
    dataset_type,
    raw_dir,
    bc_dir,
    bam_dir,
    ref_dir,
    regenerate_basecall,
    minimap2_threads=1,
    samtools_threads=1,
):  # dataset_type means modified or not, really bad variable name lol
    """
    preprocessing_read will perform all necessary steps that needs to be batched 
    This will include: initial basecalling, minimap2 alignment, 1:1 bed file 
    generation
    """
    #Step 1: Perform an intiial basecalling using Dorado
    if regenerate_basecall or not os.path.exists(os.path.join(bc_dir, raw_data_file+'.bam')): 
        if dorado_model == '':
            cmd = "{} basecaller {} --no-trim --emit-moves --min-qscore {} {} > {}".format(dorado_path, 'sup', min_qscore, os.path.join(raw_dir, raw_data_file+'.pod5'), os.path.join(bc_dir, raw_data_file+'.bam'))
            if max_reads:
                cmd += f' -n {max_reads}'
            os.system(cmd)
        else: 
            cmd = "{} basecaller {} --no-trim --emit-moves --min-qscore {} {} > {}".format(dorado_path, dorado_model, min_qscore, os.path.join(raw_dir, raw_data_file+'.pod5'), os.path.join(bc_dir, raw_data_file+'.bam'))
            if max_reads:
                cmd += f' -n {max_reads}'
            os.system(cmd)
    else:
        print(f'Xemora [STATUS] - Skipping basecalling for {dataset_type} bases')
        
    #Align using minimap2 and transfer movetable 
    print('Xemora [STATUS] - Aligning BAM files using minimap2')
    
    #Flag description: "--score N  0", no deduction for 'N' mismatch; '--secondary no', no secondary aligned reads outputted; '--sam-hit-only', no unaligned reads outputted
    cmd = (
        f'samtools fastq -@ {samtools_threads} -T "*" '
        + os.path.join(bc_dir, raw_data_file + '.bam')
        + f' | minimap2 -t {minimap2_threads} -y -ax map-ont --score-N 0 '
        + '--secondary no --sam-hit-only --MD '
        + ref_fasta
        + f' - | samtools view -@ {samtools_threads} -F0x800 -ho '
        + bam_dir + '/' + raw_data_file + '_mm2.sam'
    )
    print(cmd)
    os.system(cmd)
    minimap2_output = bam_dir+'/'+raw_data_file+'_mm2.sam'
    return minimap2_output
    
def sam_to_df(sam_file_path):
    data = []
    # Open the SAM file for reading
    with pysam.AlignmentFile(sam_file_path, "r") as samfile:
        # Iterate over each read in the BAM file
        for read in samfile.fetch():
            # Check if the read is unmapped; skip if true
            if read.is_unmapped:
                continue
            if read.mapping_quality < min_map_score: 
                continue
            data.append([
            read.query_name,
            read.flag,
            read.reference_name,
            read.reference_start,
            read.cigarstring,
            read.query_sequence,
            read.mapping_quality
            ])
                
    # Create a DataFrame
    columns = ['Query Name', 'Flag', 'Reference Sequence Name', 'Position', 'CIGAR', 'Sequence','Mapping Quality']
    df = pd.DataFrame(data, columns=columns)
    return df
                
# CIGAR string parser 
#Parses through the CIGAR string and outputs a tuple, index 0 is the CIGAR operator and index 1 is the amount of bases to use that operator
def parse_cigar(cigar_list):
    pattern = re.compile('([MIDNSHPX=])')
    cigar_tuples_list = []
    for i in range(len(cigar_list)):
        values = pattern.split(cigar_list[i])[:-1]  # Split the string on each code character, and remove the trailing empty string
        parsed = [(values[i+1], int(values[i])) for i in range(0, len(values), 2)]  # pair each operation with its count
        cigar_tuples_list.append(parsed)
    return cigar_tuples_list
    

#Generating a list of references sequences and xna positions to be used in the 'hept corrector' and 'corrections' function 
def ref_xnapos_gen(ref_fasta, rname_list): #edited to use xna containing fasta 
    print('Xemora [STATUS] - Extracting XNA position labels from xfasta headers for mapping XNA positions to reference sequence')
    pos_list = []
    label_list = []
    
    #Open reference fasta to get a list of possible masked references
    try: 
        with open(ref_fasta, "r") as rfasta:
            #For each possible reference
            for record in SeqIO.parse(rfasta, "fasta"):
                #Check if this reference had aligned to one of the reads from first-pass alignment
                for j in range(len(rname_list)): 
                    #If reference header name was found in an alignment sequence
                    if record.id==rname_list[j]: 
                        #Hardcoded assumption - 1 XNA per header
                        #Extract XNA position from header and xna label
                        xna_pos = fetch_xna_pos(rname_list[j])[0]
                        pos_list.append(int(xna_pos[1]))
                        label_list.append(str(xna_pos[0]))
    except:
        print('Xemora [ERROR] - Improperly formatted xFasta file for training. Failed to extract XNA labels from reference header. Exiting...')
        sys.exit()

    return pos_list, label_list
    

def find_xna_positions(
    cigar_tuples_list,
    aligned_seq_list,
    refpos_list,
    xna_pos_list,
    xna_label_list,
    readID_list,
    flags_list,
    xna_base_pairs,
):
    """
    Find the positions of modifications (xnas) within multiple read sequences using lists of CIGAR strings and other parameters,
    and return corresponding read IDs and strand information. 

    Parameters:
    cigar_tuples_list (list of lists of tuples): List of CIGAR operations for each read.
    aligned_seq_list (list of str): List of sequences of the reads.
    refpos_list (list of int): List of 0-based positions where each read starts aligning in the reference. 0 indexed using Pysam
    xna_pos_list (list of int): List of 0-based positions of the modifications in the reference sequence.
    xna_label_list (list of string): List of the modification label, as determined from the xFasta header at the given position. 
    readID_list (list of str): List of read IDs corresponding to each read.
    flags_list (list of int): List of SAM flags for determining the strand.
    xna_base_pairs (list of str): XNA complement mapping selected by the
        calling dataset script, for example DP for Ds/Pxd or PZ for P/Zn.

    Returns:
    list of tuples: Each tuple contains the 0-based index of the modification, the read ID, strand, and strand corrected XNA label. Note that XNA label returned is the strand alignment corrected label. 
    """
    
    results = []
    no_xna = 0
    for cigar_tuples, aligned_seq, ref_pos, xna_pos, xna_label, readID, flag in zip(cigar_tuples_list, aligned_seq_list, refpos_list, xna_pos_list, xna_label_list, readID_list, flags_list):
        strand = '-' if (flag & 16) else '+'
        #print(ref_pos)
        if ref_pos > xna_pos:
            continue
        current_base = 0
        xna_label_rc = xna_base_rc(xna_label, xna_base_pairs)
        
        if cigar_tuples[0][0] == 'S':
            current_base += cigar_tuples[0][1]
        found = False
        for op, length in cigar_tuples:
            if op == 'S':
                continue
            elif op == 'M' or op == 'I':
                for n in range(length):
                    if ref_pos == xna_pos or (op == 'I' and ref_pos == xna_pos - 1):
                        if strand == '-':
                            aligned_seq_current_base_rc = xna_base_rc(aligned_seq[current_base], xna_base_pairs + standard_base_pairs)
                            results.append((len(aligned_seq)-current_base, readID, strand, aligned_seq_current_base_rc,xna_label_rc ))
                        else:
                            results.append((current_base, readID, strand, aligned_seq[current_base],xna_label))
                        found = True
                        break
                    ref_pos += 1 if op == 'M' else 0
                    current_base += 1
            elif op == 'D':
                if ref_pos <= xna_pos < ref_pos + length:
                    if strand == '-':
                        aligned_seq_current_base_rc = xna_base_rc(aligned_seq[current_base-1], xna_base_pairs + standard_base_pairs)
                        results.append((len(aligned_seq)-current_base-1 if current_base > 0 else 0, readID, strand, aligned_seq_current_base_rc,xna_label_rc ))
                    else:
                        results.append((current_base - 1 if current_base > 0 else 0, readID, strand, aligned_seq[current_base-1],xna_label))
                    found = True
                    break
                ref_pos += length
            if found:
                break

        if not found:
            no_xna += 1
    print(no_xna, 'reads removed, XNA position was not found')
    return results, no_xna

def filter_by_strand(xna_positions, desired_strand):
    """
    Filters the list of XNA positions to only include reads that match the desired
    strand 
    """
    filtered_results = []
    for xna_pos, readID, strand, base, xna_label in xna_positions:
        if strand in desired_strand: 
            filtered_results.append((xna_pos,readID, strand, base,xna_label))
    return filtered_results
    
def filter_by_label(xna_positions, mod_base_label):
    """
    Filters the list of XNA positions to only include reads that have modified base label
    """
    filtered_results = []
    for xna_pos, readID, strand, base, xna_label in xna_positions:
        #add a parameter here in xr_params that checks for 'both' for more complex applications, for now, making a hard coded variable to check for one strand
        if xna_label == mod_base_label:
            filtered_results.append((xna_pos,readID, strand, base,xna_label))
    return filtered_results


def generate_reference_xna_bed_for_basecall_anchor(
    ref_fasta,
    output_bed,
    mod_base_label=None,
    xna_base_pairs=None,
    desired_strand='+-',
    chunk_range=0,
    chunk_shift=0,
):
    """Write xFASTA XPOS annotations as reference-coordinate BED entries.

    Unlike ``generate_bed_file``, this helper does not project a reference
    position into each read. Remora performs that mapping internally when
    ``--basecall-anchor`` is used.
    """
    if chunk_range < 0:
        raise ValueError('chunk_range must be greater than or equal to zero')

    allowed_labels = None
    if mod_base_label is not None:
        if not xna_base_pairs:
            raise ValueError('xna_base_pairs is required when filtering BED labels')
        allowed_labels = {}
        if '+' in desired_strand:
            allowed_labels.setdefault(mod_base_label, set()).add('+')
        if '-' in desired_strand:
            reverse_label = xna_base_rc(mod_base_label, xna_base_pairs)
            allowed_labels.setdefault(reverse_label, set()).add('-')

    entry_count = 0
    reference_ids = set()
    with open(output_bed, 'w') as bed_handle:
        for record in SeqIO.parse(ref_fasta, 'fasta'):
            match = re.search(r'XPOS\[([^]]+)\]', record.description)
            if not match:
                continue
            for annotation in match.group(1).split('-'):
                if not annotation:
                    continue
                try:
                    xna_label, position_text = annotation.split(':', 1)
                    position = int(position_text)
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed XPOS annotation '{annotation}' in {record.id}"
                    ) from exc
                if allowed_labels is not None and xna_label not in allowed_labels:
                    continue
                bed_strands = ('+', '-') if allowed_labels is None else allowed_labels[xna_label]
                for bed_strand in sorted(bed_strands):
                    # Shift is defined in read orientation, matching the legacy
                    # per-read BED behavior. A positive shift therefore moves
                    # right on + alignments and left on - alignments.
                    shifted_position = (
                        position + chunk_shift
                        if bed_strand == '+'
                        else position - chunk_shift
                    )
                    chrom_start = max(0, shifted_position - chunk_range)
                    chrom_end = min(len(record.seq), shifted_position + chunk_range + 1)
                    if chrom_start >= chrom_end:
                        continue
                    bed_handle.write(
                        f"{record.id}\t{chrom_start}\t{chrom_end}\t"
                        f"{xna_label}\t0\t{bed_strand}\n"
                    )
                    entry_count += 1
                    reference_ids.add(record.id)
    if entry_count == 0:
        raise ValueError(f"No XPOS annotations found in xFASTA: {ref_fasta}")
    print(
        f"Xemora [STATUS] - Wrote {entry_count} XNA positions across "
        f"{len(reference_ids)} eligible references to {output_bed}"
    )
    return output_bed


def filter_alignment_for_basecall_anchor(
    alignment_path,
    output_bam,
    desired_strand,
    mod_base_label,
    xna_base_pairs,
    read_log_path=None,
    kept_read_ids_path=None,
    sort_threads=1,
    strand_only=False,
):
    """Filter alignments without changing query coordinates or move-table tags.

    strand_only=True keeps every primary alignment of ``desired_strand`` without the
    XPOS label check (used by basehugger.py prepare); the default is the original
    behaviour used by the lab chunking scripts.

    Reads must be primary mapped alignments on ``desired_strand`` and their
    strand-corrected reference XPOS label must match ``mod_base_label``. The
    output remains aligned to the original reference for Remora's
    ``--focus-reference-positions --basecall-anchor`` workflow.
    """
    input_mode = 'rb' if alignment_path.lower().endswith(('.bam', '.cram')) else 'r'
    unsorted_bam = output_bam + '.unsorted.bam'
    counts = Counter()
    audit_rows = []
    kept_read_ids = []

    with pysam.AlignmentFile(alignment_path, input_mode) as source, \
         pysam.AlignmentFile(unsorted_bam, 'wb', template=source) as destination:
        for read in source.fetch(until_eof=True):
            counts['input'] += 1
            strand = '-' if read.is_reverse else '+'
            reference_labels = []
            corrected_labels = []
            reason = 'kept'
            if read.is_unmapped or read.is_secondary or read.is_supplementary:
                counts['non_primary_or_unmapped'] += 1
                reason = 'non_primary_or_unmapped'
            elif strand not in desired_strand:
                counts['strand'] += 1
                reason = 'strand'
            elif strand_only:
                # strand-only filtering (basehugger.py prepare): no XPOS/label check
                destination.write(read)
                counts['kept'] += 1
                kept_read_ids.append(read.query_name)
            else:
                match = re.search(r'XPOS\[([^]]+)\]', read.reference_name or '')
                if not match:
                    counts['missing_xpos'] += 1
                    reason = 'missing_xpos'
                else:
                    reference_labels = [
                        annotation.split(':', 1)[0]
                        for annotation in match.group(1).split('-')
                        if annotation
                    ]
                    corrected_labels = [
                        xna_base_rc(label, xna_base_pairs) if read.is_reverse else label
                        for label in reference_labels
                    ]
                    if mod_base_label is not None and mod_base_label not in corrected_labels:
                        counts['mod_label'] += 1
                        reason = 'mod_label'
                    else:
                        destination.write(read)
                        counts['kept'] += 1
                        kept_read_ids.append(read.query_name)
            audit_rows.append({
                'read_id': read.query_name,
                'reference_name': read.reference_name or '',
                'strand': strand,
                'mapping_quality': read.mapping_quality,
                'cigar': read.cigarstring or '',
                'reference_xna_labels': ','.join(reference_labels),
                'strand_corrected_xna_labels': ','.join(str(label) for label in corrected_labels),
                'kept': reason == 'kept',
                'filter_reason': reason,
            })

    pysam.sort('-@', str(sort_threads), '-o', output_bam, unsorted_bam)
    os.remove(unsorted_bam)
    pysam.index(output_bam)
    if read_log_path:
        with open(read_log_path, 'w', newline='') as log_handle:
            fieldnames = list(audit_rows[0]) if audit_rows else [
                'read_id', 'reference_name', 'strand', 'mapping_quality', 'cigar',
                'reference_xna_labels', 'strand_corrected_xna_labels', 'kept',
                'filter_reason',
            ]
            writer = csv.DictWriter(log_handle, fieldnames=fieldnames, delimiter='\t')
            writer.writeheader()
            writer.writerows(audit_rows)
    if kept_read_ids_path:
        with open(kept_read_ids_path, 'w') as ids_handle:
            ids_handle.write('\n'.join(kept_read_ids))
            if kept_read_ids:
                ids_handle.write('\n')
    print(
        "Xemora [STATUS] - Basecall-anchor alignment filtering: "
        + ', '.join(f"{key}={value}" for key, value in sorted(counts.items()))
    )
    if counts['kept'] == 0:
        raise ValueError(f"Basecall-anchor filtering retained zero reads from {alignment_path}")
    return output_bam
'''
### Section to filter by NXN region, WIP 
def find_N_regions(ref_fasta, padding = 5):
    """
    Detect the first and last 'N' in a reference FASTA and determine regions for filtering.
    
    Args:
        ref_fasta (str): Path to the reference FASTA file.
        padding (int): Number of bases to extend around the first and last 'N'.
    
    Returns:
        tuple: Start and end positions for the region.
    """
    print(ref_fasta)
    with open(ref_fasta, 'r') as f:
        sequence = ""
        for line in f:
            if not line.startswith('>'):
                sequence += line.strip()
                
    first_N = sequence.find('N')
    last_N = sequence.rfind('N')
    
    if first_N == -1 or last_N == -1:
        raise ValueError("No 'N' found in the reference sequence.")
    
    region_start = max(0, first_N - padding)
    region_end = min(len(sequence), last_N + padding)
    
    return region_start, region_end
'''

def find_N_regions(ref_fasta, padding=5):
    """
    Detect 'N' regions in each reference sequence in a multi-FASTA file.
    
    Args:
        ref_fasta (str): Path to the reference FASTA file.
        padding (int): Number of bases to extend around the first and last 'N'.

    Returns:
        dict: Mapping from sequence ID to (region_start, region_end).
    """
    print(f"Xemora [STATUS] - Finding N regions in: {ref_fasta}")
    regions = {}

    for record in SeqIO.parse(ref_fasta, "fasta"):
        seq_id = record.id
        sequence = str(record.seq).upper()
        first_N = sequence.find('N')
        last_N = sequence.rfind('N')

        if first_N == -1 or last_N == -1:
            print(f"Xemora [WARNING] - No 'N' found in {seq_id}, skipping.")
            continue

        region_start = max(0, first_N - padding)
        region_end = min(len(sequence), last_N + padding)

        regions[seq_id] = (region_start, region_end)

    if not regions:
        raise ValueError("Xemora [ERROR] - No 'N' regions found in any sequence.")

    return regions

'''
def filter_reads_by_region(
    sam_file,
    output_dir,
    ref_fasta,
    padding,
    min_alignment_fraction,
    max_deletions=0,
    max_insertions=0,
    samtools_threads=1,
):
    """
    Filter reads in a SAM file by a specific region, alignment fraction, and number of deletions and insertions.
    
    Parameters:
        sam_file (str): Path to the input SAM file.
        output_dir (str): Directory where the output files will be saved.
        ref_fasta (str): Path to the reference FASTA file.
        padding (int): Padding around the region to be considered.
        min_alignment_fraction (float): Minimum alignment fraction to retain a read.
        max_deletions (int): Maximum number of deletions allowed in a read.
        max_insertions (int): Maximum number of insertions allowed in a read.
        
    Returns:
        str: Path to the filtered output SAM file.
    """
    # Determine the region start and end positions with padding
    region_start, region_end = find_N_regions(ref_fasta, padding)
    print(f"Region start: {region_start}, Region end: {region_end}")

    # Define paths for temporary BAM files and final output SAM file
    bam_file = os.path.join(output_dir, "temp.bam")
    sorted_bam_file = os.path.join(output_dir, "sorted_temp.bam")
    bam_index = sorted_bam_file + ".bai"
    output_sam = os.path.join(output_dir, "randomer_preserved.sam")

    # Convert SAM to BAM using samtools
    cmd = f"samtools view -Sb -h {sam_file} -o {bam_file}"
    os.system(cmd)

    # Sort the BAM file using samtools
    cmd_sort = f"samtools sort {bam_file} -o {sorted_bam_file}"
    os.system(cmd_sort)

    # Index the sorted BAM file using samtools
    cmd_index = f"samtools index {sorted_bam_file}"
    os.system(cmd_index)

    # Remove the unsorted BAM file to save space
    os.remove(bam_file)

    with pysam.AlignmentFile(sorted_bam_file, "rb") as bam_in, \
         pysam.AlignmentFile(output_sam, "wh", header=bam_in.header) as sam_out:

        # Count total number of reads for the progress bar
        total_reads = sum(1 for _ in bam_in)
        bam_in.reset()  # Reset BAM file iterator

        # Initialize counters for aligned, forward, and reverse reads
        total_aligned_reads = 0
        total_forward_reads = 0
        total_reverse_reads = 0

        # Count original BAM file reads
        for read in bam_in:
            if not read.is_unmapped:
                total_aligned_reads += 1
                if read.is_reverse:
                    total_reverse_reads += 1
                else:
                    total_forward_reads += 1
        bam_in.reset()  # Reset BAM file iterator again

        # Initialize counters for filtered reads
        filtered_reads_count = 0
        filtered_forward_reads = 0
        filtered_reverse_reads = 0

        # Filter reads by region and criteria
        with alive_bar(total_reads, title="Filtering Reads by Region") as bar:
            for read in bam_in:
                # Skip reads that are unaligned, secondary, or supplementary
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    bar()
                    continue

                if read.cigartuples is None:
                    # Skip reads without CIGAR tuples
                    bar()
                    continue

                deletions = 0
                insertions = 0
                alignment_length = 0
                ref_pos = read.reference_start

                region_length = region_end - region_start + 1

                # Process CIGAR operations
                for op, length in read.cigartuples:
                    if op == 0:  # M (alignment match)
                        for i in range(length):
                            if ref_pos + i >= region_start and ref_pos + i <= region_end:
                                alignment_length += 1
                        ref_pos += length
                    elif op == 1:  # I (insertion)
                        if ref_pos >= region_start and ref_pos <= region_end:
                            insertions += length
                    elif op == 2:  # D (deletion)
                        if ref_pos + length >= region_start and ref_pos <= region_end:
                            for i in range(length):
                                if ref_pos + i >= region_start and ref_pos + i <= region_end:
                                    deletions += 1
                        ref_pos += length
                    elif op == 3:  # N (skipped region)
                        ref_pos += length

                # Calculate alignment fraction
                alignment_fraction = alignment_length / region_length if region_length > 0 else 0

                # Write the read to output SAM if it meets the criteria
                if alignment_fraction >= min_alignment_fraction and deletions <= max_deletions and insertions <= max_insertions:
                    sam_out.write(read)
                    filtered_reads_count += 1
                    if read.is_reverse:
                        filtered_reverse_reads += 1
                    else:
                        filtered_forward_reads += 1
                bar()

    # Print summary statistics
    print(f"Total reads in original SAM file: {total_reads}")
    print(f"Total aligned reads in original SAM file: {total_aligned_reads}")
    print(f"Total forward aligned reads in original SAM file: {total_forward_reads}")
    print(f"Total reverse aligned reads in original SAM file: {total_reverse_reads}")
    print(f"Total reads in filtered SAM file: {filtered_reads_count}")
    print(f"Total forward aligned reads in filtered SAM file: {filtered_forward_reads}")
    print(f"Total reverse aligned reads in filtered SAM file: {filtered_reverse_reads}")
    print("Filtering completed. Filtered SAM file saved to", output_sam)
    
    # Clean up temporary sorted BAM file and its index
    os.remove(sorted_bam_file)
    os.remove(bam_index)
    
    return output_sam
'''
def filter_reads_by_region(
    sam_file,
    output_dir,
    ref_fasta,
    padding,
    min_alignment_fraction,
    max_deletions=0,
    max_insertions=0,
    samtools_threads=1,
    regions=None,
):
    """
    regions ({reference: (start, end)}) overrides the region per reference; by default it
    is the first to last N of each reference +- padding.
    Filter reads in a SAM file by a specific region, alignment fraction, and number of deletions and insertions.
    
    Supports multi-sequence FASTA by filtering reads based on their corresponding reference sequence.

    Parameters:
        sam_file (str): Path to the input SAM file.
        output_dir (str): Directory where the output files will be saved.
        ref_fasta (str): Path to the reference FASTA file.
        padding (int): Padding around the region to be considered.
        min_alignment_fraction (float): Minimum alignment fraction to retain a read.
        max_deletions (int): Maximum number of deletions allowed in a read.
        max_insertions (int): Maximum number of insertions allowed in a read.
        
    Returns:
        str: Path to the filtered output SAM file.
    """
    # Load per-reference N regions
    regions_by_seq = regions if regions is not None else find_N_regions(ref_fasta, padding)
    print(f"Xemora [STATUS] - N region map: {regions_by_seq}")

    # Define paths for temporary BAM files and final output SAM file
    bam_file = os.path.join(output_dir, "temp.bam")
    sorted_bam_file = os.path.join(output_dir, "sorted_temp.bam")
    bam_index = sorted_bam_file + ".bai"
    output_sam = os.path.join(output_dir, "randomer_preserved.sam")

    # Convert SAM to BAM
    os.system(
        f"samtools view -@ {samtools_threads} -Sb -h {sam_file} -o {bam_file}"
    )
    os.system(
        f"samtools sort -@ {samtools_threads} -m 1G "
        f"{bam_file} -o {sorted_bam_file}"
    )
    os.system(f"samtools index {sorted_bam_file}")
    os.remove(bam_file)

    with pysam.AlignmentFile(sorted_bam_file, "rb") as bam_in, \
         pysam.AlignmentFile(output_sam, "wh", header=bam_in.header) as sam_out:

        total_reads = sum(1 for _ in bam_in)
        bam_in.reset()

        total_aligned_reads = 0
        total_forward_reads = 0
        total_reverse_reads = 0
        filtered_reads_count = 0
        filtered_forward_reads = 0
        filtered_reverse_reads = 0

        for read in bam_in:
            if not read.is_unmapped:
                total_aligned_reads += 1
                if read.is_reverse:
                    total_reverse_reads += 1
                else:
                    total_forward_reads += 1
        bam_in.reset()

        with alive_bar(total_reads, title="Filtering Reads by Region") as bar:
            for read in bam_in:
                bar()
                if read.is_unmapped or read.is_secondary or read.is_supplementary or read.cigartuples is None:
                    continue

                # Skip if no region found for this reference
                if read.reference_name not in regions_by_seq:
                    continue

                region_start, region_end = regions_by_seq[read.reference_name]
                region_length = region_end - region_start + 1

                deletions = 0
                insertions = 0
                alignment_length = 0
                ref_pos = read.reference_start

                for op, length in read.cigartuples:
                    if op == 0:  # M
                        for i in range(length):
                            if region_start <= ref_pos + i <= region_end:
                                alignment_length += 1
                        ref_pos += length
                    elif op == 1:  # I
                        if region_start <= ref_pos <= region_end:
                            insertions += length
                    elif op == 2:  # D
                        for i in range(length):
                            if region_start <= ref_pos + i <= region_end:
                                deletions += 1
                        ref_pos += length
                    elif op == 3:  # N
                        ref_pos += length

                alignment_fraction = alignment_length / region_length if region_length > 0 else 0

                if alignment_fraction >= min_alignment_fraction and deletions <= max_deletions and insertions <= max_insertions:
                    sam_out.write(read)
                    filtered_reads_count += 1
                    if read.is_reverse:
                        filtered_reverse_reads += 1
                    else:
                        filtered_forward_reads += 1

    print(f"Total reads in original SAM file: {total_reads}")
    print(f"Total aligned reads: {total_aligned_reads}")
    print(f"Forward aligned: {total_forward_reads}, Reverse aligned: {total_reverse_reads}")
    print(f"Filtered reads: {filtered_reads_count} (F: {filtered_forward_reads}, R: {filtered_reverse_reads})")
    print("Filtering completed. Filtered SAM saved to", output_sam)

    os.remove(sorted_bam_file)
    os.remove(bam_index)

    return output_sam


def xna_pos_csv(read_xna_pos, file_path):
    # Count occurrences of A, T, G, C in the entire dataset's fourth column
    all_letters = [row[3] for row in read_xna_pos]
    count = Counter(all_letters)
    
    # Calculate the total of counts to find percentages
    total = sum(count.values()) if count.values() else 1  # Prevent division by zero
    percentages = {key: f"{(value / total) * 100:.2f}%" for key, value in count.items()}
    
    # Ensure each of A, T, G, C has a count and percentage entry, defaulting to 0 and "0.00%"
    for letter in ['A', 'T', 'G', 'C']:
        count.setdefault(letter, 0)
        percentages.setdefault(letter, "0.00%")

    # Prepare the data with additional columns for the first four rows
    updated_data = []
    letters = ['A', 'T', 'G', 'C']  # The order in which we want to display the letters
    
    for i, row in enumerate(read_xna_pos):
        if i < len(letters):
            # Append the letter, its count, and its percentage
            updated_row = row + (letters[i], count[letters[i]], percentages[letters[i]])
        else:
            # Append empty values for rows beyond the first four
            updated_row = row + ('', '', '')
        updated_data.append(updated_row)
    
    # Writing to the CSV file
    with open(file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write each updated tuple to the file
        for row in updated_data:
            writer.writerow(row)
            

def generate_bed_file(xna_position_info, reference_directory, chunk_label, chunk_range, chunk_shift, batch_number):
    """
    Generates a BED file from the list of XNA positions using a naming convention based on basepairs.

    Parameters:
    xna_positions_info (list of tuples): Output from find_xna_positions containing positions, read IDs, strands, and xna_label
    reference_directory (str): Directory to save the BED file.
    base (str): Base to use for filtering and naming.
    basepairs (list of tuples): List of base pairs for naming convention.
    Note - xna base here just refers to the location of training on a given read. Canonical reads will use this label too. 
    chunk_label = 'canonical' or 'modified'
    batch_number = set of data used to generate the bed file
    """
    # Find the appropriate file name using the basepair logic
    if chunk_label =='modified':
        file_base_name = 'XY'
        #chunk_range = mod_chunk_range
        #chunk_shift = mod_chunk_shift
    if chunk_label =='canonical':
        file_base_name = 'ATGC'
        #chunk_range = can_chunk_range
        #chunk_shift = can_chunk_shift

    #Automatically generate path for output bed file
    bed_path = os.path.join(reference_directory, f'{file_base_name}_{batch_number}.bed')

    #Write bed file line by line
    with open(bed_path, 'w') as file:
        for xna_pos, readID, strand, raw_basecall, xna_base_label in xna_position_info:
            if xna_pos is None:
                continue

            #range formula is -n, +n+1. gives +/-n base for range
            
            #Start position of base of interest
            chromStart = xna_pos - chunk_range + chunk_shift#original,no plus one 
            
            #End position of base of interest
            chromEnd = xna_pos + chunk_range + chunk_shift + 1 #original is plus one,

            #Label to use in bed file 
            if chunk_label == 'modified':
                base_label = xna_base_label
            if chunk_label == 'canonical': 
                base_label = raw_basecall

            #Required bed file column
            score = 0
            
            #For double-alignment strategy, bed file strand will always be (+) 
            strand_p = '+'
            
            #file.write(f"{chrom}\t{chromStart}\t{chromEnd}\t{name}\t{score}\t{strand}\n")
            file.write(f"{readID}\t{chromStart}\t{chromEnd}\t{base_label}\t{score}\t{strand_p}\n")

    return bed_path

def sam_filter_fasta_gen(sam_path, ref_dir, bed_path, datatype, bam_dir, batch_number):
    """
    Filters out reads from a SAM file based on read IDs listed in a BED file, outputs the filtered reads to another SAM file
    and a FASTA file containing sequences from the filtered reads, with each sequence written on a single line.

    Parameters:
    sam_path (str): Path to the input SAM file.
    ref_dir (str): Directory to output the FASTA file.
    bed_path (str): Path to the BED file used to filter reads by read ID.
    datatype (str): Descriptor for the type of data being processed (e.g., 'mod' or 'can') to label the output file.

    Returns:
    tuple: Paths to the output SAM and FASTA files.
    """
    output_sam_path = os.path.join(bam_dir, 'filtered.sam')
    output_fasta_path = os.path.join(ref_dir, f'{datatype}_reads_{batch_number}.fasta')
    
    # Extract valid read IDs from the BED file
    valid_read_ids = set()
    with open(bed_path, 'r') as bed_file:
        for line in bed_file:
            if line.strip():
                parts = line.strip().split()
                valid_read_ids.add(parts[0])  # Assuming the first column contains the read IDs

    filtered_records = []  # List to hold SeqRecord objects for FASTA output

    # Filter SAM file and output as SAM
    with pysam.AlignmentFile(sam_path, "r") as sam_file, \
         pysam.AlignmentFile(output_sam_path, "w", template=sam_file) as output_sam:
        for read in sam_file.fetch(until_eof=True):
            if read.query_name in valid_read_ids:
                # Check the flag for reverse complement
                if read.flag & 16:  # Check if the 0x10 bit is set, indicating reverse strand
                    seq = Seq(read.seq).reverse_complement()
                else:
                    seq = Seq(read.seq)
                
                output_sam.write(read)
                # Create a SeqRecord for each valid read and add to list
                seq_record = SeqRecord(seq, id=read.query_name, description="")
                filtered_records.append(seq_record)

    # Write the FASTA file from the list of SeqRecords, ensuring each sequence is written on a single line
    with open(output_fasta_path, "w") as output_fasta:
        for record in filtered_records:
            output_fasta.write(f">{record.id}\n{str(record.seq)}\n")

    return output_sam_path, output_fasta_path

def minimap2_realign(sam_file_path, read_fasta):
    output_bam_path = os.path.join(os.path.dirname(sam_file_path), 'final.bam')
    cmd = 'samtools fastq -T "*" '+sam_file_path+' | minimap2 -y -ax map-ont --score-N 0 --secondary no --sam-hit-only --MD '+read_fasta+ ' - | samtools view -F0x800 -bho ' + output_bam_path
    print(cmd)
    print('******************************************')
    os.system(cmd)
    print('******************************************')
    #os.system(cmd)
    return output_bam_path
