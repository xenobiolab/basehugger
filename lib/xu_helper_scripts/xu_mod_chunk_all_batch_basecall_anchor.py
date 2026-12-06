########################################################################
########################################################################
"""
xu_mod_chunk_all_batch_basecall_anchor.py

Makes UB training chunks (label 1, the UB class) for the published models. Unlike
`basehugger.py prepare`, which makes chunks for inference, it keeps only reads that
cover the UB region without indels, so the training data is clean.

Steps: reference -> xFASTA, POD5 batches, Dorado + minimap2, region filter (UB +- 5
bases fully aligned, no indels), strand/label filter, Remora chunks at the UB
position(s) +- XEMORA_CHUNK_RANGE, then one merged chunk file.

Run from the repo root with the bh-3.11 environment (Dorado from `basehugger.py setup`):

    XEMORA_WORKING_DIR=runs/B_train XEMORA_RAW_DIR=/data/B/pod5 \
    XEMORA_REFERENCE_FASTA=B_ref.fa XEMORA_MOD_BASE=B \
    XEMORA_REQUIRE_EXISTING_BASECALLS=0 \
    python lib/xu_helper_scripts/xu_mod_chunk_all_batch_basecall_anchor.py

Settings (environment variables, or edit the Parameters section below):
    XEMORA_WORKING_DIR        output folder; its name prefixes the chunk files
    XEMORA_RAW_DIR            folder of .pod5 files
    XEMORA_REFERENCE_FASTA    reference with the UB written as its letter (B, S, P, Z, D, X)
    XEMORA_MOD_BASE           UB to label (letter); its partner's letter takes reverse-strand reads
    XEMORA_CHUNK_RANGE        positions on each side of the UB (default 0: the UB only)
    XEMORA_CHUNK_SHIFT        shift in read orientation (default 0)
    XEMORA_TRAIN_STRAND       auto (default: from the reference), +, - or +-
    XEMORA_REQUIRE_EXISTING_BASECALLS  1 (default) stops if a batch has no basecall BAM;
                              set 0 for new data so Dorado runs
    XEMORA_NUM_READS          read cap for quick tests (default: all)
Filter settings (filter_randomer, padding, max_deletions, max_insertions) are below.

Output: WORK_DIR/chunks/basecall_anchor/mod/<UB>/<WORK_DIR name>_<UB>_bc_anchor_chunks.npz
Canonical chunks for the same training set: xu_can_chunk_all_batch_basecall_anchor.py.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

########################################################################
########################################################################

import os

# Remora runs as a subprocess of this worker and imports NumPy/MKL alongside
# libgomp-backed extensions.  Set a compatible default here (before scientific
# imports) so direct script execution is safe as well as wrapper-based runs.
os.environ['MKL_THREADING_LAYER'] = os.environ.get(
    'XEMORA_MKL_THREADING_LAYER', 'GNU'
)

import glob
import sys
from pathlib import Path
import re
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
import csv
from collections import Counter
from alive_progress import alive_bar
import time
import shutil
# xr_* helpers live in lib/xr_scripts/
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'xr_scripts'))
from xr_tools  import *
from xr_all_context_methods import *
from xr_fasta2x_rc import convert_fasta_to_xfasta

######################Parameters###########################

# UB letters and partners, the same for every UB: B:S, P:Z, D:X (Diol-Px is X).
# Taken from lib/bh_xna.py so these scripts and basehugger.py agree.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from lib import bh_xna
xna_base_pairs = bh_xna.pair_list()
regenerate_chunks = True
kmer_context = '4 4'
chunk_context = '50 50'
chunk_num = '500000'

# Performance-only settings. These change worker concurrency, not filtering or
# chunk-selection semantics. Sized for the local 8-core/16-thread workstation.
minimap2_threads = 8
samtools_threads = 4
remora_alignment_workers = 2
remora_chunk_workers = 4

#Set the amount of POD5/FAST5 files to be merged, inputs can be either 1, any other integer, or 'all'
pod_merge = 500

# Reuse numbered POD5 batches already present under modified/pod5. If none are
# present, build them from xna_raw_dir using pod_merge. This keeps 1.pod5 paired
# with the historical modified/basecall/1.bam without forcing POD5 recreation.
reuse_existing_pod5_batches = True

#Toggle basecalling
regenerate_basecall = os.environ.get(
    'XEMORA_REGENERATE_BASECALL', '0'
).lower() in {'1', 'true', 'yes'}

# Fail instead of accidentally running Dorado when processing archived
# datasets. Set False only when missing basecalls should be generated.
require_existing_basecalls = os.environ.get(
    'XEMORA_REQUIRE_EXISTING_BASECALLS', '1'
).lower() in {'1', 'true', 'yes'}

# Strand to use for training based on alignment to the masked reference.
# ``auto`` uses the requested label directly when it is present in xFASTA;
# otherwise it extracts reverse alignments and applies the chemistry pair's
# complement (for example D on the reference becomes X on reverse reads).
train_strand = os.environ.get('XEMORA_TRAIN_STRAND', 'auto')

#Filter bam file by randomer region preservation. Use for datasets that are enzymatically synthesized (default: False)
filter_randomer = True

#Only applies if filter_randomer = True. Number of bases +/- the start and end of randomer region to include in analysis
padding = 5

#Only applies if filter_randomer = True. Minimum fraction of randomer region + 2x padding that needs to be preserved for a read to be kept
min_alignment_fraction = 1

#Only applies if filter_randomer = True. Maximum number of allowed deletions in randomer region
max_deletions = 0

#Only applies if filter_randomer = True.Maximum number of allowed insertions in randomer region
max_insertions = 0

#Merge chunk directory into 1 modified or canonical chunk file
merge_chunk_dir = True

#Merge method for chunk directory. Options: 'bulk' or 'iterative'
merge_chunk_option = "bulk"

#Modified base in Fasta sequence you wish to train model or use model to basecall
mod_base_train = os.environ.get('XEMORA_MOD_BASE', 'B')

#Range of reference positions to extract around the shifted XNA focus.
#The resulting BED interval contains 2 * mod_chunk_range + 1 positions.
mod_chunk_range = int(os.environ.get('XEMORA_CHUNK_RANGE', '0'))

#Shift in read orientation: positive moves right on + reads and left on - reads.
mod_chunk_shift = int(os.environ.get('XEMORA_CHUNK_SHIFT', '0'))

# Optional read cap for smoke tests. Empty means use all retained reads.
num_reads = os.environ.get('XEMORA_NUM_READS', '').strip()

#kmer table
#kmer_table_path = 'models/remora/4mer_9.4.1.csv'
kmer_table_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kmers', '9mer_10.4.1.csv')
#kmer_table_path = 'models/remora/9mer_10.4.1.csv'

# Inputs: set here or with the XEMORA_* environment variables
working_dir = os.environ.get('XEMORA_WORKING_DIR', '/path/to/working_dir')
xna_raw_dir = os.environ.get('XEMORA_RAW_DIR', '/path/to/xna_pod5')
xna_ref_fasta = os.environ.get('XEMORA_REFERENCE_FASTA', '/path/to/xna_reference.fa')
############################################################
#####################Run ##################################

#Step 0 - Initialize
print('Xemora [Status] - Initializing Xemora...')

#Generate directories
working_dir = check_make_dir(working_dir)
chunk_prefix = os.path.basename(os.path.normpath(working_dir))
ref_dir = check_make_dir(os.path.join(working_dir,'references'))
chunk_dir = check_make_dir(os.path.join(working_dir,'chunks'))
chunk_output_subdir = os.environ.get('XEMORA_CHUNK_OUTPUT_SUBDIR', 'basecall_anchor')
basecall_anchor_chunk_dir = check_make_dir(os.path.join(chunk_dir, chunk_output_subdir))
mod_dir = check_make_dir(os.path.join(working_dir,'modified'))
mod_pod_dir = check_make_dir(os.path.join(mod_dir,'pod5'))
mod_bc_dir = check_make_dir(os.path.join(mod_dir,'basecall'))
mod_bam_dir = check_make_dir(
    os.path.join(mod_dir, 'bam', 'basecall_anchor', mod_base_train)
)
mod_chunk_dir = check_make_dir(os.path.join(basecall_anchor_chunk_dir, 'mod', mod_base_train))

def batch_file_processing(
    pod_file,
    pod_dir,
    bc_dir,
    bam_dir,
    chunk_dir,
    xfasta_file_path,
    datatype,
    chunk_output_path=None,
):
    """
    datatype = 'mod or can'
    """
    #Create the directory name using the individual pod5 name
    single_bam_dir = check_make_dir(os.path.join(bam_dir, pod_file))

    expected_basecall_bam = os.path.join(bc_dir, pod_file + '.bam')
    if require_existing_basecalls and not os.path.isfile(expected_basecall_bam):
        raise FileNotFoundError(
            f"Expected existing basecall BAM not found: {expected_basecall_bam}. "
            "Set require_existing_basecalls=False to permit Dorado basecalling."
        )

    #Run the preprocessing function
    mod_aligned_path = preprocessing_reads_single(
        pod_file,
        xfasta_file_path,
        datatype,
        pod_dir,
        bc_dir,
        single_bam_dir,
        ref_dir,
        regenerate_basecall,
        minimap2_threads=minimap2_threads,
        samtools_threads=samtools_threads,
    )

        #Filter strands by preserved randomer region
    if filter_randomer:
        print('Xemora [STATUS] - filtering for full training region')
        mod_aligned_path = filter_reads_by_region(
            mod_aligned_path,
            single_bam_dir,
            xfasta_file_path,
            padding,
            min_alignment_fraction,
            max_deletions,
            max_insertions,
            samtools_threads=samtools_threads,
        )
    else:
        print('Xemora [STATUS] - Not filtering reads by randomer region')

    # Validate the selected chemistry before filtering reference labels.
    if mod_base_train not in ''.join(xna_base_pairs):
        print('Xemora [ERROR] - Unrecognized XNA found; check this script\'s "xna_base_pairs" and "mod_base_train". Exiting...')
        sys.exit()

    # Preserve the original reference alignment and mv tags. This applies
    # strand and strand-corrected XNA-label filtering without manually mapping
    # the reference XNA position into query coordinates.
    mod_final_bam = filter_alignment_for_basecall_anchor(
        mod_aligned_path,
        os.path.join(single_bam_dir, f'{mod_base_train}_basecall_anchor_final.bam'),
        train_strand,
        mod_base_train,
        xna_base_pairs,
        read_log_path=os.path.join(single_bam_dir, f'{mod_base_train}_basecall_anchor_read_filter.tsv'),
        kept_read_ids_path=os.path.join(single_bam_dir, f'{mod_base_train}_basecall_anchor_kept_read_ids.txt'),
        sort_threads=samtools_threads,
    )

    # One reference-coordinate BED is sufficient. Remora maps these positions
    # to basecalls internally when --basecall-anchor is enabled.
    mod_bed_path = generate_reference_xna_bed_for_basecall_anchor(
        xfasta_file_path,
        os.path.join(single_bam_dir, f'{mod_base_train}_reference_xna_positions.bed'),
        mod_base_label=mod_base_train,
        xna_base_pairs=xna_base_pairs,
        desired_strand=train_strand,
        chunk_range=mod_chunk_range,
        chunk_shift=mod_chunk_shift,
    )

    #Step 5: Generate Chunks.
    if regenerate_chunks == True:

        #Chunk generation for modified chunks
        print('Xemora [STATUS] - Generating chunks for modified base training.')
        mod_chunk_path = chunk_output_path or os.path.join(
            chunk_dir,
            f'{chunk_prefix}_{mod_base_train}_{pod_file}_bc_anchor_chunks.npz',
        )
        if os.path.exists(mod_chunk_path):
            try:
                os.remove(mod_chunk_path)
            except:
                print('Xemora [ERROR] - Failed to overwrite existing modified chunk file. Check permissions')
                print('Exiting...')
                sys.exit()

        num_reads_arg = (' --num-reads ' + num_reads) if num_reads else ''
        cmd = 'remora \
          dataset prepare \
          '+os.path.join(pod_dir,pod_file+'.pod5')+' \
           '+mod_final_bam + ' \
          --output-remora-training-file '+mod_chunk_path+' \
          --focus-reference-positions '+mod_bed_path+' \
          --basecall-anchor \
          --max-chunks-per-read '+str(2 * mod_chunk_range + 1)+' \
          --num-extract-alignment-workers '+str(remora_alignment_workers)+' \
          --num-extract-chunks-workers '+str(remora_chunk_workers)+' \
          --mod-base '+mod_base_train+' '+mod_base_train+' \
          --kmer-context-bases '+kmer_context+' \
          --refine-kmer-level-table '+kmer_table_path+' \
          --refine-rough-rescale '+' \
          --chunk-context '+chunk_context+num_reads_arg
        os.system(cmd)
        print('Chunk file generated in',mod_chunk_path)

def main():
    global train_strand
    #Step 0: FASTA to xFASTA conversion
    '''
    major note here, make sure to add lib/ back later
    '''
    if os.path.isfile(os.path.expanduser(xna_ref_fasta)):
        selected_pair = next(pair for pair in xna_base_pairs if mod_base_train in pair)
        xfasta_path = os.path.join(ref_dir, 'x' + os.path.basename(xna_ref_fasta))
        convert_fasta_to_xfasta(
            os.path.expanduser(xna_ref_fasta),
            xfasta_path,
            conf_bases='NN',
            xna_bases=selected_pair,
            xna_base_pairs_override=xna_base_pairs,
        )
        if train_strand.lower() == 'auto':
            reference_labels = set()
            for record in SeqIO.parse(xfasta_path, 'fasta'):
                match = re.search(r'XPOS\[([^]]+)\]', record.description)
                if match:
                    reference_labels.update(
                        item.split(':', 1)[0]
                        for item in match.group(1).split('-')
                        if item
                    )
            complement_label = xna_base_rc(mod_base_train, xna_base_pairs)
            if mod_base_train in reference_labels:
                train_strand = '+'
            elif complement_label in reference_labels:
                train_strand = '-'
            else:
                raise ValueError(
                    f'Cannot resolve strand for {mod_base_train}: xFASTA labels are '
                    f'{sorted(reference_labels)} and complement is {complement_label}'
                )
            print(
                f'Xemora [STATUS] - Auto-selected {train_strand} strand for '
                f'{mod_base_train} from reference labels {sorted(reference_labels)}'
            )
    else:
        print('Xemora [ERROR] - XNA Reference fasta file not found. Please check file exist or file path.')
        sys.exit()

    if reuse_existing_pod5_batches:
        existing_pod5 = sorted(glob.glob(os.path.join(mod_pod_dir, '*.pod5')))
        if existing_pod5:
            print(f'Xemora [STATUS] - Reusing {len(existing_pod5)} existing POD5 batches')
        else:
            print(
                'Xemora [STATUS] - No existing POD5 batches found; '
                'building fresh batches from raw POD5 input'
            )
            xna_filetype = validate_read_directory(xna_raw_dir)
            process_reads(xna_raw_dir, xna_filetype, mod_pod_dir, pod_merge)
    else:
        # Copy or merge raw data according to pod_merge (1, 'all', or an integer).
        print('Xemora [STATUS] - Identifying raw data input type')
        xna_filetype = validate_read_directory(xna_raw_dir)
        process_reads(xna_raw_dir, xna_filetype, mod_pod_dir, pod_merge)

    #List of pod5 files in raw directory (meant for batching data in future)
    mod_raw_list = sorted(file for file in list_raw_data(mod_pod_dir) if file.endswith('.pod5'))
    print('mod_raw_list is', mod_raw_list)
    if require_existing_basecalls:
        missing_basecalls = [
            os.path.join(mod_bc_dir, os.path.splitext(name)[0] + '.bam')
            for name in mod_raw_list
            if not os.path.isfile(os.path.join(mod_bc_dir, os.path.splitext(name)[0] + '.bam'))
        ]
        if missing_basecalls:
            raise FileNotFoundError(
                'Missing basecall BAMs for existing POD5 batches:\n  '
                + '\n  '.join(missing_basecalls)
            )

    #Starting the remora dataset merge command
    merge_cmd_base = 'remora dataset merge'
    chunk_files = [] #list to store the chunk names

    # Paths for intermediate and final merged chunk files
    initial_merged_chunk = os.path.join(mod_chunk_dir, f'{chunk_prefix}_{mod_base_train}_initial_merged_chunk.npz')
    temp_merged_chunk_file = os.path.join(mod_chunk_dir, f'{chunk_prefix}_{mod_base_train}_temp_merged_chunk.npz')
    final_merged_chunk = os.path.join(
        mod_chunk_dir,
        f'{chunk_prefix}_{mod_base_train}_bc_anchor_chunks.npz',
    )

    # Remove pre-existing merged chunk files
    for file_path in [initial_merged_chunk, temp_merged_chunk_file, final_merged_chunk]:
        if os.path.exists(file_path):
            os.remove(file_path)

    processing_start_time = time.time()
    for pod_file in mod_raw_list:
        pod_name = os.path.splitext(os.path.basename(pod_file))[0]

        #Perform batch processing for basecaling, MM2 alignment, bed file generation, etc
        batch_file_processing(
            pod_name,
            mod_pod_dir,
            mod_bc_dir,
            mod_bam_dir,
            mod_chunk_dir,
            os.path.join(ref_dir, 'x' + os.path.basename(xna_ref_fasta)),
            'mod',
            chunk_output_path=(
                final_merged_chunk if len(mod_raw_list) == 1 else None
            ),
        )

        if merge_chunk_dir == True:
            chunk_file = (
                final_merged_chunk
                if len(mod_raw_list) == 1
                else os.path.join(
                    mod_chunk_dir,
                    f'{chunk_prefix}_{mod_base_train}_{pod_name}_bc_anchor_chunks.npz',
                )
            )
            chunk_files.append(chunk_file)
    processing_finish_time = time.time()

    # Validate merge_chunk_option
    if merge_chunk_option not in ["bulk", "iterative"]:
        print("Xemora [ERROR] - Chunk merge method either not specified or incorrect, please verify merge_chunk_option is set to either 'bulk' or 'iterative'")
        sys.exit(1)

    start_time = time.time()
    if merge_chunk_dir:
        print('Xemora [STATUS] - Merging modifed chunk directory')

        # A single batch is generated directly at the final output path, avoiding
        # a duplicate copy while leaving all pre-existing files untouched.
        if len(chunk_files) == 1:
            if not os.path.isfile(final_merged_chunk):
                raise FileNotFoundError(
                    f'Single-batch chunk output was not generated: {final_merged_chunk}'
                )
            print(
                'Xemora [STATUS] - Single batch generated directly at',
                final_merged_chunk,
            )

        # Merge all chunk files at once
        elif merge_chunk_option == "bulk":
            if len(chunk_files) >= 2:
                merge_cmd = merge_cmd_base + ' ' + ' '.join(f'--input-dataset {chunk_file} '+chunk_num+'_000' for chunk_file in chunk_files)
                merge_cmd += ' --output-dataset ' + final_merged_chunk
                os.system(merge_cmd)
                print('Xemora [STATUS] - Merged chunk file generated at', final_merged_chunk)
            else:
                print("Xemora [STATUS] - Not enough chunk files to merge")

        # Merge chunk files iteratively (2 files at a time)
        elif merge_chunk_option == "iterative":
            if len(chunk_files) >= 2:
                # Initial merge of the first two chunk files
                initial_merge_cmd = f"{merge_cmd_base} --input-dataset {chunk_files[0]} "+chunk_num+f"_000 --input-dataset {chunk_files[1]} "+chunk_num+f"_000 --output-dataset {initial_merged_chunk}"
                os.system(initial_merge_cmd)
                print('Initial chunk file made')
                merged_chunk_file = initial_merged_chunk

                # Iteratively merge remaining chunk files
                for chunk_file in chunk_files[2:]:
                    merge_cmd = f"{merge_cmd_base} --input-dataset {merged_chunk_file} "+chunk_num+f"_000 --input-dataset {chunk_file} "+chunk_num+f"_000 --output-dataset {temp_merged_chunk_file} "
                    print(merge_cmd)
                    os.system(merge_cmd)
                    # Move the temp merged chunk to be the new merged chunk
                    merged_chunk_file = temp_merged_chunk_file

                # Rename the final merged chunk file
                os.rename(merged_chunk_file, final_merged_chunk)
                os.remove(initial_merged_chunk)
                print('Xemora [STATUS] - Merged chunk file generated at', final_merged_chunk)
            else:
                print("Xemora [STATUS] - Not enough chunk files to merge")

    end_time = time.time()
    print('Took', processing_finish_time - processing_start_time, 'to finish processing files')
    print('Took', end_time - start_time, 'to finish merging chunk files')

if __name__ == '__main__':
    main()
