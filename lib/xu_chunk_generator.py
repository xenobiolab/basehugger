"""
xu_chunk_generator.py 

Runs necessary parts of chunk generation pipeline while appropriately labelling 
as modified or unmodified using Remora. Effectively Basehugger Basecall prior to 
Remora validate and data analysis 

By: J. R. Sumabat, G. M. Loia
Updated: 12/6/26
"""

import os
import sys
# Make the repo root (xu_/sb_ scripts, hyperparams and lib/) importable when run from any folder
BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
_bh_paths = [BASEHUGGER_ROOT]
sys.path[1:1] = [p for p in _bh_paths if p not in sys.path]

#Imports
from lib.xu_helper_scripts.xu_dynamic_parameter_utils import setup_simple_parameter_overrides

#Inputs 
working_dir = '/path/to/working_dir'

xna_raw_dir = '/path/to/xna_pod5'

xna_ref_fasta = '/path/to/xna_reference.fa'

dna_raw_dir = '/path/to/dna_pod5'
#dna_ref_fasta = xna_ref_fasta
dna_ref_fasta = '/path/to/dna_reference.fa'

#Parameters

# Can be either 'mod', 'can', or 'both'. Both requires all entry fields above to be made 
chunk_type = 'both'

mod_base = 'P' 

can_base = 'N' 

#Alternative basepairs written in 'purine pyrimidine' order
#xna_base_pairs = ['BS','PZ','JV','XK']
xna_base_pairs = ['DP','BS','JV','XK']

#Max number of reads to basecall using Dorado. If '', basecalls all the data
max_reads = '' 

#Path to ONT kmer table, used during chunk generation
kmer_table_path = 'kmers/9mer_10.4.1.csv'

#Extent of chunk context (centered around modified base) 
chunk_context = '50 50'

#Extent of Kmer content (-,+) to store for model training
kmer_context ='4 4' 

#Basecall anchor chunks 
bc_anchor = True

#Max chunks per read to extract, try to minimize this or else it can cause memory allocation issues 
max_chunks = 61 

overwrite_pod = True

#Re-basecall pod5 file. Required if new reference files are being used. 
basecall_pod = False

#Re-generate training or basecalling chunks.
regenerate_chunks = True

#Chunk merging parameters
remerge_chunks = True  # Whether to remerge chunks if they already exist
chunk_num = '500000'  # Number of chunks to use in merged dataset
balance_chunks = True  # Whether to balance chunks during merging

mod_chunk_range = 30
mod_chunk_shift = 0 

can_chunk_range = 0 
can_chunk_shift = 0 

############################################################
#Dorado Base caller configuration

#Path to guppy basecaller
dorado_path = '/path/to/dorado/bin/dorado'

#Output fasta of basecalls in addition to bam 
output_bc_fasta = True

#Dorado model file, inputs are either a model path or 'fast', 'hac', or 'sup' for automatic model selection (Default: 'sup')
#dorado_model = 'fast'
dorado_model = 'sup'

#################DORADO BASECALLING Parameters################################

#Max reads to basecall (default = 0 == all reads)
max_reads = 0 

#Q-score filtering threshold for reads during basecalling
min_qscore = 7

#Q-score filtering threshold of basecalled reads (default = 7)
min_qscore_analysis = 7

#File path to set of specific readIDs to basecall; must be new line delimied (default = ''). Will not be used if basecall_by_cluster is set. 
filter_readIDs = ''
########################################################################

# Methods

# Step 0: FASTA to xFASTA conversion
def xfasta_conversion(fasta_file, ref_dir):
    """
    Converts an XNA-containing FASTA file to an xFASTA file format using the 
    xr_fasta2x_rc.py script.

    Parameters: 
    fasta_file (str): File path to the XNA-containing FASTA file.
    ref_dir (str): Directory where the xFASTA file will be saved.

    Returns:
    str: File path to the generated xFASTA file.
    """
    if os.path.isfile(os.path.expanduser(fasta_file)):
        xfasta_filepath = os.path.join(ref_dir, 'x'+os.path.basename(fasta_file))
        cmd = sys.executable+' '+os.path.join(BASEHUGGER_ROOT, 'lib', 'xr_scripts', 'xr_fasta2x_rc.py')+' '+os.path.expanduser(fasta_file)+' '+xfasta_filepath
        os.system(cmd)
        return xfasta_filepath
    else: 
        print('Basehugger  [ERROR] - Reference fasta xna file not found. Please check if the file exists or verify the file path.')
        sys.exit()

def validate_read_directory(raw_dir):
    """
    Validates the input directory to ensure it contains only FAST5 or POD5 files.

    Parameters:
    raw_dir (str): Directory containing FAST5 or POD5 files.

    Returns: 
    str: The file type present in the directory (either 'fast5' or 'pod5').
    """
    directory_exists = os.path.isdir(raw_dir)
    homogenous_files = True
    filetype = ""
    if directory_exists:
        directory_files = os.listdir(raw_dir)
        ext_list = []
        for file in directory_files:
            ext = file.split('.')[-1]
            ext_list.append(ext)
        uniques = list(set(ext_list))
        if (len(uniques) != 1):
            homogenous_files = False
            print('Basehugger [STATUS] - Passed reads directory not homogeneous. File types found: {}'.format(uniques))
        else:
            filetype = uniques[0]
            
    return filetype
    
# Fast5 to pod5 conversion
def cod5_to_fast5(fast5_input, pod_dir, overwrite_pod):
    """
    Converts a directory of FAST5 files to a single POD5 file using the pod5 package.

    Parameters: 
    fast5_input (str): Directory containing FAST5 raw data.
    pod_dir (str): Directory for outputted single POD5 file.
    overwrite_pod (bool): Parameter to allow overwriting the merged POD5 file.

    Returns:
    str: File path to the merged POD5 file.
    """
    pod5_output = os.path.join(pod_dir, os.path.basename(fast5_input)+'.pod5')
    if overwrite_pod or not os.path.exists(pod5_output):
        cmd = 'pod5 convert fast5 --force-overwrite '+fast5_input+'/*.fast5 -o '+pod5_output
        os.system(cmd)
    else:
        print('Basehugger [STATUS] - Skipping FAST5 conversion')
    return pod5_output

# Merge pod5 files
def pod5_merge(pod5_input, pod_dir, overwrite_pod):
    """
    Merges multiple POD5 files into a single POD5 file using the pod5 package.

    Parameters: 
    pod5_input (str): Directory containing POD5 raw data.
    pod_dir (str): Directory for outputted single POD5 file.
    overwrite_pod (bool): Parameter to allow overwriting the merged POD5 file.

    Returns:
    str: File path to the merged POD5 file.
    """
    merged_pod5 = os.path.join(pod_dir, os.path.basename(pod5_input)+'.pod5')
    if overwrite_pod or not os.path.exists(merged_pod5):
        cmd = 'pod5 merge --force-overwrite '+ pod5_input+'/*.pod5 -o ' + merged_pod5
        os.system(cmd)
    else:
        print('Basehugger [STATUS]- Skipping POD5 merge')
    return merged_pod5
    
def dorado_basecall(dorado_path, dorado_model, min_qscore, pod_dir, bam_directory, basecall_pod, max_reads, filter_readIDs):
    """
    dorado_basecall takes in various inputs needed to run the Dorado basecaller
    and returns the file path to the generated BAM file 
    
    Parameters: 
    dorado_path - file pathway to Dorado
    dorado_model - canonical model to use for basecalling, refer to xr_params for more info
    xfasta_path - file pathway to an xFASTA file 
    min_qscore - minimum read quality score to allow in BAM file, set in xr_params
    pod_dir - inputted POD5 file or directory to basecall 
    bam_directory - desired output directory for outputted BAM file. 
    basecall_pod - parameter allowing for basecalling to be repeated
    max_reads - maxium number of reads to basecall, default all. In xr_params
    filter_readIDs -  file path to new line delimited readIDs, default: all

    Returns:
    output_bam - BAM file output file pathway
    """
    output_bam = os.path.join(bam_directory, 'bc.bam')
    
    if basecall_pod or not os.path.exists(output_bam):
        print('Basehugger [STATUS] Performing basecalling using Dorado')
        #Base arguments
        dorado_args = f'--no-trim --emit-moves  {pod_dir}'

        #Optional arguments
        if filter_readIDs: 
            dorado_args +=f' -l {filter_readIDs}'
        if max_reads:
            dorado_args +=f' -n {max_reads}'
        if min_qscore: 
            dorado_args +=f' --min-qscore {min_qscore}'

        #Dorado command 
        cmd = f'{dorado_path} basecaller {dorado_model} {dorado_args} > {output_bam}'
        os.system(cmd) 
        return output_bam
        
    else:
        print('Basehugger [STATUS] - Skipping POD5 basecalling for modified bases.')
        return output_bam

def minimap2_aligner(input_bam, xfasta_path, bam_directory):
    """
    minimap2_aligner takes in a bam file from Dorado basecaller and outputs a new 
    aligned bam file using an xFASTA formatted file 

    Parameters:
    input_bam - file path to bam file to align
    xfasta_path - file pathway to xFASTA file to align basecalls to 
    bam_directory - output file pathway for aligned BAM file 

    Returns: 
    aligned_bam - minimap2 aligned bam file 
    """
    aligned_bam = os.path.join(bam_directory, 'aligned.BAM')
    cmd = 'samtools fastq -T "*" '+input_bam+ ' | minimap2 -y -ax map-ont --score-N 0 --secondary no --sam-hit-only --MD '+xfasta_path+ ' - | samtools view -F0x800 -bho ' +aligned_bam
    os.system(cmd)
    
    return aligned_bam

# Step 4: Bed file generation 
def bed_gen(input_fasta, xna_base, sub_base, chunk_range, chunk_shift): 
    """
    bed_gen takes in an xFASTA file, xna base, a base to substitute with the 
    xna base, region for analysis around focus, and shift from focus to generate 
    BED files with the regions to perform Remora chunk generation on both forward 
    and reverse strands.
    
    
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
        output_bed = os.path.join(os.path.dirname(input_fasta), sub_base+'.bed')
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

def generate_mod_chunks(pod_file, bam_file, chunk_dir, bed_file, mod_base, kmer_context, kmer_table_path, regenerate_chunks, bc_anchor):
    """
    Prepares and runs a Remora command to generate chunks for modified base analysis.

    Parameters:
    pod_file (str): Merged POD5 file path.
    bam_file (str): BAM file generated from POD5 file basecalling.
    bed_file (str): BED file specifying the regions to analyze.
    mod_base (str): Modified base to perform inference on, defined in xr_params.
    kmer_context (str): k-mer context to use, defined in xr_params.
    kmer_table_path (str): Path to the k-mer table, defined in xr_params.
    regenerate_chunks (bool): Parameter to allow chunk files to be regenerated.

    Returns: 
    str: File path to the generated Remora chunk file.
    """
    chunk_file = os.path.join(chunk_dir, 'mod_chunks.npz')
    if regenerate_chunks:
        print('Basehugger  [STATUS] - Generating chunks for modified basecalling.')
        cmd = 'remora \
          dataset prepare \
          '+pod_file+' \
          '+bam_file+' \
          --output-remora-training-file '+chunk_file+' \
          --focus-reference-positions '+bed_file+' \
          --mod-base '+mod_base+' '+mod_base+' \
          --kmer-context-bases '+kmer_context+' \
          --refine-kmer-level-table '+kmer_table_path+' \
          --refine-rough-rescale '+' \
          --motif '+can_base+' 0 \
          --chunk-context '+chunk_context+' \
          --max-chunks-per-read '+str(max_chunks)

        if bc_anchor:
            cmd += ' --basecall-anchor'
        os.system(cmd)
        return chunk_file
    else:
        print('Basehugger [STATUS] - Skipping modified chunk generation')
        return chunk_file

def generate_can_chunks(pod_file, bam_file, chunk_dir, bed_file, can_base, kmer_context, kmer_table_path, regenerate_chunks):
    """
    Prepares and runs a Remora command to generate chunks for canonical base analysis.

    Parameters:
    pod_file (str): Merged POD5 file path.
    bam_file (str): BAM file generated from POD5 file basecalling.
    bed_file (str): BED file specifying the regions to analyze.
    can_base (str): Canonical base to perform inference on, defined in xr_params.
    kmer_context (str): k-mer context to use, defined in xr_params.
    kmer_table_path (str): Path to the k-mer table, defined in xr_params.
    regenerate_chunks (bool): Parameter to allow chunk files to be regenerated.

    Returns: 
    str: File path to the generated Remora chunk file.
    """
    chunk_file = os.path.join(chunk_dir, 'can_chunks.npz')
    if regenerate_chunks:
        print('Basehugger [STATUS] - Generating chunks for canonical basecalling.') 
        cmd = 'remora \
            dataset prepare \
            '+pod_file+' \
            '+bam_file+' \
            --output-remora-training-file '+chunk_file+' \
            --focus-reference-positions '+bed_file+' \
            --max-chunks-per-read '+str(2*mod_chunk_range+1)+' \
            --mod-base-control \
            --motif '+can_base+' 0 \
            --kmer-context-bases '+kmer_context+' \
            --refine-kmer-level-table '+kmer_table_path+' \
            --refine-rough-rescale '+' \
            --chunk-context '+chunk_context+' \
            --max-chunks-per-read '+str(max_chunks)
        cmd += ' --metadata chunk_shift='+str(can_chunk_shift)
        os.system(cmd)
    else:
        print('Basehugger [STATUS] - Skipping canonical chunk generation')
    
    return chunk_file

def merge_chunks(chunk_dir, balance_chunks):
    """
    Merges modified and canonical chunks into a single training dataset.

    Parameters:
    chunk_dir (str): Directory containing chunk files.
    mod_chunks (str): File path to the modified chunks.
    can_chunks (str): File path to the canonical chunks.
    balance_chunks (bool): Parameter to balance chunks during merging.

    Returns:
    str: File path to the merged training chunk dataset.
    """
    training_chunks = os.path.join(chunk_dir, 'training_chunks.npz')
    if remerge_chunks:
        print('Basehugger [STATUS] - Merging chunks for training.')
        if balance_chunks:
            cmd = 'remora \
              dataset merge \
              --balance \
              --input-dataset '+os.path.join(chunk_dir,'mod_chunks.npz')+' '+chunk_num+'_000 \
              --input-dataset '+os.path.join(chunk_dir,'can_chunks.npz')+' '+chunk_num+'_000 \
              --output-dataset '+os.path.join(chunk_dir,'training_chunks.npz')
            os.system(cmd)
        else:
            cmd = 'remora \
              dataset merge \
              --input-dataset '+os.path.join(chunk_dir,'mod_chunks.npz')+' '+chunk_num+'_000 \
              --input-dataset '+os.path.join(chunk_dir,'can_chunks.npz')+' '+chunk_num+'_000 \
              --output-dataset '+os.path.join(chunk_dir,'training_chunks.npz')
            os.system(cmd)
    else: 
        print('Basehugger [STATUS] - Skipping modified and canonical chunk merging')
    return training_chunks

def fetch_xna_pos(xm_header):
    pos=xm_header[xm_header.find('XPOS[')+5:-1].split('-')
    xpos = [x.split(':') for x in pos]
    return xpos

def xna_base_rc(xna_base, xna_bp): 
    for x in xna_bp: 
        if xna_base in x:
            if len(x)>1:
                xx=list(x)
                xx.remove(xna_base)
                xrc=xx[0]
            else:
               xrc=False
    return xrc

def check_make_dir(directory):
    directory = os.path.expanduser(directory)
    if not os.path.isdir(directory):
        os.makedirs(directory)
        print('Basehugger [STATUS] - Required directory not found. Creating directory: '+directory)
    return directory

def main(working_dir, xna_raw_dir, xna_ref_fasta, dna_raw_dir, dna_ref_fasta):
    """
    need: file path checks verifying files exist 
    """
    # Ensure working_dir is defined for all cases
    if not working_dir:
        print("Error: working_dir must be defined.")
        return

    

    working_dir = check_make_dir(working_dir)
    
    ref_dir = check_make_dir(os.path.join(working_dir,'references'))
    chunk_dir = check_make_dir(os.path.join(working_dir,'chunks'))

    if chunk_type == 'mod' or chunk_type =='both':
    
        #Check input file paths
        # Check xna_raw_dir
        if not xna_raw_dir:
            print("[ERROR] - xna_raw_dir is not defined or is empty.")
            sys.exit()
        elif not os.path.exists(xna_raw_dir):
            print(f"[ERROR] - The directory specified in xna_raw_dir ('{xna_raw_dir}') does not exist.")
            sys.exit()

        #Generate preprocessing directory for modified files 
        mod_dir = check_make_dir(os.path.join(working_dir,'modified_preprocess'))
        mod_pod_dir = check_make_dir(os.path.join(mod_dir,'pod5'))
        mod_bam_dir = check_make_dir(os.path.join(mod_dir,'bam'))

        # Check xna_ref_fasta
        if not xna_ref_fasta:
            print("[ERROR] - xna_ref_fasta is not defined or is empty.")
            sys.exit()
        elif not os.path.exists(xna_ref_fasta):
            print(f"[ERROR] - The file specified in xna_ref_fasta ('{xna_ref_fasta}') does not exist.")
            sys.exit()

        #Generate xFASTA file 
        mod_xfasta = xfasta_conversion(xna_ref_fasta, ref_dir)

        # Verify only one file type in raw data directories 
        mod_filetype = validate_read_directory(xna_raw_dir)

        # For modified dataset
        if mod_filetype == 'fast5':
            mod_merged_pod5 = cod5_to_fast5(xna_raw_dir, mod_pod_dir, overwrite_pod)
        elif mod_filetype == 'pod5':
            mod_merged_pod5 = pod5_merge(xna_raw_dir, mod_pod_dir, overwrite_pod)
        else:
            print('Basehugger [ERROR] - filetype in XNA raw data directory is not POD5 or FAST5, please check if your directory is correct') 
            sys.exit()

        #Perform basecalling using Dorado
        mod_bc_bam = dorado_basecall(os.path.expanduser(dorado_path), dorado_model, min_qscore, mod_merged_pod5, mod_bam_dir, basecall_pod, max_reads, filter_readIDs) # Modified dataset

        # Align with minimap2 
        mod_aligned_bam = minimap2_aligner(mod_bc_bam, mod_xfasta, mod_bam_dir)

        #Generate BED file for region to analyze 
        mod_bed_file = bed_gen(mod_xfasta, mod_base, mod_base, mod_chunk_range, mod_chunk_shift)

        #Generate Remora chunks
        mod_chunk_path = generate_mod_chunks(mod_merged_pod5, mod_aligned_bam, chunk_dir, mod_bed_file, mod_base, kmer_context, kmer_table_path, regenerate_chunks, bc_anchor)
    
    if chunk_type == 'can' or chunk_type == 'both': 
        #Check input file paths
        # Check xna_raw_dir
        if not dna_raw_dir:
            print("[ERROR] - dna_raw_dir is not defined or is empty.")
            sys.exit()
        elif not os.path.exists(dna_raw_dir):
            print(f"[ERROR] - The directory specified in dna_raw_dir ('{dna_raw_dir}') does not exist.")
            sys.exit()

        # Check xna_ref_fasta
        if not dna_ref_fasta:
            print("[ERROR] - dna_ref_fasta is not defined or is empty.")
            sys.exit()
        elif not os.path.exists(xna_ref_fasta):
            print(f"[ERROR] - The file specified in xna_ref_fasta ('{xna_ref_fasta}') does not exist.")
            sys.exit()
    
        #Generate preprocessing directories for canonical files 
        can_dir = check_make_dir(os.path.join(working_dir, 'canonical_preprocess'))
        can_pod_dir = check_make_dir(os.path.join(can_dir, 'pod5'))
        can_bam_dir = check_make_dir(os.path.join(can_dir, 'bam'))

        #Generate xFASTA file 
        can_xfasta = xfasta_conversion(dna_ref_fasta, ref_dir) # Canonical dataset xFASTA file

        # Verify only one file type in raw data directories 
        can_filetype = validate_read_directory(dna_raw_dir)

        # For canonical dataset
        if can_filetype == 'fast5':
            can_merged_pod5 = cod5_to_fast5(dna_raw_dir, can_pod_dir, overwrite_pod)
        elif can_filetype == 'pod5':
            can_merged_pod5 = pod5_merge(dna_raw_dir, can_pod_dir, overwrite_pod)
        else:
            print('[ERROR] - filetype in DNA raw data directory is not POD5 or FAST5, please check if your directory is correct') 
            sys.exit()

        #Perform basecalling using Dorado
        can_bc_bam = dorado_basecall(os.path.expanduser(dorado_path), dorado_model, min_qscore, can_merged_pod5, can_bam_dir, basecall_pod, max_reads, filter_readIDs)
        
        # Align with minimap2 
        can_aligned_bam = minimap2_aligner(can_bc_bam, can_xfasta, can_bam_dir)

        #Generate BED file for region to analyze 
        can_bed_file = bed_gen(can_xfasta, mod_base, can_base, can_chunk_range, can_chunk_shift) # Can shift and range variables don't exist yet, ask Jorge if useful for single-context training 

        #Generate Remora Chunks
        can_chunk_path = generate_can_chunks(can_merged_pod5, can_aligned_bam, chunk_dir, can_bed_file, can_base, kmer_context, kmer_table_path, regenerate_chunks)

    if chunk_type == 'only_merge':
        #Merge chunk logic here
        merged_XNA_DNA_chunks = merge_chunks(chunk_dir, balance_chunks)

if __name__ == "__main__":
    main(working_dir, xna_raw_dir, xna_ref_fasta, dna_raw_dir, dna_ref_fasta)

