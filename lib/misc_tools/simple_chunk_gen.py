"""
simple_chunk_gen.py

Configuration and helper script for standalone Remora chunk generation.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
import sys
import pysam

# Can be either 'mod', 'can', or 'both'. Both requires all entry fields above to be made 
chunk_type = 'mod'

mod_base = 'P' 

can_base = 'N' 

#Alternative basepairs written in 'purine pyrimidine' order
#xna_base_pairs = ['BS','PZ','JV','XK']
xna_base_pairs = ['DP','BS','JV','XK']

#Max number of reads to basecall using Dorado. If '', basecalls all the data
max_reads = '' 

#Path to ONT kmer table, used during chunk generation
kmer_table_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'kmers', '9mer_10.4.1.csv')

#Extent of chunk context (centered around modified base) 
chunk_context = '50 50'

#Extent of Kmer content (-,+) to store for model training
kmer_context ='4 4' 

max_chunks = 61

bc_anchor = True

pod5 = '/path/to/reads.pod5'

bam = '/path/to/aligned.bam'

output = '/path/to/output_chunks.npz'

bed = '/path/to/positions.bed'

def is_sorted_bam(bam_path):
    """Check if BAM file is coordinate-sorted."""
    with pysam.AlignmentFile(bam_path, "rb") as bamfile:
        hd = bamfile.header
        return hd.get('HD', {}).get('SO') == 'coordinate'

def is_indexed_bam(bam_path):
    """Check if BAM index exists (.bai)."""
    return os.path.exists(bam_path + ".bai") or os.path.exists(bam_path.replace('.bam', '.bai'))

def sort_and_index_bam(input_bam):
    """Sort and index BAM file, saving as <input_basename>_sorted.bam"""
    sorted_bam = input_bam.replace('.bam', '_sorted.bam')
    sort_cmd = f"samtools sort -o {sorted_bam} {input_bam}"
    index_cmd = f"samtools index {sorted_bam}"
    print("Sorting BAM file...")
    os.system(sort_cmd)
    print("Indexing BAM file...")
    os.system(index_cmd)
    return sorted_bam

# Check BAM sorting and indexing
if not is_sorted_bam(bam) or not is_indexed_bam(bam):
    bam = sort_and_index_bam(bam)

cmd = 'remora \
  dataset prepare \
  '+pod5+' \
  '+bam+' \
  --output-remora-training-file '+output+' \
  --focus-reference-positions '+bed+' \
  --kmer-context-bases '+kmer_context+' \
  --refine-kmer-level-table '+kmer_table_path+' \
  --refine-rough-rescale '+' \
  --chunk-context '+chunk_context+' \
  --max-chunks-per-read '+str(max_chunks)+'\
  --offset '+'0'

if bc_anchor:
    cmd += ' --basecall-anchor'

if chunk_type =='can':
    cmd += ' --mod-base-control'
if chunk_type == 'mod':
    cmd += ' --mod-base '+mod_base+' '+mod_base
print(cmd)
os.system(cmd)
