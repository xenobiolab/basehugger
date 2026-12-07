
########################################################################
########################################################################
"""
xr_tools.py

Shared helper utilities for xFASTA header parsing, XNA base reverse-complement
lookup, and BAM/FASTA validation.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""
########################################################################
########################################################################

import pandas as pd
import os
import glob
import json
import pysam
from pathlib import Path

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


def check_xfasta_format(xfasta_file,standard_bases): 
    xfasta_header=False
    xna_in_sequence = False 
    with open(xfasta_file, "r") as fh:
        for line in fh:
            #Get header
            if line[0]=='>':
                header = line
                if 'XPOS[' in header: 
                    xfasta_header=True
                
            #Get sequence
            if line[0]!='>':
            
                #Make all upper case
                uline = line.upper()
                
                #Look for non-standard base
                diff = list(set(uline.replace('\n',''))-(set(standard_bases)))
                
                #This sequence contains an XNA
                if len(diff)>0:
                    xna_in_sequence = True 
    if xfasta_header==True and xna_in_sequence == False: 
        return True 
    else: 
        return False

#Scans directory and subdirectory to get proper fast5 file path. Not explicitly handled with pod5 commands
def get_fast5_subdir(fast5_dir): 
    path = os.path.normpath(os.path.expanduser(fast5_dir))
    if os.path.exists(path):
        fast5_files = list(Path(path).rglob("*.fast5" ))
        if len(fast5_files)>0:
            fast5_subdir = os.path.dirname(fast5_files[0])
            print('Basehugger [STATUS] - Found '+str(len(fast5_files))+' fast5 files in '+fast5_dir)
            return fast5_subdir
        else: 
            print('Basehugger [ERROR] - Could not find Fast5 files in specified directory. Check .fast5 exist.')
            return False
    else: 
        print('Basehugger [ERROR] - Could not find Fast5 directory. Check path')
        return False

def get_pod5_subdir(pod5_dir): 
    path = os.path.normpath(os.path.expanduser(pod5_dir))
    if os.path.exists(path):
        pod5_files = list(Path(path).rglob("*.pod5" ))
        if len(pod5_files)>0:
            pod5_subdir = os.path.dirname(pod5_files[0])
            print('Basehugger [STATUS] - Found '+str(len(pod5_files))+' POD5 files in '+pod5_dir)
            return pod5_subdir
        else: 
            print('Basehugger [ERROR] - Could not find POD5 files in specified directory. Check .pod5 exist.')
            return False
    else: 
        print('Basehugger [ERROR] - Could not find POD5 directory. Check path')
        return False

#Check if working directory exists, if not create it. 
def check_make_dir(directory):
    directory = os.path.expanduser(directory)
    if not os.path.isdir(directory):
        os.makedirs(directory)
        print('Basehugger [STATUS] - Required directory not found. Creating directory: '+directory)
    return directory

#Fast5 to pod5 conversion
def cod5_to_fast5(fast5_input, pod5_output):
    cmd = 'pod5 convert fast5 '+fast5_input+'/*.fast5 -o '+pod5_output
    os.system(cmd)

#Merge pod5 files
def pod5_merge(pod5_input, merged_pod5):
    cmd = 'pod5 merge '+ pod5_input+'/*.pod5 -o ' + merged_pod5
    os.system(cmd)

def filter_reads_by_quality(input_bam, quality_threshold):
    """
    Filter reads by quality score in a BAM file.

    Parameters:
    input_bam (str): Path to the input BAM file.
    quality_threshold (float): Quality score threshold. Reads with quality score lower than this will be removed.
    """
    
    output_bam = os.path.dirname(input_bam)+'/qs_filt.bam'

    # Open the input BAM file
    bamfile = pysam.AlignmentFile(input_bam, "rb")
    
    # Open the output BAM file
    outfile = pysam.AlignmentFile(output_bam, "wb", header=bamfile.header)

    for read in bamfile:
        # Extract the quality score from the read's optional fields
        qs_tag = read.get_tag('qs:f') if read.has_tag('qs:f') else None
        
        if qs_tag and qs_tag >= quality_threshold:
            outfile.write(read)

    bamfile.close()
    outfile.close()

    return output_bam

#BAM file primary read filter 
def filter_primary_alignments(input_bam, output_bam):
    print(os.path.dirname(input_bam))
    cmd = 'samtools sort -o ' + os.path.dirname(input_bam)+'/bam_sorted.bam ' + input_bam #extract system path from input bam 
    os.system(cmd)
    cmd = 'samtools index ' + os.path.dirname(input_bam)+'/bam_sorted.bam'  #creates index file for BAM
    os.system(cmd)
    with pysam.AlignmentFile(os.path.dirname(input_bam)+'/bam_sorted.bam', "rb") as infile, \
         pysam.AlignmentFile(output_bam, "wb", header=infile.header) as outfile:

        for read in infile:
            if not read.is_secondary and not read.is_supplementary and not read.is_unmapped:
                outfile.write(read)

    print(f"Filtered BAM file saved to {output_bam}")
