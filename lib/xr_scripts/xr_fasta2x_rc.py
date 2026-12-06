########################################################################
########################################################################
"""
xr_fasta2x_rc.py

Converts FASTA sequences containing XNA bases into xFASTA format (replacing
XNA bases with canonical/N placeholders and recording positions in `XPOS[...]`
headers) and handles XNA reverse-complement pairing.

By: J. R. Sumabat, G. M. Loia, H. Kawabe, N. Kaplan, and J. A. Marchand
Updated: 12/6/26
"""
########################################################################
########################################################################


import sys
import numpy as np
from xr_tools import *
from Bio.Seq import Seq
from Bio import SeqIO
import os


import numpy as np

#Standard basepairs written in 'purine pyrimidine' order
standard_base_pairs = ['AT','GC', 'NN']

#Convert this to set
standard_bases = np.concatenate(list(list(i) for i in standard_base_pairs))

#Alternative basepairs written in 'purine pyrimidine' order
# Select only one P-containing chemistry mapping at a time:
#   'DP' — Ds/Diol-Px pair; P represents Diol-Px (Pxd).
#   'PZ' — P/Zn pair; P represents P and Z represents Zn.
# xna_base_pairs = ['BS', 'PZ', 'JV', 'XK']
xna_base_pairs = ['DP','BS','JV','XK']

#Specify canonical base substitution desired for xFASTA generation here
confounding_pairs = ['DN', 'BN', 'SN', 'PN', 'ZN', 'JC', 'VG', 'XA', 'KG']

#If XNAs are given different standard base substitutions, set them up as seperate (e.g, ['P','Z'])
xna_segmentation_model_sets = ['D','B','S','P', 'Z','JV','X', 'K', 'QW','ER']
#xna_segmentation_model_sets = ['B','S','D','P','JV','X', 'K', 'QW','ER']

#Possible XNA bases
xna_bases = np.concatenate(list(list(i) for i in xna_base_pairs))

############################XFASTA GENERATION###########################
#Fasta2x - write sequences to xfasta even if they do no contain XNAs. Default = False 
write_no_xna_seq = False

#Fasta2x - Write gaps in place of XNAs in fasta reference file for null testing
write_gaps = False


def convert_fasta_to_xfasta(
    input_fasta,
    output_fasta,
    conf_bases=None,
    xna_bases=None,
    xna_base_pairs_override=None,
):
    """
    Convert FASTA file to xFASTA format.
    
    Parameters:
    input_fasta (str): Path to input FASTA file
    output_fasta (str): Path to output xFASTA file
    conf_bases (str, optional): Confounding bases override
    xna_bases (str, optional): XNA bases override
    xna_base_pairs_override (list of str, optional): Complement mapping supplied
        by a calling pipeline. Standalone calls retain this module's defaults.
    """
    active_xna_base_pairs = list(
        xna_base_pairs if xna_base_pairs_override is None else xna_base_pairs_override
    )
    active_confounding_pairs = list(confounding_pairs)
    
    #Optional confounding pair override
    if conf_bases and xna_bases:
        active_confounding_pairs = [xna_bases[0]+conf_bases[0], xna_bases[1]+conf_bases[1]]
        print('[xFASTA] - Using substitution overrides '+active_confounding_pairs[0]+' and '+active_confounding_pairs[1])

    #Create writable output file
    f = open(output_fasta, "w")
    detected_xfasta_header = False 
    detected_xna = False
    require_rc_fasta = True

    # Open the input FASTA file using Biopython
    with open(input_fasta, "r") as fh:
        # Parse the FASTA file
        fasta_sequences = SeqIO.parse(fh, "fasta")
        
        for fasta in fasta_sequences:
            # Get header and sequence from the FASTA record
            header = '>' + fasta.id
            sequence = str(fasta.seq).upper()

            # Check if 'XPOS[' is in the header
            if 'XPOS[' in header:
                detected_xfasta_header = True
            
            # Look for non-standard base
            diff = list(set(sequence) - set(standard_bases))
            
            # This sequence contains an XNA
            if len(diff) > 0:
                # Set up a clean fasta sequence 
                uline_gap = sequence  # Null position
                
                # Get position of each XNA
                for x in range(len(diff)):
                    # Location of every modification 
                    x_loc = [i for i in range(len(sequence)) if sequence.startswith(diff[x], i)]
                    
                    # Subject XNA base detected 
                    xna_base = diff[x]
                    # Get base for segmentation substitution 
                    substitution_base = xna_base_rc(xna_base, active_confounding_pairs)
                    
                    # If conjugate base requires a different segmentation model
                    if xna_base_rc(xna_base, xna_segmentation_model_sets) == False:
                        require_rc_fasta = True
                    
                    # Set up output header 
                    header_x = header + '+XPOS['
                    uline_clean = sequence  # Standard base set
                    
                    # At every modification position 
                    for xi in x_loc:
                        posx = diff[x] + ':' + str(xi) + '-'
                        header_x += posx
                        uline_clean = uline_clean.replace(diff[x], substitution_base)
                        uline_gap = uline_gap.replace(diff[x], '-')
                        detected_xna = True
                    
                    # Close and write 
                    header_xw = header_x[:-1] + ']\n'
                    f.write(header_xw)
                    f.write(uline_clean + '\n')

                    # Write gaps if required
                    if write_gaps == True: 
                        header_gap = header + '+-+_GAP[]\n'
                        uline_gap = sequence  # Standard base set
                        for xi in x_loc:
                            uline_gap = uline_gap.replace(diff[x], '-')
                        f.write(header_gap)
                        f.write(uline_gap.replace('-', '') + '\n')

            # No XNA detected and writing non-XNA sequences if required
            elif len(diff) == 0 and write_no_xna_seq == True:
                f.write(header + '\n')
                f.write(sequence + '\n')

    f.close()

    if require_rc_fasta == True: 
        # Check for both .fa and .fasta extensions
        if output_fasta.endswith('.fa'):
            rc_fasta_filename = output_fasta.replace('.fa', '_rc.fasta')
        elif output_fasta.endswith('.fasta'):
            rc_fasta_filename = output_fasta.replace('.fasta', '_rc.fasta')
        else:
            raise Exception("fasta file must end with either .fa or .fasta")

        fr = open(rc_fasta_filename, "w")
        
        with open(output_fasta, "r") as fo:
            for line in fo: 
                if line[0]=='>' and 'GAP' not in line:
                    header = line
                    x_pos_base = fetch_xna_pos(header)
                    x_pos_to_rc =[]
                    for x in x_pos_base: 
                        x_base = x[0]
                        x_pos = x[1]

                        if xna_base_rc(x_base,xna_segmentation_model_sets)==False: 
                            xpr = [x_base, x_pos.replace(']','')]
                            x_pos_to_rc.append(xpr) 

                if line[0]!='>' and len(x_pos_to_rc)>0:

                    #Setup header
                    header_rc = header[0:header.find('+XPOS[')]+'+RC+XPOS['
                    #Get sequence
                    seq = line
                    #Take RC
                    seq_rc = str(Seq(seq).reverse_complement())
                    #Get Length
                    seq_len = len(seq_rc) 

                    for x in x_pos_to_rc: 
                        x_base_rc=xna_base_rc(x[0],active_xna_base_pairs)
                        x_base_rc_sub=xna_base_rc(x_base_rc,active_confounding_pairs)
                        x_base_rc_pos = seq_len-int(x[1])-1
                        seq_rc = seq_rc[0:x_base_rc_pos]+x_base_rc_sub+seq_rc[x_base_rc_pos+1:]
                        header_rc=header_rc+x_base_rc+':'+str(x_base_rc_pos-1)+'-'
                        

                    #Close and write
                    header_rc=header_rc[:-1]+']'
                    fr.write(header_rc)
                    fr.write(seq_rc+'\n')
        fr.close()
    else: 
        try: 
            rmv = output_fasta.replace('.fa','_rc')+'.fa'
            os.remove(rmv)
        except: 
            require_rc_fasta = False

    if detected_xfasta_header == True: 
        print('Xenomorph Status - [Error] Fasta input file already in xfasta format')
        fasta_input_error=True 
    else: 
        if detected_xna == False: 
            print('Xenomorph Status - [Error] No XNAs (BS/PZ/KX/JV/XY) detected in fasta input sequence.')
            fasta_input_error=True 

# Command line interface
if __name__ == "__main__":
    #Input fasta 
    input_fasta=sys.argv[1]

    #Output xfasta
    output_fasta=sys.argv[2]

    #Optional confounding pair override
    if len(sys.argv)==5: 
        conf_bases = sys.argv[3]
        xna_bases = sys.argv[4]
        convert_fasta_to_xfasta(input_fasta, output_fasta, conf_bases, xna_bases)
    else:
        convert_fasta_to_xfasta(input_fasta, output_fasta)
