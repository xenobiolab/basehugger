#!/usr/bin/env python3

"""
xu_self_align_bam.py

Workflow:
1. Take an input BAM.
2. Write a FASTA file where:
      >header = read.query_name
      sequence = original read sequence (forward orientation, regardless of FLAG 0x10)
   This FASTA will serve as the *reference* for minimap2.

3. Re-align the original BAM reads (via samtools fastq) against this FASTA using minimap2:

   samtools fastq -T '*' input.bam \
     | minimap2 -y -ax map-ont --score-N 0 --secondary=no --sam-hit-only --MD ref.fasta - \
     | samtools view -F 0x900 -bho input_self_aligned.tmp.bam

   - 0x100 = secondary
   - 0x800 = supplementary
   - 0x900 = filter both (so you keep primary alignments only)

4. Sort the self-aligned BAM and index it.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26

Usage:
    python xu_self_align_bam.py --bam input.bam
"""

import argparse
import os
import pysam
import subprocess
import sys
import tempfile


def write_fasta_from_bam(bam_path: str, fasta_path: str) -> None:
    """
    Convert BAM → FASTA using read ID as header and **original** read sequence
    (forward orientation) as FASTA sequence.

    Important:
    ----------
    - In BAM, for reads with FLAG 0x10 set, SEQ is stored reverse-complemented
      relative to the original read from FASTQ.
    - pysam.AlignmentSegment.get_forward_sequence() returns the original
      orientation sequence, undoing that reverse complement.
    """
    with pysam.AlignmentFile(bam_path, "rb") as bam_file, open(fasta_path, "w") as fasta:
        seen = set()

        for read in bam_file.fetch(until_eof=True):
            # Use only primary, mapped alignments to avoid duplicate headers
            if read.is_secondary or read.is_supplementary or read.is_unmapped:
                continue

            read_id = read.query_name
            if read_id in seen:
                continue
            seen.add(read_id)

            # Get original orientation sequence
            seq = read.get_forward_sequence()
            if seq is None:
                continue

            fasta.write(f">{read_id}\n{seq}\n")


def run_self_alignment(input_bam: str, ref_fasta: str, output_bam: str) -> None:
    """
    Run self-alignment of BAM reads against the FASTA built from those same reads.

    Pipeline:

        samtools fastq -T '*' {input_bam} \
          | minimap2 -y -ax map-ont --score-N 0 --secondary=no --sam-hit-only --MD {ref_fasta} - \
          | samtools view -F 0x900 -bho {tmp_bam}
          | samtools sort -o {output_bam} -
        samtools index {output_bam}
    """
    # Temporary unsorted BAM (primary alignments only)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_bam = os.path.join(tmpdir, "self_aligned_unsorted.bam")

        # 1) FASTQ → minimap2 → primary-only BAM
        cmd_self = (
            f"samtools fastq -T '*' {input_bam} "
            f"| minimap2 -y -ax map-ont --score-N 0 --secondary=no --sam-hit-only --MD {ref_fasta} - "
            f"| samtools view -F 0x900 -bho {tmp_bam}"
        )

        print("Running self-alignment command:")
        print(cmd_self)
        completed = subprocess.run(cmd_self, shell=True)
        if completed.returncode != 0:
            sys.exit(f"Self-alignment failed with exit code {completed.returncode}")

        # 2) Sort to final output
        print(f"Sorting self-aligned BAM to: {output_bam}")
        pysam.sort("-o", output_bam, tmp_bam)

    # 3) Index final BAM
    print(f"Indexing self-aligned BAM: {output_bam}")
    pysam.index(output_bam)


def main():
    parser = argparse.ArgumentParser(
        description="Self-align BAM reads to a FASTA built from the same BAM (original read orientation)."
    )
    parser.add_argument(
        "-b", "--bam",
        dest="bam",
        required=True,
        help="Input BAM file."
    )
    args = parser.parse_args()

    in_bam = os.path.abspath(args.bam)

    # File paths: same directory as original BAM
    bam_base = os.path.splitext(os.path.basename(in_bam))[0]
    bam_dir = os.path.dirname(in_bam)

    ref_fasta = os.path.join(bam_dir, f"{bam_base}.fasta")
    out_bam = os.path.join(bam_dir, f"{bam_base}_self_aligned.bam")

    print(f"Input BAM:            {in_bam}")
    print(f"Generated FASTA ref:  {ref_fasta}")
    print(f"Output self-aligned:  {out_bam}")

    print("\n[+] Generating FASTA reference from BAM (original read orientation)...")
    write_fasta_from_bam(in_bam, ref_fasta)

    print("[+] Running minimap2 self-alignment (primary alignments only)...")
    run_self_alignment(in_bam, ref_fasta, out_bam)

    print("\n[✓] Done.")


if __name__ == "__main__":
    main()

