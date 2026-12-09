"""
bh_prepare.py

Single-context chunk preparation for ``basehugger.py prepare``.

Turns a POD5 directory and a reference FASTA into one Remora chunk file
(.npz) around the XNA position(s), plus the aligned BAM needed later for
consensus, using the xr_* helpers in lib/xr_scripts/:

    1. FASTA -> xFASTA (XNA letters replaced by N, positions in the header)
    2. POD5 copy/merge into numbered batches          (resumable)
    3. Dorado basecalling per batch                   (skipped if BAM exists)
    4. minimap2 alignment, strand filter; optional region filter (--region-filter: reads
       cover the UB region without indels, for training sets)
    5. Reference BEDs for the extraction window: XNA positions and DNA positions
    6. Remora chunks, basecall-anchored (default) or reference-anchored (--ref-anchor):
       XNA positions labeled 1 (--mod-base), DNA positions labeled 0
       (--mod-base-control); then one merged file

Extraction window: with one XNA, [pos - range, pos + range]. With several
UBs in a reference (any type), one window from (first UB - range) to
(last UB + range); every UB in it is labeled as the chosen XNA. A shift moves
the window in read orientation.

XNA names/partners come from lib/bh_xna.py; users never set xna_base_pairs.

Limitation: only the six UBs in lib/bh_xna.py (B, Sn, P, Zn, Ds, Diol-Px) are
accepted, and each must have a partner. To prepare chunks for a new base, add
it and its partner to XNA_TABLE and PAIRS there (letter: one character, not
A/C/G/T/N or an existing letter). Models are UB-agnostic (class 4), so nothing
else changes; pass -x to inference for models whose config.json has no
"xna_classes".

By: J. R. Sumabat
Updated: 12/6/26
"""

import os
import re
import sys
import json
import glob
import shutil
import subprocess
import time

import pysam
from Bio import SeqIO

BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
_XR_SCRIPTS = os.path.join(BASEHUGGER_ROOT, 'lib', 'xr_scripts')
if _XR_SCRIPTS not in sys.path:
    sys.path.insert(0, _XR_SCRIPTS)  # xr_* modules import each other by bare name
if BASEHUGGER_ROOT not in sys.path:
    sys.path.insert(0, BASEHUGGER_ROOT)

import xr_all_context_methods as xr_methods
from xr_all_context_methods import (
    validate_read_directory,
    process_reads,
    preprocessing_reads_single,
    filter_reads_by_region,
    filter_alignment_for_basecall_anchor,
)
from lib import bh_xna
from lib.bh_setup import dorado_defaults

STANDARD_BASES = set('ACGTN')
KNOWN_XNA_LETTERS = {letter for letter, _ in bh_xna.XNA_TABLE.values()}
KMER_TABLE = os.path.join(BASEHUGGER_ROOT, 'kmers', '9mer_10.4.1.csv')
# Dorado paths come from `basehugger.py setup` (basehugger_config.json)
DEFAULT_DORADO, DEFAULT_DORADO_MODEL = dorado_defaults()
MANIFEST_NAME = 'basehugger_prepare.json'


def log(message):
    print(f'Basehugger [Prepare] - {message}', flush=True)


def tool_path(name):
    """Prefer the executable from the running Python environment, then PATH."""
    env_tool = os.path.join(os.path.dirname(sys.executable), name)
    found = env_tool if os.access(env_tool, os.X_OK) else shutil.which(name)
    if not found:
        raise FileNotFoundError(f"'{name}' not found in {os.path.dirname(sys.executable)} or on PATH")
    return found


# ---------------------------------------------------------------------------
# Reference handling
# ---------------------------------------------------------------------------

def parse_xpos(description):
    """Return [(label, position), ...] from an xFASTA header, or []."""
    match = re.search(r'XPOS\[([^]]+)\]', description)
    if not match:
        return []
    annotations = []
    for item in match.group(1).split('-'):
        if item:
            label, position = item.split(':', 1)
            annotations.append((label, int(position)))
    return annotations


def scan_reference(ref_fasta):
    """
    Inspect a reference FASTA.

    Returns (is_xfasta, letters) where letters is the set of XNA letters found
    (from XPOS headers for an xFASTA, from the sequences otherwise).
    """
    is_xfasta = False
    letters = set()
    n_records = 0
    with open(ref_fasta) as handle:
        records = list(SeqIO.parse(handle, 'fasta'))
    for record in records:
        n_records += 1
        annotations = parse_xpos(record.description)
        if annotations:
            is_xfasta = True
            letters.update(label for label, _ in annotations)
            continue
        letters.update(set(str(record.seq).upper()) - STANDARD_BASES)
    if n_records == 0:
        raise ValueError(f'No FASTA records found in {ref_fasta}')
    return is_xfasta, letters


def write_xfasta(ref_fasta, xfasta_path):
    """
    Write an xFASTA: every UB replaced by N and listed in position order in the header,
    e.g. >H9.1c+XPOS[P:57-B:78]. Records without a UB are written unchanged (their window
    is centred on the reference). Returns the number of records with a UB.
    """
    with open(ref_fasta) as handle:
        records = list(SeqIO.parse(handle, 'fasta'))
    written = 0
    with open(xfasta_path, 'w') as out:
        for record in records:
            sequence = str(record.seq).upper()
            ubs = [(pos, base) for pos, base in enumerate(sequence) if base not in STANDARD_BASES]
            if not ubs:
                out.write(f'>{record.id}\n{sequence}\n')
                continue
            unknown = sorted({base for _, base in ubs} - KNOWN_XNA_LETTERS)
            if unknown:
                raise ValueError(f"Reference {record.id} contains unknown letter(s) {', '.join(unknown)}; "
                                 f"UB letters are {', '.join(sorted(KNOWN_XNA_LETTERS))}")
            xpos = '-'.join(f'{base}:{pos}' for pos, base in ubs)
            masked = ''.join('N' if base not in STANDARD_BASES else base for base in sequence)
            out.write(f'>{record.id}+XPOS[{xpos}]\n{masked}\n')
            written += 1
    return written


def prepare_reference(ref_fasta, ref_dir, requested_xna=None, requested_strand=None):
    """
    Produce the xFASTA used for alignment and decide which XNA to label and which
    reads (strand) to keep.

    Returns (xfasta_path, xna) where xna is the dict from bh_xna.resolve().
    """
    is_xfasta, ref_letters = scan_reference(ref_fasta)
    xna = bh_xna.resolve(requested_xna, ref_letters, requested_strand)
    if not ref_letters:
        log('No UB written in the reference: each window is centred on its reference'
            + (f"; the centre is labeled {xna['name']}" if xna['name'] else '; every position is labeled DNA (no -x)'))
    if requested_strand and xna['implied_strand'] and requested_strand != xna['implied_strand']:
        log(f"Keeping {requested_strand} reads (--strand); UB positions are labeled {xna['name']} "
            f"although the reference implies {xna['implied_strand']} reads for it")
    elif xna['strand'] == '-' and not requested_strand:
        log(f"{xna['name']} is not written in the reference; using reverse-strand reads over its "
            f"partner {bh_xna.partner(xna['name'])}")

    if is_xfasta:
        xfasta_path = os.path.join(ref_dir, os.path.basename(ref_fasta))
        if os.path.abspath(xfasta_path) != os.path.abspath(ref_fasta):
            shutil.copyfile(ref_fasta, xfasta_path)
        log(f'Reference is already xFASTA; using {xfasta_path}')
    else:
        if not ref_fasta.endswith(('.fa', '.fasta')):
            raise ValueError('Reference FASTA must end in .fa or .fasta')
        xfasta_path = os.path.join(ref_dir, 'x' + os.path.basename(ref_fasta))
        written = write_xfasta(ref_fasta, xfasta_path)
        log(f'Wrote xFASTA {xfasta_path} ({written} reference(s) with a UB)')
    return xfasta_path, xna


def _runs(positions):
    """Collapse sorted integer positions into half-open [start, end) runs."""
    runs = []
    for pos in positions:
        if runs and runs[-1][1] == pos:
            runs[-1][1] = pos + 1
        else:
            runs.append([pos, pos + 1])
    return runs


def reference_tag(reference_id):
    """File-name-safe reference name: the xFASTA XPOS tag removed, other characters replaced by _."""
    name = re.sub(r'\+XPOS\[[^]]*\]$', '', reference_id)
    return re.sub(r'[^A-Za-z0-9_.-]', '_', name) or 'reference'


def write_window_beds(xfasta_path, bed_prefix, label, strand, chunk_range, chunk_shift):
    """
    Write the extraction window of each reference: (first UB - range) to (last UB + range),
    counting every UB in the reference (any type). A reference without a UB is centred on
    its middle base (len // 2). The window is shifted in read orientation (positive = right
    on + reads, left on - reads).

    Every UB position in the window (or the centre, for a reference without a UB) is
    labeled as the chosen XNA, whatever its letter in the reference: the model is meant to
    be run on UBs it may not know (e.g. a B model at a P position, to measure how often it
    calls B there). With label None (no UB anywhere and no -x) every position is DNA.

    Each reference gets its own pair of BEDs so its chunks can be extracted separately:
        <prefix>_<reference>_xna.bed   UB positions inside the window    (label 1)
        <prefix>_<reference>_dna.bed   all other window positions        (label 0)

    Returns one dict per reference: reference ID, file tag, both BED paths (None when
    empty), positions per BED and the window.
    """
    if chunk_range < 0:
        raise ValueError('--range must be 0 or greater')
    shift = chunk_shift if strand == '+' else -chunk_shift
    windows, tags = [], set()
    with open(xfasta_path) as handle:
        records = list(SeqIO.parse(handle, 'fasta'))
    for record in records:
        annotations = parse_xpos(record.description)
        centred = not annotations
        focus = sorted({pos for _, pos in annotations}) or [len(record.seq) // 2]
        start = max(0, focus[0] + shift - chunk_range)
        end = min(len(record.seq), focus[-1] + shift + chunk_range + 1)
        if start >= end:
            continue
        tag = reference_tag(record.id)
        if tag in tags:
            raise ValueError(f'Two references share the name {tag!r} after removing XPOS tags; rename one.')
        tags.add(tag)
        xna_in = [pos for pos in focus if start <= pos < end] if label else []
        dna_in = [pos for pos in range(start, end) if pos not in set(xna_in)]
        outside = [pos for pos in focus if not start <= pos < end]
        if outside:
            log(f'WARNING {record.id}: {"centre" if centred else "UB"} at {outside} falls outside the window '
                f'[{start}, {end}) (--shift larger than --range?); no UB chunks there')
        if start == 0 or end == len(record.seq):
            log(f'WARNING {record.id}: window clipped at the reference end -> [{start}, {end}), '
                f'not {focus[0] + shift - chunk_range} to {focus[-1] + shift + chunk_range + 1}')
        # Say so when positions are labeled as something other than what is written there
        # (the label itself, or its partner on reverse-strand reads)
        expected = {label, bh_xna.letter(bh_xna.partner(bh_xna.LETTER_TO_NAME[label]))} if label else set()
        if label and (centred or not {lab for lab, _ in annotations} <= expected):
            what = f'centre ({focus[0]}), no UB written' if centred else \
                ', '.join(f'{lab} at {pos}' for lab, pos in sorted(annotations, key=lambda a: a[1]))
            log(f'{record.id}: {what} -> labeled {label}')
        beds = {}
        for kind, name, kept in (('xna', label or 'UB', xna_in), ('dna', 'DNA', dna_in)):
            path = f'{bed_prefix}_{tag}_{kind}.bed'
            with open(path, 'w') as handle:
                for run_start, run_end in _runs(kept):
                    handle.write(f'{record.id}\t{run_start}\t{run_end}\t{name}\t0\t{strand}\n')
            beds[kind] = path if kept else None
        windows.append({'reference': record.id, 'tag': tag, 'xna_positions': focus, 'centred': centred,
                        'start': start, 'end': end, 'strand': strand,
                        'xna_positions_in_window': xna_in,
                        'xna_bed': beds['xna'], 'dna_bed': beds['dna'],
                        'max_xna': len(xna_in), 'max_dna': len(dna_in)})
    if not windows:
        raise ValueError(f'No extraction window could be made from {xfasta_path}')
    for item in windows:
        log(f"Window {item['reference']}: {'centre' if item['centred'] else 'UB'} at {item['xna_positions']} "
            f"-> [{item['start']}, {item['end']}) ({item['end'] - item['start']} positions, "
            f"{len(item['xna_positions_in_window'])} labeled UB, strand {strand})")
    return windows


def split_bam_by_reference(bam_path, references, output_dir, full_length=False, max_reads=None,
                           no_indels=False):
    """
    Write one indexed BAM per reference holding only the reads aligned to it.
    full_length keeps only alignments spanning the whole reference (first to last base,
    0-based start 0; soft clips allowed). no_indels drops alignments with any insertion or
    deletion (CIGAR I/D). max_reads keeps the first N reads per reference
    in BAM (coordinate) order.
    Returns {reference ID: (BAM path, read count)}.
    """
    out = {}
    with pysam.AlignmentFile(bam_path, 'rb') as source:
        contigs = set(source.references)
        for reference, tag in references:
            path = os.path.join(output_dir, f'{tag}.bam')
            count = 0
            with pysam.AlignmentFile(path, 'wb', template=source) as destination:
                if reference in contigs:
                    length = source.get_reference_length(reference)
                    for read in source.fetch(reference):
                        if max_reads and count >= max_reads:
                            break
                        if full_length and (read.reference_start != 0 or read.reference_end != length):
                            continue
                        if no_indels and any(op in (1, 2) for op, _ in read.cigartuples):
                            continue
                        destination.write(read)
                        count += 1
            pysam.index(path)
            out[reference] = (path, count)
    return out


# ---------------------------------------------------------------------------
# Remora helpers
# ---------------------------------------------------------------------------

def remora_env():
    env = os.environ.copy()
    env.setdefault('MKL_THREADING_LAYER', 'GNU')  # same setting the chunk worker uses for Remora
    return env


def remora_prepare(pod5_path, bam_path, bed_path, output_npz, mod_base, max_chunks_per_read,
                   chunk_context, kmer_context, num_reads=None, alignment_workers=2, chunk_workers=4,
                   ref_anchor=False):
    """
    Extract chunks at the BED positions; mod_base=None labels them canonical (0).

    Basecall anchor (default): chunks sit on the basecall bases aligned to the BED
    positions (sequence = basecalls; read_focus_bases = basecall index). Inserted
    basecalls are never extracted, and deleted reference bases have no chunk of their own.
    Reference anchor (ref_anchor=True): one chunk per BED position covered by the read,
    sequence = reference, signal refined against the reference; read_focus_bases are
    reference positions relative to the alignment, in read orientation.
    """
    label_args = ['--mod-base', mod_base, mod_base] if mod_base else ['--mod-base-control']
    cmd = [
        tool_path('remora'), 'dataset', 'prepare', pod5_path, bam_path,
        '--output-remora-training-file', output_npz,
        '--focus-reference-positions', bed_path,
        *([] if ref_anchor else ['--basecall-anchor']),
        '--max-chunks-per-read', str(max_chunks_per_read),
        '--num-extract-alignment-workers', str(alignment_workers),
        '--num-extract-chunks-workers', str(chunk_workers),
        *label_args,
        '--kmer-context-bases', *kmer_context.split(),
        '--refine-kmer-level-table', KMER_TABLE,
        '--refine-rough-rescale',
        '--chunk-context', *chunk_context.split(),
    ]
    if num_reads:
        cmd += ['--num-reads', str(num_reads)]
    if os.path.exists(output_npz):
        os.remove(output_npz)
    log('Running: ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, env=remora_env())
    if not os.path.isfile(output_npz):
        raise RuntimeError(f'Remora did not write {output_npz}')
    return output_npz


def remora_merge(chunk_files, output_npz, max_chunks_each=500_000_000):
    cmd = [tool_path('remora'), 'dataset', 'merge']
    for chunk_file in chunk_files:
        cmd += ['--input-dataset', chunk_file, str(max_chunks_each)]
    cmd += ['--output-dataset', output_npz]
    if os.path.exists(output_npz):
        os.remove(output_npz)
    log('Running: ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, env=remora_env())
    return output_npz


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def check_shell_safe(**paths):
    """The xr_* helpers build shell commands from paths, so spaces would break them."""
    bad = {name: path for name, path in paths.items() if path and re.search(r'\s', path)}
    if bad:
        details = ', '.join(f'{name}={path!r}' for name, path in bad.items())
        raise ValueError(f'Paths must not contain spaces (the alignment helpers use shell commands): {details}')


def _numbered_pod5(directory):
    return sorted(glob.glob(os.path.join(directory, '*.pod5')),
                  key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))


def run_prepare(
    working_dir,
    pod5_dir,
    ref_fasta,
    xna=None,
    strand=None,
    chunk_range=10,
    chunk_shift=0,
    chunk_context='50 50',
    kmer_context='4 4',
    pod_merge=500,
    region_filter=False,
    padding=5,
    dorado=DEFAULT_DORADO,
    dorado_model=DEFAULT_DORADO_MODEL,
    rebasecall=False,
    max_reads=0,
    num_reads=None,
    threads=8,
    ref_anchor=False,
    full_length=False,
    reads_per_reference=None,
    no_indels=False,
):
    """Run single-context chunk preparation. Returns the manifest dict."""
    start_time = time.time()
    # The xr_* helpers call samtools/minimap2/pod5 by name; prefer this environment's copies
    env_bin = os.path.dirname(sys.executable)
    if env_bin not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = env_bin + os.pathsep + os.environ.get('PATH', '')
    working_dir = os.path.abspath(os.path.expanduser(working_dir))
    pod5_dir = os.path.abspath(os.path.expanduser(pod5_dir))
    ref_fasta = os.path.abspath(os.path.expanduser(ref_fasta))
    dorado = os.path.expanduser(dorado)
    check_shell_safe(working_dir=working_dir, pod5_dir=pod5_dir, ref_fasta=ref_fasta)
    if not os.path.isdir(pod5_dir):
        raise FileNotFoundError(f'POD5 directory not found: {pod5_dir}')
    if not os.path.isfile(ref_fasta):
        raise FileNotFoundError(f'Reference FASTA not found: {ref_fasta}')

    prefix = os.path.basename(os.path.normpath(working_dir))
    dirs = {name: os.path.join(working_dir, name) for name in ('references', 'pod5', 'basecall', 'bam', 'chunks')}
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    # 1. Reference -> xFASTA, which XNA to label and which reads (strand) to keep
    xfasta_path, xna_info = prepare_reference(ref_fasta, dirs['references'], xna, strand)
    mod_letter, strand = xna_info['letter'], xna_info['strand']
    file_tag = xna_info['name'] or 'DNA'
    anchor = 'ref_anchor' if ref_anchor else 'bc_anchor'
    log(f"{'Reference' if ref_anchor else 'Basecall'}-anchored chunks")
    log(f"Label {xna_info['name'] or 'none (all DNA)'}"
        + (f' (letter {mod_letter})' if mod_letter else '') + f", {strand} strand reads")

    # 2. BEDs (written first so a bad reference fails before any basecalling)
    windows = write_window_beds(
        xfasta_path, os.path.join(dirs['references'], f'{prefix}_{file_tag}_window'),
        mod_letter, strand, chunk_range, chunk_shift)
    # Reads must span the UB region (or the centre) of their reference, +- padding
    regions = {}
    for w in windows:
        length = next(len(r.seq) for r in SeqIO.parse(xfasta_path, 'fasta') if r.id == w['reference'])
        regions[w['reference']] = (max(0, w['xna_positions'][0] - padding),
                                   min(length, w['xna_positions'][-1] + padding))

    # 3. POD5 batches (reused when already present, so a rerun resumes)
    batches = _numbered_pod5(dirs['pod5'])
    if batches:
        log(f'Reusing {len(batches)} existing POD5 batch(es) in {dirs["pod5"]}')
    else:
        filetype = validate_read_directory(pod5_dir)
        if filetype not in ('pod5', 'fast5'):
            raise ValueError(f'{pod5_dir} must contain only .pod5 or only .fast5 files (found: {filetype or "mixed"})')
        process_reads(pod5_dir, filetype, dirs['pod5'], pod_merge)
        batches = _numbered_pod5(dirs['pod5'])
        if not batches:
            raise RuntimeError(f'No POD5 batches were written to {dirs["pod5"]}')

    # Basecalling settings live as module globals in xr_all_context_methods
    batch_names = [os.path.splitext(os.path.basename(p))[0] for p in batches]
    needs_basecall = rebasecall or any(
        not os.path.isfile(os.path.join(dirs['basecall'], name + '.bam')) for name in batch_names)
    if needs_basecall and not os.path.isfile(dorado):
        raise FileNotFoundError(f'Dorado not found: {dorado}. Run "python basehugger.py setup" (or pass --dorado).')
    if needs_basecall and os.path.sep in dorado_model and not os.path.isdir(dorado_model):
        raise FileNotFoundError(f'Dorado model not found: {dorado_model}. Run "python basehugger.py setup" '
                                '(or pass --dorado-model).')
    xr_methods.dorado_path = dorado
    xr_methods.dorado_model = dorado_model
    xr_methods.max_reads = max_reads

    samtools_threads = max(1, threads // 2)
    # Demultiplex by reference: each reference gets its own chunk file and BAM
    single = len(windows) == 1
    per_ref = {w['reference']: {'chunks': [], 'bams': [], 'reads': 0} for w in windows}
    for name in batch_names:
        log(f'Batch {name}: basecall/align/filter')
        batch_bam_dir = os.path.join(dirs['bam'], name)
        os.makedirs(batch_bam_dir, exist_ok=True)

        # 4. Dorado (skipped when basecall/<name>.bam exists) + minimap2
        aligned = preprocessing_reads_single(
            name, xfasta_path, 'mod', dirs['pod5'], dirs['basecall'], batch_bam_dir,
            dirs['references'], rebasecall,
            minimap2_threads=threads, samtools_threads=samtools_threads)
        if region_filter:
            aligned = filter_reads_by_region(
                aligned, batch_bam_dir, xfasta_path, padding,
                min_alignment_fraction=1, max_deletions=0, max_insertions=0,
                samtools_threads=samtools_threads, regions=regions)
        # Keep primary alignments of the chosen strand only (no check of the letter written
        # at the UB: every UB position is labeled as the chosen XNA)
        filtered_bam = filter_alignment_for_basecall_anchor(
            aligned,
            os.path.join(batch_bam_dir, f'{file_tag}_basecall_anchor_final.bam'),
            strand, None, None, strand_only=True,
            read_log_path=os.path.join(batch_bam_dir, f'{file_tag}_basecall_anchor_read_filter.tsv'),
            kept_read_ids_path=os.path.join(batch_bam_dir, f'{file_tag}_basecall_anchor_kept_read_ids.txt'),
            sort_threads=samtools_threads)

        # 5. One BAM per reference, then chunks from the shared POD5 batch:
        #    XNA positions labeled 1, the rest of the window labeled 0
        split_dir = os.path.join(batch_bam_dir, 'by_reference')
        os.makedirs(split_dir, exist_ok=True)
        split = split_bam_by_reference(filtered_bam, [(w['reference'], w['tag']) for w in windows], split_dir,
                                       full_length=full_length, max_reads=reads_per_reference,
                                       no_indels=no_indels)
        pod5_path = os.path.join(dirs['pod5'], name + '.pod5')
        for w in windows:
            ref_bam, n_reads = split[w['reference']]
            log(f"Batch {name}, {w['tag']}: {n_reads} reads")
            if not n_reads:
                continue
            entry = per_ref[w['reference']]
            entry['bams'].append(ref_bam)
            entry['reads'] += n_reads
            for kind, label in (('xna', mod_letter), ('dna', None)):
                if w[f'{kind}_bed']:
                    entry['chunks'].append(remora_prepare(
                        pod5_path, ref_bam, w[f'{kind}_bed'],
                        os.path.join(split_dir, f"{prefix}_{file_tag}_{w['tag']}_{name}_{kind}_{anchor}_chunks.npz"),
                        label, w[f'max_{kind}'], chunk_context, kmer_context, num_reads=num_reads,
                        ref_anchor=ref_anchor))

    # 6. One chunk file and one BAM per reference for the whole run
    references = []
    for w in windows:
        entry = per_ref[w['reference']]
        if not entry['chunks']:
            log(f"WARNING: no reads kept for {w['reference']}; no chunk file written for it")
            continue
        stem = f'{prefix}_{file_tag}' if single else f"{prefix}_{file_tag}_{w['tag']}"
        ref_chunks = os.path.join(dirs['chunks'], f'{stem}_{anchor}_chunks.npz')
        ref_bam = os.path.join(dirs['bam'], f'{stem}_aligned.bam')
        if len(entry['chunks']) == 1:
            shutil.move(entry['chunks'][0], ref_chunks)
        else:
            remora_merge(entry['chunks'], ref_chunks)
        if len(entry['bams']) == 1:
            shutil.copyfile(entry['bams'][0], ref_bam)
        else:
            pysam.merge('-f', '-@', str(samtools_threads), ref_bam, *entry['bams'])
        pysam.index(ref_bam)
        references.append({'reference': w['reference'], 'chunks': ref_chunks, 'bam': ref_bam,
                           'reads': entry['reads'], 'window': [w['start'], w['end']],
                           'xna_positions': w['xna_positions'],
                           'centred': w['centred'],
                           'xna_bed': w['xna_bed'], 'dna_bed': w['dna_bed']})
    if not references:
        raise RuntimeError('No reads were kept for any reference.')

    manifest = {
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'chunks': [item['chunks'] for item in references],
        'bam': [item['bam'] for item in references],
        'references': references,
        'working_dir': working_dir,
        'pod5_dir': pod5_dir,
        'reference_fasta': ref_fasta,
        'xfasta': xfasta_path,
        'xna': xna_info['name'],
        'xna_letter': mod_letter,
        'partner': bh_xna.partner(xna_info['name']) if xna_info['name'] else None,
        'strand': strand,
        'chunk_range': chunk_range,
        'chunk_shift': chunk_shift,
        'chunk_context': chunk_context,
        'kmer_context': kmer_context,
        'batches': batch_names,
        'dorado': dorado,
        'dorado_model': dorado_model,
        'region_filter': region_filter,
        'anchor': anchor,
        'full_length': full_length,
        'reads_per_reference': reads_per_reference,
        'no_indels': no_indels,
        'num_reads': num_reads,
        'max_reads': max_reads,
    }
    with open(os.path.join(working_dir, MANIFEST_NAME), 'w') as handle:
        json.dump(manifest, handle, indent=2)
    log(f'Done in {time.time() - start_time:.0f} s')
    for item in references:
        log(f"{item['reference']}: {item['reads']} reads")
        log(f"  Chunks: {item['chunks']}")
        log(f"  BAM:    {item['bam']}")
    return manifest
