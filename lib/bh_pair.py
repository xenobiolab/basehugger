"""
bh_pair.py

Two-strand (pairwise) likelihood consensus for ``basehugger.py pair``.

A UB pair is read from both strands: one inference run with the UB's model on
reads of one strand (e.g. B), and one with the partner's model on reads of the
other strand (e.g. Sn). At each position the two strands' likelihoods are
combined and the base pair with the highest joint likelihood is called:
the UB pair (e.g. B-Sn) or one of the four Watson-Crick pairs.

The maths is in lib/xu_helper_scripts/xu_pairwise_likelihood_consensus.py.

By: J. R. Sumabat
Updated: 12/6/26
"""

import glob
import json
import os
import re
import sys

BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if BASEHUGGER_ROOT not in sys.path:
    sys.path.insert(0, BASEHUGGER_ROOT)

from lib import bh_xna

NORMALIZED_SUFFIX = '_bam_paired_normalized.tsv'
DEFAULT_PAIR_READS = 100


def log(message):
    print(f'Basehugger [Pair] - {message}', flush=True)


def _run_record(result_dir):
    """basehugger_inference.json of an inference result."""
    path = os.path.join(result_dir, 'basehugger_inference.json')
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f'{result_dir} has no basehugger_inference.json. Give an inference result folder '
            '(results/<run_id>-i/) made by "basehugger.py inference -b ...".')
    with open(path) as handle:
        return json.load(handle)


def _normalized_table(result_dir, dataset_pattern=None):
    """The BAM-paired, normalized per-read table of one dataset in an inference result."""
    tables = sorted(glob.glob(os.path.join(result_dir, '*', f'*{NORMALIZED_SUFFIX}')))
    if dataset_pattern:
        tables = [path for path in tables if dataset_pattern in path]
    if not tables:
        raise FileNotFoundError(
            f'No *{NORMALIZED_SUFFIX} in {result_dir}'
            + (f' matching "{dataset_pattern}"' if dataset_pattern else '')
            + '. The inference run needs a BAM (-b) so consensus tables are built.')
    if len(tables) > 1:
        names = '\n  '.join(os.path.basename(os.path.dirname(path)) for path in tables)
        raise ValueError(
            f'{result_dir} has several datasets; choose one with --forward-dataset/--reverse-dataset:\n  {names}')
    return tables[0]


def _reference_name(table_path):
    """Most common reference name in a normalized per-read table, without the xFASTA XPOS tag."""
    import pandas as pd
    names = pd.read_csv(table_path, sep='\t', usecols=['reference_sequence'])['reference_sequence']
    return re.sub(r'\+XPOS\[[^]]*\]$', '', str(names.mode().iloc[0])) if len(names) else 'pair'


def _run_name(result_dir):
    return os.path.basename(os.path.normpath(result_dir))


def _window(table_path):
    """(positions, UB positions) of a normalized per-read table; the UB is the class-4 label."""
    import pandas as pd
    columns = pd.read_csv(table_path, sep='\t', nrows=0).columns
    if 'normalized_read_focus_base' not in columns or 'label' not in columns:
        return None, None
    df = pd.read_csv(table_path, sep='\t', usecols=['normalized_read_focus_base', 'label'])
    positions = sorted(int(p) for p in df['normalized_read_focus_base'].dropna().unique())
    ub_positions = sorted(int(p) for p in df.loc[df['label'] == 4, 'normalized_read_focus_base'].dropna().unique())
    return positions, ub_positions


def check_windows_match(forward_table, reverse_table, positions_already_aligned=False):
    """
    The two strands are paired by mirroring the reverse strand's positions inside its own
    window, which is only right when both runs cover the same reference window. Check that
    the windows have the same number of positions and that each strand's UB lands on the other's.
    """
    fwd_positions, fwd_ub = _window(forward_table)
    rev_positions, rev_ub = _window(reverse_table)
    if fwd_positions is None or rev_positions is None:
        log('WARNING: position or label column missing; cannot check that the two windows match.')
        return
    problems = []
    if len(fwd_positions) != len(rev_positions):
        problems.append(f'the forward run has {len(fwd_positions)} positions and the reverse run '
                        f'{len(rev_positions)}')
    if fwd_ub and rev_ub:
        lo, hi = min(rev_positions), max(rev_positions)
        mapped = sorted(int(p if positions_already_aligned else lo + hi - p) for p in fwd_ub)
        if mapped != rev_ub:
            problems.append(f'the forward UB (position(s) {fwd_ub}) maps to {mapped} on the reverse strand, '
                            f'but the reverse UB is at {rev_ub}')
    if problems:
        raise ValueError(
            'The two runs do not cover the same reference window: ' + '; '.join(problems) + '. '
            'Run prepare for both strands with the same reference and --range, and opposite --shift '
            '(--shift is in read orientation, e.g. --shift 3 for one strand and --shift -3 for the other).')


def run_pair(forward_dir, reverse_dir, output_dir=None, forward_dataset=None, reverse_dataset=None,
             num_reads=DEFAULT_PAIR_READS, seed=42, positions_already_aligned=False):
    """
    Pairwise likelihood consensus for two inference results (one per strand).
    Returns the output folder.
    """
    from lib.xu_helper_scripts.xu_pairwise_likelihood_consensus import calculate_pairwise_consensus

    forward_dir, reverse_dir = os.path.abspath(forward_dir), os.path.abspath(reverse_dir)
    forward_xna = _run_record(forward_dir).get('xna')
    reverse_xna = _run_record(reverse_dir).get('xna')
    if not forward_xna or not reverse_xna:
        raise ValueError('Could not read the UB of both runs from basehugger_inference.json.')
    if bh_xna.partner(forward_xna) != reverse_xna:
        raise ValueError(
            f'{_run_name(forward_dir)} detects {forward_xna} and {_run_name(reverse_dir)} detects {reverse_xna}, '
            f'which do not pair. {forward_xna} pairs with {bh_xna.partner(forward_xna)}.')

    forward_table = _normalized_table(forward_dir, forward_dataset)
    reverse_table = _normalized_table(reverse_dir, reverse_dataset)
    check_windows_match(forward_table, reverse_table, positions_already_aligned)

    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(forward_dir),
            f'{_run_name(forward_dir)}_{_run_name(reverse_dir)}-pair')
    os.makedirs(output_dir, exist_ok=True)
    output_tsv = os.path.join(output_dir, 'pairwise_likelihood_consensus.tsv')

    log(f'Forward strand: {forward_xna} ({forward_table})')
    log(f'Reverse strand: {reverse_xna} ({reverse_table})')
    table = calculate_pairwise_consensus(
        forward_file=forward_table,
        reverse_file=reverse_table,
        output_file=output_tsv,
        num_reads=num_reads if num_reads and num_reads > 0 else None,
        sampling_mode='random',
        random_seed=seed,
        positions_already_aligned=positions_already_aligned,
        bases=(forward_xna, reverse_xna),
    )

    # Called pair at each position, written as the forward strand (the UB with its own letter)
    ub_pair = f'{forward_xna}{reverse_xna}'
    ub_letter = bh_xna.letter(forward_xna)
    calls = table.sort_values('normalized_position')['consensus_basepair_call'].astype(str)
    forward_sequence = ''.join(ub_letter if call == ub_pair else call[0] for call in calls)
    fasta_path = os.path.join(output_dir, 'pairwise_likelihood_consensus.fasta')
    with open(fasta_path, 'w') as handle:
        handle.write(f'>{_reference_name(forward_table)}_{ub_letter}\n{forward_sequence}\n')

    try:
        from lib.xu_helper_scripts import xu_consensus_plots as xcp
        xcp.plot_likelihood(table, output_dir, 'pairwise', 'ln_odds', 'posterior_probability',
                            ub=forward_xna, ub_label=f'{forward_xna}-{reverse_xna}')
    except Exception as exc:
        log(f'Likelihood plot failed: {exc}')

    record = {
        'forward': {'result_dir': forward_dir, 'xna': forward_xna, 'table': forward_table},
        'reverse': {'result_dir': reverse_dir, 'xna': reverse_xna, 'table': reverse_table},
        'reads_per_strand': num_reads,
        'seed': seed,
        'positions_already_aligned': positions_already_aligned,
    }
    with open(os.path.join(output_dir, 'basehugger_pair.json'), 'w') as handle:
        json.dump(record, handle, indent=2)

    ub_positions = [int(pos) - 1 for pos, call in zip(table['normalized_position'], table['consensus_basepair_call'])
                    if call == ub_pair]
    log(f'{forward_xna}-{reverse_xna} called at position(s) (0-based): {ub_positions or "none"}')
    log(f'Forward-strand sequence: {forward_sequence}')
    log(f'Results: {output_dir}')
    return output_dir
