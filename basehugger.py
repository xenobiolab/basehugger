#!/usr/bin/env python3
########################################################################
########################################################################
"""
basehugger.py

Command-line entry point for the core Basehugger workflows:

    prepare     POD5 + reference FASTA -> single-context chunk file (+ aligned BAM)
    inference   chunk file(s) + model -> per-read calls (+ consensus when a BAM is given)
    pair        two inference results (one per strand) -> base-pair likelihood consensus

See ``python basehugger.py <command> -h`` for options.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
"""
########################################################################
########################################################################

import argparse
import json
import os
import subprocess
import sys
import textwrap

BASEHUGGER_ROOT = os.path.dirname(os.path.abspath(__file__))
if BASEHUGGER_ROOT not in sys.path:
    sys.path.insert(0, BASEHUGGER_ROOT)


def json_type(value):
    """argparse type: parse a JSON object string."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f'Invalid JSON: {value}') from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError('Parameters must be a JSON object, e.g. \'{"batch_size": 256}\'')
    return parsed


def pod_merge_type(value):
    """argparse type: 'all' or a positive integer."""
    if value == 'all':
        return value
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be 'all' or a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be 'all' or a positive integer")
    return number


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keep description formatting and show defaults only where one exists."""

    def _get_help_string(self, action):
        text = action.help or ''
        if action.required or action.default in (None, False, argparse.SUPPRESS) or '(default' in text:
            return text
        return text + ' (default: %(default)s)'


def build_parser():
    # Only standard-library modules here, so `setup` and `-h` work before the conda env exists
    from lib.bh_setup import DORADO_MODEL, DORADO_VERSION, DEFAULT_TOOLS_DIR, dorado_defaults
    from lib.bh_xna import XNA_TABLE
    from lib.bh_inference import INDEL_FILTER_MODES
    default_dorado, default_dorado_model = dorado_defaults()

    parser = argparse.ArgumentParser(
        prog='basehugger.py',
        formatter_class=HelpFormatter,
        description=textwrap.dedent('''
            ********** Basehugger : XNA basecalling from nanopore signal **********

            Commands:
              setup       Create the conda environment and install Dorado + model; --check to verify
              prepare     Generate single-context chunks from POD5 reads and a reference FASTA
              inference   Run a trained model on chunk file(s); add -b BAM for consensus
              consensus   Rebuild the consensus for an existing inference result
              pair        Combine a UB run and its partner's run (one per strand) into a base-pair consensus

            Example:
              python basehugger.py setup
              python basehugger.py prepare   -w WORK_DIR -p POD5_DIR -r ref.fa
              python basehugger.py inference -c WORK_DIR/chunks/*.npz -m MODEL -b WORK_DIR/bam/*_aligned.bam
        '''),
    )
    subparsers = parser.add_subparsers(dest='command', metavar='{setup,prepare,inference,consensus,pair}')

    # ------------------------------------------------------------------- setup
    setup = subparsers.add_parser(
        'setup',
        help='Create the conda environment and install Dorado + model',
        formatter_class=HelpFormatter,
        description=textwrap.dedent(f'''\
            Get a machine ready for basehugger. Runs with any Python 3:
              1. creates the conda environment from basehugger-3-11.yml (skipped if it exists)
              2. downloads Dorado {DORADO_VERSION} and the basecalling model (or registers an existing install)
              3. saves the Dorado paths to basehugger_config.json, which prepare uses by default
              4. checks everything with the environment's Python'''),
    )
    setup.add_argument('--use-dorado', metavar='PATH', default=None,
                       help='Use an existing Dorado binary instead of downloading one')
    setup.add_argument('--dorado-version', default=DORADO_VERSION, metavar='X.Y.Z|latest',
                       help='Dorado release to download. The published models were trained on '
                            f'{DORADO_VERSION} basecalls; other versions may change results')
    setup.add_argument('--model', default=DORADO_MODEL, help='Dorado basecalling model to download/use')
    setup.add_argument('--tools-dir', default=DEFAULT_TOOLS_DIR, help='Where Dorado and models are downloaded')
    setup.add_argument('--keep-archive', action='store_true', help='Keep the downloaded Dorado archive')
    setup.add_argument('--env-name', default=None,
                       help='Conda environment name (default: the name in basehugger-3-11.yml, bh-3.11)')
    setup.add_argument('--env-prefix', default=None, metavar='DIR',
                       help='Create the conda environment in this folder instead of by name')
    setup.add_argument('--skip-env', action='store_true', help='Do not create the conda environment')
    setup.add_argument('--skip-dorado', action='store_true', help='Do not install or register Dorado')
    setup.add_argument('--check', action='store_true', help='Only report what is installed; change nothing')

    # ----------------------------------------------------------------- prepare
    prep = subparsers.add_parser(
        'prepare',
        help='POD5 + reference FASTA -> chunk file',
        formatter_class=HelpFormatter,
        description=textwrap.dedent('''\
            Basecall, align and extract single-context chunks. The XNA position comes from the
            reference: XNA letters in the sequence (e.g. ...GTPCA...) are converted to xFASTA
            automatically. Chunks cover the XNA +- --range; with several UBs in one reference
            the window spans (first UB - range) to (last UB + range). A reference without a UB
            is centred on its middle base. --strand picks the reads (+ or -).'''),
    )
    prep.add_argument('-w', '--working-dir', required=True, help='Working/output directory')
    prep.add_argument('-p', '--pod5-dir', required=True, help='Directory of raw .pod5 (or .fast5) files')
    prep.add_argument('-r', '--reference', required=True, help='Reference FASTA (.fa/.fasta) with the XNA in the sequence, or an xFASTA')
    prep.add_argument('-x', '--xna', default=None, metavar='NAME',
                      help=f"XNA to label: {', '.join(XNA_TABLE)}. Every UB position in the window (or the "
                           "centre of a reference without a UB) is labeled as it. Default: the XNA written in "
                           "the reference; with no UB written and no -x, everything is labeled DNA")
    prep.add_argument('--strand', choices=['+', '-'], default=None,
                      help="Reads to keep: + (same strand as the reference sequence) or - (its complement). "
                           "Default: + if the XNA is written in the reference (or no UB is), - if only its "
                           "partner is (e.g. -x Zn on a P reference)")
    prep.add_argument('--range', dest='chunk_range', type=int, default=10, help='Bases extracted on each side of the XNA(s)')
    prep.add_argument('--shift', dest='chunk_shift', type=int, default=0, help='Shift the window in read orientation (+ = downstream)')
    prep.add_argument('--chunk-context', default='50 50', help='Signal context (bases) before/after each focus base; must match the model')
    prep.add_argument('--kmer-context', default='4 4', help='K-mer context bases for signal refinement')
    prep.add_argument('--pod-merge', type=pod_merge_type, default=500, help="POD5 files merged per batch ('all' or a number)")
    prep.add_argument('--region-filter', action='store_true',
                      help='Keep only reads that cover the UB region (UB +- 5) without indels; for building '
                           'training sets. Off by default: indels are filtered at consensus (--indel-filter-mode)')
    prep.add_argument('--full-length', action='store_true',
                      help='Keep only reads whose alignment spans the whole reference (first to last base)')
    prep.add_argument('--no-indels', action='store_true',
                      help='Keep only reads whose alignment has no insertion or deletion anywhere')
    prep.add_argument('--reads-per-reference', type=int, default=None, metavar='N',
                      help='Keep the first N reads (after filtering) of each reference, in chunks and BAM')
    prep.add_argument('--ref-anchor', action='store_true',
                      help='Reference-anchored chunks (one per reference position, sequence = reference) '
                           'instead of basecall-anchored. Inference/consensus position mapping assumes '
                           'basecall-anchored chunks')
    prep.add_argument('--dorado', default=default_dorado, help='Dorado executable (set by setup)')
    prep.add_argument('--dorado-model', default=default_dorado_model, help='Dorado basecalling model (set by setup)')
    prep.add_argument('--rebasecall', action='store_true', help='Basecall again even if basecall BAMs exist')
    prep.add_argument('--max-reads', type=int, default=0, help='Dorado read limit per batch (0 = all; for quick tests)')
    prep.add_argument('--num-reads', type=int, default=None, help='Remora read limit per batch (for quick tests)')
    prep.add_argument('-t', '--threads', type=int, default=8, help='minimap2 threads (samtools uses half)')

    # --------------------------------------------------------------- inference
    infer = subparsers.add_parser(
        'inference',
        help='Chunk file(s) + model -> per-read calls (+ consensus with -b)',
        formatter_class=HelpFormatter,
        description='Run a trained model on chunk files. Give the aligned BAM (-b) to also build consensus.',
    )
    infer.add_argument('-c', '--chunks', nargs='+', required=True, help='Chunk file(s) (.npz)')
    infer.add_argument('-m', '--model', default=None,
                       help='Model checkpoint (.pth), model directory or run ID (default: inference_model in xu_hyperparams.py)')
    infer.add_argument('-w', '--output-dir', default=os.path.join(BASEHUGGER_ROOT, 'results'),
                       help='Results are written to OUTPUT_DIR/<run_id>-i/')
    infer.add_argument('-b', '--bam', nargs='+', default=None,
                       help='Aligned BAM(s) for the chunks (from prepare: WORK_DIR/bam/*_aligned.bam). Enables consensus')
    infer.add_argument('-x', '--xna', default=None, metavar='NAME',
                       help='XNA the model detects. Default: "xna_classes" in the model\'s config.json '
                            '(set for every published model)')
    infer.add_argument('--run-id', default=None, help='Run ID (default: new random ID)')
    infer.add_argument('--batch-size', type=int, default=None, help='Override batch_size')
    infer.add_argument('--confidence-threshold', type=float, default=None,
                       help='Override inference_high_conf_filter_threshold')
    infer.add_argument('--num-workers', type=int, default=None, help='DataLoader workers (0 = no multiprocessing)')
    infer.add_argument('--torch-threads', type=int, default=None, help='PyTorch CPU threads')
    infer.add_argument('--indel-filter-mode', choices=INDEL_FILTER_MODES, default='focus',
                       help='Consensus read filter: focus = drop reads with an indel at or beside (+-1) a chunk position; '
                            'global = drop reads with an indel anywhere; none; both')
    infer.add_argument('--consensus-reads', type=int, default=None,
                       help='Reads used per consensus table (default: CONSENSUS_READS in xu_analyze_consensus.py)')
    infer.add_argument('--params', type=json_type, default=None,
                       help='JSON object of hyperparameter overrides passed to xu_infer.py')

    # --------------------------------------------------------------- consensus
    cons = subparsers.add_parser(
        'consensus',
        help='Rebuild the consensus for an existing inference result',
        formatter_class=HelpFormatter,
        description=textwrap.dedent('''\
            Rerun the consensus step on a finished inference run without running the model again,
            e.g. with a different indel filter or read count. The BAM recorded by
            "inference -b" is used unless -b is given.'''),
    )
    cons.add_argument('-d', '--result-dir', required=True,
                      help='Inference result folder (OUTPUT_DIR/<run_id>-i/)')
    cons.add_argument('-b', '--bam', nargs='+', default=None,
                      help='Aligned BAM(s) for the chunks (default: the BAM recorded for the run)')
    cons.add_argument('--indel-filter-mode', choices=INDEL_FILTER_MODES, default='focus',
                      help='Consensus read filter (see inference -h)')
    cons.add_argument('--consensus-reads', type=int, default=None,
                      help='Reads used per consensus table (default: CONSENSUS_READS in xu_analyze_consensus.py)')
    cons.add_argument('--dataset-pattern', default=None,
                      help='Only process datasets whose path contains this text')
    cons.add_argument('--tables-only', action='store_true',
                      help='Reuse the existing BAM-paired, normalized tables; only rebuild the consensus')

    # -------------------------------------------------------------------- pair
    from lib.bh_pair import DEFAULT_PAIR_READS
    pair = subparsers.add_parser(
        'pair',
        help='Two inference results (one per strand) -> base-pair likelihood consensus',
        formatter_class=HelpFormatter,
        description=textwrap.dedent('''\
            Combine two inference results into one base-pair call per position: a UB model run on
            reads of one strand (e.g. B) and its partner's model run on reads of the other strand
            (e.g. Sn). Both runs need consensus tables (inference with -b). At each position the
            joint likelihood of the UB pair is compared with the four Watson-Crick pairs.'''),
    )
    pair.add_argument('-f', '--forward', required=True,
                      help='Inference result folder for the first strand (OUTPUT_DIR/<run_id>-i/)')
    pair.add_argument('-r', '--reverse', required=True,
                      help="Inference result folder for the other strand, run with the partner's model")
    pair.add_argument('-o', '--output-dir', default=None,
                      help='Output folder (default: next to the forward run, <forward>_<reverse>-pair/)')
    pair.add_argument('-n', '--reads', type=int, default=DEFAULT_PAIR_READS,
                      help='Reads sampled per strand; 0 = all')
    pair.add_argument('--seed', type=int, default=42, help='Random seed for read sampling')
    pair.add_argument('--forward-dataset', default=None,
                      help='Dataset in the forward run to use, if it has several (text in its folder name)')
    pair.add_argument('--reverse-dataset', default=None,
                      help='Dataset in the reverse run to use, if it has several (text in its folder name)')
    pair.add_argument('--positions-already-aligned', action='store_true',
                      help='Both runs use the same reference coordinates; match positions directly '
                           'instead of reversing the reverse-strand positions')
    return parser


def run_setup_command(args):
    from lib.bh_setup import run_setup, check_installation, load_config, env_python, activation_hint
    env_py = None
    if not args.check:
        env_py = run_setup(use_dorado=args.use_dorado, dorado_version_wanted=args.dorado_version,
                           model_name=args.model, tools_dir=args.tools_dir, keep_archive=args.keep_archive,
                           skip_env=args.skip_env, skip_dorado=args.skip_dorado,
                           env_name=args.env_name, env_prefix=args.env_prefix)
    env_py = env_py or env_python(load_config().get('conda_env') or '')
    # The check imports numpy/torch/pysam, so run it with the environment's Python
    if env_py and os.path.realpath(env_py) != os.path.realpath(sys.executable):
        ok = subprocess.run([env_py, os.path.abspath(__file__), 'setup', '--check']).returncode == 0
    else:
        ok = check_installation()
    hint = activation_hint()
    if hint and not args.check:
        print(f'\nTo use basehugger, activate the environment in each new terminal:\n  {hint}\n')
    return 0 if ok else 1


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    # Helper scripts call samtools/minimap2/pod5/remora by name; use this environment's copies
    env_bin = os.path.dirname(sys.executable)
    os.environ['PATH'] = env_bin + os.pathsep + os.environ.get('PATH', '')

    # Problems with the user's input (bad -x, missing files, runs that do not pair, failed
    # tools) are raised as these errors with a message saying what to fix; print only that
    # message. Any other exception is unexpected and keeps its full traceback.
    try:
        return run_command(args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f'\nBasehugger [{args.command}] - ERROR: {error}', file=sys.stderr, flush=True)
        return 1


def run_command(args):
    """Run one parsed subcommand; returns the exit code."""
    if args.command == 'setup':
        return run_setup_command(args)

    elif args.command == 'prepare':
        from lib.bh_prepare import run_prepare
        manifest = run_prepare(
            args.working_dir, args.pod5_dir, args.reference,
            xna=args.xna,
            strand=args.strand,
            chunk_range=args.chunk_range,
            chunk_shift=args.chunk_shift,
            chunk_context=args.chunk_context,
            kmer_context=args.kmer_context,
            pod_merge=args.pod_merge,
            region_filter=args.region_filter,
            dorado=args.dorado,
            dorado_model=args.dorado_model,
            rebasecall=args.rebasecall,
            max_reads=args.max_reads,
            num_reads=args.num_reads,
            threads=args.threads,
            ref_anchor=args.ref_anchor,
            full_length=args.full_length,
            reads_per_reference=args.reads_per_reference,
            no_indels=args.no_indels,
        )
        print('\nNext step:')
        print(f"  python {os.path.join(BASEHUGGER_ROOT, 'basehugger.py')} inference "
              f"-c {' '.join(manifest['chunks'])} -m <model> -b {' '.join(manifest['bam'])}")

    elif args.command == 'consensus':
        from lib.bh_inference import run_consensus_only
        run_consensus_only(
            args.result_dir,
            bam_files=args.bam,
            indel_filter_mode=args.indel_filter_mode,
            consensus_reads=args.consensus_reads,
            dataset_pattern=args.dataset_pattern,
            tables_only=args.tables_only,
        )

    elif args.command == 'pair':
        from lib.bh_pair import run_pair
        run_pair(
            args.forward,
            args.reverse,
            output_dir=args.output_dir,
            forward_dataset=args.forward_dataset,
            reverse_dataset=args.reverse_dataset,
            num_reads=args.reads,
            seed=args.seed,
            positions_already_aligned=args.positions_already_aligned,
        )

    elif args.command == 'inference':
        from lib.bh_inference import run_inference
        run_inference(
            args.chunks,
            model=args.model,
            output_dir=args.output_dir,
            run_id=args.run_id,
            bam_files=args.bam,
            params=args.params,
            batch_size=args.batch_size,
            confidence_threshold=args.confidence_threshold,
            num_workers=args.num_workers,
            torch_threads=args.torch_threads,
            consensus_reads=args.consensus_reads,
            indel_filter_mode=args.indel_filter_mode,
            xna=args.xna,
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
