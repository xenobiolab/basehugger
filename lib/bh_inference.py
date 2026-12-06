"""
bh_inference.py

Inference (and optional consensus) for ``basehugger.py inference``.

    1. xu_infer.py on one or more chunk files -> <output_dir>/<run_id>-i/
       (xu_infer.py keeps its own hyperparameter loading, so it runs as a
       subprocess with the same Python interpreter)
    2. If BAM file(s) are given: run_consensus() from xu_analyze_consensus.py
       (BAM pairing -> position normalization -> consensus tables)

By: J. R. Sumabat
Updated: 12/6/26
"""

import glob
import os
import sys
import json
import subprocess


BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if BASEHUGGER_ROOT not in sys.path:
    sys.path.insert(0, BASEHUGGER_ROOT)

from lib.xu_helper_scripts.xu_run_id_utils import get_or_generate_run_id, construct_output_path
from lib import bh_xna

XU_INFER = os.path.join(BASEHUGGER_ROOT, 'xu_infer.py')
SB_INFER = os.path.join(BASEHUGGER_ROOT, 'sb_infer.py')  # CTC (Seabream) models
DEFAULT_OUTPUT_DIR = os.path.join(BASEHUGGER_ROOT, 'results')


INDEL_FILTER_MODES = ('focus', 'global', 'none', 'both')


def log(message):
    print(f'Basehugger [Inference] - {message}', flush=True)


def _context(value):
    """Normalize a context setting ('50 50', [50, 50], array) to a tuple of ints."""
    import numpy as np
    if value is None:
        return None
    if isinstance(value, str):
        return tuple(int(v) for v in value.split())
    return tuple(int(v) for v in np.asarray(value).ravel())


def model_config(model):
    """Return the config.json next to a model checkpoint (or in a model directory), if any."""
    if not model:
        return None
    folder = model if os.path.isdir(model) else os.path.dirname(model)
    path = os.path.join(folder, 'config.json')
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def resolve_model_path(model):
    """
    Find the checkpoint xu_infer.py will use: a path as given, a model ID under
    bh_models/ or results/, or (no -m) inference_model from xu_hyperparams.py.
    Returns None if it cannot be located here (xu_infer.py may still resolve it).
    """
    if model is None:
        import xu_hyperparams
        model = xu_hyperparams.inference_model
    if os.path.exists(model):
        return os.path.abspath(model)
    for folder in ('bh_models', 'results'):
        candidate = os.path.join(BASEHUGGER_ROOT, folder, model)
        if os.path.isdir(candidate):
            return candidate
    # Published models are grouped by architecture: bh_models/<architecture>/<model>
    for candidate in sorted(glob.glob(os.path.join(BASEHUGGER_ROOT, 'bh_models', '*', model))):
        if os.path.isdir(candidate):
            return candidate
    return None


def chunk_xna_letters(chunks):
    """XNA letters recorded in the chunk files (Remora mod_bases)."""
    import numpy as np
    letters = set()
    for chunk in chunks:
        with np.load(chunk, allow_pickle=True) as data:
            if 'mod_bases' in data.files:
                letters.update(str(base) for base in np.asarray(data['mod_bases']).ravel() if str(base))
    return letters


def identify_xna(chunks, model_path, requested=None):
    """
    Decide which XNA this run detects: --xna if given, otherwise read from the
    model. Warns when the model's XNA is not the one labeled in the chunks.
    """
    if requested:
        name, source = bh_xna.canonical_name(requested), '--xna'
    else:
        name, source = bh_xna.xna_from_model(model_path)
    if name:
        log(f'XNA: {name} (from {source})')
    else:
        log(f'XNA: unknown ({source}); pass --xna to record it. Inference itself is unaffected.')

    letters = chunk_xna_letters(chunks)
    accepted = ({bh_xna.letter(name)} | bh_xna.LEGACY_LETTERS.get(name, set())) if name else set()
    if name and letters and not letters & accepted:
        log(f'WARNING: the model detects {name} (letter {bh_xna.letter(name)}) but the chunks label '
            f"{', '.join(sorted(letters))}. Intended for cross-model tests; otherwise check -m.")
    return {'xna': name, 'xna_source': source, 'chunk_letters': sorted(letters)}


def is_ctc_model(model_path):
    """CTC (Seabream) models are run with sb_infer.py; recognized from the model file in config.json."""
    config = model_config(model_path)
    model_file = os.path.basename(str((config or {}).get('model_file', '')))
    return model_file.upper().startswith('CTC')


def check_chunk_context(chunks, model):
    """
    Stop early when a chunk file was made with a different signal context than
    the model was trained on (e.g. 100 100 chunks with a 50 50 model).
    """
    import numpy as np
    config = model_config(model)
    if not config:
        log('Model config.json not found next to the model; skipping chunk/model context check.')
        return
    for setting in ('chunk_context', 'kmer_context'):
        expected = _context(config.get(setting))
        if expected is None:
            continue
        for chunk in chunks:
            key = 'kmer_context_bases' if setting == 'kmer_context' else 'chunk_context'
            with np.load(chunk, allow_pickle=True) as data:
                found = _context(data[key]) if key in data.files else None
            if found is not None and found != expected:
                raise ValueError(
                    f'{os.path.basename(chunk)} has {setting} {found} but the model was trained with '
                    f'{expected}. Regenerate chunks with prepare --{setting.replace("_", "-")} '
                    f'"{expected[0]} {expected[1]}" or use a matching model.')
    log('Chunk files match the model\'s chunk and k-mer context.')


def run_inference(
    chunks,
    model=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    run_id=None,
    bam_files=None,
    params=None,
    batch_size=None,
    confidence_threshold=None,
    num_workers=None,
    torch_threads=None,
    consensus_reads=None,
    indel_filter_mode='focus',
    xna=None,
):
    """
    Run xu_infer.py, then consensus when BAM files are given.
    Returns the inference result directory.
    """
    chunks = [os.path.abspath(os.path.expanduser(path)) for path in chunks]
    missing = [path for path in chunks if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError('Chunk file(s) not found:\n  ' + '\n  '.join(missing))
    bam_files = [os.path.abspath(os.path.expanduser(path)) for path in (bam_files or [])]
    missing = [path for path in bam_files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError('BAM file(s) not found:\n  ' + '\n  '.join(missing))
    if model is not None and os.path.sep in model:
        model = os.path.abspath(os.path.expanduser(model))
        if not os.path.exists(model):
            raise FileNotFoundError(f'Model not found: {model}')
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    if indel_filter_mode not in INDEL_FILTER_MODES:
        raise ValueError(f'indel_filter_mode must be one of {INDEL_FILTER_MODES}')
    model_path = resolve_model_path(model)
    if model_path and os.path.isdir(model_path):
        best = os.path.join(model_path, 'best_model_checkpoint.pth')
        model_path = best if os.path.isfile(best) else model_path
    if model is not None and model_path:
        model = model_path  # hand the inference script a full path (IDs/folders resolved here)
    check_chunk_context(chunks, model_path)
    xna_info = identify_xna(chunks, model_path, requested=xna)

    run_id = get_or_generate_run_id(run_id)
    result_dir = construct_output_path(output_dir, run_id, '-i')

    is_ctc = is_ctc_model(model_path)
    script = SB_INFER if is_ctc else XU_INFER
    if is_ctc:
        log('CTC model: running sb_infer.py')
        if num_workers is not None or torch_threads is not None:
            log('sb_infer.py has no --num-workers/--torch-threads; ignoring them for this model')
            num_workers = torch_threads = None
    cmd = [sys.executable, script, '--output-dir', output_dir, '--run-id', run_id,
           '--input-chunks', *chunks]
    optional = {
        '--model': model,
        '--batch-size': batch_size,
        '--confidence-threshold': confidence_threshold,
        '--num-workers': num_workers,
        '--torch-threads': torch_threads,
        '--params': json.dumps(params) if params else None,
    }
    for flag, value in optional.items():
        if value is not None:
            cmd += [flag, str(value)]
    log('Running: ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=BASEHUGGER_ROOT)
    log(f'Per-read results: {result_dir}')
    run_record = {
        'run_id': run_id,
        'result_dir': result_dir,
        'model': model_path or model,
        'inference_script': os.path.basename(script),
        **xna_info,
        'chunks': chunks,
        'bam': bam_files,
        'indel_filter_mode': indel_filter_mode if bam_files else None,
    }
    with open(os.path.join(result_dir, 'basehugger_inference.json'), 'w') as handle:
        json.dump(run_record, handle, indent=2)

    if bam_files:
        # Imported here: xu_analyze_consensus loads the full hyperparameter module
        from xu_analyze_consensus import run_consensus, CONSENSUS_READS
        log(f'Running consensus with {len(bam_files)} BAM file(s), indel filter: {indel_filter_mode}')
        run_consensus(
            result_dir,
            bam_files,
            indel_filter_mode=indel_filter_mode,
            consensus_reads=consensus_reads or CONSENSUS_READS,
        )
        log(f'Consensus tables: {result_dir}/<dataset>/consensus_results/')
    else:
        log('No BAM given (-b); skipping consensus.')
    return result_dir


def run_consensus_only(result_dir, bam_files=None, indel_filter_mode='focus', consensus_reads=None,
                       dataset_pattern=None, tables_only=False):
    """
    Rebuild the consensus for an existing inference result (results/<run_id>-i/)
    without rerunning the model. BAMs default to the ones recorded by
    `basehugger.py inference -b`.
    """
    result_dir = os.path.abspath(os.path.expanduser(result_dir))
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f'Result folder not found: {result_dir}')
    if indel_filter_mode not in INDEL_FILTER_MODES:
        raise ValueError(f'indel_filter_mode must be one of {INDEL_FILTER_MODES}')
    record_path = os.path.join(result_dir, 'basehugger_inference.json')
    record = {}
    if os.path.isfile(record_path):
        with open(record_path) as handle:
            record = json.load(handle)
    if not bam_files and not tables_only:
        bam_files = record.get('bam') or []
        if not bam_files:
            raise ValueError('No BAM given and none recorded for this run; pass -b ALIGNED.bam')
        log(f'Using the BAM recorded for this run: {", ".join(bam_files)}')
    bam_files = [os.path.abspath(os.path.expanduser(path)) for path in (bam_files or [])]
    missing = [path for path in bam_files if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError('BAM file(s) not found:\n  ' + '\n  '.join(missing))

    from xu_analyze_consensus import run_consensus, CONSENSUS_READS
    run_consensus(
        result_dir,
        bam_files,
        consensus_only=tables_only,
        dataset_pattern=dataset_pattern,
        indel_filter_mode=indel_filter_mode,
        consensus_reads=consensus_reads or CONSENSUS_READS,
    )
    if record:
        record.setdefault('consensus_runs', []).append({
            'time': __import__('time').strftime('%Y-%m-%d %H:%M:%S'),
            'bam': bam_files, 'indel_filter_mode': None if tables_only else indel_filter_mode,
            'consensus_reads': consensus_reads or CONSENSUS_READS,
            'dataset_pattern': dataset_pattern, 'tables_only': tables_only,
        })
        with open(record_path, 'w') as handle:
            json.dump(record, handle, indent=2)
    log(f'Consensus tables: {result_dir}/<dataset>/consensus_results/')
    return result_dir
