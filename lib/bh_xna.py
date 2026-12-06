"""
bh_xna.py

One table of XNA names, FASTA letters and partners for basehugger.py, so users
never edit ``xna_base_pairs`` by hand. Every XNA has its own FASTA letter.

Chunk files made before Diol-Px was given the letter X record it as P; inference
accepts those (see LEGACY_LETTERS).

By: J. R. Sumabat
Updated: 12/6/26
"""

# name: (FASTA letter, partner name)
XNA_TABLE = {
    'B': ('B', 'Sn'),
    'Sn': ('S', 'B'),
    'P': ('P', 'Zn'),
    'Zn': ('Z', 'P'),
    'Ds': ('D', 'Diol-Px'),
    'Diol-Px': ('X', 'Ds'),
}

# Single-letter shorthands accepted on the command line. Px and its variants
# (Diol-Px, future Px derivatives) are distinct molecules, so 'Px' and 'Pxd'
# are not accepted: use 'Diol-Px' or its letter X.
ALIASES = {'S': 'Sn', 'Z': 'Zn', 'D': 'Ds', 'X': 'Diol-Px'}

LETTER_TO_NAME = {letter: name for name, (letter, _) in XNA_TABLE.items()}

# Letters older chunk files may carry for an XNA
LEGACY_LETTERS = {'Diol-Px': {'P'}}

# Pair list in the format the xr_* helpers expect (letter pairs)
PAIRS = ['BS', 'PZ', 'DX']


def canonical_name(value):
    """Return the table name for a user-supplied XNA name or letter."""
    if value is None:
        return None
    for name in XNA_TABLE:
        if value.lower() == name.lower():
            return name
    alias = ALIASES.get(value.upper())
    if alias:
        return alias
    known = ', '.join(XNA_TABLE)
    raise ValueError(f"Unknown XNA '{value}'. Use one of: {known}")


def letter(name):
    return XNA_TABLE[name][0]


def partner(name):
    return XNA_TABLE[name][1]


def pair_list(name=None):
    """Letter-pair list for the xr_* helpers (the same for every XNA)."""
    return list(PAIRS)


def resolve(requested, reference_letters, strand=None):
    """
    Decide which XNA to label and which reads (strand) to keep.

    requested          name/letter from --xna, or None
    reference_letters  set of XNA letters in the reference (may be empty)
    strand             '+'/'-' from --strand, or None

    Every UB position (or, in a reference without a UB, its centre) is labeled as this
    XNA. The strand is --strand when given. Otherwise it follows the reference: '+' when
    the XNA is written in it (or no UB is), '-' when only its partner is.

    Returns a dict with: name, letter (both None when nothing is labeled: no UB and
    no --xna), strand, implied_strand (what the reference alone gives, or None), pairs.
    """
    reference_letters = set(reference_letters)
    if strand not in (None, '+', '-'):
        raise ValueError(f"--strand must be + or -, not {strand!r}")
    if requested is None:
        if len(reference_letters) > 1:
            raise ValueError(
                f"Reference contains several XNA types ({''.join(sorted(reference_letters))}); "
                'choose one with --xna.')
        if not reference_letters:
            return {'name': None, 'letter': None, 'strand': strand or '+', 'implied_strand': '+',
                    'pairs': pair_list()}
        ref_letter = next(iter(reference_letters))
        if ref_letter not in LETTER_TO_NAME:
            raise ValueError(f"Unknown XNA letter '{ref_letter}' in reference")
        name = LETTER_TO_NAME[ref_letter]
    else:
        name = canonical_name(requested)

    own, mate = letter(name), letter(partner(name))
    if own in reference_letters or not reference_letters:
        implied = '+'
    elif mate in reference_letters:
        implied = '-'
    elif strand:
        implied = None   # labeling other UBs as this XNA on purpose
    else:
        hint = ''
        if name in ('Diol-Px', 'Ds') and 'P' in reference_letters:
            hint = ' Diol-Px is written X in the reference; P means P (pairs with Zn).'
        raise ValueError(
            f"Neither {name} ({own}) nor its partner {partner(name)} ({mate}) is in the reference "
            f"(found: {''.join(sorted(reference_letters))}).{hint} To label those UB positions as "
            f"{name} anyway, also pass --strand.")
    return {'name': name, 'letter': own, 'strand': strand or implied, 'implied_strand': implied,
            'pairs': pair_list()}


# ---------------------------------------------------------------------------
# Reading the XNA a model was trained for
# ---------------------------------------------------------------------------

# Fallback guessing for models without "xna_classes" (published models all have it).
# Tokens (split on anything that is not a letter or digit) that name an XNA.
# Single letters are matched case-sensitively; a trailing N (randomer marker,
# e.g. 'DsN', 'SnN') is allowed. 'Diol-Px' is matched only as that full name;
# a bare 'Px'/'Pxd' is not guessed, because Px variants are different molecules.
_MODEL_TOKENS = {'B': 'B', 'P': 'P', 'sn': 'Sn', 'zn': 'Zn', 'ds': 'Ds'}


def _names_in_text(text):
    import re
    names = set()
    text = text or ''
    if re.search(r'(?i)diol-px', text):
        names.add('Diol-Px')
        text = re.sub(r'(?i)diol-px', ' ', text)
    for token in re.split(r'[^A-Za-z0-9]+', text):
        for candidate in (token, token[:-1] if token.endswith('N') and len(token) > 1 else None):
            if not candidate:
                continue
            key = candidate if len(candidate) == 1 else candidate.lower()
            if key in _MODEL_TOKENS:
                names.add(_MODEL_TOKENS[key])
                break
    return names


def _training_chunk_paths(model_dir):
    """Training chunk paths from config.json, or from the metadata.txt line."""
    import json
    import os
    import ast
    config_path = os.path.join(model_dir, 'config.json')
    if os.path.isfile(config_path):
        with open(config_path) as handle:
            config = json.load(handle)
        declared = config.get('xna_classes') or config.get('xna')
        if declared:
            return declared, []
        paths = config.get('training_chunks') or []
        return None, [paths] if isinstance(paths, str) else list(paths)
    metadata_path = os.path.join(model_dir, 'metadata.txt')
    if os.path.isfile(metadata_path):
        with open(metadata_path) as handle:
            for line in handle:
                if line.strip().startswith('training_chunks:'):
                    value = line.split(':', 1)[1].strip()
                    try:
                        parsed = ast.literal_eval(value)
                    except (ValueError, SyntaxError):
                        parsed = value
                    return None, [parsed] if isinstance(parsed, str) else list(parsed)
    return None, []


def xna_from_model(model_path):
    """
    Work out which XNA a model detects.

    Checks, in order: the "xna_classes" list in the model's config.json, the
    model folder name (e.g. abbe-..._P_LSTM, ..._CTC_LSTM_Diol-Px), then the
    names of its training chunk files/folders (e.g. .../bc_anchor/Px).

    Returns (name, source); name is None when nothing conclusive was found.
    """
    import os
    if not model_path:
        return None, 'no model given'
    model_dir = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
    explicit, chunk_paths = _training_chunk_paths(model_dir)
    if explicit:
        names = [explicit] if isinstance(explicit, str) else list(explicit)
        if len(names) != 1:
            return None, f'model declares several XNA classes ({", ".join(names)}); multi-XNA models are not supported yet'
        return canonical_name(names[0]), 'config.json "xna_classes"'

    folder_names = _names_in_text(os.path.basename(os.path.normpath(model_dir)))
    if len(folder_names) == 1:
        return folder_names.pop(), f'model folder name ({os.path.basename(os.path.normpath(model_dir))})'

    chunk_names = set()
    for path in chunk_paths:
        # DNA-only training sets (e.g. .../N44) name no XNA and add nothing
        chunk_names |= _names_in_text(os.path.basename(os.path.normpath(str(path))))
    if len(chunk_names) == 1:
        return chunk_names.pop(), 'training chunk names'
    if chunk_names or folder_names:
        found = ', '.join(sorted(chunk_names | folder_names))
        return None, f'conflicting names ({found})'
    return None, 'no XNA name in the model folder or its training data'
