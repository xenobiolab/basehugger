#!/usr/bin/env python3
r"""
xu_pairwise_likelihood_consensus.py

Generates a new pairwise consensus TSV from per-read normalized TSV files
(e.g., *_bam_paired_normalized.tsv) across Watson-Crick and unnatural base pairing:
    - B (forward) pairs with S / Sn (reverse) -> reverse indices for S
    - P (forward) pairs with Zn (reverse)     -> reverse indices for Zn
    - Ds (forward) pairs with Px (reverse)    -> reverse indices for Px

Mathematical Formulations (Natural Logarithm, Base e, ln):
------------------------------------------------------------
All calculations are performed strictly using the NATURAL LOGARITHM (base e, ln),
implemented via NumPy (np.log).

1. Model basecall probability of read i at position p:
   P_i(N) for N in {A, C, G, T, X}

2. Likelihood of base N on strand 1 (forward) over n reads:
   L_1(N) = \prod_{i=1}^n P_i(N)
   ln L_1(N) = \sum_{i=1}^n ln P_i(N)

3. Likelihood of base N on strand 2 (reverse) over m reads (at reversed position):
   L_2(N) = \prod_{j=1}^m P_j(N)
   ln L_2(N) = \sum_{j=1}^m ln P_j(N)

4. Joint pair likelihoods:
   L(XY) = L_1(X) * L_2(Y)  =>  ln L(XY) = ln L_1(X) + ln L_2(Y)
   L(AT) = L_1(A) * L_2(T)  =>  ln L(AT) = ln L_1(A) + ln L_2(T)
   L(TA) = L_1(T) * L_2(A)  =>  ln L(TA) = ln L_1(T) + ln L_2(A)
   L(GC) = L_1(G) * L_2(C)  =>  ln L(GC) = ln L_1(G) + ln L_2(C)
   L(CG) = L_1(C) * L_2(G)  =>  ln L(CG) = ln L_1(C) + ln L_2(G)

5. Canonical Sum:
   L_canonical = L(AT) + L(TA) + L(GC) + L(CG)
   ln L_canonical = logsumexp([ln L(AT), ln L(TA), ln L(GC), ln L(CG)])

6. Log Odds (Natural Log of Odds, ln_odds):
   ln_odds = ln L(XY) - ln L_canonical
   Odds = exp(ln_odds) = L(XY) / L_canonical

7. Joint Bayesian Posterior Probability:
   Posterior probability = Odds / (Odds + 1) = L(XY) / ( L(XY) + L_canonical )
   Numerically evaluated as: 1 / (1 + exp(-ln_odds))

8. Log-Likelihood Ratio (LLR, Natural Log):
   ln_lr = ln L(XY) - ln L(N_1, N_2)

All joint likelihood, odds, and posterior calculations are performed in ln-space
via logsumexp and sigmoid to guarantee absolute numerical stability without floating-point underflow.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any


def detect_normalized_position_column(df: pd.DataFrame) -> str:
    """Detect normalized position column from available columns."""
    candidate_cols = [
        'normalized_read_focus_base',
        'normalized_position',
        'norm_position',
        'norm_pos',
        'position',
        'pos'
    ]
    for col in candidate_cols:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find normalized position column. Columns present: {df.columns.tolist()}")


def detect_chemistry_pair(forward_file: str, reverse_file: str, override: Optional[str] = None) -> Tuple[str, str, str]:
    """
    Detect the unnatural base pair chemistry from file paths or explicit override.
    Returns: (pair_name, base_X, base_Y)
    """
    if override:
        ov = override.upper().strip()
        if ov in ['BS', 'BSN', 'B_S', 'B_SN']:
            return 'BS', 'B', 'Sn'
        elif ov in ['PZ', 'PZN', 'P_Z', 'P_ZN']:
            return 'PZn', 'P', 'Zn'
        elif ov in ['DSPX', 'DS_PX', 'DS_DIOL-PX', 'DSPXD']:
            return 'DsPx', 'Ds', 'Px'
        else:
            return ov, 'X', 'Y'

    path_combined = (forward_file + " " + reverse_file).lower()
    if 'ds' in path_combined and ('px' in path_combined or 'diol' in path_combined):
        return 'DsPx', 'Ds', 'Px'
    elif ('p' in path_combined or 'tpc' in path_combined) and ('zn' in path_combined or 'gza' in path_combined or 'gzn' in path_combined):
        return 'PZn', 'P', 'Zn'
    elif 'b' in path_combined and ('s' in path_combined or 'sn' in path_combined):
        return 'BS', 'B', 'Sn'
    else:
        return 'XY', 'X', 'Y'


def logsumexp(log_vals: List[float]) -> float:
    """
    Numerically stable logsumexp calculation:
    EQUATION:
        ln(Sum_{i} exp(x_i)) = max(x) + ln(Sum_{i} exp(x_i - max(x)))
    Subtracting max(x) guarantees that the largest exponent is exp(0) = 1.0,
    completely preventing floating-point overflow to infinity.
    """
    arr = np.array(log_vals, dtype=np.float64)
    max_val = np.max(arr)
    if np.isneginf(max_val):
        return -np.inf
    return max_val + np.log(np.sum(np.exp(arr - max_val)))


def compute_strand_likelihoods_at_positions(
    df: pd.DataFrame,
    pos_col: str,
    num_reads: Optional[int] = None,
    read_ids_file: Optional[str] = None,
    sampling_mode: str = 'all',
    random_seed: int = 42,
    prob_cols: Optional[List[str]] = None,
    eps: float = 1e-12
) -> Dict[int, Dict[str, Any]]:
    """
    Calculate basecall likelihoods and summary statistics at each normalized position.
    
    Returns dictionary mapping position -> metrics:
      - 'log_L': np.ndarray of shape (5,) [A, C, G, T, X]
      - 'mean_prob': np.ndarray of shape (5,)
      - 'read_count': int
      - 'dominant_base': str
      - 'ref_base': Optional[str]
    """
    if prob_cols is None:
        prob_cols = ['prob_0', 'prob_1', 'prob_2', 'prob_3', 'prob_4']

    rng = np.random.RandomState(random_seed)
    results = {}
    base_chars = ['A', 'C', 'G', 'T', 'X']

    # Filter to pre-sampled read IDs or consistent subsample if num_reads specified
    if read_ids_file is not None and os.path.exists(read_ids_file):
        with open(read_ids_file) as f:
            selected_reads = set(line.strip() for line in f if line.strip())
        df = df[df['read_id'].isin(selected_reads)]
        print(f"Loaded {len(selected_reads)} read IDs from {read_ids_file} (filtered to {df['read_id'].nunique()} reads).")
    elif num_reads is not None and 'read_id' in df.columns:
        unique_reads = df['read_id'].unique()
        if len(unique_reads) > num_reads:
            if sampling_mode == 'random':
                # Permutation with fixed seed guarantees nested subsets across coverage levels:
                # S_10 is a subset of S_50 is a subset of S_100 is a subset of S_500
                rng = np.random.default_rng(random_seed)
                shuffled_reads = rng.permutation(unique_reads)
                selected_reads = set(shuffled_reads[:num_reads])
            elif sampling_mode == 'first':
                selected_reads = set(unique_reads[:num_reads])
            else:  # 'all'
                selected_reads = set(unique_reads)
            df = df[df['read_id'].isin(selected_reads)]

    grouped = df.groupby(pos_col)
    for pos, group in grouped:
        n_used = len(group)
        # Extract 5 base probabilities: [P(A), P(C), P(G), P(T), P(X)] for each read
        probs = group[prob_cols].to_numpy(dtype=np.float64)
        # Clip to prevent taking ln(0), which yields -infinity
        probs = np.clip(probs, eps, 1.0)

        # ---------------------------------------------------------------------
        # EQUATION: Strand Likelihood in Natural Log Space
        # L(base) = Product_{i=1..N} P_i(base)
        # ln L(base) = Sum_{i=1..N} ln(P_i(base))
        # Summing natural logs converts multiplication into addition and
        # avoids underflow to 0.0 across hundreds of reads.
        # Shape is (5,): [ln L(A), ln L(C), ln L(G), ln L(T), ln L(X)]
        # ---------------------------------------------------------------------
        log_L = np.sum(np.log(probs), axis=0)

        # ---------------------------------------------------------------------
        # EQUATION: Single-Strand Arithmetic Mean Probability
        # P_mean(base) = (1 / N) * Sum_{i=1..N} P_i(base)
        # Standard average model probability (0.0 to 1.0) for individual reads.
        # ---------------------------------------------------------------------
        mean_prob = np.mean(probs, axis=0)
        dom_idx = int(np.argmax(mean_prob))
        dom_base = base_chars[dom_idx]

        # ---------------------------------------------------------------------
        # Discrete Basecall Fractions across N Reads
        # fraction(b) = (1 / N) * Sum_{i=1..N} [ class_pred_i == b ]
        # ---------------------------------------------------------------------
        if 'class_pred' in group.columns:
            preds = group['class_pred']
            frac_X = float(np.mean((preds == 4) | (preds == '4') | (preds == 'X')))
            frac_A = float(np.mean((preds == 0) | (preds == '0') | (preds == 'A')))
            frac_C = float(np.mean((preds == 1) | (preds == '1') | (preds == 'C')))
            frac_G = float(np.mean((preds == 2) | (preds == '2') | (preds == 'G')))
            frac_T = float(np.mean((preds == 3) | (preds == '3') | (preds == 'T')))
        else:
            argmax_calls = np.argmax(probs, axis=1)
            frac_X = float(np.mean(argmax_calls == 4))
            frac_A = float(np.mean(argmax_calls == 0))
            frac_C = float(np.mean(argmax_calls == 1))
            frac_G = float(np.mean(argmax_calls == 2))
            frac_T = float(np.mean(argmax_calls == 3))

        ref_base = None
        if 'label' in group.columns:
            mode_lbl = group['label'].mode()
            if len(mode_lbl) > 0:
                lbl_val = int(mode_lbl.iloc[0])
                if 0 <= lbl_val < len(base_chars):
                    ref_base = base_chars[lbl_val]

        results[int(pos)] = {
            'log_L': log_L,
            'mean_prob': mean_prob,
            'frac_X': frac_X,
            'frac_A': frac_A,
            'frac_C': frac_C,
            'frac_G': frac_G,
            'frac_T': frac_T,
            'read_count': n_used,
            'total_available_reads': n_used,
            'dominant_base': dom_base,
            'ref_base': ref_base
        }

    return results


def calculate_pairwise_consensus(
    forward_file: str,
    reverse_file: str,
    output_file: str,
    num_reads: Optional[int] = None,
    fwd_read_ids_file: Optional[str] = None,
    rev_read_ids_file: Optional[str] = None,
    sampling_mode: str = 'all',
    random_seed: int = 42,
    chemistry_override: Optional[str] = None,
    eps: float = 1e-12,
    positions_already_aligned: bool = False,
    bases: Optional[Tuple[str, str]] = None
) -> pd.DataFrame:
    """
    Main function to compute the new pairwise consensus TSV from forward and reverse per-read TSVs.
    """
    print(f"Loading forward strand: {forward_file}")
    df_fwd = pd.read_csv(forward_file, sep='\t')
    pos_col_fwd = detect_normalized_position_column(df_fwd)

    print(f"Loading reverse strand: {reverse_file}")
    df_rev = pd.read_csv(reverse_file, sep='\t')
    pos_col_rev = detect_normalized_position_column(df_rev)

    if bases:
        # Explicit UB names (basehugger.py pair reads them from each run's model)
        base_X, base_Y = bases
        pair_name = f'{base_X}-{base_Y}'
    else:
        pair_name, base_X, base_Y = detect_chemistry_pair(forward_file, reverse_file, chemistry_override)
    print(f"Detected pairing chemistry: {pair_name} (Forward {base_X} pairs with Reverse {base_Y})")
    print(f"Sampling mode: {sampling_mode} (num_reads={num_reads})")

    # Compute per-strand likelihoods
    fwd_metrics = compute_strand_likelihoods_at_positions(
        df_fwd, pos_col_fwd, num_reads=num_reads, read_ids_file=fwd_read_ids_file,
        sampling_mode=sampling_mode, random_seed=random_seed, eps=eps
    )
    rev_metrics = compute_strand_likelihoods_at_positions(
        df_rev, pos_col_rev, num_reads=num_reads, read_ids_file=rev_read_ids_file,
        sampling_mode=sampling_mode, random_seed=random_seed + 1, eps=eps
    )

    fwd_positions = sorted(fwd_metrics.keys())
    rev_positions = sorted(rev_metrics.keys())

    if not fwd_positions or not rev_positions:
        raise ValueError("No valid positions found in one or both input files.")

    rev_min, rev_max = min(rev_positions), max(rev_positions)
    print(f"Forward positions: {min(fwd_positions)} to {max(fwd_positions)} (total {len(fwd_positions)})")
    print(f"Reverse positions: {rev_min} to {rev_max} (total {len(rev_positions)})")
    if positions_already_aligned:
        print("Positions are already aligned to a shared reference; reverse-index reflection is disabled.")
    else:
        print(f"Applying index reversal for reverse strand: pos_rev = ({rev_max} + {rev_min}) - pos")

    records = []
    base_chars = ['A', 'C', 'G', 'T', 'X']

    for pos_fwd in fwd_positions:
        # ---------------------------------------------------------------------
        # EQUATION: Coordinate Reverse-Complement Alignment
        # pos_rev = (rev_max + rev_min) - pos_fwd
        # Maps 5'->3' forward position to corresponding 3'->5' reverse base
        # (e.g. forward pos 1 pairs with reverse pos 41; center 21 pairs with 21).
        # ---------------------------------------------------------------------
        pos_rev = pos_fwd if positions_already_aligned else rev_max + rev_min - pos_fwd

        if pos_rev not in rev_metrics:
            continue

        f_data = fwd_metrics[pos_fwd]
        r_data = rev_metrics[pos_rev]

        log_L1 = f_data['log_L']  # [ln L_fwd(A), ln L_fwd(C), ln L_fwd(G), ln L_fwd(T), ln L_fwd(X)]
        log_L2 = r_data['log_L']  # [ln L_rev(A), ln L_rev(C), ln L_rev(G), ln L_rev(T), ln L_rev(Y)]

        # ---------------------------------------------------------------------
        # EQUATION: Joint Likelihood of Target Unnatural Base Pair (XY)
        # Likelihood(XY) = Likelihood_fwd(X) * Likelihood_rev(Y)
        # ln Likelihood(XY) = ln L_fwd(X) + ln L_rev(Y)
        # Index 4 is the unnatural base (X on forward, Y on reverse)
        # ---------------------------------------------------------------------
        log_L_XY = log_L1[4] + log_L2[4]

        # ---------------------------------------------------------------------
        # EQUATIONS: Joint Likelihood of Watson-Crick Base Pairs (Canonical)
        # Likelihood(b1:b2) = Likelihood_fwd(b1) * Likelihood_rev(b2)
        # ln Likelihood(b1:b2) = ln L_fwd(b1) + ln L_rev(b2)
        # Base mapping indices: 0=A, 1=C, 2=G, 3=T
        # ---------------------------------------------------------------------
        log_L_AT = log_L1[0] + log_L2[3]  # A on forward (0) pairs with T on reverse (3)
        log_L_TA = log_L1[3] + log_L2[0]  # T on forward (3) pairs with A on reverse (0)
        log_L_GC = log_L1[2] + log_L2[1]  # G on forward (2) pairs with C on reverse (1)
        log_L_CG = log_L1[1] + log_L2[2]  # C on forward (1) pairs with G on reverse (2)

        canonical_log_dict = {
            'AT': log_L_AT,
            'TA': log_L_TA,
            'GC': log_L_GC,
            'CG': log_L_CG
        }

        # ---------------------------------------------------------------------
        # EQUATION: Canonical Sum via Log-Sum-Exp
        # Likelihood(Canonical_Sum) = L(AT) + L(TA) + L(GC) + L(CG)
        # ln L(Canonical_Sum) = ln(exp(ln L_AT) + exp(ln L_TA) + exp(ln L_GC) + exp(ln L_CG))
        # Computed using logsumexp to subtract the maximum value before exp(),
        # which guarantees zero overflow when exponentiating.
        # ---------------------------------------------------------------------
        log_L_canonical_sum = logsumexp(list(canonical_log_dict.values()))

        # Top canonical pair
        top_can_pair = max(canonical_log_dict, key=canonical_log_dict.get)
        log_L_top_can = canonical_log_dict[top_can_pair]

        # ---------------------------------------------------------------------
        # EQUATION: Natural Log Odds (ln_odds)
        # Odds = Likelihood(XY) / Likelihood(Canonical_Sum)
        # ln(Odds) = ln Likelihood(XY) - ln Likelihood(Canonical_Sum)
        # Positive values mean XY is favored; negative values mean canonical is favored.
        # ---------------------------------------------------------------------
        log_odds = log_L_XY - log_L_canonical_sum

        # ---------------------------------------------------------------------
        # EQUATION: Raw Odds (Linear Scale)
        # Odds = exp(ln_odds)
        # Because multiplying 500 reads yields ln_odds > 700 at target positions,
        # standard 64-bit floating point overflows to infinity (inf).
        # We clip bounds at +/- 700 to prevent numerical runtime crashes.
        # ---------------------------------------------------------------------
        if log_odds > 700:
            odds_val = np.inf
        elif log_odds < -700:
            odds_val = 0.0
        else:
            odds_val = float(np.exp(log_odds))

        # ---------------------------------------------------------------------
        # EQUATION: Joint Bayesian Posterior Probability (Bounded [0.0, 1.0])
        # P(XY | Both Strands) = Likelihood(XY) / (Likelihood(XY) + Likelihood(Canonical_Sum))
        # Dividing top and bottom by Likelihood(Canonical_Sum) gives:
        # P(XY | Both Strands) = Odds / (Odds + 1)
        # Substituting Odds = exp(ln_odds) gives the Sigmoid / Logistic function:
        # P(XY | Both Strands) = 1 / (1 + exp(-ln_odds))
        # Evaluated with asymptotic caps at +/- 50 for exact numerical stability.
        # ---------------------------------------------------------------------
        if log_odds >= 50.0:
            posterior_prob = 1.0
        elif log_odds <= -50.0:
            posterior_prob = float(np.exp(log_odds))
        else:
            posterior_prob = float(1.0 / (1.0 + np.exp(-log_odds)))

        # ---------------------------------------------------------------------
        # EQUATIONS: Natural Log-Likelihood Ratios (Discrimination vs Competitors)
        # ln LR = ln Likelihood(XY) - ln Likelihood(Competitor)
        # ---------------------------------------------------------------------
        # Discrimination against the single strongest canonical competitor:
        log_lr_vs_max_canonical = log_L_XY - log_L_top_can
        lr_vs_max_canonical = float(np.exp(np.clip(log_lr_vs_max_canonical, -700, 700)))

        # Discrimination against each individual canonical pair:
        log_lr_vs_AT = log_L_XY - log_L_AT
        log_lr_vs_TA = log_L_XY - log_L_TA
        log_lr_vs_GC = log_L_XY - log_L_GC
        log_lr_vs_CG = log_L_XY - log_L_CG

        # ---------------------------------------------------------------------
        # EQUATION: Consensus Call Determination (Argmax)
        # consensus_call = argmax_{pair} [ ln Likelihood(pair) ]
        # Selects the highest joint likelihood among all 5 possibilities.
        # ---------------------------------------------------------------------
        all_candidate_logs = {
            f'{base_X}{base_Y}': log_L_XY,
            'AT': log_L_AT,
            'TA': log_L_TA,
            'GC': log_L_GC,
            'CG': log_L_CG
        }
        consensus_call = max(all_candidate_logs, key=all_candidate_logs.get)

        # Ground truth reference pair
        ref_pair = None
        ref_fwd = f_data['ref_base']
        ref_rev = r_data['ref_base']
        if ref_fwd and ref_rev:
            ref_fwd_str = base_X if ref_fwd == 'X' else ref_fwd
            ref_rev_str = base_Y if ref_rev == 'X' else ref_rev
            ref_pair = f"{ref_fwd_str}:{ref_rev_str}"

        # Reference pair likelihood ratio if canonical
        log_lr_vs_ref = None
        if ref_pair:
            clean_ref_pair = ref_pair.replace(':', '')
            if clean_ref_pair in canonical_log_dict:
                log_lr_vs_ref = log_L_XY - canonical_log_dict[clean_ref_pair]

        record = {
            'normalized_position': pos_fwd,
            'forward_position': pos_fwd,
            'reverse_position': pos_rev,
            'chemistry': pair_name,
            'forward_reads': f_data['read_count'],
            'reverse_reads': r_data['read_count'],
            
            # Joint Natural Log Likelihood & Odds Metrics (Natural Log, Base e, ln)
            'ln_likelihood_XY': log_L_XY,
            'ln_likelihood_AT': log_L_AT,
            'ln_likelihood_TA': log_L_TA,
            'ln_likelihood_GC': log_L_GC,
            'ln_likelihood_CG': log_L_CG,
            'ln_likelihood_canonical_sum': log_L_canonical_sum,
            'ln_odds': log_odds,
            'odds': odds_val,
            'posterior_probability': posterior_prob,
            
            # Natural Log-Likelihood Ratios (ln_lr)
            'ln_lr_vs_max_canonical': log_lr_vs_max_canonical,
            'lr_vs_max_canonical': lr_vs_max_canonical,
            'top_canonical_pair': top_can_pair,
            'ln_lr_vs_AT': log_lr_vs_AT,
            'ln_lr_vs_TA': log_lr_vs_TA,
            'ln_lr_vs_GC': log_lr_vs_GC,
            'ln_lr_vs_CG': log_lr_vs_CG,
            'ln_lr_vs_ref': log_lr_vs_ref,
            
            # Backwards-compatible aliases
            'log_likelihood_XY': log_L_XY,
            'log_likelihood_canonical_sum': log_L_canonical_sum,
            'log_odds': log_odds,
            
            # Basecall Calls & Reference
            'consensus_basepair_call': consensus_call,
            'reference_basepair': ref_pair,
            'is_target_ub_called': bool(consensus_call == f'{base_X}{base_Y}'),
            
            # Forward Strand Summary
            'forward_mean_prob_A': f_data['mean_prob'][0],
            'forward_mean_prob_C': f_data['mean_prob'][1],
            'forward_mean_prob_G': f_data['mean_prob'][2],
            'forward_mean_prob_T': f_data['mean_prob'][3],
            'forward_mean_prob_X': f_data['mean_prob'][4],
            'forward_fraction_A': f_data.get('frac_A', f_data['mean_prob'][0]),
            'forward_fraction_C': f_data.get('frac_C', f_data['mean_prob'][1]),
            'forward_fraction_G': f_data.get('frac_G', f_data['mean_prob'][2]),
            'forward_fraction_T': f_data.get('frac_T', f_data['mean_prob'][3]),
            'forward_fraction_X': f_data.get('frac_X', f_data['mean_prob'][4]),
            'forward_dominant_base': f_data['dominant_base'],
            
            # Reverse Strand Summary
            'reverse_mean_prob_A': r_data['mean_prob'][0],
            'reverse_mean_prob_C': r_data['mean_prob'][1],
            'reverse_mean_prob_G': r_data['mean_prob'][2],
            'reverse_mean_prob_T': r_data['mean_prob'][3],
            'reverse_mean_prob_Y': r_data['mean_prob'][4],
            'reverse_fraction_A': r_data.get('frac_A', r_data['mean_prob'][0]),
            'reverse_fraction_C': r_data.get('frac_C', r_data['mean_prob'][1]),
            'reverse_fraction_G': r_data.get('frac_G', r_data['mean_prob'][2]),
            'reverse_fraction_T': r_data.get('frac_T', r_data['mean_prob'][3]),
            'reverse_fraction_Y': r_data.get('frac_X', r_data['mean_prob'][4]),
            'reverse_dominant_base': r_data['dominant_base'],

            # Joint Pairwise Geometric Mean Fraction
            'geometric_fraction_XY': float(np.sqrt(f_data.get('frac_X', f_data['mean_prob'][4]) * r_data.get('frac_X', r_data['mean_prob'][4])))
        }
        records.append(record)

    out_df = pd.DataFrame(records)
    out_df = out_df.sort_values('normalized_position').reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    out_df.to_csv(output_file, sep='\t', index=False)
    print(f"Pairwise likelihood consensus successfully written to: {output_file}")
    print(f"Total positions processed: {len(out_df)}")
    return out_df



def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate pairwise likelihood consensus TSV from forward and reverse per-read normalized TSV files."
    )
    parser.add_argument(
        "-f", "--forward", type=str, default=None,
        help="Path to forward per-read normalized TSV file (*_bam_paired_normalized.tsv)"
    )
    parser.add_argument(
        "-r", "--reverse", type=str, default=None,
        help="Path to reverse per-read normalized TSV file (*_bam_paired_normalized.tsv)"
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Path for output pairwise consensus TSV file"
    )
    parser.add_argument(
        "--fwd_read_ids_file", type=str, default=None,
        help="Explicit file containing read IDs for forward strand"
    )
    parser.add_argument(
        "--rev_read_ids_file", type=str, default=None,
        help="Explicit file containing read IDs for reverse strand"
    )
    parser.add_argument(
        "-n", "--num_reads", type=int, default=500,
        help="Number of reads to use per position for likelihood calculation (default: 500)"
    )
    parser.add_argument(
        "--sampling_mode", type=str, default="random", choices=["all", "first", "random"],
        help="Sampling strategy if reads exceed --num_reads (default: 'random')"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sampling (default: 42)"
    )
    parser.add_argument(
        "--chemistry", type=str, default=None,
        help="Pair chemistry override: 'BS', 'PZ', 'DsPx' (auto-detected by default)"
    )
    parser.add_argument(
        "--positions-already-aligned", action="store_true",
        help="Join identical coordinates when both inputs are already projected to one shared reference."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.forward or not args.reverse or not args.output:
        print("Error: -f/--forward, -r/--reverse and -o/--output are required.")
        sys.exit(1)

    calculate_pairwise_consensus(
        forward_file=args.forward,
        reverse_file=args.reverse,
        output_file=args.output,
        num_reads=args.num_reads,
        fwd_read_ids_file=args.fwd_read_ids_file,
        rev_read_ids_file=args.rev_read_ids_file,
        sampling_mode=args.sampling_mode,
        random_seed=args.seed,
        chemistry_override=args.chemistry,
        positions_already_aligned=args.positions_already_aligned
    )
