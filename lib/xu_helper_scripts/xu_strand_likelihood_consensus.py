#!/usr/bin/env python3
"""
xu_strand_likelihood_consensus.py

Generates single-strand consensus statistics and figures as a direct alternative
to the pairwise likelihood pipeline and traditional heuristic consensus.

Mathematical Formulations (Natural Logarithm, Base e, ln):
------------------------------------------------------------
All calculations are performed strictly using the NATURAL LOGARITHM (base e, ln),
implemented via NumPy (np.log) and stabilized using logsumexp.

1. Model basecall probabilities of read i at position p:
   P_i(b) for b in {A, C, G, T, X}
   Extracted from columns prob_0 (A), prob_1 (C), prob_2 (G), prob_3 (T), prob_4 (X).

2. Arithmetic Mean Basecall Probabilities across N reads:
   P_mean(b) = (1 / N) * Sum_{i=1..N} P_i(b)

3. Basecall Fractions across N reads:
   fraction(b) = (Count of reads where class_pred == b) / N

4. Single-Strand Likelihoods across N reads in ln-space:
   L(b) = Product_{i=1..N} P_i(b)
   ln L(b) = Sum_{i=1..N} ln P_i(b)

5. Canonical Sum in ln-space via logsumexp:
   L_canonical = L(A) + L(C) + L(G) + L(T)
   ln L_canonical = logsumexp([ln L(A), ln L(C), ln L(G), ln L(T)])

6. Natural Log Odds (ln_odds):
   ln_odds_X = ln L(X) - ln L_canonical
   Odds_X = exp(ln_odds_X) = L(X) / L_canonical

7. Single-Strand Bayesian Posterior Probability:
   Posterior_X = L(X) / [ L(X) + L_canonical ] = Odds_X / (Odds_X + 1)
   Numerically evaluated as: 1 / (1 + exp(-ln_odds_X))

8. Per-Read Odds Ratio:
   Per-Read Odds = exp(ln_odds_X / N)

9. Consensus Basecall:
   Consensus Base = argmax_{b in {A, C, G, T, X}} [ ln L(b) ]
"""

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/26
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

# Standard 5-class nucleotide mapping
BASE_CHARS = ['A', 'C', 'G', 'T', 'X']
PROB_COLS = ['prob_0', 'prob_1', 'prob_2', 'prob_3', 'prob_4']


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


def compute_strand_likelihood_consensus(
    input_tsv: str,
    output_tsv: str,
    num_reads: Optional[int] = 500,
    read_ids_file: Optional[str] = None,
    sampling_mode: str = 'all',
    random_seed: int = 42,
    eps: float = 1e-12
) -> pd.DataFrame:
    """
    Computes single-strand likelihood statistics across positions for a given dataset.
    """
    print(f"Reading input file: {input_tsv}")
    df = pd.read_csv(input_tsv, sep='\t')
    pos_col = detect_normalized_position_column(df)

    # Subsample unique reads across the entire dataset to maintain balanced read tracking
    if read_ids_file is not None and os.path.exists(read_ids_file):
        with open(read_ids_file) as f:
            selected_reads = set(line.strip() for line in f if line.strip())
        df = df[df['read_id'].isin(selected_reads)]
        print(f"Loaded {len(selected_reads)} read IDs from {read_ids_file} (filtered to {df['read_id'].nunique()} reads).")
    elif num_reads is not None and num_reads > 0:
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
            print(f"Subsampled {len(selected_reads)} reads from {len(unique_reads)} total unique reads.")
        else:
            print(f"Using all {len(unique_reads)} available unique reads (<= num_reads={num_reads}).")

    grouped = df.groupby(pos_col)
    records = []

    for pos, group in grouped:
        n_used = len(group)
        # Extract the model's 5 predicted probabilities: [P(A), P(C), P(G), P(T), P(X)]
        probs = group[PROB_COLS].to_numpy(dtype=np.float64)
        # Clip probabilities to prevent taking ln(0), which yields -infinity
        probs = np.clip(probs, eps, 1.0)

        # ---------------------------------------------------------------------
        # EQUATION: Strand Likelihood in Natural Log Space
        # L(b) = Product_{i=1..N} P_i(b)
        # ln L(b) = Sum_{i=1..N} ln P_i(b)
        # Summing natural logs converts multiplication into addition and
        # avoids underflow to 0.0 across hundreds of reads.
        # Shape: (5,) [ln L(A), ln L(C), ln L(G), ln L(T), ln L(X)]
        # ---------------------------------------------------------------------
        ln_L = np.sum(np.log(probs), axis=0)
        ln_L_A = ln_L[0]
        ln_L_C = ln_L[1]
        ln_L_G = ln_L[2]
        ln_L_T = ln_L[3]
        ln_L_X = ln_L[4]

        # ---------------------------------------------------------------------
        # EQUATION: Canonical Sum via Log-Sum-Exp
        # L_canonical = L(A) + L(C) + L(G) + L(T)
        # ln L_canonical = logsumexp([ln L(A), ln L(C), ln L(G), ln L(T)])
        # ---------------------------------------------------------------------
        canonical_ln_dict = {
            'A': ln_L_A,
            'C': ln_L_C,
            'G': ln_L_G,
            'T': ln_L_T
        }
        ln_L_canonical_sum = logsumexp(list(canonical_ln_dict.values()))
        top_canonical_base = max(canonical_ln_dict, key=canonical_ln_dict.get)
        ln_L_top_canonical = canonical_ln_dict[top_canonical_base]

        # ---------------------------------------------------------------------
        # EQUATION: Natural Log Odds (ln_odds)
        # Odds_X = L(X) / L_canonical
        # ln_odds_X = ln L(X) - ln L_canonical
        # ---------------------------------------------------------------------
        ln_odds_X = ln_L_X - ln_L_canonical_sum

        # Raw Odds with runtime overflow protection
        if ln_odds_X > 700:
            odds_val = np.inf
        elif ln_odds_X < -700:
            odds_val = 0.0
        else:
            odds_val = float(np.exp(ln_odds_X))

        # ---------------------------------------------------------------------
        # EQUATION: Per-Read Odds Ratio
        # Per-Read Odds = exp(ln_odds_X / N)
        # Represents the fold-enrichment of X over canonical on a single read.
        # ---------------------------------------------------------------------
        per_read_odds = float(np.exp(ln_odds_X / n_used)) if n_used > 0 else 0.0

        # ---------------------------------------------------------------------
        # EQUATION: Single-Strand Bayesian Posterior Probability (Bounded [0, 1])
        # P(X | Strand Reads) = L(X) / (L(X) + L_canonical) = Odds / (Odds + 1)
        # Evaluated via the Sigmoid function: 1 / (1 + exp(-ln_odds_X))
        # ---------------------------------------------------------------------
        if ln_odds_X >= 50.0:
            posterior_prob_X = 1.0
        elif ln_odds_X <= -50.0:
            posterior_prob_X = float(np.exp(ln_odds_X))
        else:
            posterior_prob_X = float(1.0 / (1.0 + np.exp(-ln_odds_X)))

        # ---------------------------------------------------------------------
        # EQUATION: Natural Log-Likelihood Ratio vs Top Canonical Competitor
        # ln LR = ln L(X) - ln L(top_canonical)
        # ---------------------------------------------------------------------
        ln_lr_vs_max_canonical = ln_L_X - ln_L_top_canonical

        # ---------------------------------------------------------------------
        # EQUATION: Consensus Basecall (Argmax)
        # consensus_call = argmax_{b in {A, C, G, T, X}} [ ln L(b) ]
        # ---------------------------------------------------------------------
        all_candidate_ln = {
            'A': ln_L_A,
            'C': ln_L_C,
            'G': ln_L_G,
            'T': ln_L_T,
            'X': ln_L_X
        }
        consensus_call = max(all_candidate_ln, key=all_candidate_ln.get)

        # ---------------------------------------------------------------------
        # EQUATION: Single-Strand Arithmetic Mean Probabilities
        # mean_prob(b) = (1 / N) * Sum_{i=1..N} P_i(b)
        # ---------------------------------------------------------------------
        mean_probs = np.mean(probs, axis=0)
        mean_prob_A = mean_probs[0]
        mean_prob_C = mean_probs[1]
        mean_prob_G = mean_probs[2]
        mean_prob_T = mean_probs[3]
        mean_prob_X = mean_probs[4]

        # ---------------------------------------------------------------------
        # EQUATION: Discrete Basecall Fractions across N Reads
        # fraction(b) = (1 / N) * Sum_{i=1..N} [ class_pred_i == b ]
        # This is the average of the discrete basecall indicators across all N reads
        # at position p for each of the 5 candidate calls (A, C, G, T, X).
        # ---------------------------------------------------------------------
        if 'class_pred' in group.columns:
            preds = group['class_pred']
            # Compute average indicator across all reads for each of the 5 calls
            frac_A = float(np.mean((preds == 0) | (preds == '0') | (preds == 'A')))
            frac_C = float(np.mean((preds == 1) | (preds == '1') | (preds == 'C')))
            frac_G = float(np.mean((preds == 2) | (preds == '2') | (preds == 'G')))
            frac_T = float(np.mean((preds == 3) | (preds == '3') | (preds == 'T')))
            frac_X = float(np.mean((preds == 4) | (preds == '4') | (preds == 'X')))
        else:
            # Fallback to arithmetic mean probabilities if discrete predictions are absent
            frac_A, frac_C, frac_G, frac_T, frac_X = mean_prob_A, mean_prob_C, mean_prob_G, mean_prob_T, mean_prob_X

        # ---------------------------------------------------------------------
        # EQUATION: Read Probability Distribution Statistics (for Box & Whisker plots)
        # Computes full distribution quartiles and percentiles across reads:
        # Min, 5th percentile (lower whisker), 25th percentile (Q1),
        # Median (50th percentile), 75th percentile (Q3), 95th percentile (upper whisker),
        # Max, Mean, and Standard Deviation of P_i(X) at position p.
        # ---------------------------------------------------------------------
        prob_X_vals = probs[:, 4]
        p_x_min = float(np.min(prob_X_vals))
        p_x_q05 = float(np.percentile(prob_X_vals, 5))
        p_x_q25 = float(np.percentile(prob_X_vals, 25))
        p_x_median = float(np.percentile(prob_X_vals, 50))
        p_x_q75 = float(np.percentile(prob_X_vals, 75))
        p_x_q95 = float(np.percentile(prob_X_vals, 95))
        p_x_max = float(np.max(prob_X_vals))
        p_x_std = float(np.std(prob_X_vals))

        # Ground truth label if available
        ref_base = None
        if 'label' in group.columns:
            mode_lbl = group['label'].mode()
            if len(mode_lbl) > 0:
                lbl_val = int(mode_lbl.iloc[0])
                if 0 <= lbl_val < len(BASE_CHARS):
                    ref_base = BASE_CHARS[lbl_val]

        records.append({
            'normalized_position': int(pos),
            'position': int(pos),
            'read_count': n_used,
            
            # Natural Log-Likelihoods (base e, ln)
            'ln_likelihood_X': ln_L_X,
            'ln_likelihood_A': ln_L_A,
            'ln_likelihood_C': ln_L_C,
            'ln_likelihood_G': ln_L_G,
            'ln_likelihood_T': ln_L_T,
            'ln_likelihood_canonical_sum': ln_L_canonical_sum,
            
            # Natural Log Odds & Posterior
            'ln_odds_X': ln_odds_X,
            'odds_X': odds_val,
            'per_read_odds_X': per_read_odds,
            'posterior_probability_X': posterior_prob_X,
            'ln_lr_vs_max_canonical': ln_lr_vs_max_canonical,
            'top_canonical_base': top_canonical_base,
            
            # Consensus Decision
            'consensus_basecall': consensus_call,
            'reference_base': ref_base,
            'is_target_ub_called': bool(consensus_call == 'X'),
            
            # Arithmetic Mean Probabilities
            'mean_prob_A': mean_prob_A,
            'mean_prob_C': mean_prob_C,
            'mean_prob_G': mean_prob_G,
            'mean_prob_T': mean_prob_T,
            'mean_prob_X': mean_prob_X,
            'prob_0_mean': mean_prob_A,
            'prob_1_mean': mean_prob_C,
            'prob_2_mean': mean_prob_G,
            'prob_3_mean': mean_prob_T,
            'prob_4_mean': mean_prob_X,
            
            # Discrete Basecall Fractions (Average of Discrete Basecalls across Reads)
            'fraction_A': frac_A,
            'fraction_C': frac_C,
            'fraction_G': frac_G,
            'fraction_T': frac_T,
            'fraction_X': frac_X,
            'fraction_called_0': frac_A,
            'fraction_called_1': frac_C,
            'fraction_called_2': frac_G,
            'fraction_called_3': frac_T,
            'fraction_called_4': frac_X,
            'fraction_called_X': frac_X,
            
            # Distribution Statistics for P(X) across Reads
            'prob_X_min': p_x_min,
            'prob_X_q05': p_x_q05,
            'prob_X_q25': p_x_q25,
            'prob_X_median': p_x_median,
            'prob_X_q75': p_x_q75,
            'prob_X_q95': p_x_q95,
            'prob_X_max': p_x_max,
            'prob_X_std': p_x_std
        })

    out_df = pd.DataFrame(records).sort_values('normalized_position').reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_tsv)), exist_ok=True)
    out_df.to_csv(output_tsv, sep='\t', index=False)
    print(f"Strand likelihood consensus successfully saved to: {output_tsv}")
    return out_df



def main():
    parser = argparse.ArgumentParser(description="Single-strand likelihood consensus from a per-read normalized TSV")
    parser.add_argument("--input", "-i", type=str, required=True, help="Per-read normalized TSV (*_bam_paired_normalized.tsv)")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output strand likelihood TSV")
    parser.add_argument("--read_ids_file", type=str, default=None, help="File of read IDs to use (one per line)")
    parser.add_argument("--num_reads", "-n", type=int, default=500, help="Reads to use; 0 = all (default: 500)")
    parser.add_argument("--sampling_mode", type=str, default="random", choices=["all", "first", "random"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    compute_strand_likelihood_consensus(
        args.input,
        args.output,
        num_reads=args.num_reads if args.num_reads > 0 else None,
        read_ids_file=args.read_ids_file,
        sampling_mode=args.sampling_mode,
        random_seed=args.seed
    )


if __name__ == "__main__":
    main()
