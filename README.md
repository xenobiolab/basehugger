# Basehugger

Basehugger is a neural network training and analysis pipeline for nanopore sequencing of unnatural base pairs (UBPs) or modified nucleic acids. Using current signal and basecalled sequence as features, Basehugger can perform both per-read and consensus level calls. The unnatural bases (UBs) used for this work are listed below. A scientific manuscript supporting this work will be available upon publication. Basehugger is modeled after ONT's Remora. This project is under active development. 

| UB | Pairs with | FASTA letter |
|---|---|---|
| B | Sn | `B` |
| Sn | B | `S` |
| P | Zn | `P` |
| Zn | P | `Z` |
| Ds | Diol-Px | `D` |
| Diol-Px | Ds | `X` |

Basehugger main handler, `basehugger.py`, can be used to run read preprocessing, read inference, and perform consensus
analysis. 

| Command | |
|---|---|
| [`setup`](#setup) | Create the conda environment and install Dorado |
| [`prepare`](#prepare) | POD5 + reference FASTA → chunk file and aligned BAM |
| [`inference`](#inference) | Chunk file + model → per-read calls and consensus |
| [`consensus`](#consensus) | Rebuild the consensus of an inference run |
| [`pair`](#pair) | Combine a UB run and its partner's run into a base-pair consensus |

## Repository structure

```text
basehugger.py              Command-line interface (setup, prepare, inference, consensus, pair)
xu_train.py, xu_infer.py   Training and inference, LSTM-FC and Xfmer-FC models
sb_train.py, sb_infer.py   Training and inference, LSTM-CTC models
xu_hyperparams.py          Settings for xu_* scripts
sb_hyperparams.py          Settings for sb_* scripts
xu_analyze_consensus.py    Consensus analysis (called by inference and consensus)
bh_models/                 Published models
models/                    Model architectures
lib/                       Helper modules; lib/xu_helper_scripts/ has the training-library chunk scripts
kmers/                     ONT 9-mer level table
test_data/                 Tutorials and test data
basehugger-3-11.yml        Conda environment
```

## Installation

Basehugger has been tested on Ubuntu 22.04.5 LTS (kernel 6.8), NVIDIA RTX 3060 (driver 550, CUDA 12.4), conda 24.5,
Python 3.11, PyTorch 2.5.1 and Dorado 0.8.0. Quick install requires
[conda](https://docs.conda.io/en/latest/miniconda.html).

```bash
git clone https://github.com/xenobiolab/basehugger.git
cd basehugger
python3 basehugger.py setup      # creates bh-3.11, downloads Dorado 0.8.0 + model (~7 GB)
conda activate bh-3.11
python basehugger.py setup --check
```

## Tutorials

| Directory | Description | Time (GPU) |
|---|---|---|
| [`test_data/inference_example/`](test_data/inference_example/README.md) | `prepare`, `inference` and consensus on 100 reads with one B | ~2 min |
| [`test_data/pair_example/`](test_data/pair_example/README.md) | `pair` of the B strand with 100 reads of its Sn strand | ~2 min |
| [`test_data/training_example/`](test_data/training_example/README.md) | Training on 5,000 chunks | <1 min |

Inference on prepared chunks:

```bash
python basehugger.py inference \
    -c test_data/inference_example/GBC_+-20_50_50_bc_anchor_chunks_100_reads.npz \
    -b test_data/inference_example/GBC_100_reads.bam \
    -m bh_models/LSTM-FC/B_LSTM-FC_25M/best_model_checkpoint.pth \
    --run-id example_B
```

Expected consensus sequence: `AGTGATGGTATTGGACTAGGBCTCTTACTGTTGTAACGCAC`.

## Usage

```bash
python basehugger.py prepare -w runs/PZn_x3 -p /data/PZn_x3/pod5 -r PZn_x3.fa
python basehugger.py inference \
    -c runs/PZn_x3/chunks/PZn_x3_P_bc_anchor_chunks.npz \
    -b runs/PZn_x3/bam/PZn_x3_P_aligned.bam \
    -m bh_models/LSTM-FC/P_LSTM-FC_25M/best_model_checkpoint.pth
```

`prepare` prints the `inference` command when it finishes. All commands take `-h`.

### basehugger setup

| Option | Default | |
|---|---|---|
| `--use-dorado PATH` | – | Use an existing Dorado |
| `--dorado-version` | `0.8.0` | Published models were trained on 0.8.0 basecalls; other versions may change results |
| `--model` | `dna_r10.4.1_e8.2_400bps_sup@v5.0.0` | Dorado basecalling model |
| `--tools-dir` | `tools/` | Download location |
| `--env-name`, `--env-prefix` | `bh-3.11` | Conda environment |
| `--skip-env`, `--skip-dorado` | off | Skip a step |
| `--check` | off | Report status only |

### basehugger prepare

Makes chunks for inference (for training chunks see [Training](#training)). Basecalls (Dorado),
aligns (minimap2), keeps the reads of one strand, and extracts chunks for the UB ± `--range` bases. Write the UB in the reference with its FASTA letter
(e.g. `...AAGTPCAGT...`); an [xFASTA](#xfasta) is also accepted. Every UB position in the window
is labelled as the `-x` UB. A reference with several UB types needs `-x`. A reference with no UB
written is centred on its middle base (labelled as `-x`, or all DNA without `-x`).

Reads are kept from one strand per run: `+` reads match the reference as written, `-` reads its
complement. Run `prepare` once per strand on the same POD5 for `pair`.

| Option | Default | |
|---|---|---|
| `-w, --working-dir` | *required* | Output folder |
| `-p, --pod5-dir` | *required* | Raw `.pod5` files |
| `-r, --reference` | *required* | Reference FASTA |
| `-x, --xna` | UB in the reference | UB to label; its partner implies `-` reads (e.g. `Zn` on a P reference) |
| `--strand` | from `-x` | `+` or `-` reads; overrides `-x` (e.g. `-x Sn --strand +`) |
| `--range` | 10 | Bases on each side of the UB(s) |
| `--shift` | 0 | Shift the window (read orientation) |
| `--chunk-context` | `50 50` | Must match the model |
| `--kmer-context` | `4 4` | |
| `--pod-merge` | 500 | POD5 files per batch |
| `--region-filter` | off | Keep only reads covering UB ± 5 without indels (for training sets; indels are otherwise filtered at consensus) |
| `--full-length` | off | Keep only reads whose alignment spans the whole reference |
| `--no-indels` | off | Keep only reads whose alignment has no insertion or deletion anywhere |
| `--reads-per-reference N` | all | First N reads of each reference (after filtering), in chunks and BAM |
| `--ref-anchor` | off | Reference-anchored chunks (`*_ref_anchor_chunks.npz`) instead of basecall-anchored; inference/consensus position mapping assumes basecall-anchored chunks |
| `--rebasecall` | off | Ignore existing basecalls |
| `-t, --threads` | 8 | |

Outputs `WORK_DIR/chunks/*_bc_anchor_chunks.npz` and `WORK_DIR/bam/*_aligned.bam`, one pair per
reference in a multi-record FASTA (named by reference); pass them all to `inference` to get a consensus
for each. Reruns reuse existing basecalls. Paths must not contain spaces. Only the six UBs above are
accepted; `lib/bh_prepare.py` says how to add one.

### basehugger inference

The model's UB and chunk context are read from its `config.json`; CTC models run through
`sb_infer.py`.

| Option | Default | |
|---|---|---|
| `-c, --chunks` | *required* | Chunk file(s) |
| `-m, --model` | `inference_model` in `xu_hyperparams.py` | Checkpoint or model folder |
| `-b, --bam` | – | Aligned BAM; enables consensus |
| `-w, --output-dir` | `results/` | |
| `--run-id` | random | |
| `--indel-filter-mode` | `focus` | Drop reads with an indel at/beside a chunk position (`focus`), anywhere (`global`), `both` or `none` |
| `--consensus-reads` | 5000 | |
| `--batch-size`, `--confidence-threshold`, `--params` | model's | Overrides |

```
results/<run_id>-i/<dataset>/
├── per-read_modifications_<dataset>.tsv          per-read probabilities (prob_0..4 = A, C, G, T, UB)
├── per-read_modifications_<dataset>_bam_paired_normalized.tsv
├── confusion_matrix_<dataset>.pdf                 against the reference labels
└── consensus_results/
    ├── consensus_likelihood.fasta                likelihood consensus
    ├── consensus_fraction.fasta                  majority-vote consensus
    ├── consensus_results.tsv
    ├── strand_likelihood_consensus.tsv
    ├── consensus_basecall_x_fraction.pdf         UB fraction + sequence logo
    ├── consensus_basecall_chromatogram.pdf       basecall fractions as peaks
    ├── consensus_basecall_fraction_heatmap.pdf
    └── consensus_basecall_likelihood.pdf         log odds and posterior of the UB
```

`consensus_likelihood.fasta` holds the strand-likelihood consensus (argmax of the product of per-read
probabilities), with the UB written as its letter (e.g. `B`) and named `<reference>_<letter>`.
`consensus_fraction.fasta` calls the base most reads are called as; use it where the reference has
mixed bases (e.g. `N`), which can inflate the UB likelihood.
`strand_likelihood_consensus.tsv` gives the log odds and posterior of the UB (columns `*_X`) at each position; `consensus_results.tsv` has per-position base fractions and the
majority-vote calls.

### basehugger consensus

```bash
python basehugger.py consensus -d results/<run_id>-i [--indel-filter-mode MODE] [--consensus-reads N] [--tables-only]
```

### basehugger pair

Combines two inference runs, one per strand, with partner models (B/Sn, P/Zn, Ds/Diol-Px). Each
position is called as the UB pair or one of the four Watson-Crick-Franklin pairs by joint likelihood.

```bash
python basehugger.py pair -f results/<UB_run>-i -r results/<partner_run>-i
```

| Option | Default | |
|---|---|---|
| `-n, --reads` | 100 | Reads per strand (`0` = all) |
| `-o, --output-dir` | `results/<f>_<r>-pair/` | |
| `--forward-dataset`, `--reverse-dataset` | – | Pick a dataset when a run has several |
| `--positions-already-aligned` | off | Don't reverse the second strand's positions |

Outputs `pairwise_likelihood_consensus.tsv` (joint log likelihoods, log odds, posterior),
`pairwise_likelihood_consensus.fasta` and `pairwise_likelihood.pdf` (log odds and posterior of the
UB pair).

## Models

Accompanying publication describes the develop of 18 basecalling models corresponding to 6 unnatural bases and 3 architectures. Models from publication can be found in `bh_models/<architecture>/<UB>_<architecture>_25M/`. All models were trained on a remora chunk
context of `50 50` and k-mer context of `4 4`. Model benchmarks will be available in the accompanying publication. 

| Folder | Architecture | Training script |
|---|---|---|
| `LSTM-FC/` | `models/ConvLSTM_w_kmer_enc.py` | `xu_train.py` |
| `Xfmer-FC/` | `models/Transformer_w_kmer.py` | `xu_train.py` |
| `LSTM-CTC/` | `models/CTC_LSTM.py` | `sb_train.py` |

## Training

Settings are in `xu_hyperparams.py` (`sb_hyperparams.py` for CTC) and can be overridden with
`--params '{...}'` or `--params-override config.json`. Example with a published model's settings:

```bash
python xu_train.py \
    --params-override bh_models/LSTM-FC/B_LSTM-FC_25M/config.json \
    --params '{"training_chunks": ["test_data/training_example"], "external_validation_chunks": [], "num_epochs": 2}' \
    --run-id example_B_LSTM
```

The trained model is written to `results/<run_id>/best_model_checkpoint.pth`.
Use `sb_train.py` for `LSTM-CTC` models.

Training chunks for the published models were made with
`lib/xu_helper_scripts/xu_mod_chunk_all_batch_basecall_anchor.py` (UB) and
`lib/xu_helper_scripts/xu_can_chunk_all_batch_basecall_anchor.py` (canonical); usage is at the top of each.

## xFASTA

xFASTA format was previously developed to encode unnatural base information in a FASTA-friendly header. xFASTA stores the UB position in the header and a placeholder base in the sequence:

```fasta
>reference_header
ATGGCAACAGGATGABAAGGACGTA
```

```fasta
>reference_header+XPOS[B:15]
ATGGCAACAGGATGANAAGGACGTA
```

`prepare` converts a FASTA to an xFASTA automatically.

---

## Status

Basehugger is under active development and intended for research use. Repository will be updated with accompanying manuscript as early as it becomes available. 

