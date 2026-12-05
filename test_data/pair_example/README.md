# Pair example

100 reads of the reverse strand of the [inference example](../inference_example/README.md) 90-mer,
with Sn opposite the B (subset of the Sn benchmarking set). Pairing the two strands calls the B-Sn pair.

| File | |
|---|---|
| `pod5/GSnC_100_reads.pod5` | Raw signal |
| `GSnC_+-20_50_50_bc_anchor_chunks_100_reads.npz` | Chunks for positions 25–65 (`50 50` / `4 4` context) |
| `GSnC_100_reads.bam` | Aligned reads for the chunks |

From the included chunks:

```bash
python basehugger.py inference \
    -c test_data/inference_example/GBC_+-20_50_50_bc_anchor_chunks_100_reads.npz \
    -b test_data/inference_example/GBC_100_reads.bam \
    -m bh_models/LSTM-FC/B_LSTM-FC_25M/best_model_checkpoint.pth --run-id example_B
python basehugger.py inference \
    -c test_data/pair_example/GSnC_+-20_50_50_bc_anchor_chunks_100_reads.npz \
    -b test_data/pair_example/GSnC_100_reads.bam \
    -m bh_models/LSTM-FC/Sn_LSTM-FC_25M/best_model_checkpoint.pth --run-id example_Sn
python basehugger.py pair -f results/example_B-i -r results/example_Sn-i
```

From raw reads (needs Dorado), run the inference example's `prepare` route for B, then for Sn
(same reference, `-x Sn` labels the reverse-strand reads):

```bash
python basehugger.py prepare -w runs/example_Sn -p test_data/pair_example/pod5 \
    -r test_data/inference_example/BSn_90mer_B.fa -x Sn --range 20
python basehugger.py inference \
    -c runs/example_Sn/chunks/example_Sn_Sn_bc_anchor_chunks.npz \
    -b runs/example_Sn/bam/example_Sn_Sn_aligned.bam \
    -m bh_models/LSTM-FC/Sn_LSTM-FC_25M/best_model_checkpoint.pth --run-id example_Sn_prepare
python basehugger.py pair -f results/example_B_prepare-i -r results/example_Sn_prepare-i
```

Expected B-Sn call at positions 19–21 (`results/example_B-i_example_Sn-i-pair/pairwise_likelihood_consensus.fasta`):

```
AGTGATGGTATTGGACTAGBBBTCTTACTGTTGTAACGCAC
```
