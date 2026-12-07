# Inference example

100 reads of a 90-mer with one B at position 45 (subset of the B benchmarking set).

| File | |
|---|---|
| `pod5/GBC_100_reads.pod5` | Raw signal |
| `BSn_90mer_B.fa` | Reference |
| `GBC_+-20_50_50_bc_anchor_chunks_100_reads.npz` | Chunks for positions 25–65 (`50 50` / `4 4` context) |
| `GBC_100_reads.bam` | Aligned reads for the chunks |

From raw reads (needs Dorado):

```bash
python basehugger.py prepare -w runs/example_B -p test_data/inference_example/pod5 \
    -r test_data/inference_example/BSn_90mer_B.fa --range 20
python basehugger.py inference \
    -c runs/example_B/chunks/example_B_B_bc_anchor_chunks.npz \
    -b runs/example_B/bam/example_B_B_aligned.bam \
    -m bh_models/LSTM-FC/B_LSTM-FC_25M/best_model_checkpoint.pth --run-id example_B_prepare
```

From the included chunks:

```bash
python basehugger.py inference \
    -c test_data/inference_example/GBC_+-20_50_50_bc_anchor_chunks_100_reads.npz \
    -b test_data/inference_example/GBC_100_reads.bam \
    -m bh_models/LSTM-FC/B_LSTM-FC_25M/best_model_checkpoint.pth --run-id example_B
```

Expected consensus (`results/<run_id>-i/<dataset>/consensus_results/consensus_likelihood.fasta`),
with X at reference position 45:

```
AGTGATGGTATTGGACTAGGBCTCTTACTGTTGTAACGCAC
```
