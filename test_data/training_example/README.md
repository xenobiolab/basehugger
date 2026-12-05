# Training example

5,000 chunks from the B LSTM's training data (`50 50` / `4 4` context).

| File | Chunks |
|---|---|
| `B_example_1k_chunks.npz` | 1,000 B |
| `ATGC_example_4k_chunks.npz` | 1,000 each of A, C, G, T |

```bash
# LSTM (transformer: use bh_models/Xfmer-FC/B_Xfmer-FC_25M/config.json)
python xu_train.py \
    --params-override bh_models/LSTM-FC/B_LSTM-FC_25M/config.json \
    --params '{"training_chunks": ["test_data/training_example"], "external_validation_chunks": [], "num_epochs": 2}' \
    --output-dir results --run-id example_B_LSTM

# CTC
python sb_train.py \
    --params-override bh_models/LSTM-CTC/B_LSTM-CTC_25M/config.json \
    --params '{"training_chunks": ["test_data/training_example"], "external_validation_chunks": [], "num_epochs": 2}' \
    --output-dir results --run-id example_B_CTC
```

This checks that training runs; the dataset is too small for useful accuracy. To use the result:

```bash
python basehugger.py inference -c test_data/training_example/B_example_1k_chunks.npz \
    -m results/example_B_LSTM/best_model_checkpoint.pth -x B
```
