# Architecture comparison (Tier 1)

A controlled comparison of encoder types (RNN, GRU, LSTM, BiLSTM), with and without a pointer, plus re-runs of the two teammate models under one shared decoder. Run everything from `rnn_seq2seq/`. All runs use seed 42 and were trained on GPU.

## Folders and files

| Path | What it is |
|---|---|
| `arch/` | Block A. A copy of `BiLSTM_pointer/{model,config,train,decode,metrics,pointer_data,decode_grid}.py`. Changes: `encoder_type` adds `gru` and `rnn` (512 units, one direction; `h_n` feeds both `bridge_h` and `bridge_c`). Paths point to `comparison/arch/runs`. `train.py` writes `result.json`. `decode.py` gains `--out` (CSV plus `.npz` with attention argmax, attention entropy, p_gen and copy share per output word) and `--max-rows`. |
| `arch/param_check.py` | Builds A1–A8 and checks A3 = 8,088,057 and A4 = 7,563,769 trainable, 15,571,200 frozen. Also checks that the runs differ only in the encoder and the p_gen gate. Writes `param_counts.json`. |
| `gru/` | Block B. TensorFlow port of Tikul's notebook. `gru_model.py` holds his cells, unchanged except where marked "COMPARISON". `train_gru.py` is his loop plus `best_bertscore/`. `decode_gru.py` decodes with modes D2, D2u, D2r and own. |
| `rnn/` | Block C. PyTorch port of Ihina's notebook. `rnn_model.py` holds her classes, copied from the notebook cells, with `emb_scale` and `bahdanau` attention added (marked "COMPARISON"). `train_rnn.py` is her M4 `TRAIN_CONFIG`, run for all 30 epochs, saving `best.pt` and `best_bertscore.pt`. `decode_rnn.py` decodes with modes D2, D2u, D2r and own. |
| `common/d2.py` | **The one decoder used for every model** (numpy only, so it serves PyTorch and TensorFlow alike): the beam search of `BiLSTM_pointer/decode.py beam_decode`, the repeat block and `<UNK>` replacement. Each block only supplies a step function that runs its model one token ahead. |
| `common/d2_test.py` | Checks that all three code bases use `common/d2.py`, that its rule and `<UNK>` replacement match `BiLSTM_pointer/decode.py`, and that its beam search gives the same headlines as `BiLSTM_pointer` `beam_decode` on `ptr_s42` (5 val rows, blocking on and off). Run by `submit_tier1.sh` before anything is submitted. |
| `runs.py` | Table of run IDs: ID → block, run folder, label. |
| `decode_all.py` | Runs every decode for one ID into `preds/<ID>/<split>_<ckpt>_<mode>.csv`. That is val and test × best and best_bertscore × D2 and D2u, plus best_bertscore D2r, plus own decoding for G0/R0 (best checkpoint). |
| `analyze.py` | Scores every prediction file with `shared/evaluate.py`, adds the text, UNK and copy statistics, and writes `results/`. |
| `cluster/` | `env_tf.sh` (one-time TF env), `gpu_torch` / `gpu_tf` / `cpu_torch` / `cpu_tf` `.sbatch`, and `submit_tier1.sh`. Logs go to `cluster/logs/` and job ids to `cluster/jobs_tier1.txt`. |
| `preds/`, `results/` | Outputs (created on a GPU cluster). |

## Runs

| ID | Run folder | What |
|---|---|---|
| A1–A4 | `arch/runs/A1_rnn512`, `A2_gru512`, `A3_lstm512`, `A4_bilstm256x2` | E2 recipe, no pointer |
| A5–A7 | `arch/runs/A5_rnn512_ptr`, `A6_gru512_ptr`, `A7_lstm512_ptr` | E2 recipe + pointer |
| A8 | `BiLSTM_pointer/runs/ptr_s42` | existing pointer run, decoded only |
| G0–G4 | `gru/runs/G0_gru256_copy_ft831`, `G1_gru256_copy`, `G2_gru256_nocopy`, `G3_gru512_copy`, `G4_gru512_nocopy` | Tikul's GRU |
| R0–R3 | `rnn/runs/R0_m4`, `R1_m4_x13`, `R2_m4_bahdanau`, `R3_m4_x13_bahdanau` | Ihina's M4 |
| I1, I2 | `rnn_v2/runs/I1`, `rnn_v2/runs/I2` | Ihina's new notebook (`rnn_v2/Teammate1_StackedRNN_Pointer_comparison.ipynb`, a copy of her `Teammate1_StackedRNN_Pointer` with SKIP_PIP, SKIP_SEARCH, the val-loss and val-BERTScore checkpoints and a Part 12 export added): her selected RNN (1-layer RNN encoder and decoder, 512, x13, scaled dot-product attention, lr 1e-3 halved on plateau, early stop on val chrF) without (I1) and with (I2) her pointer. Checkpoints `best`, `best_bertscore` and `best_chrf` (her rule); `best_chrf` also with her own beam (`own`). Run on a GPU cluster with `bash comparison/cluster/submit_ihina_v2.sh`. |

## Decoding

- **D2:** beam 10, score / len^0.6, max 25 tokens, no minimum length; never repeat a word pair, never the word just produced (any casing); no `<UNK>` replacement.
- **D2u:** D2, then each `<UNK>` becomes the most-attended article word (dropped when that position is the end marker).
- **D2r:** beam 10, lp 0.6, no blocking.

All three modes use one beam search, `common/d2.py beam_search` (the BiLSTM/LSTM study's `beam_decode`: shrinking beam, final score / len^0.6, `<PAD>`/`<SOS>` never produced). Block A calls it from `arch/decode.py beam_decode`, Block C from `rnn_model.d2_beam_decode`, Block B from `gru_model.d2_beam_raw`. Each passes its own model's next-token log-probabilities and attention, so the comparison differs only in the model. Before the switch, each block's own beam code was checked against the shared one and gave identical headlines (A: `ptr_s42`, 30 val rows; B and C: untrained models). The "own" mode for G0 and R0 still uses the teammates' decoders (his `beam_raw` beam 3; her `beam_search_generate` beam 4).

## Implementation notes

- **`<PAD>`/`<SOS>` never produced (all models):** the shared decoder bans both. The GRU needs it: his pointer distribution moves the attention on the article's `<EOS>` onto `<PAD>`. For the BiLSTM/LSTM models it changes nothing (checked on `ptr_s42`).
- **Block A `best_bertscore` from epoch 1:** Block A keeps the pointer code's `best_bertscore` rule, which can save from epoch 1, so that it matches A8 (`ptr_s42`). Blocks B and C score from epoch 5.
- **Greedy val decode for `best_bertscore` (B and C):** no blocking, no minimum length, no `<UNK>` replacement. His `to_text_plain` does replace `<UNK>`, so it is not used here.
- **Block C model selection:** her patience-5 early stop is off; all 30 epochs run.
- **GRU without cuDNN (Block B):** V100 GPUs fail inside cuDNN's GRU kernel with the cuDNN 9.28 that TF 2.22 installs (`CudnnRNNV3`, status 5003). His two GRU layers therefore use Keras's generic kernel (`use_cudnn=False`): same GRU, same weights, slower on GPU. Setting `COMPARISON_GRU_CUDNN=1` switches cuDNN back on. TF also takes GPU memory only as needed (memory growth), so the BERTScore subprocess (PyTorch) fits on the same GPU.
- **Extra `cpu_tf.sbatch`:** added so the GRU decodes run on CPU without holding a GPU.
- **Run table in `runs.py`:** analyze.py and decode_all.py import it from there; it is plain Python so the TF env can load it too.
