# Sequence-to-sequence RNNs for headline generation

A BiLSTM encoder with a 2-layer LSTM decoder and Bahdanau attention, trained from scratch on 8,000
Inshorts articles with frozen FastText embeddings, then extended with a pointer-generator
(See et al., 2017) and coverage. A controlled comparison then swaps the encoder for an RNN, GRU or
unidirectional LSTM with everything else held fixed. Run every command from this folder.

## Final model

BiLSTM 256 x 2 encoder, 2-layer residual LSTM decoder (256), Bahdanau attention (256), frozen FastText
crawl-300d-2M-subword vectors scaled x13, pointer-generator, coverage loss (λ = 1). Adam 3e-3, label
smoothing 0.3, early stopping on validation BERTScore. Decoding: beam 10, length penalty 0.6, no repeated
word pairs and no word repeated straight after itself. 7.56M trainable weights.

Test set (1,000 articles), mean over seeds 42, 43, 44 (seed-to-seed standard deviation of BERTScore is below 0.001 for every row):

| System | BERTScore F1 | BLEU | chrF | Content-word repeats |
|---|---:|---:|---:|---:|
| BiLSTM, GloVe 100-d | 0.846 | 0.47 | 17.47 | 49% |
| BiLSTM, FastText | 0.873 | 3.08 | 22.24 | 41% |
| + decoding fix (no word repeated straight after itself) | 0.874 | 3.16 | 22.44 | 31% |
| + pointer-generator | 0.8959 | 9.67 | 37.05 | 26% |
| + pointer-generator + coverage | 0.8960 | 9.69 | 37.62 | 14% |

Per-seed numbers: [`BiLSTM_pointer/results/final_test/small_test_runs.csv`](BiLSTM_pointer/results/final_test/small_test_runs.csv).
Example headlines where the pointer copied a name the original model got wrong:
[`BiLSTM_pointer/results/phase3/examples.md`](BiLSTM_pointer/results/phase3/examples.md).

## Use the trained model

```bash
pip install -r requirements.txt
python scripts/download_assets.py      # 86k model: checkpoint and FastText matrices from the Hugging Face Hub
python generate.py "Your 60-word news story here ..."

python scripts/download_assets.py --model 8k   # the 8k model from the table above
python generate.py --model 8k "Your 60-word news story here ..."
```

## Trained on 86k articles

The same recipe on an 80/10/10 split of all 107,891 clean articles (`python data/make_split_86k.py` from the
repository root, then `python scripts/make_cased_data.py` here): 16.2M trainable weights, and on its
10,790 held-out test articles 0.908 BERTScore, 15.8 BLEU, 42.7 chrF, 54% rare-word recall and 10%
content-word repeats ([`BiLSTM_pointer/results/final_test/big_test_runs.csv`](BiLSTM_pointer/results/final_test/big_test_runs.csv)).
Train it with `FT_DATASET=big` handled for you: `python train_final.py --data 86k --seeds 42`.
The shared split's 1,000 test articles are inside this training set, so never score the 86k model on `data/test.csv`.
`python scripts/score_8k_on_86k_test.py` decodes the 8k model on the 86k test set for a paired comparison.

## Reproduce

1. **Data.** From the repository root, `python data/make_split.py`, then here
   `python scripts/make_cased_data.py` (cased, Moses-tokenized copy in `data/`). `vocab/` is already built
   (`python scripts/build_vocab.py` rebuilds it).
2. **Embeddings.** Either `python scripts/download_assets.py`, or build them from the 7 GB FastText
   binary: `bash scripts/download_fasttext.sh`, then `python scripts/build_fasttext_matrices.py`
   (needs about 10 GB RAM and `fasttext-wheel`).
3. **Train.** `python train_final.py` trains the pointer-generator and the coverage fine-tune for seeds
   42 to 44 (`--seeds 42` for one seed, `--device cuda|mps|cpu`).
4. **Test.**
   ```bash
   python BiLSTM_pointer/decode.py --run BiLSTM_pointer/runs/cov_s42 --ckpt best_bertscore.pt \
       --split test --final --beam 10 --length-penalty 0.6 --block-repeat --block-adjacent --device auto
   python shared/evaluate.py BiLSTM_pointer/runs/cov_s42/test_preds_beam10_lp0.6_norep_noadj.csv
   ```

`python BiLSTM_pointer/model.py` runs the model's unit checks (shapes, masking, parameter counts).

## How the model was chosen

The tuning study in `BiLSTM/` ran on validation only, one phase at a time; test was decoded once at the end.

| Phase | What | Scripts |
|---|---|---|
| A | decoder checks: greedy, beam, sampling limits reproduce each other | `check_decoders.py` |
| B | non-neural baselines (first 10 words, one constant headline, TF-IDF nearest neighbour), extra metrics | `baselines.py`, `extra_metrics.py` |
| C | one setting changed at a time from the baseline | `sweep.py`, `compare_c.py`, `BiLSTM/sweeps/specs/C_*.json` |
| D | combinations of the settings that helped | `specs/D_*.json` |
| E | full grid around the best values; top 5 re-run with seeds 43 and 44 | `scripts/make_grid_spec.py`, `specs/E*.json` |
| F | decoding study: beam size, length penalty, blocking, top-k / top-p sampling | `decode_study.py` |
| G | learning curve (1k to 8k training rows) and diagnostics on the winner | `phase_g_curve.py`, `phase_g_analysis.py` |
| H | the single test evaluation, paired bootstraps | `phase_h_test.py`, `h_analysis.py` |

The pointer work in `BiLSTM_pointer/` followed the same pattern: decoding fix (`phase0_decode_fix.py`),
unit checks for the pointer and coverage (`pointer_checks.py`, `coverage_checks.py`), validation table
(`phase2_val.py`), one test pass (`phase3_test.py`, `final_test.py`).

## Controlled comparison

[`comparison/`](comparison/README.md) trains RNN-512, GRU-512, LSTM-512 and BiLSTM 256 x 2 encoders, with
and without the pointer, on the final recipe, and decodes every model with one shared beam search
([`comparison/common/d2.py`](comparison/common/d2.py)). It also re-runs Ihina Mahajan's RNN and Tikul
Bhatt's GRU from their own code under that decoder. Test, seed 42:

| Encoder | BERTScore F1 | chrF | + pointer: BERTScore F1 | + pointer: chrF |
|---|---:|---:|---:|---:|
| RNN 512 | 0.846 | 12.9 | 0.874 | 29.1 |
| GRU 512 | 0.870 | 20.4 | 0.890 | 34.3 |
| LSTM 512 | 0.873 | 21.4 | 0.895 | 36.7 |
| BiLSTM 256 x 2 | 0.873 | 22.5 | 0.896 | 37.6 |

All tables: [`comparison/results/tables/`](comparison/results/tables/). The GRU port uses TensorFlow;
install it in a separate environment from [`comparison/requirements-gru.txt`](comparison/requirements-gru.txt).

## Layout

| Path | Contents |
|---|---|
| `shared/` | data loading and vocab (`shared_preprocessing.py`), FastText tokenization (`prepare_data.py`), scoring (`evaluate.py`), embedding loading |
| `scripts/` | cased data, vocab and FastText matrix builders, grid-spec writer |
| `BiLSTM/` | model, training, decoding and the tuning study |
| `BiLSTM_pointer/` | the same model with pointer-generator and coverage, test passes, results |
| `comparison/` | controlled encoder comparison and the teammates' models |
| `embeddings/` | FastText coverage reports; the `.npy` matrices come from the Hub |
| `vocab_big/` | vocabulary of the 86k split |
| `generate.py`, `train_final.py` | headline for any article; train the final model (`--data 86k` for the full split) |
