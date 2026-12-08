# Flan-T5 for news headline generation: prompting vs. head-only vs. LoRA vs. full fine-tuning

How much of a pretrained model do you need to train to write good headlines? This study takes Flan-T5
(small, base, large) and compares four ways of adapting it to Inshorts news headlines, from training nothing
to training every weight:

| | Method | What is trained |
|---|---|---|
| E0 | Prompting (zero- and few-shot) | nothing |
| E1 | Head-only | a small residual MLP in front of the frozen output layer |
| E2 | LoRA | low-rank adapters inside the attention and feed-forward layers |
| E3 | Full fine-tuning | all weights |

The study screened 64 configurations on validation data, picked one finalist per trained method, and then
scored the test set exactly once. Training ran on single NVIDIA L40S GPUs in bf16, about 4 GPU-hours in total.

## Results

Test set, 1,000 articles, beam search (4 beams), seed 42:

| Finalist | Trainable params | BERTScore F1 | BLEU | chrF |
|---|---:|---:|---:|---:|
| **LoRA, Flan-T5-large** (r 16, all linear layers) | 18.3M | **0.9237** | **25.88** | **54.34** |
| Full fine-tuning, Flan-T5-base | 247.6M | 0.9207 | 24.12 | 52.71 |
| LoRA, Flan-T5-base (r 16, all linear layers) | 6.8M | 0.9202 | 24.54 | 52.14 |
| Head-only, Flan-T5-base (1 layer, width 256, ReLU) | 0.39M | 0.9079 | 17.65 | 47.96 |

![Test BERTScore against trainable parameters](results/figures/test_vs_params.png)

Main findings:

- **LoRA matches full fine-tuning with 36x fewer trainable weights.** On the same backbone (base), LoRA scores
  0.9202 against 0.9207 for full fine-tuning, while training 6.8M weights instead of 247.6M.
- **The best model is a bigger model with LoRA, not a fully fine-tuned smaller one.** LoRA on large trains 13x
  fewer weights than full fine-tuning on base and scores higher on every metric.
- **Training only the output side helps, but not much.** The head-only model has a frozen encoder and decoder,
  so it cannot change what the decoder attends to. On validation it moved BERTScore from 0.8994 (zero-shot
  base) to 0.9041, against 0.9164 for full fine-tuning. In the test examples, its headlines often copy the article's opening.
- **Few-shot examples do not help Flan-T5 here.** Across all three sizes, adding 1, 3 or 5 examples (random
  or TF-IDF nearest neighbours) never raises validation BERTScore by more than 0.001, and can lower it by up to
  0.004. Model size matters far more.
- **Every Flan-T5 finalist beats the RNN models trained from scratch.** The best of those, a BiLSTM
  pointer-generator with coverage ([`../rnn_seq2seq`](../rnn_seq2seq)), reaches 0.8960 test BERTScore on the
  cased reference; the weakest Flan-T5 finalist (head-only) reaches 0.9165 on the same reference
  ([`results/test_shared_scorer.csv`](results/test_shared_scorer.csv)).
- **Beam search (4 beams, no repeated trigrams) beat greedy decoding for every finalist** on validation, by
  +0.0009 to +0.0031 BERTScore.

### Screening (validation)

All 64 screening runs are in [`results/screening_table.csv`](results/screening_table.csv), sorted within each method.
The best of each (greedy decoding on the 1,000 validation articles):

| Method | Best configuration | Params | BERTScore F1 |
|---|---|---:|---:|
| Prompting | large, 3-shot TF-IDF examples | 0 | 0.9025 |
| Head-only | base, 1 layer, width 256, ReLU | 0.39M | 0.9041 |
| LoRA | large, r 16, all linear layers | 18.3M | 0.9224 |
| Full fine-tuning | base, lr 1e-4 | 247.6M | 0.9164 |

![Head-only grid](results/figures/head_grid.png)

The head grid shows that activation choice matters more than size. ReLU heads reach a validation loss of
1.47 to 1.48 at every depth and width. GELU and SiLU heads are close at width 256, but at widths 1024 and 2048
their loss is lowest after the first epoch and climbs from there (1.57 to 1.68).

![Prompting against number of examples](results/figures/prompting_k.png)

### Example headlines

Six test articles drawn at random (`test.sample(6, random_state=42)`) are in
[`results/test_examples.md`](results/test_examples.md). One of them:

> A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. Viewers
> reportedly realised this after the climax scene and asked the theatre to play the movie again from the
> beginning. [...]

| | Headline |
|---|---|
| Reference | Bengaluru theatre plays second half of Baahubali 2 first |
| LoRA large | 'Baahubali: The Conclusion' played first in Bengaluru |
| Full FT base | Bengaluru theatre plays 'Baahubali: The Conclusion' 2nd time |
| LoRA base | Bengaluru theatre plays 'Baahubali: The Conclusion' 2nd time |
| Head-only | 'Baahubali: The Conclusion' was first played at a theatre in Bengaluru |

## Setup

**Data.** 10,000 Inshorts articles (60-word news summaries) with their human-written headlines: 8,000
train, 1,000 validation and 1,000 test. This is the same split and the same ids as the rest of this repository. The
rupee sign is mapped to "Rs " because `₹` is an unknown token in the T5 vocabulary (it appears in about 5% of
headlines). Inputs are `Write a headline for this news article: {article}`, truncated to 512 tokens (none are
longer; see [`results/token_lengths.csv`](results/token_lengths.csv)). Targets are cut at 32 tokens, which
affects 2 of the 9,000 training and validation headlines.

**Metrics.** BERTScore F1 (roberta-large, layer 17, no idf, no rescaling) is the main metric, with sacreBLEU
BLEU and chrF alongside it. Every run is scored twice:

- *raw*: prediction against the original headline, both lowercased (13a tokenizer). This is the main table.
- *clean*: both passed through the repository's shared cleaning and GloVe tokenization, the same pipeline as
  the LSTM models. It is used only to compare with them.

**Training.**

- **Full fine-tuning and LoRA:** a plain PyTorch loop with AdamW (weight decay 0.01, none on biases and layer
  norms), linear decay after 5% warmup, effective batch 32, gradient clipping at 1.0 and bf16 autocast. After
  every epoch the model greedy-decodes the validation set. The epoch with the best BERTScore is kept, and
  training stops after 2 epochs without improvement.
- **LoRA settings:** alpha = 2r, dropout 0.05. "All linear layers" means q, k, v, o, wi_0, wi_1 and wo.
- **Head-only:** the frozen model runs once with teacher forcing and caches the decoder's final hidden state
  at every target position (fp32). A check confirms the cached states reproduce the model's logits to within
  1e-2. The head h' = h + MLP(h) then trains on that cache in seconds. Its last layer starts at zero, so
  training begins from exactly the zero-shot model.

**Protocol.**

1. **Screening (seed 42):**
   - 24 prompting settings: 3 sizes × {zero-shot with 2 instructions, 1/3/5 examples × random/TF-IDF}.
   - 28 head-only runs: 3 depths × 3 widths × 3 activations, plus training the output layer alone. The top 5
     by validation loss were then decoded, and the top 3 retrained with the output layer unfrozen.
   - 5 LoRA runs and 4 full fine-tuning runs.

   Up to 5 epochs for LoRA and full fine-tuning, 10 for the heads.
2. **Finalists:** the best trained configuration per method, plus LoRA on base. Base LoRA was added so that
   LoRA and full fine-tuning can be compared on the same backbone. Each was retrained with an epoch cap of 10
   (all stopped early, at 6 or 7 epochs). Then greedy and beam-4 decoding were compared on validation.
3. **Test:** one decode per finalist with its better decoding. The data loader refuses the test split unless a
   script asks for it explicitly. Only the test pass does, plus the example script after it.

## Limitations

- **One seed per finalist, so there are no error bars.** The gap between full fine-tuning and LoRA on base
  (0.0005 BERTScore) is too small to call a winner. The ordering of large LoRA over both base models (+0.003)
  is more likely to hold, but it has not been checked on other seeds.
- **Validation is used twice.** The validation split has 1,000 articles, so the same set picks the checkpoint
  and the decoding strategy. That makes validation scores slightly optimistic. Test scores are unaffected.
- **Prompting has no test score.** Prompting was screened on validation only, and no prompting finalist went
  to test.
- **The FastText comparison is approximate.** The FastText BiLSTM's references use Moses tokenization rather
  than the GloVe pipeline, so that point in the figure is only roughly comparable.

## Try it

```bash
pip install -r requirements.txt
python generate.py "A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. ..."
```

This loads Flan-T5-large and the LoRA adapter from the Hugging Face Hub and decodes with the test settings.

## Reproducing

```bash
pip install -r requirements.txt   # Python 3.10, PyTorch 2.2
```

Quick checks (CPU or Apple MPS, no GPU needed):

```bash
python shared/params.py         # trainable-parameter counts for every method, PASS/FAIL against expected values
python shared/length_stats.py   # token-length table
python prompting/run_prompting.py --model small --n 20 --runs-dir runs/smoke --results runs/smoke/val.csv
```

The full study (one GPU, about 4 GPU-hours):

```bash
python run_all.py                # screening -> head grid -> finalists -> decoding choice -> test pass
python run_all.py --dry-run      # list the 51 commands without running them
python run_all.py --from finals  # start at the finalists (configs/finalists.json)
```

`run_all.py` runs each step as its own Python command, so the steps can also be submitted as
separate jobs on a batch scheduler.

## Layout

| Path | Contents |
|---|---|
| `shared/` | data loading and fixed settings (`data.py`), device, precision and generation (`modeling.py`), prompts and example selection (`prompts.py`), scoring (`evaluate_t5.py`), parameter checks (`params.py`) |
| `prompting/run_prompting.py` | E0: zero- and few-shot decoding |
| `head/` | E1: hidden-state cache, residual MLP head, training and ranking |
| `train/train_seq2seq.py` | E2 and E3: LoRA and full fine-tuning |
| `final/` | decoding choice and test pass (`run_finals.py`), result tables, figures, examples |
| `configs/` | screening jobs, head grid, finalists |
| `generate.py` | headline for any article with the LoRA-large model |
| `run_all.py` | the whole study in order |
| `results/` | every score (`val_screen.csv`, `val_final*.csv`, `test.csv`), screening table, test predictions, training curves, figures |

Model weights and per-run folders (`runs/`) are not included.
