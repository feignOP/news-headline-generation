# News headline generation: RNNs from scratch vs. a fine-tuned Flan-T5

Given a 60-word news summary from [Inshorts](https://huggingface.co/datasets/nis12ram/Inshorts-ds), write its headline.
This repository compares two ways of doing that on the same 1,000 test articles:

- **Sequence-to-sequence RNNs trained from scratch** (`rnn_seq2seq/`): a BiLSTM encoder with an LSTM
  decoder, Bahdanau attention and frozen FastText embeddings, extended with a pointer-generator and
  coverage. A controlled study then swaps the encoder (RNN, GRU, LSTM, BiLSTM) with everything else held fixed.
- **Flan-T5** (`flan_t5/`): prompting, a head-only adapter, LoRA and full fine-tuning across three
  model sizes, 64 configurations screened on validation.

[![BiLSTM 86k model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-BiLSTM%20pointer--generator%20(86k)-yellow)](https://huggingface.co/feignOP/news-headline-bilstm-pointer)
[![BiLSTM 8k model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-BiLSTM%20pointer--generator%20(8k)-yellow)](https://huggingface.co/feignOP/news-headline-bilstm-pointer-8k)
[![Flan-T5 model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Flan--T5--large%20LoRA-yellow)](https://huggingface.co/feignOP/flan-t5-large-news-headlines-lora)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

![Test chrF against trainable parameters](docs/figures/results_overview.png)

## Results

Test set, 1,000 articles. Every row is scored by the same script
([`rnn_seq2seq/shared/evaluate.py`](rnn_seq2seq/shared/evaluate.py)) against the cased headline:
sacreBLEU BLEU and chrF, and BERTScore F1 (roberta-large). BiLSTM rows are means over 3 seeds; the
others are seed 42.

| Model | Trainable params | BERTScore F1 | BLEU | chrF |
|---|---:|---:|---:|---:|
| BiLSTM, GloVe 100-d | 13.1M | 0.846 | 0.5 | 17.5 |
| BiLSTM, FastText 300-d (frozen) | 7.6M | 0.874 | 3.2 | 22.4 |
| &nbsp;&nbsp;+ pointer-generator | 7.6M | 0.8959 | 9.7 | 37.1 |
| &nbsp;&nbsp;+ pointer-generator + coverage | 7.6M | 0.8960 | 9.7 | 37.6 |
| RNN + pointer (Ihina Mahajan's recipe) | 9.4M | 0.899 | 11.8 | 37.2 |
| GRU + pointer (Tikul Bhatt's model) | 5.2M | 0.893 | 10.2 | 36.3 |
| Flan-T5-base, head only | 0.39M | 0.917 | 16.1 | 46.7 |
| Flan-T5-base, LoRA r 16 | 6.8M | 0.9275 | 22.4 | 51.0 |
| Flan-T5-base, full fine-tuning | 247.6M | 0.9282 | 22.2 | 51.6 |
| **Flan-T5-large, LoRA r 16** | 18.3M | **0.931** | **23.6** | **53.1** |

### One test article, every model

> A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. Viewers
> reportedly realised this after the climax scene and asked the theatre to play the movie again from the
> beginning. [...]

| Model | Headline |
|---|---|
| *Reference* | *Bengaluru theatre plays second half of Baahubali 2 first* |
| BiLSTM, GloVe | 'unity of thrones' trending on twitter today |
| BiLSTM, FastText | 'Game of Thrones' opens 1st time |
| + pointer | 'theatre: The Baahubali The played' released |
| + pointer + coverage | Bengaluru theatre played second Baahubali The Conclusion |
| Flan-T5-base, full fine-tuning | Bengaluru theatre plays 'Baahubali: The Conclusion' 2nd time |
| Flan-T5-large, LoRA | 'Baahubali: The Conclusion' played first in Bengaluru |

Without a way to copy, the RNN can only write words it saw often in training headlines, so it makes up
a plausible film. The pointer lets it lift *Bengaluru* and *Baahubali* straight from the article, and
coverage stops it from attending to the same words twice. Flan-T5 brings enough language knowledge to
write a fluent headline that gets the facts right.

### Training on 10x more data

The shared split uses 10,000 of the 107,891 clean articles. The same BiLSTM pointer-generator with
coverage, trained on an 80/10/10 split of all of them (86,312 training articles,
[`data/make_split_86k.py`](data/make_split_86k.py)), scores this on its 10,790 held-out test articles:

| Training articles | Test articles | Trainable params | BERTScore F1 | BLEU | chrF |
|---:|---:|---:|---:|---:|---:|
| 8,000 | 1,000 (shared split) | 7.6M | 0.896 | 9.7 | 37.6 |
| 86,312 | 10,790 (86k split) | 16.2M | 0.908 | 15.8 | 42.7 |

The two test sets are random draws from the same pool, so the rows are comparable in kind but not paired.
The 1,000 shared test articles are inside the 86k training split, which is why this model is not in the
table above. Ten times the data adds about 5 chrF and 6 BLEU points, and the RNN still stays well behind
Flan-T5-large with LoRA trained on 8,000 articles (53.1 chrF).

## What we found

- **Pretraining is worth more than anything we did to the RNN.** Flan-T5-large with LoRA trains 18M
  weights and beats the best RNN by about 16 chrF points and 12 BLEU points.
- **The pointer-generator is the biggest single gain for an RNN.** It lifts chrF by about 15 points and
  triples BLEU, and the share of rare or out-of-vocabulary reference words that appear in the output goes
  from about 1% to about 50%. The gain holds for every encoder type in the controlled study.
- **More data helps the RNN, but pretraining helps more.** Training on 86k articles instead of 8k lifts
  chrF from 37.6 to 42.7, still 10 points short of Flan-T5 trained on 8k.
- **Coverage fixes repetition, not accuracy.** Content words repeated within a headline drop from 26% to
  14%; the scores barely move.
- **FastText beats GloVe for this data.** Cased text, Moses tokenization and subword vectors give every
  vocabulary word a real vector, including Indian names that GloVe has never seen: +5 chrF.
- **With the recipe held fixed, LSTM ≥ GRU > RNN.** The BiLSTM's edge over a unidirectional LSTM is
  small (0.896 vs. 0.895 BERTScore with pointer). A well-tuned simple RNN with a pointer (Ihina's
  recipe) still matches them, so the training recipe matters as much as the cell type.
- **LoRA matches full fine-tuning** on Flan-T5-base (0.9275 vs. 0.9282 BERTScore) with 36x fewer trainable weights,
  and LoRA on the large model beats full fine-tuning on base.

![Architectures of the three RNN models](docs/figures/architectures.png)

The details, the tuning study and the controlled comparison are in
[`rnn_seq2seq/`](rnn_seq2seq/README.md) and [`flan_t5/`](flan_t5/README.md).

## Quick start

```bash
git clone https://github.com/feignOP/news-headline-generation.git
cd news-headline-generation

# Flan-T5-large + LoRA (downloads the base model and the adapter from the Hugging Face Hub)
cd flan_t5 && pip install -r requirements.txt
python generate.py "A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. ..."

# BiLSTM pointer-generator with coverage, trained on 86k articles (add --model 8k for the 8k one)
cd ../rnn_seq2seq && pip install -r requirements.txt
python scripts/download_assets.py     # checkpoint + FastText matrices from the Hub (about 470 MB)
python generate.py "A theatre in Bengaluru on Friday played the second half of 'Baahubali: The Conclusion' first. ..."
```

## Repository layout

| Path | Contents |
|---|---|
| `data/` | `make_split.py` (the shared 8,000 / 1,000 / 1,000 split), `make_split_86k.py` (all 107,891 articles), `split_ids.csv` |
| `rnn_seq2seq/` | BiLSTM study, pointer-generator and coverage, controlled encoder comparison |
| `rnn_seq2seq/BiLSTM/` | the BiLSTM encoder-decoder and its tuning study (grid search, decoding study) |
| `rnn_seq2seq/BiLSTM_pointer/` | the same model with pointer-generator and coverage; the final model |
| `rnn_seq2seq/comparison/` | RNN / GRU / LSTM / BiLSTM, with and without pointer, one recipe and one decoder |
| `flan_t5/` | prompting, head-only, LoRA and full fine-tuning of Flan-T5 small/base/large |
| `docs/figures/` | figures used in this README |

## Reproducing

The article text is not stored in this repository. Rebuild the split, then the cased copy used by the RNNs:

```bash
pip install pandas pyarrow scikit-learn huggingface_hub
python data/make_split.py                 # writes data/{train,val,test}.csv (seed 42)
python -c "import pandas as pd; a=pd.concat(pd.read_csv(f'data/{s}.csv').assign(split=s) for s in ['train','val','test'])[['id','split']]; print('same split:', a.reset_index(drop=True).equals(pd.read_csv('data/split_ids.csv')))"
cd rnn_seq2seq && python scripts/make_cased_data.py
```

Then follow [`rnn_seq2seq/README.md`](rnn_seq2seq/README.md) and [`flan_t5/README.md`](flan_t5/README.md).
Everything runs as plain Python on one GPU (Apple MPS works for the RNNs). Each training step is its own
command, so it can also be submitted as a batch job on a cluster.

The experiments were run on the high-performance computing resources of the Research Computing Data
Core at the University of Houston.

## Credits

Team project by **Anand Mathew**, **Ihina Mahajan** and **Tikul Bhatt**.

- **Ihina Mahajan** designed the RNN encoder-decoder with scaled dot-product attention and its pointer variant
  ([`rnn_seq2seq/comparison/rnn_v2`](rnn_seq2seq/comparison/rnn_v2)) and wrote the team's shared
  preprocessing ([`rnn_seq2seq/shared/shared_preprocessing.py`](rnn_seq2seq/shared/shared_preprocessing.py)).
- **Tikul Bhatt** designed the GRU encoder-decoder with Bahdanau attention and a pointer
  ([`rnn_seq2seq/comparison/gru`](rnn_seq2seq/comparison/gru)).
- **Anand Mathew** built the BiLSTM study, the pointer-generator and coverage, the controlled
  comparison (including the re-runs of both teammates' models under one decoder) and the Flan-T5 study.

## How this was built

The code for my parts of the project was written with an AI coding assistant (Claude Code), working from
my instructions. The research is my own: choosing the models, embeddings and metrics, designing the
experiments (the tuning phases, multi-seed runs, checkpoint rule, the controlled encoder comparison and
the Flan-T5 screening), and analysing and interpreting every result reported here.

## License

[MIT](LICENSE). The Inshorts articles belong to their publishers and are not redistributed here.
