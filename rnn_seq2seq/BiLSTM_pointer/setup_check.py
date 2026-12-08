"""
Phase 0 setup check. Run from the repo root:

    python BiLSTM/setup_check.py

Loads data + vocabs through shared_preprocessing, builds one training batch,
prints its shapes, and decodes one example back to words to confirm it
matches the original CSV text.
"""

import sys
from pathlib import Path

# shared_preprocessing lives in rnn_seq2seq/shared/ and uses relative paths (data/, vocab/).
REPO_ROOT = Path(__file__).resolve().parents[1]   # rnn_seq2seq/
sys.path.insert(0, str(REPO_ROOT / "shared"))

import pandas as pd
import torch
from torch.utils.data import DataLoader

import shared_preprocessing as sp


def ids_to_words(ids, idx2word):
    return [idx2word[i] for i in ids]


def main():
    print("FastText matrices present:", (REPO_ROOT / "embeddings/team_src_ft300.npy").exists())

    train_df, val_df, test_df = sp.load_datasets()
    src_vocab = sp.load_vocab("src_vocab.json")
    tgt_vocab = sp.load_vocab("tgt_vocab.json")
    print("\nSource vocab size:", len(src_vocab))
    print("Target vocab size:", len(tgt_vocab))
    for tok in sp.SPECIAL_TOKENS:
        print(f"  {tok}: src={src_vocab[tok]} tgt={tgt_vocab[tok]}")

    src_idx2word = {i: w for w, i in src_vocab.items()}
    tgt_idx2word = {i: w for w, i in tgt_vocab.items()}

    # Not shuffled, so batch row 0 is train_df row 0 and we can compare to the CSV.
    loader = DataLoader(
        sp.HeadlineDataset(train_df, src_vocab, tgt_vocab),
        batch_size=64,
        shuffle=False,
        collate_fn=sp.collate_fn,
    )
    src, src_lengths, tgt = next(iter(loader))

    print("\n===== ONE TRAIN BATCH =====")
    print("src_padded :", tuple(src.shape), src.dtype, "(batch, max_src_len)")
    print("src_lengths:", tuple(src_lengths.shape), src_lengths.dtype,
          f"min={src_lengths.min().item()} max={src_lengths.max().item()}")
    print("tgt_padded :", tuple(tgt.shape), tgt.dtype, "(batch, max_tgt_len)")
    print("Padding fraction  src: {:.1%}  tgt: {:.1%}".format(
        (src == 0).float().mean().item(), (tgt == 0).float().mean().item()))

    # Decode example 0, dropping padding using its true length.
    i = 0
    src_ids = src[i, : src_lengths[i]].tolist()
    tgt_len = (tgt[i] != 0).sum().item()
    tgt_ids = tgt[i, :tgt_len].tolist()
    src_words = ids_to_words(src_ids, src_idx2word)
    tgt_words = ids_to_words(tgt_ids, tgt_idx2word)

    print("\n===== DECODED EXAMPLE (train row 0, id =", train_df.iloc[i]["id"], ") =====")
    print("SOURCE ids  :", src_ids[:15], "...")
    print("SOURCE words:", " ".join(src_words))
    print("\nTARGET ids  :", tgt_ids)
    print("TARGET words:", " ".join(tgt_words))
    print("TARGET (detokenized for display):",
          sp.detokenize(" ".join(tgt_words[1:-1])))

    # Compare with the raw CSV text, read independently of load_datasets().
    raw = pd.read_csv(sp.DATA_DIR / "train.csv").iloc[i]
    exp_src = sp.glove_tokenize(raw["content_clean"]).split() + [sp.EOS_TOKEN]
    exp_tgt = [sp.SOS_TOKEN] + sp.glove_tokenize(raw["headline_clean"]).split() + [sp.EOS_TOKEN]
    print("\nRaw CSV headline:", raw["headline_clean"])

    checks = {
        "batch dim is 64": src.shape[0] == tgt.shape[0] == src_lengths.shape[0] == 64,
        "max src_length == padded src width": src_lengths.max().item() == src.shape[1],
        "every source ends with <EOS> at its length":
            all(src[b, src_lengths[b] - 1].item() == src_vocab[sp.EOS_TOKEN]
                for b in range(len(src_lengths))),
        "every target starts with <SOS>": bool((tgt[:, 0] == tgt_vocab[sp.SOS_TOKEN]).all()),
        "decoded source == CSV text": src_words == exp_src,
        "decoded target == CSV text": tgt_words == exp_tgt,
        "no <UNK> in example (train words are all in vocab)":
            sp.UNK_TOKEN not in src_words and sp.UNK_TOKEN not in tgt_words,
    }
    print("\n===== PASS CHECKS =====")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("\nPHASE 0:", "PASS" if all(checks.values()) else "FAIL")


if __name__ == "__main__":
    main()
