"""
build_vocab.py: vocabularies from the CASED train splits, with the team's build_vocab().

    data/     -> vocab/      (min_freq 1, as for the GloVe team vocab)
    data_big/ -> vocab_big/  (min_freq 1: no <UNK> in train; the GloVe 86k vocab used 3)

Run from rnn_seq2seq/:
    python scripts/build_vocab.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
import shared_preprocessing as sp  # noqa: E402

SETS = [("data", "vocab", 1), ("data_big", "vocab_big", 1)]   # every train word gets a FastText vector


def main():
    for data_dir, vocab_dir, min_freq in SETS:
        sp.DATA_DIR = ROOT / data_dir
        train_df, _, _ = sp.load_datasets()
        out = ROOT / vocab_dir
        out.mkdir(exist_ok=True)
        for col, name in (("content_clean", "src_vocab.json"), ("headline_clean", "tgt_vocab.json")):
            vocab = sp.build_vocab(train_df[col], min_freq=min_freq)
            (out / name).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{vocab_dir}/{name}: {len(vocab):,} entries (min_freq {min_freq}, incl. 4 specials)")


if __name__ == "__main__":
    main()
