"""
smoke_fasttext.py: test build_fasttext_matrices.py with the real fasttext library in under a minute.

Trains a tiny FastText model (300d, 4-grams like the crawl model, 1 epoch) on the team train articles
and headlines, then builds the team matrices with it into embeddings/smoke/ (the real embeddings/
files are not touched). Only the team set: a 1-character token the tiny model never saw has no
4-gram and would get a zero vector (the real 2M-word model has none in any vocab).

Run from rnn_seq2seq/:
    python scripts/smoke_fasttext.py
"""

import subprocess
import sys
from pathlib import Path

import fasttext
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "embeddings/smoke"
SMOKE.mkdir(parents=True, exist_ok=True)

text = SMOKE / "train_articles.txt"
train = pd.read_csv(ROOT / "data/train.csv", keep_default_na=False)
text.write_text("\n".join(list(train.content_clean) + list(train.headline_clean)) + "\n", encoding="utf-8")
model = fasttext.train_unsupervised(str(text), model="cbow", dim=300, minn=4, maxn=4, epoch=1,
                                    minCount=1, bucket=200_000, thread=4, verbose=0)
model.save_model(str(SMOKE / "tiny.bin"))
print(f"tiny model: {len(model.get_words()):,} words, '</s>' present: {'</s>' in model.get_words()}")
subprocess.run([sys.executable, str(ROOT / "scripts/build_fasttext_matrices.py"),
                "--bin", str(SMOKE / "tiny.bin"), "--out", str(SMOKE), "--sets", "team"], check=True, cwd=ROOT)
print("SMOKE OK")
