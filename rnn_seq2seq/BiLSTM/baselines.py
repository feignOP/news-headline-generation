"""
Tuning Phase B1: simple, non-neural baselines, scored on val. Run from the repo root:

    python BiLSTM/baselines.py

They say what a score means: anything a model gets should be read against what these get.
  lead10    the first 10 words of the article (median headline length is 10)
  constant  one training headline for every article, chosen on TRAIN only: of 1,000 random
            training headlines, the one with the highest chrF against 1,000 other training headlines
  tfidf_nn  the headline of the most similar TRAINING article (cosine similarity of TF-IDF vectors)

Writes BiLSTM/sweeps/B/baselines/val_preds_<name>.csv (+ .scores.json from evaluate.py)
and BiLSTM/sweeps/B/baselines_val.csv. Val split only.
"""

import os
import time

import numpy as np
import pandas as pd
import sacrebleu
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from model import REPO_ROOT, sp
from decode import write_preds
from metrics import official_scores, rouge, output_stats, rescale_bertscore

OUT = REPO_ROOT / "BiLSTM/sweeps/B"
LEAD_N = 10
SEED = 42


def lead(df, n=LEAD_N):
    return [" ".join(text.split()[:n]) for text in df["content_clean"]]


def pick_constant_headline(train_df, n_cand=1000, n_ref=1000, seed=SEED):
    """The training headline that, repeated for every article, scores best (chrF) on other
    training headlines. Uses train only, so nothing about val leaks into the choice."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train_df))
    heads = train_df["headline_clean"].tolist()
    cands = [heads[i] for i in idx[:n_cand]]
    refs = [heads[i] for i in idx[n_cand:n_cand + n_ref]]
    scores = [sacrebleu.corpus_chrf([c] * len(refs), [refs]).score for c in cands]
    best = int(np.argmax(scores))
    return cands[best], scores[best]


def tfidf_nearest(train_df, df):
    """Headline of the most similar training article. TF-IDF fitted on training articles only."""
    vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)   # text is already tokenized
    X_train = vec.fit_transform(train_df["content_clean"])
    X = vec.transform(df["content_clean"])
    sims = linear_kernel(X, X_train)                                  # rows are L2-normalized: cosine
    nearest = sims.argmax(axis=1)
    heads = train_df["headline_clean"].tolist()
    return [heads[j] for j in nearest], sims.max(axis=1)


def main():
    os.chdir(REPO_ROOT)
    train_df, val_df, _ = sp.load_datasets()           # test is not used
    (OUT / "baselines").mkdir(parents=True, exist_ok=True)
    ids = list(val_df["id"])

    t0 = time.time()
    constant, train_chrf = pick_constant_headline(train_df)
    print(f"constant headline (chosen on train, train chrF {train_chrf:.2f}): {constant!r} "
          f"({time.time() - t0:.0f}s)")
    nn_preds, nn_sims = tfidf_nearest(train_df, val_df)
    print(f"TF-IDF nearest neighbour: mean cosine similarity {nn_sims.mean():.3f}")

    systems = {
        "lead10": lead(val_df),
        "constant": [constant] * len(val_df),
        "tfidf_nn": nn_preds,
    }
    rows = []
    for name, preds in systems.items():
        path = OUT / "baselines" / f"val_preds_{name}.csv"
        write_preds(val_df, preds, path)
        sc = official_scores(path, "val")
        rows.append({"system": name, "BLEU": sc["BLEU"], "chrF": sc["chrF"],
                     "BERTScore_F1": sc["BERTScore_F1"],
                     "BERTScore_F1_rescaled": rescale_bertscore(sc["BERTScore_F1"]),
                     **rouge(ids, preds, "val"), **output_stats(preds, 25)})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "baselines_val.csv", index=False)
    print(f"\nsaved {OUT / 'baselines_val.csv'}")
    print(table.drop(columns=["n_hit_max_len", "n_unk_left"]).to_string(index=False))


if __name__ == "__main__":
    main()
