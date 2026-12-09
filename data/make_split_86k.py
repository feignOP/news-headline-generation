"""
make_split_86k.py — the full-data split for the "10x more training data" experiment.

Same cleaning as data/make_split.py (its functions are imported, not copied),
applied to ALL clean Inshorts articles instead of a 10k sample, then a fresh random 80/10/10 split:

  1. drop empty rows and rows with special tokens
  2. normalize_raw + clean_for_model
  3. drop exact duplicates (content, then headline)
  4. length filter 20-120 / 3-25 tokens
  5. shuffle (seed 42), drop near-duplicates (TF-IDF 1-2 gram cosine >= 0.8 to an EARLIER row,
     on content OR headline; same rule as prepare_data.near_duplicate_mask, computed in chunks
     because the full 108k x 108k similarity matrix does not fit in memory)
  6. split 80/10/10

The 10,000 articles of data/make_split.py are the first 10,000 of the same seed-42 shuffle, so all of
them land in this split's train set: never score the 86k model on data/test.csv.

Writes data_86k/{train,val,test}.csv (same columns as data/*.csv) + prep_log.json.
Run from the repo root:  python data/make_split_86k.py [--time-one-chunk]   (about 30 minutes)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_split import (HF_PATH, SEED, normalize_raw, clean_for_model, has_special_token,   # noqa: E402
                          CONTENT_MIN, CONTENT_MAX, HEADLINE_MIN, HEADLINE_MAX,
                          NEAR_DUP_THRESHOLD)

OUT = REPO_ROOT / "data_86k"
CHUNK = 500


def near_duplicate_mask_chunked(texts, threshold=NEAR_DUP_THRESHOLD, time_one=False):
    """True for every row whose TF-IDF cosine similarity to an EARLIER row is >= threshold.
    Identical result to prepare_data.near_duplicate_mask, one block of rows at a time."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts).tocsr()   # rows L2-normalised
    n = X.shape[0]
    flagged = np.zeros(n, dtype=bool)
    t0 = time.time()
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        S = (X[start:stop] @ X[:stop].T).tocoo()           # this block vs. all rows up to it
        rows = S.row + start
        hit = (rows > S.col) & (S.data >= threshold)
        flagged[np.unique(rows[hit])] = True
        if time_one:
            return flagged, time.time() - t0, n
        if (start // CHUNK) % 40 == 0:
            print(f"    near-dup rows {stop:,}/{n:,}  {time.time() - t0:.0f}s", flush=True)
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-one-chunk", action="store_true",
                    help="clean, then time the slowest (last) similarity chunk only; writes nothing")
    ap.add_argument("--input", default=HF_PATH, help="parquet path or hf:// URL")
    args = ap.parse_args()

    log = {}
    df = pd.read_parquet(args.input)
    df = df.rename(columns={"Content": "content", "Headline": "headline"})[["content", "headline"]].dropna()
    log["raw_rows"] = len(df)
    df = df[(df.content.str.strip() != "") & (df.headline.str.strip() != "")]
    log["after_drop_empty"] = len(df)
    bad = df.content.map(has_special_token) | df.headline.map(has_special_token)
    log["rows_with_special_tokens"] = int(bad.sum())
    df = df[~bad].copy()
    df["content"] = df.content.map(normalize_raw)
    df["headline"] = df.headline.map(normalize_raw)
    df["content_clean"] = df.content.map(clean_for_model)
    df["headline_clean"] = df.headline.map(clean_for_model)
    df = df.drop_duplicates(subset="content_clean").drop_duplicates(subset="headline_clean")
    log["after_dedup"] = len(df)
    c_len = df.content_clean.str.split().str.len()
    h_len = df.headline_clean.str.split().str.len()
    df = df[c_len.between(CONTENT_MIN, CONTENT_MAX) & h_len.between(HEADLINE_MIN, HEADLINE_MAX)]
    log["after_length_filter"] = len(df)

    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)      # shuffle once
    if args.time_one_chunk:
        X_rows = len(df)
        from sklearn.feature_extraction.text import TfidfVectorizer
        t0 = time.time()
        X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(df.content_clean).tocsr()
        fit = time.time() - t0
        t0 = time.time()
        S = X[X_rows - CHUNK:] @ X.T
        last = time.time() - t0
        n_chunks = -(-X_rows // CHUNK)
        print(f"rows {X_rows:,}; tfidf fit {fit:.0f}s; slowest chunk {last:.1f}s, nnz {S.nnz:,}; "
              f"{n_chunks} chunks per column -> at most ~{2 * n_chunks * last / 2 / 60:.0f} min "
              f"for content + headline")
        return

    print("near-duplicates: content", flush=True)
    dup_c = near_duplicate_mask_chunked(df.content_clean)
    print("near-duplicates: headline", flush=True)
    dup_h = near_duplicate_mask_chunked(df.headline_clean)
    near_dup = dup_c | dup_h
    log["near_duplicates_removed"] = int(near_dup.sum())
    df = df[~near_dup].reset_index(drop=True)
    log["clean_pool_size"] = len(df)

    n = len(df)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    df.insert(0, "id", range(n))
    splits = {"train": df.iloc[:n_train], "val": df.iloc[n_train:n_train + n_val],
              "test": df.iloc[n_train + n_val:]}
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "content", "headline", "content_clean", "headline_clean"]
    for name, part in splits.items():
        part[cols].to_csv(OUT / f"{name}.csv", index=False)
        log[f"{name}_rows"] = len(part)
    log["seed"] = SEED
    log["split"] = "random 80/10/10 of all clean articles"
    (OUT / "prep_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
