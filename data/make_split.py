"""
make_split.py — builds the 8,000 / 1,000 / 1,000 Inshorts split shared by every model

Builds the shared dataset all three models use:
  1. Load Inshorts-ds (Content -> input, Headline -> target)
  2. Drop rows with special tokens (UNK, -rrb-, -lrb-, -lbr-, ###, <unk>, ...) in either column
  3. Clean: drop nulls/empties/duplicates, normalize unicode + whitespace,
     lowercase, split punctuation into separate tokens (GloVe/Word2Vec friendly)
  4. Remove length outliers
  5. Randomly sample 10,000 rows (fixed seed)
  6. Split 80/10/10 into train / val / test and save as CSV

Usage:
  python data/make_split.py                              # downloads from Hugging Face
  python data/make_split.py --input path/to/train.parquet   # use a local copy
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

SEED = 42
N_SAMPLE = 10_000
HF_PATH = "hf://datasets/nis12ram/Inshorts-ds/data/train-00000-of-00001.parquet"

# Special / tokenizer-artifact tokens. Any row containing one of these in the
# content OR the headline is removed entirely (not repaired).
SPECIAL_TOKEN_RE = re.compile(
    r"""
      <\s*unk\s*>            # <unk>
    | \bunk\b                # UNK as a standalone word (case-insensitive)
    | -[lr][rsc]b-?          # -lrb- -rrb- -lsb- -rsb- -lcb- -rcb- (PTB brackets)
    | -lbr-?                 # -lbr
    | \#{2,}                 # ### (and ##)
    | <\s*/?\s*(s|pad|eos|sos|bos|mask)\s*>   # <s> </s> <pad> <eos> ...
    | \[\s*(unk|pad|cls|sep|mask)\s*\]          # [UNK] [PAD] ...
    | @@                     # BPE joiner
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Length limits in tokens (after cleaning). Inshorts stories are ~60 words,
# headlines ~10, so these only cut genuine outliers.
CONTENT_MIN, CONTENT_MAX = 20, 120
HEADLINE_MIN, HEADLINE_MAX = 3, 25

# Two rows count as near-duplicates if the TF-IDF cosine similarity of their
# content OR headline is at least this high (catches reworded copies).
NEAR_DUP_THRESHOLD = 0.8


def has_special_token(text: str) -> bool:
    return bool(SPECIAL_TOKEN_RE.search(text))


def normalize_raw(text: str) -> str:
    """Light cleanup that keeps the text human-readable (used for BERTScore etc.)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = (text.replace("‘", "'").replace("’", "'")
                .replace("“", '"').replace("”", '"')
                .replace("–", "-").replace("—", "-")
                .replace(" ", " "))
    text = re.sub(r"<[^>]+>", " ", text)          # stray HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    return re.sub(r"\s+", " ", text).strip()


def clean_for_model(text: str) -> str:
    """Model-ready text: lowercase, space-separated tokens."""
    text = text.lower()
    text = text.replace("₹", " rs ").replace("$", " $ ").replace("%", " % ")
    text = re.sub(r"(\d),(\d)", r"\1\2", text)    # 1,000 -> 1000
    text = re.sub(r"[^a-z0-9.,!?'\"$%:;()\-/& ]", " ", text)  # drop other symbols
    text = re.sub(r"([.,!?\"():;/&])", r" \1 ", text)        # split punctuation
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ' ", text)    # quotes, keep don't / it's
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)            # lone hyphens
    return re.sub(r"\s+", " ", text).strip()


def near_duplicate_mask(texts: pd.Series, threshold: float = NEAR_DUP_THRESHOLD) -> pd.Series:
    """True for every row whose TF-IDF cosine similarity to an EARLIER row is >= threshold."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts)
    S = cosine_similarity(X, dense_output=False).tocoo()
    hit = (S.row > S.col) & (S.data >= threshold)
    mask = pd.Series(False, index=texts.index)
    mask.iloc[sorted(set(S.row[hit]))] = True
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=HF_PATH, help="parquet path or hf:// URL")
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    log = {}

    df = pd.read_parquet(args.input)
    df = df.rename(columns={"Content": "content", "Headline": "headline"})[["content", "headline"]]
    log["raw_rows"] = len(df)

    # 1. nulls / empty strings
    df = df.dropna()
    df = df[(df.content.str.strip() != "") & (df.headline.str.strip() != "")]
    log["after_drop_empty"] = len(df)

    # 2. special tokens in source or summary
    bad = df.content.map(has_special_token) | df.headline.map(has_special_token)
    log["rows_with_special_tokens"] = int(bad.sum())
    df = df[~bad]

    # 3. normalize + clean
    df["content"] = df.content.map(normalize_raw)
    df["headline"] = df.headline.map(normalize_raw)
    df["content_clean"] = df.content.map(clean_for_model)
    df["headline_clean"] = df.headline.map(clean_for_model)

    # 4. duplicates (same story or same headline appearing twice would leak across splits)
    df = df.drop_duplicates(subset="content_clean").drop_duplicates(subset="headline_clean")
    log["after_dedup"] = len(df)

    # 5. length outliers
    c_len = df.content_clean.str.split().str.len()
    h_len = df.headline_clean.str.split().str.len()
    df = df[c_len.between(CONTENT_MIN, CONTENT_MAX) & h_len.between(HEADLINE_MIN, HEADLINE_MAX)]
    log["after_length_filter"] = len(df)
    log["clean_pool_size"] = len(df)

    if len(df) < N_SAMPLE:
        raise SystemExit(f"Only {len(df)} clean rows, need {N_SAMPLE}")

    # 6. sample a little extra, drop near-duplicates (reworded copies of the
    #    same story/headline), then keep exactly 10k, shuffled, split 80/10/10
    df = df.sample(n=min(len(df), N_SAMPLE + 500), random_state=SEED).reset_index(drop=True)
    near_dup = near_duplicate_mask(df.content_clean) | near_duplicate_mask(df.headline_clean)
    log["near_duplicates_removed"] = int(near_dup.sum())
    df = df[~near_dup].head(N_SAMPLE).reset_index(drop=True)
    if len(df) < N_SAMPLE:
        raise SystemExit(f"Only {len(df)} rows left after near-duplicate removal")
    df.insert(0, "id", range(len(df)))
    n_train, n_val = int(0.8 * N_SAMPLE), int(0.1 * N_SAMPLE)
    splits = {
        "train": df.iloc[:n_train],
        "val": df.iloc[n_train:n_train + n_val],
        "test": df.iloc[n_train + n_val:],
    }
    for name, part in splits.items():
        part.to_csv(out / f"{name}.csv", index=False)
        log[f"{name}_rows"] = len(part)

    log["seed"] = SEED
    (out / "prep_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
