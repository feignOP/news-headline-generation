"""
prepare_data.py — data preparation for news headline generation

Builds the shared dataset all three models use:
  1. Load Inshorts-ds (Content -> input, Headline -> target)
  2. Drop rows with special tokens (UNK, -rrb-, -lrb-, -lbr-, ###, <unk>, ...) in either column
  3. Clean: drop nulls/empties/duplicates, normalize unicode + whitespace,
     lowercase, split punctuation into separate tokens (GloVe/Word2Vec friendly)
  4. Remove length outliers
  5. Randomly sample 10,000 rows (fixed seed)
  6. Split 80/10/10 into train / val / test and save as CSV

Usage:
  python prepare_data.py                              # downloads from Hugging Face
  python prepare_data.py --input path/to/train.parquet   # use a local copy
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
    """Model-ready text: cased, space-separated tokens."""
    text = text.replace("₹", " Rs ").replace("$", " $ ").replace("%", " % ")
    text = re.sub(r"(\d),(\d)", r"\1\2", text)    # 1,000 -> 1000
    text = re.sub(r"[^A-Za-z0-9.,!?'\"$%:;()\-/& ]", " ", text)  # drop other symbols
    text = re.sub(r"([.,!?\"():;/&])", r" \1 ", text)        # split punctuation
    text = re.sub(r"(?<![A-Za-z])'|'(?![A-Za-z])", " ' ", text)    # quotes, keep don't / it's
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)            # lone hyphens
    return re.sub(r"\s+", " ", text).strip()


_MOSES = None
_ESCAPES = re.compile(r"\\[nrt]")
_ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
_NUM_COMMA = re.compile(r"\d+(?:,\d+)+")
_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}")   # 1,000,000 or Indian 1,00,000


def _number_commas(m):
    s = m.group()
    return s.replace(",", "") if _GROUPED.fullmatch(s) else s.replace(",", " , ")


def tokenize_fasttext(text: str) -> str:
    """Tokenize like the FastText crawl vectors: Moses tokenizer.perl (English, no escaping,
    no aggressive dash splitting; Mikolov et al. 2018), cased, nothing removed. Two additions:
    quotes at the very start/end are split as tokenizer.perl does (sacremoses skips its line
    padding), and numbers are split to keep the vocab small: grouping commas are removed
    (1,000 -> 1000, Indian 1,00,000 -> 100000), other digit commas split (18,1997 -> 18 , 1997),
    and decimals split (7.5 -> 7 . 5).
    Underscores are deleted first (@sachin_rt -> @sachinrt): FastText's 2M-word list contains no
    '_' at all, and a lone '_' has no 4-gram, so it would get an all-zero vector.
    Junk removed first: literal escape sequences left in the scraped text (backslash-n/r/t ->
    space) and zero-width characters (U+200B/C/D, U+2060, U+FEFF -> deleted)."""
    global _MOSES
    if _MOSES is None:
        from sacremoses import MosesTokenizer
        _MOSES = MosesTokenizer(lang="en")
    text = _ESCAPES.sub(" ", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("_", "")
    text = _MOSES.tokenize(text, escape=False, aggressive_dash_splits=False, return_str=True)
    text = re.sub(r"^(['\"])(?=\w)", r"\1 ", text)
    text = re.sub(r"(?<=\w)(['\"])$", r" \1", text)
    text = _NUM_COMMA.sub(_number_commas, text)
    text = re.sub(r"(?<=\d)\.(?=\d)", " . ", text)
    return re.sub(r"\s+", " ", text).strip()


_ATTACH_LEFT = {",", ".", "!", "?", ":", ";", ")", "]", "}", "%", "...", "…"}
_ATTACH_RIGHT = {"(", "[", "{", "$", "₹", "£", "€", "@", "#"}
_CLITIC = re.compile(r"^'[A-Za-z]")        # 's 't 'm 're 'taka: came from a word-internal apostrophe
_JOIN_BOTH = re.compile(r"^[A-Z]$")


def _quote_roles(tokens, q):
    """'open' / 'close' / 'poss' for every lone quote token q. Quotes are paired left to right; with
    an odd count of ' one of them is a plural possessive (players ' union): the first ' after a
    word ending in s whose removal leaves an even count is taken as the possessive."""
    idx = [i for i, t in enumerate(tokens) if t == q]
    poss = None
    if q == "'" and len(idx) % 2 == 1:
        poss = next((i for i in idx if i > 0 and tokens[i - 1][-1:] in "sS"), None)
    roles, k = {}, 0
    for i in idx:
        if i == poss:
            roles[i] = "poss"
            continue
        roles[i] = "open" if k % 2 == 0 else "close"
        k += 1
    return roles


def detokenize_fasttext(text: str) -> str:
    """Inverse of tokenize_fasttext, for scoring and display (no sacremoses heuristics):
    decimals rejoined (7 . 5 -> 7.5); punctuation and clitics attached to the previous token
    (India 's -> India's, don 't -> don't, K 'taka -> K'taka); ( $ ₹ @ # attached to the next;
    / & : between letters/digits joined (26 / 11, J & K, 10 : 30); quotes paired as open/close.
    Removed grouping commas and underscores are not restored: references go through the same round
    trip, so predictions and references are compared in the same form."""
    text = re.sub(r"(?<=\d) \. (?=\d)", ".", str(text).strip())
    tokens = text.split()
    roles = {**_quote_roles(tokens, "'"), **_quote_roles(tokens, '"')}
    out = ""
    glue_next = False
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        role = roles.get(i)
        joined = (tok in ("/", ":") and prev[-1:].isalnum() and nxt[:1].isalnum()
                  and (tok == "/" or (prev[-1:].isdigit() and nxt[:1].isdigit())))
        joined = joined or (tok == "&" and _JOIN_BOTH.match(prev) and _JOIN_BOTH.match(nxt))
        attach_left = (tok in _ATTACH_LEFT or _CLITIC.match(tok) or role in ("close", "poss")
                       or joined)
        if out and not glue_next and not attach_left:
            out += " "
        out += tok
        glue_next = tok in _ATTACH_RIGHT or role == "open" or joined
    return out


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
