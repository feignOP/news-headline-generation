"""
build_fasttext_matrices.py: FastText (crawl-300d-2M-subword, cased) embedding matrices for our vocabularies.

For each vocabulary (team src/tgt from vocab/, big src/tgt from vocab_big/) builds a (V, 300) float32 matrix:
    <PAD> (id 0)            zeros                                   source "pad"
    <SOS>, <EOS>            FastText's own end-of-sentence token    source "special"
                            "</s>" (rank 4 in its word list)
    <UNK>                   mean of all 2M FastText word vectors    source "special"
    (no random vectors anywhere)
    every other word, first match wins:
      a. exact (cased) word in FastText's 2M word list              source "word"
      b. another casing in the list (lower, Title, UPPER)           source "recased"
      c. subword vector from character n-grams                      source "subword"
All vectors come from the official fasttext library (get_word_vector), the same code that wrote the
published .vec file; gensim's loader gives the same directions but different lengths.

Writes embeddings/{team,big}_{src,tgt}_ft300.npy, ..._source.json (word -> source) and
embeddings/coverage_{team,big}.json (vocab-type shares, train/val token shares, top subword words,
nearest neighbours, GloVe numbers from ../oov_analysis/report_glovesplit.json for comparison).
The test split is NOT read unless --with-test is given (Phase H only).

Run from rnn_seq2seq/ (needs the fasttext package, e.g. fasttext-wheel==0.9.2, and ~10 GB RAM):
    python scripts/build_fasttext_matrices.py
    python scripts/build_fasttext_matrices.py --bin embeddings/smoke/tiny.bin --out embeddings/smoke  # test
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "embeddings/raw/crawl-300d-2M-subword.bin"
OUT = ROOT / "embeddings"
GLOVE_REPORT = ROOT.parent / "oov_analysis/report_glovesplit.json"
DIM = 300
SPECIALS = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]
SETS = {"team": ("data", "vocab"), "big": ("data_big", "vocab_big")}
SIDES = {"src": "content_clean", "tgt": "headline_clean"}
QUERIES = ["India", "profit", "minister", "demonetisation", "Flipkart", "Aadhaar",
           "COVID-19", "Kohli", "Apple", "apple"]


class FastTextVectors:
    """Official fasttext model: word list (frequency order) + get_word_vector for any string."""

    def __init__(self, path):
        import fasttext
        self.model = fasttext.load_model(str(path))
        self.words = self.model.get_words(on_unicode_error="replace")
        self.key_to_index = {w: i for i, w in enumerate(self.words)}
        self.dim = self.model.get_dimension()
        a = self.model.f.getArgs()
        self.args = {"minn": a.minn, "maxn": a.maxn, "bucket": a.bucket, "dim": a.dim}

    def vector(self, word):
        return self.model.get_word_vector(word).astype(np.float32)


def word_list_mean(ft):
    """Mean of all FastText word-list vectors (the <UNK> vector), accumulated in float64."""
    total = np.zeros(ft.dim, dtype=np.float64)
    for w in ft.words:
        total += ft.vector(w)
    return (total / len(ft.words)).astype(np.float32)


def recasings(word):
    out = []
    for w in (word.lower(), word.title(), word.upper()):
        if w != word and w not in out:
            out.append(w)
    return out


def build_matrix(vocab, ft, unk_vec):
    words = ft.key_to_index
    matrix = np.zeros((len(vocab), DIM), dtype=np.float32)
    source = {}
    for word, idx in vocab.items():
        if word == "<PAD>":
            source[word] = "pad"
        elif word in SPECIALS:
            source[word] = "special"
        elif word in words:
            matrix[idx] = ft.vector(word)
            source[word] = "word"
        else:
            alt = next((w for w in recasings(word) if w in words), None)
            if alt is not None:
                matrix[idx] = ft.vector(alt)
                source[word] = "recased"
            else:
                matrix[idx] = ft.vector(word)
                source[word] = "subword"
    matrix[vocab["<UNK>"]] = unk_vec
    matrix[vocab["<SOS>"]] = matrix[vocab["<EOS>"]] = ft.vector("</s>")
    return matrix, source


def token_shares(texts, source):
    counts = Counter()
    for text in texts:
        for tok in text.split():
            counts[source.get(tok, "unk")] += 1
    total = sum(counts.values())
    return {"tokens": total,
            **{f"{k}_%": round(100 * counts[k] / total, 2) for k in ("word", "recased", "subword", "unk")}}


def neighbours(matrix, vocab, source, ft, k=10):
    words = [w for w in vocab if w not in SPECIALS]
    ids = np.array([vocab[w] for w in words])
    m = matrix[ids]
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    out = {}
    for q in QUERIES:
        v = matrix[vocab[q]] if q in vocab else ft.vector(q)
        v = v / np.linalg.norm(v)
        sims = m @ v
        top = [i for i in np.argsort(-sims) if words[i] != q][:k]
        out[q] = {"in_vocab": q in vocab, "source": source.get(q, "not in vocab (subword query)"),
                  "neighbours": [f"{words[i]} ({sims[i]:.2f})" for i in top]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-test", action="store_true", help="also count test tokens (Phase H only)")
    ap.add_argument("--bin", default=str(BIN), help="FastText .bin (default the crawl model)")
    ap.add_argument("--out", default=str(OUT), help="output folder (default embeddings/)")
    ap.add_argument("--sets", default="team,big", help="which vocab sets to build (default team,big)")
    args = ap.parse_args()
    splits = ["train", "val"] + (["test"] if args.with_test else [])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.bin} ...")
    ft = FastTextVectors(args.bin)
    print(f"FastText: {len(ft.words):,} words, args {ft.args}")
    assert ft.dim == DIM and "</s>" in ft.key_to_index
    unk_vec = word_list_mean(ft)
    print(f"<UNK> = mean of {len(ft.words):,} word vectors (norm {np.linalg.norm(unk_vec):.4f}); "
          f"<SOS>/<EOS> = '</s>' (norm {np.linalg.norm(ft.vector('</s>')):.4f})")
    glove = json.loads(GLOVE_REPORT.read_text()) if GLOVE_REPORT.exists() else {}

    for set_name, (data_dir, vocab_dir) in SETS.items():
        if set_name not in args.sets.split(","):
            continue
        dfs = {sp: pd.read_csv(ROOT / data_dir / f"{sp}.csv", keep_default_na=False) for sp in splits}
        report = {"fasttext": Path(args.bin).name, "fasttext_args": ft.args, "library": "fasttext (official)",
                  "specials": "<SOS>/<EOS> = '</s>', <UNK> = mean word vector", "splits_counted": splits}
        for side, col in SIDES.items():
            vocab = json.loads((ROOT / vocab_dir / f"{side}_vocab.json").read_text(encoding="utf-8"))
            matrix, source = build_matrix(vocab, ft, unk_vec)
            assert matrix.shape == (len(vocab), DIM) and not matrix[0].any()
            assert np.isfinite(matrix).all() and (np.linalg.norm(matrix[1:], axis=1) > 0).all()
            np.save(out / f"{set_name}_{side}_ft300.npy", matrix)
            (out / f"{set_name}_{side}_ft300_source.json").write_text(
                json.dumps(source, ensure_ascii=False, indent=0), encoding="utf-8")

            n_words = len(vocab) - len(SPECIALS)
            type_counts = Counter(v for w, v in source.items() if w not in SPECIALS)
            train_counts = Counter(t for text in dfs["train"][col] for t in text.split())
            top_sub = [f"{w}({c})" for w, c in train_counts.most_common() if source.get(w) == "subword"][:30]
            r = {"vocab_size": len(vocab),
                 "vocab_types_%": {k: round(100 * type_counts[k] / n_words, 2)
                                   for k in ("word", "recased", "subword")},
                 "vocab_types": {k: type_counts[k] for k in ("word", "recased", "subword")},
                 **{sp: token_shares(dfs[sp][col], source) for sp in splits},
                 "top_subword_words": top_sub}
            if side == "src":
                r["nearest_neighbours"] = neighbours(matrix, vocab, source, ft)
            if set_name == "team" and glove:
                g = glove["source (content)" if side == "src" else "target (headline)"]
                r["glove_100d_for_comparison"] = {
                    "vocab_size": g["vocab_size"], "glove_coverage_of_vocab_%": g["glove_coverage_of_vocab_%"],
                    **{sp: {k: g[sp][k] for k in ("UNK_%", "random_vector_%", "glove_vector_%")}
                       for sp in ("train", "val", "test")},
                    "top_random_words": g["top_random_words"][:15]}
            report[side] = r
            print(f"{set_name} {side}: {matrix.shape}, types {dict(type_counts)}")
        (out / f"coverage_{set_name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
        print(f"wrote {out}/coverage_{set_name}.json")


if __name__ == "__main__":
    main()
