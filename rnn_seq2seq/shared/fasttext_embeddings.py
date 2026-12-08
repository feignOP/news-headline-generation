"""
fasttext_embeddings.py: load the prebuilt FastText (crawl-300d-2M-subword, cased) matrices.

No gensim and no raw FastText file needed: the matrices were built once by
scripts/build_fasttext_matrices.py and are saved in embeddings/.

    from fasttext_embeddings import load_matrix, load_source_map, trainable_mask

    matrix = load_matrix("team", "src")             # np.ndarray (V, 300), row i = vocab id i
    source = load_source_map("team", "src")         # word -> pad | special | word | recased | subword
    mask = trainable_mask(source, vocab, "frozen")  # bool (V,), True = row is trained

which: "team" (vocab/, data/) or "big" (vocab_big/, data_big/); side: "src" or "tgt".

Every row is a FastText vector, none is random: <PAD> = zeros, <SOS>/<EOS> = FastText's '</s>',
<UNK> = mean of all FastText word vectors, every word = its word-list or subword vector.

Embedding modes (mask returned by trainable_mask; <PAD> is never trained):
    frozen          (default) nothing trained
    partial_freeze  ablation: word-list rows (word, recased) fixed; subword rows and specials trained
    trainable       ablation: every row trained (FastText init)
"""

import json
from pathlib import Path

import numpy as np

EMB_DIR = Path(__file__).resolve().parents[1] / "embeddings"
MODES = ("frozen", "partial_freeze", "trainable")
_TRAINED = {"frozen": set(), "partial_freeze": {"subword", "special"},
            "trainable": {"word", "recased", "subword", "special"}}


def _check(which, side):
    if which not in ("team", "big") or side not in ("src", "tgt"):
        raise ValueError(f"which must be 'team'|'big' and side 'src'|'tgt', got {which!r}, {side!r}")


def load_matrix(which="team", side="src"):
    _check(which, side)
    return np.load(EMB_DIR / f"{which}_{side}_ft300.npy")


def load_source_map(which="team", side="src"):
    _check(which, side)
    return json.loads((EMB_DIR / f"{which}_{side}_ft300_source.json").read_text(encoding="utf-8"))


def trainable_mask(source_map, vocab, mode="partial_freeze"):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    trained = _TRAINED[mode]
    mask = np.zeros(len(vocab), dtype=bool)
    for word, idx in vocab.items():
        mask[idx] = source_map[word] in trained
    return mask
