"""
check_data.py: compare the cased data/vocab in rnn_seq2seq/ with the original GloVe-study files.

  1. split sizes (8000/1000/1000 and 86,312/10,789/10,790)
  2. ids, content and headline identical to the originals, row by row
  3. no characters lost: new *_clean with spaces removed equals the raw text with spaces,
     literal escapes (backslash-n/r/t), zero-width characters, underscores and grouping commas
     removed (tokenization only inserts spaces otherwise); mismatches listed
  4. new vocab sizes vs old (32,798 / 13,527 and 44,131 / 18,042)
  5. 20 example rows (train) old vs new

Run from rnn_seq2seq/:
    python scripts/check_data.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from shared_preprocessing import split_clitics  # noqa: E402
from prepare_data import _ESCAPES, _GROUPED, _NUM_COMMA, _ZERO_WIDTH  # noqa: E402

ORIG = ROOT.parent
SETS = {
    "team": dict(new=ROOT / "data", old=ORIG / "data", new_vocab=ROOT / "vocab", old_vocab=ORIG / "vocab",
                 sizes={"train": 8000, "val": 1000, "test": 1000}, old_vocab_sizes=(32798, 13527)),
    "big": dict(new=ROOT / "data_big", old=ORIG / "models/lstm/bigdata/cluster_bundle/data",
                new_vocab=ROOT / "vocab_big", old_vocab=ORIG / "models/lstm/bigdata/cluster_bundle/vocab",
                sizes={"train": 86312, "val": 10789, "test": 10790}, old_vocab_sizes=(44131, 18042)),
}
ok = True


def check(cond, msg):
    global ok
    print(("PASS  " if cond else "FAIL  ") + msg)
    ok &= bool(cond)


def read(path):
    return pd.read_csv(path, keep_default_na=False)


for set_name, s in SETS.items():
    print(f"\n========== {set_name} ==========")
    mism_rows = []
    for split, n in s["sizes"].items():
        new, old = read(s["new"] / f"{split}.csv"), read(s["old"] / f"{split}.csv")
        check(len(new) == n, f"{split}: {len(new):,} rows (expected {n:,})")
        check(new.id.tolist() == old.id.tolist(), f"{split}: ids identical and in the same order")
        check(new.content.equals(old.content) and new.headline.equals(old.headline),
              f"{split}: raw content/headline identical")
        empty = int(((new.content_clean.str.strip() == "") | (new.headline_clean.str.strip() == "")).sum())
        check(empty == 0, f"{split}: no empty *_clean ({empty})")
        for col in ("content_clean", "headline_clean"):
            squash = new[col].str.replace(r"\s+", "", regex=True)
            raw = new[col.split("_")[0]].str.replace(_ESCAPES, "", regex=True)
            raw = raw.str.replace(_ZERO_WIDTH, "", regex=True).str.replace("_", "", regex=False)
            raw = raw.str.replace(_NUM_COMMA, lambda m: m.group().replace(",", "") if _GROUPED.fullmatch(m.group())
                                  else m.group(), regex=True)
            raw = raw.str.replace(r"\s+", "", regex=True)
            bad = squash != raw
            print(f"      {split}.{col}: no characters lost in {(~bad).sum():,}/{len(new):,} rows "
                  f"({bad.sum()} differ)")
            for i in bad[bad].index:
                mism_rows.append((split, col, new.id[i], new[col][i], new[col.split('_')[0]][i]))

    check(not mism_rows, f"tokenization only inserts spaces / drops escapes, zero-width, '_' and grouping "
                         f"commas ({len(mism_rows)} cells differ)")
    for split, col, rid, n_txt, raw in mism_rows[:5]:
        print(f"        {split} id {rid} {col}:\n          raw: {raw[:150]}\n          new: {n_txt[:150]}")

    # vocab
    nv = {k: json.load(open(s["new_vocab"] / f"{k}_vocab.json")) for k in ("src", "tgt")}
    ov = {k: json.load(open(s["old_vocab"] / f"{k}_vocab.json")) for k in ("src", "tgt")}
    for k, exp in zip(("src", "tgt"), s["old_vocab_sizes"]):
        check(len(ov[k]) == exp, f"old {k} vocab size {len(ov[k]):,} (plan says {exp:,})")
        lowered = {w.lower() for w in nv[k]} - {"<pad>", "<unk>", "<sos>", "<eos>"}
        old_words = set(ov[k]) - {"<PAD>", "<UNK>", "<SOS>", "<EOS>"}
        print(f"      {k}: new cased vocab {len(nv[k]):,} vs old {len(ov[k]):,} "
              f"(+{len(nv[k]) - len(ov[k]):,}, {100 * (len(nv[k]) / len(ov[k]) - 1):.1f}%); "
              f"lowercased new = {len(lowered):,} types, {len(lowered ^ old_words)} differ from old")
        check(list(nv[k])[:4] == ["<PAD>", "<UNK>", "<SOS>", "<EOS>"], f"new {k} vocab specials at ids 0-3")

    if set_name == "team":
        new, old = read(s["new"] / "train.csv"), read(s["old"] / "train.csv")
        print("\n      20 example rows (team train, headline_clean; every 400th row):")
        for i in range(0, 8000, 400):
            print(f"      id {new.id[i]:>5}  old: {split_clitics(old.headline_clean[i])}")
            print(f"             new: {new.headline_clean[i]}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED, see above")
