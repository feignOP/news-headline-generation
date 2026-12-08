"""
make_cased_data.py: cased copies of the team split and the 86k split.

Takes the existing CSVs (same ids, rows and order), keeps id/content/headline as they are, and
regenerates content_clean / headline_clean with FastText-style Moses tokenization
(shared/prepare_data.tokenize_fasttext). No re-sampling, no re-splitting.

Run from rnn_seq2seq/:
    python scripts/make_cased_data.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # rnn_seq2seq/
sys.path.insert(0, str(ROOT / "shared"))
from prepare_data import tokenize_fasttext           # noqa: E402

ORIG = ROOT.parent                                   # repository root (data/ holds the shared split)
SOURCES = {
    "data": ORIG / "data",
    "data_big": ORIG / "models/lstm/bigdata/cluster_bundle/data",
}
COLS = ["id", "content", "headline", "content_clean", "headline_clean"]


def cased_clean(text: str) -> str:
    return tokenize_fasttext(text)


def main():
    for out_name, src_dir in SOURCES.items():
        if not (src_dir / "train.csv").exists():
            print(f"skip {out_name}: {src_dir} not found")
            continue
        out = ROOT / out_name
        out.mkdir(exist_ok=True)
        log = {"source": str(src_dir.relative_to(ORIG)), "cleaning": "tokenize_fasttext (Moses, cased, sacremoses 0.1.1)"}
        for split in ("train", "val", "test"):
            df = pd.read_csv(src_dir / f"{split}.csv", keep_default_na=False)
            assert list(df.columns) == COLS, df.columns
            df["content_clean"] = df.content.map(cased_clean)
            df["headline_clean"] = df.headline.map(cased_clean)
            df.to_csv(out / f"{split}.csv", index=False)
            log[f"{split}_rows"] = len(df)
            print(f"{out_name}/{split}.csv: {len(df):,} rows")
        (out / "prep_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
