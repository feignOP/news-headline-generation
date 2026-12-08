"""
Write a headline for any news text with the trained BiLSTM pointer-generator with coverage.

Run from rnn_seq2seq/ after downloading the checkpoint and the FastText matrices once:

    python scripts/download_assets.py
    python generate.py "A theatre in Bengaluru on Friday played the second half of ..."
    python generate.py --file article.txt

Decoding is the one used for the reported test scores: beam 10, length penalty 0.6,
no repeated word pairs and no word repeated straight after itself.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                                   # vocab/ and embeddings/ are read relative to here
sys.path.insert(0, str(ROOT / "BiLSTM_pointer"))
sys.path.insert(0, str(ROOT / "shared"))

from decode import load_run, predict             # noqa: E402
from prepare_data import detokenize_fasttext, tokenize_fasttext   # noqa: E402

DECODING = dict(beam=10, length_penalty=0.6, block_repeat=True, block_adjacent=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="the article text")
    ap.add_argument("--file", help="read the article from a text file instead")
    ap.add_argument("--run", default="BiLSTM_pointer/runs/cov_s42", help="run folder with config.json")
    ap.add_argument("--ckpt", default="best_bertscore.pt")
    args = ap.parse_args()
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    if not text:
        ap.error("give the article text or --file")

    model, cfg, src_vocab, tgt_vocab, _ = load_run(args.run, torch.device("cpu"), ckpt=args.ckpt)
    df = pd.DataFrame({"id": [0], "content_clean": [tokenize_fasttext(text)]})
    with torch.no_grad():
        preds, _ = predict(model, df, src_vocab, tgt_vocab, torch.device("cpu"), cfg.max_decode_len, **DECODING)
    print(detokenize_fasttext(preds[0]))


if __name__ == "__main__":
    main()
