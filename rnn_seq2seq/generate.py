"""
Write a headline for any news text with the trained BiLSTM pointer-generator with coverage.

Run from rnn_seq2seq/ after downloading the model once:

    python scripts/download_assets.py                 # 86k model (trained on 86,312 articles)
    python generate.py "A theatre in Bengaluru on Friday played the second half of ..."

    python scripts/download_assets.py --model 8k      # 8k model (the shared 8,000-article split)
    python generate.py --model 8k --file article.txt

Decoding is the one used for the reported test scores: beam 10, length penalty 0.6,
no repeated word pairs and no word repeated straight after itself.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {"86k": "BiLSTM_pointer/runs/cov_big_s42", "8k": "BiLSTM_pointer/runs/cov_s42"}
DECODING = dict(beam=10, length_penalty=0.6, block_repeat=True, block_adjacent=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="the article text")
    ap.add_argument("--file", help="read the article from a text file instead")
    ap.add_argument("--model", choices=list(RUNS), default="86k")
    ap.add_argument("--ckpt", default="best_bertscore.pt")
    args = ap.parse_args()
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    if not text:
        ap.error("give the article text or --file")

    if args.model == "86k":
        os.environ["FT_DATASET"] = "big"         # vocab_big/ instead of vocab/; must be set before the imports
    os.chdir(ROOT)                               # vocab/ and embeddings/ are read relative to here
    sys.path.insert(0, str(ROOT / "BiLSTM_pointer"))
    sys.path.insert(0, str(ROOT / "shared"))
    import pandas as pd
    import torch
    from decode import load_run, predict
    from prepare_data import detokenize_fasttext, tokenize_fasttext

    model, cfg, src_vocab, tgt_vocab, _ = load_run(RUNS[args.model], torch.device("cpu"), ckpt=args.ckpt)
    df = pd.DataFrame({"id": [0], "content_clean": [tokenize_fasttext(text)]})
    with torch.no_grad():
        preds, _ = predict(model, df, src_vocab, tgt_vocab, torch.device("cpu"), cfg.max_decode_len, **DECODING)
    print(detokenize_fasttext(preds[0]))


if __name__ == "__main__":
    main()
