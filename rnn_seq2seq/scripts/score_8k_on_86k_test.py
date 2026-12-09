"""
Paired check for the data-size comparison: decode the 8k model (BiLSTM_pointer/runs/cov_s42) on the
86k split's 10,790 test articles, which it never trained on, with the same decoding as every test score.
The 86k model's predictions on the same articles are in
BiLSTM_pointer/results/final_test/preds_big/cov_big_s42/, so both models are then scored on one test set.

Run from rnn_seq2seq/ (needs data_big/test.csv: python scripts/make_cased_data.py after
python data/make_split_86k.py, and the 8k model: python scripts/download_assets.py --model 8k):

    python scripts/score_8k_on_86k_test.py                  # about 30-60 minutes on a laptop CPU
    python scripts/score_8k_on_86k_test.py --max-rows 50    # quick check
    FT_DATASET=big python shared/evaluate.py BiLSTM_pointer/results/final_test/preds_big/cov_s42/test_beam10_lp0.6_norep_noadj.csv
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "BiLSTM_pointer"))
sys.path.insert(0, str(ROOT / "shared"))

import pandas as pd   # noqa: E402
import torch          # noqa: E402
from decode import load_run, predict   # noqa: E402

DECODING = dict(beam=10, length_penalty=0.6, block_repeat=True, block_adjacent=True)
OUT = ROOT / "BiLSTM_pointer/results/final_test/preds_big/cov_s42/test_beam10_lp0.6_norep_noadj.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=500, help="rows per progress line")
    args = ap.parse_args()
    if os.environ.get("FT_DATASET") == "big":
        raise SystemExit("run without FT_DATASET=big: the 8k model needs the 8k vocab")

    df = pd.read_csv(ROOT / "data_big/test.csv", keep_default_na=False)
    if args.max_rows:
        df = df.head(args.max_rows)
    model, cfg, sv, tv, _ = load_run("BiLSTM_pointer/runs/cov_s42", torch.device("cpu"), ckpt="best_bertscore.pt")
    preds, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(df), args.chunk):
            part = df.iloc[i:i + args.chunk]
            p, _ = predict(model, part, sv, tv, torch.device("cpu"), cfg.max_decode_len, **DECODING)
            preds += p
            print(f"{len(preds):,} / {len(df):,} articles, {time.time() - t0:.0f} s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": df["id"], "prediction": preds}).to_csv(OUT, index=False)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
