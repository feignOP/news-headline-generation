"""
evaluate.py — shared scoring. Every model in this repository reports numbers from this script.

Predictions file: CSV with columns  id, prediction
  - one row per id in the split (ids come from data/test.csv or data/val.csv)
  - prediction is the generated headline as model tokens (FastText/Moses tokenization, cased),
    no <SOS>/<EOS>/<PAD>. Plain text also works (detokenizing plain text leaves it unchanged
    except for spacing around punctuation).

Predictions and references (the `headline_clean` column) are both detokenized with
prepare_data.detokenize_fasttext, so both sides are scored as plain text in the same form and the
scores do not depend on our tokenization (Post 2018).

Metrics (fixed settings so all models are comparable):
  BLEU       sacrebleu corpus BLEU, standard 13a tokenization, cased          (+ BLEU_lc lowercased)
  chrF       sacrebleu corpus chrF (character 6-grams, beta=2), cased         (+ chrF_lc lowercased)
  BERTScore  F1, roberta-large (bert_score default for lang="en"), no baseline rescaling, cased text
  The sacrebleu signatures are saved with the scores.

Usage (from rnn_seq2seq/):
  python shared/evaluate.py preds.csv                       # test split
  python shared/evaluate.py preds.csv --split val
  python shared/evaluate.py preds.csv --no-bertscore        # quick check without the BERT model
  python shared/evaluate.py preds.csv --data-dir data_big   # the 86k split
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from sacrebleu.metrics import BLEU, CHRF

from prepare_data import detokenize_fasttext

ROOT = Path(__file__).resolve().parents[1]   # rnn_seq2seq/
DATA = ROOT / ("data_big" if __import__("os").environ.get("FT_DATASET") == "big" else "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--data-dir", default=None, help="data folder relative to rnn_seq2seq/ (default data)")
    args = ap.parse_args()

    data = ROOT / args.data_dir if args.data_dir else DATA
    ref = pd.read_csv(data / f"{args.split}.csv", keep_default_na=False)[["id", "headline_clean"]]
    pred = pd.read_csv(args.predictions, keep_default_na=False)
    if not {"id", "prediction"} <= set(pred.columns):
        raise SystemExit("predictions file needs columns: id, prediction")

    missing = set(ref.id) - set(pred.id)
    extra = set(pred.id) - set(ref.id)
    if missing or extra or pred.id.duplicated().any():
        raise SystemExit(f"id mismatch with {args.split}.csv: missing {len(missing)}, "
                         f"extra {len(extra)}, duplicates {int(pred.id.duplicated().sum())}")

    df = ref.merge(pred, on="id")
    hyps = [detokenize_fasttext(p) for p in df.prediction]
    refs = [detokenize_fasttext(r) for r in df.headline_clean]

    bleu, bleu_lc = BLEU(), BLEU(lowercase=True)
    chrf, chrf_lc = CHRF(), CHRF(lowercase=True)
    results = {
        "split": args.split,
        "data": str(data.relative_to(ROOT)),
        "n": len(df),
        "BLEU": round(bleu.corpus_score(hyps, [refs]).score, 2),
        "chrF": round(chrf.corpus_score(hyps, [refs]).score, 2),
        "BLEU_lc": round(bleu_lc.corpus_score(hyps, [refs]).score, 2),
        "chrF_lc": round(chrf_lc.corpus_score(hyps, [refs]).score, 2),
        "signatures": {"BLEU": str(bleu.get_signature()), "chrF": str(chrf.get_signature()),
                       "BLEU_lc": str(bleu_lc.get_signature()), "chrF_lc": str(chrf_lc.get_signature())},
    }
    if not args.no_bertscore:
        from bert_score import score
        P, R, F1 = score(hyps, refs, lang="en", verbose=False)
        results["BERTScore_P"] = round(P.mean().item(), 4)
        results["BERTScore_R"] = round(R.mean().item(), 4)
        results["BERTScore_F1"] = round(F1.mean().item(), 4)

    print(json.dumps(results, indent=2))
    out = Path(args.predictions).with_suffix(".scores.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
