"""
evaluate_t5.py: copy of the repo's evaluate.py, adapted for Flan-T5 output.

Predictions file: CSV with columns id, prediction (plain cased text straight from the model).

Two scores per run:
  raw    prediction.lower() vs the raw `headline` column .lower(); sacreBLEU default 13a tokenizer.
  clean  the evaluate.py pipeline: prediction -> normalize_raw -> clean_for_model -> glove_tokenize,
         reference = glove_tokenize(headline_clean), sacreBLEU tokenize="none". This is the number
         that sits next to the GloVe BiLSTM results.

Metrics (same settings as evaluate.py):
  BLEU       sacreBLEU corpus BLEU
  chrF       sacreBLEU corpus chrF (character 6-grams, beta=2)
  BERTScore  F1, roberta-large layer 17 (bert_score default for lang="en"), no idf, no rescaling

Usage:
  python shared/evaluate_t5.py preds.csv --split val_subset
  python shared/evaluate_t5.py preds.csv --split val --no-bertscore
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import eval_frame  # noqa: E402

BERTSCORE_MODEL = "roberta-large"
BERTSCORE_LAYER = 17
_scorer = {}


# ---- copied verbatim from ../prepare_data.py ----
def normalize_raw(text: str) -> str:
    """Light cleanup that keeps the text human-readable (used for BERTScore etc.)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = (text.replace("‘", "'").replace("’", "'")
                .replace("“", '"').replace("”", '"')
                .replace("–", "-").replace("—", "-")
                .replace(" ", " "))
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


# ---- copied verbatim from ../shared_preprocessing.py ----
def glove_tokenize(text):
    text = re.sub(r"(\w)n't\b", r"\1 n't", text)
    text = re.sub(r"(\w)'(s|m|re|ve|ll|d)\b", r"\1 '\2", text)
    return text


def to_clean(text):
    return glove_tokenize(clean_for_model(normalize_raw(text)))


def bertscore_f1(hyps, refs, device=None, batch_size=64):
    from bert_score import BERTScorer
    key = str(device)
    if key not in _scorer:
        _scorer[key] = BERTScorer(model_type=BERTSCORE_MODEL, num_layers=BERTSCORE_LAYER, idf=False,
                                  rescale_with_baseline=False, device=device, batch_size=batch_size)
    _, _, f1 = _scorer[key].score(hyps, refs, verbose=False)
    return round(f1.mean().item(), 4)


def score(preds, refs_raw, refs_clean=None, bertscore=True, device=None):
    """preds, refs_raw, refs_clean: lists in the same order. Returns raw metrics and *_clean metrics."""
    hyps = [str(p).strip().lower() for p in preds]
    refs = [str(r).strip().lower() for r in refs_raw]
    res = {
        "n": len(hyps),
        "BLEU": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrF": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }
    if bertscore:
        res["BERTScore_F1"] = bertscore_f1(hyps, refs, device)
    if refs_clean is not None:
        hc = [to_clean(p) for p in preds]
        rc = [glove_tokenize(r) for r in refs_clean]
        res["BLEU_clean"] = round(sacrebleu.corpus_bleu(hc, [rc], tokenize="none").score, 2)
        res["chrF_clean"] = round(sacrebleu.corpus_chrf(hc, [rc]).score, 2)
        if bertscore:
            res["BERTScore_F1_clean"] = bertscore_f1(hc, rc, device)
    return res


def score_frame(pred_df, ref_df, bertscore=True, device=None):
    """Join predictions (id, prediction) to a reference frame by id and score them."""
    missing = set(ref_df.id) - set(pred_df.id)
    extra = set(pred_df.id) - set(ref_df.id)
    if missing or extra or pred_df.id.duplicated().any():
        raise SystemExit(f"id mismatch: missing {len(missing)}, extra {len(extra)}, "
                         f"duplicates {int(pred_df.id.duplicated().sum())}")
    df = ref_df.merge(pred_df[["id", "prediction"]], on="id")
    return score(list(df.prediction), list(df.headline), list(df.headline_clean), bertscore, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--split", default="val_subset", choices=["val_subset", "val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--no-bertscore", action="store_true")
    args = ap.parse_args()

    ref = eval_frame(args.split, allow_test=args.allow_test)
    pred = pd.read_csv(args.predictions, keep_default_na=False)
    if not {"id", "prediction"} <= set(pred.columns):
        raise SystemExit("predictions file needs columns: id, prediction")
    results = {"split": args.split, **score_frame(pred, ref, not args.no_bertscore)}
    print(json.dumps(results, indent=2))
    out = Path(args.predictions).with_suffix(".scores.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
