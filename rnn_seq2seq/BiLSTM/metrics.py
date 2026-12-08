"""
Scoring helpers for the tuning study.

  official_scores()  runs the shared evaluate.py on a predictions CSV (BLEU, chrF, BERTScore F1).
                     Every number reported as BLEU/chrF/BERTScore comes from this.
  quick_chrf()       chrF computed exactly as evaluate.py does it, in-process, without BERTScore.
                     Used for the cheap per-epoch val chrF during training.
  rouge()            ROUGE-1/2/L F1 (Lin 2004), no stemming. Not in evaluate.py, so it lives here.
  output_stats()     mean length, % with a repeated word pair, distinct words (same as Phase 5).
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import sacrebleu

from model import REPO_ROOT, sp  # noqa: F401  (sp: shared/ is on sys.path after this import)
from decode_grid import output_stats  # noqa: F401  (re-exported; Phase 5 definitions)
from prepare_data import detokenize_fasttext

DATA = REPO_ROOT / ("data_big" if __import__("os").environ.get("FT_DATASET") == "big" else "data")


def load_refs(split, detok=True):
    """References exactly as evaluate.py reads them: id -> detokenized headline_clean
    (detok=False: the model tokens, used by ROUGE)."""
    ref = pd.read_csv(DATA / f"{split}.csv", keep_default_na=False)[["id", "headline_clean"]]
    refs = list(ref.headline_clean)
    if detok:
        refs = [detokenize_fasttext(r) for r in refs]
    return dict(zip(ref.id, refs))


def _aligned(ids, preds, split, detok=True):
    """Predictions and references in the same form as evaluate.py: both detokenized, cased."""
    ref_by_id = load_refs(split, detok)
    if set(ids) != set(ref_by_id) or len(ids) != len(ref_by_id):
        raise ValueError(f"predictions do not cover the {split} split exactly once")
    hyps = [detokenize_fasttext(p) if detok else str(p).strip() for p in preds]
    return hyps, [ref_by_id[i] for i in ids]


def quick_chrf(ids, preds, split="val"):
    """Same call as evaluate.py: sacrebleu corpus chrF (char 6-grams, beta 2)."""
    hyps, refs = _aligned(ids, preds, split)
    return round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2)


_BERT_SCORERS = {}


def quick_bertscore(ids, preds, split="val", device=None):
    """BERTScore F1 with evaluate.py's settings (roberta-large, layer 17, no idf, no rescaling,
    batch 64), but with the RoBERTa model loaded once per process and kept on `device`.
    Used for per-epoch early stopping; reported numbers still come from evaluate.py."""
    from bert_score import BERTScorer
    device = str(device or ("cuda" if __import__("torch").cuda.is_available() else "mps" if __import__("torch").backends.mps.is_available() else "cpu"))
    if device not in _BERT_SCORERS:
        _BERT_SCORERS[device] = BERTScorer(lang="en", device=device)
    hyps, refs = _aligned(ids, preds, split)
    _, _, f1 = _BERT_SCORERS[device].score(hyps, refs)
    return round(f1.mean().item(), 4)


def bertscore_baseline_f():
    """bert_score's own rescaling baseline for roberta-large, layer 17 (the evaluate.py setting):
    the mean F1 of random, unrelated English sentence pairs. Read from the installed package."""
    import os
    import bert_score
    path = os.path.join(os.path.dirname(bert_score.__file__), "rescale_baseline", "en", "roberta-large.tsv")
    table = pd.read_csv(path)
    return float(table.loc[table.LAYER == 17, "F"].iloc[0])


def rescale_bertscore(f1):
    """Baseline-rescaled BERTScore F1 = (F1 - b) / (1 - b). 0 = as similar as random sentence
    pairs, 1 = identical. The map is linear, so rescaling the corpus mean equals the mean of the
    rescaled sentence scores; evaluate.py's F1 can be rescaled directly."""
    if f1 is None:
        return None
    b = bertscore_baseline_f()
    return round((f1 - b) / (1 - b), 4)


def quick_bleu(ids, preds, split="val"):
    hyps, refs = _aligned(ids, preds, split)
    return round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2)   # 13a, cased, as evaluate.py


# ------------------------------------------------------------
# ROUGE (Lin 2004): recall-oriented n-gram overlap, reported as F1
# ------------------------------------------------------------

def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _f1(overlap, n_hyp, n_ref):
    if overlap == 0 or n_hyp == 0 or n_ref == 0:
        return 0.0
    p, r = overlap / n_hyp, overlap / n_ref
    return 2 * p * r / (p + r)


def _lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge(ids, preds, split="val"):
    """Mean sentence-level ROUGE-1, ROUGE-2 (clipped n-gram overlap F1) and ROUGE-L
    (longest-common-subsequence F1), on the model tokens (cased), no stemming."""
    hyps, refs = _aligned(ids, preds, split, detok=False)
    totals = {"ROUGE1": 0.0, "ROUGE2": 0.0, "ROUGEL": 0.0}
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        for n, key in ((1, "ROUGE1"), (2, "ROUGE2")):
            hc, rc = _ngrams(h, n), _ngrams(r, n)
            totals[key] += _f1(sum((hc & rc).values()), sum(hc.values()), sum(rc.values()))
        totals["ROUGEL"] += _f1(_lcs_len(h, r), len(h), len(r))
    return {k: round(100 * v / len(hyps), 2) for k, v in totals.items()}


# ------------------------------------------------------------
# The shared scorer
# ------------------------------------------------------------

def official_scores(preds_csv, split="val", bertscore=True):
    """Run the team's evaluate.py on a predictions CSV and return its JSON result."""
    if split != "val":
        raise SystemExit("The tuning study scores val only (test is used once, in the final phase).")
    cmd = [sys.executable, str(REPO_ROOT / "shared/evaluate.py"), str(preds_csv), "--split", split]
    if not bertscore:
        cmd.append("--no-bertscore")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, stdout=subprocess.DEVNULL)
    return json.loads(Path(preds_csv).with_suffix(".scores.json").read_text())
