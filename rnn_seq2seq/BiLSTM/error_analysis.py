"""
Phase 6 error analysis helper. Run from the repo root:

    python BiLSTM/error_analysis.py --run bilstm_ft300_s43

Takes the run's test predictions (beam 3), ranks them by sentence-level chrF against the
reference, and writes the 30 lowest to runs/<run>/error_candidates.csv with automatic signals:
  repeated_bigram   the prediction repeats a word pair ("to be to be")
  n_unk             <UNK> tokens in the prediction
  missed_specific   reference words that are in the article but rare in training headlines
                    (<= 5 times) and absent from the prediction: mostly names and specific facts
  pred_count        how many test predictions are exactly this string (generic outputs repeat)
The type of each error is then assigned by reading the examples (BiLSTM/error_analysis.csv).
"""

import argparse
import os
from collections import Counter

import pandas as pd
import sacrebleu

from model import REPO_ROOT, sp

N_WORST = 30
RARE = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bilstm_ft300_s43")
    ap.add_argument("--tag", default="beam3")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    train_df, _, test_df = sp.load_datasets()
    headline_counts = Counter(w for h in train_df.headline_clean for w in h.split())

    run_dir = REPO_ROOT / "BiLSTM/runs" / args.run
    pred = pd.read_csv(run_dir / f"test_preds_{args.tag}.csv", keep_default_na=False)
    df = test_df.merge(pred, on="id")
    pred_counts = Counter(df.prediction)

    rows = []
    for r in df.itertuples():
        p, ref, art = r.prediction.split(), r.headline_clean.split(), set(r.content_clean.split())
        missed = [w for w in ref if w in art and headline_counts[w] <= RARE and w not in p]
        rows.append({
            "id": r.id,
            "chrF": round(sacrebleu.sentence_chrf(r.prediction, [r.headline_clean]).score, 1),
            "reference": r.headline_clean,
            "prediction": r.prediction,
            "repeated_bigram": len(set(zip(p, p[1:]))) != len(p[1:]),
            "n_unk": p.count("<UNK>"),
            "missed_specific": " ".join(dict.fromkeys(missed)),
            "pred_count": pred_counts[r.prediction],
            "article": r.content_clean,
        })
    all_rows = pd.DataFrame(rows)
    all_rows.drop(columns="article").to_csv(run_dir / "test_sentence_scores.csv", index=False)
    worst = all_rows.sort_values(["chrF", "id"]).head(N_WORST)
    out = run_dir / "error_candidates.csv"
    worst.to_csv(out, index=False)

    # Typical bad predictions: random 30 from the below-median half (fixed seed).
    below = all_rows[all_rows.chrF < all_rows.chrF.median()]
    sample = below.sample(N_WORST, random_state=0).sort_values("id")
    sample.to_csv(run_dir / "error_sample_candidates.csv", index=False)
    print(f"Median sentence chrF {all_rows.chrF.median():.1f}; sampled {len(sample)} of "
          f"{len(below)} below-median predictions -> error_sample_candidates.csv")
    print(f"Worst {N_WORST}: {int(worst.repeated_bigram.sum())} with a repeated bigram")
    if os.environ.get("SHOW") == "sample":
        worst = sample

    print(f"Whole test set ({len(all_rows)}): mean sentence chrF {all_rows.chrF.mean():.1f}, "
          f"repeated bigram {all_rows.repeated_bigram.mean():.0%}, "
          f"<UNK> {int(all_rows.n_unk.sum())}, "
          f"with missed specific words {(all_rows.missed_specific != '').mean():.0%}")
    print(f"Saved {out}\n")
    for r in worst.itertuples():
        print(f"id {r.id}  chrF {r.chrF}  rep={r.repeated_bigram}  unk={r.n_unk}  "
              f"same_pred_x{r.pred_count}  missed=[{r.missed_specific}]")
        print(f"  ref:  {r.reference}\n  pred: {r.prediction}\n  art:  {r.article[:220]}...\n")


if __name__ == "__main__":
    main()
