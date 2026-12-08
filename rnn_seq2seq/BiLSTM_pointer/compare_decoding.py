"""
Phase 5: val decoding comparison table. Run from the repo root:

    python BiLSTM/compare_decoding.py

Reads runs/<run>/val_preds_<tag>.scores.json and decoding_stats.json for every run and
setting; prints per-run rows and mean ± std over seeds per (encoder, decoding);
saves runs/decoding_comparison_val.csv.
"""

import json

import pandas as pd

from decode_grid import DEFAULT_RUNS
from model import REPO_ROOT

RUNS_DIR = REPO_ROOT / "BiLSTM/runs"
TAGS = ["greedy", "greedy_unk", "beam3", "beam3_unk", "beam5", "beam5_unk"]
METRICS = ["BLEU", "chrF", "BERTScore F1", "mean length", "% repeated bigram",
           "hit 25 tokens", "distinct words", "<UNK> replaced"]


def main():
    rows = []
    for run in DEFAULT_RUNS:
        d = RUNS_DIR / run
        cfg = json.loads((d / "config.json").read_text())
        stats = json.loads((d / "decoding_stats.json").read_text())
        for tag in TAGS:
            s = json.loads((d / f"val_preds_{tag}.scores.json").read_text())
            assert s["split"] == "val"
            st = stats[tag]
            rows.append({
                "encoder": cfg["encoder_type"], "seed": cfg["seed"],
                "decoding": tag.replace("_unk", ""), "unk replace": tag.endswith("_unk"),
                "BLEU": s["BLEU"], "chrF": s["chrF"], "BERTScore F1": s["BERTScore_F1"],
                "mean length": st["mean_length"], "% repeated bigram": st["pct_repeated_bigram"],
                "hit 25 tokens": st["n_hit_max_len"], "distinct words": st["distinct_words"],
                "<UNK> replaced": st["n_unk_replaced"],
                "same preds as no-replace": s.get("identical_to") is not None,
            })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("===== PER RUN (val) =====")
    print(df.to_string(index=False))

    order = {"greedy": 0, "beam3": 1, "beam5": 2}
    g = df.groupby(["encoder", "decoding", "unk replace"])[METRICS]
    mean, std = g.mean(), g.std()
    print("\n===== MEAN ± STD OVER 3 SEEDS (val) =====")
    lines = []
    for key in sorted(mean.index, key=lambda k: (k[0], order[k[1]], k[2])):
        cells = {m: f"{mean.loc[key, m]:.4g} ± {std.loc[key, m]:.2g}" for m in METRICS}
        lines.append({"encoder": key[0], "decoding": key[1], "unk replace": key[2], **cells})
    print(pd.DataFrame(lines).to_string(index=False))

    out = RUNS_DIR / "decoding_comparison_val.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
