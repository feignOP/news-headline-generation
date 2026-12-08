"""
Tuning Phase C: one-seed screen, one setting changed at a time from the baseline. Run from the repo root:

    python BiLSTM/compare_c.py

Reads BiLSTM/sweeps/results.csv. Reference = B/baseline_s42 (same seed, same protocol).
Verdict uses the B2 noise floor: the two baseline seeds differ by 0.003 in beam-3 BERTScore F1, so
  better  = BERTScore F1 above the baseline by more than 0.003
  worse   = below by more than 0.003
  ~same   = within 0.003 ("no measurable effect")
All scores: val split, selected checkpoint (best greedy val BERTScore), beam 3.
Flags (from each run's log.csv), because a low score can come from the stopping rule:
  diverged                              val loss above ln V (worse than guessing): lr too high
  stopped while val loss still falling  BERTScore early stopping ended a run that was still learning
                                        (verdict "inconclusive")
  hit 30-epoch cap, still improving     the score is a lower bound
Writes BiLSTM/sweeps/C/screen_table.csv.
"""

import pandas as pd

from model import REPO_ROOT

NOISE = 0.003
LN_V = 9.51          # loss of uniform guessing over the 13,527-word target vocabulary
MAX_EPOCHS = 30
OUT = REPO_ROOT / "BiLSTM/sweeps/C/screen_table.csv"

COLS = {
    "sel_beam3_BERTScore_F1": "BERTScore",
    "sel_beam3_BERTScore_F1_rescaled": "rescaled",
    "sel_beam3_chrF": "chrF",
    "sel_beam3_ROUGEL": "ROUGE-L",
    "sel_beam3_BLEU": "BLEU",
    "sel_beam3_pct_repeated_bigram": "rep%",
    "sel_beam3_distinct_words": "distinct",
    "selected_epoch": "sel_ep",
    "epochs_run": "epochs",
    "sec_per_epoch": "s/epoch",
    "trainable_params": "params",
    "best_val_loss": "best_val_loss",
}


def main():
    df = pd.read_csv(REPO_ROOT / "BiLSTM/sweeps/results.csv")
    base = df[df.run_id == "B/baseline_s42"].iloc[0]
    seed43 = df[df.run_id == "B/baseline_s43"].iloc[0]
    c = df[df.phase == "C"].copy()

    rows = [{"step": "B", "config": "baseline (seed 42)", **{v: base[k] for k, v in COLS.items()}},
            {"step": "B", "config": "baseline (seed 43)", **{v: seed43[k] for k, v in COLS.items()}}]
    for _, r in c.iterrows():
        rows.append({"step": r["name"].split("_")[0], "config": r["name"].split("_", 1)[1],
                     **{v: r[k] for k, v in COLS.items()}})
    t = pd.DataFrame(rows)
    t["dBERTScore"] = (t["BERTScore"] - base["sel_beam3_BERTScore_F1"]).round(4)
    t["dchrF"] = (t["chrF"] - base["sel_beam3_chrF"]).round(2)
    t["verdict"] = ["better" if d > NOISE else "worse" if d < -NOISE else "~same" for d in t["dBERTScore"]]
    # Flags from each run's own log.csv: a "worse" can be an artefact of the stopping rule.
    flags = []
    for _, r in t.iterrows():
        run = "B/baseline_s42" if r["config"] == "baseline (seed 42)" else \
              "B/baseline_s43" if r["config"] == "baseline (seed 43)" else f"C/{r['step']}_{r['config']}_s42"
        log = pd.read_csv(REPO_ROOT / "BiLSTM/sweeps" / run / "log.csv")
        flag = ""
        if log["val_loss"].iloc[0] > LN_V:
            flag = "diverged (val loss above ln V)"
        elif log["val_loss"].idxmin() >= len(log) - 1:
            flag = "stopped while val loss still falling"
        elif r["epochs"] >= MAX_EPOCHS and r["sel_ep"] >= MAX_EPOCHS - 2:
            flag = "hit 30-epoch cap, still improving"
        flags.append(flag)
    t["flag"] = flags
    t.loc[t.flag == "stopped while val loss still falling", "verdict"] = "inconclusive"
    t.loc[t.step == "B", "verdict"] = "reference"
    t["minutes"] = (t["epochs"] * t["s/epoch"] / 60).round(0)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    show = ["step", "config", "params", "sel_ep", "epochs", "BERTScore", "dBERTScore", "rescaled",
            "chrF", "dchrF", "ROUGE-L", "rep%", "distinct", "s/epoch", "verdict", "flag"]
    print(t[show].to_string(index=False))
    print(f"\nverdicts: {t[t.step != 'B'].verdict.value_counts().to_dict()}")
    print("\nranked by BERTScore:")
    print(t.sort_values("BERTScore", ascending=False)[["step", "config", "BERTScore", "chrF", "verdict"]]
          .head(10).to_string(index=False))
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
