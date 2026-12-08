"""
Tuning Phase B3: ROUGE-1/2/L and baseline-rescaled BERTScore for the existing runs (val only).
Run from the repo root:

    python BiLSTM/extra_metrics.py

Reads runs/<run>/val_preds_{greedy,beam3,beam5}.csv and their evaluate.py .scores.json (nothing in
runs/ is changed). Writes BiLSTM/sweeps/B/existing_runs_extra_val.csv (one row per run x
decoder) and existing_runs_extra_val_summary.csv (mean and sd over seeds).
"""

import json
import os

import pandas as pd

from model import REPO_ROOT, sp
from metrics import rouge, rescale_bertscore

RUNS = [f"{e}_ft300_s{s}" for e in ("bilstm", "lstm") for s in (42, 43, 44)]
DECODERS = ["greedy", "beam3", "beam5"]
OUT = REPO_ROOT / "BiLSTM/sweeps/B"


def main():
    os.chdir(REPO_ROOT)
    _, val_df, _ = sp.load_datasets()
    rows = []
    for run in RUNS:
        run_dir = REPO_ROOT / "BiLSTM/runs" / run
        for dec in DECODERS:
            pred = pd.read_csv(run_dir / f"val_preds_{dec}.csv", keep_default_na=False)
            sc = json.loads((run_dir / f"val_preds_{dec}.scores.json").read_text())
            rows.append({"encoder": run.split("_")[0], "seed": int(run[-2:]), "decoder": dec,
                         "BLEU": sc["BLEU"], "chrF": sc["chrF"], "BERTScore_F1": sc["BERTScore_F1"],
                         "BERTScore_F1_rescaled": rescale_bertscore(sc["BERTScore_F1"]),
                         **rouge(list(pred["id"]), list(pred["prediction"]), "val")})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "existing_runs_extra_val.csv", index=False)

    metrics = ["BLEU", "chrF", "BERTScore_F1", "BERTScore_F1_rescaled", "ROUGE1", "ROUGE2", "ROUGEL"]
    summary = table.groupby(["encoder", "decoder"], sort=False)[metrics].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT / "existing_runs_extra_val_summary.csv")
    pd.set_option("display.width", 200)
    for m in metrics:
        print(f"\n{m}: mean (sd) over seeds 42-44")
        print(table.pivot_table(index="encoder", columns="decoder", values=m, aggfunc="mean")
              .round(4)[DECODERS].astype(str) + " ("
              + table.pivot_table(index="encoder", columns="decoder", values=m, aggfunc="std")
              .round(4)[DECODERS].astype(str) + ")")
    print(f"\nsaved {OUT / 'existing_runs_extra_val.csv'} and the summary")


if __name__ == "__main__":
    main()
