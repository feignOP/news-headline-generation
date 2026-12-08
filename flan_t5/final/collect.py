"""
Builds the shareable result files from the raw outputs (runs/ is not uploaded):
  results/screening_table.csv          all 64 screening runs, sorted by BERTScore within each method
  results/predictions/<run>_test.csv   each finalist's test headlines (id, prediction)
  results/training_curves/<run>.csv    each finalist's per-epoch losses and val-subset scores

  python final/collect.py
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import RESULTS_DIR, RUNS_DIR  # noqa: E402

ORDER = {"prompting": 0, "head": 1, "lora": 2, "full_ft": 3}
COLUMNS = ["method", "run", "model", "trainable_params", "selected_epoch", "val_loss", "BERTScore_F1", "BLEU",
           "chrF", "BERTScore_F1_clean", "BLEU_clean", "chrF_clean"]


def screening_table():
    df = pd.read_csv(RESULTS_DIR / "val_screen.csv")
    decoded = df[df.decoding == "greedy"].drop_duplicates("run", keep="last")
    cache_only = df[(df.decoding == "none") & ~df.run.isin(decoded.run)].drop_duplicates("run", keep="last")
    t = pd.concat([decoded, cache_only], ignore_index=True)
    t = t.assign(o=t.method.map(ORDER))
    t = t.sort_values(["o", "BERTScore_F1", "val_loss"], ascending=[True, False, True])[COLUMNS]
    t.to_csv(RESULTS_DIR / "screening_table.csv", index=False)
    print(f"screening_table.csv: {len(t)} runs", t.method.value_counts().to_dict())


def finalist_files():
    pred_dir, curve_dir = RESULTS_DIR / "predictions", RESULTS_DIR / "training_curves"
    pred_dir.mkdir(exist_ok=True)
    curve_dir.mkdir(exist_ok=True)
    for run in sorted((RUNS_DIR / "final").iterdir()):
        for f in run.glob("preds_test_*.csv"):
            shutil.copy(f, pred_dir / f"{run.name}_test.csv")
        shutil.copy(run / "epochs.csv", curve_dir / f"{run.name}.csv")
        print("copied", run.name)


if __name__ == "__main__":
    screening_table()
    finalist_files()
