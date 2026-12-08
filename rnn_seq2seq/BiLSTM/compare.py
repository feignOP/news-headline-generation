"""
Val comparison table across runs (Phase 4). Run from the repo root:

    python BiLSTM/compare.py
    python BiLSTM/compare.py --runs bilstm_ft300_s42 lstm_ft300_s42

Reads each run's config.json, log.csv, val_preds.scores.json and best.pt.
Parameter counts come from the checkpoint: partial-freeze buffers (.frozen, .train_ids) are not
trainable; frozen = embedding rows not being trained x embedding dim.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEFAULT_RUNS = [f"{e}_ft300_s{s}" for e in ("bilstm", "lstm") for s in (42, 43, 44)]


def greedy_scores_path(run_dir):
    # Phase 5 renamed greedy outputs to val_preds_greedy.*; Phase 3/4 runs have val_preds.*
    new = run_dir / "val_preds_greedy.scores.json"
    return new if new.exists() else run_dir / "val_preds.scores.json"


def param_counts(state):
    trainable = sum(v.numel() for k, v in state.items()
                    if not k.endswith((".frozen", ".train_ids")))
    frozen = 0
    for k, v in state.items():
        if k.endswith(".frozen"):
            rows, dim = v.shape
            frozen += (rows - state[k[:-len("frozen")] + "train_ids"].numel()) * dim
    return trainable, frozen


def summarize(run):
    d = RUNS_DIR / run
    cfg = json.loads((d / "config.json").read_text())
    log = pd.read_csv(d / "log.csv")
    scores = json.loads(greedy_scores_path(d).read_text())
    assert scores["split"] == "val"
    ckpt = torch.load(d / "best.pt", map_location="cpu")
    trainable, frozen = param_counts(ckpt["model"])
    best = log.loc[log.val_loss.idxmin()]
    return {
        "run": run,
        "encoder": cfg["encoder_type"],
        "seed": cfg["seed"],
        "trainable params": trainable,
        "frozen params": frozen,
        "epochs run": int(log.epoch.max()),
        "best epoch": int(best.epoch),
        "best val loss": round(float(best.val_loss), 4),
        "val ppl": round(float(best.val_ppl), 1),
        "BLEU": scores["BLEU"],
        "chrF": scores["chrF"],
        "BERTScore F1": scores["BERTScore_F1"],
        "s/epoch": round(float(log.seconds.mean()), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    args = ap.parse_args()

    rows, missing = [], []
    for run in args.runs:
        if greedy_scores_path(RUNS_DIR / run).exists():
            rows.append(summarize(run))
        else:
            missing.append(run)
    if missing:
        print("Not finished / missing:", ", ".join(missing))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n===== PER RUN (val) =====")
    print(df.drop(columns=["run"]).to_string(index=False))

    metrics = ["epochs run", "best epoch", "best val loss", "val ppl", "BLEU", "chrF", "BERTScore F1"]
    agg = df.groupby("encoder")[metrics].agg(["mean", "std", "count"])
    print("\n===== MEAN ± STD OVER SEEDS (val) =====")
    for enc, g in agg.iterrows():
        n = int(g[(metrics[0], "count")])
        cells = [f"{m} {g[(m, 'mean')]:.4g} ± {g[(m, 'std')]:.2g}" if n > 1
                 else f"{m} {g[(m, 'mean')]:.4g}" for m in metrics]
        print(f"{enc:<7} (n={n}): " + " | ".join(cells))

    out = RUNS_DIR / "encoder_comparison_val.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
