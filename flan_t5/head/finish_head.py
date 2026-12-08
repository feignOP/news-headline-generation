"""
E1 ranking step (runs after the 28-task head array):
  1. rank all 28 head runs (27 MLPs + H0) by val loss on the cache,
  2. greedy-decode the top 5 on the val subset and rank them by BERTScore,
  3. retrain the top 3 MLPs of step 2 with lm_head also trainable (MLP lr 1e-3, lm_head lr 1e-4) and decode them.
Writes results/head_ranking.csv.

  python head/finish_head.py --cache cache/base
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import RESULTS_DIR, RUNS_DIR  # noqa: E402

HERE = Path(__file__).resolve().parent


def head_rows(results, decoding):
    df = pd.read_csv(results)
    df = df[(df.method == "head") & (df.decoding == decoding)]
    return df.drop_duplicates("run", keep="last")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--expect", type=int, default=28)
    ap.add_argument("--top-decode", type=int, default=5)
    ap.add_argument("--top-lm", type=int, default=3)
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--results", default=str(RESULTS_DIR / "val_screen.csv"))
    ap.add_argument("--ranking", default=str(RESULTS_DIR / "head_ranking.csv"))
    ap.add_argument("--extra", default="", help="extra args for train_head.py (smoke tests)")
    args = ap.parse_args()

    def run(cmd):
        cmd = [sys.executable, str(HERE / "train_head.py"), "--cache", args.cache, "--runs-dir", args.runs_dir,
               "--results", args.results, *cmd, *args.extra.split()]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    trained = head_rows(args.results, "none")
    trained = trained[(trained.seed == args.seed) & ~trained.run.str.contains("_lmhead_")].sort_values("val_loss")
    if len(trained) != args.expect:
        raise SystemExit(f"expected {args.expect} finished head runs in {args.results}, found {len(trained)}")
    top = trained.head(args.top_decode)
    print("top by val loss:\n", top[["run", "val_loss", "trainable_params"]].to_string(index=False), flush=True)

    for name in top.run:
        run(["--from-run", str(Path(args.runs_dir) / name), "--decode"])
    dec = head_rows(args.results, "greedy").set_index("run").loc[list(top.run)].reset_index()
    dec = dec.sort_values("BERTScore_F1", ascending=False)
    print("top by BERTScore:\n", dec[["run", "val_loss", "BERTScore_F1", "chrF"]].to_string(index=False), flush=True)

    mlps = [r for r in dec.run if "_H0_" not in r][:args.top_lm]
    for name in mlps:
        c = json.loads((Path(args.runs_dir) / name / "config.json").read_text())
        run(["--layers", str(c["layers"]), "--width", str(c["width"]), "--act", c["act"],
             "--lm-head", "train", "--seed", str(args.seed), "--decode"])

    allg = head_rows(args.results, "greedy")
    ranking = trained[["run", "trainable_params", "val_loss"]].merge(
        allg[["run", "BERTScore_F1", "BLEU", "chrF", "BERTScore_F1_clean", "chrF_clean"]], on="run", how="left")
    lm = head_rows(args.results, "none")
    lm = lm[lm.run.str.contains("_lmhead_")][["run", "trainable_params", "val_loss"]].merge(
        allg[["run", "BERTScore_F1", "BLEU", "chrF", "BERTScore_F1_clean", "chrF_clean"]], on="run", how="left")
    out = pd.concat([ranking, lm], ignore_index=True)
    out.to_csv(args.ranking, index=False)
    print(out.to_string(index=False))
    print("saved", args.ranking)


if __name__ == "__main__":
    main()
