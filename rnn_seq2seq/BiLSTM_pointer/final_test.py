"""
Pointer + coverage, 11k vs 86k, every BERTScore from the GPU scorer.

  --which big    (FT_DATASET=big) decode the 86k test split with runs/cov_big_s42 (best_bertscore.pt), same decoder as
                 Phase 2/3 (beam 10, lp 0.6, bigram blocking, --block-adjacent); score with shared/evaluate.py; add
                 repeat, rare-word recall and copy stats. Writes results/final_test/big_test_runs.csv.
  --which small  (FT_DATASET unset) copy the 15 Phase 3 test prediction files (laptop-decoded, unchanged) into
                 results/final_test/preds_small/ and rescore them with shared/evaluate.py here. Repeat/rare/copy stats do
                 not depend on the scorer and are taken from results/phase3/phase3_test_runs.csv.
                 Writes results/final_test/small_test_runs.csv (chrF/BLEU must equal the laptop's: checked).

The 11k test rows are all inside the 86k train split, so each model is scored on its own test split only.
Run from rnn_seq2seq/:   python BiLSTM_pointer/final_test.py --which big|small      (resumable)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter

import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict
from phase0_decode_fix import rep_stats
from phase2_val import OPTS, TAG, copy_stats, rare_recall

PTR = REPO_ROOT / "BiLSTM_pointer"
OUT = PTR / "results/final_test"
BIG_RUN = PTR / "runs/cov_big_s42"


def evaluate_test(path):
    out = path.with_suffix(".scores.json")
    if not out.exists():
        subprocess.run([sys.executable, "shared/evaluate.py", str(path), "--split", "test"],
                       check=True, cwd=REPO_ROOT, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def small_file(row):
    if row.system == "GloVe winner":
        return "test_beam10b.csv"
    if row.system == "FastText best":
        return "test_beam10_lp0.6_norep.csv"
    return f"test_{TAG}.csv"


def run_small():
    if os.environ.get("FT_DATASET") == "big":
        raise SystemExit("--which small must run without FT_DATASET=big")
    runs = pd.read_csv(PTR / "results/phase3/phase3_test_runs.csv")
    rows = []
    for r in runs.itertuples():
        src = PTR / "results/phase3/preds" / r.run / small_file(r)
        path = OUT / "preds_small" / r.run / src.name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, path)
        sc = evaluate_test(path)
        assert sc["n"] == 1000 and sc["chrF"] == r.chrF and sc["BLEU"] == r.BLEU, (r.run, sc, r.chrF, r.BLEU)
        row = runs.loc[r.Index].to_dict()
        row.update(BERTScore_F1_laptop=r.BERTScore_F1, BERTScore_F1=sc["BERTScore_F1"],
                   BERTScore_P=sc["BERTScore_P"], BERTScore_R=sc["BERTScore_R"], data="11k")
        rows.append(row)
        print(r.system, r.run, "laptop", r.BERTScore_F1, "gpu", sc["BERTScore_F1"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "small_test_runs.csv", index=False)
    print("chrF/BLEU identical to the laptop for all", len(rows), "files")


def run_big(run):
    if os.environ.get("FT_DATASET") != "big":
        raise SystemExit("--which big needs FT_DATASET=big")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    train_df, _, test_df = sp.load_datasets()
    counts = Counter(w for h in train_df["headline_clean"] for w in h.split())
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")
    model, cfg, sv, tv, run_dir = load_run(str(BIG_RUN.parent / run), cpu, resources, ckpt="best_bertscore.pt")
    assert cfg.pointer and cfg.embedding_set == "big"
    path = OUT / "preds_big" / run_dir.name / f"test_{TAG}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        preds, _ = predict(model, test_df, sv, tv, cpu, cfg.max_decode_len, **OPTS)
        pd.DataFrame({"id": test_df["id"], "prediction": preds}).to_csv(path, index=False)
        print(f"decoded {run_dir.name} in {time.time() - t:.0f}s", flush=True)
    preds = list(pd.read_csv(path, keep_default_na=False).prediction)
    sc = evaluate_test(path)
    assert sc["n"] == len(test_df) and sc["data"] == "data_big"
    row = {"system": "FastText best + pointer" + (" + coverage" if cfg.coverage else ""), "run": run_dir.name, "seed": cfg.seed, "data": "86k",
           "chrF": sc["chrF"], "BLEU": sc["BLEU"], "BERTScore_F1": sc["BERTScore_F1"],
           "BERTScore_P": sc["BERTScore_P"], "BERTScore_R": sc["BERTScore_R"],
           **rep_stats(preds), **rare_recall(test_df, preds, counts), **copy_stats(model, test_df, preds, sv, tv)}
    print(row, flush=True)
    csv = OUT / "big_test_runs.csv"                  # one row per run; other runs' rows are kept
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    old = old[old.run != run_dir.name] if len(old) else old
    pd.concat([old, pd.DataFrame([row])]).to_csv(csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["big", "small"])
    ap.add_argument("--run", default="cov_big_s42", help="--which big: run folder under BiLSTM_pointer/runs")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    run_big(args.run) if args.which == "big" else run_small()


if __name__ == "__main__":
    main()
