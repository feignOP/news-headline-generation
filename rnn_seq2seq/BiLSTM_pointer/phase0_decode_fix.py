"""
Phase 0, step 4: the decoding fix (--block-adjacent), no retraining, VAL only.

For each checkpoint: beam 10, length penalty 0.6, bigram blocking, without and with
--block-adjacent. Scores from shared/evaluate.py (BLEU, chrF, BERTScore F1) plus two repetition
rates (see rep_stats). Pass check: the no-fix decode must equal the Phase H val predictions
(BiLSTM/sweeps/H_val/preds/<run>/val_beam10_lp0.6_norep.csv, read only).

Run from rnn_seq2seq/:
    python BiLSTM_pointer/phase0_decode_fix.py --runs BiLSTM_pointer/base_ckpts/<run_s42> ...
Writes BiLSTM_pointer/results/phase0/ (preds, .scores.json, phase0_val.csv). Resumable.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from model import REPO_ROOT, sp
from decode import load_run, predict, decode_tag, write_preds

OUT = REPO_ROOT / "BiLSTM_pointer/results/phase0"
H_VAL = REPO_ROOT / "BiLSTM/sweeps/H_val/preds"
CKPT = "best_bertscore.pt"
BASE = dict(beam=10, length_penalty=0.6, block_repeat=True)


def rep_stats(preds):
    """% of headlines with a word twice in a row ("Award Award"), and % repeating any content word
    anywhere (content word = has a letter or digit, not in sklearn's English stop list).
    Both on lowercased model tokens."""
    toks = [p.lower().split() for p in preds]
    adj = [any(a == b for a, b in zip(t, t[1:])) for t in toks]
    content = [[w for w in t if any(ch.isalnum() for ch in w) and w not in ENGLISH_STOP_WORDS] for t in toks]
    rep = [len(c) != len(set(c)) for c in content]
    return {"pct_adjacent_repeat": round(100 * sum(adj) / len(toks), 1),
            "pct_content_repeat": round(100 * sum(rep) / len(toks), 1)}


def evaluate(path):
    out = path.with_suffix(".scores.json")
    if not out.exists():
        subprocess.run([sys.executable, "shared/evaluate.py", str(path), "--split", "val"],
                       check=True, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders with config.json + best_bertscore.pt")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    _, val_df, _ = sp.load_datasets()
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")                       # beam search is faster on CPU (Phase 5)
    rows = []
    for run in args.runs:
        model, cfg, sv, tv, run_dir = load_run(run, cpu, resources, ckpt=CKPT)
        for adjacent in (False, True):
            opts = dict(BASE, block_adjacent=adjacent)
            tag = decode_tag(opts["beam"], False, opts["length_penalty"], opts["block_repeat"],
                             block_adjacent=adjacent)
            path = OUT / "preds" / run_dir.name / f"val_{tag}.csv"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                t = time.time()
                preds, _ = predict(model, val_df, sv, tv, cpu, cfg.max_decode_len, **opts)
                write_preds(val_df, preds, path)
                print(f"decoded {run_dir.name} {tag} in {time.time() - t:.0f}s", flush=True)
            preds = list(pd.read_csv(path, keep_default_na=False).prediction)
            if not adjacent:                        # pass check against the Phase H val decode
                ref = H_VAL / run_dir.name / "val_beam10_lp0.6_norep.csv"
                same = (pd.read_csv(ref, keep_default_na=False).prediction == pd.Series(preds)).mean()
                print(f"PASS CHECK {run_dir.name}: no-fix decode == Phase H val preds: {same:.1%} "
                      f"-> {'PASS' if same == 1 else 'FAIL'}", flush=True)
            sc = evaluate(path)
            rows.append({"run": run_dir.name, "seed": cfg.seed, "block_adjacent": adjacent,
                         "BERTScore_F1": sc["BERTScore_F1"], "chrF": sc["chrF"], "BLEU": sc["BLEU"],
                         **rep_stats(preds)})
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "phase0_val.csv", index=False)
    cols = ["BERTScore_F1", "chrF", "BLEU", "pct_adjacent_repeat", "pct_content_repeat"]
    g = d.groupby("block_adjacent")[cols]
    print("\nmean over seeds\n" + g.mean().round(4).to_string() + "\n\nsd over seeds\n" + g.std().round(4).to_string())


if __name__ == "__main__":
    main()
