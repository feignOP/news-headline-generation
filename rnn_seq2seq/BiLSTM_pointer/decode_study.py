"""
Tuning Phase F: decoding study. No retraining.

Decodes the winning configuration's three seed checkpoints (Adam lr 3e-3, best_bertscore.pt) on
VAL with every decoding setting in the plan, and scores each decode:

  greedy / beam       beam 1, 3, 5, 10; length penalty alpha 0, 0.6, 1.0 (beam > 1 only)
  temperature         T = 0.5, 0.7, 1.0, 1.3                 (pure sampling, no truncation)
  top-k               k = 5, 10, 20, 50       at T = 0.7 and 1.0
  top-p               p = 0.5, 0.7, 0.9, 0.95 at T = 0.7 and 1.0
  repetition block    every setting above with and without banning a repeated word pair
  sampling seeds      0, 1, 2 for every sampling setting (averaged in the summary)

Metrics per decode: BLEU, chrF, BERTScore F1 (+ rescaled) -- the in-process versions, proven equal
to evaluate.py in Phase A -- ROUGE-1/2/L, mean length, % with a repeated word pair, distinct words.

Resumable: one row per (run, setting) is appended to sweeps/F/decode_study.csv as soon as it is
done; a restart skips rows already there. Predictions go to sweeps/F/preds/<run>/<tag>.csv.

Run from the repo root:
    python BiLSTM/decode_study.py --smoke      # 3 settings on one checkpoint + pass check
    python BiLSTM/decode_study.py              # everything (~420 decodes)
    python BiLSTM/decode_study.py --summarize  # only rebuild sweeps/F/summary.csv
"""

import argparse
import csv
import itertools
import time
from pathlib import Path

import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict, decode_tag, write_preds
import metrics

RUNS = ["BiLSTM/sweeps/C/C1_adam_lr3e-3_s42",
        "BiLSTM/sweeps/D/C1_adam_lr3e-3_s43",
        "BiLSTM/sweeps/D/C1_adam_lr3e-3_s44"]
CKPT = "best_bertscore.pt"
OUT = REPO_ROOT / "BiLSTM/sweeps/F"
CSV = OUT / "decode_study.csv"
SAMPLE_SEEDS = (0, 1, 2)
METRICS = ["BLEU", "chrF", "BERTScore_F1", "BERTScore_F1_rescaled", "ROUGE1", "ROUGE2", "ROUGEL",
           "mean_length", "pct_repeated_bigram", "distinct_words"]
COLUMNS = ["run", "seed", "tag", "family", "beam", "length_penalty", "temperature", "top_k", "top_p",
           "block_repeat", "sample_seed", *METRICS, "decode_seconds"]


def settings():
    """Every decoding setting in the plan, as decode options + a family label."""
    out = []
    for block in (False, True):
        out.append(("greedy", dict(beam=1, block_repeat=block)))
        for beam, lp in itertools.product((3, 5, 10), (0.0, 0.6, 1.0)):
            out.append(("beam", dict(beam=beam, length_penalty=lp, block_repeat=block)))
        sampling = [("temperature", dict(temperature=t)) for t in (0.5, 0.7, 1.0, 1.3)]
        sampling += [("top_k", dict(top_k=k, temperature=t)) for k in (5, 10, 20, 50) for t in (0.7, 1.0)]
        sampling += [("top_p", dict(top_p=p, temperature=t)) for p in (0.5, 0.7, 0.9, 0.95) for t in (0.7, 1.0)]
        for family, opts in sampling:
            for s in SAMPLE_SEEDS:
                out.append((family, dict(sample=True, sample_seed=s, block_repeat=block, **opts)))
    return out


def h_settings():
    """Phase H: the sweep decoder and the two best from Phase F."""
    return [("beam", dict(beam=3, length_penalty=1.0, block_repeat=False)),
            ("beam", dict(beam=10, length_penalty=0.6, block_repeat=True)),
            ("beam", dict(beam=10, length_penalty=1.0, block_repeat=True))]


def tag_of(o):
    return decode_tag(o.get("beam", 1), False, o.get("length_penalty", 1.0), o.get("block_repeat", False),
                      o.get("sample", False), o.get("temperature", 1.0), o.get("top_k", 0),
                      o.get("top_p", 1.0), o.get("sample_seed", 0))


def done_keys():
    if not CSV.exists():
        return set()
    d = pd.read_csv(CSV)
    return set(zip(d.run, d.tag))


def score(ids, preds, max_len, bert_device, split="val"):
    f1 = metrics.quick_bertscore(ids, preds, split, bert_device)
    return {"BLEU": metrics.quick_bleu(ids, preds, split), "chrF": metrics.quick_chrf(ids, preds, split),
            "BERTScore_F1": f1, "BERTScore_F1_rescaled": metrics.rescale_bertscore(f1),
            **metrics.rouge(ids, preds, split), **metrics.output_stats(preds, max_len)}


def summarize():
    d = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("decode_study*.csv"))], ignore_index=True)
    d = d.drop_duplicates(["run", "tag"])
    keys = ["family", "beam", "length_penalty", "temperature", "top_k", "top_p", "block_repeat"]
    d[keys] = d[keys].fillna(-1)
    # mean over sampling seeds within a checkpoint, then mean and sd over the three checkpoints
    per_ckpt = d.groupby(["run", *keys])[METRICS].mean().reset_index()
    g = per_ckpt.groupby(keys)
    s = g[METRICS].mean().round(4)
    s["BERTScore_sd_over_ckpts"] = g["BERTScore_F1"].std().round(4)
    s["chrF_sd_over_ckpts"] = g["chrF"].std().round(2)
    s["n_ckpts"] = g.size()
    s = s.reset_index().replace(-1, "").sort_values("BERTScore_F1", ascending=False)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.head(15).to_string(index=False))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 settings on the first checkpoint + pass check")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--runs", nargs="+", default=RUNS, help="run folders (relative to the repo root)")
    ap.add_argument("--part", default="1/1", help="i/n: decode every n-th setting starting at i (one job each)")
    ap.add_argument("--csv", default=None, help="results file name inside sweeps/F (default decode_study.csv)")
    ap.add_argument("--settings", default="all", choices=["all", "h"], help="h = the 3 Phase H decoders")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test (Phase H only)")
    ap.add_argument("--out", default="F", help="output folder under BiLSTM/sweeps")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("--split test needs --final (the one Phase H evaluation)")
    global CSV, OUT
    OUT = REPO_ROOT / "BiLSTM/sweeps" / args.out
    CSV = OUT / (args.csv or "decode_study.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize()
        return

    _, val_df, test_df = sp.load_datasets()
    if args.split == "test":
        val_df = test_df                           # same code path; every file name carries the split
    ids = list(val_df["id"])
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")                      # beam steps are tiny; CPU is faster (Phase 5)
    bert_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    i, n = map(int, args.part.split("/"))
    todo = (h_settings() if args.settings == "h" else settings())[i - 1::n]
    runs = args.runs
    if args.smoke:
        runs = runs[:1]
        todo = [s for s in todo if tag_of(s[1]) in ("greedy", "beam3", "beam10", "sample_t0.7_k10_seed0")]
    print(f"{len(runs)} checkpoints x {len(todo)} settings = {len(runs) * len(todo)} decodes")

    if not CSV.exists():
        with open(CSV, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
    done = done_keys()
    t_start, n_new = time.time(), 0
    total = len(runs) * len(todo)
    for run in runs:
        model, cfg, src_vocab, tgt_vocab, run_dir = load_run(run, cpu, resources, ckpt=CKPT)
        pred_dir = OUT / "preds" / run_dir.name
        pred_dir.mkdir(parents=True, exist_ok=True)
        for k, (family, opts) in enumerate(todo, 1):
            tag = tag_of(opts)
            if (run_dir.name, tag) in done:
                continue
            t0 = time.time()
            preds, _ = predict(model, val_df, src_vocab, tgt_vocab, cpu, cfg.max_decode_len, **opts)
            secs = time.time() - t0
            write_preds(val_df, preds, pred_dir / f"{args.split}_{tag}.csv" if args.settings == "h" else pred_dir / f"{tag}.csv")
            row = {"run": run_dir.name, "seed": cfg.seed, "tag": tag, "family": family,
                   "beam": opts.get("beam", 1) if not opts.get("sample") else "",
                   "length_penalty": opts.get("length_penalty", "") if opts.get("beam", 1) > 1 else "",
                   "temperature": opts.get("temperature", ""), "top_k": opts.get("top_k", ""),
                   "top_p": opts.get("top_p", ""), "block_repeat": opts.get("block_repeat", False),
                   "sample_seed": opts.get("sample_seed", "") if opts.get("sample") else "",
                   **score(ids, preds, cfg.max_decode_len, bert_device, args.split), "decode_seconds": round(secs, 1)}
            with open(CSV, "a", newline="") as f:
                csv.writer(f).writerow([row.get(c, "") for c in COLUMNS])
            n_new += 1
            el = time.time() - t_start
            print(f"[{run_dir.name} {k}/{len(todo)}] {tag:<32} chrF {row['chrF']:5.2f} "
                  f"BERTScore {row['BERTScore_F1']:.4f} rep {row['pct_repeated_bigram']:5.1f}% "
                  f"| {secs:5.1f}s | elapsed {el / 60:.0f} min", flush=True)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if args.smoke:                                 # pass check: beam 3 reproduces the sweep's file
        run_dir = REPO_ROOT / runs[0]
        ref = pd.read_csv(run_dir / "val_preds_beam3_best_bertscore.csv", keep_default_na=False)
        new = pd.read_csv(OUT / "preds" / run_dir.name / "beam3.csv", keep_default_na=False)
        same = (ref.prediction == new.prediction).mean()
        print(f"\nPASS CHECK beam3 == sweep predictions: {same:.1%} identical -> "
              f"{'PASS' if same == 1 else 'FAIL'}")
    elif not args.csv:                             # parallel jobs (--csv) skip it: they race on summary.csv
        summarize()


if __name__ == "__main__":
    main()
