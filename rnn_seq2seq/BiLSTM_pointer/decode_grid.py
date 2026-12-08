"""
Phase 5: decode val with every decoding setting for every run. Run from the repo root:

    python BiLSTM/decode_grid.py

For each run: greedy, beam 3, beam 5, each with and without <UNK> replacement
-> runs/<run>/val_preds_<tag>.csv, plus runs/<run>/decoding_stats.json with simple output stats.
Val split only. Scoring is done separately with evaluate.py.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from model import REPO_ROOT, sp
from decode import load_run, decode_raw, raw_to_preds, write_preds, decode_tag

DEFAULT_RUNS = [f"{e}_ft300_s{s}" for e in ("bilstm", "lstm") for s in (42, 43, 44)]


def has_repeated_bigram(tokens):
    bigrams = list(zip(tokens, tokens[1:]))
    return len(bigrams) != len(set(bigrams))


def output_stats(preds, max_len):
    toks = [p.split() for p in preds]
    return {
        "mean_length": round(float(np.mean([len(t) for t in toks])), 2),
        "pct_repeated_bigram": round(100 * np.mean([has_repeated_bigram(t) for t in toks]), 1),
        "n_hit_max_len": int(sum(len(t) >= max_len for t in toks)),
        "distinct_words": len({w for t in toks for w in t}),
        "n_unk_left": int(sum(t.count("<UNK>") for t in toks)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--beams", nargs="*", type=int, default=[1, 3, 5])
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    device = torch.device("cpu")      # beam steps are tiny: CPU is ~7x faster than MPS here
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    _, val_df, _ = sp.load_datasets()

    for run in args.runs:
        model, cfg, src_vocab, tgt_vocab, run_dir = load_run(run, device, resources)
        stats = {}
        for beam in args.beams:
            t0 = time.time()
            raw = decode_raw(model, val_df, src_vocab, tgt_vocab, device, cfg.max_decode_len, beam)
            secs = time.time() - t0
            for unk in (False, True):
                tag = decode_tag(beam, unk)
                preds, n_rep = raw_to_preds(raw, val_df, tgt_vocab, unk)
                write_preds(val_df, preds, run_dir / f"val_preds_{tag}.csv")
                stats[tag] = {"n_unk_replaced": n_rep, "decode_seconds": round(secs, 1),
                              **output_stats(preds, cfg.max_decode_len)}
                print(f"{run:<22} {tag:<12} {secs:5.1f}s  {stats[tag]}", flush=True)
        (run_dir / "decoding_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
