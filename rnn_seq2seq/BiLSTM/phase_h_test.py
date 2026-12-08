"""
Tuning Phase H: the one final evaluation on TEST.

Part 1, team test split (data/test.csv, 1,000 articles), 3 seeds each:
  baseline_beam3     original settings (Adam 1e-3), original decoding (beam 3)   = before tuning
  baseline_beam10b   original settings, chosen decoding (beam 10, lp 1.0, repeated-pair block)
  winner_beam3       Adam 3e-3, original decoding
  winner_beam10b     Adam 3e-3, chosen decoding                                  = after tuning
  Checkpoint: best_bertscore.pt (the one every val decision used).
  Official scores from evaluate.py (written next to each predictions file), plus ROUGE and output
  statistics; sentence scores and a paired bootstrap (Koehn 2004, same code as Phase G).

Part 2, the 86k model (bigdata/cluster_bundle/runs/bigdata_adam3e-3_s42) on ITS OWN test split
  (bigdata/cluster_bundle/data/test.csv, 10,790 articles), beam 3 and beam 10 + block, with the
  bundle's own code, vocab and evaluate.py. Not comparable with part 1 (different test set).

Usage (from the repo root):
    python BiLSTM/phase_h_test.py --smoke     # same pipeline on VAL, seed 42 only, no 86k part
    python BiLSTM/phase_h_test.py --final     # the real thing (touches test)
Resumable: finished predictions / score files are reused.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict, write_preds
import metrics
from phase_g_analysis import bootstrap, corpus_table

S = REPO_ROOT / "BiLSTM/sweeps"
BUNDLE = REPO_ROOT / "BiLSTM/bigdata/cluster_bundle"
BIG_RUN = "runs/bigdata_adam3e-3_s42"
WIN = ["C/C1_adam_lr3e-3_s42", "D/C1_adam_lr3e-3_s43", "D/C1_adam_lr3e-3_s44"]
BASE = ["B/baseline_s42", "B/baseline_s43", "D/baseline_s44"]
DECODINGS = {"beam3": dict(beam=3), "beam10b": dict(beam=10, block_repeat=True)}
PAIRS = [("winner_beam10b", "baseline_beam3"),     # after vs before tuning (everything)
         ("winner_beam10b", "baseline_beam10b"),   # training settings, both with chosen decoding
         ("winner_beam3", "baseline_beam3"),       # training settings, both with original decoding
         ("winner_beam10b", "winner_beam3")]       # decoding only


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def evaluate(path, split, cwd=REPO_ROOT):
    """Official scores: the team's evaluate.py (in cwd) writes <path>.scores.json."""
    out = Path(path).with_suffix(".scores.json")
    if not out.exists():
        subprocess.run([sys.executable, "shared/evaluate.py", str(path), "--split", split],
                       check=True, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(out.read_text())


def out_stats(preds):
    toks = [p.split() for p in preds]
    return {"mean_length": round(np.mean([len(t) for t in toks]), 2),
            "pct_repeated_bigram": round(100 * np.mean([len(set(zip(t, t[1:]))) < len(t) - 1 for t in toks]), 1),
            "distinct_outputs": len(set(preds)),
            "distinct_words": len({w for t in toks for w in t}),
            "n_unk": sum(t.count("<UNK>") for t in toks)}


def part1(split, out, runs):
    df = sp.load_datasets()[1 if split == "val" else 2]
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")                                   # beam search is faster on CPU here
    rows, files = [], {}
    for model_name, run_list in runs.items():
        for dec, opts in DECODINGS.items():
            system = f"{model_name}_{dec}"
            for k, run in enumerate(run_list):
                path = out / "preds" / Path(run).name / f"{split}_{dec}.csv"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    t = time.time()
                    model, cfg, sv, tv, _ = load_run(str(S / run), cpu, resources, ckpt="best_bertscore.pt")
                    p, _ = predict(model, df, sv, tv, cpu, cfg.max_decode_len, **opts)
                    write_preds(df, p, path)
                    log(f"decoded {system} {run} in {time.time() - t:.0f}s")
                pr = pd.read_csv(path, keep_default_na=False)
                sc = evaluate(path, split)
                rg = metrics.rouge(list(pr.id), list(pr.prediction), split)
                rows.append({"system": system, "run": run, "BLEU": sc["BLEU"], "chrF": sc["chrF"],
                             "BERTScore_F1": sc["BERTScore_F1"],
                             "BERTScore_rescaled": round(metrics.rescale_bertscore(sc["BERTScore_F1"]), 4),
                             **{k2: round(v, 2) for k2, v in rg.items()}, **out_stats(list(pr.prediction))})
                files.setdefault(system, []).append(path)
                log(f"{system} {run}: chrF {sc['chrF']}, BERTScore {sc['BERTScore_F1']}")
    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(out / f"{split}_scores_runs.csv", index=False)
    num = runs_df.drop(columns=["run"]).groupby("system", sort=False)
    summary = num.mean().round(4)
    for c in ("BLEU", "chrF", "BERTScore_F1"):
        summary[c + "_sd"] = num[c].std().round(4)
    summary.reset_index().to_csv(out / f"{split}_scores.csv", index=False)
    log("\n" + summary[["BLEU", "BLEU_sd", "chrF", "chrF_sd", "BERTScore_F1", "BERTScore_F1_sd",
                        "BERTScore_rescaled", "ROUGEL", "pct_repeated_bigram", "distinct_outputs"]].to_string())
    return df, files, runs_df


def sentence_scores(df, files, split, out):
    cache = out / f"{split}_sentence_scores.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False)
    from bert_score import BERTScorer
    scorer = BERTScorer(lang="en", device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ids = list(df.id)
    rows = []
    for system, paths in files.items():
        for k, path in enumerate(paths):
            pr = pd.read_csv(path, keep_default_na=False).set_index("id").loc[ids, "prediction"]
            hyps, refs = metrics._aligned(ids, list(pr), split)
            _, _, f1 = scorer.score(hyps, refs, batch_size=64)
            for i, h, r, b in zip(ids, hyps, refs, f1.tolist()):
                rows.append({"system": system, "seed_idx": k, "id": i, "hyp": h, "ref": r,
                             "chrF": sacrebleu.sentence_chrf(h, [r]).score, "BERTScore": b})
    d = pd.DataFrame(rows)
    d.to_csv(cache, index=False)
    return d


def part2(out):
    """86k model on its own test split, run with the bundle's code from the bundle root."""
    rows = []
    for dec, flags in {"beam3": ["--beam", "3"], "beam10b": ["--beam", "10", "--block-repeat"]}.items():
        dest = out / f"bigdata_test_{dec}.csv"
        if not dest.exists():
            t = time.time()
            r = subprocess.run([sys.executable, "BiLSTM/decode.py", "--run", BIG_RUN,
                                "--ckpt", "best_bertscore.pt", "--split", "test", "--final",
                                "--device", "cpu", *flags],
                               check=True, cwd=BUNDLE, capture_output=True, text=True)
            wrote = next(l for l in r.stdout.splitlines() if l.startswith("Wrote "))
            src = Path(wrote.split()[1])
            dest.write_text(src.read_text())
            log(f"decoded 86k {dec} in {(time.time() - t) / 60:.1f} min ({wrote.split(' (')[1]}")
        sc = evaluate(dest, "test", cwd=BUNDLE)
        preds = list(pd.read_csv(dest, keep_default_na=False).prediction)
        rows.append({"system": f"bigdata_86k_{dec}", "n_test": len(preds), "BLEU": sc["BLEU"], "chrF": sc["chrF"],
                     "BERTScore_F1": sc["BERTScore_F1"],
                     "BERTScore_rescaled": round(metrics.rescale_bertscore(sc["BERTScore_F1"]), 4),
                     **out_stats(preds)})
        log(f"86k {dec}: {rows[-1]}")
    pd.DataFrame(rows).to_csv(out / "bigdata_test_scores.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true", help="val, seed 42 only, no 86k part")
    g.add_argument("--final", action="store_true", help="the one evaluation on test")
    args = ap.parse_args()
    os.chdir(REPO_ROOT)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))

    split = "test" if args.final else "val"
    out = S / ("H" if args.final else "H/_smoke")
    out.mkdir(parents=True, exist_ok=True)
    runs = {"baseline": BASE, "winner": WIN} if args.final else {"baseline": BASE[:1], "winner": WIN[:1]}
    log(f"Phase H on {split.upper()} -> {out}")

    df, files, _ = part1(split, out, runs)
    d = sentence_scores(df, files, split, out)
    ct = corpus_table(d) if args.final else d.groupby("system", sort=False).BERTScore.mean().round(4)
    if args.final:
        ct.to_csv(out / f"{split}_corpus_from_sentences.csv", index=False)
    log("\nsentence-level means (BERTScore must equal evaluate.py):\n" + ct.to_string())
    rng = np.random.default_rng(0)
    boot = [bootstrap(d, a, b, rng) for a, b in PAIRS]
    (out / "bootstrap.json").write_text(json.dumps(boot, indent=1))
    log("\n" + pd.DataFrame(boot).to_string(index=False))
    if args.final:
        part2(out)
    log("done")


if __name__ == "__main__":
    main()
