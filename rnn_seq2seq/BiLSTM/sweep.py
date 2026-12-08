"""
Run a list of configurations x seeds for the tuning study. Run from the repo root:

    python BiLSTM/sweep.py BiLSTM/sweeps/specs/C1.json --dry-run    # list runs, run nothing
    python BiLSTM/sweep.py BiLSTM/sweeps/specs/C1.json --smoke      # 1 config, 1 epoch
    caffeinate -i python BiLSTM/sweep.py BiLSTM/sweeps/specs/C1.json

Spec file (JSON):
    {"phase": "C1",
     "seeds": [42, 43, 44],
     "base": {},                                   # Config overrides shared by every config
     "configs": [{"name": "adam_lr3e-4", "set": {"lr": 3e-4}},
                 {"name": "sgd_lr0.1",   "set": {"optimizer": "sgd", "lr": 0.1}}]}

For every (config, seed): train with per-epoch greedy val chrF and BERTScore F1, early-stopping
on val BERTScore, never before epoch 5 (decisions of Nov 12; a spec can override
early_stop_metric / min_epochs). Two checkpoints:
best_bertscore.pt = the SELECTED model (highest greedy val BERTScore), best.pt = lowest val loss
(kept for comparison). Each is decoded on val with beam 3 (CPU) and scored with evaluate.py
(BLEU, chrF, BERTScore F1), ROUGE-1/2/L and output statistics: columns sel_beam3_* and
loss_beam3_*. If both checkpoints come from the same epoch, the second is not decoded again.

Output: BiLSTM/sweeps/<phase>/<name>_s<seed>/ (config.json, log.csv, train_stdout.txt,
val_preds_beam3*.csv, result.json), and one row per run appended to BiLSTM/sweeps/results.csv.

Each run trains in its own fresh Python process, so memory the MPS backend accumulates is freed
after every run, and a run that crashes or is killed is logged as FAILED while the sweep moves on.
Resumable: a run is finished when its result.json exists (written atomically, last). Finished
runs are skipped; an interrupted or failed run is redone from scratch on the next start. Stop with Ctrl-C at any time and
start the same command again. Checkpoints are kept (~71 MB each, 2 per run); --delete-ckpts
removes them after scoring. Val split only; the test split is never loaded.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from model import REPO_ROOT
from config import Config

SWEEPS = REPO_ROOT / "BiLSTM/sweeps"
RESULTS_CSV = SWEEPS / "results.csv"
SWEEP_LOG = SWEEPS / "sweep_log.txt"

DECODE_METRICS = ["BLEU", "chrF", "BERTScore_F1", "BERTScore_F1_rescaled", "ROUGE1", "ROUGE2", "ROUGEL",
                  "mean_length", "pct_repeated_bigram", "distinct_words", "n_hit_max_len"]
TRAIN_METRICS = ["early_stop_metric", "selected_epoch", "best_val_loss", "val_ppl", "best_epoch",
                 "epochs_run", "sec_per_epoch", "trainable_params", "frozen_params",
                 "best_val_bertscore_greedy", "best_bertscore_epoch",
                 "best_val_chrf_greedy", "best_chrf_epoch"]
COLUMNS = (["run_id", "phase", "name", "seed", "finished_at"] + TRAIN_METRICS
           + [f"sel_beam3_{m}" for m in DECODE_METRICS]
           + ["sel_same_as_loss"] + [f"loss_beam3_{m}" for m in DECODE_METRICS]
           + ["train_minutes", "total_minutes"]
           + [f"cfg_{k}" for k in Config.field_names()])


def log_line(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    SWEEPS.mkdir(parents=True, exist_ok=True)
    with open(SWEEP_LOG, "a") as f:
        f.write(line + "\n")


def load_spec(path):
    spec = json.loads(Path(path).read_text())
    for key in ("phase", "seeds", "configs"):
        if key not in spec:
            raise SystemExit(f"spec {path} is missing '{key}'")
    names = [c["name"] for c in spec["configs"]]
    if len(names) != len(set(names)):
        raise SystemExit("config names in a spec must be unique")
    return spec


def make_config(spec, conf, seed, run_name):
    # Building the Config here validates every override before anything is trained.
    settings = {"device": "auto", "track_val_chrf": True, "track_val_bertscore": True,
                "early_stop_metric": "val_bertscore", "min_epochs": 5, "stop_needs_loss_plateau": True,
                **spec.get("base", {}), **conf.get("set", {})}
    return Config(run_name=run_name, seed=seed, **settings)


def score_checkpoint(run_dir, ckpt, prefix, resources, val_df, bertscore):
    """Beam-3 decode of val on CPU from one checkpoint, scored with evaluate.py + ROUGE + stats."""
    from decode import load_run, predict, write_preds
    from metrics import official_scores, rouge, output_stats, rescale_bertscore

    cpu = torch.device("cpu")   # beam steps are tiny: CPU is faster than MPS (Phase 5)
    model, cfg, src_vocab, tgt_vocab, _ = load_run(str(run_dir), cpu, resources, ckpt=ckpt)
    preds, _ = predict(model, val_df, src_vocab, tgt_vocab, cpu, cfg.max_decode_len, beam=3)
    out = run_dir / f"val_preds_beam3_{Path(ckpt).stem}.csv"     # e.g. val_preds_beam3_best_bertscore.csv
    write_preds(val_df, preds, out)
    ids = list(val_df["id"])
    scores = official_scores(out, "val", bertscore=bertscore)
    row = {"BLEU": scores["BLEU"], "chrF": scores["chrF"],
           "BERTScore_F1": scores.get("BERTScore_F1"),
           "BERTScore_F1_rescaled": rescale_bertscore(scores.get("BERTScore_F1")),
           **rouge(ids, preds, "val"), **output_stats(preds, cfg.max_decode_len)}
    return {f"{prefix}{m}": row.get(m) for m in DECODE_METRICS}


def selected_ckpt(cfg):
    return "best.pt" if cfg.early_stop_metric == "val_loss" else f"best_{cfg.early_stop_metric[4:]}.pt"


def run_one(cfg, run_dir, resources, bertscore, delete_ckpts):
    from train import run_training

    t0 = time.time()
    run_dir.mkdir(parents=True, exist_ok=True)       # an interrupted run is simply redone
    stdout = open(run_dir / "train_stdout.txt", "w")

    def log(s):
        print(s, flush=True)
        stdout.write(s + "\n")
        stdout.flush()

    train_df, val_df, src_vocab, tgt_vocab, glove = resources
    try:
        summary = run_training(cfg, run_dir, resources, log=log)
    finally:
        stdout.close()
    train_minutes = (time.time() - t0) / 60
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    dec_res = (src_vocab, tgt_vocab, glove)
    result = dict(summary)
    sel = selected_ckpt(cfg)
    result.update(score_checkpoint(run_dir, sel, "sel_beam3_", dec_res, val_df, bertscore))
    same = summary["selected_epoch"] == summary["best_epoch"]
    result["sel_same_as_loss"] = same
    if same:
        result.update({f"loss_beam3_{m}": result[f"sel_beam3_{m}"] for m in DECODE_METRICS})
    else:
        result.update(score_checkpoint(run_dir, "best.pt", "loss_beam3_", dec_res, val_df, bertscore))
    result["train_minutes"] = round(train_minutes, 1)
    result["total_minutes"] = round((time.time() - t0) / 60, 1)

    if delete_ckpts:
        for name in {"best.pt", sel}:
            (run_dir / name).unlink(missing_ok=True)
    return result


def write_result(run_dir, row):
    tmp = run_dir / "result.json.tmp"
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(run_dir / "result.json")      # atomic: result.json is either complete or absent


def append_row(row):
    new_file = not RESULTS_CSV.exists()
    if not new_file:
        with open(RESULTS_CSV) as f:
            header = next(csv.reader(f), None)
        if header != COLUMNS:
            raise SystemExit(f"{RESULTS_CSV} has a different header; the columns changed. "
                             "Move it aside before running with the new code.")
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k) for k in COLUMNS})


def recorded_run_ids():
    if not RESULTS_CSV.exists():
        return set()
    with open(RESULTS_CSV) as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="path to a sweep spec JSON")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and their status only")
    ap.add_argument("--smoke", action="store_true",
                    help="first config, first seed, 1 epoch, into sweeps/_smoke/; not added to results.csv")
    ap.add_argument("--delete-ckpts", action="store_true",
                    help="delete the checkpoints after scoring (default: keep them)")
    ap.add_argument("--no-bertscore", action="store_true", help="skip BERTScore (faster; for checks only)")
    ap.add_argument("--only", nargs="*", help="run only these config names")
    ap.add_argument("--results", default=None,
                    help="results CSV to append to (default BiLSTM/sweeps/results.csv)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)   # internal: run one job in this process
    args = ap.parse_args()
    if args.results:
        global RESULTS_CSV
        RESULTS_CSV = Path(args.results).resolve()

    import os
    spec = load_spec(Path(args.spec).resolve())     # resolve before changing directory
    os.chdir(REPO_ROOT)
    phase = spec["phase"]

    jobs = []
    for conf in spec["configs"]:
        if args.only and conf["name"] not in args.only:
            continue
        for seed in conf.get("seeds", spec["seeds"]):       # a config may list its own seeds
            run_name = f"{conf['name']}_s{seed}"
            cfg = make_config(spec, conf, seed, run_name)
            jobs.append((f"{phase}/{run_name}", conf["name"], seed, cfg, SWEEPS / phase / run_name))
    if args.smoke:
        run_id, name, seed, cfg, _ = jobs[0]
        cfg.max_epochs = 1
        jobs = [(f"_smoke/{phase}_{cfg.run_name}", name, seed, cfg,
                 SWEEPS / "_smoke" / f"{phase}_{cfg.run_name}")]
        (jobs[0][4] / "result.json").unlink(missing_ok=True)

    if args.one:
        run_child(args, phase, [j for j in jobs if j[0] == args.one])
        return

    # Rows whose result.json exists but whose results.csv line was lost (stopped in between).
    recorded = recorded_run_ids()
    if not args.smoke and not args.dry_run:
        for run_id, *_, run_dir in jobs:
            if (run_dir / "result.json").exists() and run_id not in recorded:
                append_row(json.loads((run_dir / "result.json").read_text()))
                recorded.add(run_id)

    todo = [j for j in jobs if not (j[4] / "result.json").exists()]
    log_line(f"spec {args.spec}: {len(jobs)} runs, {len(jobs) - len(todo)} already finished, "
             f"{len(todo)} to do" + (" (SMOKE TEST)" if args.smoke else ""))
    if args.dry_run:
        for run_id, *_, run_dir in jobs:
            print(f"  {'done' if (run_dir / 'result.json').exists() else 'todo'}  {run_id}")
        return
    if not todo:
        return

    # Each run trains in a fresh Python process: whatever the MPS backend accumulates dies with the
    # run, and if the system kills one run (e.g. out of memory) the sweep goes on with the next.
    passthrough = [f for f, on in (("--smoke", args.smoke), ("--no-bertscore", args.no_bertscore),
                                   ("--delete-ckpts", args.delete_ckpts)) if on]
    if args.results:
        passthrough += ["--results", str(RESULTS_CSV)]
    failed, durations = [], []
    for k, (run_id, name, seed, cfg, run_dir) in enumerate(todo, 1):
        log_line(f"[{k}/{len(todo)}] start {run_id}")
        t0 = time.time()
        try:
            code = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                   str(Path(args.spec).resolve()), "--one", run_id, *passthrough],
                                  cwd=REPO_ROOT).returncode
        except KeyboardInterrupt:
            log_line(f"stopped by user during {run_id}; rerun the same command to resume")
            raise
        if code != 0 or not (run_dir / "result.json").exists():
            why = f"exit code {code}" + (", see error.txt" if (run_dir / "error.txt").exists()
                                         else " (killed from outside, e.g. out of memory?)")
            log_line(f"[{k}/{len(todo)}] FAILED {run_id} ({why})")
            failed.append(run_id)
            continue
        result = json.loads((run_dir / "result.json").read_text())
        durations.append(time.time() - t0)
        eta = (len(todo) - k) * sum(durations) / len(durations) / 60
        log_line(f"[{k}/{len(todo)}] done  {run_id} in {durations[-1] / 60:.1f} min | "
                 f"selected epoch {result['selected_epoch']} ({result['early_stop_metric']}) | "
                 f"beam3 BERTScore {result['sel_beam3_BERTScore_F1']} chrF {result['sel_beam3_chrF']} | "
                 f"ETA {eta:.0f} min")

    log_line(f"finished {args.spec}: {len(todo) - len(failed)} ok, {len(failed)} failed"
             + (f": {failed} (rerun the same command to retry them)" if failed else ""))


def run_child(args, phase, jobs):
    """Train and score exactly one job in this process (called by the parent sweep)."""
    from train import load_resources
    (run_id, name, seed, cfg, run_dir), = jobs
    resources = load_resources()
    try:
        result = run_one(cfg, run_dir, resources, not args.no_bertscore, args.delete_ckpts)
    except KeyboardInterrupt:
        raise
    except Exception:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        sys.exit(1)
    row = {"run_id": run_id, "phase": phase, "name": name, "seed": seed,
           "finished_at": datetime.now().isoformat(timespec="seconds"), **result,
           **{f"cfg_{k}": v for k, v in vars(cfg).items()}}
    write_result(run_dir, row)
    if not args.smoke:
        append_row(row)
    (run_dir / "error.txt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
