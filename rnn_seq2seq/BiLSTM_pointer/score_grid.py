"""
Phase 5: score every val_preds_<tag>.csv with the shared evaluate.py (val split only).
Run from the repo root:

    python BiLSTM/score_grid.py

If a "_unk" file is byte-identical to its non-replaced twin (no <UNK> was replaced), its scores
are identical by definition: we copy the twin's scores and record "identical_to" instead of
running BERTScore again. Files that already have scores are skipped.
"""

import argparse
import filecmp
import json
import subprocess
import sys

from decode_grid import DEFAULT_RUNS
from model import REPO_ROOT

TAGS = ["greedy", "beam3", "beam5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    args = ap.parse_args()

    for run in args.runs:
        d = REPO_ROOT / "BiLSTM/runs" / run
        for base in TAGS:
            for tag in (base, f"{base}_unk"):
                preds = d / f"val_preds_{tag}.csv"
                scores = preds.with_suffix(".scores.json")
                if scores.exists():
                    print(f"{run} {tag}: already scored")
                    continue
                twin = d / f"val_preds_{base}.csv"
                twin_scores = twin.with_suffix(".scores.json")
                if tag != base and twin_scores.exists() and filecmp.cmp(preds, twin, shallow=False):
                    s = json.loads(twin_scores.read_text())
                    s["identical_to"] = twin.name
                    scores.write_text(json.dumps(s, indent=2))
                    print(f"{run} {tag}: identical to {twin.name}, scores copied")
                    continue
                print(f"{run} {tag}: evaluating ...", flush=True)
                subprocess.run([sys.executable, "shared/evaluate.py", str(preds), "--split", "val"],
                               cwd=REPO_ROOT, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"{run} {tag}: {json.loads(scores.read_text())}", flush=True)


if __name__ == "__main__":
    main()
