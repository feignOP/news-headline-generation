"""
The whole Flan-T5 study, one step after another, with plain Python (one GPU is enough;
about 4 GPU-hours on an NVIDIA L40S). Run from flan_t5/:

    python run_all.py                 # everything: screening, finalists, decoding choice, test
    python run_all.py --from finals   # skip the screening and start at the finalists
    python run_all.py --dry-run       # print the commands only

Steps:
  screen    12 screening runs (prompting for 3 sizes, 4 full fine-tuning and 5 LoRA settings)
  heads     hidden-state cache for Flan-T5-base, the 28-run head grid, then head ranking
  finals    the 4 finalists in configs/finalists.json (seed 42)
  decode    greedy vs beam 4 on validation for every finalist
  test      one test pass per finalist, then the result tables, figures and examples
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["screen", "heads", "finals", "decode", "test"]


def commands(step, cache, seed):
    py = [sys.executable]
    if step == "screen":
        return [py + shlex.split(j["args"]) for j in json.loads((ROOT / "configs/wave1.json").read_text())]
    if step == "heads":
        grid = json.loads((ROOT / "configs/head_grid.json").read_text())
        return ([py + ["head/cache_states.py", "--model", "base", "--out", cache]]
                + [py + ["head/train_head.py", "--cache", cache] + shlex.split(a) for a in grid]
                + [py + ["head/finish_head.py", "--cache", cache]])
    if step == "finals":
        return [py + shlex.split(f["args"].format(cache=cache, seed=seed))
                for f in json.loads((ROOT / "configs/finalists.json").read_text())]
    if step == "decode":
        return [py + ["final/run_finals.py", "val"]]
    return [py + ["final/run_finals.py", "test"], py + ["final/collect.py"],
            py + ["final/figures.py"], py + ["final/examples.py"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STEPS, default="screen")
    ap.add_argument("--only", choices=STEPS, help="run just this step")
    ap.add_argument("--cache", default=str(ROOT / "cache/base"), help="folder for the head-only hidden-state cache")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    steps = [args.only] if args.only else STEPS[STEPS.index(args.start):]
    (ROOT / "runs/final").mkdir(parents=True, exist_ok=True)
    for step in steps:
        for cmd in commands(step, args.cache, args.seed):
            print(f"[{step}] {' '.join(cmd[1:])}", flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
