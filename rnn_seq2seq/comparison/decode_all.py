"""
Every decode for one run, written to comparison/preds/<ID>/:
  val and test x {best, best_bertscore} x {D2, D2u}, + best_bertscore D2r (val, test), + G0/R0: best own.
Calls the block's decoder with this interpreter (torch env for A and C, TF env for B). Skips files that exist.
Run from rnn_seq2seq/:   python comparison/decode_all.py --id A1
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comparison"))
from runs import RUNS  # noqa: E402

ARCH_FLAGS = {"D2": ["--beam", "10", "--length-penalty", "0.6", "--block-repeat", "--block-adjacent"],
              "D2u": ["--beam", "10", "--length-penalty", "0.6", "--block-repeat", "--block-adjacent", "--unk-replace"],
              "D2r": ["--beam", "10", "--length-penalty", "0.6"]}


def jobs(rid):
    out = []
    for split in ("val", "test"):
        for ck in ("best", "best_bertscore"):
            for mode in ("D2", "D2u"):
                out.append((split, ck, mode))
        out.append((split, "best_bertscore", "D2r"))
        if rid in ("G0", "R0"):
            out.append((split, "best", "own"))
    return out


def command(rid, split, ck, mode, out):
    block, run = RUNS[rid][:2]
    if block == "A":
        return ["comparison/arch/decode.py", "--run", run, "--ckpt", f"{ck}.pt", "--split", split, "--final",
                "--device", "cpu", "--out", str(out)] + ARCH_FLAGS[mode]
    if block == "B":
        return ["comparison/gru/decode_gru.py", "--run", run, "--ckpt", "best_loss" if ck == "best" else ck,
                "--split", split, "--final", "--mode", mode, "--out", str(out)]
    return ["comparison/rnn/decode_rnn.py", "--run", run, "--ckpt", f"{ck}.pt", "--split", split, "--final",
            "--mode", mode, "--device", "cpu", "--out", str(out)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, choices=list(RUNS))
    a = ap.parse_args()
    for split, ck, mode in jobs(a.id):
        out = ROOT / "comparison/preds" / a.id / f"{split}_{ck}_{mode}.csv"
        if out.exists():
            print(f"skip {out.name} (exists)")
            continue
        print(f"== {a.id} {split} {ck} {mode}", flush=True)
        subprocess.run([sys.executable] + command(a.id, split, ck, mode, out), check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
