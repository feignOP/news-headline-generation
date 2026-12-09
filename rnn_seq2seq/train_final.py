"""
Train the final model from scratch: the BiLSTM pointer-generator, then its coverage fine-tune.
Run from rnn_seq2seq/ (needs embeddings/team_*_ft300.npy: python scripts/download_assets.py,
or build them with scripts/build_fasttext_matrices.py):

    python train_final.py                    # seeds 42, 43, 44
    python train_final.py --seeds 42 --device cuda
    python train_final.py --data 86k --seeds 42    # the 86k split (needs data_big/, vocab_big/, big_* matrices)

Recipe: the tuned BiLSTM (BiLSTM/sweeps/E2/.../config.json: BiLSTM 256x2 encoder, 2-layer LSTM
decoder, Bahdanau attention, frozen FastText x13, Adam 3e-3, label smoothing 0.3, early stopping
on val BERTScore) with the pointer switched on; then 2 epochs with coverage (lambda 1) starting
from each pointer model's best-BERTScore checkpoint. Runs go to BiLSTM_pointer/runs/<name>/;
a finished run gets a DONE file and is skipped on the next call.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECIPE = ROOT / "BiLSTM/sweeps/E2/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42/config.json"
OUT = ROOT / "BiLSTM_pointer/runs"


def train(name, seed, device, extra, env=None):
    if (OUT / name / "DONE").exists():
        print(f"skip {name} (done)")
        return
    recipe = json.loads(RECIPE.read_text())
    sets = [a for k, v in recipe.items() if k not in ("run_name", "seed", "device", "encoder_type")
            for a in ("--set", f"{k}={json.dumps(v)}")]
    cmd = [sys.executable, "BiLSTM_pointer/train.py", "--device", device, "--seed", str(seed),
           "--run-name", name, "--out-root", str(OUT), *sets, "--set", "pointer=true", *extra]
    print("start", name, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    (OUT / name / "DONE").touch()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--data", choices=["8k", "86k"], default="8k")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag, env, data_set = "", None, []
    if args.data == "86k":
        tag, env, data_set = "big_", {**os.environ, "FT_DATASET": "big"}, ["--set", 'embedding_set="big"']
    for s in args.seeds:
        train(f"ptr_{tag}s{s}", s, args.device, data_set, env)
    for s in args.seeds:
        train(f"cov_{tag}s{s}", s, args.device, data_set + ["--set", "coverage=true", "--set", "cov_lambda=1.0",
                                                           "--set", "max_epochs=2", "--set",
                                                           f"init_ckpt=BiLSTM_pointer/runs/ptr_{tag}s{s}/best_bertscore.pt"], env)


if __name__ == "__main__":
    main()
