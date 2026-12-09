"""
Download a trained BiLSTM pointer-generator (with coverage) and the FastText embedding matrices
it was built on from the Hugging Face Hub, into the folders the code expects.

    --model 86k (default)  trained on 86,312 articles   feignOP/news-headline-bilstm-pointer
                           embeddings/big_*_ft300.npy, BiLSTM_pointer/runs/cov_big_s42/
    --model 8k             trained on the shared 8,000  feignOP/news-headline-bilstm-pointer-8k
                           embeddings/team_*_ft300.npy, BiLSTM_pointer/runs/cov_s42/

Run from rnn_seq2seq/:   python scripts/download_assets.py [--model 86k|8k]
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"86k": ("feignOP/news-headline-bilstm-pointer", "cov_big_s42"),
          "8k": ("feignOP/news-headline-bilstm-pointer-8k", "cov_s42")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="86k")
    args = ap.parse_args()
    repo, run = MODELS[args.model]
    snapshot_download(repo_id=repo, local_dir=ROOT,
                      allow_patterns=["embeddings/*.npy", f"BiLSTM_pointer/runs/{run}/*.json",
                                      f"BiLSTM_pointer/runs/{run}/*.pt"])
    print(f"done: {args.model} model from {repo} is in {ROOT}")


if __name__ == "__main__":
    main()
