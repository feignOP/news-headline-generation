"""
Download the trained BiLSTM pointer-generator (with coverage) and the FastText embedding
matrices it was built on from the Hugging Face Hub, into the folders the code expects:

    embeddings/team_src_ft300.npy, embeddings/team_tgt_ft300.npy
    BiLSTM_pointer/runs/cov_s42/config.json, BiLSTM_pointer/runs/cov_s42/best_bertscore.pt

Run from rnn_seq2seq/:   python scripts/download_assets.py [--repo <user>/<model-repo>]
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="feignOP/news-headline-bilstm-pointer")
    args = ap.parse_args()
    snapshot_download(repo_id=args.repo, local_dir=ROOT,
                      allow_patterns=["embeddings/*.npy", "BiLSTM_pointer/runs/cov_s42/*"])
    print(f"done: files from {args.repo} are in {ROOT}")


if __name__ == "__main__":
    main()
