"""
Training curve and attention heatmap for a run. Run from the repo root:

    python BiLSTM/plots.py --run bilstm_ft300_s42 --val-index 0

Saves runs/<run>/curve.png and runs/<run>/attention_val<index>.png. Uses the val split only.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch


def plot_curve(run_dir):
    log = pd.read_csv(run_dir / "log.csv")
    best = log.loc[log.val_loss.idxmin()]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(log.epoch, log.train_loss, marker="o", ms=3, label="train loss (dropout on)")
    ax.plot(log.epoch, log.val_loss, marker="o", ms=3, label="val loss")
    ax.axvline(best.epoch, color="gray", ls="--", lw=1)
    ax.annotate(f"best: epoch {int(best.epoch)}\nval loss {best.val_loss:.3f}",
                (best.epoch, best.val_loss), xytext=(8, 15), textcoords="offset points", fontsize=8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy per token")
    ax.set_title(run_dir.name)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = run_dir / "curve.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


def plot_attention(model, cfg, src_vocab, tgt_vocab, row, device, out):
    from model import sp
    from decode import greedy_decode, ids_to_words

    src_ids = sp.encode_text(row["content_clean"], src_vocab)
    src = torch.tensor([src_ids], device=device)
    lengths = torch.tensor([len(src_ids)])
    ids, weights = greedy_decode(model, src, lengths, cfg.max_decode_len)

    idx2src = {i: w for w, i in src_vocab.items()}
    idx2tgt = {i: w for w, i in tgt_vocab.items()}
    pred = ids_to_words(ids[0].tolist(), idx2tgt) + ["<EOS>"]
    pred = pred[:ids.size(1)]                      # rows that hit max_len have no <EOS>
    w = weights[0, :len(pred)].cpu().numpy()       # (headline steps, source positions)
    src_words = [idx2src[i] for i in src_ids]

    fig, ax = plt.subplots(figsize=(max(8, 0.2 * len(src_words)), max(3, 0.35 * len(pred))))
    im = ax.imshow(w, aspect="auto", cmap="Greys", vmin=0)
    ax.set_xticks(range(len(src_words)))
    ax.set_xticklabels(src_words, rotation=90, fontsize=7)
    ax.set_yticks(range(len(pred)))
    ax.set_yticklabels(pred, fontsize=8)
    ax.set_xlabel("article (source)")
    ax.set_ylabel("generated headline")
    ax.set_title(f"val id {row['id']}  |  ref: {row['headline_clean']}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    print(f"  ref:  {row['headline_clean']}\n  pred: {' '.join(pred[:-1])}")
    # Top-attended source word for each generated word, for reading the heatmap in text.
    for t, word in enumerate(pred):
        j = int(w[t].argmax())
        print(f"    {word:<14} -> {src_words[j]:<14} ({w[t, j]:.2f})")


def main():
    from model import REPO_ROOT, sp
    from config import get_device
    from decode import load_run

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--val-index", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    device = get_device(args.device)
    run_dir = REPO_ROOT / "BiLSTM/runs" / args.run
    plot_curve(run_dir)

    model, cfg, src_vocab, tgt_vocab, _ = load_run(args.run, device)
    _, val_df, _ = sp.load_datasets()
    plot_attention(model, cfg, src_vocab, tgt_vocab, val_df.iloc[args.val_index], device,
                   run_dir / f"attention_val{args.val_index}.png")


if __name__ == "__main__":
    main()
