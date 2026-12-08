"""
Decode a Block B run (Tikul's GRU port). Run from rnn_seq2seq/:

    python comparison/gru/decode_gru.py --run comparison/gru/runs/G1_gru256_copy --ckpt best_bertscore \
        --split test --final --mode D2 --out comparison/preds/G1/test_best_bertscore_D2.csv

Modes. D2 / D2u / D2r use the shared decoder comparison/common/d2.py
(d2_beam_raw: the same beam search as every other model); own uses his beam_raw:
  D2   beam 10, length penalty 0.6 (score / len^0.6), max 25, no minimum length, shared repeat block
       (word pair + word just produced in any casing), no <UNK> replacement
  D2u  D2 + <UNK> -> most-attended article word (shared to_words rule)
  D2r  beam 10, length penalty 0.6, no blocking, no <UNK> replacement
  own  his final setting: beam 3, length penalty 1.0, his banned(), minimum length 3, his to_text (UNK replace on)
<PAD>/<SOS> are never produced (shared decoder and his NEVER list: his pointer distribution puts the
attention on the article's <EOS> onto <PAD>). D2/D2u/D2r also write <csv>.npz: per output word attention argmax, attention
entropy, p_gen and copy share (copy runs).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gru_model as g  # noqa: E402

MODES = {"D2": (True, False), "D2u": (True, True), "D2r": (False, False)}


def load_run(run_dir, ckpt_name):
    cfg = json.loads((run_dir / "config.json").read_text())["config"]
    emb_scale = cfg["emb_scale"] if cfg["emb_scale"] == "auto" else float(cfg["emb_scale"])
    encoder, decoder, _ = g.build(cfg["units"], cfg["copy_mechanism"], emb_scale)
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    ckpt = tf.train.Checkpoint(encoder=encoder, decoder=decoder, epoch=epoch_var)
    path = tf.train.latest_checkpoint(str(run_dir / ckpt_name))
    if path is None:
        raise FileNotFoundError(f"no checkpoint in {run_dir / ckpt_name}")
    ckpt.restore(path).expect_partial()
    print(f"Loaded {path} (epoch {int(epoch_var.numpy())})")
    return encoder, decoder, int(epoch_var.numpy())


def save_npz(path, df, raw, n_rep):
    cut = [ids.index(g.EOS) if g.EOS in ids else len(ids) for ids, *_ in raw]
    obj = lambda xs: np.array(list(xs) + [None], dtype=object)[:-1]   # noqa: E731
    np.savez(str(path) + ".npz", id=np.array(df["id"]),
             ids=obj(r[0][:k] for r, k in zip(raw, cut)),
             attn_argmax=obj(np.array(r[1][:k]) for r, k in zip(raw, cut)),
             attn_entropy=obj(np.array([e[0] for e in r[2][:k]]) for r, k in zip(raw, cut)),
             p_gen=obj(np.array([e[1] for e in r[2][:k]]) for r, k in zip(raw, cut)),
             copy_share=obj(np.array([e[2] for e in r[2][:k]]) for r, k in zip(raw, cut)),
             n_unk_replaced=n_rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best_bertscore", choices=["best_loss", "best_bertscore"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--mode", required=True, choices=["D2", "D2u", "D2r", "own"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke tests: first n rows (0 = all)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to decode the test split without --final.")

    os.chdir(g.FT_DIR)
    run_dir = Path(args.run) if Path(args.run).is_absolute() else g.FT_DIR / args.run
    encoder, decoder, epoch = load_run(run_dir, args.ckpt)
    df = g.val_df if args.split == "val" else g.test_df
    if args.max_rows:
        df = df.iloc[:args.max_rows]
    texts = df["content_clean"].tolist()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.mode == "own":
        raw = [g.beam_raw(encoder, decoder, t, 3, 1.0, rule="his", min_len=3) for t in texts]
        preds, n_rep = g.to_text(raw, texts, unk_replace=True), 0
    else:
        block, unk = MODES[args.mode]
        raw = [g.d2_beam_raw(encoder, decoder, t, 10, 0.6, block=block, record=True) for t in texts]
        preds, n_rep = g.raw_to_words(raw, texts, unk)
        save_npz(out, df, raw, n_rep)
    pd.DataFrame({"id": df["id"], "prediction": preds}).to_csv(out, index=False)
    n_unk = sum(p.split().count("<UNK>") for p in preds)
    print(f"Wrote {out} ({len(preds)} rows, epoch {epoch}, {n_unk} <UNK> left, {n_rep} replaced, "
          f"{sum(p == '' for p in preds)} empty, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
