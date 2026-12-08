"""
Train Tikul's GRU with his training loop (notebook cell 13):
Adam 1e-3, global_clipnorm 1.0, label smoothing 0.1, batch 64, dropout 0.3, LR halved after 2 epochs without
val-loss improvement from epoch 6 (min 1e-4), all max_epochs run (no early stop).
COMPARISON additions:
  - best_loss/       his best checkpoint (val loss improved by > 1e-4)
  - best_bertscore/  from epoch --bertscore-from (5): greedy val decode (no blocking, no minimum length,
                     no UNK replacement), CSV scored with shared/evaluate.py in a subprocess (--scorer-python)
  - log.csv, config.json (every setting + trainable/frozen counts), result.json
Run from rnn_seq2seq/:
    python comparison/gru/train_gru.py --run-name G0_gru256_copy_ft831 --units 256 --copy --emb-scale auto
    python comparison/gru/train_gru.py --run-name _smoke --max-rows 512 --max-epochs 1 --bertscore-from 1
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gru_model as g  # noqa: E402


def score_val(csv_path, scorer_python):
    subprocess.run([scorer_python, "shared/evaluate.py", str(csv_path), "--split", "val"],
                   check=True, cwd=g.FT_DIR, stdout=subprocess.DEVNULL)
    return json.loads(Path(csv_path).with_suffix(".scores.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--units", type=int, default=256, choices=[256, 512])
    ap.add_argument("--copy", dest="copy", action="store_true", default=True)
    ap.add_argument("--no-copy", dest="copy", action="store_false")
    ap.add_argument("--emb-scale", default="auto", help='"auto" (his x8.31) or a number')
    ap.add_argument("--max-epochs", type=int, default=g.CONFIG["max_epochs"])
    ap.add_argument("--max-rows", type=int, default=0, help="smoke tests: first n train rows (0 = all)")
    ap.add_argument("--bertscore-from", type=int, default=5)
    ap.add_argument("--out-root", default="comparison/gru/runs")
    ap.add_argument("--scorer-python", default="env/bin/python")
    args = ap.parse_args()
    emb_scale = args.emb_scale if args.emb_scale == "auto" else float(args.emb_scale)

    os.chdir(g.FT_DIR)
    g.set_seeds()
    run_dir = g.FT_DIR / args.out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_df = g.train_df.iloc[:args.max_rows] if args.max_rows else g.train_df
    X_train, Yin_train, Yout_train = g.make_arrays(train_df)
    X_val, Yin_val, Yout_val = g.make_arrays(g.val_df)
    encoder, decoder, scale = g.build(args.units, args.copy, emb_scale)
    n_train, n_frozen = g.param_counts(encoder, decoder)

    train_ds = g.make_dataset(X_train, Yin_train, Yout_train, shuffle=True)
    val_ds = g.make_dataset(X_val, Yin_val, Yout_val, shuffle=False)
    optimizer = tf.keras.optimizers.Adam(learning_rate=g.CONFIG["learning_rate"], global_clipnorm=g.CONFIG["clipnorm"])
    train_step, eval_step, VARIABLES = g.make_steps(encoder, decoder, optimizer, Yin_train.shape[1])

    optimizer.build(VARIABLES)
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    best_val_var = tf.Variable(np.inf, dtype=tf.float32, trainable=False)
    wait_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    bert_var = tf.Variable(-np.inf, dtype=tf.float32, trainable=False)
    ckpt = tf.train.Checkpoint(encoder=encoder, decoder=decoder, optimizer=optimizer,
                               epoch=epoch_var, best_val=best_val_var, wait=wait_var, best_bert=bert_var)
    best_manager = tf.train.CheckpointManager(ckpt, str(run_dir / "best_loss"), max_to_keep=1)
    bert_manager = tf.train.CheckpointManager(ckpt, str(run_dir / "best_bertscore"), max_to_keep=1)

    settings = {**g.CONFIG, "units": args.units, "copy_mechanism": args.copy, "emb_scale": args.emb_scale,
                "emb_scale_value": scale, "max_epochs": args.max_epochs}
    config = {"run_name": args.run_name, "block": "B", "config": settings, "max_rows": args.max_rows,
              "bertscore_from": args.bertscore_from, "seed": g.SEED, "tensorflow": tf.__version__,
              "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
              "trainable_params": n_train, "frozen_params": n_frozen}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Run {args.run_name}: units {args.units}, copy {args.copy}, emb scale x{scale:.2f}, "
          f"trainable {n_train:,}, frozen {n_frozen:,}, GPUs {config['gpus']}", flush=True)

    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr",
                                "val_chrf_greedy", "val_bertscore_greedy", "seconds", "metric_seconds"])
    val_texts = g.val_df["content_clean"].tolist()
    best_bert_epoch = 0
    for epoch in range(int(epoch_var.numpy()), args.max_epochs):
        t0 = time.time()
        tr_loss, tr_acc = g.run_epoch(train_ds, train_step)
        va_loss, va_acc = g.run_epoch(val_ds, eval_step)
        if not (np.isfinite(tr_loss) and np.isfinite(va_loss)):
            raise ValueError("Non-finite loss - training stopped")
        secs = time.time() - t0
        lr_now = float(optimizer.learning_rate.numpy())
        epoch_var.assign(epoch + 1)
        if va_loss < float(best_val_var.numpy()) - 1e-4:
            best_val_var.assign(va_loss); wait_var.assign(0)  # noqa: E702
            best_manager.save(checkpoint_number=epoch + 1)
            note = "<- best"
        else:
            wait_var.assign_add(1)
            note = f"(no improvement {int(wait_var.numpy())})"
            if int(wait_var.numpy()) >= g.CONFIG["lr_patience"] and epoch + 1 >= 6 and lr_now > g.CONFIG["min_lr"]:
                optimizer.learning_rate = max(lr_now / 2, g.CONFIG["min_lr"]); wait_var.assign(0)  # noqa: E702
                note += f" -> learning rate {max(lr_now / 2, g.CONFIG['min_lr']):.1e}"
        chrf = bert = msecs = ""
        if epoch + 1 >= args.bertscore_from:
            t1 = time.time()
            raw = g.greedy_raw(encoder, decoder, val_texts, rule="none", min_len=0)
            preds, _ = g.raw_to_words(raw, val_texts, unk_replace=False)
            path = run_dir / "val_greedy_latest.csv"
            pd.DataFrame({"id": g.val_df["id"], "prediction": preds}).to_csv(path, index=False)
            s = score_val(path, args.scorer_python)
            chrf, bert = s["chrF"], s["BERTScore_F1"]
            msecs = f"{time.time() - t1:.1f}"
            if bert > float(bert_var.numpy()):
                bert_var.assign(bert)
                bert_manager.save(checkpoint_number=epoch + 1)
                best_bert_epoch = epoch + 1
                note += " <- best BERTScore"
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{tr_loss:.4f}", f"{va_loss:.4f}", f"{tr_acc:.2f}", f"{va_acc:.2f}",
                                    f"{lr_now:g}", chrf, bert, f"{secs:.1f}", msecs])
        print(f"Epoch {epoch + 1:2d}/{args.max_epochs} | train loss {tr_loss:.4f} acc {tr_acc:5.2f}% | "
              f"val loss {va_loss:.4f} acc {va_acc:5.2f}% | lr {lr_now:.1e} | {secs:5.1f}s"
              + (f" | chrF {chrf} BERTScore {bert}" if bert != "" else "") + f"  {note}", flush=True)

    log = pd.read_csv(log_path)
    result = {"best_loss_epoch": int(log.val_loss.idxmin()) + 1, "best_val_loss": float(log.val_loss.min()),
              "best_bertscore_epoch": best_bert_epoch,
              "best_val_bertscore_greedy": float(bert_var.numpy()) if best_bert_epoch else None,
              "epochs_run": len(log), "trainable_params": n_train, "frozen_params": n_frozen}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
