"""
Train Ihina's M4 (1-layer RNN encoder, 2-layer RNN decoder) with her TRAIN_CONFIG (notebook cell 39):
Adam 1e-3, batch 64, hidden 256, dropout 0.3, clip 1.0, teacher forcing 1.0, frozen FastText,
summed cross-entropy / tokens. Comparison changes:
  - all max_epochs run (her patience-5 stop is off), so both checkpoints are found
  - best.pt          lowest val loss (her best_checkpoint.pt rule)
  - best_bertscore.pt highest greedy val BERTScore F1, from epoch 5 on: her greedy generate(), no UNK
                      replacement, no blocking, CSV scored by shared/evaluate.py in a subprocess
  - log.csv, config.json (every setting + trainable/frozen parameter counts)
  - flags --emb-scale, --attention, --run-name, --max-rows, --max-epochs

Run from rnn_seq2seq/:
    python comparison/rnn/train_rnn.py --run-name R0_m4
    python comparison/rnn/train_rnn.py --run-name R3_m4_x13_bahdanau --emb-scale 13 --attention bahdanau
    python comparison/rnn/train_rnn.py --run-name _smoke --max-rows 512 --max-epochs 1 --bertscore-from 1
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rnn_model import (REPO_ROOT, PAD_IDX, EOS_IDX, SOS_IDX, MODEL_CONFIGS, sp,  # noqa: E402
                       build_model, count_params, set_seed)

# notebook cell 39 (PERSISTENT_* Drive paths removed)
TRAIN_CONFIG = {
    "batch_size": 64,
    "learning_rate": 0.001,
    "max_epochs": 30,
    "patience": 5,              # COMPARISON: not used (all epochs run)
    "gradient_clip": 1.0,
    "teacher_forcing_ratio": 1.0,
    "hidden_dim": 256,
    "dropout": 0.3,
    "freeze_embeddings": True,
    "max_new_tokens": 25,
    "seed": 42
}


# ---- notebook cell 39: train_one_epoch (tqdm progress bar removed)
def train_one_epoch(model, loader, optimizer, criterion, device, teacher_forcing_ratio=1.0,
                    gradient_clip=1.0):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    gradient_norms = []
    start_time = time.perf_counter()
    for src, lengths, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)
        lengths = lengths.cpu()
        targets = tgt[:, 1:]
        mask = targets != PAD_IDX
        valid_tokens = mask.sum().item()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(src, lengths, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
        loss_sum = criterion(logits.reshape(-1, model.tgt_vocab_size), targets.reshape(-1))
        loss = loss_sum / valid_tokens
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip,
                                                 error_if_nonfinite=True)
        gradient_norms.append(gradient_norm.item())
        optimizer.step()
        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            correct = ((predictions == targets) & mask).sum().item()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens
        total_correct += correct
        del logits, loss, loss_sum, predictions
    epoch_loss = total_loss / total_tokens
    return {
        "loss": epoch_loss,
        "accuracy": 100 * total_correct / total_tokens,
        "perplexity": math.exp(epoch_loss),
        "mean_gradient_norm": float(np.mean(gradient_norms)),
        "time_seconds": time.perf_counter() - start_time,
    }


# ---- notebook cell 39: validate_one_epoch (tqdm removed)
@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    start_time = time.perf_counter()
    for src, lengths, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)
        lengths = lengths.cpu()
        targets = tgt[:, 1:]
        mask = targets != PAD_IDX
        logits, _ = model(src, lengths, tgt, teacher_forcing_ratio=1.0)
        loss_sum = criterion(logits.reshape(-1, model.tgt_vocab_size), targets.reshape(-1))
        if not torch.isfinite(loss_sum):
            raise RuntimeError("Non-finite validation loss.")
        predictions = logits.argmax(dim=-1)
        total_loss += loss_sum.item()
        total_tokens += mask.sum().item()
        total_correct += ((predictions == targets) & mask).sum().item()
    validation_loss = total_loss / total_tokens
    return {"loss": validation_loss, "accuracy": 100 * total_correct / total_tokens,
            "perplexity": math.exp(validation_loss),
            "time_seconds": time.perf_counter() - start_time}


# ---- notebook cell 59: process_generated_sequence (prediction text only)
def ids_to_text(token_ids, tgt_idx2word):
    words = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id == EOS_IDX:
            break
        if token_id in (PAD_IDX, SOS_IDX):
            continue
        words.append(tgt_idx2word.get(token_id, "<UNK>"))
    return " ".join(words)


@torch.no_grad()
def greedy_predictions(model, df, sv, tv, device, max_new_tokens=25, batch_size=64):
    """Her generate() (greedy, PAD/SOS excluded) over df in order; no UNK replacement, no blocking."""
    idx2word = {i: w for w, i in tv.items()}
    loader = DataLoader(sp.HeadlineDataset(df, sv, tv), batch_size=batch_size, shuffle=False,
                        collate_fn=sp.collate_fn)
    preds = []
    for src, lengths, _ in loader:
        ids, _ = model.generate(src.to(device), lengths, max_new_tokens=max_new_tokens)
        preds += [ids_to_text(row, idx2word) for row in ids.tolist()]
    return preds


def score_val(csv_path, scorer_python):
    """shared/evaluate.py on a val predictions CSV, in a subprocess. Returns its JSON."""
    subprocess.run([scorer_python, "shared/evaluate.py", str(csv_path), "--split", "val"],
                   check=True, cwd=REPO_ROOT, stdout=subprocess.DEVNULL)
    return json.loads(Path(csv_path).with_suffix(".scores.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--emb-scale", type=float, default=1.0)
    ap.add_argument("--attention", default="scaled", choices=["none", "unscaled", "scaled", "bahdanau"])
    ap.add_argument("--decoder-layers", type=int, default=MODEL_CONFIGS["M4"]["decoder_layers"])
    ap.add_argument("--max-epochs", type=int, default=TRAIN_CONFIG["max_epochs"])
    ap.add_argument("--max-rows", type=int, default=0, help="smoke tests: first n train rows (0 = all)")
    ap.add_argument("--bertscore-from", type=int, default=5, help="first epoch scored for best_bertscore")
    ap.add_argument("--seed", type=int, default=TRAIN_CONFIG["seed"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--out-root", default="comparison/rnn/runs")
    ap.add_argument("--scorer-python", default="env/bin/python")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    device = torch.device(args.device if args.device != "auto" else
                          "cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    run_dir = REPO_ROOT / args.out_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tc = {**TRAIN_CONFIG, "max_epochs": args.max_epochs, "seed": args.seed}

    train_df, val_df, _ = sp.load_datasets()
    if args.max_rows:
        train_df = train_df.iloc[:args.max_rows]
    sv, tv = sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json")

    # notebook order: build_model (sets the seed), then create_dataloaders
    model = build_model(attention_type=args.attention, decoder_layers=args.decoder_layers,
                        hidden_dim=tc["hidden_dim"], dropout=tc["dropout"],
                        freeze_embeddings=tc["freeze_embeddings"], seed=tc["seed"],
                        emb_scale=args.emb_scale, device=device)
    gen = torch.Generator()
    gen.manual_seed(tc["seed"])
    train_loader = DataLoader(sp.HeadlineDataset(train_df, sv, tv), batch_size=tc["batch_size"],
                              shuffle=True, collate_fn=sp.collate_fn, drop_last=False, num_workers=0,
                              generator=gen)
    val_loader = DataLoader(sp.HeadlineDataset(val_df, sv, tv), batch_size=tc["batch_size"],
                            shuffle=False, collate_fn=sp.collate_fn)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=tc["learning_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")

    trainable, frozen = count_params(model)
    config = {"run_name": args.run_name, "block": "C", "model": "M4", "attention_type": args.attention,
              "decoder_layers": args.decoder_layers, "encoder_layers": 1, "emb_scale": args.emb_scale,
              "train_config": tc, "early_stopping": "off (all epochs)", "bertscore_from": args.bertscore_from,
              "max_rows": args.max_rows, "device": str(device), "trainable_params": trainable,
              "frozen_params": frozen}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Run {args.run_name} on {device}: attention {args.attention}, emb_scale {args.emb_scale}, "
          f"trainable {trainable:,}, frozen {frozen:,}", flush=True)

    log_path = run_dir / "log.csv"
    cols = ["epoch", "train_loss", "val_loss", "val_acc", "lr", "val_chrf_greedy", "val_bertscore_greedy",
            "seconds", "metric_seconds"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(cols)
    best_loss, best_bert = float("inf"), float("-inf")
    best_loss_epoch = best_bert_epoch = 0
    for epoch in range(1, tc["max_epochs"] + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device,
                             tc["teacher_forcing_ratio"], tc["gradient_clip"])
        va = validate_one_epoch(model, val_loader, criterion, device)
        secs = tr["time_seconds"] + va["time_seconds"]
        marks = ""
        if va["loss"] < best_loss:
            best_loss, best_loss_epoch = va["loss"], epoch
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": va["loss"]},
                       run_dir / "best.pt")
            marks += "  * best loss"
        chrf = bert = ""
        msecs = ""
        if epoch >= args.bertscore_from:
            t1 = time.time()
            preds = greedy_predictions(model, val_df, sv, tv, device, tc["max_new_tokens"])
            path = run_dir / "val_greedy_latest.csv"
            pd.DataFrame({"id": val_df["id"], "prediction": preds}).to_csv(path, index=False)
            scores = score_val(path, args.scorer_python)
            chrf, bert = scores["chrF"], scores["BERTScore_F1"]
            msecs = f"{time.time() - t1:.1f}"
            if bert > best_bert:
                best_bert, best_bert_epoch = bert, epoch
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": va["loss"],
                            "val_bertscore": bert}, run_dir / "best_bertscore.pt")
                marks += "  * best bertscore"
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tr['loss']:.4f}", f"{va['loss']:.4f}", f"{va['accuracy']:.2f}",
                                    f"{tc['learning_rate']:g}", chrf, bert, f"{secs:.1f}", msecs])
        print(f"epoch {epoch:2d} | train {tr['loss']:.4f} | val {va['loss']:.4f} | acc {va['accuracy']:.2f}"
              f" | {secs:.1f}s" + (f" | chrF {chrf} | BERTScore {bert}" if bert != "" else "") + marks,
              flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    result = {"best_loss_epoch": best_loss_epoch, "best_val_loss": round(best_loss, 4),
              "best_bertscore_epoch": best_bert_epoch,
              "best_val_bertscore_greedy": best_bert if best_bert_epoch else None,
              "epochs_run": tc["max_epochs"], "trainable_params": trainable, "frozen_params": frozen}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
