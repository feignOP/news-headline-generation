"""
Phase 2 overfit test (bug check). Run from the repo root:

    python BiLSTM/overfit.py                 # BiLSTM
    python BiLSTM/overfit.py --encoder lstm

A correct model with no dropout can memorize 100 examples. Train on train rows 0-99 until
train loss < 0.1 (cap 300 epochs), then greedy-decode them and compare with the references.
"""

import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from model import REPO_ROOT, build_model, sp
from config import Config, set_seed
from train import train_one_epoch
from decode import greedy_decode, ids_to_words

N_EXAMPLES = 100
TARGET_LOSS = 0.1
MAX_EPOCHS = 300
MIN_EXACT = 90          # "nearly exactly": at least 90 / 100 identical headlines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="bilstm", choices=["bilstm", "lstm"])
    ap.add_argument("--out-root", default="BiLSTM/runs",
                    help="parent folder for overfit_<encoder>/ (default BiLSTM/runs)")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    cfg = Config(encoder_type=args.encoder, dropout=0.0, run_name=f"overfit_{args.encoder}")
    set_seed(cfg.seed)
    device = torch.device("cpu")   # MPS vs CPU is timed in Phase 3

    train_df, _, _ = sp.load_datasets()
    src_vocab = sp.load_vocab("src_vocab.json")
    tgt_vocab = sp.load_vocab("tgt_vocab.json")
    glove = None
    tgt_idx2word = {i: w for w, i in tgt_vocab.items()}

    subset = train_df.iloc[:N_EXAMPLES].reset_index(drop=True)
    dataset = sp.HeadlineDataset(subset, src_vocab, tgt_vocab)
    train_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=sp.collate_fn,
                              generator=torch.Generator().manual_seed(cfg.seed))

    model, _ = build_model(cfg, src_vocab, tgt_vocab, glove)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    run_dir = REPO_ROOT / args.out_root / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    print(f"\n===== OVERFIT TEST: {args.encoder}, {N_EXAMPLES} examples, dropout 0 =====")
    log = []
    start = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device, cfg.clip_norm)
        log.append((epoch, loss))
        if epoch == 1 or epoch % 10 == 0 or loss < TARGET_LOSS:
            print(f"epoch {epoch:3d}  train loss {loss:.4f}  ({time.time() - start:.0f}s)")
        if loss < TARGET_LOSS:
            break

    with open(run_dir / "log.csv", "w", newline="") as f:
        csv.writer(f).writerows([("epoch", "train_loss"), *log])

    # Greedy-decode the same 100 examples, in order.
    eval_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                             collate_fn=sp.collate_fn)
    preds = []
    for src, src_lengths, _ in eval_loader:
        ids, _ = greedy_decode(model, src.to(device), src_lengths, cfg.max_decode_len)
        preds += [ids_to_words(row, tgt_idx2word) for row in ids.tolist()]
    refs = [h.split() for h in subset["headline_clean"]]

    exact = sum(p == r for p, r in zip(preds, refs))
    tok_correct = sum(sum(a == b for a, b in zip(p, r)) for p, r in zip(preds, refs))
    tok_total = sum(len(r) for r in refs)

    print("\n===== 5 DECODED EXAMPLES (greedy) =====")
    for i in range(5):
        mark = "same" if preds[i] == refs[i] else "DIFF"
        print(f"[{mark}] id {subset.iloc[i]['id']}")
        print(f"   true: {sp.detokenize(' '.join(refs[i]))}")
        print(f"   pred: {sp.detokenize(' '.join(preds[i]))}")
    mismatches = [i for i in range(N_EXAMPLES) if preds[i] != refs[i]]
    if mismatches:
        print("\n===== ALL MISMATCHES =====")
        for i in mismatches:
            print(f"id {subset.iloc[i]['id']}\n   true: {' '.join(refs[i])}\n   pred: {' '.join(preds[i])}")

    print("\n===== RESULT =====")
    print(f"epochs: {epoch}, final train loss: {loss:.4f}")
    print(f"exact matches: {exact}/{N_EXAMPLES}")
    print(f"position-wise token accuracy: {tok_correct}/{tok_total} = {tok_correct / tok_total:.1%}")
    checks = {f"train loss < {TARGET_LOSS}": loss < TARGET_LOSS,
              f"exact matches >= {MIN_EXACT}/{N_EXAMPLES}": exact >= MIN_EXACT}
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("PHASE 2:", "PASS" if all(checks.values()) else "FAIL")


if __name__ == "__main__":
    main()
