"""
Decode a Block C run (Ihina's RNN port). Run from rnn_seq2seq/:

    python comparison/rnn/decode_rnn.py --run comparison/rnn/runs/R0_m4 --ckpt best_bertscore.pt \
        --split test --final --mode D2 --out comparison/preds/R0/test_best_bertscore_D2.csv

Modes:
  D2    beam 10, length penalty 0.6 (score / len^0.6), max 25, block repeated word pairs and the word just
        produced in any casing; no <UNK> replacement. Beam search = comparison/common/d2.py (shared).
  D2u   D2 + <UNK> -> most-attended article word (dropped at the end marker): to_words(unk_replace=True)
  D2r   beam 10, length penalty 0.6, no blocking, no <UNK> replacement
  own   her decoder: beam_search_generate, beam 4, length penalty 0.6 (GNMT), max 25 (notebook cell 63)
Writes the CSV (id, prediction) and, for D2/D2u/D2r, <csv>.npz: per output word the attention argmax and
attention entropy (no copy mechanism here).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnn_model as rm  # noqa: E402

MODES = {"D2": dict(block=True, unk=False), "D2u": dict(block=True, unk=True),
         "D2r": dict(block=False, unk=False)}


def load_run(run_dir, ckpt, device):
    cfg = json.loads((run_dir / "config.json").read_text())
    tc = cfg["train_config"]
    model = rm.build_model(attention_type=cfg["attention_type"], decoder_layers=cfg["decoder_layers"],
                           hidden_dim=tc["hidden_dim"], dropout=tc["dropout"],
                           freeze_embeddings=tc["freeze_embeddings"], seed=tc["seed"],
                           emb_scale=cfg["emb_scale"], device=device)
    state = torch.load(run_dir / ckpt, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    print(f"Loaded {run_dir / ckpt} (epoch {state['epoch']}, val loss {state['val_loss']:.4f})")
    return model, state["epoch"]


def decode_d2(model, df, sv, tv, device, block, unk, beam=10, lp=0.6, max_len=25):
    idx2word = {i: w for w, i in tv.items()}
    rm.set_case_variants(tv)
    preds, rows, n_rep = [], [], 0
    for text in df["content_clean"]:
        ids_src = rm.sp.encode_text(text, sv)
        src = torch.tensor([ids_src], device=device)
        ids, pos, ent = rm.d2_beam_decode(model, src, torch.tensor([len(ids_src)]), beam, max_len, lp,
                                          block_repeat=block, block_adjacent=block)
        words, n = rm.to_words(ids, pos, text.split() + ["<EOS>"], idx2word, unk)
        preds.append(" ".join(words))
        n_rep += n
        k = ids.index(rm.EOS_IDX) if rm.EOS_IDX in ids else len(ids)
        rows.append((ids[:k], pos[:k], ent[:k]))
    return preds, rows, n_rep


def decode_own(model, df, sv, tv, device):
    """Her beam_search_generate (beam 4, lp 0.6, max 25) over df in order, batch 64, then her
    process_generated_sequence (stop at EOS, skip PAD/SOS)."""
    from train_rnn import ids_to_text
    idx2word = {i: w for w, i in tv.items()}
    loader = DataLoader(rm.sp.HeadlineDataset(df, sv, tv), batch_size=64, shuffle=False,
                        collate_fn=rm.sp.collate_fn)
    preds = []
    for src, lengths, _ in loader:
        out = rm.beam_search_generate(model, src.to(device), lengths, beam_width=4, length_penalty=0.6,
                                      max_new_tokens=25)
        preds += [ids_to_text(row, idx2word) for row in out.tolist()]
    return preds


def save_npz(path, df, rows, n_rep):
    obj = lambda xs: np.array(list(xs) + [None], dtype=object)[:-1]   # noqa: E731
    np.savez(str(path) + ".npz", id=np.array(df["id"]), ids=obj(r[0] for r in rows),
             attn_argmax=obj(np.array(r[1]) for r in rows), attn_entropy=obj(np.array(r[2]) for r in rows),
             n_unk_replaced=n_rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best_bertscore.pt", choices=["best.pt", "best_bertscore.pt"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--mode", required=True, choices=["D2", "D2u", "D2r", "own"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke tests: first n rows (0 = all)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to decode the test split without --final.")

    os.chdir(rm.REPO_ROOT)
    device = torch.device(args.device)
    run_dir = Path(args.run) if Path(args.run).is_absolute() else rm.REPO_ROOT / args.run
    model, epoch = load_run(run_dir, args.ckpt, device)
    _, val_df, test_df = rm.sp.load_datasets()
    df = val_df if args.split == "val" else test_df
    if args.max_rows:
        df = df.iloc[:args.max_rows]
    sv, tv = rm.sp.load_vocab("src_vocab.json"), rm.sp.load_vocab("tgt_vocab.json")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.mode == "own":
        preds, n_rep = decode_own(model, df, sv, tv, device), 0
    else:
        preds, rows, n_rep = decode_d2(model, df, sv, tv, device, **MODES[args.mode])
        save_npz(out, df, rows, n_rep)
    pd.DataFrame({"id": df["id"], "prediction": preds}).to_csv(out, index=False)
    n_unk = sum(p.split().count("<UNK>") for p in preds)
    print(f"Wrote {out} ({len(preds)} rows, epoch {epoch}, {n_unk} <UNK> left, {n_rep} replaced, "
          f"{sum(p == '' for p in preds)} empty, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
