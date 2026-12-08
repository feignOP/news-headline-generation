"""
E1 cache: run the frozen Flan-T5 once (eval mode, fp32, teacher forcing) over train and full val and save
the decoder's final hidden state at every non-pad target position (fp32) plus the target token ids.

Before saving anything, checks that lm_head(cached h) matches model(...).logits within 1e-2 on 20 examples.

  python head/cache_states.py --model base --out cache/base
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import MAX_SRC_TOKENS, MAX_TGT_TOKENS, RunLog, load_split  # noqa: E402
from shared.modeling import get_device, load_model, load_tokenizer  # noqa: E402
from shared.prompts import train_prompt  # noqa: E402

TOL = 1e-2


@torch.no_grad()
def states(model, tok, df, device, batch_size):
    """Yields (h [n_pos, d] fp32, y [n_pos], logits [n_pos, V]) per batch."""
    for i in range(0, len(df), batch_size):
        part = df.iloc[i:i + batch_size]
        enc = tok([train_prompt(c) for c in part.content], max_length=MAX_SRC_TOKENS, truncation=True,
                  padding=True, return_tensors="pt").to(device)
        lab = tok(list(part.headline), max_length=MAX_TGT_TOKENS, truncation=True, padding=True,
                  return_tensors="pt").to(device)
        labels = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
        out = model(**enc, labels=labels, output_hidden_states=True)
        mask = lab.attention_mask.bool()
        yield out.decoder_hidden_states[-1][mask], lab.input_ids[mask], out.logits[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base")
    ap.add_argument("--out", required=True, help="cache folder (put it on scratch, not home)")
    ap.add_argument("--n", type=int, default=None, help="first n examples per split (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out = Path(args.out)
    log = RunLog(out)
    device = get_device(args.device)
    tok = load_tokenizer(args.model)
    model = load_model(args.model, device).eval()
    log(f"tie_word_embeddings = {model.config.tie_word_embeddings}")

    val = load_split("val")
    check_df = val.head(20)
    worst16 = worst32 = 0.0
    for h, _, logits in states(model, tok, check_df, device, 20):
        worst32 = max(worst32, (model.lm_head(h) - logits).abs().max().item())
        worst16 = max(worst16, (model.lm_head(h.half().float()) - logits).abs().max().item())
    log(f"logits check on 20 val examples: max |lm_head(h) - logits| fp32 h = {worst32:.2e}, "
        f"fp16 h = {worst16:.2e} (tolerance {TOL})")
    if worst32 > TOL:
        raise SystemExit("logits check FAILED, nothing saved")

    meta = {"model": args.model, "check_max_abs_fp32": worst32, "check_max_abs_fp16": worst16,
            "tie_word_embeddings": model.config.tie_word_embeddings}
    for split in ["train", "val"]:
        t0 = time.time()
        df = load_split(split)
        df = df.head(args.n) if args.n else df
        hs, ys = [], []
        for h, y, _ in states(model, tok, df, device, args.batch_size):
            hs.append(h.cpu())
            ys.append(y.cpu())
        h, y = torch.cat(hs), torch.cat(ys)
        torch.save({"h": h, "y": y}, out / f"{split}.pt")
        meta[split] = {"examples": len(df), "positions": len(y), "seconds": round(time.time() - t0, 1)}
        log(f"{split}: {len(df)} examples, {len(y)} positions, h {tuple(h.shape)} {h.dtype}")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
