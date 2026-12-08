"""
E2 / E3: LoRA and full fine-tuning of Flan-T5 (plain PyTorch loop).

AdamW (weight decay 0.01, none on biases and layer norms), linear decay after 5% warmup, effective batch 32
via gradient accumulation, bf16 autocast on GPUs with compute capability >= 8.0 (else fp32). After each epoch
the val subset is greedy-decoded; the epoch with the best BERTScore is kept; early stop patience 2,
up to --epochs (5 for screening, 10 for the finalists).

  python train/train_seq2seq.py --model base --method full --lr 1e-4
  python train/train_seq2seq.py --model large --method lora --r 16 --targets qv --lr 1e-3 \
      --per-device-batch 8 --grad-ckpt
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import (MAX_SRC_TOKENS, MAX_TGT_TOKENS, RUNS_DIR, RunLog, append_result,  # noqa: E402
                         eval_frame, load_split)
from shared.evaluate_t5 import score_frame  # noqa: E402
from shared.modeling import amp_dtype, autocast, generate, get_device, load_model, load_tokenizer  # noqa: E402
from shared.params import lora_config, trainable  # noqa: E402
from shared.prompts import train_prompt  # noqa: E402


def run_name(a):
    lr = f"{a.lr:.0e}".replace("e-0", "e-")
    if a.method == "full":
        return f"ft_{a.model}_lr{lr}_s{a.seed}"
    return f"lora_{a.model}_r{a.r}_{a.targets}_lr{lr}_s{a.seed}"


def batches(tok, df, bs, gen):
    order = torch.randperm(len(df), generator=gen).tolist()
    for i in range(0, len(order), bs):
        part = df.iloc[order[i:i + bs]]
        enc = tok([train_prompt(c) for c in part.content], max_length=MAX_SRC_TOKENS, truncation=True,
                  padding=True, return_tensors="pt")
        lab = tok(list(part.headline), max_length=MAX_TGT_TOKENS, truncation=True, padding=True,
                  return_tensors="pt")
        enc["labels"] = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
        yield enc


@torch.no_grad()
def subset_loss(model, tok, df, device, bs=32):
    model.eval()
    tot, n = 0.0, 0
    for enc in batches(tok, df, bs, torch.Generator().manual_seed(0)):
        enc = enc.to(device)
        with autocast(device):
            out = model(**enc)
        k = int((enc["labels"] != -100).sum())
        tot += out.loss.float().item() * k
        n += k
    return tot / n


def save_weights(model, args, path):
    if path.exists():
        shutil.rmtree(path)
    model.save_pretrained(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["small", "base", "large"])
    ap.add_argument("--method", required=True, choices=["full", "lora"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--targets", default="qv", choices=["qv", "all"])
    ap.add_argument("--batch-size", type=int, default=32, help="effective batch")
    ap.add_argument("--per-device-batch", type=int, default=32)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=None, help="first n train rows (smoke tests)")
    ap.add_argument("--n-val", type=int, default=None, help="first n val-subset rows (smoke tests)")
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps per epoch cap (smoke tests)")
    ap.add_argument("--decode-batch", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--results", default=None)
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    run_dir = Path(args.runs_dir) / (args.name or run_name(args))
    log = RunLog(run_dir)
    t0 = time.time()

    tok = load_tokenizer(args.model)
    model = load_model(args.model, device)
    model.config.use_cache = False
    if args.method == "lora":
        from peft import get_peft_model
        model = get_peft_model(model, lora_config(args.r, args.targets))
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        if args.method == "lora":
            model.enable_input_require_grads()
    n_trainable = trainable(model)
    amp = "bf16" if amp_dtype(device) is not None else "fp32"
    cfg = {**vars(args), "trainable_params": n_trainable, "device": str(device), "precision": amp}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    log(f"{run_dir.name}: trainable {n_trainable:,}, device {device}, precision {amp}")

    train = load_split("train")
    train = train.head(args.n_train) if args.n_train else train
    val = eval_frame("val_subset", args.n_val)
    accum = max(1, args.batch_size // args.per_device_batch)
    steps_per_epoch = math.ceil(len(train) / (args.per_device_batch * accum))
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = steps_per_epoch * args.epochs

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if n.endswith("bias") or "layer_norm" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    gen = torch.Generator().manual_seed(args.seed)

    cols = ["epoch", "train_loss", "val_loss", "BERTScore_F1", "BLEU", "chrF", "minutes"]
    with open(run_dir / "epochs.csv", "w", newline="") as f:
        csv.writer(f).writerow(cols)
    best, best_ep, bad = -1.0, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n, step = 0.0, 0, 0
        t_ep = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        opt.zero_grad(set_to_none=True)
        for i, enc in enumerate(batches(tok, train, args.per_device_batch, gen)):
            enc = enc.to(device)
            with autocast(device):
                loss = model(**enc).loss
            (loss / accum).backward()
            tot += loss.float().item()
            n += 1
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step >= steps_per_epoch:
                    break
        t_train = time.time() - t_ep
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        vl = subset_loss(model, tok, val, device)
        t0g = time.time()
        preds = generate(model, tok, [train_prompt(c) for c in val.content], device, MAX_SRC_TOKENS,
                         args.decode_batch)
        t_gen = time.time() - t0g
        pred_df = pd.DataFrame({"id": val.id, "prediction": preds})
        t0s = time.time()
        res = score_frame(pred_df, val, not args.no_bertscore, device)
        log(f"timing epoch {ep}: train {t_train:.1f} s ({t_train / max(step, 1):.3f} s/step, {step} steps), "
            f"decode {len(val)} {t_gen:.1f} s, scoring {time.time() - t0s:.1f} s, peak train GPU mem {peak:.1f} GiB")
        key = res.get("BERTScore_F1", res["chrF"])
        minutes = round((time.time() - t0) / 60, 2)
        log(f"epoch {ep}: {step} steps, train loss {tot / n:.4f}, val-subset loss {vl:.4f}, {json.dumps(res)}")
        with open(run_dir / "epochs.csv", "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tot / n, 5), round(vl, 5), res.get("BERTScore_F1", ""),
                                    res["BLEU"], res["chrF"], minutes])
        if key > best:
            best, best_ep, bad, best_res, best_vl = key, ep, 0, res, vl
            pred_df.to_csv(run_dir / "preds_val_subset.csv", index=False)
            save_weights(model, args, run_dir / "best")
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stop after epoch {ep}")
                break

    minutes = round((time.time() - t0) / 60, 2)
    log(f"best epoch {best_ep}: {json.dumps(best_res)}; {minutes} min")
    (run_dir / "result.json").write_text(json.dumps({"epoch": best_ep, "val_loss": best_vl, **best_res}, indent=2))
    append_result({"run": run_dir.name, "method": "lora" if args.method == "lora" else "full_ft",
                   "model": args.model, "setting": run_dir.name, "seed": args.seed,
                   "trainable_params": n_trainable, "split": "val_subset", "decoding": "greedy",
                   "selected_epoch": best_ep, "val_loss": round(best_vl, 5), "minutes": minutes, **best_res},
                  args.results)


if __name__ == "__main__":
    main()
