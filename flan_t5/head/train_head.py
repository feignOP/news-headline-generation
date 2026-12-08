"""
E1 head-only training on cached decoder states (backbone never runs during training).

  --lm-head frozen : ResidualMLP only, original lm_head frozen         (27-run grid)
  --lm-head only   : no MLP, lm_head alone trainable                   (H0)
  --lm-head train  : ResidualMLP (lr) + lm_head (--lm-lr)              (top-3 rerun)

Selection: best epoch by val loss on the cache, early stop patience 2, up to 10 epochs.
--decode installs the head on Flan-T5-base and greedy-decodes the val subset (top-5 stage).
--from-run DIR skips training and decodes a finished run.

  python head/train_head.py --cache $CACHE --layers 2 --width 1024 --act gelu
  python head/train_head.py --cache $CACHE --from-run runs/head_L2_w1024_gelu_s42 --decode
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from head.heads import ResidualMLP, install_head  # noqa: E402
from shared.data import MAX_SRC_TOKENS, RUNS_DIR, RunLog, append_result, eval_frame  # noqa: E402
from shared.evaluate_t5 import score_frame  # noqa: E402
from shared.modeling import generate, get_device, load_model, load_tokenizer  # noqa: E402
from shared.params import trainable  # noqa: E402
from shared.prompts import train_prompt  # noqa: E402


class Head(nn.Module):
    def __init__(self, lm_head, mlp=None):
        super().__init__()
        self.mlp = mlp
        self.lm_head = lm_head

    def forward(self, h):
        return self.lm_head(self.mlp(h) if self.mlp is not None else h)


def run_name(a):
    if a.lm_head == "only":
        return f"head_H0_s{a.seed}"
    tag = "_lmhead" if a.lm_head == "train" else ""
    return f"head_L{a.layers}_w{a.width}_{a.act}{tag}_s{a.seed}"


@torch.no_grad()
def eval_loss(head, data, device, bs=4096):
    head.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data["y"]), bs):
        h = data["h"][i:i + bs].to(device).float()
        y = data["y"][i:i + bs].to(device)
        tot += F.cross_entropy(head(h), y, reduction="sum").item()
        n += len(y)
    return tot / n


def build(args, lm_head):
    mlp = None if args.lm_head == "only" else ResidualMLP(lm_head.in_features, args.width, args.layers, args.act)
    head = Head(lm_head, mlp)
    for p in head.lm_head.parameters():
        p.requires_grad = args.lm_head in ("only", "train")
    return head


def train(args, head, run_dir, log, device):
    tr = {k: v.to(device) for k, v in torch.load(Path(args.cache) / "train.pt").items()}
    va = {k: v.to(device) for k, v in torch.load(Path(args.cache) / "val.pt").items()}
    groups = []
    if head.mlp is not None:
        groups.append({"params": head.mlp.parameters(), "lr": args.lr})
    if args.lm_head in ("only", "train"):
        groups.append({"params": head.lm_head.parameters(), "lr": args.lm_lr if args.lm_head == "train" else args.lr})
    opt = torch.optim.AdamW(groups)
    g = torch.Generator().manual_seed(args.seed)

    best, best_ep, bad, steps = float("inf"), 0, 0, 0
    with open(run_dir / "epochs.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss"])
    log(f"positions: train {len(tr['y'])}, val {len(va['y'])}; trainable {trainable(head):,}")
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(len(tr["y"]), generator=g).to(device)
        tot, n = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            h = tr["h"][idx].to(device).float()
            y = tr["y"][idx].to(device)
            loss = F.cross_entropy(head(h), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        vl = eval_loss(head, va, device)
        log(f"epoch {ep}: train loss {tot / n:.4f}, val loss {vl:.4f}")
        with open(run_dir / "epochs.csv", "a", newline="") as f:
            csv.writer(f).writerow([ep, round(tot / n, 5), round(vl, 5)])
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            torch.save({k: v for k, v in head.state_dict().items()
                        if not k.startswith("lm_head") or args.lm_head != "frozen"}, run_dir / "head.pt")
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stop after epoch {ep}")
                break
        if args.max_steps and steps >= args.max_steps:
            break
    return best, best_ep


def decode(args, run_dir, log, device, model, tok, val_loss=None, best_ep=None):
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg["lm_head"] != "only":
        mlp = ResidualMLP(model.config.d_model, cfg["width"], cfg["layers"], cfg["act"])
    state = torch.load(run_dir / "head.pt")
    if cfg["lm_head"] in ("only", "train"):
        model.lm_head.load_state_dict({k[len("lm_head."):]: v for k, v in state.items() if k.startswith("lm_head.")})
    if cfg["lm_head"] != "only":
        mlp.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
        install_head(model, mlp.to(device))
    targets = eval_frame("val_subset", args.n_decode)
    preds = generate(model, tok, [train_prompt(c) for c in targets.content], device, MAX_SRC_TOKENS, args.decode_batch)
    pred_df = pd.DataFrame({"id": targets.id, "prediction": preds})
    pred_df.to_csv(run_dir / "preds_val_subset.csv", index=False)
    res = score_frame(pred_df, targets, not args.no_bertscore, device)
    log("val subset greedy:", json.dumps(res))
    if val_loss is None:
        ep = list(csv.DictReader(open(run_dir / "epochs.csv")))
        best_row = min(ep, key=lambda r: float(r["val_loss"]))
        val_loss, best_ep = float(best_row["val_loss"]), int(best_row["epoch"])
    append_result({"run": run_dir.name, "method": "head", "model": "base", "setting": run_dir.name,
                   "seed": cfg["seed"], "trainable_params": cfg["trainable_params"], "split": "val_subset",
                   "decoding": "greedy", "selected_epoch": best_ep, "val_loss": round(val_loss, 5), **res},
                  args.results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--act", default="relu", choices=["relu", "gelu", "silu"])
    ap.add_argument("--lm-head", default="frozen", choices=["frozen", "only", "train"])
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (MLP) or 1e-4 (H0)")
    ap.add_argument("--lm-lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--from-run", default=None)
    ap.add_argument("--n-decode", type=int, default=None)
    ap.add_argument("--decode-batch", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--results", default=None, help="CSV for the decode row (default results/val_screen.csv)")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.lm_head == "only" else 1e-3

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    tok = load_tokenizer("base")
    model = load_model("base", device).eval()
    for p in model.parameters():
        p.requires_grad = False

    if args.from_run:
        run_dir = Path(args.from_run)
        decode(args, run_dir, RunLog(run_dir), device, model, tok)
        return

    run_dir = Path(args.runs_dir) / (args.name or run_name(args))
    log = RunLog(run_dir)
    t0 = time.time()
    head = build(args, model.lm_head).to(device)
    cfg = {**vars(args), "trainable_params": trainable(head), "device": str(device)}
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    best, best_ep = train(args, head, run_dir, log, device)
    log(f"best val loss {best:.4f} at epoch {best_ep}; {round((time.time() - t0) / 60, 2)} min")
    (run_dir / "result.json").write_text(json.dumps({"val_loss": best, "epoch": best_ep,
                                                     "trainable_params": cfg["trainable_params"]}))
    append_result({"run": run_dir.name, "method": "head", "model": "base", "setting": run_dir.name,
                   "seed": args.seed, "trainable_params": cfg["trainable_params"], "split": "val_cache",
                   "decoding": "none", "selected_epoch": best_ep, "val_loss": round(best, 5),
                   "minutes": round((time.time() - t0) / 60, 2)}, args.results)
    if args.decode:
        model = load_model("base", device).eval()
        decode(args, run_dir, log, device, model, tok, best, best_ep)


if __name__ == "__main__":
    main()
