"""
Training loop for the LSTM encoder-decoder. Run from the repo root:

    python BiLSTM/train.py                                  # BiLSTM baseline, seed 42
    python BiLSTM/train.py --encoder lstm --seed 43
    python BiLSTM/train.py --device cpu --time-one-epoch    # timing only, saves nothing
    python BiLSTM/train.py --set optimizer=sgd --set lr=0.1 --set enc_layers=2 \
        --out-root BiLSTM/sweeps/manual --run-name sgd_test

Writes <out-root>/<run_name>/ (default BiLSTM/runs/): config.json, log.csv, best.pt (lowest
val loss), and best_<metric>.pt when early_stop_metric is val_chrf or val_bertscore (the epoch with
the highest greedy val chrF / BERTScore F1; early stopping then watches that metric too).
Uses only the train and val splits. sweep.py calls run_training() directly.
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

PAD_IDX = 0


def coverage_loss(attn, keep):
    """sum over steps and source positions of min(a_t,i, c_t,i), c_t = sum of earlier steps' attention
    (zeros at t = 0). attn (B, T-1, S), keep (B, T-1) real target tokens. Summed like the main loss."""
    cov = attn.cumsum(1) - attn
    return torch.minimum(attn, cov).sum(-1)[keep].sum()


def batch_loss(model, src, src_lengths, tgt, tf_ratio=1.0, label_smoothing=0.0, ext=None, cov_lambda=0.0):
    """Cross-entropy summed over real target tokens.
    Returns (loss_sum, n_tokens) so epoch averages are per token, not per batch.
    Pointer (ext = (src_ext, tgt_ext, n_ext)): -log(P[gold] + 1e-12) on extended gold ids; label
    smoothing spread over the V vocab words exactly as F.cross_entropy does (p_gen = 1 -> same loss).
    cov_lambda > 0 (training a coverage model): + cov_lambda * coverage loss."""
    if ext is not None:
        src_ext, tgt_ext, n_ext = ext
        logp, attn = model(src, src_lengths, tgt, tf_ratio, src_ext, n_ext)   # (B, T-1, V + n_ext), log P
        gold = tgt_ext[:, 1:]
        keep = gold != PAD_IDX
        loss = -logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
        if label_smoothing:
            V = model.decoder.out.out_features
            loss = (1 - label_smoothing) * loss - label_smoothing * logp[..., :V].mean(-1)
        loss_sum = loss[keep].sum()
    else:
        logits, attn = model(src, src_lengths, tgt, tf_ratio=tf_ratio)   # (B, T-1, V)
        gold = tgt[:, 1:]                                  # next-word targets (B, T-1)
        keep = gold != PAD_IDX
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), gold.reshape(-1),
                                   ignore_index=PAD_IDX, reduction="sum",
                                   label_smoothing=label_smoothing)
    if cov_lambda:
        loss_sum = loss_sum + cov_lambda * coverage_loss(attn, keep)
    return loss_sum, int(keep.sum())


def load_init(model, cfg, log=print):
    """cfg.init_ckpt: load its weights; the only weight allowed to be missing is coverage's w_cov
    (stays 0, so the model starts exactly as the loaded one)."""
    if not cfg.init_ckpt:
        return
    from model import REPO_ROOT
    state = torch.load(REPO_ROOT / cfg.init_ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or set(missing) - {"decoder.attention.W_cov.weight"}:
        raise ValueError(f"{cfg.init_ckpt} does not fit this model: missing {missing}, unexpected {unexpected}")
    log(f"Initialised from {cfg.init_ckpt} (epoch {state['epoch']}); new weights: {missing or 'none'}")


def cov_weight(cfg):
    return cfg.cov_lambda if cfg.coverage else 0.0


def ext_to(ext, device):
    """Pointer batches carry (src_ext, tgt_ext, n_ext) after the usual three; None otherwise."""
    return (ext[0].to(device), ext[1].to(device), ext[2]) if ext else None


def train_one_epoch(model, loader, optimizer, device, clip_norm, tf_ratio=1.0, label_smoothing=0.0,
                    cov_lambda=0.0):
    model.train()
    total, n_total = 0.0, 0
    for src, src_lengths, tgt, *ext in loader:
        src, tgt = src.to(device), tgt.to(device)     # src_lengths stays on CPU for packing
        loss_sum, n = batch_loss(model, src, src_lengths, tgt, tf_ratio, label_smoothing,
                                 ext_to(ext, device), cov_lambda)
        loss = loss_sum / n                            # mean over this batch's real tokens
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        total += loss_sum.item()
        n_total += n
    return total / n_total


@torch.no_grad()
def evaluate_loss(model, loader, device):
    """Plain cross-entropy with teacher forcing, whatever the training settings,
    so val loss is comparable across every configuration."""
    model.eval()
    total, n_total = 0.0, 0
    for src, src_lengths, tgt, *ext in loader:
        loss_sum, n = batch_loss(model, src.to(device), src_lengths, tgt.to(device),
                                 ext=ext_to(ext, device))
        total += loss_sum.item()
        n_total += n
    return total / n_total


def make_optimizer(cfg, params):
    """Adam (Kingma & Ba 2015), AdamW (decoupled weight decay, Loshchilov & Hutter 2019),
    SGD with momentum, Adagrad (Duchi et al. 2011). J&M 6.6 / 4.6 for gradient descent."""
    params = [p for p in params if p.requires_grad]
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    return torch.optim.Adagrad(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def sync(device):
    # MPS runs asynchronously; wait for queued work so timings are real.
    if device.type == "mps":
        torch.mps.synchronize()


def load_resources():
    """(train_df, val_df, src_vocab, tgt_vocab, glove). The test split is not touched."""
    from model import sp
    train_df, val_df, _ = sp.load_datasets()
    return (train_df, val_df, sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"),
            None)


class Tracker:
    """Best value so far and epochs since it improved. mode "min" (loss) or "max" (chrF, BERTScore).
    Improvement means strictly better, as in Phases 3-6."""

    def __init__(self, mode):
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, value, epoch):
        better = value < self.best if self.mode == "min" else value > self.best
        if better:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        else:
            self.bad_epochs += 1
        return better


def should_stop(epoch, tracker, cfg, loss_tracker=None):
    """Stop after `patience` epochs without improvement, but never before epoch `min_epochs`.
    (Early greedy outputs are all repetitive loops, which BERTScore cannot rank reliably.)
    With stop_needs_loss_plateau, also never while val loss is still reaching new minima: a model
    that learns slowly can still be in the loop phase at epoch 5, where BERTScore is flat or noisy
    although the model is clearly learning (Phase C: deeper encoders, SGD)."""
    if tracker.bad_epochs < cfg.patience or epoch < cfg.min_epochs:
        return False
    if cfg.stop_needs_loss_plateau and loss_tracker is not None and loss_tracker.bad_epochs == 0:
        return False
    return True


def greedy_val_metrics(model, val_df, src_vocab, tgt_vocab, device, max_len, chrf, bertscore):
    """Greedy-decode val once; score chrF and/or BERTScore F1 the way evaluate.py does."""
    from decode import predict
    from metrics import quick_chrf, quick_bertscore
    preds, _ = predict(model, val_df, src_vocab, tgt_vocab, device, max_len)
    ids = list(val_df["id"])
    out = {}
    if chrf:
        out["val_chrf"] = quick_chrf(ids, preds, "val")
    if bertscore:
        out["val_bertscore"] = quick_bertscore(ids, preds, "val", device)
    return out


def run_training(cfg, run_dir, resources=None, log=print):
    """Train one configuration. Writes config.json, log.csv, best.pt (+ best_<metric>.pt).
    Returns a summary dict."""
    from torch.utils.data import DataLoader
    from model import build_model, print_parameters, count_parameters, sp
    from config import set_seed, get_device

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    train_df, val_df, src_vocab, tgt_vocab, glove = resources or load_resources()
    if cfg.train_rows:                       # learning curve: nested random subsets of train
        if cfg.train_rows > len(train_df):
            raise ValueError(f"train_rows={cfg.train_rows} > {len(train_df)} training rows")
        order = np.random.RandomState(0).permutation(len(train_df))
        train_df = train_df.iloc[np.sort(order[:cfg.train_rows])]
        log(f"Training on a fixed subset of {len(train_df):,} rows (train_rows)")

    from pointer_data import make_dataset
    train_ds, collate = make_dataset(cfg.pointer, train_df, src_vocab, tgt_vocab)
    train_loader = DataLoader(train_ds,
                              batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                              generator=torch.Generator().manual_seed(cfg.seed))
    val_loader = DataLoader(make_dataset(cfg.pointer, val_df, src_vocab, tgt_vocab)[0],
                            batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    model, _ = build_model(cfg, src_vocab, tgt_vocab, glove)
    load_init(model, cfg, log)
    model.to(device)
    optimizer = make_optimizer(cfg, model.parameters())
    log(f"\nRun {cfg.run_name} on {device}")
    print_parameters(model)
    _, n_trainable, n_frozen = count_parameters(model)

    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")
    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_ppl", "seconds",
                                "lr", "tf_ratio", "val_chrf_greedy", "val_bertscore_greedy",
                                "metric_seconds"])

    lr = cfg.lr
    loss_tracker = Tracker("min")                     # best.pt, lr schedule
    metric_trackers = {"val_chrf": Tracker("max"), "val_bertscore": Tracker("max")}
    stop_on_loss = cfg.early_stop_metric == "val_loss"
    stopper = loss_tracker if stop_on_loss else metric_trackers[cfg.early_stop_metric]
    lr_bad_epochs = 0
    epoch_secs = []
    for epoch in range(1, cfg.max_epochs + 1):
        tf_ratio = cfg.tf_ratio_at(epoch)
        sync(device)
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, cfg.clip_norm,
                                     tf_ratio, cfg.label_smoothing, cov_weight(cfg))
        val_loss = evaluate_loss(model, val_loader, device)
        sync(device)
        secs = time.time() - t0             # train + val loss, as in Phases 3-4
        epoch_secs.append(secs)
        val_ppl = math.exp(val_loss)

        improved = loss_tracker.update(val_loss, epoch)
        if improved:
            lr_bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss},
                       run_dir / "best.pt")
        else:
            lr_bad_epochs += 1

        # Greedy decode of val, scored with chrF / BERTScore (eval mode: draws no random numbers).
        metrics, metric_secs, marks = {}, "", ""
        if cfg.track_val_chrf or cfg.track_val_bertscore:
            t1 = time.time()
            metrics = greedy_val_metrics(model, val_df, src_vocab, tgt_vocab, device,
                                         cfg.max_decode_len, cfg.track_val_chrf,
                                         cfg.track_val_bertscore)
            metric_secs = f"{time.time() - t1:.1f}"
            for name, value in metrics.items():
                if metric_trackers[name].update(value, epoch):
                    marks += f"  * best {name[4:]}"
                    if name == cfg.early_stop_metric:
                        torch.save({"model": model.state_dict(), "epoch": epoch,
                                    "val_loss": val_loss, name: value},
                                   run_dir / f"best_{name[4:]}.pt")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{val_ppl:.2f}", f"{secs:.1f}", f"{lr:g}", f"{tf_ratio:g}",
                                    metrics.get("val_chrf", ""), metrics.get("val_bertscore", ""),
                                    metric_secs])
        log(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val ppl {val_ppl:7.2f} | {secs:5.1f}s"
            + (f" | chrF {metrics['val_chrf']:5.2f}" if "val_chrf" in metrics else "")
            + (f" | BERTScore {metrics['val_bertscore']:.4f}" if "val_bertscore" in metrics else "")
            + ("  * best" if improved else "") + marks)

        # Return cached GPU memory every epoch. On a 16 GB Mac the GPU shares RAM, and the MPS cache
        # otherwise grows epoch after epoch until the system swaps. Frees cache only; results unchanged.
        if device.type == "mps":
            torch.mps.empty_cache()

        if should_stop(epoch, stopper, cfg, loss_tracker):
            log(f"Early stopping: no improvement in {cfg.early_stop_metric} for {cfg.patience} epochs.")
            break
        # Plateau schedule: cut the lr after plateau_patience epochs without improvement.
        if cfg.lr_schedule == "plateau" and lr_bad_epochs >= cfg.plateau_patience:
            lr *= cfg.plateau_factor
            set_lr(optimizer, lr)
            lr_bad_epochs = 0
            log(f"  lr -> {lr:g}")

    best_val = loss_tracker.best
    log(f"\nBest epoch {loss_tracker.best_epoch}: val loss {best_val:.4f}, "
        f"val ppl {math.exp(best_val):.2f}")
    chrf_t, bert_t = metric_trackers["val_chrf"], metric_trackers["val_bertscore"]
    if cfg.track_val_chrf:
        log(f"Best greedy val chrF {chrf_t.best:.2f} at epoch {chrf_t.best_epoch}")
    if cfg.track_val_bertscore:
        log(f"Best greedy val BERTScore {bert_t.best:.4f} at epoch {bert_t.best_epoch}")
    log(f"Saved {run_dir / 'best.pt'}"
        + ("" if stop_on_loss else f" and {run_dir / ('best_' + cfg.early_stop_metric[4:] + '.pt')}"))
    return {
        "best_val_loss": round(best_val, 4),
        "val_ppl": round(math.exp(best_val), 2),
        "best_epoch": loss_tracker.best_epoch,
        "epochs_run": epoch,
        "early_stop_metric": cfg.early_stop_metric,
        "selected_epoch": stopper.best_epoch,
        "best_val_chrf_greedy": chrf_t.best if cfg.track_val_chrf else None,
        "best_chrf_epoch": chrf_t.best_epoch if cfg.track_val_chrf else None,
        "best_val_bertscore_greedy": bert_t.best if cfg.track_val_bertscore else None,
        "best_bertscore_epoch": bert_t.best_epoch if cfg.track_val_bertscore else None,
        "sec_per_epoch": round(sum(epoch_secs) / len(epoch_secs), 1),
        "trainable_params": n_trainable,
        "frozen_params": n_frozen,
    }


def parse_set(pairs):
    """--set key=value pairs -> dict; values parsed as JSON when possible (numbers, true/false)."""
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def main():
    from model import REPO_ROOT, print_parameters, build_model
    from config import Config, set_seed, get_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="bilstm", choices=["bilstm", "lstm", "gru", "rnn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-root", default="comparison/arch/runs",
                    help="parent folder of the run folder (default comparison/arch/runs)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override any Config field, e.g. --set dropout=0.5 (repeatable)")
    ap.add_argument("--time-one-epoch", action="store_true",
                    help="train one epoch, print its time, save nothing")
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    run_name = args.run_name or f"{args.encoder}_ft300_s{args.seed}"
    cfg = Config(run_name=run_name, encoder_type=args.encoder, seed=args.seed, device=args.device,
                 **parse_set(args.set))

    if args.time_one_epoch:
        from torch.utils.data import DataLoader
        from model import sp
        set_seed(cfg.seed)
        device = get_device(cfg.device)
        train_df, _, src_vocab, tgt_vocab, glove = load_resources()
        from pointer_data import make_dataset
        ds, collate = make_dataset(cfg.pointer, train_df, src_vocab, tgt_vocab)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(cfg.seed))
        model, _ = build_model(cfg, src_vocab, tgt_vocab, glove)
        load_init(model, cfg)
        model.to(device)
        print_parameters(model)
        optimizer = make_optimizer(cfg, model.parameters())
        sync(device)
        t0 = time.time()
        loss = train_one_epoch(model, loader, optimizer, device, cfg.clip_norm,
                               cfg.tf_ratio_at(1), cfg.label_smoothing, cov_weight(cfg))
        sync(device)
        print(f"\nTIMING device={device} one epoch ({len(loader)} batches): "
              f"{time.time() - t0:.1f}s, train loss {loss:.4f}")
        return

    out_root = REPO_ROOT / args.out_root
    summary = run_training(cfg, out_root / run_name, log=lambda s: print(s, flush=True))
    (out_root / run_name / "result.json").write_text(json.dumps(summary, indent=2))   # comparison


if __name__ == "__main__":
    main()
