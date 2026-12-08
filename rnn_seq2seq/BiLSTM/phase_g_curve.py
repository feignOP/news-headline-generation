"""
Tuning Phase G, part 1 + ablation: learning curve (1k/2k/4k/6k/8k training rows) and the
no-attention ablation of the winner (Adam 3e-3), all with the chosen decoding (beam 10, lp 1.0,
repeated-pair block). VAL only.

Runs scored: sweeps/G/{lc_1000,lc_2000,lc_4000,lc_6000,no_attention}_s{42,43,44}; the 8k point is
the winner (C/C1_adam_lr3e-3_s42, D/..._s43, D/..._s44), whose beam10+block predictions already
exist in sweeps/F/preds. For no_attention and lc_1000 the lowest-val-loss checkpoint (best.pt) is
also scored, because the BERTScore stopping rule picked collapsed checkpoints there.

Run from the repo root:
    python BiLSTM/phase_g_curve.py
Writes sweeps/G/preds/<run>/beam10_norep[_loss].csv, sweeps/G/analysis/learning_curve*.{csv,png}.
"""

import os

import numpy as np
import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict, write_preds
import metrics

S = REPO_ROOT / "BiLSTM/sweeps"
OUT = S / "G/analysis"
SEEDS = (42, 43, 44)
WIN = {42: "C/C1_adam_lr3e-3_s42", 43: "D/C1_adam_lr3e-3_s43", 44: "D/C1_adam_lr3e-3_s44"}
ROWS = {"lc_1000": 1000, "lc_2000": 2000, "lc_4000": 4000, "lc_6000": 6000, "winner_8k": 8000}


def jobs():
    """(system, seed, run_dir, ckpt, pred_path)"""
    out = []
    for name in ("lc_1000", "lc_2000", "lc_4000", "lc_6000", "no_attention"):
        for s in SEEDS:
            run = S / f"G/{name}_s{s}"
            out.append((name, s, run, "best_bertscore.pt", S / f"G/preds/{name}_s{s}/beam10_norep.csv"))
            if name in ("lc_1000", "no_attention"):
                out.append((name + "_lossckpt", s, run, "best.pt",
                            S / f"G/preds/{name}_s{s}/beam10_norep_loss.csv"))
    for s, r in WIN.items():
        out.append(("winner_8k", s, S / r, "best_bertscore.pt", S / "F/preds" / r.split("/")[1] / "beam10_norep.csv"))
    return out


def main():
    os.chdir(REPO_ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    _, val_df, _ = sp.load_datasets()
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")          # beam search is faster on CPU here
    rows = []
    for system, seed, run, ckpt, path in jobs():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            model, cfg, sv, tv, _ = load_run(str(run), cpu, resources, ckpt=ckpt)
            p, _ = predict(model, val_df, sv, tv, cpu, cfg.max_decode_len, beam=10, block_repeat=True)
            write_preds(val_df, p, path)
        pr = pd.read_csv(path, keep_default_na=False)
        ids, preds = list(pr.id), list(pr.prediction)
        toks = [p.split() for p in preds]
        rep = np.mean([len(set(zip(t, t[1:]))) < len(t) - 1 for t in toks if len(t) > 2]) * 100
        rows.append({"system": system, "seed": seed, "ckpt": ckpt,
                     "chrF": metrics.quick_chrf(ids, preds),
                     "BERTScore": metrics.quick_bertscore(ids, preds),
                     "distinct_outputs": len(set(preds)),
                     "distinct_words": len({w for t in toks for w in t}),
                     "pct_repeated_bigram": round(rep, 1)})
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "learning_curve_runs.csv", index=False)

    g = d.groupby("system", sort=False).agg(
        chrF=("chrF", "mean"), chrF_sd=("chrF", "std"),
        BERTScore=("BERTScore", "mean"), BERTScore_sd=("BERTScore", "std"),
        distinct_outputs=("distinct_outputs", "mean")).round(4).reset_index()
    g["rescaled"] = g.BERTScore.map(lambda b: round(metrics.rescale_bertscore(b), 4))
    g.to_csv(OUT / "learning_curve.csv", index=False)
    print("\n" + g.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = d[d.system.isin(ROWS)].copy()
    c["rows"] = c.system.map(ROWS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axes, ("chrF", "BERTScore")):
        ax.scatter(c.rows, c[m], color="#888", s=14, label="single seed")
        mean = c.groupby("rows")[m].mean()
        ax.plot(mean.index, mean.values, marker="o", color="#1f5fa8", label="mean of 3 seeds")
        ax.set_xlabel("training articles"); ax.set_ylabel(f"val {m} (beam 10 + block)")
        ax.set_xticks(list(ROWS.values())); ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Learning curve, BiLSTM + attention, Adam 3e-3 (val)")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=150)
    print("wrote", OUT / "learning_curve.png")


if __name__ == "__main__":
    main()
