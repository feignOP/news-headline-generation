"""
Report figures -> results/figures/
  test_vs_params.png : test BERTScore (clean reference) against trainable parameters, T5 finalists + BiLSTMs
  head_grid.png      : head grid, layers x width per activation, val loss (cache) and val-subset BERTScore
  prompting_k.png    : prompting val-subset BERTScore against shots k, one colour per model, TF-IDF vs random

BiLSTM points are read from the repo (read only):
  GloVe    models/lstm/sweeps/H/test_scores.csv, system winner_beam10b (3 seeds), 13,114,803 trainable
  FastText fasttext/BiLSTM/sweeps/H_test/decode_study_E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s4*.csv,
           tag beam10_lp0.6_norep (3 seeds), 7.56M trainable
"""

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import REPO_ROOT, RESULTS_DIR  # noqa: E402

FIG = RESULTS_DIR / "figures"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})

FASTTEXT_PARAMS = 7_560_000
GLOVE_PARAMS = 13_114_803


def bilstm_points():
    pts = []
    g = REPO_ROOT / "models/lstm/sweeps/H/test_scores.csv"
    if g.exists():
        d = pd.read_csv(g).set_index("system").loc["winner_beam10b"]
        pts.append(("BiLSTM GloVe", GLOVE_PARAMS, d.BERTScore_F1, d.BERTScore_F1_sd))
    files = sorted(glob.glob(str(REPO_ROOT / "fasttext/BiLSTM/sweeps/H_test/"
                                 "decode_study_E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s4*.csv")))
    if files:
        v = pd.concat(pd.read_csv(f) for f in files)
        v = v[v.tag == "beam10_lp0.6_norep"].BERTScore_F1
        pts.append(("BiLSTM FastText", FASTTEXT_PARAMS, v.mean(), v.std(ddof=1)))
    return pts


def fig_test_vs_params():
    path = RESULTS_DIR / "test.csv"
    if not path.exists():
        print("skip test_vs_params: results/test.csv not here yet")
        return
    t = pd.read_csv(path)
    label = {"head": "Head-only (base)", "lora": "LoRA", "full_ft": "Full FT (base)"}
    colour = {"head": SERIES[0], "lora": SERIES[1], "full_ft": SERIES[2], "bilstm": SERIES[3]}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for _, r in t.iterrows():
        name = label[r.method] if r.method != "lora" else f"LoRA ({r.model})"
        ax.scatter(r.trainable_params, r.BERTScore_F1_clean_mean, s=70, color=colour[r.method],
                   edgecolor=SURFACE, linewidth=2, zorder=3, label=label[r.method])
        ax.annotate(f"{name}\n{r.BERTScore_F1_clean_mean:.4f}", (r.trainable_params, r.BERTScore_F1_clean_mean),
                    xytext=(-8, -4) if name == "LoRA (base)" else (8, -4), textcoords="offset points",
                    fontsize=8.5, color=INK2, va="top", ha="right" if name == "LoRA (base)" else "left")
    for name, p, m, sd in bilstm_points():
        ax.errorbar(p, m, yerr=sd, fmt="o", ms=8, color=colour["bilstm"], mec=SURFACE, mew=2, zorder=3,
                    label="BiLSTM (3 seeds)")
        ax.annotate(f"{name}\n{m:.4f}", (p, m), xytext=(8, -4), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("test BERTScore F1 (clean reference)")
    ax.set_title("Test BERTScore against trainable parameters", loc="left", fontsize=11)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    ax.legend(keep.values(), keep.keys(), frameon=False, fontsize=8.5, loc="lower right")
    ax.set_xlim(1e5, 1e9)
    ax.set_ylim(0.835, 0.927)
    fig.text(0.01, 0.01, "T5: seed 42, beam 4. BiLSTM: mean ± sd over 3 seeds, beam 10. "
             "FastText refs are Moses-tokenized, so that point is only roughly comparable.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "test_vs_params.png", dpi=200)
    plt.close(fig)
    print("saved", FIG / "test_vs_params.png")


def fig_head_grid():
    df = pd.read_csv(RESULTS_DIR / "val_screen.csv")
    df = df[(df.method == "head") & ~df.run.str.contains("_lmhead_|_H0_")]
    loss = df[df.decoding == "none"].drop_duplicates("run", keep="last").set_index("run").val_loss
    bert = df[df.decoding == "greedy"].drop_duplicates("run", keep="last").set_index("run").BERTScore_F1
    acts, layers, widths = ["relu", "gelu", "silu"], [1, 2, 3], [256, 1024, 2048]
    lo, hi = loss.min(), loss.max()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, act in zip(axes, acts):
        m = np.array([[loss[f"head_L{L}_w{w}_{act}_s42"] for w in widths] for L in layers])
        im = ax.imshow(m, cmap="Blues_r", vmin=lo, vmax=hi)
        for a, L in enumerate(layers):
            for b, w in enumerate(widths):
                run = f"head_L{L}_w{w}_{act}_s42"
                txt = f"{m[a, b]:.3f}" + (f"\n({bert[run]:.4f})" if run in bert.index else "")
                dark = (m[a, b] - lo) / (hi - lo) < 0.45
                ax.text(b, a, txt, ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if dark else INK2,
                        fontweight="bold" if run in bert.index else "normal")
        ax.set_xticks(range(3), [str(w) for w in widths])
        ax.set_yticks(range(3), [str(L) for L in layers])
        ax.grid(False)
        ax.set_xlabel("width")
        ax.set_title(act.upper(), fontsize=10)
    axes[0].set_ylabel("layers")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("val loss on cache (lower is better)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Head-only grid on frozen Flan-T5-base (seed 42): val loss; "
                 "bold = top 5 by loss, (val-subset BERTScore)", x=0.01, ha="left", fontsize=10.5)
    fig.savefig(FIG / "head_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / "head_grid.png")


def fig_prompting():
    df = pd.read_csv(RESULTS_DIR / "val_screen.csv")
    df = df[df.method == "prompting"].drop_duplicates("run", keep="last").set_index(["model", "setting"])
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for c, model in zip(SERIES, ["small", "base", "large"]):
        k0 = df.loc[(model, "k0_headline"), "BERTScore_F1"]
        for choice, ls, mk in [("tfidf", "-", "o"), ("random", "--", "s")]:
            ys = [k0] + [df.loc[(model, f"k{k}_{choice}"), "BERTScore_F1"] for k in (1, 3, 5)]
            ax.plot([0, 1, 3, 5], ys, ls=ls, marker=mk, ms=7, lw=2, color=c, mec=SURFACE, mew=1.5,
                    label=f"{model}, {'TF-IDF' if choice == 'tfidf' else 'random'}")
        ax.annotate(f"flan-t5-{model}", (5, ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)
    ax.set_xticks([0, 1, 3, 5])
    ax.set_xlim(-0.3, 6.3)
    ax.set_xlabel("examples in the prompt (k)")
    ax.set_ylabel("val-subset BERTScore F1 (greedy)")
    ax.set_title("Prompting: few-shot examples barely move the score", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(FIG / "prompting_k.png", dpi=200)
    plt.close(fig)
    print("saved", FIG / "prompting_k.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_head_grid()
    fig_prompting()
    fig_test_vs_params()
