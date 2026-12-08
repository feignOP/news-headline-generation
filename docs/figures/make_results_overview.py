import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
pts = [  # label, params, chrF, group, label offset (pts), ha
 ("BiLSTM · GloVe", 13.11e6, 17.47, "mine", (8, -4), "left"),
 ("BiLSTM · FastText", 7.56e6, 22.44, "mine", (8, -4), "left"),
 ("", 7.56e6, 37.05, "mine", (0, 0), "right"),
 ("BiLSTM + pointer (lower), + coverage (upper)", 7.57e6, 37.62, "mine", (-4, 12), "right"),
 ("RNN + pointer (I. Mahajan)", 9.37e6, 37.22, "team", (8, 2), "left"),
 ("GRU + pointer (T. Bhatt)", 5.20e6, 36.31, "team", (-10, -3), "right"),
 ("Flan-T5-base · head only", 0.394e6, 46.73, "t5", (8, -4), "left"),
 ("Flan-T5-base · LoRA", 6.78e6, 50.99, "t5", (-8, -4), "right"),
 ("Flan-T5-base · full fine-tune", 247.6e6, 51.59, "t5", (-8, -14), "right"),
 ("Flan-T5-large · LoRA", 18.28e6, 53.14, "t5", (8, 2), "left"),
]
style = {"mine": ("#257de0", "o", "BiLSTM study (trained from scratch)"),
         "team": ("#f47230", "s", "Teammates' models, same decoder"),
         "t5": ("#00b894", "D", "Flan-T5 (pretrained)")}
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
fig.patch.set_facecolor("white")
for g, (c, m, lab) in style.items():
    xs = [p[1] for p in pts if p[3] == g]; ys = [p[2] for p in pts if p[3] == g]
    ax.scatter(xs, ys, s=70, c=c, marker=m, edgecolors="white", linewidths=2, zorder=3, label=lab)
for lab, x, y, g, off, ha in pts:
    ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=8.5, color=TXT)
ax.annotate("", xy=(7.56e6, 35.6), xytext=(7.56e6, 23.2),
            arrowprops=dict(arrowstyle="->", color=TXT2, lw=1))
ax.text(8.3e6, 29.5, "pointer: +15 chrF", fontsize=8.5, color=TXT2)
ax.set_xscale("log"); ax.set_xlim(1.5e5, 1e9); ax.set_ylim(12, 58)
ax.set_xlabel("Trainable parameters (log scale)", color=TXT, fontsize=10)
ax.set_ylabel("Test chrF", color=TXT, fontsize=10)
ax.set_title("News headline generation: test chrF against trainable parameters", loc="left", fontsize=12, color=TXT, pad=12)
ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
ax.tick_params(colors=TXT2, labelsize=9)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.text(0.01, 0.01, "1,000 test articles, cased reference, one scorer. BiLSTM rows: mean of 3 seeds; others: seed 42.",
         fontsize=7.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("docs/figures/results_overview.png")
