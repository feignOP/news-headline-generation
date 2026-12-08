"""
Phase H analysis (laptop): corpus tables, the decoder choice, and paired bootstraps.

Reads the predictions that decode_study.py --settings h wrote on a GPU cluster:
    sweeps/<root>_<split>/preds/<config>_s<seed>/<split>_<tag>.csv      (3 seeds, 3 decoders)

Systems (3 seeds each, best_bertscore.pt):
    baseline   Phase B default (unscaled FastText)                      B/baseline
    scaled     + x13 scale and </s> fix                                  C/C11_emb_scale13_eos
    tuned_hp   + E1 grid winner (lr 3e-3, bs 32, ls 0.3, do 0.4)         E1/E_lr0.003_bs32_ls0.3_do0.4
    final      + E2 architecture winner                                  --final <E2 config name>
    lstm       final recipe with a unidirectional LSTM encoder           --lstm <config name>

Decoders: the sweep decoder (beam 3) and the two best from Phase F (beam 10 + repeat block,
length penalty 0.6 / 1.0). The headline decoder is fixed on VAL before test is analysed:
the one with the highest mean val BERTScore for `final` (written to decoder_choice.json).

    python BiLSTM/h_analysis.py --split val  --final <name> --lstm <name>
    python BiLSTM/h_analysis.py --split test --final <name> --lstm <name>
Writes sweeps/<root>/analysis/{<split>_sentence_scores.csv, <split>_table.csv, <split>_bootstrap.json}.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import sacrebleu
import torch

from model import REPO_ROOT
import metrics
from phase_g_analysis import bootstrap, corpus_table
from decode_study import h_settings, tag_of

S = REPO_ROOT / "BiLSTM/sweeps"
SEEDS = (42, 43, 44)
FIXED = {"baseline": "baseline", "scaled": "C11_emb_scale13_eos", "tuned_hp": "E_lr0.003_bs32_ls0.3_do0.4"}
TAGS = [tag_of(o) for _, o in h_settings()]
SWEEP_TAG = TAGS[0]


def pred_path(root, split, config, seed, tag):
    return S / f"{root}_{split}" / "preds" / f"{config}_s{seed}" / f"{split}_{tag}.csv"


def sentence_scores(root, split, systems, out):
    """Per-sentence chrF and BERTScore F1 (evaluate.py settings) for every system x decoder x seed."""
    cache = out / f"{split}_sentence_scores.csv"
    have = pd.read_csv(cache, keep_default_na=False) if cache.exists() else pd.DataFrame(columns=["system"])
    scorer, rows = None, []
    for name, config in systems.items():
        for tag in TAGS:
            system = f"{name}|{tag}"
            if system in set(have.system) or not pred_path(root, split, config, SEEDS[0], tag).exists():
                continue
            if scorer is None:
                from bert_score import BERTScorer
                dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
                scorer = BERTScorer(lang="en", device=dev)
            for k, seed in enumerate(SEEDS):
                pr = pd.read_csv(pred_path(root, split, config, seed, tag), keep_default_na=False)
                hyps, refs = metrics._aligned(list(pr.id), list(pr.prediction), split)
                _, _, f1 = scorer.score(hyps, refs, batch_size=64)
                rows += [{"system": system, "seed_idx": k, "id": i, "hyp": h, "ref": r,
                          "chrF": sacrebleu.sentence_chrf(h, [r]).score, "BERTScore": b}
                         for i, h, r, b in zip(pr.id, hyps, refs, f1.tolist())]
            print(f"scored {split} {system}", flush=True)
    d = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if rows else have
    d.to_csv(cache, index=False)
    return d


def table(root, split, systems, d):
    """Corpus chrF / BERTScore (mean and sd over seeds) + BLEU, ROUGE-L and output stats."""
    ct = corpus_table(d)
    runs = {f"{c}_s{s}": n for n, c in systems.items() for s in SEEDS}
    files = sorted((S / f"{root}_{split}").glob("decode_study*.csv"))
    extra = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(["run", "tag"])
    extra = extra[extra.run.isin(runs)].assign(system=lambda x: x.run.map(runs) + "|" + x.tag)
    cols = ["BLEU", "ROUGEL", "mean_length", "pct_repeated_bigram", "distinct_words"]
    agg = extra.groupby("system")[cols].mean().round(2)
    agg["BLEU_sd"] = extra.groupby("system").BLEU.std().round(2)
    agg["BERTScore_decode_study"] = extra.groupby("system").BERTScore_F1.mean().round(4)
    return ct.join(agg, on="system")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--final", required=True, help="E2 winner config name (run folders <name>_s42..44)")
    ap.add_argument("--lstm", required=True, help="LSTM-encoder config name")
    ap.add_argument("--root", default="H", help="prediction folders are sweeps/<root>_<split>")
    a = ap.parse_args()
    os.chdir(REPO_ROOT)
    out = S / a.root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    systems = {**FIXED, "final": a.final, "lstm": a.lstm}
    if a.split == "val":
        systems = {k: systems[k] for k in ("final", "lstm")}
    choice_file = out / "decoder_choice.json"
    if a.split == "test" and not choice_file.exists():
        raise SystemExit("run --split val first: the decoder is chosen on val")

    d = sentence_scores(a.root, a.split, systems, out)
    t = table(a.root, a.split, systems, d)
    t.to_csv(out / f"{a.split}_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    gap = (t.BERTScore - t.BERTScore_decode_study).abs().max()
    print(f"\nsentence-mean BERTScore vs decode_study corpus BERTScore: max |diff| {gap:.4f} (must be ~0)")

    if a.split == "val":
        fin = t[t.system.str.startswith("final|")].set_index("system").BERTScore
        best = fin.idxmax().split("|")[1]
        choice = {"decoder": best, "val_BERTScore": {k.split("|")[1]: v for k, v in fin.items()},
                  "rule": "highest mean val BERTScore of the final recipe over 3 seeds"}
        if choice_file.exists() and json.loads(choice_file.read_text())["decoder"] != best:
            raise SystemExit(f"decoder_choice.json already says {json.loads(choice_file.read_text())['decoder']}")
        choice_file.write_text(json.dumps(choice, indent=1))
        print("\ndecoder choice:", choice)
        pairs = [("final|" + best, "lstm|" + best), ("final|" + best, "final|" + SWEEP_TAG)]
    else:
        best = json.loads(choice_file.read_text())["decoder"]
        b3 = SWEEP_TAG
        pairs = [("final|" + best, "baseline|" + b3),       # everything
                 ("scaled|" + b3, "baseline|" + b3),        # x13 + </s> fix
                 ("tuned_hp|" + b3, "scaled|" + b3),        # E1 hyperparameter grid
                 ("final|" + b3, "tuned_hp|" + b3),         # E2 architecture
                 ("final|" + best, "final|" + b3),          # decoding
                 ("final|" + best, "lstm|" + best)]         # BiLSTM vs LSTM encoder
    rng = np.random.default_rng(0)
    present = set(d.system)
    boot = [bootstrap(d, x, y, rng) for x, y in pairs if x in present and y in present]
    (out / f"{a.split}_bootstrap.json").write_text(json.dumps(boot, indent=1))
    print("\n" + pd.DataFrame(boot).to_string(index=False))


if __name__ == "__main__":
    main()
