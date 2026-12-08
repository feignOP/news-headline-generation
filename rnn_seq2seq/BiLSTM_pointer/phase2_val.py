"""
Phase 2: VAL table for original (with the decoding fix), pointer, pointer + coverage.

Every model: beam 10, lp 0.6, bigram blocking, --block-adjacent (any casing), checkpoint best_bertscore.pt.
Columns: BERTScore, chrF, BLEU (shared/evaluate.py), back-to-back and content-word repeat rates,
mean p_gen and % of output words copied (copy part of P(word) > 0.5; pointer models), and rare-word
recall: headline words seen < 3 times in train headlines that appear in the article, % found in the
prediction (also split out: words never seen in train headlines = outside the target vocab).
p_gen and copy weight are recomputed by feeding each model its own output; the decoder state depends
only on the earlier words, so these are the values the decoder had while producing them.

Run from rnn_seq2seq/:   python BiLSTM_pointer/phase2_val.py
Writes BiLSTM_pointer/results/phase2/ (preds, .scores.json, phase2_val_runs.csv, phase2_val.csv). Resumable.
"""

import os
import time
from collections import Counter

import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict, decode_tag
from pointer_data import source_ext
from phase0_decode_fix import rep_stats, evaluate

OUT = REPO_ROOT / "BiLSTM_pointer/results/phase2"
RUNS = REPO_ROOT / "BiLSTM_pointer/runs"
BASE = REPO_ROOT / "BiLSTM_pointer/base_ckpts/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s{}"
SYSTEMS = {"original": [str(BASE).format(s) for s in (42, 43, 44)],
           "pointer": [str(RUNS / f"ptr_s{s}") for s in (42, 43, 44)],
           "pointer+coverage": [str(RUNS / f"cov_s{s}") for s in (42, 43, 44)]}
OPTS = dict(beam=10, length_penalty=0.6, block_repeat=True, block_adjacent=True)
TAG = decode_tag(10, False, 0.6, True, block_adjacent=True)
UNK_IDX, SOS_IDX, EOS_IDX = 1, 2, 3


@torch.no_grad()
def copy_stats(model, df, preds, sv, tv):
    """Mean p_gen over output words, and % of output words whose probability is > 50% copy."""
    V, p_gens, copied, n_words = len(tv), [], 0, 0
    dec = model.decoder
    for text, pred in zip(df["content_clean"], preds):
        s_ext, oovs = source_ext(text, tv)
        words = pred.split()
        seq = [tv[w] if w in tv else V + oovs.index(w) if w in oovs else UNK_IDX for w in words] + [EOS_IDX]
        src = torch.tensor([sp.encode_text(text, sv)])
        enc_outputs, enc_proj, mask, h, c = model.encode(src, torch.tensor([src.size(1)]))
        se = torch.tensor([s_ext])
        cov = torch.zeros(mask.shape) if dec.coverage else None
        prev = torch.tensor([SOS_IDX])
        for k, tok in enumerate(seq):
            logp, h, c, w = dec.step(prev, h, c, enc_outputs, enc_proj, mask, se, len(oovs), cov)
            if cov is not None:
                cov = cov + w
            if k < len(words):                                    # the final <EOS> step is not a word
                pg = dec.last_p_gen.item()
                copy = (1 - pg) * w[0][se[0] == tok].sum().item()
                p_gens.append(pg)
                copied += copy / logp[0, tok].exp().item() > 0.5
                n_words += 1
            prev = torch.tensor([tok])
    if not n_words:                                               # every prediction empty
        return {"mean_p_gen": float("nan"), "pct_copied": float("nan")}
    return {"mean_p_gen": round(sum(p_gens) / len(p_gens), 4), "pct_copied": round(100 * copied / n_words, 1)}


def rare_recall(df, preds, train_counts):
    rare = found = oov = oov_found = 0
    for ref, art, pred in zip(df["headline_clean"], df["content_clean"], preds):
        a, p = set(art.split()), set(pred.split())
        for w in set(ref.split()):
            if train_counts[w] < 3 and w in a:
                rare += 1
                found += w in p
                if train_counts[w] == 0:
                    oov += 1
                    oov_found += w in p
    return {"rare_recall": round(100 * found / rare, 1), "n_rare": rare,
            "oov_recall": round(100 * oov_found / oov, 1), "n_oov": oov}


def main():
    os.chdir(REPO_ROOT)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    train_df, val_df, _ = sp.load_datasets()
    counts = Counter(w for h in train_df["headline_clean"] for w in h.split())
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")
    rows = []
    for system, runs in SYSTEMS.items():
        for run in runs:
            model, cfg, sv, tv, run_dir = load_run(run, cpu, resources, ckpt="best_bertscore.pt")
            path = OUT / "preds" / run_dir.name / f"val_{TAG}.csv"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                t = time.time()
                preds, _ = predict(model, val_df, sv, tv, cpu, cfg.max_decode_len, **OPTS)
                pd.DataFrame({"id": val_df["id"], "prediction": preds}).to_csv(path, index=False)
                print(f"decoded {run_dir.name} in {time.time() - t:.0f}s", flush=True)
            preds = list(pd.read_csv(path, keep_default_na=False).prediction)
            sc = evaluate(path)
            row = {"system": system, "run": run_dir.name, "seed": cfg.seed,
                   "chrF": sc["chrF"], "BLEU": sc["BLEU"], "BERTScore_F1": sc["BERTScore_F1"],
                   **rep_stats(preds), **rare_recall(val_df, preds, counts)}
            if cfg.pointer:
                row.update(copy_stats(model, val_df, preds, sv, tv))
            rows.append(row)
            print(row, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "phase2_val_runs.csv", index=False)
    cols = ["chrF", "BLEU", "BERTScore_F1", "pct_adjacent_repeat", "pct_content_repeat",
            "mean_p_gen", "pct_copied", "rare_recall", "oov_recall"]
    g = d.groupby("system", sort=False)[cols]
    table = g.mean().round(4).join(g.std().round(4)[["chrF", "BLEU", "BERTScore_F1"]], rsuffix="_sd")
    table.to_csv(OUT / "phase2_val.csv")
    print(f"\n{d.n_rare.iloc[0]} rare headline words in their article ({d.n_oov.iloc[0]} outside the target vocab)")
    print(table.to_string())


if __name__ == "__main__":
    main()
