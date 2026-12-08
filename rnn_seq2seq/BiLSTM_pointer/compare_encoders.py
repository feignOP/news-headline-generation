"""
BiLSTM vs LSTM encoder with the tuned recipe (Adam 3e-3, BERTScore checkpoint, beam 10 + block).
VAL only (Anand, Nov 15: compare on validation, not test).

  BiLSTM: the winner, 3 seeds (predictions already in sweeps/F/preds, sentence scores in
          sweeps/G/analysis/sentence_scores.csv)
  LSTM:   sweeps/H_encoder/lstm_encoder_s{42,43,44} (trained with sweeps/specs/H_encoder.json)

Run from the repo root:  python BiLSTM/compare_encoders.py   (--smoke: pipeline check)
Writes sweeps/H_encoder/{preds/,encoder_val.csv,encoder_bootstrap.json}.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import sacrebleu
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict, write_preds
import metrics
from phase_g_analysis import bootstrap, corpus_table

S = REPO_ROOT / "BiLSTM/sweeps"
OUT = S / "H_encoder"
SMOKE = "--smoke" in sys.argv          # pipeline check: the 1-epoch smoke run stands in for every seed
if SMOKE:
    OUT = S / "_smoke/H_encoder_compare"
SEEDS = (42, 43, 44)


def main():
    os.chdir(REPO_ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    _, val_df, _ = sp.load_datasets()
    ids = list(val_df.id)
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")
    from bert_score import BERTScorer
    scorer = BERTScorer(lang="en", device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    rows = []
    for k, s in enumerate(SEEDS):
        run = S / "_smoke/H_encoder_lstm_encoder_s42" if SMOKE else OUT / f"lstm_encoder_s{s}"
        path = OUT / "preds" / f"lstm_encoder_s{s}" / "val_beam10b.csv"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            model, cfg, sv, tv, _ = load_run(str(run), cpu, resources, ckpt="best_bertscore.pt")
            p, _ = predict(model, val_df, sv, tv, cpu, cfg.max_decode_len, beam=10, block_repeat=True)
            write_preds(val_df, p, path)
        pr = pd.read_csv(path, keep_default_na=False).set_index("id").loc[ids, "prediction"]
        hyps, refs = metrics._aligned(ids, list(pr), "val")
        _, _, f1 = scorer.score(hyps, refs, batch_size=64)
        for i, h, r, b in zip(ids, hyps, refs, f1.tolist()):
            rows.append({"system": "lstm_beam10b", "seed_idx": k, "id": i, "hyp": h, "ref": r,
                         "chrF": sacrebleu.sentence_chrf(h, [r]).score, "BERTScore": b})
        print(f"lstm s{s}: chrF {metrics.quick_chrf(ids, list(pr))}, BERTScore {f1.mean():.4f}", flush=True)

    g = pd.read_csv(S / "G/analysis/sentence_scores.csv", keep_default_na=False)
    d = pd.concat([g[g.system == "winner_beam10b"].replace({"winner_beam10b": "bilstm_beam10b"}),
                   pd.DataFrame(rows)], ignore_index=True)
    ct = corpus_table(d)
    ct.to_csv(OUT / "encoder_val.csv", index=False)
    print("\n" + ct.to_string(index=False))
    b = bootstrap(d, "bilstm_beam10b", "lstm_beam10b", np.random.default_rng(0))
    (OUT / "encoder_bootstrap.json").write_text(json.dumps(b, indent=1))
    print("\nBiLSTM - LSTM:", b)


if __name__ == "__main__":
    main()
