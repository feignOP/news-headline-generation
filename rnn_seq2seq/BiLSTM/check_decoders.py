"""
Tuning Phase A: decoder pass checks. Run from the repo root:

    python BiLSTM/check_decoders.py

Uses the existing checkpoint runs/bilstm_ft300_s42/best.pt (read only) and the val split, on CPU.
Writes BiLSTM/sweeps/A/decoder_checks.json. Nothing in runs/ is changed.

Required: temperature -> 0, top-k with k = 1, and top-p -> 0 each reproduce
greedy decoding exactly. Also checked: the new greedy / beam-3 code reproduces the Phase 5
prediction files; sampling is not secretly greedy and is reproducible from its seed; the repeat
block removes every repeated word pair; the length penalty moves output length the expected way;
the in-process chrF matches evaluate.py.
"""

import json
import os
import time

import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict
from decode_grid import has_repeated_bigram
from metrics import quick_chrf, rouge

RUN = "bilstm_ft300_s42"
OUT = REPO_ROOT / "BiLSTM/sweeps/A/decoder_checks.json"


def main():
    os.chdir(REPO_ROOT)
    cpu = torch.device("cpu")
    model, cfg, src_vocab, tgt_vocab, run_dir = load_run(RUN, cpu)
    _, val_df, _ = sp.load_datasets()
    ids = list(val_df["id"])
    L = cfg.max_decode_len

    def dec(**kw):
        t0 = time.time()
        preds, _ = predict(model, val_df, src_vocab, tgt_vocab, cpu, L, **kw)
        print(f"  decoded {kw or 'greedy'} in {time.time() - t0:.1f}s", flush=True)
        return preds

    def n_same(a, b):
        return sum(x == y for x, y in zip(a, b))

    def old_file(tag):
        return pd.read_csv(run_dir / f"val_preds_{tag}.csv", keep_default_na=False)["prediction"].tolist()

    checks, info = {}, {}
    N = len(val_df)

    print("Greedy and beam 3 vs the Phase 5 files")
    greedy = dec()
    beam3 = dec(beam=3)
    info["greedy_same_as_phase5"] = n_same(greedy, old_file("greedy"))
    info["beam3_same_as_phase5"] = n_same(beam3, old_file("beam3"))
    checks["new greedy == Phase 5 greedy file"] = info["greedy_same_as_phase5"] == N
    checks["new beam 3 (length_penalty 1.0) == Phase 5 beam3 file"] = info["beam3_same_as_phase5"] == N

    print("Sampling limits that must equal greedy")
    limits = {"temperature 1e-4": dict(temperature=1e-4),
              "top-k k=1 (T=1)": dict(top_k=1),
              "top-p p=1e-6 (T=1)": dict(top_p=1e-6)}
    for name, kw in limits.items():
        for seed in (0, 1):
            preds = dec(sample=True, sample_seed=seed, **kw)
            info[f"{name}, seed {seed}: same as greedy"] = n_same(preds, greedy)
            checks[f"{name}, sampling seed {seed} == greedy"] = n_same(preds, greedy) == N

    print("Sampling sanity")
    s1 = dec(sample=True, temperature=1.0, sample_seed=0)
    s1b = dec(sample=True, temperature=1.0, sample_seed=0)
    s2 = dec(sample=True, temperature=1.0, sample_seed=1)
    info["T=1 sampling: same as greedy"] = n_same(s1, greedy)
    info["T=1 sampling: seed 0 vs seed 1 same"] = n_same(s1, s2)
    checks["plain sampling (T=1) differs from greedy"] = n_same(s1, greedy) < N // 2
    checks["same sampling seed -> identical output"] = s1 == s1b
    checks["different sampling seed -> different output"] = n_same(s1, s2) < N

    print("Repeat block and length penalty")
    rep = lambda preds: round(100 * sum(has_repeated_bigram(p.split()) for p in preds) / N, 1)
    g_nr = dec(block_repeat=True)
    b_nr = dec(beam=3, block_repeat=True)
    s_nr = dec(sample=True, temperature=1.0, sample_seed=0, block_repeat=True)
    b_lp0 = dec(beam=3, length_penalty=0.0)
    mean_len = lambda preds: round(sum(len(p.split()) for p in preds) / N, 2)
    info.update({
        "% repeated bigram: greedy / +block": (rep(greedy), rep(g_nr)),
        "% repeated bigram: beam3 / +block": (rep(beam3), rep(b_nr)),
        "% repeated bigram: sample T=1 / +block": (rep(s1), rep(s_nr)),
        "mean length beam3: alpha=1 / alpha=0": (mean_len(beam3), mean_len(b_lp0)),
    })
    checks["repeat block: 0% repeated bigrams (greedy, beam 3, sampling)"] = rep(g_nr) == rep(b_nr) == rep(s_nr) == 0
    checks["length penalty alpha=0 gives shorter beam outputs than alpha=1"] = mean_len(b_lp0) < mean_len(beam3)

    print("Metric helpers")
    old_scores = json.loads((run_dir / "val_preds_greedy.scores.json").read_text())
    info["chrF greedy: metrics.quick_chrf / evaluate.py"] = (quick_chrf(ids, greedy), old_scores["chrF"])
    checks["quick_chrf == evaluate.py chrF"] = quick_chrf(ids, greedy) == old_scores["chrF"]
    refs = val_df["headline_clean"].tolist()
    perfect = rouge(ids, refs)
    info["ROUGE of references against themselves"] = perfect
    checks["ROUGE(ref, ref) = 100"] = all(v == 100.0 for v in perfect.values())
    info["chrF of each decoder"] = {
        "greedy": quick_chrf(ids, greedy), "beam3": quick_chrf(ids, beam3),
        "greedy+block": quick_chrf(ids, g_nr), "beam3+block": quick_chrf(ids, b_nr),
        "sample T=1": quick_chrf(ids, s1), "sample T=1+block": quick_chrf(ids, s_nr),
        "beam3 alpha=0": quick_chrf(ids, b_lp0)}

    print("\n===== INFO =====")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print("\n===== DECODER CHECKS =====")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    passed = all(checks.values())
    print("DECODER CHECKS:", "PASS" if passed else "FAIL")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checks": checks, "info": info, "passed": passed}, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
