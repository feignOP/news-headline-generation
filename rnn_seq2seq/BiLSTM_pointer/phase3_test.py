"""
Phase 3: TEST, once.

1. Decode test with the 9 models (original + fix, pointer, pointer + coverage; seeds 42-44), same decoding as
   Phase 2: beam 10, lp 0.6, bigram blocking, --block-adjacent (any casing), best_bertscore.pt.
2. One table: GloVe winner (models/lstm/sweeps/H, C1_adam_lr3e-3, beam10b), FastText best
   (BiLSTM/sweeps/H_test, beam10 lp0.6 norep), + decoding fix, + pointer, + pointer + coverage.
   The old prediction files are COPIED into results/phase3/preds/ and rescored there with shared/evaluate.py
   on this laptop, so every BERTScore in the table comes from the same scorer. Originals are untouched.
3. results/test_examples_with_pointer.json = copy of BiLSTM/results/test_examples_glove_vs_fasttext.json
   + seed-42 pointer (ptr, p_f1) and pointer + coverage (cov, c_f1); same word F1 as g_f1/f_f1
   (lowercase ASCII [a-z0-9]+ tokens, multiset overlap; reproduces all 2000 existing values).
4. results/phase3/examples.md: 10 test examples where the pointer copied a name or rare word that the original
   (the `ft` field) missed, and 5 where it did worse.

Run from rnn_seq2seq/:   python BiLSTM_pointer/phase3_test.py      (resumable)
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

import pandas as pd
import torch

from model import REPO_ROOT, sp
from decode import load_run, predict
from phase0_decode_fix import rep_stats
from phase2_val import SYSTEMS, OPTS, TAG, copy_stats, rare_recall

PROJECT = REPO_ROOT.parent
OUT = REPO_ROOT / "BiLSTM_pointer/results/phase3"
OLD = {"GloVe winner": [PROJECT / f"models/lstm/sweeps/H/preds/C1_adam_lr3e-3_s{s}/test_beam10b.csv" for s in (42, 43, 44)],
       "FastText best": [REPO_ROOT / f"BiLSTM/sweeps/H_test/preds/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s{s}/"
                         "test_beam10_lp0.6_norep.csv" for s in (42, 43, 44)]}
NAMES = {"original": "FastText best + fix", "pointer": "FastText best + pointer",
         "pointer+coverage": "FastText best + pointer + coverage"}
EXAMPLES_IN = REPO_ROOT / "BiLSTM/results/test_examples_glove_vs_fasttext.json"
EXAMPLES_OUT = REPO_ROOT / "BiLSTM_pointer/results/test_examples_with_pointer.json"


def evaluate_test(path):
    out = path.with_suffix(".scores.json")
    if not out.exists():
        subprocess.run([sys.executable, "shared/evaluate.py", str(path), "--split", "test"],
                       check=True, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(out.read_text())


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def word_f1(pred, ref):
    p, r = tok(pred), tok(ref)
    c = sum((Counter(p) & Counter(r)).values())
    if not c:
        return 0.0
    P, R = c / len(p), c / len(r)
    return round(2 * P * R / (P + R), 3)


def main():
    os.chdir(REPO_ROOT)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    train_df, _, test_df = sp.load_datasets()
    counts = Counter(w for h in train_df["headline_clean"] for w in h.split())
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    cpu = torch.device("cpu")
    rows, preds42 = [], {}

    for system, files in OLD.items():                       # rescore copies of the old test predictions
        for seed, src in zip((42, 43, 44), files):
            path = OUT / "preds" / f"{src.parent.name}" / src.name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, path)
            preds = list(pd.read_csv(path, keep_default_na=False).prediction)
            assert len(preds) == len(test_df)
            sc = evaluate_test(path)
            row = {"system": system, "run": src.parent.name, "seed": seed, "chrF": sc["chrF"], "BLEU": sc["BLEU"],
                   "BERTScore_F1": sc["BERTScore_F1"], **rep_stats(preds), **rare_recall(test_df, preds, counts)}
            rows.append(row)
            print(row, flush=True)

    for system, runs in SYSTEMS.items():
        for run in runs:
            model, cfg, sv, tv, run_dir = load_run(run, cpu, resources, ckpt="best_bertscore.pt")
            path = OUT / "preds" / run_dir.name / f"test_{TAG}.csv"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                t = time.time()
                preds, _ = predict(model, test_df, sv, tv, cpu, cfg.max_decode_len, **OPTS)
                pd.DataFrame({"id": test_df["id"], "prediction": preds}).to_csv(path, index=False)
                print(f"decoded {run_dir.name} in {time.time() - t:.0f}s", flush=True)
            preds = list(pd.read_csv(path, keep_default_na=False).prediction)
            sc = evaluate_test(path)
            row = {"system": NAMES[system], "run": run_dir.name, "seed": cfg.seed, "chrF": sc["chrF"],
                   "BLEU": sc["BLEU"], "BERTScore_F1": sc["BERTScore_F1"],
                   **rep_stats(preds), **rare_recall(test_df, preds, counts)}
            if cfg.pointer:
                row.update(copy_stats(model, test_df, preds, sv, tv))
            rows.append(row)
            print(row, flush=True)
            if cfg.seed == 42:
                preds42[system] = preds

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "phase3_test_runs.csv", index=False)
    cols = ["chrF", "BLEU", "BERTScore_F1", "pct_adjacent_repeat", "pct_content_repeat",
            "mean_p_gen", "pct_copied", "rare_recall", "oov_recall"]
    g = d.groupby("system", sort=False)[[c for c in cols if c in d]]
    table = g.mean().round(4).join(g.std().round(4)[["chrF", "BLEU", "BERTScore_F1"]], rsuffix="_sd")
    table.to_csv(OUT / "phase3_test.csv")
    print(f"\n{d.n_rare.iloc[0]} rare headline words in their article ({d.n_oov.iloc[0]} outside the target vocab)")
    print(table.to_string())

    # 3. examples JSON
    ex = json.loads(EXAMPLES_IN.read_text())
    assert [x["id"] for x in ex] == list(test_df["id"])
    bad = sum(word_f1(x["glove"], x["headline"]) != x["g_f1"] or word_f1(x["ft"], x["headline"]) != x["f_f1"] for x in ex)
    print(f"\nword F1 reproduces the existing g_f1/f_f1 fields: {2 * len(ex) - bad}/{2 * len(ex)}")
    for x, p, c in zip(ex, preds42["pointer"], preds42["pointer+coverage"]):
        x.update(ptr=p, p_f1=word_f1(p, x["headline"]), cov=c, c_f1=word_f1(c, x["headline"]))
    EXAMPLES_OUT.write_text(json.dumps(ex, indent=1, ensure_ascii=False))
    print(f"wrote {EXAMPLES_OUT.relative_to(REPO_ROOT)}")

    # 4. examples: pointer copied a name / rare word from the article that the original missed; and losses
    wins, losses = [], []
    for x, (_, r) in zip(ex, test_df.iterrows()):
        art, ref = set(r["content_clean"].split()), r["headline_clean"].split()
        ptr, ft = set(x["ptr"].split()), set(x["ft"].split())
        got = [w for w in dict.fromkeys(ref) if w in art and w in ptr and w not in ft
               and (counts[w] < 3 or (w[:1].isupper() and w.isalpha()))]
        gain = x["p_f1"] - x["f_f1"]
        if got and gain > 0:
            wins.append((len(got), gain, x, got))
        if gain < 0:
            losses.append((gain, x))
    wins.sort(key=lambda t: (-t[0], -t[1], t[2]["id"]))
    losses.sort(key=lambda t: (t[0], t[1]["id"]))
    lines = [f"# Phase 3 test examples (seed 42)\n",
             f"{len(wins)} test headlines where the pointer copied a name or rare word from the article that the "
             f"original missed and word F1 went up; {len(losses)} where pointer word F1 is lower than the original's.\n",
             "## Pointer copied a name / rare word the original got wrong\n"]
    for _, _, x, got in wins[:10]:
        lines += [f"**id {x['id']}**  copied: {', '.join(got)}", f"- reference: {x['headline']}",
                  f"- original:  {x['ft']}  (F1 {x['f_f1']})", f"- pointer:   {x['ptr']}  (F1 {x['p_f1']})",
                  f"- + coverage: {x['cov']}  (F1 {x['c_f1']})", ""]
    lines.append("## Pointer did worse\n")
    for _, x in losses[:5]:
        lines += [f"**id {x['id']}**", f"- reference: {x['headline']}", f"- original:  {x['ft']}  (F1 {x['f_f1']})",
                  f"- pointer:   {x['ptr']}  (F1 {x['p_f1']})", f"- + coverage: {x['cov']}  (F1 {x['c_f1']})",
                  f"- article: {x['content'][:300]}...", ""]
    (OUT / "examples.md").write_text("\n".join(lines))
    print(f"wrote {(OUT / 'examples.md').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
