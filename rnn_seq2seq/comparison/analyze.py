"""
Scoring and tables for the architecture comparison.
Run from rnn_seq2seq/ on a GPU cluster (scores must come from the GPU run of shared/evaluate.py):

    env/bin/python comparison/analyze.py
    env/bin/python comparison/analyze.py --preds-root <dir> --out <dir>      # testing on other files

Input: every <preds-root>/<ID>/<split>_<ckpt>_<mode>.csv, ckpt = best | best_bertscore,
mode = D2 | D2u | D2r | own. Each file is scored with shared/evaluate.py (skipped when its .scores.json
exists), then the prediction-text statistics are added (rep_stats from BiLSTM_pointer/phase0_decode_fix,
rare_recall from BiLSTM_pointer/phase2_val, by import) and per-word copy statistics from the .npz.
Output (<out>, default comparison/results): all_runs.csv, tables/T1..T8 (.md + .csv), examples.md,
example_ids.txt, bootstrap.csv, sentence_scores.csv, acceptance.md, figures/.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # rnn_seq2seq/
COMP = ROOT / "comparison"
sys.path.insert(0, str(ROOT / "BiLSTM_pointer"))
sys.path.insert(0, str(COMP))
from phase0_decode_fix import rep_stats   # noqa: E402
from phase2_val import rare_recall         # noqa: E402
import metrics                             # noqa: E402  (BiLSTM_pointer: references exactly as evaluate.py)

from runs import RUNS                       # noqa: E402

# reproduction / reference rows (not decoded here)
ORIG_VAL_BERT = {"A3": ("BiLSTM/sweeps/H_enc/lstm_final_s42/result.json", 0.8665),
                 "A4": ("BiLSTM/sweeps/E2/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42/result.json", 0.867)}
REFERENCE_ROWS = {
    "A4 original (GPU, D2)": {"source": "BiLSTM_pointer/results/final_test/small_test_runs.csv: FastText best + fix, s42",
                                "BLEU_D2": 2.85, "chrF_D2": 22.27, "BERTScore_F1_D2": 0.8732},
    "A3 original (GPU, beam10 lp0.6 pair block only)": {"source": "BiLSTM/sweeps/H_test/preds/lstm_final_s42/test_beam10_lp0.6_norep.csv"},
    "G Tikul Colab (beam 3 + blocking)": {"BLEU_D2": 8.86, "chrF_D2": 35.43, "BERTScore_F1_D2": 0.8888},
    "R Ihina Colab M4 (beam 4)": {"BLEU_D2": 0.11, "chrF_D2": 9.94, "BERTScore_F1_D2": 0.8253},
}
FILE_RE = re.compile(r"^(val|test)_(best|best_bertscore|best_chrf)_(D2|D2u|D2r|own)\.csv$")
SCORE_COLS = ["BLEU", "chrF", "BERTScore_P", "BERTScore_R", "BERTScore_F1"]


# ------------------------------------------------------------ scoring and statistics

def score(path, split):
    out = path.with_suffix(".scores.json")
    if not out.exists():
        subprocess.run([sys.executable, "shared/evaluate.py", str(path), "--split", split],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def load_npz(p):
    """Every field of an .npz, read now. The GRU decodes run in env_tf (numpy 2), which pickles object arrays
    under numpy._core; under numpy 1 (this env) those names are mapped to numpy.core while reading only."""
    added = []
    if not hasattr(np, "_core"):
        import numpy.core.multiarray  # noqa: F401
        import numpy.core.numeric  # noqa: F401
        for new, old in (("numpy._core", np.core), ("numpy._core.multiarray", np.core.multiarray),
                         ("numpy._core.numeric", np.core.numeric)):
            if new not in sys.modules:
                sys.modules[new] = old
                added.append(new)
    try:
        with np.load(p, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    finally:
        for new in added:
            del sys.modules[new]


def npz_stats(path):
    p = Path(str(path) + ".npz")
    if not p.exists():
        return {}
    d = load_npz(p)
    out = {"n_unk_replaced": int(d["n_unk_replaced"])}
    if "p_gen" in d:
        pg = np.concatenate([np.asarray(x, dtype=float) for x in d["p_gen"]] or [np.array([])])
        cs = np.concatenate([np.asarray(x, dtype=float) for x in d["copy_share"]] or [np.array([])])
        if pg.size and not np.isnan(pg).all():
            out["mean_p_gen"] = round(float(np.nanmean(pg)), 4)
            out["pct_copied"] = round(100 * float(np.nanmean(cs > 0.5)), 1)
    ent = np.concatenate([np.asarray(x, dtype=float) for x in d["attn_entropy"]] or [np.array([])])
    if ent.size:
        out["mean_attn_entropy"] = round(float(ent.mean()), 3)
    return out


def text_stats(preds, df, counts):
    toks = [p.split() for p in preds]
    n_tok = sum(len(t) for t in toks)
    ref_len = df["headline_clean"].str.split().str.len().mean()
    c = Counter(preds)
    return {**rep_stats(preds),
            "unique_pct": round(100 * len(c) / len(preds), 1),
            "top1_pct": round(100 * c.most_common(1)[0][1] / len(preds), 1),
            "mean_len": round(n_tok / len(preds), 2),
            "len_ratio": round(n_tok / len(preds) / ref_len, 3),
            "pct_unk": round(100 * sum(t.count("<UNK>") for t in toks) / max(n_tok, 1), 2),
            "n_empty": sum(p == "" for p in preds),
            **{k: v for k, v in rare_recall(df, preds, counts).items()}}


def ckpt_epoch(rid, ckpt):
    block, run, *_ = RUNS[rid]
    run = ROOT / run
    if block == "D":   # Ihina's notebook (comparison/rnn_v2): epochs written by its Part 12
        f = run / "epochs.json"
        return json.loads(f.read_text()).get(ckpt) if f.exists() else None
    if block == "B":
        f = run / ("best_loss" if ckpt == "best" else "best_bertscore") / "checkpoint"
        m = re.search(r"ckpt-(\d+)", f.read_text()) if f.exists() else None
        return int(m.group(1)) if m else None
    f = run / f"{ckpt}.pt"
    if not f.exists():
        return None
    import torch
    return int(torch.load(f, map_location="cpu", weights_only=False)["epoch"])


def run_meta(rid):
    block, run, label, enc, ptr = RUNS[rid]
    run = ROOT / run
    meta = {"label": label, "block": block, "encoder": enc, "copy": ptr}
    if block == "A":
        counts = json.loads((COMP / "arch/param_counts.json").read_text()) if (COMP / "arch/param_counts.json").exists() else {}
        meta["trainable_params"] = counts.get(rid, {}).get("trainable")
    elif (run / "config.json").exists():
        meta["trainable_params"] = json.loads((run / "config.json").read_text()).get("trainable_params")
    if (run / "log.csv").exists():
        log = pd.read_csv(run / "log.csv")
        meta["epochs_run"] = len(log)
        meta["sec_per_epoch"] = round(float(log["seconds"].mean()), 1)
        col = "val_bertscore_greedy"
        meta["best_val_bertscore_greedy"] = float(pd.to_numeric(log[col], errors="coerce").max()) if col in log else None
    for ck in ("best", "best_bertscore") + (("best_chrf",) if block == "D" else ()):
        meta[f"epoch_{ck}"] = ckpt_epoch(rid, ck)
    return meta


def collect(preds_root, data, counts):
    rows = []
    for d in sorted(p for p in preds_root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.csv")):
            m = FILE_RE.match(f.name)
            if not m:
                continue
            split, ckpt, mode = m.groups()
            pr = pd.read_csv(f, keep_default_na=False)
            df = data[split]
            if list(pr.id) != list(df.id):
                pr = pr.set_index("id").loc[df.id].reset_index()
            preds = [str(p) for p in pr.prediction]
            s = score(f, split)
            row = {"id": d.name, "split": split, "ckpt": ckpt, "mode": mode, "file": os.path.relpath(f, ROOT),
                   **{k: s.get(k) for k in SCORE_COLS + ["BLEU_lc", "chrF_lc"]},
                   **text_stats(preds, df, counts), **npz_stats(f)}
            if d.name in RUNS:
                row.update(run_meta(d.name))
            rows.append(row)
            print(f"{d.name:4s} {split:4s} {ckpt:14s} {mode:4s} chrF {row['chrF']} BERTScore {row['BERTScore_F1']}",
                  flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------ tables

def get(df, rid, split="test", ckpt="best_bertscore", mode="D2", col=None):
    r = df[(df.id == rid) & (df.split == split) & (df.ckpt == ckpt) & (df["mode"] == mode)]
    if r.empty:
        return None if col else {}
    return r.iloc[0][col] if col else r.iloc[0].to_dict()


def model_row(df, rid, extra_copy=False):
    m = RUNS.get(rid, ("?", "", rid, "", False))
    d2 = get(df, rid)
    row = {"ID": rid, "Model": m[2], "Encoder": m[3], "Trainable params": d2.get("trainable_params"),
           "Epoch": d2.get("epoch_best_bertscore"), "s/epoch": d2.get("sec_per_epoch")}
    for mode in ("D2", "D2u"):
        row[f"Val BERTScore {mode}"] = get(df, rid, "val", mode=mode, col="BERTScore_F1")
        r = get(df, rid, mode=mode)
        for c, name in [("BLEU", "BLEU"), ("chrF", "chrF"), ("BERTScore_P", "BERTScore P"),
                        ("BERTScore_R", "R"), ("BERTScore_F1", "F1")]:
            row[f"{name} {mode}"] = r.get(c)
    for c, name in [("unique_pct", "Unique %"), ("top1_pct", "Top-1 %"), ("pct_adjacent_repeat", "Adj. repeat %"),
                    ("len_ratio", "Len ratio"), ("rare_recall", "Rare recall"), ("oov_recall", "OOV recall"),
                    ("pct_unk", "UNK % (D2)")]:
        row[name] = d2.get(c)
    row["UNK replaced (D2u)"] = get(df, rid, mode="D2u").get("n_unk_replaced")
    if extra_copy:
        row["% copied"] = d2.get("pct_copied")
        row["mean p_gen"] = d2.get("mean_p_gen")
    return row


def md_table(t):
    fmt = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:,}" if isinstance(v, (int, np.integer)) and abs(v) > 9999 else str(v))   # noqa: E731
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def write(table, name, out, note=""):
    t = pd.DataFrame(table)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "tables" / f"{name}.csv", index=False)
    md = f"# {name}\n\n{note}\n\n" + (md_table(t) if not t.empty else "(no rows yet)") + "\n"
    (out / "tables" / f"{name}.md").write_text(md)
    return t


def tables(df, out):
    present = set(df.id)
    write([model_row(df, r) for r in ("A1", "A2", "A3", "A4") if r in present]
          + [{"ID": "A4 orig", "Model": "original run (grey)", "BLEU D2": 2.85, "chrF D2": 22.27, "F1 D2": 0.8732,
              "Val BERTScore D2": None}],
          "T1_architecture_no_pointer", out,
          "Test, best_bertscore checkpoint. Score columns twice: D2 and D2u. Last row: the original A4 run "
          "(BiLSTM_pointer/results/final_test/small_test_runs.csv, FastText best + fix s42), reproduction reference.")
    write([model_row(df, r, True) for r in ("A5", "A6", "A7", "A8") if r in present], "T2_architecture_pointer", out,
          "Test, best_bertscore. % copied = output words whose probability is > 50% copy; mean p_gen over output words.")
    t3 = []
    for enc, a, b in [("RNN", "A5", "A1"), ("GRU", "A6", "A2"), ("LSTM", "A7", "A3"), ("BiLSTM", "A8", "A4"),
                      ("RNN (Ihina's recipe)", "I2", "I1")]:
        row = {"Encoder": enc}
        for mode in ("D2", "D2u"):
            pa, pb = get(df, a, mode=mode), get(df, b, mode=mode)
            for c, n in [("BLEU", "BLEU"), ("chrF", "chrF"), ("BERTScore_F1", "BERTScore"),
                         ("rare_recall", "rare recall"), ("oov_recall", "OOV recall")]:
                row[f"Δ {n} {mode}"] = round(pa[c] - pb[c], 4) if pa and pb and pa.get(c) is not None else None
        t3.append(row)
    write(t3, "T3_copy_effect", out, "Pointer minus no pointer, test, best_bertscore.")

    t4 = []
    for rid in RUNS:
        if rid not in present:
            continue
        row = {"ID": rid, "Model": RUNS[rid][2]}
        for ck in ("best", "best_bertscore"):
            r = get(df, rid, ckpt=ck)
            row[f"epoch {ck}"] = r.get(f"epoch_{ck}")
            row[f"val BERTScore {ck}"] = get(df, rid, "val", ck, "D2", "BERTScore_F1")
            row[f"test chrF {ck}"] = r.get("chrF")
            row[f"test BERTScore {ck}"] = r.get("BERTScore_F1")
        t4.append(row)
    t4 = pd.DataFrame(t4)
    note = "D2. best = lowest val loss, best_bertscore = highest greedy val BERTScore (the reported model)."
    if not t4.empty:
        for blk in "ABCD":
            sub = t4[t4.ID.str[0] == {"A": "A", "B": "G", "C": "R", "D": "I"}[blk]]
            if len(sub) > 1:
                r1 = list(sub.sort_values("test BERTScore best", ascending=False).ID)
                r2 = list(sub.sort_values("test BERTScore best_bertscore", ascending=False).ID)
                note += f"\n\nBlock {blk} ranking by test BERTScore: best {r1} | best_bertscore {r2} | " \
                        f"{'same' if r1 == r2 else 'CHANGES'}"
    write(t4, "T4_checkpoint_rule", out, note)

    t5 = [model_row(df, r, True) for r in ("G0", "G1", "G2", "G3", "G4") if r in present]
    own = get(df, "G0", ckpt="best", mode="own")
    if own:
        t5.append({"ID": "G0 own", "Model": "G0 best_loss, his decoding (beam 3, lp 1, his block, min len 3, UNK replace)",
                   "BLEU D2": own["BLEU"], "chrF D2": own["chrF"], "F1 D2": own["BERTScore_F1"]})
    t5.append({"ID": "ref", "Model": "Tikul's Colab numbers (beam 3 + blocking)", "BLEU D2": 8.86, "chrF D2": 35.43,
               "F1 D2": 0.8888})
    write(t5, "T5_tikul_gru", out, "Test, best_bertscore, D2 and D2u; G0 own and the Colab reference in the D2 columns.")
    t6 = [model_row(df, r) for r in ("R0", "R1", "R2", "R3") if r in present]
    own = get(df, "R0", ckpt="best", mode="own")
    if own:
        t6.append({"ID": "R0 own", "Model": "R0 best (val loss), her decoding (beam 4, lp 0.6 GNMT)",
                   "BLEU D2": own["BLEU"], "chrF D2": own["chrF"], "F1 D2": own["BERTScore_F1"]})
    t6.append({"ID": "ref", "Model": "Ihina's Colab M4 numbers (beam 4)", "BLEU D2": 0.11, "chrF D2": 9.94,
               "F1 D2": 0.8253})
    t6 += [model_row(df, r, r == "I2") for r in ("I1", "I2") if r in present]
    for r, ref in (("I1", (3.41, 20.38, 0.8631)), ("I2", (11.39, 36.78, 0.8961))):
        own = get(df, r, ckpt="best_chrf", mode="own")
        if own:
            t6.append({"ID": f"{r} own", "Model": f"{r} best val chrF (her rule), her beam (size chosen on val, lp 1, "
                       "min len 3, no blocking)", "BLEU D2": own["BLEU"], "chrF D2": own["chrF"], "F1 D2": own["BERTScore_F1"]})
        if r in present:
            t6.append({"ID": f"{r} ref", "Model": "Ihina's own numbers (her notebook, beam 8)", "BLEU D2": ref[0],
                       "chrF D2": ref[1], "F1 D2": ref[2]})
    write(t6, "T6_ihina_rnn", out, "Test, best_bertscore, D2 and D2u; R0 own and the Colab reference in the D2 columns. "
          "I1/I2: her new notebook (comparison/rnn_v2), with her own decoding and her reported numbers in the D2 columns.")
    write([model_row(df, r, True) for r in ("R0", "R3", "I1", "A1", "I2", "A5", "G0", "G3", "A6") if r in present],
          "T7_as_built_vs_one_recipe", out, "RNN: R0 (old M4) vs R3 (x13 + Bahdanau) vs I1 (her new recipe) vs A1 (team "
          "recipe); I2 (her recipe + pointer) vs A5 (team recipe + pointer). "
          "GRU: G0 (as built) vs G3 (512, x13) vs A6 (team recipe + pointer).")
    t8 = []
    for rid in RUNS:
        a, b = get(df, rid, mode="D2r"), get(df, rid, mode="D2")
        if not a or not b:
            continue
        row = {"ID": rid, "Model": RUNS[rid][2]}
        for c, n in [("pct_adjacent_repeat", "adj. repeat %"), ("pct_content_repeat", "content repeat %"),
                     ("unique_pct", "unique %"), ("top1_pct", "top-1 %"), ("mean_len", "mean length"),
                     ("chrF", "chrF"), ("BERTScore_F1", "BERTScore")]:
            row[f"{n} D2r"], row[f"{n} D2"] = a[c], b[c]
            row[f"Δ {n}"] = round(b[c] - a[c], 4)
        t8.append(row)
    write(t8, "T8_repetition", out, "Test, best_bertscore. D2r = beam 10, lp 0.6, no blocking; Δ = D2 - D2r "
          "(what blocking changes).")


# ------------------------------------------------------------ examples, bootstrap, acceptance

def examples(df, data, preds_root, out):
    ids_file = out / "example_ids.txt"
    if ids_file.exists():
        ids = [int(x) for x in ids_file.read_text().split()]
    else:
        ids = sorted(data["test"].id.sample(6, random_state=0).tolist())
        ids_file.write_text("\n".join(map(str, ids)) + "\n")
    test = data["test"].set_index("id")
    lines = ["# Examples: 6 test articles (ids drawn once, seed 0)\n",
             "Headlines: test, best_bertscore, D2 (and D2u where it differs).\n"]
    for i in ids:
        lines += [f"## id {i}\n", f"**Article:** {test.loc[i, 'content_clean']}\n",
                  f"**Reference:** {test.loc[i, 'headline_clean']}\n", "| ID | Model | D2 | D2u |", "|---|---|---|---|"]
        for rid in RUNS:
            f2 = preds_root / rid / "test_best_bertscore_D2.csv"
            if not f2.exists():
                continue
            p2 = pd.read_csv(f2, keep_default_na=False).set_index("id").prediction
            fu = preds_root / rid / "test_best_bertscore_D2u.csv"
            pu = pd.read_csv(fu, keep_default_na=False).set_index("id").prediction if fu.exists() else p2
            lines.append(f"| {rid} | {RUNS[rid][2]} | {p2.loc[i]} | {'' if pu.loc[i] == p2.loc[i] else pu.loc[i]} |")
        lines.append("")
    (out / "examples.md").write_text("\n".join(lines))


def sentence_scores(preds_root, out, systems):
    """Sentence chrF and BERTScore F1 (evaluate.py settings) for test best_bertscore D2/D2u of `systems`."""
    import sacrebleu
    cache = out / "sentence_scores.csv"
    have = pd.read_csv(cache, keep_default_na=False) if cache.exists() else pd.DataFrame(columns=["system"])
    rows, scorer = [], None
    for rid in systems:
        for mode in ("D2", "D2u"):
            name, f = f"{rid}|{mode}", preds_root / rid / f"test_best_bertscore_{mode}.csv"
            if name in set(have.system) or not f.exists():
                continue
            if scorer is None:
                import torch
                from bert_score import BERTScorer
                scorer = BERTScorer(lang="en", device="cuda" if torch.cuda.is_available() else "cpu")
            pr = pd.read_csv(f, keep_default_na=False)
            hyps, refs = metrics._aligned(list(pr.id), [str(p) for p in pr.prediction], "test")
            _, _, f1 = scorer.score(hyps, refs, batch_size=64)
            rows += [{"system": name, "id": i, "hyp": h, "ref": r, "chrF": sacrebleu.sentence_chrf(h, [r]).score,
                      "BERTScore": b} for i, h, r, b in zip(pr.id, hyps, refs, f1.tolist())]
            print(f"sentence scores {name}", flush=True)
    d = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if rows else have
    d.to_csv(cache, index=False)
    return d


def bootstrap(d, a, b, n_boot=1000, seed=0):
    """Paired bootstrap over articles (approach of BiLSTM/phase_g_analysis.bootstrap, one seed): corpus chrF
    from resampled sentence statistics, mean sentence BERTScore F1."""
    from sacrebleu.metrics import CHRF
    chrf = CHRF()
    rng = np.random.default_rng(seed)
    stats, bert = {}, {}
    for s in (a, b):
        g = d[d.system == s].sort_values("id")
        stats[s] = np.array(chrf._extract_corpus_statistics(list(g.hyp), [list(g.ref)]))
        bert[s] = g.BERTScore.values.astype(float)
    n = len(bert[a])
    sc = lambda s, idx: chrf._compute_score_from_stats(list(stats[s][idx].sum(0))).score   # noqa: E731
    full = np.arange(n)
    bc, bb = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bc.append(sc(a, idx) - sc(b, idx))
        bb.append(bert[a][idx].mean() - bert[b][idx].mean())
    bc, bb = np.array(bc), np.array(bb)
    return {"a": a, "b": b, "delta_chrF": round(sc(a, full) - sc(b, full), 2),
            "chrF_95CI": [round(x, 2) for x in np.percentile(bc, [2.5, 97.5])],
            "p_chrF_a_not_better": round(float((bc <= 0).mean()), 4),
            "delta_BERTScore": round(float(bert[a].mean() - bert[b].mean()), 4),
            "BERTScore_95CI": [round(x, 4) for x in np.percentile(bb, [2.5, 97.5])],
            "p_BERTScore_a_not_better": round(float((bb <= 0).mean()), 4)}


PAIRS = [("A2", "A1"), ("A3", "A2"), ("A4", "A3"),            # T1 neighbours
         ("A6", "A5"), ("A7", "A6"), ("A8", "A7"),            # T2 neighbours
         ("A5", "A1"), ("A6", "A2"), ("A7", "A3"), ("A8", "A4"),   # T3: pointer vs none
         ("I2", "I1"), ("I1", "A1"), ("I2", "A5"),                   # Ihina's recipe vs the team recipe
         ("G2", "I1"), ("A3", "G2"), ("G1", "I2"), ("A7", "G1"),     # own models, shared input + decoding
         ("I2", "G1"), ("A7", "I2"), ("A8", "I2")]


def acceptance(df, out):
    lines, ok = ["# Acceptance checks after the GPU runs\n"], True
    for rid, want, ref in [("G0", 35.43, "Tikul Colab"), ("R0", 9.94, "Ihina Colab")]:
        got = get(df, rid, "test", "best", "own", "chrF")
        good = got is not None and abs(got - want) <= 1.5
        ok &= good
        lines.append(f"- [{'x' if good else ' '}] {rid} best + own decoding: test chrF {got} vs {want} ({ref}), "
                     f"tolerance 1.5 -> {'PASS' if good else 'FAIL'}")
    for rid, want in (("I1", 20.38), ("I2", 36.78)):
        if rid not in set(df.id):
            continue
        got = get(df, rid, "test", "best_chrf", "own", "chrF")
        good = got is not None and abs(got - want) <= 1.5
        ok &= good
        lines.append(f"- [{'x' if good else ' '}] {rid} best_chrf + her own decoding: test chrF {got} vs {want} "
                     f"(Ihina's notebook), tolerance 1.5 -> {'PASS' if good else 'FAIL'}")
    for rid, (path, want) in ORIG_VAL_BERT.items():
        meta = run_meta(rid) if (ROOT / RUNS[rid][1]).exists() else {}
        got = meta.get("best_val_bertscore_greedy")
        good = got is not None and abs(got - want) <= 0.003
        ok &= good
        lines.append(f"- [{'x' if good else ' '}] {rid} best_bertscore greedy val BERTScore {got} vs original {want} "
                     f"({path}), tolerance 0.003 -> {'PASS' if good else 'FAIL'}")
    lines.append(f"\nALL: {'PASS' if ok else 'FAIL'}")
    (out / "acceptance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


def figures(df, out):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed: figures skipped")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, block in enumerate("ABC"):
        for rid, (blk, run, label, *_) in RUNS.items():
            f = ROOT / run / "log.csv"
            if blk != block or not f.exists():
                continue
            log = pd.read_csv(f)
            y = pd.to_numeric(log["val_bertscore_greedy"], errors="coerce")
            ax[k].plot(log["epoch"], y, "o-", ms=3, label=f"{rid} {label}")
        ax[k].set(title=f"Block {block}: greedy val BERTScore", xlabel="epoch")
        ax[k].legend(fontsize=7)
        ax[k].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(out / "figures" / "val_bertscore_curves.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-root", default="comparison/preds")
    ap.add_argument("--out", default="comparison/results")
    ap.add_argument("--no-bootstrap", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    preds_root, out = ROOT / a.preds_root, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    data = {s: pd.read_csv(ROOT / "data" / f"{s}.csv", keep_default_na=False) for s in ("val", "test")}
    counts = Counter(w for h in pd.read_csv(ROOT / "data/train.csv", keep_default_na=False)["headline_clean"]
                     for w in h.split())
    df = collect(preds_root, data, counts)
    if df.empty:
        raise SystemExit(f"no prediction files under {preds_root}")
    df.to_csv(out / "all_runs.csv", index=False)
    tables(df, out)
    examples(df, data, preds_root, out)
    if not a.no_bootstrap:
        systems = sorted({x for p in PAIRS for x in p} & set(df.id))
        d = sentence_scores(preds_root, out, systems)
        boot = [{"mode": m, **bootstrap(d, f"{x}|{m}", f"{y}|{m}")} for x, y in PAIRS for m in ("D2", "D2u")
                if {f"{x}|{m}", f"{y}|{m}"} <= set(d.system)]
        pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False)
    figures(df, out)
    acceptance(df, out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
