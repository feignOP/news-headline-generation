"""
Tuning Phase G, parts 2-6: diagnostics on the winning model, on VAL only. No training.
(Part 1, the learning curve, and the no-attention ablation are training runs: sweeps/specs/G_train.json.)

Systems (3 seeds each; per-article scores are averaged over the 3 seeds):
  baseline_beam3     original settings (Adam 1e-3), original decoding (beam 3)      = before tuning
  baseline_beam10b   original settings, chosen decoding (beam 10 + repeated-pair block)
  winner_beam3       Adam 3e-3, original decoding
  winner_beam10b     Adam 3e-3, chosen decoding                                     = after tuning
  bilstm_p5 / lstm_p5  Phase 4/5 models (runs/, val-loss checkpoints, beam 3), for BiLSTM vs LSTM

  2. score by input     sentence chrF / BERTScore by article length, headline length, rare words
  3. attention          greedy+block decode with full weights: share on the first sentence,
                        argmax jumps between steps, normalized entropy (baseline vs winner)
  4. copying            how many copyable reference words (present in the article) the model produces
  5. significance       paired bootstrap (Koehn 2004), 1,000 resamples of articles
  6. error analysis     random 30 below-median predictions of the winner (seed 44), same signals as
                        Phase 6; labels are then assigned by reading them (sweeps/G/error_analysis.csv)

Run from the repo root (CPU only, so it can run next to a training sweep):
    python BiLSTM/phase_g_analysis.py
Writes sweeps/G/analysis/*.
"""

import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from sacrebleu.metrics import CHRF

from model import REPO_ROOT, sp
from decode import load_run, predict, write_preds, greedy_decode
import metrics

S = REPO_ROOT / "BiLSTM/sweeps"
OUT = S / "G/analysis"
WIN = ["C/C1_adam_lr3e-3_s42", "D/C1_adam_lr3e-3_s43", "D/C1_adam_lr3e-3_s44"]
BASE = ["B/baseline_s42", "B/baseline_s43", "D/baseline_s44"]
RARE = 5
N_BOOT = 1000


def pred_files():
    f = {"baseline_beam3": [S / r / "val_preds_beam3_best_bertscore.csv" for r in BASE],
         "baseline_beam10b": [S / "G/preds" / Path(r).name / "beam10_norep.csv" for r in BASE],
         "winner_beam3": [S / r / "val_preds_beam3_best_bertscore.csv" for r in WIN],
         "winner_beam10b": [S / "F/preds" / Path(r).name / "beam10_norep.csv" for r in WIN],
         "bilstm_p5": [REPO_ROOT / f"BiLSTM/runs/bilstm_ft300_s{s}/val_preds_beam3.csv" for s in (42, 43, 44)],
         "lstm_p5": [REPO_ROOT / f"BiLSTM/runs/lstm_ft300_s{s}/val_preds_beam3.csv" for s in (42, 43, 44)]}
    return f


def decode_baseline_beam10b(val_df, resources):
    cpu = torch.device("cpu")
    for r in BASE:
        out = S / "G/preds" / Path(r).name / "beam10_norep.csv"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        model, cfg, sv, tv, _ = load_run(str(S / r), cpu, resources, ckpt="best_bertscore.pt")
        p, _ = predict(model, val_df, sv, tv, cpu, cfg.max_decode_len, beam=10, block_repeat=True)
        write_preds(val_df, p, out)
        print("decoded", out)


def sentence_scores(files, val_df):
    """Per article and seed: sentence chrF, BERTScore F1 (same model/settings as evaluate.py, CPU)."""
    cache = OUT / "sentence_scores.csv"
    if cache.exists():
        return pd.read_csv(cache, keep_default_na=False)
    from bert_score import BERTScorer
    scorer = BERTScorer(lang="en", device="cpu")
    ids = list(val_df.id)
    rows = []
    for system, paths in files.items():
        for k, path in enumerate(paths):
            pr = pd.read_csv(path, keep_default_na=False).set_index("id").loc[ids, "prediction"]
            hyps, refs = metrics._aligned(ids, list(pr), "val")
            _, _, f1 = scorer.score(hyps, refs, batch_size=64)
            for i, h, r, b in zip(ids, hyps, refs, f1.tolist()):
                rows.append({"system": system, "seed_idx": k, "id": i, "hyp": h, "ref": r,
                             "chrF": sacrebleu.sentence_chrf(h, [r]).score, "BERTScore": b})
            print(f"scored {system} seed {k}: BERTScore {f1.mean():.4f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(cache, index=False)
    return d


def corpus_table(d):
    chrf = CHRF()
    rows = []
    for system, g in d.groupby("system", sort=False):
        per_seed = [(chrf.corpus_score(list(s.hyp), [list(s.ref)]).score, s.BERTScore.mean())
                    for _, s in g.groupby("seed_idx")]
        c, b = np.array(per_seed).T
        rows.append({"system": system, "chrF": round(c.mean(), 2), "chrF_sd": round(c.std(ddof=1), 2),
                     "BERTScore": round(b.mean(), 4), "BERTScore_sd": round(b.std(ddof=1), 4),
                     "rescaled": round(metrics.rescale_bertscore(b.mean()), 4)})
    return pd.DataFrame(rows)


def score_by_input(d, val_df, head_counts):
    art_len = val_df.set_index("id").content_clean.str.split().str.len()
    ref_words = val_df.set_index("id").headline_clean.str.split()
    feats = pd.DataFrame({
        "article_tokens": pd.cut(art_len, [0, 50, 60, 70, 200], labels=["<=50", "51-60", "61-70", ">70"]),
        "headline_tokens": pd.cut(ref_words.str.len(), [0, 7, 10, 13, 50], labels=["<=7", "8-10", "11-13", ">=14"]),
        "rare_ref_words": pd.cut(ref_words.map(lambda ws: sum(head_counts[w] <= RARE for w in ws)),
                                 [-1, 0, 1, 2, 50], labels=["0", "1", "2", "3+"])})
    per_article = d.groupby(["system", "id"])[["chrF", "BERTScore"]].mean().reset_index()
    out = []
    for feat in feats.columns:
        m = per_article.join(feats[feat], on="id")
        t = m.groupby([feat, "system"], observed=True)[["chrF", "BERTScore"]].mean().unstack("system")
        n = feats[feat].value_counts().sort_index()
        for level in t.index:
            row = {"feature": feat, "level": level, "n_articles": int(n[level])}
            for system in ("baseline_beam3", "winner_beam10b"):
                row[f"{system}_chrF"] = round(t.loc[level, ("chrF", system)], 2)
                row[f"{system}_BERTScore"] = round(t.loc[level, ("BERTScore", system)], 4)
            out.append(row)
    return pd.DataFrame(out)


def copy_analysis(d, val_df, head_counts, tgt_vocab):
    art = dict(zip(val_df.id, val_df.content_clean.map(lambda t: set(sp.glove_tokenize(t).split()))))
    rows = []
    for system, g in d.groupby("system", sort=False):
        tot = Counter()
        for r in g.itertuples():
            ref, hyp, a = r.ref.split(), set(r.hyp.split()), art[r.id]
            copyable = [w for w in ref if w in a]
            rare = [w for w in copyable if head_counts[w] <= RARE]
            tot["ref"] += len(ref); tot["copyable"] += len(copyable)
            tot["copied"] += sum(w in hyp for w in copyable)
            tot["rare"] += len(rare); tot["rare_copied"] += sum(w in hyp for w in rare)
            tot["hyp"] += len(r.hyp.split()); tot["hyp_in_article"] += sum(w in a for w in r.hyp.split())
            tot["ref_oov"] += sum(w not in tgt_vocab for w in ref)
        rows.append({"system": system,
                     "ref_words_in_article_%": round(100 * tot["copyable"] / tot["ref"], 1),
                     "copyable_ref_words_produced_%": round(100 * tot["copied"] / tot["copyable"], 1),
                     "rare_copyable_produced_%": round(100 * tot["rare_copied"] / max(tot["rare"], 1), 1),
                     "output_words_from_article_%": round(100 * tot["hyp_in_article"] / tot["hyp"], 1),
                     "ref_words_outside_target_vocab_%": round(100 * tot["ref_oov"] / tot["ref"], 2)})
    return pd.DataFrame(rows)


def attention_stats(val_df, resources):
    from torch.utils.data import DataLoader
    cpu = torch.device("cpu")
    rows = []
    for label, runs in (("baseline", BASE), ("winner", WIN)):
        for r in runs:
            model, cfg, sv, tv, _ = load_run(str(S / r), cpu, resources, ckpt="best_bertscore.pt")
            loader = DataLoader(sp.HeadlineDataset(val_df, sv, tv), batch_size=64, shuffle=False,
                                collate_fn=sp.collate_fn)
            first_sent, jumps, steps_total, ent = [], 0, 0, []
            texts = list(val_df.content_clean)
            k = 0
            eos = tv[sp.EOS_TOKEN]
            with torch.no_grad():
                for src, src_len, _ in loader:
                    ids, w = greedy_decode(model, src, src_len, cfg.max_decode_len, block_repeat=True)
                    for b in range(src.size(0)):
                        toks = texts[k].split(); k += 1
                        L = int(src_len[b])
                        first_end = next((i for i, t in enumerate(toks[:L]) if t == "."), L - 1) + 1
                        seq = ids[b].tolist()
                        T = seq.index(eos) + 1 if eos in seq else len(seq)
                        a = w[b, :T, :L]
                        first_sent.append(a[:, :first_end].sum(-1).mean().item())
                        am = a.argmax(-1).tolist()
                        jumps += sum(x != y for x, y in zip(am, am[1:])); steps_total += max(T - 1, 0)
                        p = a.clamp_min(1e-12)
                        ent.append(((-(p * p.log()).sum(-1)) / math.log(L)).mean().item())
            rows.append({"model": label, "run": r, "share_on_first_sentence": round(np.mean(first_sent), 3),
                         "argmax_changes_per_step": round(jumps / steps_total, 3),
                         "normalized_entropy": round(np.mean(ent), 3)})
            print("attention", r, rows[-1], flush=True)
    t = pd.DataFrame(rows)
    return t, t.groupby("model")[["share_on_first_sentence", "argmax_changes_per_step", "normalized_entropy"]].agg(["mean", "std"]).round(3)


def bootstrap(d, a, b, rng):
    """Paired bootstrap of system a - system b over articles; each article carries its 3 seeds."""
    chrf = CHRF()
    stats, bert = {}, {}
    ids = None
    for s in (a, b):
        g = d[d.system == s].sort_values(["id", "seed_idx"])
        st = np.array(chrf._extract_corpus_statistics(list(g.hyp), [list(g.ref)]))
        n_seed = g.seed_idx.nunique()
        stats[s] = st.reshape(-1, n_seed, st.shape[1]).sum(1)           # per article, summed over seeds
        bert[s] = g.BERTScore.values.reshape(-1, n_seed).mean(1)
        ids = g.id.values[::n_seed]
    n = len(ids)
    score = lambda s, idx: chrf._compute_score_from_stats(list(stats[s][idx].sum(0))).score
    full = np.arange(n)
    d_chrf, d_bert = score(a, full) - score(b, full), bert[a].mean() - bert[b].mean()
    bc, bb = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        bc.append(score(a, idx) - score(b, idx)); bb.append(bert[a][idx].mean() - bert[b][idx].mean())
    bc, bb = np.array(bc), np.array(bb)
    return {"a": a, "b": b, "delta_chrF": round(d_chrf, 2),
            "chrF_95CI": [round(x, 2) for x in np.percentile(bc, [2.5, 97.5])], "p_chrF": round((bc <= 0).mean(), 4),
            "delta_BERTScore": round(d_bert, 4),
            "BERTScore_95CI": [round(x, 4) for x in np.percentile(bb, [2.5, 97.5])], "p_BERTScore": round((bb <= 0).mean(), 4)}


def error_sample(d, val_df, head_counts):
    g = d[(d.system == "winner_beam10b") & (d.seed_idx == 2)].merge(
        val_df[["id", "content_clean", "headline"]], on="id")
    preds = Counter(g.hyp)
    rows = []
    for r in g.itertuples():
        p, ref, art = r.hyp.split(), r.ref.split(), set(sp.glove_tokenize(r.content_clean).split())
        missed = [w for w in ref if w in art and head_counts[w] <= RARE and w not in p]
        rows.append({"id": r.id, "chrF": round(r.chrF, 1), "BERTScore": round(r.BERTScore, 4),
                     "reference": r.ref, "prediction": r.hyp,
                     "repeated_bigram": len(set(zip(p, p[1:]))) != len(p[1:]), "n_unk": p.count("<UNK>"),
                     "missed_specific": " ".join(dict.fromkeys(missed)), "pred_count": preds[r.hyp],
                     "article": r.content_clean})
    a = pd.DataFrame(rows)
    below = a[a.chrF < a.chrF.median()]
    return a, below.sample(30, random_state=0).sort_values("id")


def main():
    os.chdir(REPO_ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))     # leave CPU for a running sweep
    train_df, val_df, _ = sp.load_datasets()
    head_counts = Counter(w for h in train_df.headline_clean for w in h.split())
    resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    decode_baseline_beam10b(val_df, resources)

    d = sentence_scores(pred_files(), val_df)
    ct = corpus_table(d)
    ct.to_csv(OUT / "corpus_scores.csv", index=False)
    print("\n" + ct.to_string(index=False))

    sbi = score_by_input(d, val_df, head_counts)
    sbi.to_csv(OUT / "score_by_input.csv", index=False)
    print("\n" + sbi.to_string(index=False))

    cp = copy_analysis(d, val_df, head_counts, resources[1])
    cp.to_csv(OUT / "copy_analysis.csv", index=False)
    print("\n" + cp.to_string(index=False))

    rng = np.random.default_rng(0)
    tests = [bootstrap(d, *pair, rng) for pair in [
        ("winner_beam10b", "baseline_beam3"),        # after vs before tuning (everything)
        ("winner_beam3", "baseline_beam3"),          # training settings only
        ("winner_beam10b", "winner_beam3"),          # decoding only
        ("bilstm_p5", "lstm_p5")]]                   # Phase 4 encoder comparison
    (OUT / "bootstrap.json").write_text(json.dumps(tests, indent=2))
    print("\n" + pd.DataFrame(tests).to_string(index=False))

    at, at_sum = attention_stats(val_df, resources)
    at.to_csv(OUT / "attention_stats.csv", index=False)
    print("\n" + at_sum.to_string())

    all_rows, sample = error_sample(d, val_df, head_counts)
    sample.to_csv(OUT / "error_sample_candidates.csv", index=False)
    print(f"\nwinner s44, whole val: mean sentence chrF {all_rows.chrF.mean():.1f}, "
          f"repeated bigram {all_rows.repeated_bigram.mean():.0%}, <UNK> {int(all_rows.n_unk.sum())}, "
          f"with missed specific words {(all_rows.missed_specific != '').mean():.0%}, "
          f"most common prediction x{max(Counter(all_rows.prediction).values())}")


if __name__ == "__main__":
    main()
