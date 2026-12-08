"""
Phase 1 checks (train + val only). Run from rnn_seq2seq/:
    python BiLSTM_pointer/pointer_checks.py
1. P sums to 1 (within 1e-5) on a real batch.
2. p_gen forced to 1 == the non-pointer model: same distribution, same loss, same decodes
   (seed-42 best checkpoint, 100 val articles, greedy and beam 10 lp 0.6 + both blocks).
3. A word not in the target vocab decodes correctly when attention is forced onto it.
4. Overfit 64 train examples for 200 steps (dropout 0, label smoothing 0 for this check only).
"""

import json
import os
import time

import torch
from torch.utils.data import DataLoader

from model import REPO_ROOT, sp, build_model
from config import Config, set_seed
from pointer_data import make_dataset, source_ext
from train import batch_loss, ext_to, make_optimizer
from decode import predict, greedy_decode, raw_to_preds

BASE = REPO_ROOT / "BiLSTM_pointer/base_ckpts/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42"
results = {}


def check(name, ok, detail=""):
    results[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def main():
    os.chdir(REPO_ROOT)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    cpu = torch.device("cpu")
    train_df, val_df, _ = sp.load_datasets()
    sv, tv = sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json")
    V = len(tv)
    base_cfg = Config.load(BASE / "config.json")
    state = torch.load(BASE / "best_bertscore.pt", map_location="cpu")["model"]

    base, _ = build_model(base_cfg, sv, tv)
    base.load_state_dict(state)
    ptr_cfg = Config(**{**base_cfg.__dict__, "pointer": True})
    ptr, _ = build_model(ptr_cfg, sv, tv)
    missing, unexpected = ptr.load_state_dict(state, strict=False)
    check("base checkpoint loads into the pointer model (only p_gen weights new)",
          set(missing) == {"decoder.p_gen_linear.weight", "decoder.p_gen_linear.bias"} and not unexpected,
          f"new: {missing}")
    base.eval(); ptr.eval()

    ds, collate = make_dataset(True, val_df, sv, tv)
    src, src_lengths, tgt, src_ext, tgt_ext, n_ext = next(iter(DataLoader(ds, batch_size=32, collate_fn=collate)))
    print(f"real val batch: src {tuple(src.shape)}, {n_ext} extended slots (max new words in one article), "
          f"gold UNK base {(tgt[:, 1:] == 1).sum().item()} -> pointer {(tgt_ext[:, 1:] == 1).sum().item()}, "
          f"gold extended ids {(tgt_ext >= V).sum().item()}")

    # 1. P sums to 1
    with torch.no_grad():
        logp, _ = ptr(src, src_lengths, tgt, src_ext=src_ext, n_ext=n_ext)
    real = tgt[:, 1:] != 0
    sums = logp.exp().sum(-1)[real]
    pg = ptr.decoder.last_p_gen
    check("1. P sums to 1 within 1e-5 on a real batch", (sums - 1).abs().max() < 1e-5,
          f"max |sum - 1| = {(sums - 1).abs().max():.2e}; p_gen (untrained) last step mean {pg.mean():.3f}")
    check("1b. P has width V + n_ext", logp.size(-1) == V + n_ext, f"{logp.size(-1)} = {V} + {n_ext}")

    # 2. p_gen forced to 1
    ptr.decoder.force_p_gen = 1.0
    with torch.no_grad():
        logp1, _ = ptr(src, src_lengths, tgt, src_ext=src_ext, n_ext=n_ext)
        logits0, _ = base(src, src_lengths, tgt)
        p0 = torch.softmax(logits0, -1)
        d = (logp1.exp()[..., :V] - p0).abs().max().item()
        ext_mass = logp1.exp()[..., V:].sum(-1).max().item() if n_ext else 0.0
        l_ptr = [batch_loss(ptr, src, src_lengths, tgt, 1.0, ls, (src_ext, tgt_ext, n_ext))[0].item() for ls in (0.0, 0.3)]
        l_base = [batch_loss(base, src, src_lengths, tgt, 1.0, ls)[0].item() for ls in (0.0, 0.3)]
    # the base loss counts <UNK> golds the pointer turns into extended ids; compare on rows with no extended gold
    rows = (tgt_ext[:, 1:] < V).all(1)
    with torch.no_grad():
        lp = [batch_loss(ptr, src[rows], src_lengths[rows], tgt[rows], 1.0, ls,
                         (src_ext[rows], tgt_ext[rows], n_ext))[0].item() for ls in (0.0, 0.3)]
        lb = [batch_loss(base, src[rows], src_lengths[rows], tgt[rows], 1.0, ls)[0].item() for ls in (0.0, 0.3)]
    check("2a. p_gen=1: P equals the base softmax (max |diff| < 1e-6), 0 mass on extended ids",
          d < 1e-6 and ext_mass < 1e-9, f"max |diff| {d:.2e}, extended mass {ext_mass:.1e}")
    check("2b. p_gen=1: loss equals the base loss (ls 0 and ls 0.3, rows without extended gold)",
          all(abs(a - b) / b < 1e-5 for a, b in zip(lp, lb)),
          f"{int(rows.sum())} rows: ls0 {lp[0]:.4f} vs {lb[0]:.4f}, ls0.3 {lp[1]:.4f} vs {lb[1]:.4f}")
    sub = val_df.iloc[:100]
    for name, opts in {"greedy": dict(beam=1),
                       "beam10 lp0.6 norep noadj": dict(beam=10, length_penalty=0.6, block_repeat=True,
                                                        block_adjacent=True)}.items():
        a = predict(base, sub, sv, tv, cpu, 25, **opts)[0]
        b = predict(ptr, sub, sv, tv, cpu, 25, **opts)[0]
        check(f"2c. p_gen=1: {name} decodes identical to the base model (100 val)", a == b,
              f"{sum(x == y for x, y in zip(a, b))}/100 identical")
    ptr.decoder.force_p_gen = None

    # 3. forced attention copies a word not in the target vocab
    for i in range(len(val_df)):
        text = val_df.iloc[i]["content_clean"]
        s_ext, oovs = source_ext(text, tv)
        names = [w for w in oovs if w[:1].isupper() and w.isalpha()]
        if names:
            break
    word = names[0]
    words = text.split() + ["<EOS>"]
    pos = words.index(word)
    schedule = [pos, len(words) - 1]                       # the name, then the article's <EOS>
    att = ptr.decoder.attention
    orig_forward = att.forward
    step = {"t": 0}

    def forced(s_prev, enc_proj, enc_outputs, mask, cov=None):
        ctx, w = orig_forward(s_prev, enc_proj, enc_outputs, mask, cov)
        one = torch.zeros_like(w)
        one[:, schedule[min(step["t"], 1)]] = 1.0
        step["t"] += 1
        return torch.bmm(one.unsqueeze(1), enc_outputs).squeeze(1), one
    att.forward = forced
    ptr.decoder.force_p_gen = 0.0
    src1 = torch.tensor([sp.encode_text(text, sv)])
    ids, w = greedy_decode(ptr, src1, torch.tensor([src1.size(1)]), 5, src_ext=torch.tensor([s_ext]), n_ext=len(oovs))
    pred = raw_to_preds([(ids[0].tolist(), w.argmax(-1)[0].tolist())], val_df.iloc[i:i + 1], tv, False)[0][0]
    att.forward = orig_forward
    ptr.decoder.force_p_gen = None
    check("3. forced attention + p_gen=0 copies a word not in the target vocab",
          pred == word, f"val id {val_df.iloc[i]['id']}: '{word}' (in tgt vocab: {word in tv}, ext id "
          f"{s_ext[pos]}) -> decoded '{pred}'")

    # 4. overfit 64 train examples, 200 steps
    set_seed(42)
    ocfg = Config(**{**ptr_cfg.__dict__, "dropout": 0.0, "label_smoothing": 0.0})
    model, _ = build_model(ocfg, sv, tv)
    small = train_df.iloc[:64]
    ds, collate = make_dataset(True, small, sv, tv)
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(42))
    opt = make_optimizer(ocfg, model.parameters())
    t0, n, losses = time.time(), 0, []
    while n < 200:
        for src, src_lengths, tgt, *ext in loader:
            model.train()
            ls, k = batch_loss(model, src, src_lengths, tgt, 1.0, 0.0, ext_to(ext, cpu))
            opt.zero_grad(); (ls / k).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ocfg.clip_norm); opt.step()
            n += 1
            losses.append((ls / k).item())
            if n in (1, 50, 100, 150, 200):
                print(f"  overfit step {n:3d}: loss {losses[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if n == 200:
                break
    model.eval()
    preds = predict(model, small, sv, tv, cpu, 25)[0]
    refs = list(small["headline_clean"])
    exact = sum(p == r for p, r in zip(preds, refs))
    # copied names: capitalised headline words that are in the article
    hit = tot = 0
    for p, r, a in zip(preds, refs, small["content_clean"]):
        art = set(a.split())
        for wd in r.split():
            if wd[:1].isupper() and wd.isalpha() and wd in art:
                tot += 1
                hit += wd in p.split()
    with torch.no_grad():
        s, l, t, se, te, ne = next(iter(DataLoader(ds, batch_size=64, collate_fn=collate)))
        model(s, l, t, src_ext=se, n_ext=ne)
    check("4a. overfit: loss near 0 after 200 steps", sum(losses[-10:]) / 10 < 0.1,
          f"mean of last 10 steps {sum(losses[-10:]) / 10:.4f}")
    check("4b. overfit: greedy reproduces the headlines and their article names",
          exact >= 60 and hit / tot >= 0.95,
          f"exact {exact}/64, names from the article recovered {hit}/{tot}")
    for p, r in list(zip(preds, refs))[:3]:
        print(f"    ref:  {r}\n    pred: {p}")

    print("\nALL PASS" if all(results.values()) else "\nSOME CHECKS FAILED")
    (REPO_ROOT / "BiLSTM_pointer/results").mkdir(exist_ok=True)
    (REPO_ROOT / "BiLSTM_pointer/results/phase1_checks.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
