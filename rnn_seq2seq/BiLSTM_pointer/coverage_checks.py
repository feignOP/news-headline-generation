"""
Phase 1b checks (train + val only). Run from rnn_seq2seq/:
    python BiLSTM_pointer/coverage_checks.py
The "pointer checkpoint" here is the seed-42 base checkpoint loaded into a pointer model (p_gen
weights at their seeded init), saved to a temporary file: the trained pointer comes in Phase 2.
"""

import json
import os

import torch
from torch.utils.data import DataLoader

from model import REPO_ROOT, sp, build_model
from config import Config, set_seed
from pointer_data import make_dataset, source_ext
from train import batch_loss, coverage_loss, load_init
from decode import predict, greedy_decode, beam_decode, EOS_IDX

BASE = REPO_ROOT / "BiLSTM_pointer/base_ckpts/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42"
results = {}


def check(name, ok, detail=""):
    results[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def cut(ids):
    return ids[:ids.index(EOS_IDX) + 1] if EOS_IDX in ids else ids


def main():
    os.chdir(REPO_ROOT)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    cpu = torch.device("cpu")
    _, val_df, _ = sp.load_datasets()
    sv, tv = sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json")
    base_cfg = Config.load(BASE / "config.json")
    ptr_cfg = Config(**{**base_cfg.__dict__, "pointer": True})
    set_seed(0)
    ptr, _ = build_model(ptr_cfg, sv, tv)
    ptr.load_state_dict(torch.load(BASE / "best_bertscore.pt", map_location="cpu")["model"], strict=False)
    ptr.eval()
    tmp = str(REPO_ROOT / "BiLSTM_pointer/results/_tmp_pointer_init.pt")
    torch.save({"model": ptr.state_dict(), "epoch": 0, "val_loss": 0.0}, tmp)

    # 1. loading a pointer checkpoint into a coverage model
    cov_cfg = Config(**{**ptr_cfg.__dict__, "coverage": True, "cov_lambda": 1.0, "init_ckpt": tmp})
    cov, _ = build_model(cov_cfg, sv, tv)
    load_init(cov, cov_cfg)
    cov.eval()
    Wc = cov.decoder.attention.W_cov.weight
    check("1. pointer checkpoint loads into the coverage model, w_cov initialised to 0",
          bool((Wc == 0).all()), f"w_cov shape {tuple(Wc.shape)}, max |w_cov| {Wc.abs().max():.1e}")
    try:
        bad = Config(**{**cov_cfg.__dict__, "init_ckpt": str(BASE / "best_bertscore.pt")})
        load_init(build_model(bad, sv, tv)[0], bad, log=lambda s: None)
        check("1b. a non-pointer checkpoint is refused (p_gen missing)", False)
    except ValueError as e:
        check("1b. a non-pointer checkpoint is refused (p_gen missing)", True, str(e)[:90] + "...")

    # 2. coverage loss on a toy batch
    pos = [0, 0, 1, 0]                                     # attend 0, 0 again, 1, back to 0
    attn = torch.zeros(1, 4, 3)
    attn[0, range(4), pos] = 1.0
    per_step = torch.minimum(attn, attn.cumsum(1) - attn).sum(-1)[0].tolist()
    total = coverage_loss(attn, torch.ones(1, 4, dtype=torch.bool)).item()
    check("2a. toy: coverage loss 0 at step 0, 1 each time a position is attended again",
          per_step == [0, 1, 0, 1] and total == 2, f"positions {pos} -> per step {per_step}, total {total}")
    soft = torch.tensor([[[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]])
    s_steps = torch.minimum(soft, soft.cumsum(1) - soft).sum(-1)[0].tolist()
    check("2b. toy: spread attention repeated -> 1.0, new position -> 0", s_steps == [0, 1, 0], f"per step {s_steps}")

    ds, collate = make_dataset(True, val_df, sv, tv)
    src, src_lengths, tgt, src_ext, tgt_ext, n_ext = next(iter(DataLoader(ds, batch_size=32, collate_fn=collate)))
    ext = (src_ext, tgt_ext, n_ext)
    with torch.no_grad():
        lp_p, at_p = ptr(src, src_lengths, tgt, src_ext=src_ext, n_ext=n_ext)
        lp_c, at_c = cov(src, src_lengths, tgt, src_ext=src_ext, n_ext=n_ext)
    keep = tgt_ext[:, 1:] != 0
    step_loss = torch.minimum(at_c, at_c.cumsum(1) - at_c).sum(-1)
    check("2c. real batch: coverage loss is exactly 0 at step 0", bool((step_loss[:, 0] == 0).all()),
          f"mean per-token coverage loss over the batch {(step_loss[keep].sum() / keep.sum()):.3f} "
          f"(of max 1 per step after the first)")

    # 3. w_cov = 0 and cov_lambda = 0 -> exactly the pointer model
    check("3a. w_cov=0: log P and attention identical to the pointer model (torch.equal)",
          torch.equal(lp_p, lp_c) and torch.equal(at_p, at_c))
    with torch.no_grad():
        l_p = batch_loss(ptr, src, src_lengths, tgt, 1.0, 0.3, ext)[0].item()
        l_c0 = batch_loss(cov, src, src_lengths, tgt, 1.0, 0.3, ext, cov_lambda=0.0)[0].item()
        l_c1 = batch_loss(cov, src, src_lengths, tgt, 1.0, 0.3, ext, cov_lambda=1.0)[0].item()
    cl = coverage_loss(at_c, keep).item()
    check("3b. cov_lambda=0: loss identical; cov_lambda=1 adds exactly the coverage loss",
          l_c0 == l_p and abs(l_c1 - (l_p + cl)) < 1e-2,
          f"pointer {l_p:.4f}, cov lam0 {l_c0:.4f}, lam1 {l_c1:.4f} = {l_p:.4f} + {cl:.4f}")
    sub = val_df.iloc[:100]
    for name, opts in {"greedy": dict(beam=1),
                       "beam10 lp0.6 norep noadj": dict(beam=10, length_penalty=0.6, block_repeat=True,
                                                        block_adjacent=True)}.items():
        a = predict(ptr, sub, sv, tv, cpu, 25, **opts)[0]
        b = predict(cov, sub, sv, tv, cpu, 25, **opts)[0]
        check(f"3c. w_cov=0: {name} decodes identical to the pointer model (100 val)", a == b,
              f"{sum(x == y for x, y in zip(a, b))}/100 identical")

    # 4. gradient reaches w_cov (from the attention path, w_cov = 0 at start)
    cov.train()
    loss, n = batch_loss(cov, src, src_lengths, tgt, 1.0, 0.3, ext, cov_lambda=1.0)
    (loss / n).backward()
    g = cov.decoder.attention.W_cov.weight.grad
    check("4. gradient reaches w_cov", g is not None and g.abs().sum() > 0, f"|grad| sum {g.abs().sum():.3e}")
    cov.zero_grad()
    cov.eval()

    # 5. beam search carries each hypothesis's own coverage: with w_cov != 0, beam width 1 == greedy
    torch.manual_seed(1)
    with torch.no_grad():
        cov.decoder.attention.W_cov.weight.normal_(0, 2.0)
    same = differs = 0
    for k in range(30):
        text = val_df.iloc[k]["content_clean"]
        s_ids = sp.encode_text(text, sv)
        s_ext, oovs = source_ext(text, tv)
        args = (torch.tensor([s_ids]), torch.tensor([len(s_ids)]))
        kw = dict(src_ext=torch.tensor([s_ext]), n_ext=len(oovs))
        g_ids = cut(greedy_decode(cov, *args, 25, **kw)[0][0].tolist())
        b_ids, _ = beam_decode(cov, *args, 1, 25, **kw)
        p_ids = cut(greedy_decode(ptr, *args, 25, **kw)[0][0].tolist())
        same += g_ids == b_ids
        differs += g_ids != p_ids
    check("5a. w_cov != 0: beam width 1 == greedy (coverage carried through the beam)", same == 30, f"{same}/30")
    check("5b. w_cov != 0 changes the decodes (coverage is used when decoding)", differs > 0,
          f"{differs}/30 greedy outputs differ from the pointer model")
    os.remove(tmp)

    print("\nALL PASS" if all(results.values()) else "\nSOME CHECKS FAILED")
    (REPO_ROOT / "BiLSTM_pointer/results/phase1b_checks.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
