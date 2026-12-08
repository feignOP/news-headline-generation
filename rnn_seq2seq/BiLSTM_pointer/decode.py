"""
Decoding for the LSTM encoder-decoder. Run from the repo root:

    python BiLSTM/decode.py --run bilstm_ft300_s42                       # greedy
    python BiLSTM/decode.py --run bilstm_ft300_s42 --beam 5 --unk-replace
    python BiLSTM/decode.py --run bilstm_ft300_s42 --beam 3 --length-penalty 0.6 --block-repeat
    python BiLSTM/decode.py --run bilstm_ft300_s42 --sample --temperature 0.7 --top-p 0.9
    python BiLSTM/decode.py --run BiLSTM/sweeps/C1/adam_lr1e-3_s42 --ckpt best_bertscore.pt
    python BiLSTM/decode.py --run <run> --split test --final ...            # final evaluation only

--run is a run name under BiLSTM/runs/ or a path to any run folder.
Writes <run_dir>/<split>_preds_<tag>.csv. The tag for the original settings is unchanged
(greedy | beam3 | beam5, plus "_unk"); new options add to it (see decode_tag()).

Decoders:
  greedy  pick the most probable word at each step (J&M 13.4).
  beam k  keep the k best partial headlines; a hypothesis that emits <EOS> is complete and the
          beam shrinks by one; stop when the beam is empty or after max_len tokens. The winner
          has the best length-normalized score = (sum of log-probs) / (number of tokens incl. <EOS>)^alpha,
          alpha = --length-penalty (default 1.0 = plain per-token average, as in Phase 5;
          0 = raw sum, which favours short outputs).
  sample  draw the next word from the model's distribution, after dividing the logits by a
          temperature T and optionally keeping only the top k words (top-k) or the smallest set of
          words whose probability reaches p (top-p / nucleus, Holtzman et al. 2020).
--block-repeat (any decoder): never produce a word pair (bigram) that is already in the output.
<UNK> replacement: when the output word is <UNK>, use the article word with the highest
attention weight at that step instead.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

SOS_IDX, EOS_IDX, UNK_IDX = 2, 3, 1
NEG_INF = float("-inf")


# ============================================================
# Repeated word-pair block
# ============================================================

CASE_VARIANTS = {}   # token id -> ids of every casing of that word (filled by set_case_variants)


def set_case_variants(tgt_vocab):
    """So --block-adjacent also bans "leopard" right after "Leopard" (the vocab is cased)."""
    groups = {}
    for w, i in tgt_vocab.items():
        groups.setdefault(w.lower(), []).append(i)
    CASE_VARIANTS.clear()
    CASE_VARIANTS.update({i: g for g in groups.values() for i in g})


def banned_next_tokens(tokens, block_repeat=True, block_adjacent=False):
    """Words that would repeat a bigram already in `tokens` if produced next (block_repeat),
    plus the word just produced in any casing (block_adjacent: no word twice in a row)."""
    if not tokens:
        return []
    last = tokens[-1]
    banned = [b for a, b in zip(tokens, tokens[1:]) if a == last] if block_repeat else []
    return banned + CASE_VARIANTS.get(last, [last]) if block_adjacent else banned


def apply_repeat_block(logits, histories, block_repeat=True, block_adjacent=False):
    """logits (n, V); histories: one token list per row. Banned words get -inf."""
    for row, tokens in enumerate(histories):
        banned = banned_next_tokens(tokens, block_repeat, block_adjacent)
        if banned:
            logits[row, banned] = NEG_INF
    return logits


# ============================================================
# Greedy
# ============================================================

@torch.no_grad()
def greedy_decode(model, src, src_lengths, max_len=25, block_repeat=False, block_adjacent=False,
                  src_ext=None, n_ext=0):
    """At each step pick the most likely word and feed it back as the next input.
    Returns token ids (B, steps) and attention weights (B, steps, S).
    Rows keep going after <EOS> (batched); cut them with ids_to_words()."""
    model.eval()
    enc_outputs, enc_proj, mask, h, c = model.encode(src, src_lengths)
    cov = torch.zeros(mask.shape, device=src.device) if model.decoder.coverage else None   # c_0 = 0
    B = src.size(0)
    prev = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    tokens, weights = [], []
    histories = [[] for _ in range(B)]
    for _ in range(max_len):
        logits, h, c, w = model.decoder.step(prev, h, c, enc_outputs, enc_proj, mask, src_ext, n_ext, cov)
        cov = cov + w if cov is not None else None
        if block_repeat or block_adjacent:
            logits = apply_repeat_block(logits, histories, block_repeat, block_adjacent)
        prev = logits.argmax(dim=-1)                   # (B,)
        tokens.append(prev)
        weights.append(w)
        if block_repeat or block_adjacent:
            for row, tok in enumerate(prev.tolist()):
                histories[row].append(tok)
        finished |= prev == EOS_IDX
        if finished.all():
            break
    return torch.stack(tokens, dim=1), torch.stack(weights, dim=1)


def ids_to_words(ids, idx2word):
    """Ids -> words, stopping at the first <EOS> (not included)."""
    words = []
    for i in ids:
        if i == EOS_IDX:
            break
        words.append(idx2word[i])
    return words


# ============================================================
# Sampling: temperature, top-k, top-p (Holtzman et al. 2020)
# ============================================================

def filter_logits(logits, top_k=0, top_p=1.0):
    """logits (n, V), already divided by the temperature. Words outside the top-k, or outside the
    smallest set whose probability reaches top_p, get -inf. The single best word is always kept."""
    if top_k and top_k > 0:
        kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]   # (n, 1)
        logits = logits.masked_fill(logits < kth, NEG_INF)
    if top_p < 1.0:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Probability mass of the words ranked above each word; drop a word once that reaches p.
        mass_before = probs.cumsum(dim=-1) - probs
        drop_sorted = mass_before >= top_p
        drop_sorted[:, 0] = False
        drop = torch.zeros_like(drop_sorted).scatter(1, order, drop_sorted)
        logits = logits.masked_fill(drop, NEG_INF)
    return logits


@torch.no_grad()
def sample_decode(model, src, src_lengths, max_len=25, temperature=1.0, top_k=0, top_p=1.0,
                  generator=None, block_repeat=False, block_adjacent=False, src_ext=None, n_ext=0):
    """Like greedy_decode, but the next word is drawn at random from
    softmax(logits / temperature), restricted by top-k / top-p.
    temperature -> 0, top_k = 1 and top_p -> 0 each make this greedy.
    The draws use a CPU torch.Generator, so a given seed gives the same output on any device."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy decoding for the T -> 0 limit)")
    model.eval()
    enc_outputs, enc_proj, mask, h, c = model.encode(src, src_lengths)
    cov = torch.zeros(mask.shape, device=src.device) if model.decoder.coverage else None   # c_0 = 0
    B = src.size(0)
    prev = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    tokens, weights = [], []
    histories = [[] for _ in range(B)]
    for _ in range(max_len):
        logits, h, c, w = model.decoder.step(prev, h, c, enc_outputs, enc_proj, mask, src_ext, n_ext, cov)
        cov = cov + w if cov is not None else None
        logits = logits.float().cpu() / temperature
        if block_repeat or block_adjacent:
            logits = apply_repeat_block(logits, histories, block_repeat, block_adjacent)
        logits = filter_logits(logits, top_k, top_p)
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)       # (B,) on CPU
        prev = nxt.to(src.device)
        tokens.append(prev)
        weights.append(w)
        if block_repeat or block_adjacent:
            for row, tok in enumerate(nxt.tolist()):
                histories[row].append(tok)
        finished |= prev == EOS_IDX
        if finished.all():
            break
    return torch.stack(tokens, dim=1), torch.stack(weights, dim=1)


# ============================================================
# Beam search (J&M 13.4)
# ============================================================

@torch.no_grad()
def beam_decode(model, src, src_lengths, beam_size, max_len=25, length_penalty=1.0,
                block_repeat=False, block_adjacent=False, src_ext=None, n_ext=0):
    """Beam search for ONE article: src (1, S). Pointer: src_ext (1, S) extended ids.
    The final choice uses score / len^length_penalty (1.0 = per-token average, the Phase 5 setting).
    Returns (token ids incl. final <EOS> if any, most-attended source position per token)."""
    model.eval()
    enc_outputs, enc_proj, mask, h, c = model.encode(src, src_lengths)
    cov = torch.zeros(mask.shape, device=src.device) if model.decoder.coverage else None   # c_0 = 0
    V = model.decoder.out.out_features + n_ext           # pointer: V + the article's new words

    # A hypothesis: (token ids, sum of log-probs, attention argmax per token)
    live = [([], 0.0, [])]
    h_live, c_live = h, c                                # (L_d, n_live, H)
    finished = []
    hit_max_len = True
    for _ in range(max_len):
        width = beam_size - len(finished)                # beam shrinks as hypotheses complete
        n = len(live)
        prev = torch.tensor([t[-1] if t else SOS_IDX for t, _, _ in live], device=src.device)
        logits, h_new, c_new, w = model.decoder.step(
            prev, h_live, c_live,
            enc_outputs.expand(n, -1, -1),
            enc_proj.expand(n, -1, -1) if enc_proj is not None else None,
            mask.expand(n, -1),
            src_ext.expand(n, -1) if src_ext is not None else None, n_ext, cov)
        cov_new = cov + w if cov is not None else None     # coverage: each hypothesis its own (n, S)
        logp = torch.log_softmax(logits, dim=-1)                                   # (n, V)
        if block_repeat or block_adjacent:
            logp = apply_repeat_block(logp, [t for t, _, _ in live], block_repeat, block_adjacent)
        totals = torch.tensor([s for _, s, _ in live], device=src.device).unsqueeze(1) + logp
        top_scores, top_idx = totals.view(-1).topk(width)   # best `width` extensions overall
        attn_pos = w.argmax(dim=-1).tolist()                 # (n,)

        new_live, keep_rows = [], []
        for score, flat in zip(top_scores.tolist(), top_idx.tolist()):
            if score == NEG_INF:                         # only banned words left for this slot
                continue
            row, tok = divmod(flat, V)
            tokens, _, attn = live[row]
            hyp = (tokens + [tok], score, attn + [attn_pos[row]])
            if tok == EOS_IDX:
                finished.append(hyp)
            else:
                new_live.append(hyp)
                keep_rows.append(row)
        if not new_live:
            hit_max_len = False
            break
        live = new_live
        rows = torch.tensor(keep_rows, device=src.device)
        h_live, c_live = h_new[:, rows], c_new[:, rows]
        cov = cov_new[rows] if cov_new is not None else None
    if hit_max_len:
        finished += live                                 # unfinished hypotheses at max_len

    if length_penalty == 1.0:
        key = lambda hyp: hyp[1] / len(hyp[0])           # exactly the Phase 5 expression
    else:
        key = lambda hyp: hyp[1] / (len(hyp[0]) ** length_penalty)
    best = max(finished, key=key)
    return best[0], best[2]


# ============================================================
# <UNK> replacement
# ============================================================

def to_words(ids, attn_pos, src_words, idx2word, unk_replace, oovs=()):
    """Ids -> words, stopping at <EOS>. With unk_replace, each <UNK> becomes the source word
    with the highest attention at that step. Extended ids (pointer) -> the article's new words
    `oovs`. Returns (words, number of replacements)."""
    words, n_rep = [], 0
    for tok, pos in zip(ids, attn_pos):
        if tok == EOS_IDX:
            break
        if unk_replace and tok == UNK_IDX:
            n_rep += 1
            if src_words[pos] == "<EOS>":   # attending to the end marker: nothing to copy
                continue
            words.append(src_words[pos])
        else:
            words.append(idx2word[tok] if tok < len(idx2word) else oovs[tok - len(idx2word)])
    return words, n_rep


# ============================================================
# Running a model over a dataframe
# ============================================================

def resolve_run_dir(run):
    """A run name under BiLSTM/runs/, or a path to a run folder."""
    from model import REPO_ROOT
    p = Path(run)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p if (p / "config.json").exists() else REPO_ROOT / "BiLSTM_pointer/runs" / run


def load_run(run_name, device, resources=None, ckpt="best.pt"):
    """Rebuild the model from <run_dir>/config.json and load a checkpoint (best.pt = lowest val
    loss; best_bertscore.pt / best_chrf.pt = the epoch chosen by that early-stopping metric).
    resources = (src_vocab, tgt_vocab, glove) to avoid reloading GloVe for every run."""
    from model import build_model, sp
    from config import Config

    run_dir = resolve_run_dir(run_name)
    cfg = Config.load(run_dir / "config.json")
    if resources is None:
        resources = (sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json"), None)
    src_vocab, tgt_vocab, glove = resources
    model, _ = build_model(cfg, src_vocab, tgt_vocab, glove)   # FastText matrices + freeze masks
    state = torch.load(run_dir / ckpt, map_location="cpu")
    model.load_state_dict(state["model"])
    model.to(device).eval()
    print(f"Loaded {run_dir / ckpt} (epoch {state['epoch']}, val loss {state['val_loss']:.4f})")
    return model, cfg, src_vocab, tgt_vocab, run_dir


def _num(x):
    return f"{x:g}"


def decode_tag(beam, unk_replace, length_penalty=1.0, block_repeat=False, sample=False,
               temperature=1.0, top_k=0, top_p=1.0, sample_seed=0, block_adjacent=False):
    """greedy | beam3 | sample_t0.7_k10_p0.9_seed0, + _lp0.6 (beam, alpha != 1),
    + _norep (repeat block), + _noadj (adjacent block), + _unk. The original settings give the original tags."""
    if sample:
        tag = f"sample_t{_num(temperature)}"
        if top_k:
            tag += f"_k{top_k}"
        if top_p < 1.0:
            tag += f"_p{_num(top_p)}"
        tag += f"_seed{sample_seed}"
    else:
        tag = "greedy" if beam == 1 else f"beam{beam}"
        if beam > 1 and length_penalty != 1.0:
            tag += f"_lp{_num(length_penalty)}"
    if block_repeat:
        tag += "_norep"
    if block_adjacent:
        tag += "_noadj"
    return tag + ("_unk" if unk_replace else "")


def decode_raw(model, df, src_vocab, tgt_vocab, device, max_len, beam=1, batch_size=64,
               length_penalty=1.0, block_repeat=False, sample=False, temperature=1.0,
               top_k=0, top_p=1.0, sample_seed=0, block_adjacent=False):
    """Decode every row of df, in df order. Returns a list of (token ids, attention argmax per
    token). <UNK> replacement is applied afterwards by to_words(), so one decode serves both."""
    from torch.utils.data import DataLoader
    from model import sp
    from pointer_data import make_dataset, source_ext

    pointer = model.decoder.pointer
    raw = []
    if block_adjacent:
        set_case_variants(tgt_vocab)
    if sample or beam == 1:
        ds, collate = make_dataset(pointer, df, src_vocab, tgt_vocab)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
        gen = torch.Generator().manual_seed(sample_seed) if sample else None
        for src, src_lengths, _, *ext in loader:
            src_ext, n_ext = (ext[0].to(device), ext[2]) if pointer else (None, 0)
            if sample:
                ids, w = sample_decode(model, src.to(device), src_lengths, max_len, temperature,
                                       top_k, top_p, gen, block_repeat, block_adjacent, src_ext, n_ext)
            else:
                ids, w = greedy_decode(model, src.to(device), src_lengths, max_len, block_repeat,
                                       block_adjacent, src_ext, n_ext)
            raw += list(zip(ids.tolist(), w.argmax(dim=-1).tolist()))
    else:
        for text in df["content_clean"]:
            src_ids = sp.encode_text(text, src_vocab)
            src = torch.tensor([src_ids], device=device)
            src_ext, n_ext = None, 0
            if pointer:
                s_ext, oovs = source_ext(text, tgt_vocab)
                src_ext, n_ext = torch.tensor([s_ext], device=device), len(oovs)
            raw.append(beam_decode(model, src, torch.tensor([len(src_ids)]), beam, max_len,
                                   length_penalty, block_repeat, block_adjacent, src_ext, n_ext))
    return raw


def raw_to_preds(raw, df, tgt_vocab, unk_replace):
    """Returns (list of prediction strings, number of <UNK> replacements)."""
    from pointer_data import source_ext
    idx2word = {i: w for w, i in tgt_vocab.items()}
    preds, n_rep_total = [], 0
    for (ids, attn_pos), text in zip(raw, df["content_clean"]):
        words, n_rep = to_words(ids, attn_pos, text.split() + ["<EOS>"], idx2word, unk_replace,
                                source_ext(text, tgt_vocab)[1])
        preds.append(" ".join(words))
        n_rep_total += n_rep
    return preds, n_rep_total


def predict(model, df, src_vocab, tgt_vocab, device, max_len, beam=1, unk_replace=False,
            batch_size=64, **decode_options):
    """Predictions for every row of df, in df order. decode_options: length_penalty,
    block_repeat, sample, temperature, top_k, top_p, sample_seed (see decode_raw).
    Returns (list of prediction strings, number of <UNK> replacements)."""
    raw = decode_raw(model, df, src_vocab, tgt_vocab, device, max_len, beam, batch_size,
                     **decode_options)
    return raw_to_preds(raw, df, tgt_vocab, unk_replace)


def write_preds(df, preds, path):
    pd.DataFrame({"id": df["id"], "prediction": preds}).to_csv(path, index=False)


def main():
    from model import REPO_ROOT, sp
    from config import get_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name under runs/, or a run folder path")
    ap.add_argument("--ckpt", default="best.pt", help="best.pt (val loss), best_bertscore.pt or best_chrf.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test (final evaluation)")
    ap.add_argument("--beam", type=int, default=1, help="1 = greedy")
    ap.add_argument("--length-penalty", type=float, default=1.0,
                    help="beam only: score / len^alpha (1.0 = per-token average)")
    ap.add_argument("--block-repeat", action="store_true", help="never repeat a word pair")
    ap.add_argument("--block-adjacent", action="store_true",
                    help="never the same word twice in a row (any casing)")
    ap.add_argument("--sample", action="store_true", help="sampling instead of greedy/beam")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--top-p", type=float, default=1.0, help="1.0 = off")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--unk-replace", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to decode the test split outside the final evaluation (pass --final).")
    if args.sample and args.beam != 1:
        raise SystemExit("--sample and --beam are separate decoders; use one.")

    os.chdir(REPO_ROOT)
    device = get_device(args.device)
    model, cfg, src_vocab, tgt_vocab, run_dir = load_run(args.run, device, ckpt=args.ckpt)
    _, val_df, test_df = sp.load_datasets()
    df = val_df if args.split == "val" else test_df

    opts = dict(length_penalty=args.length_penalty, block_repeat=args.block_repeat,
                sample=args.sample, temperature=args.temperature, top_k=args.top_k,
                top_p=args.top_p, sample_seed=args.sample_seed, block_adjacent=args.block_adjacent)
    preds, n_rep = predict(model, df, src_vocab, tgt_vocab, device, cfg.max_decode_len,
                           beam=args.beam, unk_replace=args.unk_replace, **opts)
    tag = decode_tag(args.beam, args.unk_replace, **opts)
    if args.ckpt != "best.pt":
        tag += "_" + Path(args.ckpt).stem
    out = run_dir / f"{args.split}_preds_{tag}.csv"
    write_preds(df, preds, out)
    n_unk = sum(p.split().count("<UNK>") for p in preds)
    n_empty = sum(p == "" for p in preds)
    print(f"Wrote {out} ({len(preds)} rows, {n_unk} <UNK> left, {n_rep} replaced, "
          f"{n_empty} empty)")
    for i in range(3):
        print(f"  id {df.iloc[i]['id']}\n    ref:  {df.iloc[i]['headline_clean']}\n    pred: {preds[i]}")


if __name__ == "__main__":
    main()
