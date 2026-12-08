"""
THE decoder used to compare every model: one beam search, one
blocking rule, one <UNK> replacement, imported by all three code bases (arch/decode.py, rnn/decode_rnn.py,
gru/decode_gru.py). numpy only, so PyTorch and TensorFlow models use exactly the same code.

The beam search is BiLSTM_pointer/decode.py beam_decode (the decoder of the BiLSTM / LSTM study), with the
model step passed in as a function:
  - one article; a hypothesis that emits <EOS> is finished and the beam shrinks by one
  - stop when no live hypothesis is left or after max_len tokens (unfinished ones then compete too)
  - winner = highest  sum of log-probs / (number of tokens incl. <EOS>) ** length_penalty
  - <PAD> and <SOS> are never produced (no effect on the BiLSTM models; needed for the GRU's copy
    distribution, which puts the attention on the article's <EOS> onto <PAD>)
D2 = beam 10, length penalty 0.6, max 25, block_repeat + block_adjacent. D2r = the same, blocking off.
D2u = D2 + to_words(unk_replace=True). comparison/common/d2_test.py checks this file against
BiLSTM_pointer/decode.py.
"""

import numpy as np

PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
NEVER = (PAD_IDX, SOS_IDX)
NEG_INF = float("-inf")
CASE_VARIANTS = {}   # token id -> ids of every casing of that word


def set_case_variants(tgt_vocab):
    """So block_adjacent also bans "leopard" right after "Leopard" (the vocab is cased)."""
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


def to_words(ids, attn_pos, src_words, idx2word, unk_replace, oovs=()):
    """Ids -> words, stopping at <EOS>. With unk_replace, each <UNK> becomes the source word with the
    highest attention at that step (dropped if that is the end marker). Extended ids (pointer) -> the
    article's new words `oovs`. Returns (words, number of replacements)."""
    words, n_rep = [], 0
    for tok, pos in zip(ids, attn_pos):
        if tok == EOS_IDX:
            break
        if unk_replace and tok == UNK_IDX:
            n_rep += 1
            if src_words[pos] == "<EOS>":
                continue
            words.append(src_words[pos])
        else:
            words.append(idx2word[tok] if tok < len(idx2word) else oovs[tok - len(idx2word)])
    return words, n_rep


def beam_search(step, beam_size=10, max_len=25, length_penalty=0.6, block_repeat=True, block_adjacent=True,
                record=False):
    """step(prev_tokens, keep_rows) -> (logp, attn, copy_info)
         prev_tokens  list of the last token of each live hypothesis (<SOS> at the start)
         keep_rows    rows of the previous call's output that the live hypotheses continue (None at the start);
                      the step function keeps its own decoder state and selects these rows first
         logp         float32 array (n, V): log-probabilities of the next token (log_softmax already applied)
         attn         array (n, S): attention weights of this step
         copy_info    None, or a function (row, tok) -> (p_gen, copy share of tok)   (copy models, record only)
    Returns (token ids incl. final <EOS> if any, attention argmax per token) and, with record=True, also
    per token (attention entropy, p_gen, copy share) (NaN without a copy mechanism)."""
    live = [([], 0.0, [], [])]           # (token ids, sum of log-probs, attention argmax, extras)
    finished = []
    hit_max_len = True
    rows = None
    for _ in range(max_len):
        width = beam_size - len(finished)                # beam shrinks as hypotheses complete
        n = len(live)
        prev = [t[-1] if t else SOS_IDX for t, _, _, _ in live]
        logp, attn, copy_info = step(prev, rows)
        logp = np.array(logp, dtype=np.float32, copy=True)
        attn = np.asarray(attn, dtype=np.float32)
        V = logp.shape[1]
        logp[:, list(NEVER)] = NEG_INF
        if block_repeat or block_adjacent:
            for row, (tokens, _, _, _) in enumerate(live):
                banned = banned_next_tokens(tokens, block_repeat, block_adjacent)
                if banned:
                    logp[row, banned] = NEG_INF
        totals = (np.array([s for _, s, _, _ in live], dtype=np.float32)[:, None] + logp).ravel()
        top = np.argsort(-totals, kind="stable")[:width]   # best `width` extensions overall
        attn_pos = attn.argmax(-1).tolist()
        if record:
            ent = (-(attn * np.log(np.clip(attn, 1e-12, None))).sum(-1)).tolist()
        new_live, keep_rows = [], []
        for flat in top.tolist():
            score = float(totals[flat])
            if score == NEG_INF:                         # only banned words left for this slot
                continue
            row, tok = divmod(flat, V)
            tokens, _, pos, extra = live[row]
            if record:
                pg, cs = copy_info(row, tok) if copy_info is not None else (float("nan"), float("nan"))
                extra = extra + [(ent[row], pg, cs)]
            hyp = (tokens + [tok], score, pos + [attn_pos[row]], extra)
            if tok == EOS_IDX:
                finished.append(hyp)
            else:
                new_live.append(hyp)
                keep_rows.append(row)
        if not new_live:
            hit_max_len = False
            break
        live, rows = new_live, keep_rows
    if hit_max_len:
        finished += live                                 # unfinished hypotheses at max_len
    best = max(finished, key=lambda h: h[1] / (len(h[0]) ** length_penalty))
    return (best[0], best[2], best[3]) if record else (best[0], best[2])
