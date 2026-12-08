"""
Tikul's GRU + Bahdanau attention + copy model (TensorFlow), ported from
gru_bahdanau_fasttext/gru_bahdanau_fasttext/GRU_Bahdanau_Attention_FastText_Final.ipynb for the
architecture comparison.

Notebook cells kept (classes, names and maths unchanged): 4 (CONFIG), 6 (data, vocab, encode_src/encode_tgt,
make_arrays), 8 (FastText matrices, EMB_SCALE), 10 (SRC2TGT, BahdanauAttention, frozen_embedding, Encoder,
CopyDecoder), 12 (make_dataset, sequence_loss, train_step, eval_step, run_epoch), 16 (encode_batch, banned,
greedy_raw, beam_raw, to_text), 22 (to_text_plain). Removed: Colab/Drive/ZIP/upload, display, plots, caches.
COMPARISON changes (marked in the code):
  - the notebook's module-level objects are built by build(units, use_copy, emb_scale)
  - TF takes GPU memory as needed (memory growth), so the BERTScore subprocess fits on the same GPU
  - the GRU layers use Keras's generic kernel (use_cudnn=False): cuDNN's fails on V100 GPUs
  - CopyDecoder.call(..., return_extra=True) also returns p_gen and the copy distribution (for the .npz)
  - greedy_raw / beam_raw take the decoding settings as arguments (defaults = his CONFIG)
  - d2_beam_raw: his model inside the shared decoder comparison/common/d2.py (D2 / D2u / D2r); the shared
    repeat block and to_words (UNK replacement) are imported from there
Paths are relative to rnn_seq2seq/ (data/, vocab/, embeddings/).
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

# COMPARISON: take GPU memory as needed instead of all of it, so the BERTScore subprocess (PyTorch) used to
# pick best_bertscore can share the GPU.
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

FT_DIR = Path(__file__).resolve().parents[2]          # rnn_seq2seq/
SEED = 42

# ---------------- notebook cell 4: settings ----------------
CONFIG = dict(
    units          = 256,      # GRU hidden size
    attn_units     = 256,
    emb_dim        = 300,      # FastText crawl-300d-2M-subword
    freeze_embeddings = True,  # FastText vectors kept fixed
    emb_scale      = "auto",   # constant input scale, see Section 3 (not a change to the vectors)
    dropout        = 0.3,
    batch_size     = 64,
    learning_rate  = 1e-3,     # Adam, constant learning rate
    clipnorm       = 1.0,
    max_epochs     = 30,       # all 30 epochs are run; the best epoch (lowest validation loss) is kept
    lr_patience    = 2,        # halve the learning rate after 2 epochs without improvement (from epoch 6)
    min_lr         = 1e-4,
    label_smoothing = 0.1,     # training loss only
    copy_mechanism = True,     # pointer-generator: copy words from the article
    max_decode_len = 25,       # longest generated headline
    beam_size      = 3,        # beam search: beam 3, length penalty 1.0, no repeat blocking
    length_penalty = 1.0,
    block_repeats  = True,     # no repeated word pairs, no word twice in a row
    min_len        = 3,        # at least 3 words per headline
)

# ---------------- notebook cell 6: data and vocabulary ----------------
DATA = FT_DIR / "data"
train_df, val_df, test_df = [pd.read_csv(DATA / f"{s}.csv", keep_default_na=False) for s in ["train", "val", "test"]]

src_vocab = json.load(open(FT_DIR / "vocab" / "src_vocab.json", encoding="utf-8"))
tgt_vocab = json.load(open(FT_DIR / "vocab" / "tgt_vocab.json", encoding="utf-8"))
PAD, UNK, SOS, EOS = 0, 1, 2, 3
for v in (src_vocab, tgt_vocab):
    assert [v["<PAD>"], v["<UNK>"], v["<SOS>"], v["<EOS>"]] == [0, 1, 2, 3]
    assert sorted(v.values()) == list(range(len(v)))
SRC_V, TGT_V = len(src_vocab), len(tgt_vocab)
tgt_itos = [None] * TGT_V
for w, i in tgt_vocab.items():
    tgt_itos[i] = w


def encode_src(text):
    return [src_vocab.get(t, UNK) for t in text.split()] + [EOS]


def encode_tgt(text):
    return [SOS] + [tgt_vocab.get(t, UNK) for t in text.split()] + [EOS]


MAX_SRC = max(len(t.split()) for df in (train_df, val_df, test_df) for t in df["content_clean"]) + 1
MAX_TGT = max(len(t.split()) for df in (train_df, val_df, test_df) for t in df["headline_clean"]) + 2


def make_arrays(df):
    X = np.zeros((len(df), MAX_SRC), dtype=np.int32)
    Y = np.zeros((len(df), MAX_TGT), dtype=np.int32)
    for i, (a, h) in enumerate(zip(df["content_clean"], df["headline_clean"])):
        s, t = encode_src(a), encode_tgt(h)
        X[i, :len(s)] = s
        Y[i, :len(t)] = t
    return X, Y[:, :-1], Y[:, 1:]                 # article, decoder input, decoder target


# ---------------- notebook cell 8: FastText matrices ----------------
EMB = FT_DIR / "embeddings"
src_matrix = np.load(EMB / "team_src_ft300.npy").astype(np.float32)
tgt_matrix = np.load(EMB / "team_tgt_ft300.npy").astype(np.float32)
assert src_matrix.shape == (SRC_V, CONFIG["emb_dim"]) and tgt_matrix.shape == (TGT_V, CONFIG["emb_dim"]), "vocab and matrix do not match"
assert np.all(src_matrix[PAD] == 0) and np.all(tgt_matrix[PAD] == 0)

norms = np.linalg.norm(src_matrix[4:], axis=1)
TARGET_NORM = 5.0                                        # target average vector length (FastText vectors are about 0.6 long)
AUTO_EMB_SCALE = TARGET_NORM / float(norms.mean())       # COMPARISON: his EMB_SCALE for emb_scale="auto" (x8.31)


def emb_scale_value(emb_scale):
    """COMPARISON: notebook cell 8, EMB_SCALE = TARGET_NORM / mean norm if "auto", else the number."""
    return AUTO_EMB_SCALE if emb_scale == "auto" else float(emb_scale)


# ---------------- notebook cell 10: model ----------------
layers = tf.keras.layers

# article word id -> headline word id (same word), for copying. Words missing from the headline vocabulary -> <UNK>;
# <PAD> and the article's <EOS> marker -> <PAD> (never generated)
SRC2TGT = np.full(SRC_V, UNK, dtype=np.int32)
for w, i in src_vocab.items():
    SRC2TGT[i] = tgt_vocab.get(w, UNK)
SRC2TGT[PAD] = PAD; SRC2TGT[EOS] = PAD; SRC2TGT[SOS] = PAD; SRC2TGT[UNK] = UNK  # noqa: E702
SRC2TGT_T = tf.constant(SRC2TGT)


class BahdanauAttention(layers.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.W1 = layers.Dense(units, use_bias=False)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1, use_bias=False)

    def call(self, query, values, mask):
        score = tf.squeeze(self.V(tf.nn.tanh(self.W1(values) + self.W2(tf.expand_dims(query, 1)))), -1)   # (B, T)
        score = tf.where(mask, score, tf.fill(tf.shape(score), tf.cast(-1e9, score.dtype)))
        weights = tf.nn.softmax(score, axis=-1)
        context = tf.reduce_sum(tf.expand_dims(weights, -1) * values, axis=1)
        return context, weights


# COMPARISON: V100 GPUs fail in cuDNN's GRU kernel with the cuDNN 9.28 that TF 2.22 installs
# (CudnnRNNV3, status 5003). Keras's generic GRU kernel computes the same GRU (same weights, reset_after=True);
# it is what runs on CPU. COMPARISON_GRU_CUDNN=1 switches cuDNN back on.
import os  # noqa: E402
USE_CUDNN = "auto" if os.environ.get("COMPARISON_GRU_CUDNN") == "1" else False


def frozen_embedding(matrix, name):
    return layers.Embedding(matrix.shape[0], matrix.shape[1], trainable=not CONFIG["freeze_embeddings"],
                            embeddings_initializer=tf.keras.initializers.Constant(matrix), name=name)


class Encoder(tf.keras.Model):
    def __init__(self, embedding, units, dropout, scale):
        super().__init__()
        self.embedding, self.scale = embedding, scale
        self.dropout = layers.Dropout(dropout)
        self.gru = layers.GRU(units, return_sequences=True, return_state=True, use_cudnn=USE_CUDNN)

    def call(self, src, training=False):
        src = tf.cast(src, tf.int32)
        mask = tf.not_equal(src, PAD)
        x = self.dropout(self.embedding(src) * self.scale, training=training)
        outputs, state = self.gru(x, mask=mask, training=training)
        return outputs, state, src                              # article ids: the decoder needs them to copy


class CopyDecoder(tf.keras.Model):
    def __init__(self, embedding, vocab_size, units, attn_units, dropout, scale, use_copy=True):
        super().__init__()
        self.embedding, self.scale, self.vocab_size, self.use_copy = embedding, scale, vocab_size, use_copy
        self.dropout = layers.Dropout(dropout)
        self.attention = BahdanauAttention(attn_units)
        self.gru = layers.GRU(units, return_state=True, use_cudnn=USE_CUDNN)
        self.combine = layers.Dense(units, activation="tanh")
        self.out = layers.Dense(vocab_size)
        self.gen_gate = layers.Dense(1)

    def call(self, token, state, enc_outputs, src_ids, training=False, return_extra=False):
        mask = tf.not_equal(src_ids, PAD)
        context, attn = self.attention(state, enc_outputs, mask)
        emb = self.embedding(token) * self.scale
        x = tf.expand_dims(tf.concat([self.dropout(emb, training=training), context], axis=-1), 1)
        output, state = self.gru(x, initial_state=state, training=training)
        h = self.dropout(self.combine(tf.concat([output, context], axis=-1)), training=training)
        p_vocab = tf.nn.softmax(self.out(h), axis=-1)                                   # (B, V)
        p_gen = p_copy = None
        if self.use_copy:
            p_gen = tf.sigmoid(self.gen_gate(tf.concat([context, output, emb], axis=-1)))   # (B, 1)
            B = tf.shape(src_ids)[0]
            copy_ids = tf.gather(SRC2TGT_T, src_ids)                                   # (B, T) headline ids
            flat = tf.reshape(copy_ids + tf.expand_dims(tf.range(B) * self.vocab_size, 1), [-1])
            p_copy = tf.math.unsorted_segment_sum(tf.reshape(attn, [-1]), flat, B * self.vocab_size)
            p_copy = tf.reshape(p_copy, [B, self.vocab_size])                          # attention summed per word
            probs = p_gen * p_vocab + (1.0 - p_gen) * p_copy
        else:
            probs = p_vocab
        if return_extra:                                     # COMPARISON: for the per-word .npz
            return tf.math.log(probs + 1e-10), state, attn, (p_gen, p_copy, probs)
        return tf.math.log(probs + 1e-10), state, attn


def build(units=256, use_copy=True, emb_scale="auto"):
    """COMPARISON: notebook cell 10's module-level encoder/decoder, for one setting.
    Returns (encoder, decoder, scale) after one dummy call so every weight exists."""
    scale = emb_scale_value(emb_scale)
    encoder = Encoder(frozen_embedding(src_matrix, "fasttext_src"), units, CONFIG["dropout"], scale)
    decoder = CopyDecoder(frozen_embedding(tgt_matrix, "fasttext_tgt"), TGT_V, units, CONFIG["attn_units"],
                          CONFIG["dropout"], scale, use_copy=use_copy)
    X, Yin, _ = make_arrays(train_df.iloc[:2])
    _enc_out, _state, _ids = encoder(tf.constant(X))
    decoder(tf.constant(Yin[:, 0]), _state, _enc_out, _ids)
    return encoder, decoder, scale


def param_counts(encoder, decoder):
    """Notebook cell 10's n_train / n_frozen."""
    n_train = sum(int(np.prod(v.shape)) for v in encoder.trainable_variables + decoder.trainable_variables)
    n_frozen = sum(int(np.prod(v.shape)) for v in encoder.non_trainable_variables + decoder.non_trainable_variables)
    return n_train, n_frozen


# ---------------- notebook cell 12: training functions (wrapped so each run gets its own) ----------------
def make_dataset(X, y_in, y_out, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((X, y_in, y_out))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(CONFIG["batch_size"]).prefetch(tf.data.AUTOTUNE)


def make_steps(encoder, decoder, optimizer, tgt_steps):
    VARIABLES = encoder.trainable_variables + decoder.trainable_variables
    EPS = CONFIG["label_smoothing"]

    def sequence_loss(src, y_in, y_out, training):
        enc_out, state, src_ids = encoder(src, training=training)
        loss_sum, obj_sum, n_tokens, n_correct = tf.constant(0.0), tf.constant(0.0), tf.constant(0.0), tf.constant(0.0)
        for t in range(tgt_steps):                                   # teacher forcing
            logp, state, _ = decoder(y_in[:, t], state, enc_out, src_ids, training=training)
            target = y_out[:, t]
            m = tf.cast(tf.not_equal(target, PAD), tf.float32)
            nll = -tf.gather(logp, target, axis=1, batch_dims=1)       # -log P(correct word)
            smooth = -tf.reduce_mean(logp, axis=-1)                    # label smoothing term
            loss_sum += tf.reduce_sum(nll * m)
            obj_sum += tf.reduce_sum(((1.0 - EPS) * nll + EPS * smooth) * m)
            n_tokens += tf.reduce_sum(m)
            pred = tf.argmax(logp, axis=-1, output_type=target.dtype)
            n_correct += tf.reduce_sum(tf.cast(tf.equal(pred, target), tf.float32) * m)
        return loss_sum, obj_sum, n_tokens, n_correct

    @tf.function
    def train_step(src, y_in, y_out):
        with tf.GradientTape() as tape:
            loss_sum, obj_sum, n_tokens, n_correct = sequence_loss(src, y_in, y_out, training=True)
            objective = obj_sum / tf.maximum(n_tokens, 1.0)
        grads = tape.gradient(objective, VARIABLES)
        optimizer.apply_gradients([(g, v) for g, v in zip(grads, VARIABLES) if g is not None])
        return loss_sum, n_tokens, n_correct

    @tf.function
    def eval_step(src, y_in, y_out):
        loss_sum, _, n_tokens, n_correct = sequence_loss(src, y_in, y_out, training=False)
        return loss_sum, n_tokens, n_correct

    return train_step, eval_step, VARIABLES


def run_epoch(ds, step_fn):
    tot_loss = tot_tok = tot_cor = 0.0
    for src, y_in, y_out in ds:
        l, n, c = step_fn(src, y_in, y_out)
        tot_loss += float(l); tot_tok += float(n); tot_cor += float(c)  # noqa: E702
    return tot_loss / tot_tok, 100 * tot_cor / tot_tok


# ---------------- notebook cell 16: decoding ----------------
NEVER = [PAD, SOS]


def encode_batch(texts):
    seqs = [encode_src(t) for t in texts]
    X = np.zeros((len(seqs), max(len(s) for s in seqs)), dtype=np.int32)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
    return X


def banned(seq):
    # words that would repeat a word pair already in seq, plus the last word itself
    if not seq or not CONFIG["block_repeats"]:
        return []
    last = seq[-1]
    return [b for a, b in zip(seq, seq[1:]) if a == last] + [last]


# ---- COMPARISON: the shared D2 rule and <UNK> replacement = comparison/common/d2.py ----
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.d2 import CASE_VARIANTS, set_case_variants, banned_next_tokens, to_words  # noqa: E402,F401
from common import d2 as shared_d2  # noqa: E402
assert (PAD, UNK, SOS, EOS) == (shared_d2.PAD_IDX, shared_d2.UNK_IDX, shared_d2.SOS_IDX, shared_d2.EOS_IDX)


set_case_variants(tgt_vocab)


def ban_rule(rule):
    """COMPARISON: rule "his" = his banned(), "d2" = shared D2 rule, "none" = no blocking."""
    if rule == "his":
        return banned
    if rule == "d2":
        return lambda seq: banned_next_tokens(seq, block_repeat=True, block_adjacent=True)
    return lambda seq: []


def greedy_raw(encoder, decoder, texts, batch_size=128, rule="his", min_len=None):
    """Notebook greedy_raw; COMPARISON: model, ban rule and minimum length are arguments
    (defaults = his settings: his banned(), min length 3)."""
    min_len = CONFIG["min_len"] if min_len is None else min_len
    ban = ban_rule(rule)
    MAXLEN = CONFIG["max_decode_len"]
    out = []
    for start in range(0, len(texts), batch_size):
        src = tf.constant(encode_batch(texts[start:start + batch_size]))
        enc_out, state, src_ids = encoder(src, training=False)
        n = src.shape[0]
        token = tf.fill([n], SOS)
        seqs, pos, done = [[] for _ in range(n)], [[] for _ in range(n)], np.zeros(n, dtype=bool)
        for step in range(MAXLEN):
            logp, state, attn = decoder(token, state, enc_out, src_ids, training=False)
            logp = np.array(logp.numpy(), dtype=np.float32, copy=True)
            logp[:, NEVER] = -1e9
            if step < min_len:
                logp[:, EOS] = -1e9
            for r in range(n):
                b = ban(seqs[r])
                if b:
                    logp[r, b] = -1e9
            nxt = logp.argmax(-1).astype(np.int32)
            a_pos = attn.numpy().argmax(-1)
            for r in range(n):
                if not done[r]:
                    seqs[r].append(int(nxt[r])); pos[r].append(int(a_pos[r]))  # noqa: E702
                    done[r] = nxt[r] == EOS
            if done.all():
                break
            token = tf.constant(nxt)
        out += list(zip(seqs, pos))
    return out


def beam_raw(encoder, decoder, text, beam_size, length_penalty=1.0, rule="his", min_len=None, record=False):
    """Notebook beam_raw; COMPARISON: model, ban rule, minimum length are arguments (defaults = his),
    record=True also returns per token (attention entropy, p_gen, copy share)."""
    min_len = CONFIG["min_len"] if min_len is None else min_len
    ban = ban_rule(rule)
    MAXLEN = CONFIG["max_decode_len"]
    src = tf.constant(encode_batch([text]))
    enc_out, state, src_ids = encoder(src, training=False)
    live = [([], 0.0, [], [])]                                     # (tokens, sum of log-probs, attention argmax, extras)
    finished, hit_max_len = [], True
    for step in range(MAXLEN):
        width = beam_size - len(finished)                          # beam shrinks as headlines finish
        n = len(live)
        prev = tf.constant([t[-1] if t else SOS for t, _, _, _ in live], dtype=tf.int32)
        logp, new_state, attn, (p_gen, p_copy, probs) = decoder(
            prev, state, tf.repeat(enc_out, n, 0), tf.repeat(src_ids, n, 0), training=False, return_extra=True)
        logp = np.array(logp.numpy(), dtype=np.float64, copy=True)
        logp[:, NEVER] = -np.inf
        if step < min_len:
            logp[:, EOS] = -np.inf
        for r, (toks, _, _, _) in enumerate(live):
            b = ban(toks)
            if b:
                logp[r, b] = -np.inf
        totals = (np.array([s for _, s, _, _ in live])[:, None] + logp).ravel()
        top = np.argsort(-totals)[:width]
        a_pos = attn.numpy().argmax(-1)
        if record:
            w = attn.numpy()
            ent = -(w * np.log(np.clip(w, 1e-12, None))).sum(-1)
            pg = p_gen.numpy()[:, 0] if p_gen is not None else np.full(n, np.nan)
            pc = p_copy.numpy() if p_copy is not None else None
            pr = probs.numpy()
        new_live, rows = [], []
        for flat in top:
            if not np.isfinite(totals[flat]):
                continue
            row, tok = divmod(int(flat), TGT_V)
            toks, _, ap, ex = live[row]
            if record:
                cs = float((1 - pg[row]) * pc[row, tok] / max(pr[row, tok], 1e-12)) if pc is not None else np.nan
                ex = ex + [(float(ent[row]), float(pg[row]), cs)]
            hyp = (toks + [tok], float(totals[flat]), ap + [int(a_pos[row])], ex)
            if tok == EOS:
                finished.append(hyp)
            else:
                new_live.append(hyp); rows.append(row)  # noqa: E702
        if not new_live:
            hit_max_len = False
            break
        live = new_live
        state = tf.gather(new_state, rows)
    if hit_max_len or not finished:
        finished += live
    best = max(finished, key=lambda h: h[1] / (len(h[0]) ** length_penalty))
    return (best[0], best[2], best[3]) if record else (best[0], best[2])


def d2_beam_raw(encoder, decoder, text, beam_size=10, length_penalty=0.6, block=True, record=False):
    """COMPARISON: his encoder / decoder inside the shared decoder comparison/common/d2.py beam_search
    (D2: block=True, D2r: block=False). Same return value as beam_raw."""
    src = tf.constant(encode_batch([text]))
    enc_out, state, src_ids = encoder(src, training=False)
    st = {"state": state}

    def step(prev_tokens, keep_rows):
        if keep_rows is not None:
            st["state"] = tf.gather(st["new_state"], keep_rows)
        n = len(prev_tokens)
        prev = tf.constant(prev_tokens, dtype=tf.int32)
        logp, st["new_state"], attn, (p_gen, p_copy, probs) = decoder(
            prev, st["state"], tf.repeat(enc_out, n, 0), tf.repeat(src_ids, n, 0), training=False,
            return_extra=True)
        logp = tf.nn.log_softmax(logp, axis=-1).numpy()      # his log(probs + 1e-10), renormalised
        copy_info = None
        if record and p_copy is not None:
            pg, pc, pr = p_gen.numpy()[:, 0], p_copy.numpy(), probs.numpy()

            def copy_info(row, tok):
                return float(pg[row]), float((1 - pg[row]) * pc[row, tok] / max(pr[row, tok], 1e-12))
        return logp, attn.numpy(), copy_info

    return shared_d2.beam_search(step, beam_size, CONFIG["max_decode_len"], length_penalty, block, block, record)


def to_text(raw, texts, unk_replace=True):
    preds = []
    for (ids, pos, *_), text in zip(raw, texts):
        src_words = text.split() + ["<EOS>"]
        words = []
        for tok, p in zip(ids, pos):
            if tok == EOS:
                break
            if tok == UNK and unk_replace:
                if p < len(src_words) and src_words[p] != "<EOS>" and (not words or words[-1] != src_words[p]):
                    words.append(src_words[p])
            else:
                words.append(tgt_itos[tok])
        preds.append(" ".join(words))
    return preds


# ---------------- notebook cell 22 ----------------
def to_text_plain(raw, texts):
    # ids -> words, <UNK> replaced by the attended article word, no repeat filtering
    preds = []
    for (ids, pos, *_), text in zip(raw, texts):
        src_words = text.split() + ["<EOS>"]
        words = []
        for tok, p in zip(ids, pos):
            if tok == EOS:
                break
            if tok == UNK:
                if p < len(src_words) and src_words[p] != "<EOS>":
                    words.append(src_words[p])
            else:
                words.append(tgt_itos[tok])
        preds.append(" ".join(words))
    return preds


def raw_to_words(raw, texts, unk_replace):
    """COMPARISON: to_words over a list of (ids, attention argmax, ...). Returns (preds, n replaced)."""
    idx2word = dict(enumerate(tgt_itos))
    preds, n_rep = [], 0
    for (ids, pos, *_), text in zip(raw, texts):
        words, n = to_words(ids, pos, text.split() + ["<EOS>"], idx2word, unk_replace)
        preds.append(" ".join(words))
        n_rep += n
    return preds, n_rep


def set_seeds():
    """Notebook cell 3."""
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)  # noqa: E702
