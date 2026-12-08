"""
LSTM / BiLSTM encoder-decoder with Bahdanau (additive) attention.

Shapes use: B = batch, S = source length, T = target length, L_e / L_d = encoder / decoder layers,
E = 300 (FastText embedding), H_enc = 512 (encoder state), H_dec = 256, A = 256 (attention),
V = target vocab.

Default Config: 1 layer each, attention on, FastText 300d with partial freezing.

Run the unit checks from the repo root:
    python comparison/arch/model.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

REPO_ROOT = Path(__file__).resolve().parents[2]   # rnn_seq2seq/
sys.path.insert(0, str(REPO_ROOT / "shared"))

import shared_preprocessing as sp
import fasttext_embeddings as fte
from partial_freeze import PartiallyFrozenEmbedding

PAD_IDX = 0
UNK_IDX = 1


class StackedLSTM(nn.Module):
    """Stacked LSTM with residual connections (Wu et al. 2016): layer k >= 1 adds its input to its
    output. Same parameters, inputs (packed or padded) and (h, c) layout as nn.LSTM(num_layers=L);
    dropout between layers as in nn.LSTM. Used only when residual=True and there are 2+ layers."""

    def __init__(self, input_size, hidden_size, num_layers, dropout, bidirectional=False):
        super().__init__()
        self.dirs = 2 if bidirectional else 1
        self.layers = nn.ModuleList([
            nn.LSTM(input_size if k == 0 else hidden_size * self.dirs, hidden_size,
                    batch_first=True, bidirectional=bidirectional)
            for k in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None):
        packed = isinstance(x, PackedSequence)
        data = lambda s: s.data if packed else s                                     # noqa: E731
        wrap = lambda d, ref: (PackedSequence(d, ref.batch_sizes, ref.sorted_indices,  # noqa: E731
                                              ref.unsorted_indices) if packed else d)
        hs, cs = [], []
        for k, layer in enumerate(self.layers):
            rows = slice(k * self.dirs, (k + 1) * self.dirs)
            out, (h, c) = layer(x, None if state is None else (state[0][rows], state[1][rows]))
            if k > 0:
                out = wrap(data(out) + data(x), out)                                 # residual
            hs.append(h)
            cs.append(c)
            x = wrap(self.dropout(data(out)), out) if k < len(self.layers) - 1 else out
        return x, (torch.cat(hs), torch.cat(cs))


def _lstm(input_size, hidden_size, num_layers, dropout, residual, bidirectional=False):
    if residual and num_layers > 1:
        return StackedLSTM(input_size, hidden_size, num_layers, dropout, bidirectional)
    return nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                   dropout=dropout if num_layers > 1 else 0.0,   # applied between layers only
                   batch_first=True, bidirectional=bidirectional)


def lstm_layer_weight(rnn, k):
    """weight_ih of layer k for nn.LSTM or StackedLSTM."""
    return rnn.layers[k].weight_ih_l0 if isinstance(rnn, StackedLSTM) else getattr(rnn, f"weight_ih_l{k}")


# ============================================================
# Encoder (J&M 14.4, 14.5)
# ============================================================

class Encoder(nn.Module):
    """Reads the article and returns one 512-d state per source position (from the top layer),
    plus the initial (h, c) for every decoder layer, produced by the bridge."""

    def __init__(self, embedding, encoder_type, enc_out_dim, dec_hidden, dropout,
                 enc_layers=1, dec_layers=1, residual=False, bridge_act="tanh"):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.bidirectional = encoder_type == "bilstm"
        self.dec_layers = dec_layers
        self.bridge_act = bridge_act
        num_dirs = 2 if self.bidirectional else 1
        self.has_cell = encoder_type in ("bilstm", "lstm")
        if self.has_cell:
            self.rnn = _lstm(embedding.embedding_dim, enc_out_dim // num_dirs,   # 256 per direction, or 512
                             enc_layers, dropout, residual, bidirectional=self.bidirectional)
        else:   # comparison: gru / rnn (tanh), 512 units, unidirectional; returns h_n only
            if residual and enc_layers > 1:
                raise ValueError("residual stacking is implemented for LSTM encoders only")
            cell = nn.GRU if encoder_type == "gru" else nn.RNN
            extra = {} if encoder_type == "gru" else {"nonlinearity": "tanh"}
            self.rnn = cell(embedding.embedding_dim, enc_out_dim, num_layers=enc_layers,
                            dropout=dropout if enc_layers > 1 else 0.0, batch_first=True, **extra)
        # Bridge: separate projections for h and c. Input = final states of all encoder layers
        # (both directions), output = one initial state per decoder layer.
        # Default 1 layer each: Linear(512 -> 256), as in Phase 1.
        self.bridge_h = nn.Linear(enc_layers * enc_out_dim, dec_layers * dec_hidden)
        self.bridge_c = nn.Linear(enc_layers * enc_out_dim, dec_layers * dec_hidden)

    def forward(self, src, src_lengths):
        # src: (B, S) ids, src_lengths: (B,)
        emb = self.dropout(self.embedding(src))                        # (B, S, E)

        # Packing lets the LSTM skip padding; lengths must be on the CPU.
        packed = pack_padded_sequence(emb, src_lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        if self.has_cell:
            packed_out, (h_n, c_n) = self.rnn(packed)                  # h_n, c_n: (L_e*dirs, B, H)
        else:   # gru / rnn: no cell state, so h_n feeds both bridge_h and bridge_c
            packed_out, h_n = self.rnn(packed)
            c_n = h_n
        # total_length keeps S equal to src.size(1) so outputs line up with the mask.
        enc_outputs, _ = pad_packed_sequence(packed_out, batch_first=True,
                                             total_length=src.size(1))  # (B, S, 512), zeros at pads

        h0 = self._bridge(self.bridge_h, h_n)                          # (L_d, B, 256)
        c0 = self._bridge(self.bridge_c, c_n)
        return enc_outputs, (h0, c0)

    def _bridge(self, linear, state):
        # state rows are ordered layer0-fwd, layer0-bwd, layer1-fwd, ... For one BiLSTM layer this
        # concatenates [forward after the last word ; backward after reaching the first word].
        B = state.size(1)
        flat = state.transpose(0, 1).reshape(B, -1)                    # (B, L_e*512)
        out = linear(flat)                                             # (B, L_d*256)
        out = torch.tanh(out) if self.bridge_act == "tanh" else torch.relu(out) if self.bridge_act == "relu" else out
        return out.view(B, self.dec_layers, -1).transpose(0, 1).contiguous()   # (L_d, B, 256)


# ============================================================
# Bahdanau / additive attention (J&M 14.8)
# ============================================================

class BahdanauAttention(nn.Module):
    """score(s, h_j) = v^T tanh(W_s s + W_h h_j); softmax over source positions."""

    def __init__(self, dec_hidden, enc_out_dim, attn_dim, coverage=False):
        super().__init__()
        self.W_s = nn.Linear(dec_hidden, attn_dim, bias=False)
        self.W_h = nn.Linear(enc_out_dim, attn_dim, bias=True)   # one bias for the sum is enough
        self.v = nn.Linear(attn_dim, 1, bias=False)
        # coverage (See et al. 2017): + w_cov c_i inside the tanh; starts at 0 = the pointer model
        self.W_cov = nn.Linear(1, attn_dim, bias=False) if coverage else None
        if coverage:
            nn.init.zeros_(self.W_cov.weight)

    def project_encoder(self, enc_outputs):
        # W_h h_j does not depend on the decoder step: compute it once per batch.
        return self.W_h(enc_outputs)                                    # (B, S, A)

    def forward(self, s_prev, enc_proj, enc_outputs, mask, cov=None):
        # s_prev: (B, 256) previous decoder hidden state (top layer)
        # enc_proj: (B, S, A), enc_outputs: (B, S, 512), mask: (B, S) True = real token
        # cov: (B, S) sum of the earlier steps' attention (coverage only)
        pre = enc_proj + self.W_s(s_prev).unsqueeze(1)
        if self.W_cov is not None:
            pre = pre + self.W_cov(cov.unsqueeze(-1))                    # (B, S, A)
        scores = self.v(torch.tanh(pre)).squeeze(-1)                     # (B, S)
        scores = scores.masked_fill(~mask, float("-inf"))               # pads get exactly 0 weight
        weights = torch.softmax(scores, dim=-1)                         # (B, S), rows sum to 1
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # (B, 512)
        return context, weights


class LuongGeneralAttention(nn.Module):
    """score(s, h_j) = s^T W_a h_j (Luong et al. 2015, "general"); softmax over source positions.
    Same query as Bahdanau here (previous decoder state s_{t-1}), so only the score function changes.
    ("dot" needs encoder and decoder states of equal size: 512 vs 256 here, so it is not offered.)"""

    def __init__(self, dec_hidden, enc_out_dim):
        super().__init__()
        self.W_a = nn.Linear(enc_out_dim, dec_hidden, bias=False)

    def project_encoder(self, enc_outputs):
        return self.W_a(enc_outputs)                                    # (B, S, 256)

    def forward(self, s_prev, enc_proj, enc_outputs, mask, cov=None):   # cov unused (no coverage here)
        scores = torch.bmm(enc_proj, s_prev.unsqueeze(2)).squeeze(2)    # (B, S)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # (B, 512)
        return context, weights


# ============================================================
# Decoder (J&M 14.7)
# ============================================================

class Decoder(nn.Module):
    """One step: attend with s_{t-1}, feed [emb(y_{t-1}); context] to the LSTM,
    predict from [h_t; context].
    With use_attention=False: feed emb(y_{t-1}) only and predict from h_t only
    (the article reaches the decoder only through the bridge's initial state)."""

    def __init__(self, embedding, enc_out_dim, dec_hidden, attn_dim, dropout,
                 dec_layers=1, attention="bahdanau", residual=False, output_layer="linear",
                 pointer=False, coverage=False):
        super().__init__()
        self.embedding = embedding
        self.pointer = pointer
        self.coverage = coverage
        self.dropout = nn.Dropout(dropout)
        self.use_attention = attention != "none"
        ctx_dim = enc_out_dim if self.use_attention else 0
        if attention == "bahdanau":
            self.attention = BahdanauAttention(dec_hidden, enc_out_dim, attn_dim, coverage)
        elif attention == "luong_general":
            self.attention = LuongGeneralAttention(dec_hidden, enc_out_dim)
        self.rnn = _lstm(embedding.embedding_dim + ctx_dim, dec_hidden, dec_layers, dropout,
                         residual)                                      # 612 -> 256
        # luong_tanh: attentional hidden state tanh(W_c [h; context]) (768 -> 256), then -> V
        self.W_c = (nn.Linear(dec_hidden + ctx_dim, dec_hidden, bias=False)
                    if output_layer == "luong_tanh" else None)
        out_in = dec_hidden if self.W_c is not None else dec_hidden + ctx_dim
        self.out = nn.Linear(out_in, embedding.num_embeddings)          # 768 (or 256) -> V
        if pointer:   # p_gen = sigmoid(w_c . context + w_s . s_t + w_x . x_t + b)   (512 + 256 + 300 -> 1)
            self.p_gen_linear = nn.Linear(ctx_dim + dec_hidden + embedding.embedding_dim, 1)
            self.force_p_gen = None     # checks only: fix p_gen to this value
            self.last_p_gen = None      # (B, 1) from the latest step, for analysis

    def final_distribution(self, logits, weights, p_gen, src_ext, n_ext):
        """P = p_gen * P_vocab (zero-padded to V + n_ext) + (1 - p_gen) * attention summed onto the
        article's extended ids. logits (B, V), weights / src_ext (B, S), p_gen (B, 1) -> (B, V + n_ext)."""
        p = torch.softmax(logits, dim=-1) * p_gen
        if n_ext:
            p = nn.functional.pad(p, (0, n_ext))
        return p.scatter_add(1, src_ext, weights * (1 - p_gen))

    def step(self, prev_tokens, h, c, enc_outputs, enc_proj, mask, src_ext=None, n_ext=0, cov=None):
        # prev_tokens: (B,), h, c: (L_d, B, 256). Pointer: src_ext (B, S) extended ids, n_ext new words.
        # Coverage: cov (B, S) = sum of the earlier steps' attention; the caller adds this step's weights.
        # Returns logits (B, V); pointer: log P (B, V + n_ext) instead, which works the same downstream.
        if self.pointer:   # an extended id (copied new word) is fed back as <UNK>
            prev_tokens = prev_tokens.masked_fill(prev_tokens >= self.out.out_features, UNK_IDX)
        emb = self.dropout(self.embedding(prev_tokens))                 # (B, E)
        if self.use_attention:
            # Query = top decoder layer's previous state.
            context, weights = self.attention(h[-1], enc_proj, enc_outputs, mask, cov)  # (B, 512), (B, S)
            rnn_in = torch.cat([emb, context], dim=-1).unsqueeze(1)     # (B, 1, 612)
        else:
            weights = torch.zeros(mask.shape, device=mask.device)       # no attention: all-zero weights
            rnn_in = emb.unsqueeze(1)                                   # (B, 1, 100)
        out, (h, c) = self.rnn(rnn_in, (h, c))                          # out: (B, 1, 256)
        features = out.squeeze(1)
        if self.use_attention:
            features = torch.cat([features, context], dim=-1)           # (B, 768)
        if self.W_c is not None:
            features = torch.tanh(self.W_c(features))                   # (B, 256)
        logits = self.out(self.dropout(features))                       # (B, V)
        if self.pointer:
            p_gen = torch.sigmoid(self.p_gen_linear(torch.cat([context, out.squeeze(1), emb], dim=-1)))
            if self.force_p_gen is not None:
                p_gen = torch.full_like(p_gen, self.force_p_gen)
            self.last_p_gen = p_gen
            logits = torch.log(self.final_distribution(logits, weights, p_gen, src_ext, n_ext) + 1e-12)
        return logits, h, c, weights


# ============================================================
# Full model
# ============================================================

def source_mask(src_lengths, max_len):
    # True for real tokens (incl. <EOS>), False for padding. (B, S)
    positions = torch.arange(max_len, device=src_lengths.device)
    return positions.unsqueeze(0) < src_lengths.unsqueeze(1)


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, src, src_lengths):
        enc_outputs, (h, c) = self.encoder(src, src_lengths)
        mask = source_mask(src_lengths.to(src.device), src.size(1))
        enc_proj = (self.decoder.attention.project_encoder(enc_outputs)
                    if self.decoder.use_attention else None)
        return enc_outputs, enc_proj, mask, h, c

    def forward(self, src, src_lengths, tgt, tf_ratio=1.0, src_ext=None, n_ext=0):
        """Decoder input tgt[:, :-1], the model predicts tgt[:, 1:].
        tf_ratio = 1.0: teacher forcing, the true previous word is always fed (the default).
        tf_ratio < 1.0: at each step, for each example independently, the true previous word is
        fed with probability tf_ratio, otherwise the model's own most likely previous word
        (scheduled sampling, Bengio et al. 2015). No random numbers are drawn when tf_ratio = 1.
        Returns logits (B, T-1, V) and attention weights (B, T-1, S)."""
        enc_outputs, enc_proj, mask, h, c = self.encode(src, src_lengths)
        dec_in = tgt[:, :-1]
        steps = dec_in.size(1)
        all_logits, all_weights = [], []
        prev = dec_in[:, 0]                                             # <SOS>
        cov = torch.zeros(mask.shape, device=src.device) if self.decoder.coverage else None   # c_0 = 0
        for t in range(steps):
            logits, h, c, w = self.decoder.step(prev, h, c, enc_outputs, enc_proj, mask, src_ext, n_ext, cov)
            if cov is not None:
                cov = cov + w
            all_logits.append(logits)
            all_weights.append(w)
            if t + 1 < steps:
                prev = dec_in[:, t + 1]
                if tf_ratio < 1.0:
                    # Coin flips on the CPU generator, so they are reproducible on MPS too.
                    use_gold = (torch.rand(prev.size(0)) < tf_ratio).to(prev.device)
                    prev = torch.where(use_gold, prev, logits.argmax(dim=-1).detach())
        return torch.stack(all_logits, dim=1), torch.stack(all_weights, dim=1)


def _fasttext_embedding(cfg, vocab, side):
    """One side's embedding from the prebuilt FastText matrix (embeddings/<set>_<side>_ft300.npy).
    Returns (embedding module, % of vocab types whose vector comes from FastText's word list)."""
    matrix = fte.load_matrix(cfg.embedding_set, side)
    source = fte.load_source_map(cfg.embedding_set, side)
    if matrix.shape != (len(vocab), cfg.emb_dim) or set(source) != set(vocab):
        raise ValueError(f"{cfg.embedding_set}_{side}_ft300.npy {matrix.shape} does not match the "
                         f"{side} vocab ({len(vocab)} words, emb_dim {cfg.emb_dim})")
    words = [w for w in vocab if source[w] not in ("pad", "special")]
    coverage = 100 * sum(source[w] in ("word", "recased") for w in words) / len(words)
    if cfg.sos_eos_to_median:   # '</s>' is ~13x longer than a typical word: shrink it to the median
        median = float(np.median(np.linalg.norm(matrix[[vocab[w] for w in words]], axis=1)))
        for tok in ("<SOS>", "<EOS>"):
            row = matrix[vocab[tok]]
            matrix[vocab[tok]] = row * (median / np.linalg.norm(row))
    if cfg.emb_scale != 1.0:    # same directions, larger vectors (<PAD> stays zero)
        matrix = (matrix * np.float32(cfg.emb_scale)).astype(np.float32)
    if cfg.embedding_mode == "partial_freeze":
        emb = PartiallyFrozenEmbedding(matrix, fte.trainable_mask(source, vocab, cfg.embedding_mode))
    else:   # frozen: nothing trained; trainable: every row trained
        emb = nn.Embedding.from_pretrained(torch.from_numpy(matrix), padding_idx=PAD_IDX,
                                           freeze=cfg.embedding_mode == "frozen")
    return emb, coverage


def make_embeddings(cfg, src_vocab, tgt_vocab, pretrained=None):
    """Returns (src_embedding, tgt_embedding, (src_coverage, tgt_coverage)), from the FastText
    matrices of cfg.embedding_set. `pretrained` is unused (kept so old call sites still work).
    frozen          (default) every row fixed at its FastText vector; nothing trained
    partial_freeze  ablation: word-list rows fixed; subword rows and <UNK>/<SOS>/<EOS> trained
    trainable       ablation: FastText init, every row trained
    No random vectors: <PAD> is zero, <SOS>/<EOS> = FastText '</s>', <UNK> = mean word vector."""
    src_emb, src_cov = _fasttext_embedding(cfg, src_vocab, "src")
    tgt_emb, tgt_cov = _fasttext_embedding(cfg, tgt_vocab, "tgt")
    return src_emb, tgt_emb, (src_cov, tgt_cov)


def build_model(cfg, src_vocab, tgt_vocab, pretrained=None):
    """Default: encoder and decoder embeddings both FastText 300d, frozen."""
    src_emb, tgt_emb, cov = make_embeddings(cfg, src_vocab, tgt_vocab)
    encoder = Encoder(src_emb, cfg.encoder_type, cfg.enc_out_dim, cfg.dec_hidden, cfg.dropout,
                      enc_layers=cfg.enc_layers, dec_layers=cfg.dec_layers,
                      residual=cfg.residual, bridge_act=cfg.bridge_act)
    decoder = Decoder(tgt_emb, cfg.enc_out_dim, cfg.dec_hidden, cfg.attn_dim, cfg.dropout,
                      dec_layers=cfg.dec_layers, attention=cfg.attention,
                      residual=cfg.residual, output_layer=cfg.output_layer, pointer=cfg.pointer,
                      coverage=cfg.coverage)
    return Seq2Seq(encoder, decoder), cov


def count_parameters(model):
    """Trainable = parameters the optimizer updates.
    Frozen = FastText embedding rows held fixed (stored as a buffer, not a parameter)."""
    parts = {
        "encoder embedding": model.encoder.embedding,
        "encoder LSTM": model.encoder.rnn,
        "bridge (h, c)": nn.ModuleList([model.encoder.bridge_h, model.encoder.bridge_c]),
    }
    if model.decoder.use_attention:
        parts["attention"] = model.decoder.attention
    parts.update({
        "decoder embedding": model.decoder.embedding,
        "decoder LSTM": model.decoder.rnn,
        "output layer": (model.decoder.out if model.decoder.W_c is None
                         else nn.ModuleList([model.decoder.W_c, model.decoder.out])),
    })
    if model.decoder.pointer:
        parts["copy switch p_gen"] = model.decoder.p_gen_linear
    rows = {}
    for name, module in parts.items():
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        frozen = 0
        if isinstance(module, PartiallyFrozenEmbedding):
            frozen = (module.num_embeddings - len(module.train_ids)) * module.embedding_dim
        elif isinstance(module, nn.Embedding) and not module.weight.requires_grad:
            frozen = module.weight.numel()
        rows[name] = (trainable, frozen)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_trainable == sum(t for t, _ in rows.values()), "parameter breakdown misses a module"
    return rows, total_trainable, sum(f for _, f in rows.values())


def print_parameters(model):
    rows, trainable, frozen = count_parameters(model)
    print(f"  {'component':<20}{'trainable':>12}{'frozen':>12}")
    for name, (t, f) in rows.items():
        print(f"  {name:<20}{t:>12,}{f:>12,}")
    print(f"  {'TOTAL':<20}{trainable:>12,}{frozen:>12,}")
    return trainable, frozen


# ============================================================
# Unit checks (Phase 1, extended in tuning Phase A)
# ============================================================

def _embedding_param(emb):
    return emb.trainable if isinstance(emb, PartiallyFrozenEmbedding) else emb.weight


def run_checks(batch, src_vocab, tgt_vocab, glove, label=None, **overrides):
    import math
    from config import Config, set_seed

    cfg = Config(**overrides)
    set_seed(cfg.seed)
    model, (src_cov, tgt_cov) = build_model(cfg, src_vocab, tgt_vocab, glove)
    src, src_lengths, tgt = batch
    B, S = src.shape
    T = tgt.size(1)
    V = len(tgt_vocab)
    attn_on = cfg.attention != "none"

    print(f"\n==================== {label or overrides or 'default'} ====================")
    print(f"Encoder LSTM: {cfg.enc_layers} layer(s), hidden {cfg.enc_hidden} x {cfg.num_directions} "
          f"direction(s) -> states of size {cfg.enc_out_dim}; decoder {cfg.dec_layers} layer(s); "
          f"attention {cfg.attention}; embeddings {cfg.embedding_mode}")
    print(f"FastText word-list coverage (vocab types): source {src_cov:.1f}%, target {tgt_cov:.1f}%")
    print_parameters(model)
    rows, _, _ = count_parameters(model)
    non_emb = sum(t for name, (t, _) in rows.items() if "embedding" not in name)
    emb_rows = {name: t // cfg.emb_dim for name, (t, _) in rows.items() if "embedding" in name}
    print(f"Trainable excluding embeddings: {non_emb:,}; trainable embedding rows: {emb_rows}")

    checks = {}

    # Shapes, attention properties (eval mode: no dropout, deterministic).
    model.eval()
    with torch.no_grad():
        enc_outputs, (h0, c0) = model.encoder(src, src_lengths)
        logits, attn = model(src, src_lengths, tgt)
    mask = source_mask(src_lengths, S)
    print(f"src {tuple(src.shape)}  tgt {tuple(tgt.shape)}  ->  "
          f"enc_outputs {tuple(enc_outputs.shape)}  h0 {tuple(h0.shape)}  "
          f"logits {tuple(logits.shape)}  attn {tuple(attn.shape)}")

    checks[f"logits shape == (B, T-1, {V})"] = tuple(logits.shape) == (B, T - 1, V)
    if not overrides:   # default BiLSTM 256x2 + LSTM 256, FastText 300d
        expected = 1_142_784 + 262_656 + 197_120 + 1_095_680 + (256 + 512 + 1) * V
        checks[f"trainable excluding embeddings == {expected:,}"] = non_emb == expected
    if cfg.residual:   # residual adds no weights: same count as the plain stacked model
        plain, _ = build_model(Config(**{**overrides, "residual": False}), src_vocab, tgt_vocab)
        checks["residual model has the same trainable count as without residual"] = (
            count_parameters(plain)[1] == count_parameters(model)[1])
    checks["bridge gives (dec_layers, B, 256)"] = (tuple(h0.shape) == (cfg.dec_layers, B, cfg.dec_hidden)
                                                   and h0.shape == c0.shape)
    checks["attention shape == (B, T-1, S)"] = tuple(attn.shape) == (B, T - 1, S)
    if attn_on:
        checks["attention sums to 1 over source positions"] = torch.allclose(
            attn.sum(-1), torch.ones(B, T - 1), atol=1e-5)
        checks["attention is exactly 0 on padding"] = bool(
            (attn.masked_select(~mask.unsqueeze(1)) == 0).all())
    else:
        checks["no-attention model returns all-zero weights"] = bool((attn == 0).all())
    checks["encoder outputs are 0 on padding (packing works)"] = bool(
        (enc_outputs.masked_select(~mask.unsqueeze(-1)) == 0).all())

    # Padding invariance: the shortest article alone vs inside the padded batch.
    i = int(src_lengths.argmin())
    L = int(src_lengths[i])
    with torch.no_grad():
        logits_alone, _ = model(src[i:i + 1, :L], src_lengths[i:i + 1], tgt[i:i + 1])
    tgt_len_i = int((tgt[i] != PAD_IDX).sum()) - 1        # real decoder steps for example i
    diff = (logits_alone[0, :tgt_len_i] - logits[i, :tgt_len_i]).abs().max().item()
    print(f"Padding invariance: example {i} (length {L} vs padded {S}) max |logit diff| = {diff:.2e}")
    checks["same output with and without extra padding"] = diff < 1e-4

    # Teacher forcing: ratio 1.0 must equal the default call; ratio 0 must differ (own predictions fed).
    with torch.no_grad():
        logits_tf1, _ = model(src, src_lengths, tgt, tf_ratio=1.0)
        logits_tf0, _ = model(src, src_lengths, tgt, tf_ratio=0.0)
    checks["tf_ratio=1.0 identical to plain teacher forcing"] = torch.equal(logits_tf1, logits)
    checks["tf_ratio=0.0 changes the decoder inputs"] = not torch.equal(logits_tf0[:, 1:], logits[:, 1:])

    # Initial loss and gradient flow (train mode, with dropout, like real training).
    model.train()
    logits, _ = model(src, src_lengths, tgt)
    loss = nn.functional.cross_entropy(logits.reshape(-1, V), tgt[:, 1:].reshape(-1),
                                       ignore_index=PAD_IDX)
    print(f"Initial loss {loss.item():.3f}  vs  ln(V) = {math.log(V):.3f} (uniform guess)")
    checks["initial loss close to ln(V)"] = abs(loss.item() - math.log(V)) < 1.0
    loss.backward()
    grad_targets = {
        "bridge h": model.encoder.bridge_h.weight,
        "bridge c": model.encoder.bridge_c.weight,
        "encoder LSTM (layer 0)": lstm_layer_weight(model.encoder.rnn, 0),
        f"encoder LSTM (layer {cfg.enc_layers - 1})": lstm_layer_weight(model.encoder.rnn, cfg.enc_layers - 1),
        "decoder LSTM (layer 0)": lstm_layer_weight(model.decoder.rnn, 0),
        f"decoder LSTM (layer {cfg.dec_layers - 1})": lstm_layer_weight(model.decoder.rnn, cfg.dec_layers - 1),
    }
    if model.decoder.W_c is not None:
        grad_targets["output W_c (luong_tanh)"] = model.decoder.W_c.weight
    if cfg.embedding_mode != "frozen":
        grad_targets.update({"src embedding (trainable rows)": _embedding_param(model.encoder.embedding),
                             "tgt embedding (trainable rows)": _embedding_param(model.decoder.embedding)})
    else:
        checks["frozen embeddings have no trainable parameters"] = not any(
            p.requires_grad for p in list(model.encoder.embedding.parameters())
            + list(model.decoder.embedding.parameters()))
    if attn_on:
        grad_targets.update({f"attention {n}": p for n, p in model.decoder.attention.named_parameters()})
    no_grad = [n for n, p in grad_targets.items() if p.grad is None or p.grad.abs().sum() == 0]
    if no_grad:
        print("No gradient reached:", no_grad)
    checks["gradients reach bridge, all LSTM layers, embeddings (and attention)"] = not no_grad

    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return all(checks.values())


if __name__ == "__main__":
    import os
    from torch.utils.data import DataLoader

    os.chdir(REPO_ROOT)   # shared_preprocessing uses relative paths
    train_df, _, _ = sp.load_datasets()
    src_vocab = sp.load_vocab("src_vocab.json")
    tgt_vocab = sp.load_vocab("tgt_vocab.json")
    glove = None   # embeddings come from embeddings/*_ft300.npy (see make_embeddings)

    loader = DataLoader(sp.HeadlineDataset(train_df, src_vocab, tgt_vocab),
                        batch_size=64, shuffle=False, collate_fn=sp.collate_fn)
    batch = next(iter(loader))

    variants = {
        "bilstm (default)": {},
        "lstm": {"encoder_type": "lstm"},
        "bilstm, 2 enc + 2 dec layers": {"enc_layers": 2, "dec_layers": 2},
        "bilstm, 3 enc + 1 dec layers": {"enc_layers": 3, "dec_layers": 1},
        "lstm, 1 enc + 2 dec layers": {"encoder_type": "lstm", "dec_layers": 2},
        "bilstm, no attention": {"attention": "none"},
        "bilstm, partial_freeze (ablation)": {"embedding_mode": "partial_freeze"},
        "bilstm, fully trainable (ablation)": {"embedding_mode": "trainable"},
        "bilstm, emb_scale 13": {"emb_scale": 13.0},
        "bilstm, emb_scale 13 + </s> to median": {"emb_scale": 13.0, "sos_eos_to_median": True},
        "bilstm, residual (1 enc + 1 dec: no-op)": {"residual": True},
        "bilstm, residual 2 enc + 2 dec": {"residual": True, "enc_layers": 2, "dec_layers": 2},
        "bilstm, residual 3 enc + 1 dec": {"residual": True, "enc_layers": 3, "dec_layers": 1},
        "lstm, residual 2 enc + 2 dec": {"encoder_type": "lstm", "residual": True,
                                         "enc_layers": 2, "dec_layers": 2},
        "bilstm, luong_general attention": {"attention": "luong_general"},
        "bilstm, luong_tanh output layer": {"output_layer": "luong_tanh"},
        "bilstm, luong_tanh, no attention": {"output_layer": "luong_tanh", "attention": "none"},
        "bilstm, bridge relu": {"bridge_act": "relu"},
        "bilstm, bridge none": {"bridge_act": "none"},
        "gru 512": {"encoder_type": "gru"},
        "rnn 512": {"encoder_type": "rnn"},
        "gru 512, 2 enc + 2 dec layers": {"encoder_type": "gru", "enc_layers": 2, "dec_layers": 2},
        "rnn 512, residual 1 enc + 2 dec, luong_tanh": {"encoder_type": "rnn", "residual": True,
                                                        "dec_layers": 2, "output_layer": "luong_tanh"},
    }
    results = {name: run_checks(batch, src_vocab, tgt_vocab, glove, label=name, **ov)
               for name, ov in variants.items()}
    print("\n===== PHASE 1 (+ tuning Phase A variants) =====")
    for name, ok in results.items():
        print(f"{name:<34} {'PASS' if ok else 'FAIL'}")
    print("PHASE 1:", "PASS" if all(results.values()) else "FAIL")
