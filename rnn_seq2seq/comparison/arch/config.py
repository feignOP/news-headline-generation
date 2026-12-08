"""
All settings for the LSTM encoder-decoder in one place.

    from config import Config
    cfg = Config(encoder_type="lstm", run_name="lstm_ft300_s42")

Every option added for the tuning study defaults to the original behaviour, so
Config() is exactly the Phase 3 baseline and old config.json files still load.
"""

import json
import random
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np
import torch

OPTIMIZERS = ("adam", "adamw", "sgd", "adagrad")
LR_SCHEDULES = ("constant", "plateau")
TF_SCHEDULES = ("constant", "linear")
EMBEDDING_MODES = ("frozen", "partial_freeze", "trainable")
EMBEDDING_SETS = ("team", "big")
ATTENTION_TYPES = ("bahdanau", "luong_general", "none")
OUTPUT_LAYERS = ("linear", "luong_tanh")
BRIDGE_ACTS = ("tanh", "relu", "none")
EARLY_STOP_METRICS = ("val_loss", "val_chrf", "val_bertscore")


@dataclass
class Config:
    # --- run ---
    run_name: str = "bilstm_ft300_s42"
    seed: int = 42
    device: str = "auto"            # "auto" = CUDA, else MPS, else CPU; or "cuda" / "mps" / "cpu"

    # --- model ---
    encoder_type: str = "bilstm"    # "bilstm" (256 per direction) or "lstm" / "gru" / "rnn" (512)
    emb_dim: int = 300              # FastText crawl-300d-2M-subword
    enc_out_dim: int = 512          # encoder state size seen by attention, same for both types
    dec_hidden: int = 256
    attn_dim: int = 256
    dropout: float = 0.3            # embeddings, output layer, and between stacked LSTM layers
    enc_layers: int = 1             # stacked encoder LSTM layers (J&M 14.4)
    dec_layers: int = 1             # stacked decoder LSTM layers
    attention: str = "bahdanau"     # "bahdanau" (additive) | "luong_general" (s^T W h) | "none"
                                    # (decoder sees the article only via the bridge)
    residual: bool = False          # residual connections between stacked LSTM layers (layer 2 and up)
    output_layer: str = "linear"    # "linear": [h; context] -> V | "luong_tanh": tanh(W_c [h; context])
                                    # (dec_hidden) -> V (Luong et al. 2015, eq. 5)
    bridge_act: str = "tanh"        # activation of the encoder -> decoder bridge: tanh | relu | none
    pointer: bool = False           # pointer-generator copy mechanism (See et al. 2017)
    coverage: bool = False          # coverage (See et al. 2017): attention sees the sum of earlier attention
    cov_lambda: float = 1.0         # weight of the coverage loss sum_i min(a_t,i, c_t,i)
    init_ckpt: str = ""             # start from this checkpoint (path from rnn_seq2seq/); new weights
                                    # (w_cov) keep their init. "" = train from scratch
    embedding_mode: str = "frozen"  # every FastText row fixed (default) | ablations: partial_freeze
                                    # (subword rows + specials trained) | trainable (all rows)
    embedding_set: str = "team"     # embeddings/{team,big}_{src,tgt}_ft300.npy (must match the vocab)
    emb_scale: float = 1.0          # multiply every FastText row by this (directions unchanged); FastText
                                    # rows are ~13x smaller than GloVe's (per-dim std 0.039 vs 0.507)
    sos_eos_to_median: bool = False # rescale <SOS>/<EOS> ('</s>', length 6.98) to the median word length
                                    # (applied before emb_scale)

    # --- training ---
    train_rows: int = 0             # 0 = all of train.csv; n = a fixed random n rows (learning curve,
                                    # Phase G). Same seed-0 shuffle for every n, so subsets are nested.
    batch_size: int = 64
    optimizer: str = "adam"         # adam | adamw | sgd | adagrad
    lr: float = 1e-3
    weight_decay: float = 0.0       # L2 for adam/sgd/adagrad; decoupled decay for adamw
    momentum: float = 0.9           # SGD only
    lr_schedule: str = "constant"   # "constant" or "plateau" (multiply lr by plateau_factor when val loss stalls)
    plateau_factor: float = 0.5
    plateau_patience: int = 1       # epochs without val improvement before the lr is cut
    clip_norm: float = 1.0
    max_epochs: int = 30
    patience: int = 3               # early stopping: epochs without improvement in early_stop_metric
    min_epochs: int = 0             # early stopping may not end a run before this epoch (0 = no limit)
    stop_needs_loss_plateau: bool = False   # also require val loss to have stopped improving
                                            # (no new minimum in the latest epoch) before stopping
    tf_ratio: float = 1.0           # teacher forcing: probability of feeding the true previous word
    tf_schedule: str = "constant"   # "constant" = tf_ratio every epoch; "linear" = tf_ratio -> tf_end
    tf_end: float = 0.5             # linear schedule: ratio reached at epoch tf_decay_epochs
    tf_decay_epochs: int = 10
    label_smoothing: float = 0.0    # training loss only; val loss is always plain cross-entropy
    track_val_chrf: bool = False    # greedy-decode val each epoch and log chrF
    track_val_bertscore: bool = False   # ... and log BERTScore F1 (same settings as evaluate.py)
    early_stop_metric: str = "val_loss"  # what early stopping watches: val_loss | val_chrf | val_bertscore
                                         # best.pt = lowest val loss always; best_<metric>.pt otherwise

    # --- decoding ---
    max_decode_len: int = 25

    @property
    def num_directions(self):
        return 2 if self.encoder_type == "bilstm" else 1

    @property
    def enc_hidden(self):
        # Per-direction LSTM size, chosen so the encoder output is always enc_out_dim.
        return self.enc_out_dim // self.num_directions

    def tf_ratio_at(self, epoch):
        """Teacher-forcing ratio for a 1-based epoch (Bengio et al. 2015, per-epoch linear decay)."""
        if self.tf_schedule == "constant" or self.tf_decay_epochs <= 1:
            return self.tf_ratio
        frac = min(1.0, (epoch - 1) / (self.tf_decay_epochs - 1))
        return self.tf_ratio + frac * (self.tf_end - self.tf_ratio)

    def __post_init__(self):
        choices = {
            "encoder_type": ("bilstm", "lstm", "gru", "rnn"),
            "optimizer": OPTIMIZERS,
            "lr_schedule": LR_SCHEDULES,
            "tf_schedule": TF_SCHEDULES,
            "embedding_mode": EMBEDDING_MODES,
            "embedding_set": EMBEDDING_SETS,
            "attention": ATTENTION_TYPES,
            "output_layer": OUTPUT_LAYERS,
            "bridge_act": BRIDGE_ACTS,
            "early_stop_metric": EARLY_STOP_METRICS,
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.coverage and self.attention != "bahdanau":
            raise ValueError("coverage is implemented for bahdanau attention only")
        if self.pointer and self.attention == "none":
            raise ValueError("pointer needs attention (it copies with the attention weights)")
        if self.emb_scale <= 0:
            raise ValueError("emb_scale must be > 0")
        if self.train_rows < 0:
            raise ValueError("train_rows must be >= 0 (0 = all rows)")
        if self.enc_layers < 1 or self.dec_layers < 1:
            raise ValueError("enc_layers and dec_layers must be >= 1")
        for name in ("tf_ratio", "tf_end"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.early_stop_metric == "val_chrf" and not self.track_val_chrf:
            raise ValueError("early_stop_metric='val_chrf' needs track_val_chrf=True")
        if self.early_stop_metric == "val_bertscore" and not self.track_val_bertscore:
            raise ValueError("early_stop_metric='val_bertscore' needs track_val_bertscore=True")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        # Old config.json files lack the new keys; the defaults fill them in.
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def field_names(cls):
        return [f.name for f in fields(cls)]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="auto"):
    if name == "auto":
        name = ("cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)
