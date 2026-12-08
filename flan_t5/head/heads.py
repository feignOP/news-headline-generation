"""Residual MLP head for E1: h' = h + MLP(h), then the original lm_head."""

import torch.nn as nn

ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}


class ResidualMLP(nn.Module):
    """
    Linear(d -> w), act, dropout, [Linear(w -> w), act, dropout] x (layers - 1), Linear(w -> d).
    The last Linear starts at zero, so the head starts as the identity (zero-shot behaviour).
    """

    def __init__(self, d_model=768, width=256, layers=1, act="relu", dropout=0.1):
        super().__init__()
        mods = [nn.Linear(d_model, width), ACTS[act](), nn.Dropout(dropout)]
        for _ in range(layers - 1):
            mods += [nn.Linear(width, width), ACTS[act](), nn.Dropout(dropout)]
        last = nn.Linear(width, d_model)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*mods, last)

    def forward(self, h):
        return h + self.net(h)


def install_head(model, mlp):
    """model.lm_head = Sequential(mlp, original lm_head), so generate() works unchanged."""
    model.lm_head = nn.Sequential(mlp, model.lm_head)
    return model
