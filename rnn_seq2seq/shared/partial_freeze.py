"""
partial_freeze.py — optional embedding layer that keeps GloVe rows fixed.

Builds on shared_preprocessing.create_embedding_matrix(). Rows for words
GloVe has stay frozen at their pretrained vectors; rows for words GloVe
doesn't have (plus <UNK>, <SOS>, <EOS>) are trained; <PAD> stays zero.

    import shared_preprocessing as sp
    from partial_freeze import partial_freeze_embedding

    glove = sp.load_glove()
    src_vocab = sp.load_vocab("src_vocab.json")
    matrix, _ = sp.create_embedding_matrix(src_vocab, glove)
    emb = partial_freeze_embedding(matrix, src_vocab, glove)   # use like nn.Embedding

The frozen rows are a buffer, not a parameter, so the optimizer never sees
them and weight decay can't move them. Pass the same object to a full
nn.Embedding.from_pretrained(...) instead if you want every row to train.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 0


class PartiallyFrozenEmbedding(nn.Module):
    """nn.Embedding where only rows marked trainable get gradients."""

    def __init__(self, weights, trainable_mask, padding_idx=PAD_IDX):
        super().__init__()
        weights = torch.as_tensor(weights, dtype=torch.float32)
        mask = torch.as_tensor(trainable_mask, dtype=torch.bool).clone()
        mask[padding_idx] = False
        self.padding_idx = padding_idx
        self.num_embeddings, self.embedding_dim = weights.shape
        self.register_buffer("frozen", weights.clone())
        self.register_buffer("train_ids", mask.nonzero(as_tuple=True)[0])
        self.trainable = nn.Parameter(weights[self.train_ids].clone())

    @property
    def weight(self):
        return self.frozen.index_put((self.train_ids,), self.trainable)

    def forward(self, ids):
        return F.embedding(ids, self.weight, padding_idx=self.padding_idx)

    def extra_repr(self):
        return (f"{self.num_embeddings}, {self.embedding_dim}, "
                f"trainable_rows={len(self.train_ids)}, padding_idx={self.padding_idx}")


def partial_freeze_embedding(matrix, vocab, glove):
    """Trainable = words without a GloVe vector (specials included, <PAD> excluded)."""
    mask = [False] * len(vocab)
    for word, idx in vocab.items():
        mask[idx] = word not in glove
    return PartiallyFrozenEmbedding(matrix, mask)


if __name__ == "__main__":
    # Self-test: python partial_freeze.py
    import numpy as np
    torch.manual_seed(0)
    vocab = {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3, "india": 4, "'s": 5, "aadhaar": 6}
    glove = {"india", "'s"}
    rng = np.random.default_rng(0)
    M = rng.normal(0, 0.1, (len(vocab), 8)).astype(np.float32); M[0] = 0
    emb = partial_freeze_embedding(M, vocab, glove)
    print(emb)
    opt = torch.optim.AdamW(emb.parameters(), lr=0.1, weight_decay=0.1)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6]])
    for _ in range(3):
        opt.zero_grad(); emb(ids).pow(2).sum().backward(); opt.step()
    changed = (emb.weight.detach() != torch.tensor(M)).any(dim=1).tolist()
    assert changed == [False, True, True, True, False, False, True], changed
    print("OK: <PAD> and GloVe rows fixed; <UNK>/<SOS>/<EOS>/aadhaar trained.")
