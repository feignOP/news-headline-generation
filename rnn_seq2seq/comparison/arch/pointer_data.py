"""
Extended vocabulary for the pointer-generator (See et al. 2017), per article.

V = target vocab size. Each article word (plus the final <EOS>, as in encode_text) maps to its target
id if the target vocab has it, otherwise to a temporary id V, V+1, ... (one per distinct new word in
that article, in order of first appearance). Headline words not in the target vocab get the extended
id of the same word in the article, else stay <UNK>.

PointerDataset returns the shared HeadlineDataset's (src, tgt) unchanged plus (src_ext, tgt_ext),
so batches and their order are identical to the non-pointer model's.
"""

import torch
from torch.nn.utils.rnn import pad_sequence

from model import sp

UNK_IDX, SOS_IDX, EOS_IDX = 1, 2, 3


def source_ext(text, tgt_vocab):
    """Article text -> (extended ids incl. final <EOS>, list of the article's new words)."""
    V, oovs, ids = len(tgt_vocab), [], []
    for w in text.split() + [sp.EOS_TOKEN]:
        if w in tgt_vocab:
            ids.append(tgt_vocab[w])
        else:
            if w not in oovs:
                oovs.append(w)
            ids.append(V + oovs.index(w))
    return ids, oovs


def target_ext(text, tgt_vocab, oovs):
    """Headline text -> <SOS> + extended ids + <EOS> (gold labels for the pointer loss)."""
    V = len(tgt_vocab)
    ids = [tgt_vocab[w] if w in tgt_vocab else V + oovs.index(w) if w in oovs else UNK_IDX
           for w in text.split()]
    return [SOS_IDX] + ids + [EOS_IDX]


class PointerDataset(sp.HeadlineDataset):
    def __getitem__(self, idx):
        src, tgt = super().__getitem__(idx)
        row = self.dataframe.iloc[idx]
        s_ext, oovs = source_ext(row["content_clean"], self.tgt_vocab)
        t_ext = target_ext(row["headline_clean"], self.tgt_vocab, oovs)
        return src, tgt, torch.tensor(s_ext), torch.tensor(t_ext), len(oovs)


def pointer_collate(batch):
    """-> src, src_lengths, tgt (as sp.collate_fn), src_ext (B, S), tgt_ext (B, T), n_ext (int)."""
    src, src_lengths, tgt = sp.collate_fn([(s, t) for s, t, _, _, _ in batch])
    src_ext = pad_sequence([b[2] for b in batch], batch_first=True, padding_value=0)
    tgt_ext = pad_sequence([b[3] for b in batch], batch_first=True, padding_value=0)
    return src, src_lengths, tgt, src_ext, tgt_ext, max(b[4] for b in batch)


def make_dataset(pointer, df, src_vocab, tgt_vocab):
    """(dataset, collate_fn) for the model type."""
    if pointer:
        return PointerDataset(df, src_vocab, tgt_vocab), pointer_collate
    return sp.HeadlineDataset(df, src_vocab, tgt_vocab), sp.collate_fn
