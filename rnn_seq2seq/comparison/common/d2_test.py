"""
D2 check. Every model is decoded by ONE decoder,
comparison/common/d2.py (beam search, repeat block, <UNK> replacement). This checks:
  1. all three code bases use it: arch/decode.py, rnn/rnn_model.py, gru/gru_model.py import the shared rule
     and to_words and call shared beam_search (the GRU file is read as text, so TensorFlow is not needed)
  2. the shared rule and to_words give the same results as BiLSTM_pointer/decode.py (the BiLSTM / LSTM study)
  3. the shared beam search gives the same headlines as BiLSTM_pointer/decode.py beam_decode on ptr_s42
     (best_bertscore.pt, first 5 val rows, beam 10, lp 0.6, blocking on and off)
Run from rnn_seq2seq/ with the torch env:   python comparison/common/d2_test.py
"""

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import torch

COMP = Path(__file__).resolve().parents[1]
ROOT = COMP.parent
sys.path.insert(0, str(COMP))
from common import d2  # noqa: E402

sys.path.insert(0, str(COMP / "arch"))
import decode as arch_decode  # noqa: E402
from model import sp  # noqa: E402
from pointer_data import source_ext  # noqa: E402

sys.path.insert(0, str(COMP / "rnn"))
import rnn_model  # noqa: E402

spec = importlib.util.spec_from_file_location("bilstm_pointer_decode", ROOT / "BiLSTM_pointer" / "decode.py")
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

SHARED = ("set_case_variants", "banned_next_tokens", "to_words")


def check_wiring():
    ok = True
    for name, mod in (("arch", arch_decode), ("rnn", rnn_model)):
        same = all(getattr(mod, f) is getattr(d2, f) for f in SHARED)
        ok &= same
        print(f"{name}: rule and to_words are common/d2.py's: {'PASS' if same else 'FAIL'}")
    src = {"arch": (COMP / "arch/decode.py").read_text(), "rnn": (COMP / "rnn/rnn_model.py").read_text(),
           "gru": (COMP / "gru/gru_model.py").read_text()}
    imp = "from common.d2 import CASE_VARIANTS, set_case_variants, banned_next_tokens, to_words"
    for name, text in src.items():
        good = imp in text and "shared_d2.beam_search(" in text
        ok &= good
        print(f"{name}: imports the shared rule and calls shared beam_search: {'PASS' if good else 'FAIL'}")
    return ok


def check_rule(tv):
    d2.set_case_variants(tv)
    orig.set_case_variants(tv)
    w = lambda *ws: [tv[x] for x in ws]   # noqa: E731
    histories = [[], w("India"), w("India", "India"), w("Modi", "says", "Modi"),
                 w("India", "to", "India", "to", "India"), w("Leopard"), w("the", "BJP", "the", "Congress", "the"),
                 w("₹", "50", "₹"), [5, 6, 5, 7, 5, 6]]
    ok = all(sorted(d2.banned_next_tokens(list(h), *f)) == sorted(orig.banned_next_tokens(list(h), *f))
             for f in [(True, True), (True, False), (False, True), (False, False)] for h in histories)
    print(f"blocking rule, 9 histories x 4 flag settings, same as BiLSTM_pointer: {'PASS' if ok else 'FAIL'}")
    lower = set(d2.banned_next_tokens(w("Leopard"), False, True))
    case_ok = {i for x, i in tv.items() if x.lower() == "leopard"} == lower
    print(f"block_adjacent bans every casing of 'Leopard' ({len(lower)} ids): {'PASS' if case_ok else 'FAIL'}")

    idx2word = {i: x for x, i in tv.items()}
    src_words = "Xyzzyville mayor Qwertina Plonk opened a bridge in Xyzzyville on Monday .".split() + ["<EOS>"]
    cases = [(w("mayor") + [1, 1] + w("opens", "bridge") + [3], [1, 2, 3, 4, 5, 6]),
             ([1] + w("opens") + [1, 3], [0, 4, len(src_words) - 1, 0]),
             ([1, 1, 3, 1], [0, 0, 1, 2]),
             (w("bridge", "opens"), [5, 4])]
    unk_ok = all(d2.to_words(i, p, src_words, idx2word, u) == orig.to_words(i, p, src_words, idx2word, u)
                 for i, p in cases for u in (True, False))
    print(f"<UNK> replacement, {len(cases)} cases x 2, same as BiLSTM_pointer: {'PASS' if unk_ok else 'FAIL'}")
    print("example:", " ".join(d2.to_words(cases[0][0], cases[0][1], src_words, idx2word, True)[0]))
    return ok and case_ok and unk_ok


def check_beam(n_rows=5):
    run = ROOT / "BiLSTM_pointer/runs/ptr_s42"
    if not (run / "best_bertscore.pt").exists():
        print(f"missing {run}/best_bertscore.pt: beam check FAIL")
        return False
    model, _, sv, tv, _ = arch_decode.load_run(str(run), "cpu", ckpt="best_bertscore.pt")
    d2.set_case_variants(tv)
    orig.set_case_variants(tv)
    ok = True
    for block in (True, False):
        diff = 0
        for text in pd.read_csv("data/val.csv").head(n_rows)["content_clean"]:
            ids = sp.encode_text(text, sv)
            src, L = torch.tensor([ids]), torch.tensor([len(ids)])
            s_ext, oovs = source_ext(text, tv)
            e = torch.tensor([s_ext])
            a = arch_decode.beam_decode(model, src, L, 10, 25, 0.6, block, block, e, len(oovs), record=True)
            b = orig.beam_decode(model, src, L, 10, 25, 0.6, block, block, e, len(oovs))
            diff += (a[0], a[1]) != (b[0], b[1])
        ok &= diff == 0
        print(f"shared beam search vs BiLSTM_pointer beam_decode, ptr_s42, block={block}: "
              f"{diff}/{n_rows} differ: {'PASS' if diff == 0 else 'FAIL'}")
    return ok


def main():
    os.chdir(ROOT)
    tv = sp.load_vocab("tgt_vocab.json")
    ok = check_wiring()
    ok &= check_rule(tv)
    ok &= check_beam()
    print("D2 TEST:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
