"""
Block A parameter counts. Builds every A model with the E2 recipe and
prints trainable / frozen counts; checks A3 = 8,088,057 and A4 = 7,563,769 trainable, frozen 15,571,200,
and that the other runs differ from A3/A4 only in the encoder (+ the p_gen gate).
Run from rnn_seq2seq/:  python comparison/arch/param_check.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import REPO_ROOT, build_model, count_parameters, sp  # noqa: E402
from config import Config  # noqa: E402

E2 = REPO_ROOT / "BiLSTM/sweeps/E2/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42/config.json"
RUNS = {"A1": ("rnn", False), "A2": ("gru", False), "A3": ("lstm", False), "A4": ("bilstm", False),
        "A5": ("rnn", True), "A6": ("gru", True), "A7": ("lstm", True), "A8": ("bilstm", True)}
EXPECTED = {"A3": 8_088_057, "A4": 7_563_769}
FROZEN = 15_571_200


def recipe():
    c = json.loads(E2.read_text())
    return {k: v for k, v in c.items() if k not in ("run_name", "seed", "device", "encoder_type")}


def main():
    os.chdir(REPO_ROOT)
    sv, tv = sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json")
    base = recipe()
    rows, ok = {}, True
    for rid, (enc, ptr) in RUNS.items():
        model, _ = build_model(Config(**base, encoder_type=enc, pointer=ptr), sv, tv)
        parts, trainable, frozen = count_parameters(model)
        rows[rid] = (parts, trainable, frozen)
        print(f"{rid} {enc:<7} pointer={str(ptr):<5} trainable {trainable:>10,}  frozen {frozen:>11,}  "
              f"encoder {parts['encoder LSTM'][0]:>9,}  p_gen {parts.get('copy switch p_gen', (0, 0))[0]:>5,}")
        if frozen != FROZEN:
            ok = False
            print(f"  FAIL frozen {frozen:,} != {FROZEN:,}")
    for rid, want in EXPECTED.items():
        if rows[rid][1] != want:
            ok = False
            print(f"FAIL {rid} trainable {rows[rid][1]:,} != {want:,}")
    ref = rows["A3"][0]
    for rid, (parts, _, _) in rows.items():   # all components but the encoder and p_gen gate identical
        diff = [k for k in set(parts) | set(ref) if k not in ("encoder LSTM", "copy switch p_gen")
                and parts.get(k) != ref.get(k)]
        if diff:
            ok = False
            print(f"FAIL {rid} differs from A3 outside the encoder/p_gen: {diff}")
    (REPO_ROOT / "comparison/arch/param_counts.json").write_text(json.dumps(
        {rid: {"trainable": t, "frozen": f} for rid, (_, t, f) in rows.items()}, indent=2))
    print("PARAM CHECK:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
