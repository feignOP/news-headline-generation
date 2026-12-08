"""
Trainable-parameter counts for every method, from configs only (no weights downloaded).
Run as a script to check every count against the expected values below (PASS/FAIL per row).
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import MODEL_NAMES  # noqa: E402

LORA_TARGETS = {"qv": ["q", "v"], "all": ["q", "k", "v", "o", "wi_0", "wi_1", "wo"]}

EXPECTED_LORA = {
    ("base", 8, "qv"): 884_736, ("base", 16, "qv"): 1_769_472, ("base", 16, "all"): 6_782_976,
    ("large", 8, "qv"): 2_359_296, ("large", 16, "qv"): 4_718_592, ("large", 16, "all"): 18_284_544,
}
EXPECTED_HEAD = {(1, 256): 394_240, (3, 2048): 11_541_248}
EXPECTED_LM_HEAD_BASE = 24_674_304


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total(model):
    return sum(p.numel() for p in model.parameters())


def lora_config(r, targets):
    from peft import LoraConfig, TaskType
    return LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=r, lora_alpha=2 * r, lora_dropout=0.05,
                      target_modules=LORA_TARGETS[targets])


def meta_model(size):
    from transformers import AutoConfig, AutoModelForSeq2SeqLM
    cfg = AutoConfig.from_pretrained(MODEL_NAMES[size])
    with torch.device("meta"):
        return AutoModelForSeq2SeqLM.from_config(cfg), cfg


def lora_count(size, r, targets):
    from peft import get_peft_model
    model, _ = meta_model(size)
    with torch.device("meta"):
        pm = get_peft_model(model, lora_config(r, targets))
    return trainable(pm)


def head_count(layers, width, d_model=768):
    from head.heads import ResidualMLP
    return trainable(ResidualMLP(d_model, width, layers))


def main():
    ok = True
    rows = []
    for size in ["small", "base", "large"]:
        m, cfg = meta_model(size)
        rows.append((f"{size}: total params", total(m), None))
        rows.append((f"{size}: tie_word_embeddings", cfg.tie_word_embeddings, False))
        rows.append((f"{size}: d_model / layers enc+dec",
                     f"{cfg.d_model} / {cfg.num_layers}+{cfg.num_decoder_layers}", None))
    for (size, r, tg), exp in EXPECTED_LORA.items():
        rows.append((f"LoRA {size} r{r} {tg}", lora_count(size, r, tg), exp))
    for (L, w), exp in EXPECTED_HEAD.items():
        rows.append((f"head L{L} w{w}", head_count(L, w), exp))
    base, _ = meta_model("base")
    rows.append(("base lm_head (H0)", base.lm_head.weight.numel(), EXPECTED_LM_HEAD_BASE))

    print(f"{'check':34s} {'got':>14s} {'expected':>14s}  ok")
    for name, got, exp in rows:
        good = exp is None or got == exp
        ok &= good
        g = f"{got:,}" if isinstance(got, int) and not isinstance(got, bool) else str(got)
        e = "" if exp is None else (f"{exp:,}" if not isinstance(exp, bool) else str(exp))
        print(f"{name:34s} {g:>14s} {e:>14s}  {'PASS' if good else 'FAIL'}" if exp is not None
              else f"{name:34s} {g:>14s} {'':>14s}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
