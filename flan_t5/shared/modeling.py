"""Device / precision choice, model loading and batched generation shared by every script."""

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from shared.data import MAX_TGT_TOKENS, MODEL_NAMES


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device):
    """bf16 on GPUs with compute capability >= 8.0, otherwise None (fp32). Never fp16."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return None


def autocast(device):
    dt = amp_dtype(device)
    if dt is None:
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type=device.type, dtype=dt)


def load_tokenizer(size):
    return AutoTokenizer.from_pretrained(MODEL_NAMES.get(size, size))


def load_model(size, device):
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAMES.get(size, size))
    return model.to(device)


@torch.no_grad()
def generate(model, tok, prompts, device, max_src_tokens, batch_size=32, num_beams=1):
    """Greedy (num_beams=1) or beam search with no_repeat_ngram_size=3. Returns decoded strings."""
    model.eval()
    out = []
    extra = {"num_beams": num_beams, "no_repeat_ngram_size": 3} if num_beams > 1 else {"num_beams": 1}
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], max_length=max_src_tokens, truncation=True,
                  padding=True, return_tensors="pt").to(device)
        with autocast(device):
            ids = model.generate(**enc, max_new_tokens=MAX_TGT_TOKENS, do_sample=False, **extra)
        out.extend(tok.batch_decode(ids, skip_special_tokens=True))
    return [s.strip() for s in out]
