"""
Write a headline for any news text with the best Flan-T5 model: Flan-T5-large with a LoRA
adapter (r 16 on every linear layer), downloaded from the Hugging Face Hub on first use.

Run from flan_t5/:

    python generate.py "A theatre in Bengaluru on Friday played the second half of ..."
    python generate.py --file article.txt
    python generate.py --adapter path/to/local/best "..."      # a locally trained adapter

Prompt, input length, rupee handling and decoding (beam 4, no repeated trigrams) are the ones
used for the test scores.
"""

import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared.data import MAX_SRC_TOKENS, TRAIN_PROMPT, rupee_to_rs   # noqa: E402
from shared.modeling import generate, get_device, load_model, load_tokenizer   # noqa: E402

ADAPTER = "feignOP/flan-t5-large-news-headlines-lora"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="the article text")
    ap.add_argument("--file", help="read the article from a text file instead")
    ap.add_argument("--adapter", default=ADAPTER, help="Hub id or local folder of the LoRA adapter")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
    if not text:
        ap.error("give the article text or --file")

    device = get_device(args.device)
    tok = load_tokenizer("large")
    model = PeftModel.from_pretrained(load_model("large", device), args.adapter).merge_and_unload().to(device)
    prompt = TRAIN_PROMPT.format(content=rupee_to_rs(text.strip()))
    with torch.no_grad():
        print(generate(model, tok, [prompt], device, MAX_SRC_TOKENS, batch_size=1, num_beams=4)[0])


if __name__ == "__main__":
    main()
