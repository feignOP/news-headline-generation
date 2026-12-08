"""Flan-T5 token lengths on train + val, and the share cut at 512 / 32 / 1,024."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import (MAX_PROMPT_TOKENS, MAX_SRC_TOKENS, MAX_TGT_TOKENS, RESULTS_DIR,  # noqa: E402
                         load_split, val_subset)
from shared.modeling import load_tokenizer  # noqa: E402
from shared.prompts import ExampleSelector, build_prompt, train_prompt  # noqa: E402


def lengths(tok, texts, special=True):
    return np.array([len(x) for x in tok(list(texts), add_special_tokens=special).input_ids])


def main():
    tok = load_tokenizer("base")
    train, val = load_split("train"), load_split("val")
    both = pd.concat([train, val], ignore_index=True)
    unk = tok.unk_token_id

    rows = []

    def add(name, arr, limit):
        rows.append({"what": name, "n": len(arr), "p50": int(np.percentile(arr, 50)),
                     "p95": int(np.percentile(arr, 95)), "p99": int(np.percentile(arr, 99)),
                     "max": int(arr.max()), "limit": limit or "",
                     "share_over_limit_%": round(100 * float((arr > limit).mean()), 3) if limit else ""})

    add("article (raw text, no </s>)", lengths(tok, both.content, False), None)
    add("train prompt + </s>", lengths(tok, [train_prompt(c) for c in both.content]), MAX_SRC_TOKENS)
    add("headline + </s>", lengths(tok, both.headline), MAX_TGT_TOKENS)

    sub = val_subset()
    for choice in ["random", "tfidf"]:
        exs = ExampleSelector(train, choice, 42).select(sub, 5)
        full = [build_prompt(tok, "headline", a, e) for a, e in zip(sub.content, exs)]
        add(f"5-shot prompt + </s> ({choice}, val subset)", lengths(tok, full), MAX_PROMPT_TOKENS)

    table = pd.DataFrame(rows)
    out = RESULTS_DIR / "token_lengths.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))

    art_ids = tok(list(both.content), add_special_tokens=False).input_ids
    hl_ids = tok(list(both.headline), add_special_tokens=False).input_ids
    print(f"\n<unk> tokens: articles with >=1: {100 * np.mean([unk in x for x in art_ids]):.2f}%, "
          f"headlines with >=1: {100 * np.mean([unk in x for x in hl_ids]):.2f}%, "
          f"share of headline tokens: {100 * sum(x.count(unk) for x in hl_ids) / sum(map(len, hl_ids)):.3f}%")
    chars = pd.Series([c for t in both.headline for c in t if tok.convert_tokens_to_ids(tok.tokenize(c))[-1:] == [unk]])
    print("headline characters that map to <unk>:", dict(chars.value_counts().head(10)))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
