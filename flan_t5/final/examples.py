"""
Six test articles (test.sample(6, random_state=42)) with the reference headline and one headline from each
finalist (runs/final/<run>/preds_test_<dec>.csv). Writes results/test_examples.md and .csv.

  python final/examples.py
"""

import glob
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import RESULTS_DIR, RUNS_DIR, load_split  # noqa: E402

LABELS = {"lora_large": "LoRA large r16 all", "ft_base": "Full FT base", "lora_base": "LoRA base r16 all",
          "head_L1": "Head-only L1 w256 ReLU"}


def label(run):
    return next(v for k, v in LABELS.items() if run.startswith(k))


def main():
    test = load_split("test", allow_test=True)
    pick = test.sample(6, random_state=42).reset_index(drop=True)
    out = pick[["id", "content", "headline"]].copy()
    for f in sorted(glob.glob(str(RUNS_DIR / "final" / "*" / "preds_test_*.csv"))):
        run = Path(f).parent.name
        p = pd.read_csv(f, keep_default_na=False).set_index("id").prediction
        out[label(run)] = out.id.map(p)
    cols = [c for c in LABELS.values() if c in out.columns]
    out = out[["id", "content", "headline", *cols]]
    out.to_csv(RESULTS_DIR / "test_examples.csv", index=False)

    lines = ["# Six test examples", "",
             "Drawn with `test.sample(6, random_state=42)`; each finalist decoded with beam 4, seed 42.", ""]
    for i, r in out.iterrows():
        lines += [f"## {i + 1}. test id {r.id}", "", re.sub(r"\s+", " ", r.content), "",
                  "| | headline |", "|---|---|", f"| **Reference** | {r.headline} |"]
        lines += [f"| {c} | {r[c]} |" for c in cols]
        lines.append("")
    (RESULTS_DIR / "test_examples.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
