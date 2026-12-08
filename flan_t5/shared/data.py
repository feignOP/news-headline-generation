"""Paths, fixed settings, data loading and the shared results file for the Flan-T5 study."""

import csv
import os
import re
from pathlib import Path

import pandas as pd
from filelock import FileLock

FLAN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = FLAN_ROOT.parent


def _data_dir():
    if os.environ.get("FLAN_DATA_DIR"):
        return Path(os.environ["FLAN_DATA_DIR"])
    if (FLAN_ROOT / "data" / "train.csv").exists():
        return FLAN_ROOT / "data"
    return REPO_ROOT / "data"


DATA_DIR = _data_dir()
RESULTS_DIR = FLAN_ROOT / "results"
RUNS_DIR = FLAN_ROOT / "runs"
VAL_SUBSET_IDS = RESULTS_DIR / "val_subset_ids.txt"

MODEL_NAMES = {
    "small": "google/flan-t5-small",
    "base": "google/flan-t5-base",
    "large": "google/flan-t5-large",
}

TRAIN_PROMPT = "Write a headline for this news article: {content}"
MAX_SRC_TOKENS = 512
MAX_TGT_TOKENS = 32
MAX_PROMPT_TOKENS = 1024
EXAMPLE_TRUNC_TOKENS = 150
VAL_SUBSET_SIZE = 1000
VAL_SUBSET_SEED = 42

RESULT_COLUMNS = [
    "run", "method", "model", "setting", "seed", "trainable_params", "split", "decoding", "n",
    "selected_epoch", "val_loss",
    "BERTScore_F1", "BLEU", "chrF",
    "BERTScore_F1_clean", "BLEU_clean", "chrF_clean",
    "minutes",
]


def load_split(split, allow_test=False):
    """train / val / test with the raw cased columns plus headline_clean for the second score."""
    if split == "test" and not allow_test:
        raise SystemExit("test split is locked: only the final test pass may read it (allow_test=True)")
    df = pd.read_csv(DATA_DIR / f"{split}.csv", keep_default_na=False)
    for col in ["content", "headline"]:
        df[col] = df[col].map(rupee_to_rs)
    return df[["id", "content", "headline", "headline_clean"]].reset_index(drop=True)


def rupee_to_rs(text):
    """'₹' is <unk> in the T5 vocabulary: '₹50 crore' -> 'Rs 50 crore'."""
    return re.sub(r"₹\s*", "Rs ", text)


def val_subset(n=None):
    """The fixed 1,000-example val subset. Ids are written once and checked on every later call."""
    val = load_split("val")
    sub = val.sample(VAL_SUBSET_SIZE, random_state=VAL_SUBSET_SEED)
    ids = [int(i) for i in sub.id]
    if VAL_SUBSET_IDS.exists():
        saved = [int(x) for x in VAL_SUBSET_IDS.read_text().split()]
        if saved != ids:
            raise SystemExit(f"{VAL_SUBSET_IDS} does not match val.sample({VAL_SUBSET_SIZE}, random_state=42)")
    else:
        VAL_SUBSET_IDS.parent.mkdir(parents=True, exist_ok=True)
        VAL_SUBSET_IDS.write_text("\n".join(map(str, ids)) + "\n")
    sub = sub.reset_index(drop=True)
    return sub.head(n).reset_index(drop=True) if n else sub


def eval_frame(name, n=None, allow_test=False):
    """'val_subset', 'val' or 'test' as a frame, optionally cut to the first n rows (smoke tests)."""
    if name == "val_subset":
        return val_subset(n)
    df = load_split(name, allow_test=allow_test)
    return df.head(n).reset_index(drop=True) if n else df


def append_result(row, path=None):
    """Append one row to a results CSV under a file lock (jobs can finish at the same time)."""
    path = Path(path) if path else RESULTS_DIR / "val_screen.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})


class RunLog:
    """Prints and appends to runs/<name>/log.txt."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "log.txt"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *parts):
        msg = " ".join(str(p) for p in parts)
        print(msg, flush=True)
        with open(self.path, "a") as f:
            f.write(msg + "\n")
