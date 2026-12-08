"""Phase E: write a full-grid sweep spec (every combination of the given axes) for BiLSTM/sweep.py.

Usage:
  python scripts/make_grid_spec.py axes.json BiLSTM/sweeps/specs/E_grid.json [--jobs 4]

axes.json:
  {"phase": "E_grid", "seeds": [42],
   "base": {"emb_scale": 13.0, "sos_eos_to_median": true},
   "axes": {"lr": [1e-3, 2e-3, 3e-3], "dropout": [0.2, 0.3, 0.5]},
   "tied": {"dec_hidden": {"128": {"enc_out_dim": 256}, "512": {"enc_out_dim": 1024}}}}

"tied" (optional) adds settings that must change together with an axis value
(hidden size 512 needs enc_out_dim 1024). Every combination is checked against Config.
With --jobs N, prints one --only list per GPU job, split evenly.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BiLSTM"))
from config import Config  # noqa: E402

SHORT = {"lr": "lr", "dropout": "do", "dec_hidden": "h", "label_smoothing": "ls", "batch_size": "bs",
         "clip_norm": "clip", "enc_layers": "enc", "dec_layers": "dec", "weight_decay": "wd",
         "tf_ratio": "tf", "optimizer": "", "embedding_mode": "emb", "residual": "res",
         "output_layer": "out", "attention": "att", "bridge_act": "br"}


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("axes")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    spec = json.loads(Path(a.axes).read_text())
    axes, tied, base = spec["axes"], spec.get("tied", {}), spec.get("base", {})
    configs = []
    for values in itertools.product(*axes.values()):
        s = dict(zip(axes, values))
        for k, v in list(s.items()):
            s.update(tied.get(k, {}).get(fmt(v), {}))
        Config(**{**base, **s})                      # fails loudly on an invalid combination
        name = "E_" + "_".join(f"{SHORT.get(k, k)}{fmt(v)}" for k, v in zip(axes, values))
        configs.append({"name": name, "set": s})
    assert len({c["name"] for c in configs}) == len(configs), "duplicate run names"
    out = {"phase": spec["phase"], "seeds": spec["seeds"], "base": base, "configs": configs}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    n = len(configs) * len(spec["seeds"])
    print(f"{len(configs)} configs x {len(spec['seeds'])} seed(s) = {n} runs -> {a.out}")
    names = [c["name"] for c in configs]
    for j in range(a.jobs):
        part = names[j::a.jobs]
        if part:
            print(f"job {j + 1} ({len(part)} configs): --only {' '.join(part)}")


if __name__ == "__main__":
    main()
