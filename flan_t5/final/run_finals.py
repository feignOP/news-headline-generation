"""
Decoding choice and the single test pass for the finalists (every finished run under --runs-dir,
default runs/final).

  val  : decode each run on val with greedy and beam 4 (no_repeat_ngram_size=3)
         -> runs/final/<run>/preds_val_<dec>.csv, rows in results/val_final_decode.csv
  test : per finalist (run name without _s<seed>), pick the decoding with the higher mean val BERTScore
         over its seeds, decode test once per seed with it
         -> runs/final/<run>/preds_test_<dec>.csv, results/test_runs.csv (one row per seed),
            results/test.csv (mean and sd over seeds), results/decoding_choice.csv

  python final/run_finals.py val
  python final/run_finals.py test
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from head.heads import ResidualMLP, install_head  # noqa: E402
from shared.data import MAX_SRC_TOKENS, RESULTS_DIR, RUNS_DIR, append_result, eval_frame  # noqa: E402
from shared.evaluate_t5 import score_frame  # noqa: E402
from shared.modeling import generate, get_device, load_model, load_tokenizer  # noqa: E402
from shared.prompts import train_prompt  # noqa: E402

DECODINGS = {"greedy": 1, "beam4": 4}
METRICS = ["BERTScore_F1", "BLEU", "chrF", "BERTScore_F1_clean", "BLEU_clean", "chrF_clean"]


def finalist(run):
    return re.sub(r"_s\d+$", "", run)


def finished_runs(runs_dir):
    return sorted(p for p in Path(runs_dir).iterdir() if (p / "result.json").exists())


def describe(run_dir):
    cfg = json.loads((run_dir / "config.json").read_text())
    if (run_dir / "head.pt").exists():
        return cfg, "head", "base"
    return cfg, ("lora" if cfg["method"] == "lora" else "full_ft"), cfg["model"]


def load_run(run_dir, device):
    cfg, method, size = describe(run_dir)
    tok = load_tokenizer(size)
    if method == "head":
        model = load_model("base", device)
        state = torch.load(run_dir / "head.pt", map_location=device)
        if cfg["lm_head"] in ("only", "train"):
            model.lm_head.load_state_dict({k[len("lm_head."):]: v for k, v in state.items()
                                           if k.startswith("lm_head.")})
        if cfg["lm_head"] != "only":
            mlp = ResidualMLP(model.config.d_model, cfg["width"], cfg["layers"], cfg["act"])
            mlp.load_state_dict({k[len("mlp."):]: v for k, v in state.items() if k.startswith("mlp.")})
            install_head(model, mlp.to(device))
    elif method == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(load_model(size, device), run_dir / "best").merge_and_unload()
    else:
        from transformers import AutoModelForSeq2SeqLM
        model = AutoModelForSeq2SeqLM.from_pretrained(run_dir / "best").to(device)
    return model.eval(), tok, cfg, method, size


def decode_and_score(model, tok, refs, dec, device, args):
    preds = generate(model, tok, [train_prompt(c) for c in refs.content], device, MAX_SRC_TOKENS,
                     args.batch_size, DECODINGS[dec])
    pred_df = pd.DataFrame({"id": refs.id, "prediction": preds})
    return pred_df, score_frame(pred_df, refs, not args.no_bertscore, device)


def row(run_dir, cfg, method, size, split, dec, n, res):
    return {"run": run_dir.name, "method": method, "model": size, "setting": finalist(run_dir.name),
            "seed": cfg["seed"], "trainable_params": cfg["trainable_params"], "split": split,
            "decoding": dec, "n": n, **res}


def done(path, run, dec):
    if not Path(path).exists():
        return False
    df = pd.read_csv(path)
    return bool(((df.run == run) & (df.decoding == dec)).any())


def cmd_val(args, device):
    out = Path(args.val_results)
    refs = eval_frame("val", args.n)
    runs = finished_runs(args.runs_dir)
    print(f"{len(runs)} finished runs in {args.runs_dir}", flush=True)
    for run_dir in runs:
        todo = [d for d in DECODINGS if not done(out, run_dir.name, d)]
        if not todo:
            continue
        model, tok, cfg, method, size = load_run(run_dir, device)
        for dec in todo:
            pred_df, res = decode_and_score(model, tok, refs, dec, device, args)
            pred_df.to_csv(run_dir / f"preds_val_{dec}.csv", index=False)
            append_result(row(run_dir, cfg, method, size, "val", dec, len(refs), res), out)
            print(run_dir.name, dec, json.dumps(res), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cmd_test(args, device):
    val = pd.read_csv(args.val_results).drop_duplicates(["run", "decoding"], keep="last")
    val["finalist"] = val.run.map(finalist)
    runs = {p.name: p for p in finished_runs(args.runs_dir)}
    choices = []
    for fin, grp in val.groupby("finalist"):
        seeds = sorted(grp.seed.unique())
        if len(seeds) != args.expect_seeds or len(grp) != args.expect_seeds * len(DECODINGS):
            raise SystemExit(f"{fin}: expected {args.expect_seeds} seeds x {len(DECODINGS)} decodings, "
                             f"found {len(grp)} rows (seeds {seeds})")
        means = grp.groupby("decoding").BERTScore_F1.mean()
        choices.append({"finalist": fin, **{f"val_{d}": round(means[d], 4) for d in DECODINGS},
                        "chosen": means.idxmax()})
    choice = pd.DataFrame(choices)
    choice.to_csv(Path(args.summary).parent / "decoding_choice.csv", index=False)
    print(choice.to_string(index=False), flush=True)

    refs = eval_frame(args.split, args.n, allow_test=True)
    runs_out = Path(args.test_results)
    for _, c in choice.iterrows():
        for run in sorted(val[val.finalist == c.finalist].run.unique()):
            if done(runs_out, run, c.chosen):
                continue
            model, tok, cfg, method, size = load_run(runs[run], device)
            pred_df, res = decode_and_score(model, tok, refs, c.chosen, device, args)
            pred_df.to_csv(runs[run] / f"preds_{args.split}_{c.chosen}.csv", index=False)
            append_result(row(runs[run], cfg, method, size, args.split, c.chosen, len(refs), res), runs_out)
            print(run, c.chosen, json.dumps(res), flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    per = pd.read_csv(runs_out).drop_duplicates(["run", "decoding"], keep="last")
    per = per[per.split == args.split]
    per["finalist"] = per.run.map(finalist)
    summ = []
    for fin, g in per.groupby("finalist"):
        r = {"finalist": fin, "method": g.method.iloc[0], "model": g.model.iloc[0],
             "trainable_params": int(g.trainable_params.iloc[0]), "decoding": g.decoding.iloc[0],
             "seeds": " ".join(str(s) for s in sorted(g.seed)), "n": int(g.n.iloc[0])}
        for m in METRICS:
            r[f"{m}_mean"] = round(g[m].mean(), 4)
            if len(g) > 1:
                r[f"{m}_sd"] = round(g[m].std(ddof=1), 4)
        summ.append(r)
    summ = pd.DataFrame(summ).sort_values("BERTScore_F1_mean", ascending=False)
    summary_path = Path(args.summary)
    summ.to_csv(summary_path, index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))
    print("saved", summary_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "test"])
    ap.add_argument("--runs-dir", default=str(RUNS_DIR / "final"))
    ap.add_argument("--val-results", default=str(RESULTS_DIR / "val_final_decode.csv"))
    ap.add_argument("--test-results", default=str(RESULTS_DIR / "test_runs.csv"))
    ap.add_argument("--summary", default=str(RESULTS_DIR / "test.csv"))
    ap.add_argument("--split", default="test", help="test mode only; 'val' for laptop smoke tests")
    ap.add_argument("--expect-seeds", type=int, default=1)
    ap.add_argument("--n", type=int, default=None, help="first n rows (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    (cmd_val if args.mode == "val" else cmd_test)(args, device)


if __name__ == "__main__":
    main()
