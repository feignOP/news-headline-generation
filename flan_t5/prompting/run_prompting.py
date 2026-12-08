"""
E0 prompting study: zero- and few-shot decoding with a frozen Flan-T5, no training.

  python prompting/run_prompting.py --model base                       # 8 settings, greedy, val subset
  python prompting/run_prompting.py --model base --settings k3_tfidf --split val --beams 4 \
      --results results/val_final.csv                                  # finalist on full val
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.data import (MAX_PROMPT_TOKENS, MAX_SRC_TOKENS, RUNS_DIR, RunLog, append_result,  # noqa: E402
                         eval_frame, load_split)
from shared.evaluate_t5 import score_frame  # noqa: E402
from shared.modeling import generate, get_device, load_model, load_tokenizer  # noqa: E402
from shared.prompts import SETTINGS, parse_setting, prompts_for_setting  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["small", "base", "large"])
    ap.add_argument("--settings", default="all", help="'all' or comma list, e.g. k0_headline,k3_tfidf")
    ap.add_argument("--split", default="val_subset", choices=["val_subset", "val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=None, help="first n examples only (smoke tests)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--results", default=None, help="CSV to append to (default results/val_screen.csv)")
    ap.add_argument("--no-bertscore", action="store_true")
    args = ap.parse_args()

    settings = SETTINGS if args.settings == "all" else args.settings.split(",")
    device = get_device(args.device)
    tok = load_tokenizer(args.model)
    model = load_model(args.model, device)
    train = load_split("train")
    targets = eval_frame(args.split, args.n, args.allow_test)
    dec = "greedy" if args.beams == 1 else f"beam{args.beams}"

    for setting in settings:
        s = parse_setting(setting)
        name = f"prompt_{args.model}_{setting}_s{args.seed}_{dec}_{args.split}"
        run_dir = Path(args.runs_dir) / name
        log = RunLog(run_dir)
        t0 = time.time()
        cfg = {**vars(args), "setting": setting, **s, "device": str(device)}
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

        prompts = prompts_for_setting(tok, setting, targets, train, args.seed)
        limit = MAX_PROMPT_TOKENS if s["k"] > 0 else MAX_SRC_TOKENS
        n_tok = [len(x) for x in tok(prompts).input_ids]
        log(f"{name}: {len(prompts)} prompts, max {max(n_tok)} tokens, over {limit}: "
            f"{sum(n > limit for n in n_tok)}")
        t_build = time.time() - t0
        preds = generate(model, tok, prompts, device, limit, args.batch_size, args.beams)
        t_gen = time.time() - t0 - t_build
        pred_df = pd.DataFrame({"id": targets.id, "prediction": preds})
        pred_df.to_csv(run_dir / f"preds_{args.split}.csv", index=False)

        res = score_frame(pred_df, targets, not args.no_bertscore, device)
        log(f"timing: prompts {t_build:.1f} s, decode {t_gen:.1f} s, "
            f"scoring {time.time() - t0 - t_build - t_gen:.1f} s")
        minutes = round((time.time() - t0) / 60, 2)
        log(json.dumps(res))
        (run_dir / "scores.json").write_text(json.dumps(res, indent=2))
        append_result({"run": name, "method": "prompting", "model": args.model, "setting": setting,
                       "seed": args.seed, "trainable_params": 0, "split": args.split,
                       "decoding": dec, "minutes": minutes, **res}, args.results)
        log(f"done in {minutes} min")


if __name__ == "__main__":
    main()
