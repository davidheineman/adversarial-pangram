"""Load DPO runs' local training logs (RESULTS/RUN/train/metrics.jsonl) into docs/data/site-data.js.

    python .plotting/update_dpo.py --hero inkling-mini-plain-200 \
        --extra plain-200=inkling-mini-plain-200 filtered=inkling-mini-plain-200-filtered plain-2000=inkling-mini-plain-2000
--hero replaces Figure 4's run; --samples RUN loads that run's samples.json as the examples; --extra sets the runs in the appendix DPO figure (key=run, with an optional :label).
"""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "data" / "site-data.js"
RESULTS = Path("/nlp/scr/dhei/pangram/results")


def r(x, n=4):
    return None if x is None else round(float(x), n)


def curves(run):
    rows = [json.loads(line) for line in (RESULTS / run / "train" / "metrics.jsonl").read_text().splitlines() if line.strip()]
    after = {x["step"]: x["train/total_tokens"] for x in rows if "train/total_tokens" in x}
    before = {0: 0, **{s + 1: n for s, n in after.items()}}  # validation runs before the step's batch
    out = {
        "loss": [[after[x["step"]], r(x["train/dpo_loss"])] for x in rows if "train/dpo_loss" in x and x["step"] in after],
        "val": [[before[x["step"]], r(x["val/roberta_ai_score"])] for x in rows if "val/roberta_ai_score" in x and x["step"] in before],
        "val_prompts": next(x["val/roberta_scored"] for x in rows if "val/roberta_scored" in x),
    }
    final = RESULTS / run / "final_eval.json"
    if final.exists():  # the final checkpoint's validation, after the last step
        f = json.loads(final.read_text())
        out["val"].append([max(after.values()), r(f["val/roberta_ai_score"])])
    summary = json.loads((RESULTS / run / "estimate.json").read_text())
    out["pairs"], out["train_tokens"] = summary["pairs"], summary["train_tokens_per_pass"]
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--hero")
ap.add_argument("--extra", nargs="*", default=[])
ap.add_argument("--hero-label")
ap.add_argument("--more", nargs="*", help="extra Figure 4 runs: run:label")
ap.add_argument("--samples", help="run whose samples.json (from src/sample_dpo.py) replaces the DPO examples")
ap.add_argument("--samples-key", default="dpo_samples", help="dpo_samples (Figure 4 examples) or dpo_samples_new (appendix)")
args = ap.parse_args()
site = json.loads(OUT.read_text().split("=", 1)[1].rstrip().rstrip(";"))
if args.hero:
    site["dpo"]["hero"] = curves(args.hero)
    print("hero", args.hero, site["dpo"]["hero"]["val"][-1])
if args.hero_label:
    site["dpo"]["hero"]["label"] = args.hero_label
if args.more is not None:
    site["dpo"]["more"] = []
    for item in args.more:
        run, _, label = item.partition(":")
        site["dpo"]["more"].append({"run": run, "label": label or run, **curves(run)})
        print("more", run, site["dpo"]["more"][-1]["val"][-1])
runs = {}
for item in args.extra:
    key, run = item.split("=", 1)
    run, _, label = run.partition(":")
    runs[key] = {"run": run, "label": label or key, **curves(run)}
    print(key, run, runs[key]["val"][-1])
if args.extra:
    site["dpo_runs"] = runs
if args.samples:
    site[args.samples_key] = [{"q": d["q"], "s": r(d["s"]), "text": d["text"]} for d in json.loads((RESULTS / args.samples / "samples.json").read_text())]
    print("samples", args.samples, args.samples_key)
OUT.write_text("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")
