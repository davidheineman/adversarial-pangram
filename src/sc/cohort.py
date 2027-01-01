import argparse
import json
from pathlib import Path

from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

from alpaca_experiment import select_prompts
from dpo import (
    PAIR_SELECTION,
    RENDERER,
    PairBuilder,
    eval_instructions,
    load_pairs,
    normalize,
    write_atomic,
)
from generation import Tinker

NEW_PROMPTS = 1408
SHARDS = 4
TARGET_TOKENS = 1_000_000


def prepare(results):
    holdout = results / "tinker-alpaca-128-dpo" / "eval_prompts.json"
    stock = set(map(normalize, json.loads(holdout.read_text())))
    for path in (results / "tinker-alpaca-128" / "outputs").glob("row-*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            stock.add(normalize(json.loads(next(stream))["prompt"]["instruction"]))
    rows = []
    for row in select_prompts(NEW_PROMPTS + len(stock) + 256):
        key = normalize(row["instruction"])
        if key in stock:
            continue
        stock.add(key)
        rows.append(row)
        if len(rows) == NEW_PROMPTS:
            break
    if len(rows) != NEW_PROMPTS:
        raise RuntimeError(f"Only {len(rows)} eligible prompts remained")
    cohort = results / "tinker-alpaca-1m"
    cohort.mkdir(parents=True, exist_ok=True)
    for shard in range(SHARDS):
        path = cohort / f"prompts-{shard}.json"
        data = json.dumps(rows[shard::SHARDS], ensure_ascii=False, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != data:
            raise RuntimeError(f"Existing cohort differs: {path}")
        write_atomic(path, data)
    print(f"Prepared {len(rows)} new prompts across {SHARDS} shards", flush=True)


def write_dataset(directory, pairs, target, selection=PAIR_SELECTION, prompt_style=None):
    rows = {row["row"]: row for row in pairs}
    if len(rows) != len(pairs):
        raise RuntimeError("Training shards overlap")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pairs.jsonl"
    write_atomic(
        path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows.values()),
    )
    builder = PairBuilder(
        pairs_path=str(path),
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=Tinker.model,
            renderer_name=RENDERER,
            batch_size=8,
            max_length=None,
        ),
    )
    dataset, _ = builder()
    tokens = sum(datum.model_input.length for pair in dataset.pairs for datum in pair)
    summary = {
        "pairs": len(rows),
        "tokens": tokens,
        "selection": selection,
        "target": target,
        "shortfall": max(0, target - tokens),
        "chosen_score": sum(row["chosen_score"] for row in pairs) / len(rows),
        "rejected_score": sum(row["rejected_score"] for row in pairs) / len(rows),
    }
    if prompt_style:
        summary["prompt_style"] = prompt_style
    write_atomic(directory / "summary.json", json.dumps(summary, indent=2) + "\n")
    print(directory.name, summary, flush=True)
    if summary["shortfall"]:
        raise SystemExit(f"{directory.name} is below the {target:,}-token target")


def summarize(results):
    cohort = results / "tinker-alpaca-1m"
    pilot, _, skipped = load_pairs(results / "tinker-alpaca-128")
    print(f"pilot: {len(pilot)} pairs, skipped {dict(skipped)}", flush=True)
    write_dataset(cohort / "best" / "pilot", pilot, 0)
    combined = list(pilot)
    for shard in range(SHARDS):
        pairs, _, skipped = load_pairs(cohort / f"shard-{shard}")
        combined.extend(pairs)
        print(f"shard-{shard}: {len(pairs)} pairs, skipped {dict(skipped)}", flush=True)
    write_dataset(cohort / "best" / "v1", combined, TARGET_TOKENS)
    pilot_run = results / "tinker-alpaca-128-dpo-3ep"
    prior_panel = results / "inkling-mini-hero-v1-val128" / "eval_prompts.json"
    if not prior_panel.exists():
        prior_panel = pilot_run / "eval_prompts.json"
    pinned = json.loads(prior_panel.read_text(encoding="utf-8"))
    panel = eval_instructions(pilot_run / "alpaca_eval.json", combined, 128, 42, pinned)
    write_atomic(
        cohort / "best" / "eval_prompts.json",
        json.dumps(panel, indent=2, ensure_ascii=False) + "\n",
    )


# The same 1,536 prompts (the 128-prompt pilot plus the four 1M shards), generated with the plain prompt.
PLAIN = "tinker-alpaca-1m-plain"


def prepare_plain(results):
    cohort = results / PLAIN
    cohort.mkdir(parents=True, exist_ok=True)
    pilot = select_prompts(128)
    rest = [row for i in range(SHARDS) for row in json.loads((results / "tinker-alpaca-1m" / f"prompts-{i}.json").read_text())]
    rest.sort(key=lambda row: row["row"])
    # shards of 128 prompts, so each GPU job scores a manageable 256K rewrites at 2,000 rounds
    shards = [pilot] + [rest[i:i + 128] for i in range(0, len(rest), 128)]
    rows = [row["row"] for shard in shards for row in shard]
    if len(set(rows)) != len(rows):
        raise RuntimeError("Prompt shards overlap")
    for i, shard in enumerate(shards):
        write_atomic(cohort / f"prompts-{i}.json", json.dumps(shard, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(rows)} prompts across {len(shards)} shards in {cohort}", flush=True)


def summarize_plain(results, rounds, max_score, name, cohort_name=PLAIN):
    cohort = results / cohort_name
    combined = []
    for shard in sorted(cohort.glob("shard-*")):
        pairs, style, skipped = load_pairs(shard, rounds)
        if style.get("prompt_style") != "plain":
            raise RuntimeError(f"{shard} was not generated with the plain prompt")
        combined.extend(pairs)
        print(f"{shard.name}: {len(pairs)} pairs, skipped {dict(skipped)}", flush=True)
    if max_score is not None:
        combined = [row for row in combined if row["chosen_score"] < max_score]
    write_dataset(cohort / "best" / name, combined, 0, selection=f"best_through_{rounds}", prompt_style="plain")
    # the held-out panel of the published DPO run, so validation scores are comparable
    write_atomic(cohort / "best" / "eval_prompts.json",
                 (results / "tinker-alpaca-1m" / "best" / "eval_prompts.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "summarize", "prepare-plain", "summarize-plain"))
    parser.add_argument("results", type=Path)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--max-score", type=float, help="keep pairs whose chosen answer scores below this")
    parser.add_argument("--name", default="plain-200")
    parser.add_argument("--cohort", default=PLAIN, help="cohort directory under results (e.g. tinker-alpaca-1m-token)")
    args = parser.parse_args()
    if args.command == "summarize-plain":
        summarize_plain(args.results, args.rounds, args.max_score, args.name, args.cohort)
    else:
        {"prepare": prepare, "summarize": summarize, "prepare-plain": prepare_plain}[args.command](args.results)
