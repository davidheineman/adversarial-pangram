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


def write_dataset(directory, pairs, target):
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
        "selection": PAIR_SELECTION,
        "target": target,
        "shortfall": max(0, target - tokens),
        "chosen_score": sum(row["chosen_score"] for row in pairs) / len(rows),
        "rejected_score": sum(row["rejected_score"] for row in pairs) / len(rows),
    }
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "summarize"))
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "summarize": summarize}[args.command](args.results)
