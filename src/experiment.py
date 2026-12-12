"""Budgeted, QUEST-inspired suffix regeneration on a penguin paragraph."""

import argparse
import os
import sys
from pathlib import Path

import hosted as pangram
from editlens import MODEL as EDITLENS_MODEL, REVISION as EDITLENS_REVISION, EditLens
from generation import MODEL, PENGUINS, PILOT_LENGTH, OpenRouter
from search import search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans", type=int, default=5, help="maximum scores, including baseline")
    parser.add_argument("--classifier", choices=("editlens", "pangram"), default="editlens")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto",
                        help="device for local EditLens inference")
    parser.add_argument("--seed", type=int, default=42, help="local seed for selecting cut points")
    parser.add_argument("--output", type=Path, default=Path("results/penguins.jsonl"), help="new JSONL log")
    parser.add_argument("--run", action="store_true", help="send live API requests; default only estimates")
    args = parser.parse_args()
    if args.scans < 1:
        parser.error("--scans must be at least 1")
    hosted = args.classifier == "pangram"
    if hosted:
        cents = args.scans * ((PILOT_LENGTH.maximum + 99) // 100) * 5
        print(f"Up to {args.scans} Pangram scans (including baseline): "
              f"estimated ${cents // 100}.{cents % 100:02d} in API credits. "
              "OpenRouter: $0 in model charges.", flush=True)
    else:
        print(f"Up to {args.scans} local EditLens scores (including baseline): "
              "0 Pangram API credits. OpenRouter: $0 in model charges.", flush=True)
    if not args.run:
        return 0
    router_key = os.environ.get("OPENROUTER_API_KEY")
    pangram_key = os.environ.get("PANGRAM_API_KEY") if hosted else None
    if not router_key or (hosted and not pangram_key):
        parser.error("set OPENROUTER_API_KEY" + (" and PANGRAM_API_KEY" if hosted else ""))
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        generate = OpenRouter(router_key).generate
        if hosted:
            with args.output.open("x", encoding="utf-8") as log:
                best = pangram.run(log, generate, pangram_key, args.scans, args.seed)
        else:
            # The single-run CLI uses a fresh log; the batch CLI supports resume.
            args.output.touch(exist_ok=False)
            local = EditLens(args.device)
            print(f"EditLens loaded on {local.device}.", flush=True)
            config = dict(event="config", classifier=EDITLENS_MODEL, revision=EDITLENS_REVISION,
                          model=MODEL, prompt=PENGUINS, seed=args.seed, max_scans=args.scans)
            entries = search(args.output, config, generate, local, PILOT_LENGTH,
                             max_attempts=args.scans + 2)
            if not entries:
                raise RuntimeError("No valid candidate was scored")
            for entry in entries:
                print(f"Scan {entry['scan']}/{args.scans}: EditLens {entry['result']['score']:.4f}")
            best = min(entries, key=lambda entry: entry["result"]["score"])["text"]
        print(f"\nBest paragraph:\n{best}")
    except (OSError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        print(f"Stopped: {exc}; no automatic retries. Check {args.output} for run records.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
