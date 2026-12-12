"""Run the local EditLens experiment on a small prose-oriented Alpaca subset."""

import argparse
import fcntl
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode

from editlens import MODEL as CLASSIFIER, REVISION, EditLens
from generation import FAST_LENGTH, MODEL, OpenRouter, RequestError, request
from search import read_log, search

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "alpaca-prompts.json"
INTERVAL = 3.2
DATASET = "tatsu-lab/alpaca"
ROWS = {
    3: "Air pollution", 4: "Difficult decision", 7: "Career decision",
    13: "Great Depression", 15: "Word embeddings", 27: "Charles II",
    30: "Plant respiration", 33: "Deforestation", 45: "Renewable energy",
    80: "Bubble sort",
}


def fetch_prompts():
    if PROMPTS.exists():
        return json.loads(PROMPTS.read_text(encoding="utf-8"))
    query = urlencode(dict(dataset=DATASET, config="default", split="train",
                           offset=0, length=max(ROWS) + 1))
    data = request(f"https://datasets-server.huggingface.co/rows?{query}", {})
    prompts = [
        {"dataset": DATASET, "split": "train", "row": row["row_idx"],
         "label": ROWS[row["row_idx"]], "instruction": row["row"]["instruction"],
         "input": row["row"]["input"]}
        for row in data["rows"] if row["row_idx"] in ROWS
    ]
    if {p["row"] for p in prompts} != ROWS.keys():
        raise RuntimeError("The Alpaca response omitted a selected row")
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    try:
        with PROMPTS.open("x", encoding="utf-8") as stream:
            json.dump(prompts, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError:
        pass  # Another batch cached the same source rows.
    return prompts


def run_batch(directory, prompts, scans, seed, key):
    def job(prompt):
        path = directory / f"row-{prompt['row']}.jsonl"
        config = dict(event="config", seed=seed, model=MODEL, classifier=CLASSIFIER,
                      revision=REVISION, prompt=prompt, max_scans=scans,
                      length=vars(FAST_LENGTH), search_version=1)
        entries = read_log(path)
        if entries and entries[0] != config:
            raise ValueError(f"{path}: existing experiment uses a different configuration")
        return path, config, sum(e["event"] == "scored" for e in entries)

    jobs = [job(prompt) for prompt in prompts]
    pending = [item for item in jobs if item[2] < scans]
    remaining = sum(scans - count for _, _, count in pending)
    if not remaining:
        print("All selected prompts already complete.")
        return
    quota = request("https://openrouter.ai/api/v1/key", {"Authorization": f"Bearer {key}"})
    free = quota["data"].get("free_model_daily_requests") or {}
    if (available := free.get("remaining")) is not None and available < remaining:
        raise RuntimeError(f"Need at least {remaining} requests; only {available} free calls remain today")
    started = time.monotonic()
    total = scans * len(prompts)
    completed = total - remaining
    initial_completed = completed
    final_report = started

    def show_progress(now):
        done = completed - initial_completed
        seconds_per_score = max(INTERVAL, (now - started) / done) if done else INTERVAL / .90
        minutes = math.ceil((total - completed) * seconds_per_score / 60)
        print(f"{completed}/{total} scored | ETA ~{minutes} min", flush=True)

    print(f"{len(pending)} concurrent prompts; 0 Pangram API credits.", flush=True)
    show_progress(started)
    model = EditLens()
    print(f"EditLens loaded on {model.device}.", flush=True)
    router = OpenRouter(key, interval=INTERVAL)
    model_lock = threading.Lock()
    abort = threading.Event()

    def solve(path, config, start):
        def generate(prefix):
            if abort.is_set():
                raise RuntimeError("Batch stopped")
            try:
                return router.generate(prefix, prompt=config["prompt"], length=FAST_LENGTH)
            except RequestError as exc:
                if exc.status in (None, 429, 500, 502, 503, 504):
                    print(f"{path.stem}: {exc}; skipping attempt", flush=True)
                    return ""
                raise

        def classify(text):
            nonlocal completed, final_report
            with model_lock:
                result = model(text)
                if "score" in result:
                    completed += 1
                    now = time.monotonic()
                    if now - final_report >= 60 or completed == total:
                        show_progress(now)
                        final_report = now
            return result

        try:
            scored = search(path, config, generate, classify, FAST_LENGTH,
                            max_attempts=scans - start + 35)
            return len(scored)
        except Exception:
            abort.set()
            raise

    with ThreadPoolExecutor(max_workers=len(pending)) as pool:
        futures = [pool.submit(solve, *item) for item in pending]
        try:
            lengths = [future.result() for future in as_completed(futures)]
        except BaseException:
            abort.set()
            for future in futures:
                future.cancel()
            raise
    if any(count < scans for count in lengths):
        raise RuntimeError("Some rows need more scored rewrites; rerun this command to resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--rewrites", type=int, default=50, help="scored rewrites per prompt")
    size.add_argument("--scans", type=int, help="alternative: scores per prompt including baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "alpaca-50")
    parser.add_argument("--row", type=int, choices=ROWS, action="append",
                        help="select specific row IDs; default: all ten")
    args = parser.parse_args()
    scans = args.scans if args.scans is not None else args.rewrites + 1
    if scans < 1:
        parser.error("require at least one score (the baseline)")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY")
    rows = set(args.row or ROWS)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".batch.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A batch is already running in {args.output}") from exc
            prompts = [p for p in fetch_prompts() if p["row"] in rows]
            run_batch(args.output, prompts, scans, args.seed, key)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
