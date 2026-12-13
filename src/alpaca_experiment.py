"""Run the local EditLens experiment on a small prose-oriented Alpaca subset."""

import argparse
import fcntl
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

from editlens import MODEL as CLASSIFIER, REVISION, EditLens
from generation import FAST_LENGTH, OpenRouter, RequestError, Tinker, TinkerPrefill, request
from search import METHODS, read_log, search, validate_resume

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
BACKENDS = {"openrouter": OpenRouter, "tinker": Tinker, "tinker-prefill": TinkerPrefill}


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


def select_prompts(count):
    if count <= len(ROWS):
        return fetch_prompts()[:count]
    cache = PROMPTS.with_name(f"alpaca-prose-{count}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    prompts = fetch_prompts()
    prose = re.compile(r"^(write|describe|explain|discuss|summarize|tell|outline|compare|what|why|how)\b", re.I)
    for offset in range(0, 10_000, 100):
        query = urlencode(dict(dataset=DATASET, config="default", split="train", offset=offset, length=100))
        page = request(f"https://datasets-server.huggingface.co/rows?{query}", {}, timeout=60)
        for item in page["rows"]:
            row, index = item["row"], item["row_idx"]
            instruction, context = row["instruction"], row.get("input") or ""
            if index in ROWS or not prose.match(instruction) or len(context) > 1600:
                continue
            prompts.append(dict(dataset=DATASET, split="train", row=index, label=f"Alpaca row {index}",
                                instruction=instruction, input=context))
            if len(prompts) == count:
                cache.write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return prompts
    raise RuntimeError(f"Only found {len(prompts)} eligible Alpaca prompts")


def load_reference(directory):
    reference = {}
    for path in sorted((directory / "outputs").glob("row-*.jsonl")):
        entries = read_log(path)
        config = entries[0]
        baseline = next(entry for entry in entries if entry["event"] == "scored")
        if config.get("method", "quest") != "quest" or baseline["scan"] != 1:
            raise ValueError(f"{path}: expected an original QUEST baseline")
        reference[config["prompt"]["row"]] = (config, baseline)
    if not reference:
        raise ValueError(f"No reference rows found in {directory / 'outputs'}")
    return reference


def run_batch(directory, prompts, scans, seed, key, backend, extra_attempts, system_prompt="",
              completion_tokens=None, *, method="quest", reference=None, reference_path=None,
              workers=None):
    def job(prompt):
        path = directory / f"row-{prompt['row']}.jsonl"
        config = dict(event="config", seed=seed, model=backend.model, classifier=CLASSIFIER,
                      revision=REVISION, prompt=prompt, max_scans=scans,
                      length=vars(FAST_LENGTH), search_version=1)
        if backend is TinkerPrefill:
            config["generation_mode"] = "assistant-text-prefill"
        if system_prompt:
            config["system_prompt"] = system_prompt
        if completion_tokens is not None:
            config["completion_tokens"] = completion_tokens
            config["generation_mode"] = "native-continuation-capped"
        baseline = None
        if reference:
            original, baseline = reference[prompt["row"]]
            if {**config, "max_scans": original["max_scans"]} != original:
                raise ValueError(f"{path}: generation or scoring config differs from the reference")
            config["reference"] = str(reference_path.resolve())
        if method != "quest":
            config["method"] = method
        entries = read_log(path)
        if entries:
            validate_resume(path, entries[0], config)
        logged = sum(e["event"] == "scored" for e in entries)
        return path, config, max(logged, int(baseline is not None and scans > 1)), baseline

    jobs = [job(prompt) for prompt in prompts]
    pending = [item for item in jobs if item[2] < scans]
    remaining = sum(scans - count for _, _, count, _ in pending)
    if not remaining:
        print("All selected prompts already complete.")
        return
    is_tinker = issubclass(backend, Tinker)
    interval = 0 if is_tinker else INTERVAL
    if not is_tinker:
        quota = request("https://openrouter.ai/api/v1/key", {"Authorization": f"Bearer {key}"})
        free = quota["data"].get("free_model_daily_requests") or {}
        if (available := free.get("remaining")) is not None and available < remaining:
            raise RuntimeError(f"Need at least {remaining} requests; only {available} free calls remain today")
    started = time.monotonic()
    total = scans * len(prompts)
    completed = total - remaining
    initial_completed = completed
    final_report = started
    timings = []
    timing_lock = threading.Lock()
    cooldown_until = 0
    usage_path = directory / "usage.jsonl"
    request_context = threading.local()

    def measured_request(url, headers, payload, *, timeout):
        nonlocal cooldown_until
        if is_tinker:
            with timing_lock:
                delay = cooldown_until - time.monotonic()
            if delay > 0:
                time.sleep(delay + threading.get_ident() % 1000 / 1000)
        start = time.monotonic()
        usage = None
        try:
            response = request(url, headers, payload, timeout=timeout)
            usage = response.get("usage")
            return response
        except RequestError as exc:
            if is_tinker and exc.status == 429:
                hint = exc.__cause__.headers.get("Retry-After", "") if exc.__cause__.headers else ""
                delay = min(120, float(hint)) if hint.isdecimal() else 5
                with timing_lock:
                    cooldown_until = max(cooldown_until, time.monotonic() + delay)
            raise
        finally:
            with timing_lock:
                timings.append((time.monotonic() - start, usage))
                if is_tinker and usage:
                    with usage_path.open("a", encoding="utf-8") as log:
                        print(json.dumps(dict(at=time.time(), row=request_context.row, **usage)), file=log)

    def show_progress(now):
        done = completed - initial_completed
        if not done and not interval:
            print(f"{completed}/{total} scored | ETA pending first responses", flush=True)
            return
        seconds_per_score = max(interval, (now - started) / done) if done else interval / .90
        minutes = math.ceil((total - completed) * seconds_per_score / 60)
        print(f"{completed}/{total} scored | ETA ~{minutes} min", flush=True)

    max_workers = min(workers or len(pending), len(pending))
    request_slots = threading.Semaphore(max_workers)
    print(f"{len(pending)} prompts pending ({max_workers} concurrent requests max); "
          "0 Pangram API credits.", flush=True)
    show_progress(started)
    model = EditLens()
    print(f"EditLens loaded on {model.device}.", flush=True)
    if backend is TinkerPrefill:
        router = TinkerPrefill(key, interval=interval, transport=measured_request,
                               system_prompt=system_prompt, completion_tokens=completion_tokens)
    else:
        router = backend(key, interval=interval, transport=measured_request, system_prompt=system_prompt)
    model_lock = threading.Lock()
    abort = threading.Event()

    def solve(path, config, start, baseline):
        request_context.row = config["prompt"]["row"]

        def generate(prefix):
            try:
                with request_slots:
                    if abort.is_set():
                        raise RuntimeError("Batch stopped")
                    return router.generate(prefix, prompt=config["prompt"], length=FAST_LENGTH)
            except RequestError as exc:
                if is_tinker and exc.status == 402:
                    raise RuntimeError(
                        "Tinker billing blocked this API key's organization (HTTP 402). "
                        "Check https://tinker.thinkingmachines.ai/billing/balance."
                    ) from exc
                if exc.status in (None, 429, 500, 502, 503, 504):
                    print(f"{path.stem}: {exc}; skipping attempt", flush=True)
                    return ""
                raise

        def classify(text):
            nonlocal completed, final_report
            with model_lock:
                result = model(text, truncate=completion_tokens is not None)
                if "score" in result:
                    completed += 1
                    now = time.monotonic()
                    if now - final_report >= (10 if is_tinker else 60) or completed == total:
                        show_progress(now)
                        final_report = now
            return result

        scored = search(path, config, generate, classify, FAST_LENGTH,
                        max_attempts=scans - start + extra_attempts,
                        enforce_length=completion_tokens is None, baseline=baseline)
        return len(scored)

    with ThreadPoolExecutor(max_workers=len(pending)) as pool:
        futures = [pool.submit(solve, *item) for item in pending]
        try:
            lengths = [future.result() for future in as_completed(futures)]
        except BaseException:
            abort.set()
            for future in futures:
                future.cancel()
            raise
    elapsed = time.monotonic() - started
    print(f"Wall time: {elapsed:.1f}s; {len(timings)} requests; "
          f"{(completed - initial_completed) * 60 / elapsed:.1f} scores/min.", flush=True)
    if timings:
        print(f"Median request time: {median(t for t, _ in timings):.2f}s.", flush=True)
    if is_tinker:
        usage = [usage for _, usage in timings if usage]
        prompt_tokens = sum(item["prompt_tokens"] for item in usage)
        completion_tokens = sum(item["completion_tokens"] for item in usage)
        estimated = (prompt_tokens * .15 + completion_tokens * .50) / 1_000_000
        print(f"Tinker reported usage on {len(usage)}/{len(timings)} requests: {prompt_tokens:,} input, "
              f"{completion_tokens:,} output tokens (~${estimated:.4f} at uncached rates).", flush=True)
    if any(count < scans for count in lengths):
        raise RuntimeError("Some rows need more scored rewrites; rerun this command to resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--rewrites", type=int, default=50, help="scored rewrites per prompt")
    size.add_argument("--scans", type=int, help="alternative: scores per prompt including baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=BACKENDS, default="openrouter")
    parser.add_argument("--system-prompt", default="", help="optional generation system message")
    parser.add_argument("--completion-tokens", type=int,
                        help="cap new Inkling prefill tokens and score incomplete or off-length text")
    parser.add_argument("--extra-attempts", type=int, help="additional generation attempts per prompt")
    parser.add_argument("--method", choices=METHODS, default="quest")
    parser.add_argument("--workers", type=int, help="limit concurrent requests across prompts")
    parser.add_argument("--output", type=Path)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--prompts", type=int, help="size of the Alpaca cohort")
    cohort.add_argument("--row", type=int, choices=ROWS, action="append",
                        help="select specific row IDs; default: all ten")
    cohort.add_argument("--reference", type=Path,
                        help="use the exact cohort, prompts, and starting answers from this QUEST run")
    args = parser.parse_args()
    scans = args.scans if args.scans is not None else args.rewrites + 1
    if scans < 1:
        parser.error("require at least one score (the baseline)")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.prompts is not None and not 1 <= args.prompts <= 128:
        parser.error("--prompts must be between 1 and 128")
    backend = BACKENDS[args.backend]
    if args.completion_tokens is not None:
        if backend is not TinkerPrefill or args.completion_tokens < 1:
            parser.error("--completion-tokens requires tinker-prefill and a positive token count")
    is_tinker = issubclass(backend, Tinker)
    key_name = "TINKER_API_KEY" if is_tinker else "OPENROUTER_API_KEY"
    extra_attempts = args.extra_attempts if args.extra_attempts is not None else 35
    if extra_attempts < 0:
        parser.error("--extra-attempts must be nonnegative")
    if args.output is None:
        if is_tinker:
            parser.error("provide a separate --output directory for a paid Tinker run")
        args.output = ROOT / "results" / "alpaca-50"
    key = os.environ.get(key_name)
    if not key:
        parser.error(f"set {key_name}")
    rows = set(args.row or ROWS)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".batch.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A batch is already running in {args.output}") from exc
            reference = None
            if args.reference:
                reference = load_reference(args.reference)
                prompts = [config["prompt"] for config, _ in reference.values()]
            elif args.prompts is not None:
                prompts = select_prompts(args.prompts)
            else:
                prompts = [p for p in fetch_prompts() if p["row"] in rows]
            output = args.output / "outputs"
            output.mkdir(exist_ok=True)
            run_batch(output, prompts, scans, args.seed, key, backend, extra_attempts,
                      system_prompt=args.system_prompt, completion_tokens=args.completion_tokens,
                      method=args.method, reference=reference, reference_path=args.reference,
                      workers=args.workers)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
