"""Opt-in billed Pangram API path. Never resubmits a failed POST."""

import json
import random
import time
from urllib.parse import quote

from generation import PILOT_LENGTH, request

TASK = "https://text.external-api.pangram.com/task"


def poll(task_id, headers, transport=request):
    url = f"{TASK}/{quote(task_id, safe='')}"
    deadline = time.monotonic() + 120
    while (remaining := deadline - time.monotonic()) > 0:
        result = transport(url, headers, timeout=min(30, remaining))
        if result["stage"] == "STAGE_SUCCESS":
            return result
        if result["stage"] == "STAGE_FAILED":
            raise RuntimeError(f"Pangram task {task_id} failed")
        time.sleep(min(.5, max(0, deadline - time.monotonic())))
    raise RuntimeError(f"Timed out waiting for Pangram task {task_id}")


def rank(result):
    windows = result["windows"]
    words = sum(window["word_count"] for window in windows)
    if not words:
        raise RuntimeError("Pangram returned no scored words")
    assistance = sum(w["ai_assistance_score"] * w["word_count"] for w in windows) / words
    return result["fraction_human"], -assistance


def run(log, generate, key, scans, seed, *, transport=request):
    headers = {"x-api-key": key}
    rng = random.Random(seed)
    seen = set()
    best = best_rank = version = None
    def record(**item):
        print(json.dumps(item, ensure_ascii=False), file=log, flush=True)

    record(event="config", classifier="pangram-4", seed=seed, max_scans=scans)
    for trial in range(1, scans + 3):
        if len(seen) >= scans or (best is None and trial > 3):
            break
        prefix = ""
        if best:
            words = best.split()
            prefix = " ".join(words[:rng.randrange(1, len(words))])
        text = generate(prefix)
        if not PILOT_LENGTH.accepts(len(text.split())) or text in seen:
            record(event="skipped", trial=trial, words=len(text.split()))
            continue
        seen.add(text)
        n = len(seen)
        record(event="submitted_attempt", trial=trial, scan=n,
               prefix_words=len(prefix.split()), words=len(text.split()), text=text)
        task = transport(TASK, headers, {
            "text": text, "model": "pangram-4", "public_dashboard_link": False,
        })["task_id"]
        record(event="task_created", scan=n, task_id=task)
        result = poll(task, headers, transport)
        score = rank(result)
        if version is None:
            version = result["version"]
        comparable = version == result["version"]
        keep = comparable and (best_rank is None or score > best_rank)
        record(event="scored", trial=trial, scan=n, task_id=task, accepted=keep,
               result=result, mean_ai_assistance=-score[1])
        if not comparable:
            raise RuntimeError("Pangram model version changed during the run")
        if keep:
            best, best_rank = text, score
        print(f"Scan {n}/{scans}: {score[0]:.0%} human, {-score[1]:.3f} AI assistance.", flush=True)
    if best is None:
        raise RuntimeError("No valid baseline after 3 generations; no candidates scored")
    return best
