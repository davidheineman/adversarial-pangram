"""Checkpointed greedy suffix search; no network or model dependencies."""

import json
import random
import re
import time

METHODS = ("quest", "restart", "sentence", "branch", "early", "branch-restart")
BRANCH_METHODS = ("branch", "branch-restart")


def propose_prefix(method, best, leaders, length, rng):
    if method == "restart" or not best:
        return ""
    # Branch from one of the four lowest-scoring distinct answers, including rejected trials.
    if method == "branch-restart" and rng.random() < .15:
        return ""
    parent = rng.choice(leaders) if method in BRANCH_METHODS else best
    words = parent["text"].split()
    limit = min(len(words) - 1, length.target - 15)
    if limit < 1:
        return ""
    if method == "sentence":
        boundaries = [i for i in range(1, limit + 1)
                      if re.search(r"""[.!?]["'”’)\]]*$""", words[i - 1])]
        if boundaries:
            return " ".join(words[:rng.choice(boundaries)])
    cut = rng.randint(1, limit)
    if method == "early":
        cut = min(cut, rng.randint(1, limit), rng.randint(1, limit))
    return " ".join(words[:cut])


def update_leaders(leaders, entry):
    if not any(other["text"] == entry["text"] for other in leaders):
        leaders.append(entry)
        leaders.sort(key=lambda other: other["result"]["score"])
        del leaders[4:]


def read_log(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as log:
        return [json.loads(line) for line in log if line.strip()]


def validate_resume(path, saved, requested):
    target = saved["max_scans"]
    if requested["max_scans"] < target or {**requested, "max_scans": target} != saved:
        raise ValueError(f"{path}: resume may only increase the score target; use a new output directory for other changes")


def search(path, config, generate, classify, length, *, max_attempts, enforce_length=True,
           baseline=None):
    """Continue a run from its scored and skipped trials, returning scored entries."""
    entries = read_log(path)
    if entries:
        validate_resume(path, entries[0], config)
    scored = [entry for entry in entries if entry["event"] == "scored"]
    seed_baseline = not scored and baseline is not None
    if seed_baseline:
        scored.append({**baseline, "trial": 0, "at": 0})
    accepted = [entry for entry in scored if entry["accepted"]]
    best = accepted[-1] if accepted else None
    seen = {entry["text"] for entry in scored}
    method = config.get("method", "quest")
    leaders = []
    if method in BRANCH_METHODS:
        for entry in scored:
            update_leaders(leaders, entry)
    last_trial = entries[-1].get("trial", 0) if entries else 0
    if not seed_baseline and len(scored) >= config["max_scans"]:
        return scored
    with path.open("a", encoding="utf-8") as log:
        def record(entry):
            print(json.dumps(entry, ensure_ascii=False), file=log, flush=True)

        if not entries:
            record(config)
        if seed_baseline:
            record(scored[0])
        if len(scored) >= config["max_scans"]:
            return scored
        for trial in range(last_trial + 1, last_trial + max_attempts + 1):
            # Preserve QUEST's trial seed when starting from its recorded trial-1 baseline.
            seed_trial = trial + int(baseline is not None)
            rng = random.Random(f"{config['seed']}:{config['prompt'].get('row', '')}:{seed_trial}")
            prefix = propose_prefix(method, best, leaders, length, rng)
            candidate = generate(prefix)
            words = len(candidate.split())
            if not words or (enforce_length and (not length.accepts(words) or candidate in seen)):
                record({"event": "skipped", "trial": trial, "words": words,
                        "reason": "invalid length, incomplete, or duplicate"})
                continue
            result = classify(candidate)
            if "score" not in result:
                record({"event": "skipped", "trial": trial, "words": words,
                        "reason": "classifier context exceeded", **result})
                continue
            keep = best is None or result["score"] < best["result"]["score"]
            entry = {"event": "scored", "trial": trial, "scan": len(scored) + 1,
                     "at": time.time(),
                     "prefix_words": len(prefix.split()), "text": candidate, "words": words,
                     "result": result, "accepted": keep}
            record(entry)
            scored.append(entry)
            seen.add(candidate)
            if method in BRANCH_METHODS:
                update_leaders(leaders, entry)
            if keep:
                best = entry
            if len(scored) == config["max_scans"]:
                return scored
    return scored
