"""Checkpointed greedy suffix search; no network or model dependencies."""

import json
import random
import time


def read_log(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as log:
        return [json.loads(line) for line in log if line.strip()]


def validate_resume(path, saved, requested):
    target = saved["max_scans"]
    if requested["max_scans"] < target or {**requested, "max_scans": target} != saved:
        raise ValueError(f"{path}: resume may only increase the score target; use a new output directory for other changes")


def search(path, config, generate, classify, length, *, max_attempts, enforce_length=True):
    """Continue a run from its scored and skipped trials, returning scored entries."""
    entries = read_log(path)
    if entries:
        validate_resume(path, entries[0], config)
    scored = [entry for entry in entries if entry["event"] == "scored"]
    accepted = [entry for entry in scored if entry["accepted"]]
    best = accepted[-1] if accepted else None
    seen = {entry["text"] for entry in scored}
    last_trial = entries[-1].get("trial", 0) if entries else 0
    if len(scored) >= config["max_scans"]:
        return scored
    with path.open("a", encoding="utf-8") as log:
        def record(entry):
            print(json.dumps(entry, ensure_ascii=False), file=log, flush=True)

        if not entries:
            record(config)
        token_cut = config.get("cut") == "token"
        for trial in range(last_trial + 1, last_trial + max_attempts + 1):
            rng = random.Random(f"{config['seed']}:{config['prompt'].get('row', '')}:{trial}")
            if token_cut:
                # QUEST's cut: a uniformly random token of the current best, continued from that exact prefix.
                prefix = []
                if best and len(best["tokens"]) > 1:
                    prefix = best["tokens"][:rng.randint(1, len(best["tokens"]) - 1)]
                candidate, tokens = generate(prefix)
            else:
                prefix = ""
                if best and best["words"] > 1:
                    words = best["text"].split()
                    # Leave room for a real revision, even if the parent overshot the target.
                    cut = rng.randint(1, min(len(words) - 1, length.target - 15))
                    prefix = " ".join(words[:cut])
                candidate = generate(prefix)
            words = len(candidate.split())
            if not words or (enforce_length and (not length.accepts(words) or candidate in seen)):
                record({"event": "skipped", "trial": trial, "words": words,
                        "reason": "invalid length, incomplete, or duplicate"})
                continue
            result = classify(candidate)
            if "score" not in result:
                record({"event": "skipped", "trial": trial, "words": words,
                        "reason": result.get("reason", "classifier context exceeded"), **result})
                continue
            keep = best is None or result["score"] < best["result"]["score"]
            entry = {"event": "scored", "trial": trial, "scan": len(scored) + 1,
                     "at": time.time(),
                     "text": candidate, "words": words, "result": result, "accepted": keep}
            if token_cut:
                entry.update(prefix_tokens=len(prefix), tokens=tokens)
            else:
                entry["prefix_words"] = len(prefix.split())
            record(entry)
            scored.append(entry)
            seen.add(candidate)
            if keep:
                best = entry
            if len(scored) == config["max_scans"]:
                return scored
    return scored
