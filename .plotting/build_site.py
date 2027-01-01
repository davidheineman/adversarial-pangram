"""Build docs/data/site-data.js from a checkout of the main branch (results/ and .cache/ are gitignored there).

    cd /path/to/adversarial-pangram && HF_HUB_OFFLINE=1 uv run python /path/to/pages/.plotting/build_site.py --repo .
"""

import argparse
import csv
import json
import math
import re
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "docs" / "data"
FIT_START = 5
METHODS = {
    "quest": "QUEST (saved run)",
    "restart": "Full restart",
    "sentence": "Sentence cuts",
    "branch": "Four-parent branching",
    "early": "Early cuts",
    "branch-restart": "Branch + restarts",
}


def r(x, n=4):
    return None if x is None else round(float(x), n)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_runs(directory):
    runs = []
    for path in (directory / "outputs").glob("row-*.jsonl"):
        entries = read_jsonl(path)
        scored = [e for e in entries if e["event"] == "scored"]
        if scored:
            runs.append((entries[0]["prompt"], scored))
    return sorted(runs, key=lambda run: run[0]["row"])


def best_curves(runs, depth=None):
    out = []
    for _, scored in runs:
        s = [e["result"]["score"] for e in scored[: None if depth is None else depth + 1]]
        out.append(list(accumulate(s, min)))
    return out


def anchored_log_forecast(scores, end, start=FIT_START, cap=10_000):
    """Same fit as src/report.py: a line in log(rewrites), anchored at the last observed point."""
    xs = range(start, end + 1)
    delta = [math.log(x / end) for x in xs]
    slope = sum(d * (scores[x] - scores[end]) for d, x in zip(delta, xs)) / sum(d * d for d in delta)
    crossing = -scores[end] / slope if slope < 0 else math.inf
    reaches = crossing <= math.log(cap / end)
    return {"end": end, "y_end": r(scores[end], 5), "slope": r(slope, 6),
            "zero": r(end * math.exp(crossing), 1) if reaches else None}


def projected_spend(spend, crossing, start=FIT_START):
    xs = list(range(start, len(spend)))
    ys = spend[start:]
    mx, my = mean(xs), mean(ys)
    marginal = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return spend[-1] + max(0, marginal) * (crossing - (len(spend) - 1))


def run_curve(directory, cap=None, expected=128):
    """Mean best-so-far and mean proposal score per round over all prompts, and Tinker generation spend
    at the time the last prompt finished each round (as in src/results/live_report.py)."""
    runs = load_runs(directory)
    assert len(runs) == expected, (directory, len(runs))
    depth = min(len(scored) for _, scored in runs)
    if cap is not None:
        depth = min(depth, cap + 1)
    runs = [(p, scored[:depth]) for p, scored in runs]  # a run still in progress: only rounds every prompt has
    usage = sorted(read_jsonl(directory / "outputs" / "usage.jsonl"), key=lambda u: u["at"])
    times = [u["at"] for u in usage]
    spend = [0, *accumulate((u["prompt_tokens"] * .15 + u["completion_tokens"] * .50) / 1_000_000 for u in usage)]
    costs = [spend[bisect_right(times, max(scored[i]["at"] for _, scored in runs))] for i in range(depth)]
    best = [mean(col) for col in zip(*best_curves(runs, depth - 1))]
    proposal = [mean(scored[i]["result"]["score"] for _, scored in runs) for i in range(depth)]
    return {"proposal": [r(x) for x in proposal], "best": [r(x) for x in best],
            "spend": [r(c - costs[0]) for c in costs]}, runs


def kept_words(e, words, parent):
    """Words of `words` kept from the parent: the recorded word prefix (word cuts), or the shared leading
    words (token cuts, which can split a word, so the cut word itself counts as new)."""
    if parent is None:
        return 0
    if "prefix_words" in e:
        p = e["prefix_words"]
        return p if words[:p] == parent[:p] else 0
    p = 0
    while p < min(len(words), len(parent)) and words[p] == parent[p]:
        p += 1
    return p


def trajectories(runs):
    """Accepted rewrites per prompt, each stored as the kept prefix length plus the new suffix."""
    out = []
    for prompt, scored in runs:
        steps, parent = [], None
        for i, e in enumerate(scored):
            if not e["accepted"]:
                continue
            words = e["text"].split()
            p = kept_words(e, words, parent)  # 0 when the prefix does not match: store the full text
            steps.append({"r": i, "s": r(e["result"]["score"]), "p": p, "t": " ".join(words[p:])})
            parent = words
        out.append({"row": prompt["row"], "q": prompt["instruction"],
                    "scores": [round(e["result"]["score"] * 1000) for e in scored],  # thousandths, to keep the file small
                    "steps": steps})
    return out


# Inkling's planning notes ("Need check: target 170 words ...") leaking into the answer.
PLANNING = re.compile(r"\bNeed (final|check|count|to answer|correction|code|to be careful)|word count|Let.s count|"
                      r"145.{0,3}190|standalone (English )?paragraph|Plain paragraph below|I need (final|to answer)|aim for 170", re.I)


def planning_counts(runs):
    out = {}
    for depth in (0, 200, len(runs[0][1]) - 1):
        rows = []
        for _, scored in runs:
            kept = [e for e in scored[: depth + 1] if e["accepted"]][-1]
            rows.append((kept["result"]["score"], bool(PLANNING.search(kept["text"]))))
        out[depth] = {"with_notes": sum(n for _, n in rows),
                      "below_0.1": (sum(n for s, n in rows if s < 0.1), sum(s < 0.1 for s, _ in rows)),
                      "at_least_0.1": (sum(n for s, n in rows if s >= 0.1), sum(s >= 0.1 for s, _ in rows))}
    return out


REPLAY_ROWS = (242, 228, 345)  # the README's fruit salad, steak and renewable energy prompts
REPLAY_ROUNDS = 200  # every proposal for these rounds; past them the page shows the best answer (examples.js)


def token_counter(repo):
    """OpenPangram token counts, as in the README replay GIF (src/results/live_report.py)."""
    import sys
    sys.path.insert(0, str(repo))
    from transformers import AutoTokenizer
    from src.editlens import MODEL, REVISION, clean_paragraph
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    return lambda words: len(tok.encode(clean_paragraph(" ".join(words)), add_special_tokens=False)) if words else 0


def replays(runs, count):
    """Every proposal for a few prompts, each stored as (kept prefix length, new suffix) against the best so far,
    plus OpenPangram token positions of the cut, the halfway point and the end."""
    out = []
    for prompt, scored in runs:
        if prompt["row"] not in REPLAY_ROWS:
            continue
        steps, best = [], None
        for e in scored[: REPLAY_ROUNDS + 1]:
            words = e["text"].split()
            p = kept_words(e, words, best)
            mid = round((len(words) + p) / 2)
            steps.append({"s": r(e["result"]["score"]), "p": p, "t": " ".join(words[p:]), "a": int(e["accepted"]),
                          "k": [count(words[:p]), count(words[:mid]), count(words)]})
            if e["accepted"]:
                best = words
        out.append({"row": prompt["row"], "q": prompt["instruction"], "steps": steps})
    return sorted(out, key=lambda x: REPLAY_ROWS.index(x["row"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--rounds", type=int, help="cap the main OpenPangram run at this many rounds")
    args = ap.parse_args()
    repo = args.repo.resolve()
    res = repo / "results"

    # QUEST on OpenPangram, 128 Alpaca prompts, 200 rewrites
    quest, runs = run_curve(res / "tinker-alpaca-128", args.rounds)
    best = [mean(col) for col in zip(*best_curves(runs))]
    fits = {}
    for end in (100, len(best) - 1):
        f = anchored_log_forecast(best, end)
        spend = quest["spend"][: end + 1]
        f["zero_spend"] = r(projected_spend(spend, f["zero"]), 2) if f["zero"] else None
        fits[str(end)] = f
    quest["fits"] = fits
    quest["prompts"] = len(runs)

    # Rewrite methods, 30 rounds each (inkling-autoresearch-v1)
    auto = res / "inkling-autoresearch-v1"
    with (auto / "comparison.csv").open() as f:
        table = {row["method"]: row for row in csv.DictReader(f)}
    methods = []
    for key, name in METHODS.items():
        mruns = runs if key == "quest" else load_runs(auto / f"inkling-30-{key}")
        assert len(mruns) == 128, key
        curve = [mean(col) for col in zip(*best_curves(mruns, 30))]
        fit = anchored_log_forecast(curve, 30)
        row = table[key]
        assert abs(fit["zero"] - float(row["projected_zero_round"])) < 1, (key, fit, row["projected_zero_round"])
        methods.append({
            "key": key, "name": name, "best": [r(x) for x in curve], "fit": fit,
            "spend30": r(row["shared_round_spend_usd"], 3),
            "zero_spend": r(row["projected_zero_spend_usd"], 2),
        })

    # Anagram detector, same generator and prompts
    anagram, _ = run_curve(res / "anagram-inkling-128")

    # IdeaLens 2 (prose score), same generator and prompts. Its scoring calls run on Tinker too; their
    # prompt tokens are counted here (two calls per score), but Tinker does not publish the price.
    idealens, iruns = run_curve(res / "idealens2-inkling-128")
    idealens["detector_tokens"] = sum(2 * (e["result"]["tokens"] + 2) for _, scored in iruns for e in scored)

    # DPO (Inkling 2 Mini on the resampling pairs)
    dpo = {}
    for run in ("hero", "pilot"):
        rows = read_jsonl(repo / ".cache" / "dpo" / f"{run}.jsonl")
        after = {x["step"]: x["train/total_tokens"] for x in rows if "train/total_tokens" in x}
        before = {0: 0, **{s + 1: n for s, n in after.items()}}  # validation runs before the step's batch
        dpo[run] = {
            "loss": [[after[x["step"]], r(x["train/dpo_loss"])] for x in rows if "train/dpo_loss" in x and x["step"] in after],
            "val": [[before[x["step"]], r(x["val/roberta_ai_score"])] for x in rows if "val/roberta_ai_score" in x and x["step"] in before],
            "val_prompts": next(x["val/roberta_scored"] for x in rows if "val/roberta_scored" in x),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    site = {"quest": quest, "methods": methods, "anagram": anagram, "idealens": idealens, "dpo": dpo}
    (OUT / "replay.js").write_text("window.REPLAY = " + json.dumps(replays(runs, token_counter(repo)), ensure_ascii=False, separators=(",", ":")) + ";\n")
    (OUT / "site-data.js").write_text("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")
    (OUT / "examples.js").write_text("window.EXAMPLES = " + json.dumps(trajectories(runs), ensure_ascii=False, separators=(",", ":")) + ";\n")
    for p in ("site-data.js", "examples.js", "replay.js"):
        print(p, f"{(OUT / p).stat().st_size / 1e3:.0f} KB")
    print({m["key"]: (m["fit"]["zero"], m["zero_spend"]) for m in methods})
    print({k: (v["zero"], v["zero_spend"]) for k, v in fits.items()})
    print("planning notes in the best answer:", planning_counts(runs))


if __name__ == "__main__":
    main()
