import argparse
import csv
import time
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

from live_report import running, snapshot
from report import anchored_log_forecast, average_curves, projected_spend

METHODS = {
    "quest": "QUEST (saved run)",
    "restart": "Full restart",
    "sentence": "Sentence cuts",
    "branch": "Four-parent branching",
    "early": "Early cuts",
    "branch-restart": "Branch + restarts",
}
COLORS = dict(zip(METHODS, ("C1", "C0", "C2", "C3", "C4", "C5"), strict=True))
DEFAULT_OUTPUT = Path("results/inkling-autoresearch-v1")
FIT_START = 5
MIN_FIT_DEPTH = 10
SPEND_TICKS = ((.10, "$0.10"), (.50, "$0.50"), (1, "$1"), (5, "$5"), (10, "$10"))


def load_cohort(directory):
    runs = {}
    for path in (directory / "outputs").glob("row-*.jsonl"):
        entries = snapshot(path)
        if entries:
            runs[entries[0]["prompt"]["row"]] = (
                entries[0]["prompt"], [entry for entry in entries if entry["event"] == "scored"],
            )
    return runs


def load_usage(directory):
    path = directory / "outputs" / "usage.jsonl"
    return sorted(snapshot(path), key=lambda entry: entry["at"]) if path.exists() else []


def cost(entry, *, cached=False):
    cached_tokens = (entry.get("prompt_tokens_details") or {}).get("cached_tokens", 0) if cached else 0
    return (entry["prompt_tokens"] * .15 - cached_tokens * .135
            + entry["completion_tokens"] * .50) / 1_000_000


def cumulative_costs(usage, milestones, *, cached):
    times = [entry["at"] for entry in usage]
    cumulative = [0, *accumulate(cost(entry, cached=cached) for entry in usage)]
    return np.array([cumulative[bisect_right(times, at)] for at in milestones])


def rewrite_costs(runs, usage, depth, *, cached=False):
    """Each row contributes only usage incurred up to its own nth scored rewrite."""
    by_row = defaultdict(list)
    for entry in usage:
        by_row[entry["row"]].append(entry)
    spend = np.zeros(depth + 1)
    for prompt, scored in runs:
        spend += cumulative_costs(by_row[prompt["row"]], (entry["at"] for entry in scored[:depth + 1]),
                                  cached=cached)
    return spend


@dataclass
class Result:
    scores: np.ndarray
    spend: np.ndarray
    scored: int
    status: str
    active: bool = False
    reported: float | None = None
    cached_spend: np.ndarray | None = None
    cached_reported: float | None = None

    @property
    def depth(self):
        return len(self.scores) - 1

    def forecast(self):
        if self.depth >= MIN_FIT_DEPTH:
            return anchored_log_forecast(self.scores, self.depth, start=FIT_START)
        return None


def comparison(reference, directory, method, rounds):
    path = directory / f"inkling-{rounds}-{method}"
    active = path.exists() and running(path / ".batch.lock")
    current = load_cohort(path)
    if not current.keys() <= reference.keys():
        raise ValueError(f"{path}: cohort includes unexpected rows")
    runs = []
    for row, (prompt, original) in reference.items():
        actual_prompt, entries = current.get(row, (prompt, []))
        if actual_prompt != prompt or (entries and entries[0]["text"] != original[0]["text"]):
            raise ValueError(f"{path}: prompt or baseline differs for row {row}")
        runs.append((prompt, entries[:rounds + 1] or original[:1]))
    scored = sum(len(entries) - 1 for _, entries in runs)
    depth = min(len(entries) - 1 for _, entries in runs)
    log = path.with_suffix(".log")
    if active:
        status = "Running"
    elif depth == rounds:
        status = "Complete"
    elif log.exists():
        lines = log.read_text(encoding="utf-8").strip().splitlines()
        status = lines[-1] if lines else ("Stopped before completion" if current else "Waiting to start")
    else:
        status = "Stopped before completion" if current else "Waiting to start"
    usage = load_usage(path)
    return Result(np.array([best for _, _, best in average_curves(runs)]),
                  rewrite_costs(runs, usage, depth), scored, status, active, sum(map(cost, usage)),
                  rewrite_costs(runs, usage, depth, cached=True),
                  sum(cost(entry, cached=True) for entry in usage))


def render(output, results, prompts, rounds, interval):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    active = any(result.active for result in results.values())
    endpoints = []
    summaries = []
    with TemporaryDirectory(dir=output) as tmp:
        figure, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
        horizon = max(rounds, FIT_START + 1)
        for method, result in results.items():
            name, color = METHODS[method], COLORS[method]
            progress = f" ({result.scored:,}/{rounds * prompts:,})" if result.depth < rounds else ""
            ax.plot(np.arange(FIT_START, result.depth + 1), result.scores[FIT_START:], color=color,
                    label=name + progress, linewidth=2, zorder=3,
                    marker="." if result.depth == FIT_START else None)
            forecast = result.forecast()
            dollars = cached_dollars = crossing_round = None
            if forecast is not None:
                xs, ys, crossing = forecast
                ax.plot(xs, ys, "--", color=color, linewidth=1.5)
                horizon = max(horizon, xs[-1])
                ax.scatter(result.depth, result.scores[-1], color=color, s=12, zorder=4)
                if crossing:
                    crossing_round = xs[-1]
                    dollars = projected_spend(result.spend, crossing_round, start=FIT_START)
                    endpoints.append((crossing_round, dollars, color))
                    if result.cached_spend is not None:
                        cached_dollars = projected_spend(result.cached_spend, crossing_round, start=FIT_START)
            summaries.append((method, result.status, result.scored, result.depth, result.scores[-1],
                              result.spend[-1], result.reported, crossing_round, dollars,
                              result.cached_spend[-1] if result.cached_spend is not None else None,
                              result.cached_reported, cached_dollars))
        right = horizon * 1.08
        ax.set(xscale="log", xlim=(FIT_START, right), xlabel="rewrites", ylabel="score")
        ax.set_ylim(bottom=0)
        ax.set_title(f"OpenPangram RoBERTa score\n(Inkling 2 Mini on Alpaca, {prompts} prompts)", pad=14)
        ax.grid(alpha=.25)
        ax.legend(loc="upper right", frameon=False, fontsize=7)
        ticks = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000]
        ax.xaxis.set_major_locator(FixedLocator([x for x in ticks if FIT_START <= x <= horizon]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}K" if x >= 1000 else f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        quest = results["quest"]
        top = ax.secondary_xaxis("top")
        top.set_xlabel("tinker spend")
        top.minorticks_off()
        # Place dollar ticks using the same observed costs and linear projection as QUEST.
        spend, rewrites = quest.spend, np.arange(quest.depth + 1)
        if quest.depth > FIT_START:
            spend = np.r_[spend, projected_spend(spend, right, start=FIT_START)]
            rewrites = np.r_[rewrites, right]
        positions, labels = [], []
        for amount, label in SPEND_TICKS:
            if amount <= spend[-1]:
                x = np.interp(amount, spend, rewrites)
                if FIT_START <= x <= right:
                    positions.append(x)
                    labels.append(label)
        top.set_xticks(positions, labels)
        # Place nearby endpoints on separate label lines without moving their markers.
        lanes = []
        for x, dollars, color in sorted(endpoints):
            lane = next((j for j, previous in enumerate(lanes) if x / previous > 1.55), len(lanes))
            if lane == len(lanes):
                lanes.append(x)
            else:
                lanes[lane] = x
            ax.scatter(x, 0, color=color, s=13, zorder=5, clip_on=False)
            ax.annotate(f"${dollars:.2f}", (x, 0), xytext=(0, 5 + 11 * lane),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=color,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .4})
        image = Path(tmp) / "comparison.png"
        figure.savefig(image, dpi=300)
        plt.close(figure)
        image.replace(output / image.name)
        summary = Path(tmp) / "comparison.csv"
        with summary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "status", "scored_rewrites", "shared_rounds", "mean_best_score",
                             "shared_round_spend_usd", "total_logged_spend_usd",
                             "projected_zero_round", "projected_zero_spend_usd",
                             "shared_round_cached_spend_usd", "total_logged_cached_spend_usd",
                             "projected_zero_cached_spend_usd"))
            writer.writerows(summaries)
        summary.replace(output / summary.name)
        html = Path(tmp) / "view-extrapolation.html"
        html.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inkling rewrite comparison</title>
<body style="margin:0">
  <img id="plot" src="comparison.png" style="display:block;width:100%"
       alt="Live mean best score by rewrite round; dashed lines are extrapolations">
  <script>
    const plot = document.getElementById("plot");
    const source = plot.getAttribute("src");
    setInterval(() => {{
      plot.src = `${{source}}?t=${{Date.now()}}`;
    }}, {interval * 1000});
  </script>
</body>
</html>
""", encoding="utf-8")
        html.replace(output / html.name)
    return active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("results/tinker-alpaca-128"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="experiment root containing the per-method directories and the report")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    reference = load_cohort(args.reference)
    if (not 1 <= args.rounds <= 10_000 or args.interval < 1 or not reference
            or any(len(scored) <= args.rounds for _, scored in reference.values())):
        parser.error("need a positive interval and a reference score for every requested round and row")
    fixed = [(prompt, entries[:args.rounds + 1]) for prompt, entries in reference.values()]
    usage = load_usage(args.reference)
    if not usage:
        parser.error("reference is missing Tinker usage")
    milestones = [max(entries[i]["at"] for _, entries in fixed) for i in range(args.rounds + 1)]
    costs = cumulative_costs(usage, milestones, cached=False)
    cached_costs = cumulative_costs(usage, milestones, cached=True)
    quest = Result(np.array([best for _, _, best in average_curves(fixed)]),
                   costs - costs[0], len(fixed) * args.rounds, "Complete (refit)",
                   cached_spend=cached_costs - cached_costs[0])
    args.output.mkdir(parents=True, exist_ok=True)
    while True:
        results = {"quest": quest}
        results.update({method: comparison(reference, args.output, method, args.rounds)
                        for method in METHODS if method != "quest"})
        active = render(args.output, results, len(fixed), args.rounds, args.interval)
        if not args.watch or not active:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
