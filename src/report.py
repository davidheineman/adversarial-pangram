"""Aggregate fixed-cohort score curves and render a standard Matplotlib figure."""

import csv
from itertools import accumulate
from statistics import mean

from search import read_log


def load_runs(directory):
    runs = []
    for path in directory.glob("row-*.jsonl"):
        entries = read_log(path)
        scored = [entry for entry in entries if entry["event"] == "scored"]
        if scored:
            runs.append((entries[0]["prompt"], scored))
    return sorted(runs, key=lambda run: run[0]["row"])


def average_curves(runs):
    scores = [[entry["result"]["score"] for entry in scored] for _, scored in runs]
    bests = [list(accumulate(row, min)) for row in scores]
    # Keep the cohort fixed across x; never replace missing scores with previous results.
    return [(i, mean(raw), mean(best)) for i, (raw, best) in
            enumerate(zip(zip(*scores), zip(*bests), strict=True))]


def plot(runs, output, *, show_proposals=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    data = average_curves(runs)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scored_rewrites", "mean_proposal_score", "mean_best_so_far"])
        writer.writerows(data)

    x, raw, best = zip(*data, strict=True)
    with plt.style.context("default"):
        figure, ax = plt.subplots(figsize=(5.6, 3.36), layout="constrained")
        if show_proposals:
            ax.plot(x, raw, "--", color="C0", label="Mean proposal score", alpha=.8)
        ax.plot(x, best, color="C1", label="Mean best-so-far score", linewidth=2)
        ax.set(title=f"OpenPangram RoBERTa score\n(Muse Ember 1.1 on Alpaca, {len(runs)} prompts)",
               xlabel="rewrites", ylabel="score")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(top=1)
        ax.grid(alpha=.25)
        ax.legend()
        figure.savefig(output, dpi=300)
        plt.close(figure)
