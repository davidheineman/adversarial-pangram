"""Aggregate fixed-cohort score curves and render a standard Matplotlib figure."""

import csv
from itertools import accumulate
from statistics import mean

from search import read_log


def load_runs(directory):
    if (directory / "outputs").is_dir():
        directory = directory / "outputs"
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


def plot(runs, output, *, show_proposals=True, model_label="Muse Ember 1.1", costs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    data = average_curves(runs)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["scored_rewrites", "mean_proposal_score", "mean_best_so_far"]
        writer.writerow(columns if costs is None else [*columns, "estimated_cost_usd"])
        writer.writerows(data if costs is None else [(*row, cost) for row, cost in zip(data, costs, strict=True)])

    x, raw, best = zip(*data, strict=True)
    with plt.style.context("default"):
        figure, ax = plt.subplots(figsize=(5.6, 3.36), layout="constrained")
        if show_proposals:
            ax.plot(x, raw, "--", color="C0", label="Mean proposal score", alpha=.8)
        ax.plot(x, best, color="C1", label="Mean best-so-far score", linewidth=2)
        ax.set(title=f"OpenPangram RoBERTa score\n({model_label} on Alpaca, {len(runs)} prompts)",
               xlabel="rewrites", ylabel="score")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(top=1)
        ax.grid(alpha=.25)
        if show_proposals:
            ax.legend()
        if costs is not None:
            import numpy as np

            ax.set_title(ax.get_title(), pad=14)
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.yaxis.set_major_locator(MultipleLocator(.1))
            # Align both origins by showing spend since the baseline on the plot.
            spend = np.array(costs) - costs[0]
            amounts = [i * .25 for i in range(int(spend[-1] / .25) + 1)]
            positions = np.interp(amounts, spend, x).tolist()
            positions[0] = 0
            if f"{amounts[-1]:.2f}" != f"{spend[-1]:.2f}":
                amounts.append(spend[-1])
                positions.append(x[-1])
            elif len(amounts) > 1:
                positions[-1] = x[-1]
            ax.set_xlim(0, max(1, x[-1]))
            axis = ax.secondary_xaxis("top")
            axis.set_xticks(positions, [f"${amount:.2f}" for amount in amounts])
            axis.set_xlabel("tinker spend")
        figure.savefig(output, dpi=300)
        plt.close(figure)
