"""Aggregate fixed-cohort score curves and render a standard Matplotlib figure."""

import csv
from itertools import accumulate
from statistics import mean

from ..search import read_log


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


def plot(runs, output, *, show_proposals=True, model_label="Muse Ember 1.1", costs=None,
         score_label="OpenPangram RoBERTa score", expected=None):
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
        cohort = f"{len(runs)}/{expected}" if expected and len(runs) < expected else str(len(runs))
        ax.plot(x, best, color="C1", label="Mean best-so-far score", linewidth=2,
                marker="o" if len(x) == 1 else None)
        ax.set(title=f"{score_label}\n({model_label} on Alpaca, {cohort} prompts)",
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
            # Keep the endpoint label without crowding the preceding spend tick.
            while len(positions) > 2 and positions[-1] - positions[-2] < .11 * max(1, x[-1]):
                del positions[-2]
                del amounts[-2]
            ax.set_xlim(0, max(1, x[-1]))
            axis = ax.secondary_xaxis("top")
            axis.set_xticks(positions, [f"${amount:.2f}" for amount in amounts])
            axis.set_xlabel("tinker spend")
        figure.savefig(output, dpi=300)
        plt.close(figure)


def plot_extrapolation(runs, output, costs, *, start=5, cutoff=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    data = average_curves(runs)
    latest = data[-1][0]
    if latest < cutoff:
        return
    scores = np.array([best for _, _, best in data])
    spend = np.array(costs) - costs[0]

    def forecast(end):
        x = np.arange(start, end + 1)
        delta = np.log(x / end)
        slope = np.dot(delta, scores[x] - scores[end]) / np.dot(delta, delta)
        # Bound the displayed horizon if a shallow fit implies a very distant crossing.
        cap = max(10_000, 2 * latest)
        log_cap = np.log(cap / end)
        crossing = -scores[end] / slope if slope < 0 else np.inf
        reaches_zero = crossing <= log_cap
        stop = end * np.exp(crossing) if reaches_zero else cap
        xs = np.geomspace(end, stop, 150)
        ys = np.maximum(0, scores[end] + slope * np.log(xs / end))
        if reaches_zero:
            ys[-1] = 0
        return xs, ys, reaches_zero

    original_x, original_y, _ = forecast(cutoff)
    live_x, live_y, reaches_zero = forecast(latest)
    horizon = max(original_x[-1], live_x[-1])
    figure, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    ax.plot(np.arange(start, latest + 1), scores[start:], color="C1", linewidth=2,
            label=f"Observed (through {latest})", zorder=3)
    ax.plot(original_x, original_y, ":", color="0.35", linewidth=2,
            label=f"Frozen fit (first {cutoff})")
    if latest > cutoff:
        ax.plot(live_x, live_y, "--", color="C0", linewidth=2, label=f"Updated fit (first {latest})")
    ax.scatter(cutoff, scores[cutoff], s=12, color="C1", zorder=4)
    ax.set(xscale="log", xlim=(start, horizon * 1.08), xlabel="rewrites", ylabel="score")
    ax.set_ylim(bottom=0)
    ax.set_title(f"OpenPangram RoBERTa score\n(Inkling 2 Mini on Alpaca, {len(runs)} prompts)", pad=14)
    ax.grid(alpha=.25)
    ax.legend(loc="upper right", frameon=False)
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000]
    ax.xaxis.set_major_locator(FixedLocator([x for x in ticks if start <= x <= horizon]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}K" if x >= 1000 else f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())

    top = ax.secondary_xaxis("top")
    top.set_xlabel("tinker spend")
    top.minorticks_off()
    positions = [x for x in (start, 20, 50) if x < latest / 1.35] + [latest]
    labels = [f"${spend[x]:.2f}" for x in positions]
    if reaches_zero and live_x[-1] > 1.5 * latest:
        marginal_cost = np.polyfit(np.arange(start, latest + 1), spend[start:], 1)[0]
        projected_cost = spend[-1] + max(0, marginal_cost) * (live_x[-1] - latest)
        positions.append(live_x[-1])
        labels.append(f"~${projected_cost:.2f}")
    top.set_xticks(positions, labels)
    figure.savefig(output, dpi=300)
    plt.close(figure)
