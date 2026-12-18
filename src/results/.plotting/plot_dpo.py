import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "dpo"
PANELS = (
    ("train/dpo_loss", "DPO train loss\n(Inkling 2 Mini)", "loss"),
    (
        "val/roberta_ai_score",
        "OpenPangram validation score\n(held-out AlpacaEval prompts)",
        "score",
    ),
)
RUNS = (("hero", "v1 (1M tokens)", "tab:orange"),)


def plot():
    fig, axes = plt.subplots(
        1, 2, figsize=(8.3, 3.1), sharex=True, layout="constrained"
    )
    last_token = 0
    for run, label, color in RUNS:
        rows = [
            json.loads(line)
            for line in (CACHE / f"{run}.jsonl").read_text().splitlines()
            if line.strip()
        ]
        tokens_after = {
            row["step"]: row["train/total_tokens"]
            for row in rows
            if "train/total_tokens" in row
        }
        # In-loop validation runs before the batch on the same log row.
        tokens_before = {0: 0, **{step + 1: n for step, n in tokens_after.items()}}
        for ax, (metric, _, _) in zip(axes, PANELS, strict=True):
            token_counts = tokens_before if metric.startswith("val/") else tokens_after
            points = {
                row["step"]: row[metric]
                for row in rows
                if metric in row and row["step"] in tokens_after
            }
            steps, values = zip(*sorted(points.items()), strict=True)
            tokens = [token_counts[step] for step in steps]
            last_token = max(last_token, tokens[-1])
            ax.plot(
                tokens,
                values,
                label=label,
                color=color,
                linewidth=1.1 if metric.startswith("train/") else 1.7,
            )

    for ax, (_, title, ylabel) in zip(axes, PANELS, strict=True):
        ax.set(title=title, xlabel="train tokens", ylabel=ylabel, xlim=(0, last_token))
        ax.set_axisbelow(True)
        ax.grid(color="0.9")
        ax.xaxis.set_major_locator(MultipleLocator(500_000))
        ax.xaxis.set_major_formatter(
            lambda value, _: f"{value / 1_000_000:g}M" if value else "0"
        )
    axes[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[0].set_ylim(bottom=0)
    axes[1].legend(loc="upper right", frameon=False)
    fig.savefig(ROOT / ".assets" / "results-dpo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot()
