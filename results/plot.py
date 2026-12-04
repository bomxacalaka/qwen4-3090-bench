"""Render the README chart from the matched benchmark results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SIZES = (8192, 64000, 128000)


def read_notes(profile, workload="notes"):
    with (ROOT / f"{profile}-{workload}.jsonl").open() as handle:
        rows = {row["prompt_tokens"]: row for row in map(json.loads, handle)}
    return [rows[size] for size in SIZES]


def main():
    profiles = [
        ("Baseline", "#8394af", "baseline"),
        ("Selective offload", "#14645d", "selective"),
    ]
    metrics = [
        ("Prompt processing (prefill)", "Encode tokens / second", "prefill-notes",
         lambda row: row["runs"][0]["prefill_tokens_s"], "%.0f"),
        ("Decode speed", "Output tokens / second", "notes",
         lambda row: row["median_decode_tokens_s"], "%.1f"),
    ]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": "#182638",
        "axes.labelcolor": "#455468", "xtick.color": "#455468",
        "ytick.color": "#455468", "axes.edgecolor": "#c7d1dd",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("Qwen4-35B-A3B NVFP4 on one RTX 3090", fontsize=17, weight="bold")
    for ax, (title, unit, workload, measure, label_format) in zip(axes, metrics):
        ymax = 0
        for index, (label, color, profile) in enumerate(profiles):
            values = [measure(row) for row in read_notes(profile, workload)]
            ymax = max(ymax, *values)
            bars = ax.bar(
                [x + (index - 0.5) * 0.33 for x in range(len(SIZES))],
                values, width=0.31, label=label, color=color,
            )
            ax.bar_label(bars, fmt=label_format, padding=3, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xlabel("Input tokens")
        ax.set_xticks(range(len(SIZES)), ["8,192", "64,000", "128,000"])
        ax.set_ylim(0, ymax * 1.19)
        ax.grid(axis="y", color="#e1e8ee", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
    fig.savefig(ROOT / "benchmark.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
