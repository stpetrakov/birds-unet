"""Render each experiment's full history from the CSVs written by train.py."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/learning-curves.png"))
    args = parser.parse_args()
    files = sorted(args.runs_dir.glob("*/history.csv"))
    if not files:
        parser.error("Expected at least one <experiment>/history.csv")
    columns = min(4, len(files))
    groups = (len(files) + columns - 1) // columns
    fig, axes = plt.subplots(2 * groups, columns, figsize=(4 * columns, 6 * groups),
                             squeeze=False, layout="constrained")
    all_ious = []
    for index, path in enumerate(files):
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(r["epoch"]) for r in rows]
        group, col = divmod(index, columns)
        losses, scores = axes[2 * group : 2 * group + 2, col]
        losses.set_title(path.parent.name)
        for key, color, label in [("train_loss", "#195b75", "train"),
                                  ("val_loss", "#c26537", "val")]:
            losses.plot(epochs, [float(r[key]) for r in rows], ".-", color=color, label=label)
        losses.legend(frameon=False)
        ious = [float(r["val_iou"]) for r in rows]
        scores.plot(epochs, ious, ".-", color="#247a58")
        best = ious.index(max(ious))
        scores.scatter(epochs[best], ious[best], s=65, facecolor="none", edgecolor="#212121")
        all_ious.extend(ious)
        scores.set_xlabel("Эпоха")
        for ax in (losses, scores):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", alpha=.22)
        if col == 0:
            losses.set_ylabel("Функция потерь")
            scores.set_ylabel("Средний IoU на val")
    low, high = min(all_ious), max(all_ious)
    margin = max(0.015, (high - low) * 0.1)
    for ax in axes[1::2].flat:
        ax.set_ylim(max(0, low - margin), min(1, high + margin))
    for col in range(len(files) - columns * (groups - 1), columns):
        axes[-2, col].set_visible(False)
        axes[-1, col].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
