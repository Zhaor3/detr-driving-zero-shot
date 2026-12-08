"""Draw plain figures from one run of the team code (Kim's run.py evaluate).

Usage:
    python make_team_figures.py <run_dir> <out_dir> --tag bdd_common --what "BDD100K val (person, car, truck)"

<run_dir> is a folder like "Final project - Kim/runs/bdd_full". It has comparison.csv and
one folder per model with per_class.csv. This script only reads those files.

Figures (the tag goes into the file names):
    fig_<tag>_accuracy.png   AP, AP50, AP75 and AP by object size, DETR next to Faster R-CNN
    fig_<tag>_by_class.png   AP for each class, DETR next to Faster R-CNN
    fig_<tag>_time.png       time per image, DETR next to Faster R-CNN
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#257de0"    # DETR
GRAY = "#b8b8b8"    # Faster R-CNN (the comparison model)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

NAMES = {"detr": "DETR", "fasterrcnn": "Faster R-CNN"}
COLORS = {"detr": BLUE, "fasterrcnn": GRAY}
TEXT = {"detr": INK, "fasterrcnn": INK2}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 14,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(text):
    """AP in the csv is 0 to 1, or empty when a class has no boxes of that size."""
    return 100 * float(text) if text not in ("", None) else float("nan")


def grouped_bars(ax, models, values, ticks):
    """values[model] is a list with one number per tick."""
    x = np.arange(len(ticks))
    w = 0.38
    offsets = np.linspace(-(len(models) - 1) / 2, (len(models) - 1) / 2, len(models)) * (w + 0.02)
    top = 0
    for m, off in zip(models, offsets):
        vals = values[m]
        bars = ax.bar(x + off, np.nan_to_num(vals), w, color=COLORS[m], label=NAMES[m])
        ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.1f}" for v in vals],
                     padding=3, color=TEXT[m], fontsize=13)
        top = max(top, np.nanmax(vals))
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, top * 1.18)
    ax.yaxis.grid(True)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", ncols=len(models), bbox_to_anchor=(0, 1.0), borderaxespad=0.2)


def fig_accuracy(rows, out, tag, what):
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    ticks = ["AP", "AP50", "AP75", "AP small", "AP medium", "AP large"]
    models = [r["model"] for r in rows]
    values = {r["model"]: [pct(r[k]) for k in keys] for r in rows}
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    grouped_bars(ax, models, values, ticks)
    ax.set_ylabel("AP (%)")
    ax.set_title(f"Accuracy on {what}", pad=44)
    fig.savefig(out / f"fig_{tag}_accuracy.png")
    plt.close(fig)


def fig_by_class(run_dir, rows, out, tag, what):
    models = [r["model"] for r in rows]
    per_class = {m: read_csv(run_dir / m / "per_class.csv") for m in models}
    first = per_class[models[0]]
    ticks = [f"{r['category']}\n({int(r['positive_boxes']):,})" for r in first]
    values = {m: [pct(r["AP"]) for r in per_class[m]] for m in models}
    fig, ax = plt.subplots(figsize=(max(6.5, 1.25 * len(ticks) + 2.5), 4.8))
    grouped_bars(ax, models, values, ticks)
    ax.set_ylabel("AP (%)")
    ax.set_xlabel("class (number of labeled boxes)")
    ax.set_title(f"AP by class on {what}", pad=44)
    fig.savefig(out / f"fig_{tag}_by_class.png")
    plt.close(fig)


def fig_time(rows, out, tag, what, hardware):
    models = [r["model"] for r in rows][::-1]          # first model on top
    by_model = {r["model"]: r for r in rows}
    mean = [float(by_model[m]["mean_ms"]) for m in models]
    fps = [float(by_model[m]["images_per_second"]) for m in models]
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    bars = ax.barh([NAMES[m] for m in models], mean, 0.55, color=[COLORS[m] for m in models])
    ax.bar_label(bars, labels=[f"{t:.0f} ms  ({f:.1f} images/s)" for t, f in zip(mean, fps)],
                 padding=5, color=INK, fontsize=13)
    ax.set_xlabel("mean time per image (ms), one image at a time")
    ax.set_xlim(0, max(mean) * 1.45)
    ax.xaxis.grid(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=INK)
    title = f"Time per image on {what}"
    if hardware:
        title += f"\n{hardware}"
    ax.set_title(title, pad=12)
    fig.savefig(out / f"fig_{tag}_time.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--tag", required=True, help="short name used in the file names")
    p.add_argument("--what", required=True, help="dataset and classes, used in the titles")
    p.add_argument("--hardware", default="", help="shown under the title of the time figure")
    args = p.parse_args()

    rows = read_csv(args.run_dir / "comparison.csv")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_accuracy(rows, args.out_dir, args.tag, args.what)
    fig_by_class(args.run_dir, rows, args.out_dir, args.tag, args.what)
    fig_time(rows, args.out_dir, args.tag, args.what, args.hardware)
    print("wrote figures with tag", args.tag, "to", args.out_dir)


if __name__ == "__main__":
    main()
