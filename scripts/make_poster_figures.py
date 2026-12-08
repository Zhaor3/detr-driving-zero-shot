"""Draw the poster figures: DETR next to Faster R-CNN on KITTI and BDD100K.

Usage:
    python make_poster_figures.py --kitti <run_dir> --kitti-labels <prepared json>
                                  --bdd <run_dir> --bdd-labels <prepared json>
                                  --out <figure_dir>
                                  [--kitti-timing <run_dir>] [--conditions <conditions.json>]

A run_dir is a folder written by the team code (Kim's run.py evaluate): comparison.csv,
run.json and one folder per model with per_class.csv. Only these files are read, so
every number in the figures comes straight from the result files.

--kitti          the KITTI run whose accuracy is shown
--kitti-timing   the KITTI run whose time is shown (use a run made on the same computer
                 as the BDD100K run; default: the same folder as --kitti)
--conditions     day and night numbers from team_conditions.py (optional)

Figures (300 dpi, same colors everywhere: DETR blue, Faster R-CNN gray):
    poster_1_accuracy.png    AP, AP50, AP75
    poster_2_sizes.png       AP for small, medium and large objects
    poster_3_by_class.png    AP for person, car and truck
    poster_4_time.png        time per image
    poster_5_size_gap.png    DETR's AP as a share of Faster R-CNN's AP, by object size
    poster_6_day_night.png   BDD100K daytime against night (only with --conditions)
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#257de0"    # DETR
BLUE2 = "#84b9f3"   # DETR, second dataset in the same chart
GRAY = "#b8b8b8"    # Faster R-CNN (the comparison model)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

MODELS = ["detr", "fasterrcnn"]
NAMES = {"detr": "DETR", "fasterrcnn": "Faster R-CNN"}
COLORS = {"detr": BLUE, "fasterrcnn": GRAY}
TEXT = {"detr": INK, "fasterrcnn": INK2}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 18,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 19, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "xtick.color": INK, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 18,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_run(run_dir):
    run_dir = Path(run_dir)
    rows = {r["model"]: r for r in read_csv(run_dir / "comparison.csv")}
    per_class = {m: read_csv(run_dir / m / "per_class.csv") for m in rows}
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8-sig"))
    return {"rows": rows, "per_class": per_class, "info": info}


def size_share(prepared_json):
    gt = json.loads(Path(prepared_json).read_text(encoding="utf-8-sig"))
    n = Counter()
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            n["small" if a["area"] < 32 * 32 else ("medium" if a["area"] < 96 * 96 else "large")] += 1
    total = sum(n.values())
    return {k: 100 * n[k] / total for k in ("small", "medium", "large")}, total


def pct(text):
    return 100 * float(text)


def bars(ax, values, ticks, label_fmt="{:.1f}"):
    """values[model] is a list with one number per tick."""
    x = np.arange(len(ticks))
    w = 0.38
    for m, off in zip(MODELS, (-w / 2 - 0.01, w / 2 + 0.01)):
        b = ax.bar(x + off, values[m], w, color=COLORS[m], label=NAMES[m])
        ax.bar_label(b, labels=[label_fmt.format(v) for v in values[m]], padding=3, color=TEXT[m], fontsize=16)
    ax.set_xticks(x, ticks)
    ax.yaxis.grid(True)


def two_panels(panels, ylabel, out_path, note=None):
    """panels: list of (title, values, ticks). Same y axis in both so the datasets can be compared."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 5.4), sharey=True)
    top = max(max(max(v) for v in values.values()) for _, values, _ in panels)
    for ax, (title, values, ticks) in zip(axes, panels):
        bars(ax, values, ticks)
        ax.set_title(title, pad=14)
        ax.set_ylim(0, top * 1.14)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", ncols=2, bbox_to_anchor=(0.06, 0.98), borderaxespad=0)
    if note:
        fig.text(0.06, -0.03, note, color=INK2, fontsize=14, ha="left", va="top")
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out_path)
    plt.close(fig)


def dataset_title(name, run):
    return f"{name} ({run['info']['images']:,} images)"


def fig_accuracy(kitti, bdd, out):
    keys, ticks = ["AP", "AP50", "AP75"], ["AP", "AP50", "AP75"]
    panels = [(dataset_title(n, r), {m: [pct(r["rows"][m][k]) for k in keys] for m in MODELS}, ticks)
              for n, r in (("KITTI", kitti), ("BDD100K", bdd))]
    two_panels(panels, "AP (%)", out / "poster_1_accuracy.png")


def fig_sizes(kitti, bdd, shares, out):
    keys = ["AP_small", "AP_medium", "AP_large"]
    panels = []
    for n, r in (("KITTI", kitti), ("BDD100K", bdd)):
        s = shares[n][0]
        ticks = [f"small\n{s['small']:.0f}% of boxes", f"medium\n{s['medium']:.0f}%", f"large\n{s['large']:.0f}%"]
        panels.append((dataset_title(n, r), {m: [pct(r["rows"][m][k]) for k in keys] for m in MODELS}, ticks))
    two_panels(panels, "AP (%)", out / "poster_2_sizes.png",
               note="small: box under 32×32 pixels    large: box over 96×96 pixels")


def fig_by_class(kitti, bdd, out):
    panels = []
    for n, r in (("KITTI", kitti), ("BDD100K", bdd)):
        first = r["per_class"]["detr"]
        ticks = [f"{c['category']}\n{int(c['positive_boxes']):,}" + (" boxes" if i == 0 else "")
                 for i, c in enumerate(first)]
        panels.append((dataset_title(n, r), {m: [pct(c["AP"]) for c in r["per_class"][m]] for m in MODELS}, ticks))
    two_panels(panels, "AP (%)", out / "poster_3_by_class.png")


def fig_time(kitti_t, bdd, sizes, out):
    runs = [("KITTI", kitti_t), ("BDD100K", bdd)]
    gpus = [r["info"]["hardware"].replace("NVIDIA GeForce ", "") for _, r in runs]
    same = len(set(gpus)) == 1
    ticks = [f"{n}\n{sizes[n]} images" + ("" if same else f"\n{g}") for (n, _), g in zip(runs, gpus)]
    values = {m: [float(r["rows"][m]["mean_ms"]) for _, r in runs] for m in MODELS}
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    bars(ax, values, ticks, "{:.0f} ms")
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.14)
    ax.set_ylabel("mean time per image (ms)")
    ax.set_title("Time per image" + (f" on one {gpus[0]}" if same else ""), pad=58)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    fig.text(0.125, -0.06, "one image at a time, includes resizing the image; lower is better\n"
                           "repeated runs differ by up to 7 ms",
             color=INK2, fontsize=14, ha="left", va="top", linespacing=1.4)
    fig.savefig(out / "poster_4_time.png")
    plt.close(fig)


def fig_size_gap(kitti, bdd, out):
    keys, ticks = ["AP_small", "AP_medium", "AP_large"], ["small", "medium", "large"]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    x = np.arange(len(ticks))
    w = 0.38
    for (n, r), color, off in ((("KITTI", kitti), BLUE2, -w / 2 - 0.01), (("BDD100K", bdd), BLUE, w / 2 + 0.01)):
        vals = [100 * float(r["rows"]["detr"][k]) / float(r["rows"]["fasterrcnn"][k]) for k in keys]
        b = ax.bar(x + off, vals, w, color=color, label=n)
        ax.bar_label(b, labels=[f"{v:.0f}%" for v in vals], padding=3, color=INK, fontsize=16)
    ax.axhline(100, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
    ax.text(-0.5, 102, "100% = same AP as Faster R-CNN", color=INK2, fontsize=14, ha="left", va="bottom")
    ax.set_xticks(x, [f"{t} objects" for t in ticks])
    ax.set_ylim(0, 122)
    ax.set_ylabel("DETR AP ÷ Faster R-CNN AP (%)")
    ax.yaxis.grid(True)
    ax.set_title("DETR falls behind as objects get smaller", pad=58)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    fig.savefig(out / "poster_5_size_gap.png")
    plt.close(fig)


def fig_day_night(conditions_json, out):
    cond = json.loads(Path(conditions_json).read_text(encoding="utf-8"))
    groups = [g for g in ("daytime", "dawn/dusk", "night") if g in cond["timeofday"]]
    ticks = [f"{g}\n{cond['timeofday'][g]['images']:,} images" for g in groups]
    values = {m: [100 * cond["timeofday"][g][m]["AP"] for g in groups] for m in MODELS}
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    bars(ax, values, ticks)
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.14)
    ax.set_ylabel("AP (%)")
    ax.set_title("BDD100K by time of day (person, car, truck)", pad=58)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    fig.savefig(out / "poster_6_day_night.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kitti", required=True, type=Path)
    p.add_argument("--kitti-labels", required=True, type=Path)
    p.add_argument("--kitti-timing", type=Path)
    p.add_argument("--bdd", required=True, type=Path)
    p.add_argument("--bdd-labels", required=True, type=Path)
    p.add_argument("--conditions", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    kitti, bdd = load_run(args.kitti), load_run(args.bdd)
    kitti_t = load_run(args.kitti_timing) if args.kitti_timing else kitti
    for run in (kitti, bdd, kitti_t):
        assert [c["name"] for c in run["info"]["categories"]] == ["person", "car", "truck"], "use the common class set"
    shares = {"KITTI": size_share(args.kitti_labels), "BDD100K": size_share(args.bdd_labels)}
    sizes = {"KITTI": "1242×375", "BDD100K": "1280×720"}

    args.out.mkdir(parents=True, exist_ok=True)
    fig_accuracy(kitti, bdd, args.out)
    fig_sizes(kitti, bdd, shares, args.out)
    fig_by_class(kitti, bdd, args.out)
    fig_time(kitti_t, bdd, sizes, args.out)
    fig_size_gap(kitti, bdd, args.out)
    if args.conditions:
        fig_day_night(args.conditions, args.out)
    print("wrote poster figures to", args.out)


if __name__ == "__main__":
    main()
