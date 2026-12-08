"""Draw one example image for the poster: labels, DETR and Faster R-CNN side by side.

Usage:
    python make_poster_example.py <run_dir> <prepared_json> <image_dir> <out_png>
                                  [--layout row|column] [--min-labels 10] [--min-small 4]
                                  [--image FILE_NAME] [--title "BDD100K"]

<run_dir> is a folder written by the team code (Kim's run.py evaluate) that still has
detr/predictions.json and fasterrcnn/predictions.json.

A label counts as "found" when the model has a box of the same class with a score of at
least 0.5 that overlaps the label by IoU 0.5 or more (each box can find one label).
This is only for the picture. The AP numbers do not use a score cut-off.

If --image is not given, the script picks the image itself, so that nobody hand-picks a
flattering or an unfair example: among busy images (at least --min-labels labels, at least
--min-small of them small) it takes the one where the share of labels each model finds is
closest to that model's average share over all busy images.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

SCORE, IOU = 0.5, 0.5
FOUND = "#35d07f"     # label that the model found
MISSED = "#ff3b30"    # label that the model missed
LABEL = "#ffd400"     # labels in the first panel
MODELS = [("detr", "DETR"), ("fasterrcnn", "Faster R-CNN")]

plt.rcParams.update({"font.family": "Arial", "font.size": 18, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (aw * ah + bw * bh - w * h)


def found_flags(labels, dets):
    """labels, dets: lists of (category_id, bbox[, score]). Returns one True/False per label."""
    flags = [False] * len(labels)
    for cat, box, _ in sorted(dets, key=lambda d: -d[2]):
        best, best_i = IOU, -1
        for i, (lcat, lbox) in enumerate(labels):
            if lcat == cat and not flags[i]:
                v = iou(box, lbox)
                if v >= best:
                    best, best_i = v, i
        if best_i >= 0:
            flags[best_i] = True
    return flags


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("image_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--layout", choices=["row", "column"], default="row")
    p.add_argument("--min-labels", type=int, default=10)
    p.add_argument("--min-small", type=int, default=4)
    p.add_argument("--image")
    p.add_argument("--title", default="")
    args = p.parse_args()

    gt = json.loads(args.prepared.read_text(encoding="utf-8-sig"))
    images = {im["id"]: im for im in gt["images"]}
    labels = defaultdict(list)
    small = defaultdict(int)
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            labels[a["image_id"]].append((a["category_id"], a["bbox"]))
            small[a["image_id"]] += a["area"] < 32 * 32
    dets = {}
    for key, _ in MODELS:
        per_image = defaultdict(list)
        for d in json.loads((args.run_dir / key / "predictions.json").read_text(encoding="utf-8")):
            if d["score"] >= SCORE:
                per_image[d["image_id"]].append((d["category_id"], d["bbox"], d["score"]))
        dets[key] = per_image

    if args.image:
        chosen = next(i for i, im in images.items() if Path(im["file_name"]).name == args.image)
    else:
        busy = [i for i in images if len(labels[i]) >= args.min_labels and small[i] >= args.min_small]
        share = {k: {i: sum(found_flags(labels[i], dets[k][i])) / len(labels[i]) for i in busy} for k, _ in MODELS}
        mean = {k: sum(share[k].values()) / len(busy) for k, _ in MODELS}
        chosen = min(busy, key=lambda i: (sum(abs(share[k][i] - mean[k]) for k, _ in MODELS), i))
        print(f"{len(busy)} busy images; average share of labels found: " +
              ", ".join(f"{name} {100 * mean[k]:.0f}%" for k, name in MODELS))

    im = images[chosen]
    picture = Image.open(args.image_dir / im["file_name"]).convert("RGB")
    n = len(labels[chosen])
    print(f"image {im['file_name']}: {n} labels, {small[chosen]} small")

    w, h = picture.size
    if args.layout == "row":
        fig, axes = plt.subplots(1, 3, figsize=(18, 18 / 3 * h / w + 0.9))
    else:
        fig, axes = plt.subplots(3, 1, figsize=(12, 3 * (12 * h / w + 0.75)))
    line = max(1.2, w / 700)

    def show(ax, title):
        ax.imshow(picture)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=18, fontweight="bold", pad=8)

    show(axes[0], f"Labels: {n} objects")
    for _, (x, y, bw, bh) in labels[chosen]:
        axes[0].add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor=LABEL, linewidth=line))
    for ax, (key, name) in zip(axes[1:], MODELS):
        flags = found_flags(labels[chosen], dets[key][chosen])
        show(ax, f"{name}: found {sum(flags)} of {n}")
        for (_, (x, y, bw, bh)), ok in zip(labels[chosen], flags):
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor=FOUND if ok else MISSED, linewidth=line))
        print(f"  {name}: found {sum(flags)} of {n}")
    note = (f"{args.title + ': ' if args.title else ''}image {Path(im['file_name']).stem}.   "
            "green = label found, red = label missed (score at least 0.5, overlap IoU at least 0.5)")
    fig.text(0.125 if args.layout == "row" else 0.13, 0.16 if args.layout == "row" else 0.085, note,
             fontsize=14, color="#666666", ha="left", va="top")
    fig.subplots_adjust(wspace=0.03, hspace=0.12)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
