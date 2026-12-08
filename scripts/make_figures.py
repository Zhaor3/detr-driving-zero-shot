"""Draw the figures for the DETR results.

Usage:
    python make_figures.py --results <results.json> --gt <coco_json> --dets <detections.npz>
                           --images <image_dir> --out <figure_dir> [--dataset BDD100K]

Figures:
    fig_accuracy.png    AP numbers next to the paper's COCO numbers
    fig_by_class.png    AP for each class
    fig_sizes.png       how many objects are small / medium / large, and how many DETR finds
    fig_recall_by_size.png  the same in finer size steps (needs --errors)
    fig_conditions.png  AP by time of day and weather (only if the results have them)
    fig_examples.png    four example images: found objects, missed objects, false detections
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

BLUE = "#257de0"    # our run
BLUE2 = "#84b9f3"   # a second number from our run (lighter step of the same blue)
GRAY = "#b8b8b8"    # reference numbers from the paper
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FOUND = "#0aac23"   # ground-truth object that DETR found
MISSED = "#dc3c3d"  # ground-truth object that DETR missed
FALSE = "#f2a600"   # DETR box with no matching object

# DETR (ResNet-50) on COCO val, Table 1 of the paper
COCO_PAPER = {"AP": 42.0, "AP50": 62.4, "AP75": 44.2,
              "AP_small": 20.5, "AP_medium": 45.8, "AP_large": 61.1}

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


def vbars(ax, x, values, width, color, label=None, text_color=INK):
    bars = ax.bar(x, values, width, color=color, label=label)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, color=text_color,
                 fontsize=13)
    return bars


def fig_accuracy(res, out, dataset):
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    names = ["AP", "AP50", "AP75", "AP small", "AP medium", "AP large"]
    ours = [res["overall"][k] for k in keys]
    paper = [COCO_PAPER[k] for k in keys]
    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    vbars(ax, x - w / 2 - 0.01, ours, w, BLUE, f"DETR on {dataset} (our run)")
    vbars(ax, x + w / 2 + 0.01, paper, w, GRAY, "DETR on COCO (paper)", INK2)
    ax.set_xticks(x, names)
    ax.set_ylabel("AP (%)")
    ax.set_ylim(0, max(paper + ours) * 1.18)
    ax.yaxis.grid(True)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.set_title(f"DETR accuracy: {dataset} vs. COCO", pad=44)
    fig.savefig(out / "fig_accuracy.png")
    plt.close(fig)


def fig_by_class(res, out, dataset):
    rows = [(c, r["AP"], res["gt_boxes"][c]["total"]) for c, r in res["per_class"].items()]
    rows.sort(key=lambda r: r[1])
    labels = [f"{c}  ({n:,} box{'es' if n != 1 else ''})" for c, _, n in rows]
    values = [v for _, v, _ in rows]
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.4))
    bars = ax.barh(labels, values, 0.62, color=BLUE)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=4, color=INK, fontsize=13)
    ax.set_xlabel("AP (%)")
    ax.set_xlim(0, max(values) * 1.15)
    ax.xaxis.grid(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=INK)
    ax.set_title(f"DETR on {dataset}: AP by class", pad=12)
    fig.savefig(out / "fig_by_class.png")
    plt.close(fig)


def fig_sizes(res, out, dataset):
    sizes = ["small", "medium", "large"]
    ticks = ["small\n(< 32×32 px)", "medium", "large\n(> 96×96 px)"]
    n = res["gt_boxes"]["all classes"]
    share = [100 * n[s] / n["total"] for s in sizes]
    found = [res["at_score_threshold"][s]["all classes"]["recall"] for s in sizes]
    aps = [res["overall"]["AP_" + s] for s in sizes]
    thr = res["score_threshold"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = [(share, "Share of all objects (%)"),
              (found, f"Objects found (%)\nscore ≥ {thr}, IoU ≥ 0.5"),
              (aps, "AP (%)")]
    for ax, (values, title) in zip(axes, panels):
        bars = ax.bar(ticks, values, 0.6, color=BLUE)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, color=INK)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", colors=INK)
        ax.set_title(title, fontsize=14, fontweight="normal", loc="left", pad=10)
    fig.suptitle(f"DETR on {dataset}: object size", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig_sizes.png")
    plt.close(fig)


def fig_recall_by_size(err, out, dataset):
    rows = err["recall_by_size"]
    ticks = [f"{r['size_px']} px\n{r['share']:.0f}% of objects" for r in rows]
    values = [r["recall"] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(ticks, values, 0.62, color=BLUE)
    ax.bar_label(bars, labels=[f"{v:.0f}%" for v in values], padding=3, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Objects found (%)")
    ax.set_xlabel("Object size (square root of box area)")
    ax.yaxis.grid(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", colors=INK, labelsize=12)
    ax.set_title(f"DETR on {dataset}: objects found, by object size "
                 f"(score ≥ {err['score_threshold']}, IoU ≥ 0.5)", pad=12)
    fig.savefig(out / "fig_recall_by_size.png")
    plt.close(fig)


def fig_conditions(res, out, dataset):
    groups = res.get("groups", {})
    titles = {"timeofday": "Time of day",
              "weather@timeofday=daytime": "Weather (daytime images only)"}
    fields = [f for f in titles if f in groups]
    if not fields:
        return
    n_cls = len(res.get("group_classes", res["classes"]))
    top_cls = res.get("group_top_class")
    fig, axes = plt.subplots(1, len(fields), figsize=(7 * len(fields), 5.2), squeeze=False)
    top = max(max(r["AP"], r.get("AP_top_class") or 0)
              for f in fields for v, r in groups[f].items() if v != "undefined")
    h = 0.36
    for ax, field in zip(axes[0], fields):
        rows = [(v, r) for v, r in groups[field].items() if v != "undefined"]
        rows.sort(key=lambda vr: vr[1]["AP"])
        labels = [f"{v}\n{r['images']:,} images" for v, r in rows]
        y = np.arange(len(rows))
        b1 = ax.barh(y + h / 2 + 0.01, [r["AP"] for _, r in rows], h, color=BLUE,
                     label=f"all {n_cls} classes (mean)")
        ax.bar_label(b1, labels=[f"{r['AP']:.1f}" for _, r in rows], padding=4, color=INK,
                     fontsize=13)
        if top_cls:
            b2 = ax.barh(y - h / 2 - 0.01, [r["AP_top_class"] for _, r in rows], h, color=BLUE2,
                         label=f"{top_cls} only")
            ax.bar_label(b2, labels=[f"{r['AP_top_class']:.1f}" for _, r in rows], padding=4,
                         color=INK, fontsize=13)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, top * 1.18)
        ax.set_xlabel("AP (%)")
        ax.xaxis.grid(True)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", colors=INK, labelsize=13)
        ax.set_title(titles[field], fontsize=14, fontweight="normal", loc="left", pad=10)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"DETR on {dataset}: driving conditions", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig_conditions.png")
    plt.close(fig)


def iou_matrix(a, b):
    """IoU between boxes a (n, 4) and b (m, 4), both as x, y, w, h."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def match_image(gt_boxes, gt_cls, dt_boxes, dt_cls, dt_score):
    """Greedy matching at IoU 0.5, same class. Returns (gt found?, detection correct?)."""
    found = np.zeros(len(gt_boxes), bool)
    correct = np.zeros(len(dt_boxes), bool)
    if len(gt_boxes) and len(dt_boxes):
        iou = iou_matrix(dt_boxes, gt_boxes)
        iou[dt_cls[:, None] != gt_cls[None]] = 0
        for d in np.argsort(-dt_score):
            row = np.where(found, 0, iou[d])
            g = int(row.argmax())
            if row[g] >= 0.5:
                found[g] = True
                correct[d] = True
    return found, correct


def fig_examples(gt_path, det_path, image_dir, out, dataset, thr, pick=None):
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)
    cat_ids = [c["id"] for c in gt["categories"]]
    images = {im["id"]: im for im in gt["images"]}
    gt_by_img = defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    d = np.load(det_path)
    keep = (d["score"] >= thr) & np.isin(d["category_id"], cat_ids)
    ids, boxes, cls, score = d["image_id"][keep], d["bbox"][keep], d["category_id"][keep], d["score"][keep]
    order = np.argsort(ids, kind="stable")
    ids, boxes, cls, score = ids[order], boxes[order], cls[order], score[order]
    starts = np.searchsorted(ids, sorted(images))
    ends = np.searchsorted(ids, sorted(images), side="right")
    span = dict(zip(sorted(images), zip(starts, ends)))

    def result(image_id):
        anns = gt_by_img[image_id]
        gb = np.array([a["bbox"] for a in anns], float).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in anns])
        s, e = span[image_id]
        found, correct = match_image(gb, gc, boxes[s:e], cls[s:e], score[s:e])
        return gb, found, boxes[s:e], correct

    if pick is None:
        # choose the examples automatically: an easy daytime image, a daytime image with
        # many small objects, a night image and a rainy image
        stats = []
        for image_id, im in images.items():
            if image_id not in span:
                continue
            gb, found, db, correct = result(image_id)
            if len(gb) < 8:
                continue
            small = (gb[:, 2] * gb[:, 3]) < 32 ** 2
            stats.append({"id": image_id, "im": im, "n": len(gb), "recall": found.mean(),
                          "small": int(small.sum()), "missed_small": int((small & ~found).sum()),
                          "false": int((~correct).sum())})

        def typical(cond):
            """A typical image of this kind: the one whose recall is the median of the group."""
            c = [s for s in stats if cond(s)]
            c.sort(key=lambda s: (s["recall"], s["n"]))
            return c[len(c) // 2]["id"] if c else None

        pick = [
            ("Daytime, mostly large objects",
             typical(lambda s: s["im"].get("timeofday") == "daytime" and s["small"] <= 2)),
            ("Daytime, many small objects",
             typical(lambda s: s["im"].get("timeofday") == "daytime" and s["small"] >= 15)),
            ("Night",
             typical(lambda s: s["im"].get("timeofday") == "night" and s["n"] >= 12)),
            ("Rain",
             typical(lambda s: s["im"].get("weather") == "rainy" and s["n"] >= 12)),
        ]
        pick = [(t, i) for t, i in pick if i is not None]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6))
    for ax, (title, image_id) in zip(axes.ravel(), pick):
        im = images[image_id]
        gb, found, db, correct = result(image_id)
        ax.imshow(Image.open(Path(image_dir) / im["file_name"]))
        for b in db[~correct]:
            ax.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=FALSE, lw=1.6, ls=":"))
        for b, ok in zip(gb, found):
            ax.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=FOUND if ok else MISSED,
                                   lw=1.8, ls="-" if ok else "--"))
        ax.set_title(f"{title}: found {int(found.sum())} of {len(gb)} objects",
                     fontsize=13, fontweight="normal", loc="left", pad=6)
        ax.set_xlim(0, im["width"])
        ax.set_ylim(im["height"], 0)
        ax.axis("off")
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    handles = [Line2D([], [], color=FOUND, lw=2.2, ls="-", label="object found by DETR"),
               Line2D([], [], color=MISSED, lw=2.2, ls="--", label="object missed"),
               Line2D([], [], color=FALSE, lw=2.2, ls=":", label="DETR box with no labeled object")]
    fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=13,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"DETR on {dataset}: examples (score ≥ {thr}, IoU ≥ 0.5)", x=0.01, ha="left",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.6)
    fig.savefig(out / "fig_examples.png", dpi=150)
    plt.close(fig)
    return [(t, images[i]["file_name"]) for t, i in pick]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="BDD100K")
    p.add_argument("--errors", default=None, help="errors.json from analyze_errors.py")
    args = p.parse_args()

    with open(args.results, encoding="utf-8") as f:
        res = json.load(f)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.errors:
        with open(args.errors, encoding="utf-8") as f:
            fig_recall_by_size(json.load(f), out, args.dataset)
    fig_accuracy(res, out, args.dataset)
    fig_by_class(res, out, args.dataset)
    fig_sizes(res, out, args.dataset)
    fig_conditions(res, out, args.dataset)
    picked = fig_examples(args.gt, args.dets, args.images, out, args.dataset,
                          res["score_threshold"])
    for title, name in picked:
        print(f"example: {title}: {name}")
    print("figures written to", out)


if __name__ == "__main__":
    main()
