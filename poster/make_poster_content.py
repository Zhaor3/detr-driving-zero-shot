"""Make everything the poster needs from the result files: charts, example pictures and the text.

Usage:
    python make_poster_content.py <final_project_dir> [--skip-examples]

Reads (nothing else):
    team_drive/char_kitti/Char                  KITTI accuracy (Char's run)
    Final project - Kim/runs/kitti_full         KITTI time and predictions (same computer as BDD100K)
    Final project - Kim/runs/bdd_full           BDD100K, person / car / truck
    Final project - Kim/runs/bdd_more_full      BDD100K, 8 classes
    Final project - Kim/runs/bdd_timing_check   one more timing run
    Final project - Kim/prepared/*.json         the label files the runs were scored against
    results/bdd100k_team/conditions.json        day and night scores

Writes into <final_project_dir>/poster:
    assets/chart_*.png, assets/example_*.png    figures, drawn at the size they have on the poster
    poster_spec.json                            all text, tables and figure positions

build_poster.ps1 then turns poster_spec.json into the PowerPoint file.
--skip-examples keeps the example pictures that are already there (reading the predictions is slow).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

# Chart colors. Checked with the palette validator (color-blind safe, both visible on white).
BLUE = "#2F65A7"    # DETR
GOLD = "#E0A800"    # Faster R-CNN
INK = "#1a1a1a"
INK2 = "#555555"
GRID = "#e2e2e2"
AXIS = "#b5b5b5"
FOUND = "#35d07f"
MISSED = "#ff3b30"

MODELS = ["detr", "fasterrcnn"]
NAMES = {"detr": "DETR", "fasterrcnn": "Faster R-CNN"}
COLORS = {"detr": BLUE, "fasterrcnn": GOLD}
COCO_PUBLISHED = {"detr": 42.0, "fasterrcnn": 46.7}   # from the model pages, 80 classes, not measured by us

INNER_IN = 14.8        # width of the text and figure area inside a poster column, in inches
SPLIT = 0.5            # share of that width for a chart that has text next to it
BODY_PT = 27           # size of the body text

plt.rcParams.update({
    "font.family": "Arial", "font.size": 24,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 27, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1.2,
    "xtick.color": INK, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.labelsize": 24, "ytick.labelsize": 21, "axes.labelsize": 23,
    "legend.frameon": False, "legend.fontsize": 24,
    "savefig.dpi": 220, "savefig.facecolor": "white",
})


# ---------------------------------------------------------------- reading the result files
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_run(run_dir):
    run_dir = Path(run_dir)
    rows = {r["model"]: r for r in read_csv(run_dir / "comparison.csv")}
    per_class = {m: read_csv(run_dir / m / "per_class.csv") for m in rows}
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8-sig"))
    return {"rows": rows, "per_class": per_class, "info": info, "dir": run_dir}


def size_counts(prepared_json):
    gt = json.loads(Path(prepared_json).read_text(encoding="utf-8-sig"))
    n = Counter()
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            n["small" if a["area"] < 32 * 32 else ("medium" if a["area"] < 96 * 96 else "large")] += 1
    total = sum(n.values())
    return {k: 100 * n[k] / total for k in ("small", "medium", "large")}, total


def ap(run, model, key="AP"):
    return 100 * float(run["rows"][model][key])


def ms(run, model):
    return float(run["rows"][model]["mean_ms"])


# ---------------------------------------------------------------- charts
def bars(ax, values, ticks, fmt="{:.1f}"):
    x = np.arange(len(ticks))
    w = 0.37
    for m, off in zip(MODELS, (-w / 2 - 0.012, w / 2 + 0.012)):
        b = ax.bar(x + off, values[m], w, color=COLORS[m], label=NAMES[m])
        ax.bar_label(b, labels=[fmt.format(v) for v in values[m]], padding=4, color=INK, fontsize=22)
    ax.set_xticks(x, ticks)
    ax.yaxis.grid(True)


def two_panels(panels, ylabel, out_path, height):
    fig, axes = plt.subplots(1, 2, figsize=(INNER_IN, height), sharey=True, layout="constrained")
    top = max(max(max(v) for v in values.values()) for _, values, _ in panels)
    for ax, (title, values, ticks) in zip(axes, panels):
        bars(ax, values, ticks)
        ax.set_title(title, pad=12)
        ax.set_ylim(0, top * 1.15)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out_path)
    plt.close(fig)


def one_panel(values, ticks, ylabel, out_path, fmt="{:.1f}", width=INNER_IN * SPLIT, height=6.2):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    bars(ax, values, ticks, fmt)
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.15)
    ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2, handlelength=1.2, columnspacing=1.2)
    fig.savefig(out_path)
    plt.close(fig)


def make_charts(kitti, kitti_t, bdd, shares, cond, out):
    keys = ["AP_small", "AP_medium", "AP_large"]
    panels = []
    for name, run in (("KITTI", kitti), ("BDD100K", bdd)):
        s = shares[name][0]
        ticks = [f"small\n{s['small']:.0f}% of boxes", f"medium\n{s['medium']:.0f}%", f"large\n{s['large']:.0f}%"]
        panels.append((name, {m: [ap(run, m, k) for k in keys] for m in MODELS}, ticks))
    two_panels(panels, "AP (%)", out / "chart_sizes.png", 6.6)

    panels = []
    for name, run in (("KITTI", kitti), ("BDD100K", bdd)):
        first = run["per_class"]["detr"]
        ticks = [f"{c['category']}\n{int(c['positive_boxes']):,}" + (" boxes" if i == 0 else "") for i, c in enumerate(first)]
        panels.append((name, {m: [100 * float(c["AP"]) for c in run["per_class"][m]] for m in MODELS}, ticks))
    two_panels(panels, "AP (%)", out / "chart_classes.png", 5.6)

    one_panel({m: [ms(kitti_t, m), ms(bdd, m)] for m in MODELS}, ["KITTI\n1242×375", "BDD100K\n1280×720"],
              "time per image (ms)", out / "chart_time.png", "{:.0f} ms")

    groups = [g for g in ("daytime", "dawn/dusk", "night") if g in cond["timeofday"]]
    one_panel({m: [100 * cond["timeofday"][g][m]["AP"] for g in groups] for m in MODELS},
              [g.replace("dawn/dusk", "dawn / dusk") for g in groups], "AP (%)", out / "chart_day_night.png")


# ---------------------------------------------------------------- example pictures
SCORE, IOU = 0.5, 0.5


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (aw * ah + bw * bh - w * h)


def found_flags(labels, dets):
    """A label is found when a box of the same class with score >= 0.5 overlaps it by IoU >= 0.5."""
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


def make_example(run_dir, prepared, image_dir, out_png, min_labels, min_small):
    """Same automatic choice as scripts/make_poster_example.py: the busy image whose share of found
    labels is closest to each model's average over all busy images. Nobody picks it by hand."""
    gt = json.loads(Path(prepared).read_text(encoding="utf-8-sig"))
    images = {im["id"]: im for im in gt["images"]}
    labels, small = defaultdict(list), defaultdict(int)
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            labels[a["image_id"]].append((a["category_id"], a["bbox"]))
            small[a["image_id"]] += a["area"] < 32 * 32
    dets = {}
    for m in MODELS:
        per_image = defaultdict(list)
        for d in json.loads((Path(run_dir) / m / "predictions.json").read_text(encoding="utf-8")):
            if d["score"] >= SCORE:
                per_image[d["image_id"]].append((d["category_id"], d["bbox"], d["score"]))
        dets[m] = per_image
    busy = [i for i in images if len(labels[i]) >= min_labels and small[i] >= min_small]
    share = {m: {i: sum(found_flags(labels[i], dets[m][i])) / len(labels[i]) for i in busy} for m in MODELS}
    mean = {m: sum(share[m].values()) / len(busy) for m in MODELS}
    chosen = min(busy, key=lambda i: (sum(abs(share[m][i] - mean[m]) for m in MODELS), i))

    im = images[chosen]
    picture = Image.open(Path(image_dir) / im["file_name"]).convert("RGB")
    w, h = picture.size
    n = len(labels[chosen])
    gap, title_in = 0.25, 0.62
    panel_w = (INNER_IN - gap) / 2
    panel_h = panel_w * h / w
    fig_h = panel_h + title_in
    fig = plt.figure(figsize=(INNER_IN, fig_h))
    found = {}
    for k, m in enumerate(MODELS):
        ax = fig.add_axes([k * (panel_w + gap) / INNER_IN, 0, panel_w / INNER_IN, panel_h / fig_h])
        ax.imshow(picture)
        ax.set_axis_off()
        flags = found_flags(labels[chosen], dets[m][chosen])
        found[m] = sum(flags)
        for (_, (x, y, bw, bh)), ok in zip(labels[chosen], flags):
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor=FOUND if ok else MISSED, linewidth=2.6))
        fig.text(k * (panel_w + gap) / INNER_IN, (panel_h + 0.16) / fig_h, f"{NAMES[m]}: found {found[m]} of {n} labeled objects",
                 fontsize=23, fontweight="bold", ha="left", va="bottom")
    fig.savefig(out_png)
    plt.close(fig)
    return {"image": Path(im["file_name"]).stem, "labels": n, "found": found, "busy_images": len(busy),
            "average_found_percent": {m: round(100 * mean[m]) for m in MODELS}}


# ---------------------------------------------------------------- poster text
def picture(path, root):
    with Image.open(path) as im:
        w, h = im.size
    return {"path": str(Path(path).relative_to(root)).replace("\\", "/"), "aspect": w / h}


def build_spec(root, poster, kitti, kitti_t, bdd, bdd8, bdd_t, shares, cond, examples):
    def f(x):
        return f"{x:.1f}"

    k, b = kitti, bdd
    gap_k = ap(k, "fasterrcnn") - ap(k, "detr")
    gap_b = ap(b, "fasterrcnn") - ap(b, "detr")
    ratio = {n: {s: 100 * ap(r, "detr", f"AP_{s}") / ap(r, "fasterrcnn", f"AP_{s}") for s in ("small", "medium", "large")}
             for n, r in (("KITTI", k), ("BDD100K", b))}
    timing_runs = [kitti_t, bdd, bdd8, bdd_t]
    gpus = {r["info"]["hardware"] for r in timing_runs}
    assert len(gpus) == 1, "timing runs must come from one computer"
    gpu = gpus.pop().replace("NVIDIA GeForce ", "NVIDIA ")
    t = {m: [ms(r, m) for r in timing_runs] for m in MODELS}
    speedup = [fr / d for d, fr in zip(t["detr"], t["fasterrcnn"])]
    same_images = [bdd, bdd8, bdd_t]      # three runs over BDD100K images, so the same work for the models
    spread = max(max(ms(r, m) for r in same_images) - min(ms(r, m) for r in same_images) for m in MODELS)
    day, night = cond["timeofday"]["daytime"], cond["timeofday"]["night"]
    n_images = sum(g["images"] for g in cond["timeofday"].values())
    night_share = 100 * night["images"] / n_images
    drop = {m: 100 * (day[m]["AP"] - night[m]["AP"]) for m in MODELS}
    drop_rel = {m: 100 * (1 - night[m]["AP"] / day[m]["AP"]) for m in MODELS}
    sk, sb = shares["KITTI"], shares["BDD100K"]
    dims = {"KITTI": "1242 × 375", "BDD100K": "1280 × 720"}

    def acc_row(dataset, run, model):
        keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
        other = "fasterrcnn" if model == "detr" else "detr"
        cells = [("**" + f(ap(run, model, key)) + "**") if ap(run, model, key) > ap(run, other, key) else f(ap(run, model, key))
                 for key in keys]
        return [f"**{dataset}**" if model == "detr" else "", NAMES[model]] + cells

    col1 = [
        {"type": "header", "text": "1  Motivation"},
        {"type": "bullets", "items": [
            "DETR [1] treats object detection as set prediction with a transformer. It needs no anchor boxes and "
            "no non-maximum suppression (NMS).",
            "The DETR paper tests on COCO only. Driving scenes are different: many small, far-away objects, "
            "night scenes and bad weather.",
            "**Question:** how well does the original DETR work on driving data without any retraining, "
            "compared with a standard CNN detector?",
            "We measure three things on two driving datasets: **detection accuracy**, **inference time** and "
            "**accuracy by object size**.",
        ]},
        {"type": "header", "text": "2  Approach"},
        {"type": "diagram", "height": 3.7, "size": 25, "boxes": [
            {"x": 0.00, "w": 0.20, "y": 0.95, "h": 1.8, "text": "**Driving image**\rKITTI or BDD100K", "style": "plain"},
            {"x": 0.27, "w": 0.29, "y": 0.00, "h": 1.5, "text": "**DETR**\rResNet-50 + transformer", "style": "detr"},
            {"x": 0.27, "w": 0.29, "y": 2.20, "h": 1.5, "text": "**Faster R-CNN**\rResNet-50-FPN (v2)", "style": "frcnn"},
            {"x": 0.63, "w": 0.16, "y": 0.95, "h": 1.8, "text": "Keep person, car, truck", "style": "plain"},
            {"x": 0.86, "w": 0.14, "y": 0.95, "h": 1.8, "text": "AP and time per image", "style": "plain"},
        ], "arrows": [
            [0.20, 1.55, 0.27, 0.75], [0.20, 2.15, 0.27, 2.95],
            [0.56, 0.75, 0.63, 1.55], [0.56, 2.95, 0.63, 2.15], [0.79, 1.85, 0.86, 1.85],
        ]},
        {"type": "bullets", "items": [
            "**Zero-shot:** both models use their public COCO weights. Nothing is trained on driving data. "
            "The same code and settings run on both datasets.",
            "**Baseline:** Faster R-CNN [2] with a ResNet-50-FPN backbone (torchvision v2 weights).",
            "**Classes:** person, car and truck, the classes that COCO, KITTI and BDD100K all label. Unclear regions "
            "(KITTI “DontCare”, BDD100K “rider”) are ignored.",
            "**Accuracy:** COCO metrics [5]. AP is averaged over IoU 0.50 to 0.95. Small objects are under "
            "32 × 32 pixels, large objects are over 96 × 96 pixels.",
            f"**Time:** one image at a time on one {gpu}, from resizing the image to the final boxes, "
            f"after {kitti_t['info']['warmup_per_model']} warm-up images.",
        ]},
        {"type": "header", "text": "3  Datasets"},
        {"type": "table", "size": 26, "widths": [0.30, 0.35, 0.35], "align": ["left", "left", "left"], "rows": [
            ["", "KITTI [3]", "BDD100K [4]"],
            ["**Images used**", f"{k['info']['images']:,} validation images", f"{b['info']['images']:,} validation images"],
            ["**Image size**", dims["KITTI"], dims["BDD100K"]],
            ["**Scenes**", "daytime", "day and night, rain, snow"],
            ["**Scored boxes**", f"{sk[1]:,}", f"{sb[1]:,}"],
            ["**Small / medium / large**", f"{sk[0]['small']:.0f}% / {sk[0]['medium']:.0f}% / {sk[0]['large']:.0f}%",
             f"**{sb[0]['small']:.0f}%** / {sb[0]['medium']:.0f}% / {sb[0]['large']:.0f}%"],
        ]},
        {"type": "header", "text": "4  Detection accuracy"},
        {"type": "table", "size": 27, "widths": [0.15, 0.21, 0.10, 0.10, 0.10, 0.11, 0.12, 0.11],
         "align": ["left", "left"] + ["center"] * 6, "rows": [
            ["Dataset", "Model", "AP", "AP50", "AP75", "AP\rsmall", "AP\rmedium", "AP\rlarge"],
            acc_row("KITTI", k, "detr"), acc_row("KITTI", k, "fasterrcnn"),
            acc_row("BDD100K", b, "detr"), acc_row("BDD100K", b, "fasterrcnn"),
        ]},
        {"type": "text", "text": "AP in %, classes person, car and truck. Bold = better model on that dataset.",
         "size": 22, "color": "gray"},
        {"type": "bullets", "items": [
            f"Faster R-CNN is more accurate on both datasets: by about **{gap_k:.0f} AP on KITTI** and "
            f"**{gap_b:.0f} AP on BDD100K**.",
            f"Both models are far below their published COCO scores ({COCO_PUBLISHED['detr']:.1f} and "
            f"{COCO_PUBLISHED['fasterrcnn']:.1f} AP over 80 classes). Driving data is harder for both.",
            f"With all 8 classes that BDD100K shares with COCO, the order stays the same: "
            f"{f(ap(bdd8, 'detr'))} against {f(ap(bdd8, 'fasterrcnn'))} AP.",
        ]},
    ]

    col2 = [
        {"type": "header", "text": "5  Accuracy by object size"},
        {"type": "image", **picture(poster / "assets" / "chart_sizes.png", poster)},
        {"type": "bullets", "items": [
            f"**Large objects:** DETR is close to Faster R-CNN. It reaches {ratio['KITTI']['large']:.0f}% of its AP on "
            f"KITTI and {ratio['BDD100K']['large']:.0f}% on BDD100K.",
            f"**Small objects:** DETR falls far behind. It reaches {ratio['KITTI']['small']:.0f}% on KITTI and only "
            f"{ratio['BDD100K']['small']:.0f}% on BDD100K ({f(ap(b, 'detr', 'AP_small'))} against "
            f"{f(ap(b, 'fasterrcnn', 'AP_small'))} AP).",
            f"BDD100K has far more small objects ({sb[0]['small']:.0f}% of boxes, KITTI {sk[0]['small']:.0f}%). "
            "This explains most of the larger gap on BDD100K.",
            "Likely reason: DETR predicts from one coarse feature map, while Faster R-CNN uses a feature pyramid. "
            "The DETR paper reports the same weakness on COCO.",
        ]},
        {"type": "header", "text": "6  Inference time"},
        {"type": "split", "frac": SPLIT, "image": picture(poster / "assets" / "chart_time.png", poster), "size": BODY_PT, "items": [
            f"**DETR:** {min(t['detr']):.0f} to {max(t['detr']):.0f} ms per image, about "
            f"{1000 / max(t['detr']):.0f} to {1000 / min(t['detr']):.0f} images per second.",
            f"**Faster R-CNN:** {min(t['fasterrcnn']):.0f} to {max(t['fasterrcnn']):.0f} ms, about "
            f"{1000 / np.mean(t['fasterrcnn']):.0f} images per second.",
            f"DETR is **{min(speedup):.1f} to {max(speedup):.1f} times faster** in all {len(timing_runs)} runs.",
            f"Repeated runs on the same images differ by up to {spread:.0f} ms.",
        ]},
        {"type": "text", "size": 22, "color": "gray",
         "text": "This Faster R-CNN is the heavier torchvision v2 model, so the speed result holds for these two "
                 "models, not for every CNN detector."},
        {"type": "header", "text": "7  Day and night (BDD100K)"},
        {"type": "split", "frac": SPLIT, "image": picture(poster / "assets" / "chart_day_night.png", poster), "size": BODY_PT, "items": [
            f"Both models lose about {min(drop.values()):.0f} to {max(drop.values()):.0f} AP at night.",
            f"DETR loses **{drop_rel['detr']:.0f}%** of its daytime AP, Faster R-CNN **{drop_rel['fasterrcnn']:.0f}%**.",
            f"Small objects at night: {f(100 * night['detr']['AP_small'])} AP for DETR, "
            f"{f(100 * night['fasterrcnn']['AP_small'])} AP for Faster R-CNN.",
            f"{night_share:.0f}% of the BDD100K images are night scenes. KITTI has none, so this is measured on "
            "BDD100K only.",
        ]},
    ]

    col3 = [{"type": "header", "text": "8  Examples"}]
    for name in ("KITTI", "BDD100K"):
        e = examples[name]
        col3.append({"type": "text", "text": f"**{name}**, image {e['image']}", "size": 24})
        col3.append({"type": "image", **picture(poster / "assets" / f"example_{name.lower()}.png", poster)})
    col3 += [
        {"type": "text", "size": 22, "color": "gray",
         "text": "Green = labeled object found, red = missed (same class, score at least 0.5, IoU at least 0.5). "
                 "A script picked both images as typical busy scenes."},
        {"type": "bullets", "items": [
            "The missed objects are small and far away, or hidden behind other cars.",
        ]},
        {"type": "header", "text": "9  Strengths and limitations of DETR"},
        {"type": "subhead", "text": "Strengths"},
        {"type": "bullets", "items": [
            "Simple pipeline: no anchors and no NMS. One forward pass gives the final boxes.",
            "About twice as fast as the Faster R-CNN baseline on the same GPU.",
            f"Large, close objects are detected nearly as well as by Faster R-CNN "
            f"({ratio['KITTI']['large']:.0f}% of its AP on KITTI, {ratio['BDD100K']['large']:.0f}% on BDD100K).",
        ]},
        {"type": "subhead", "text": "Limitations"},
        {"type": "bullets", "items": [
            "Small, far-away objects are often missed, and driving scenes are full of them.",
            "The gap to Faster R-CNN is larger on the harder dataset (BDD100K), and DETR loses more of its "
            "accuracy at night.",
            f"Without training on driving data the accuracy is low for both models (best AP {f(ap(b, 'fasterrcnn'))}).",
        ]},
        {"type": "header", "text": "10  Conclusion and next steps"},
        {"type": "bullets", "items": [
            "Out of the box, DETR is **faster but less accurate** than Faster R-CNN on driving data. "
            "The gap comes mainly from **small objects**.",
            "Far-away objects matter for self-driving, so the original DETR needs more work before use on the road.",
            "Next steps: fine-tune DETR on driving data, test multi-scale versions such as DETR-DC5 and "
            "Deformable DETR [6], and score more classes.",
        ]},
        {"type": "header", "text": "References"},
        {"type": "text", "size": 22, "paragraphs": [
            "[1] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, S. Zagoruyko. End-to-End Object Detection "
            "with Transformers. ECCV 2020.",
            "[2] S. Ren, K. He, R. Girshick, J. Sun. Faster R-CNN: Towards Real-Time Object Detection with Region "
            "Proposal Networks. NeurIPS 2015.",
            "[3] A. Geiger, P. Lenz, R. Urtasun. Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite. "
            "CVPR 2012.",
            "[4] F. Yu, H. Chen, X. Wang, W. Xian, Y. Chen, F. Liu, V. Madhavan, T. Darrell. BDD100K: A Diverse Driving "
            "Dataset for Heterogeneous Multitask Learning. CVPR 2020.",
            "[5] T.-Y. Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.",
            "[6] X. Zhu, W. Su, L. Lu, B. Li, X. Wang, J. Dai. Deformable DETR: Deformable Transformers for End-to-End "
            "Object Detection. ICLR 2021.",
        ]},
    ]

    return {
        "page": {"w": 48, "h": 36},
        "font": "Arial",
        "colors": {"navy": "00274C", "maize": "FFCB05", "ink": "1A1A1A", "gray": "555555", "rule": "C9CED6",
                   "detr": BLUE[1:], "frcnn": GOLD[1:], "white": "FFFFFF", "footer": "F1F2F4"},
        "banner": {"h": 4.0,
                   "title": "Zero-Shot Evaluation of DETR on KITTI and BDD100K",
                   "authors": "Chichung (Kim) Yiu,  Zhaorui Zhang,  Ruoxiang Zhao",
                   "affil": "University of Michigan   |   ROB 535: Self-Driving Cars: Perception and Control, Fall 2026",
                   "logo": {"path": "assets/um_logo.png", "aspect": 632 / 671}},
        "footer": {"h": 1.05, "text": "ROB 535 / NA 565 final project   |   DETR: End-to-End Object Detection with "
                                      "Transformers, tested on two driving datasets that are not in the paper",
                   "logo": {"path": "assets/m_robotics.png", "aspect": 413 / 85}},
        "body": {"top": 4.6, "margin": 0.7, "gutter": 0.6, "pad": 0.16, "size": BODY_PT, "header_size": 40},
        "columns": [col1, col2, col3],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--skip-examples", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    kim = root / "Final project - Kim"
    poster = root / "poster"
    assets = poster / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    kitti = load_run(root / "team_drive" / "char_kitti" / "Char")
    kitti_t = load_run(kim / "runs" / "kitti_full")
    bdd = load_run(kim / "runs" / "bdd_full")
    bdd8 = load_run(kim / "runs" / "bdd_more_full")
    bdd_t = load_run(kim / "runs" / "bdd_timing_check")
    for run in (kitti, kitti_t, bdd):
        assert [c["name"] for c in run["info"]["categories"]] == ["person", "car", "truck"]
    shares = {"KITTI": size_counts(kim / "prepared" / "kitti_val.json"), "BDD100K": size_counts(kim / "prepared" / "bdd_val.json")}
    cond = json.loads((root / "results" / "bdd100k_team" / "conditions.json").read_text(encoding="utf-8"))

    make_charts(kitti, kitti_t, bdd, shares, cond, assets)
    print("charts written")

    note = assets / "examples.json"
    if args.skip_examples and note.is_file():
        examples = json.loads(note.read_text(encoding="utf-8"))
    else:
        examples = {
            "KITTI": make_example(kim / "runs" / "kitti_full", kim / "prepared" / "kitti_val.json",
                                  root / "data" / "kitti" / "training" / "image_2", assets / "example_kitti.png", 8, 3),
            "BDD100K": make_example(kim / "runs" / "bdd_full", kim / "prepared" / "bdd_val.json",
                                    root / "data" / "bdd100k" / "val" / "images", assets / "example_bdd100k.png", 10, 4),
        }
        note.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    print("examples:", json.dumps(examples))

    spec = build_spec(root, poster, kitti, kitti_t, bdd, bdd8, bdd_t, shares, cond, examples)
    (poster / "poster_spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=True), encoding="utf-8")
    print("wrote", poster / "poster_spec.json")


if __name__ == "__main__":
    main()
