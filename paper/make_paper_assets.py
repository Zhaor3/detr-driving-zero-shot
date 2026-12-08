"""Make the tables, the numbers and the figures of the report from the result files.

Usage:
    python make_paper_assets.py <final_project_dir> [--skip-examples]

Reads (nothing else):
    team_drive/char_kitti/Char                  KITTI accuracy (Char's run)
    Final project - Kim/runs/kitti_full         KITTI time and predictions (same computer as BDD100K)
    Final project - Kim/runs/bdd_full           BDD100K, person / car / truck
    Final project - Kim/runs/bdd_more_full      BDD100K, 8 classes
    Final project - Kim/runs/bdd_timing_check   one more timing run
    Final project - Kim/prepared/*.json         the label files the runs were scored against
    results/bdd100k_team/conditions.json        day and night scores (team code)
    results/team_check/time_stages.json         where the time per image goes
    results/team_check/kitti_cyclist_check.json KITTI scored again with cyclists ignored
    results/bdd100k/errors.json, extra_checks.json, results.json   DETR-only analysis of BDD100K
    poster/assets/examples.json                 which two example images the poster script picked

Writes into <final_project_dir>/paper:
    generated/numbers.tex       every number used in the text, as a LaTeX command
    generated/table_*.tex       the tables
    generated/examples.json     the boxes of the two example images (so --skip-examples is fast)
    generated/failure_examples.json   the two failure cases of DETR that fig_failures shows
    figures/fig_*.pdf           the figures, drawn at the size they have in the paper

main.tex only uses these files, so no result number is typed by hand.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

COL_IN = 3.45        # width of one text column in the IEEE conference template, in inches
PAGE_IN = 7.1        # width of both columns together
BLUE = "#2F65A7"     # DETR (same two colors as the poster, checked with the palette validator)
GOLD = "#E0A800"     # Faster R-CNN
INK = "#1a1a1a"
INK2 = "#444444"
GRID = "#dddddd"
FOUND = "#35d07f"
MISSED = "#ff3b30"
COLORS = {"detr": BLUE, "fasterrcnn": GOLD}
MODELS = ["detr", "fasterrcnn"]
NAMES = {"detr": "DETR", "fasterrcnn": "Faster R-CNN"}
COCO_PUBLISHED = {"detr": 42.0, "fasterrcnn": 46.7}   # from the model providers, 80 classes, not measured by us
KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]


def paper_style():
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8, "mathtext.fontset": "stix",
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 3,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.color": INK, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7, "axes.labelsize": 8,
        "legend.frameon": False, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.facecolor": "white", "savefig.pad_inches": 0.01,
    })


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def num(x):
    return f"{x:,}"


def f1(x):
    return f"{x:.1f}"


def f0(x):
    return f"{x:.0f}"


# ---------------------------------------------------------------- figures
def fig_sizes(pc, kitti, bdd, shares, out):
    keys = ["AP_small", "AP_medium", "AP_large"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_IN, 1.72), sharey=True, layout="constrained")
    top = 0
    for ax, (name, run) in zip(axes, (("KITTI", kitti), ("BDD100K", bdd))):
        s = shares[name][0]
        x = np.arange(3)
        w = 0.38
        for m, off in zip(MODELS, (-w / 2, w / 2)):
            vals = [pc.ap(run, m, k) for k in keys]
            b = ax.bar(x + off, vals, w - 0.03, color=COLORS[m], label=NAMES[m])
            ax.bar_label(b, labels=[f1(v) for v in vals], padding=1.2, fontsize=6.3, color=INK)
            top = max(top, max(vals))
        ax.set_xticks(x, [f"small\n{s['small']:.0f}%", f"medium\n{s['medium']:.0f}%", f"large\n{s['large']:.0f}%"])
        ax.set_title(name)
        ax.yaxis.grid(True)
    axes[0].set_ylim(0, top * 1.13)
    axes[0].set_ylabel("AP (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2, handlelength=1.0, columnspacing=1.2,
               borderaxespad=0.1)
    fig.savefig(out / "fig_sizes.pdf")
    plt.close(fig)


def fig_recall(bins, out):
    fig, ax = plt.subplots(figsize=(COL_IN, 1.42), layout="constrained")
    x = np.arange(len(bins))
    vals = [b["recall"] for b in bins]
    bars = ax.bar(x, vals, 0.7, color=BLUE)
    ax.bar_label(bars, labels=[f0(v) for v in vals], padding=1.2, fontsize=6.5, color=INK)
    names = [b["size_px"].replace("-", "–").replace("< ", "<").replace("> ", ">") for b in bins]
    ax.set_xticks(x, [f"{n}\n{b['share']:.0f}%" for n, b in zip(names, bins)])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True)
    ax.set_ylabel("objects found (%)")
    ax.set_xlabel("object size in pixels (square root of box area) and share of all objects")
    ax.xaxis.label.set_size(7.5)
    fig.savefig(out / "fig_recall.pdf")
    plt.close(fig)


def example_boxes(pc, run_dir, prepared, stem):
    """Labels of one image and, for each model, which of them are found (same rule as the poster)."""
    gt = read_json(prepared)
    image = next(im for im in gt["images"] if Path(im["file_name"]).stem == stem)
    labels = [(a["category_id"], a["bbox"]) for a in gt["annotations"]
              if a["image_id"] == image["id"] and not a["iscrowd"]]
    flags = {}
    for m in MODELS:
        dets = [(d["category_id"], d["bbox"], d["score"])
                for d in json.loads((Path(run_dir) / m / "predictions.json").read_text(encoding="utf-8"))
                if d["image_id"] == image["id"] and d["score"] >= pc.SCORE]
        flags[m] = pc.found_flags(labels, dets)
    return {"file": image["file_name"], "width": image["width"], "height": image["height"],
            "labels": [box for _, box in labels], "found": flags}


def crop_band(ex, aspect, pad=40):
    """Rows of the image to show: a band of the given aspect that holds every label, if one exists."""
    h, w = ex["height"], ex["width"]
    band = min(h, round(w / aspect))
    top = min(b[1] for b in ex["labels"]) - pad
    bottom = max(b[1] + b[3] for b in ex["labels"]) + pad
    band = min(h, max(band, round(bottom - top)))
    y0 = round((top + bottom) / 2 - band / 2)
    y0 = max(0, min(h - band, y0))
    return y0, band


def fig_examples(examples, image_dirs, out):
    gap, title_in, row_gap = 0.07, 0.15, 0.06
    panel_w = (PAGE_IN - gap) / 2
    rows = []
    for name in ("KITTI", "BDD100K"):
        ex = examples[name]
        y0, band = crop_band(ex, 1242 / 375) if name == "BDD100K" else (0, ex["height"])
        rows.append((name, ex, y0, band, panel_w * band / ex["width"]))
    fig_h = sum(r[4] + title_in for r in rows) + row_gap * (len(rows) - 1) + 0.02
    fig = plt.figure(figsize=(PAGE_IN, fig_h))
    y = fig_h + row_gap
    for name, ex, y0, band, panel_h in rows:
        picture = Image.open(Path(image_dirs[name]) / ex["file"]).convert("RGB").crop((0, y0, ex["width"], y0 + band))
        y -= title_in + panel_h + row_gap
        for k, m in enumerate(MODELS):
            left = k * (panel_w + gap)
            ax = fig.add_axes([left / PAGE_IN, y / fig_h, panel_w / PAGE_IN, panel_h / fig_h])
            ax.imshow(picture, interpolation="lanczos")
            ax.set_xlim(0, ex["width"])
            ax.set_ylim(band, 0)
            ax.set_axis_off()
            for (bx, by, bw, bh), ok in zip(ex["labels"], ex["found"][m]):
                ax.add_patch(Rectangle((bx, by - y0), bw, bh, fill=False, edgecolor=FOUND if ok else MISSED,
                                       linewidth=0.9 if ok else 1.1, linestyle="-" if ok else (0, (2.2, 1.1))))
            fig.text(left / PAGE_IN, (y + panel_h + 0.035) / fig_h,
                     f"{name}, {NAMES[m]}: {sum(ex['found'][m])} of {len(ex['labels'])} labeled objects found",
                     fontsize=8, ha="left", va="bottom")
    fig.savefig(out / "fig_examples.pdf", dpi=300)
    plt.close(fig)
    return {r[0]: {"rows_shown": [r[2], r[2] + r[3]]} for r in rows}


def failure_cases(pc, run_dir, prepared, prepared_all):
    """Two failure cases of DETR on BDD100K. Each is the most confident case of its kind, so nobody
    picks it by hand:
    - duplicate: a labeled car (200 to 500 pixels wide, not at the border of the image) that has a
      "car" box and a "truck" box (both score >= 0.5, both IoU >= 0.5 with the label); the case
      with the highest lower score.
    - hood: a car or truck box that reaches the bottom of the image and is wider than 60% of it
      (the rule of scripts/extra_checks.py) and lies on no labeled object of any of the 8 classes
      (so a real truck right in front of the camera is not taken); the box with the highest score.
    """
    gt = read_json(prepared)
    images = {im["id"]: im for im in gt["images"]}
    cat = {c["name"]: c["id"] for c in gt["categories"]}
    name_of = {v: k for k, v in cat.items()}
    cars = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        im = images[a["image_id"]]
        inside = x >= 40 and x + w <= im["width"] - 40 and y + h <= im["height"] - 40
        if not a["iscrowd"] and a["category_id"] == cat["car"] and 200 <= w <= 500 and inside:
            cars.setdefault(a["image_id"], []).append(a["bbox"])
    gt_all = read_json(prepared_all)
    file_of = {im["id"]: im["file_name"] for im in gt_all["images"]}
    labeled = {}
    for a in gt_all["annotations"]:
        labeled.setdefault(file_of[a["image_id"]], []).append(a["bbox"])
    dets = {}
    for d in json.loads((Path(run_dir) / "detr" / "predictions.json").read_text(encoding="utf-8")):
        if d["score"] >= pc.SCORE:
            dets.setdefault(d["image_id"], []).append((d["category_id"], d["bbox"], d["score"]))

    duplicate, hood = None, None
    for i in sorted(dets):
        im = images[i]
        for label in cars.get(i, []):
            on_it = [d for d in dets[i] if pc.iou(d[1], label) >= pc.IOU]
            car = max((d for d in on_it if d[0] == cat["car"]), key=lambda d: d[2], default=None)
            truck = max((d for d in on_it if d[0] == cat["truck"]), key=lambda d: d[2], default=None)
            if car and truck and (duplicate is None or min(car[2], truck[2]) > duplicate["key"]):
                duplicate = {"key": min(car[2], truck[2]), "file": im["file_name"], "width": im["width"],
                             "height": im["height"], "label": label,
                             "boxes": [["car", car[1], car[2]], ["truck", truck[1], truck[2]]]}
        for c, (x, y, w, h), score in dets[i]:
            if c in (cat["car"], cat["truck"]) and y + h >= 0.97 * im["height"] and w >= 0.6 * im["width"]:
                if any(pc.iou([x, y, w, h], g) >= pc.IOU for g in labeled.get(im["file_name"], [])):
                    continue
                if hood is None or score > hood["key"]:
                    hood = {"key": score, "file": im["file_name"], "width": im["width"], "height": im["height"],
                            "boxes": [[name_of[c], [x, y, w, h], score]]}
    return {"duplicate": duplicate, "hood": hood}


def fig_failures(cases, image_dir, out):
    gap, title_in = 0.06, 0.15
    panel_w = (COL_IN - gap) / 2
    panel_h = panel_w * 9 / 16
    fig_h = panel_h + title_in
    fig = plt.figure(figsize=(COL_IN, fig_h))
    style = {"car": (FOUND, "-"), "truck": ("#ffb000", (0, (3, 1.5)))}
    titles = {"duplicate": "(a) car box and truck box on one car", "hood": "(b) box on the hood"}
    for k, key in enumerate(("duplicate", "hood")):
        case = cases[key]
        w, h = case["width"], case["height"]
        if key == "duplicate":        # a 16:9 window around the car, twice as wide as its boxes
            x0 = min(b[1][0] for b in case["boxes"])
            x1 = max(b[1][0] + b[1][2] for b in case["boxes"])
            y0 = min(b[1][1] for b in case["boxes"])
            y1 = max(b[1][1] + b[1][3] for b in case["boxes"])
            cw = min(w, max(2.0 * (x1 - x0), 2.0 * (y1 - y0) * 16 / 9))
            ch = cw * 9 / 16
            left = max(0, min(w - cw, (x0 + x1) / 2 - cw / 2))
            top = max(0, min(h - ch, (y0 + y1) / 2 - ch / 2))
        else:
            left, top, cw, ch = 0, 0, w, w * 9 / 16
        picture = Image.open(Path(image_dir) / case["file"]).convert("RGB")
        ax = fig.add_axes([k * (panel_w + gap) / COL_IN, 0, panel_w / COL_IN, panel_h / fig_h])
        ax.imshow(picture, interpolation="lanczos")
        ax.set_xlim(left, left + cw)
        ax.set_ylim(top + ch, top)
        ax.set_axis_off()
        for n_box, (name, (x, y, bw, bh), score) in enumerate(case["boxes"]):
            color, line = style[name]
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor=color, linewidth=1.1, linestyle=line))
            low = n_box == 1      # the first label sits in the top corner of its box, the second in the bottom corner
            ax.annotate(f"{name} {score:.2f}", (x, y + bh if low else y), xytext=(2.2, 2.2 if low else -2.2),
                        textcoords="offset points", fontsize=6.3, color="black", ha="left",
                        va="bottom" if low else "top",
                        bbox={"boxstyle": "square,pad=0.15", "facecolor": color, "edgecolor": "none"})
        fig.text(k * (panel_w + gap) / COL_IN, (panel_h + 0.035) / fig_h, titles[key], fontsize=7.5, ha="left", va="bottom")
    fig.savefig(out / "fig_failures.pdf", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- tables
def best(a, b, low=False):
    return (a < b) if low else (a > b)


def table_main(pc, kitti, kitti_t, bdd):
    lines = [r"\begin{tabular}{@{}l@{\hspace{5pt}}ccccccc@{}}", r"\toprule",
             r"Model & AP & AP$_{50}$ & AP$_{75}$ & AP$_S$ & AP$_M$ & AP$_L$ & ms \\"]
    for name, acc, tim in (("KITTI", kitti, kitti_t), ("BDD100K", bdd, bdd)):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{name}}} ({num(acc['info']['images'])} validation images)}} \\")
        for m in MODELS:
            o = MODELS[1 - MODELS.index(m)]
            cells = [rf"\textbf{{{f1(pc.ap(acc, m, k))}}}" if best(pc.ap(acc, m, k), pc.ap(acc, o, k)) else f1(pc.ap(acc, m, k))
                     for k in KEYS]
            t = rf"\textbf{{{f0(pc.ms(tim, m))}}}" if best(pc.ms(tim, m), pc.ms(tim, o), low=True) else f0(pc.ms(tim, m))
            lines.append(f"{NAMES[m]} & " + " & ".join(cells) + f" & {t} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_datasets(kitti, bdd, shares, night_share):
    def counts(run):
        return " / ".join(num(int(c["positive_boxes"])) for c in run["per_class"]["detr"])

    def sizes(s):
        return rf"{s['small']:.0f} / {s['medium']:.0f} / {s['large']:.0f}\,\%"

    sk, sb = shares["KITTI"], shares["BDD100K"]
    rows = [
        ("Validation images", num(kitti["info"]["images"]), num(bdd["info"]["images"])),
        ("Image size (pixels)", r"1242$\times$375", r"1280$\times$720"),
        ("Scored boxes", num(sk[1]), num(sb[1])),
        ("\\quad person / car / truck", counts(kitti), counts(bdd)),
        ("Small / medium / large", sizes(sk[0]), sizes(sb[0])),
        ("Night images", "none", rf"{night_share:.0f}\,\%"),
    ]
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r" & KITTI \cite{kitti} & BDD100K \cite{bdd100k} \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_classes(kitti, bdd):
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{KITTI} & \multicolumn{2}{c}{BDD100K} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Class & DETR & Faster R-CNN & DETR & Faster R-CNN \\", r"\midrule"]
    for i, c in enumerate(kitti["per_class"]["detr"]):
        cells = []
        for run in (kitti, bdd):
            a, b = (100 * float(run["per_class"][m][i]["AP"]) for m in MODELS)
            assert all(run["per_class"][m][i]["category"] == c["category"] for m in MODELS)
            cells += [rf"\textbf{{{f1(a)}}}" if a > b else f1(a), rf"\textbf{{{f1(b)}}}" if b > a else f1(b)]
        lines.append(f"{c['category']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_daynight(cond):
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{AP} & \multicolumn{2}{c}{AP$_S$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Time of day & Images & DETR & F.~R-CNN & DETR & F.~R-CNN \\", r"\midrule"]
    for g in ("daytime", "dawn/dusk", "night"):
        e = cond["timeofday"][g]
        cells = [f1(100 * e[m][k]) for k in ("AP", "AP_small") for m in MODELS]
        lines.append(f"{g} & {num(e['images'])} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- numbers for the text
def numbers(pc, kitti, kitti_t, bdd, bdd8, bdd_t, shares, cond, stages, cyc, err, extra, res, examples):
    n = {}
    ap, ms = pc.ap, pc.ms
    n["kittiImages"] = num(kitti["info"]["images"])
    n["bddImages"] = num(bdd["info"]["images"])
    n["kittiBoxes"] = num(shares["KITTI"][1])
    n["bddBoxes"] = num(shares["BDD100K"][1])
    for tag, run in (("kitti", kitti), ("bdd", bdd)):
        for m, mm in (("detr", "Detr"), ("fasterrcnn", "Frcnn")):
            n[f"{tag}{mm}AP"] = f1(ap(run, m))
            n[f"{tag}{mm}APs"] = f1(ap(run, m, "AP_small"))
            n[f"{tag}{mm}APl"] = f1(ap(run, m, "AP_large"))
        for s, ss in (("small", "S"), ("medium", "M"), ("large", "L")):
            n[f"ratio{tag.capitalize()}{ss}"] = f0(100 * ap(run, "detr", f"AP_{s}") / ap(run, "fasterrcnn", f"AP_{s}"))
    gap_k = ap(kitti, "fasterrcnn") - ap(kitti, "detr")
    gap_b = ap(bdd, "fasterrcnn") - ap(bdd, "detr")
    gap_c = COCO_PUBLISHED["fasterrcnn"] - COCO_PUBLISHED["detr"]
    n["gapKitti"], n["gapBdd"], n["gapCoco"] = f1(gap_k), f1(gap_b), f1(gap_c)
    n["gapRatio"] = f1(gap_b / gap_c)
    n["cocoDetrAP"], n["cocoFrcnnAP"] = f1(COCO_PUBLISHED["detr"]), f1(COCO_PUBLISHED["fasterrcnn"])
    n["smallKitti"] = f0(shares["KITTI"][0]["small"])
    n["smallBdd"] = f0(shares["BDD100K"][0]["small"])
    n["eightDetr"], n["eightFrcnn"] = f1(ap(bdd8, "detr")), f1(ap(bdd8, "fasterrcnn"))

    # the KITTI rerun on the second computer against Char's run: the 6 AP and the 6 AR numbers of both models
    both = KEYS + ["AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    n["rerunMaxDiff"] = f"{max(abs(ap(kitti, m, k) - ap(kitti_t, m, k)) for m in MODELS for k in both):.2f}"
    n["laptopGpu"] = kitti["info"]["hardware"].replace("NVIDIA GeForce ", "")

    # time per image, all on one computer
    runs = [kitti_t, bdd, bdd8, bdd_t]
    gpus = {r["info"]["hardware"] for r in runs}
    assert len(gpus) == 1, "timing runs must come from one computer"
    n["gpuName"] = gpus.pop().replace("NVIDIA GeForce ", "")
    n["torchVersion"] = kitti_t["info"]["torch"].split("+")[0]
    n["warmup"] = str(kitti_t["info"]["warmup_per_model"])
    t = {m: [ms(r, m) for r in runs] for m in MODELS}
    speed = [fr / d for d, fr in zip(t["detr"], t["fasterrcnn"])]
    n["timingRuns"] = {4: "four"}[len(runs)]
    n["msKittiDetr"], n["msKittiFrcnn"] = f0(ms(kitti_t, "detr")), f0(ms(kitti_t, "fasterrcnn"))
    n["msBddDetr"], n["msBddFrcnn"] = f0(ms(bdd, "detr")), f0(ms(bdd, "fasterrcnn"))
    n["msDetrMin"], n["msDetrMax"] = f0(min(t["detr"])), f0(max(t["detr"]))
    n["msFrcnnMin"], n["msFrcnnMax"] = f0(min(t["fasterrcnn"])), f0(max(t["fasterrcnn"]))
    n["speedMin"], n["speedMax"] = f1(min(speed)), f1(max(speed))
    n["fpsDetrMin"], n["fpsDetrMax"] = f0(1000 / max(t["detr"])), f0(1000 / min(t["detr"]))
    n["fpsFrcnn"] = f0(1000 / np.mean(t["fasterrcnn"]))
    same = [bdd, bdd8, bdd_t]
    n["timingSpread"] = f0(max(max(ms(r, m) for r in same) - min(ms(r, m) for r in same) for m in MODELS))
    for tag in ("KITTI", "BDD100K"):
        short = "Kitti" if tag == "KITTI" else "Bdd"
        for m, mm in (("detr", "Detr"), ("fasterrcnn", "Frcnn")):
            s = stages["sets"][tag][m]
            n[f"stage{mm}Net{short}"] = f0(s["model_ms"])
            n[f"stage{mm}Prep{short}"] = f0(s["prepare_on_cpu_ms"])

    # day and night on BDD100K (team code)
    day, night = cond["timeofday"]["daytime"], cond["timeofday"]["night"]
    images = sum(g["images"] for g in cond["timeofday"].values())
    n["nightShare"] = f0(100 * night["images"] / images)
    for m, mm in (("detr", "Detr"), ("fasterrcnn", "Frcnn")):
        n[f"day{mm}"], n[f"night{mm}"] = f1(100 * day[m]["AP"]), f1(100 * night[m]["AP"])
        n[f"drop{mm}"] = f1(100 * (day[m]["AP"] - night[m]["AP"]))
        n[f"dropRel{mm}"] = f0(100 * (1 - night[m]["AP"] / day[m]["AP"]))
        n[f"night{mm}APs"] = f1(100 * night[m]["AP_small"])

    # KITTI scored again with cyclists ignored
    n["cycBoxes"], n["pedBoxes"] = num(cyc["cyclist_boxes"]), num(cyc["pedestrian_boxes"])
    for m, mm in (("detr", "Detr"), ("fasterrcnn", "Frcnn")):
        n[f"cyc{mm}AP"] = f1(100 * cyc["models"][m]["cyclist_ignored"]["AP"])
        n[f"cycPerson{mm}Before"] = f1(100 * cyc["models"][m]["team_rule"]["person_AP"])
        n[f"cycPerson{mm}After"] = f1(100 * cyc["models"][m]["cyclist_ignored"]["person_AP"])
    n["cycGap"] = f1(100 * (cyc["models"]["fasterrcnn"]["cyclist_ignored"]["AP"] - cyc["models"]["detr"]["cyclist_ignored"]["AP"]))

    # DETR-only analysis of BDD100K (8 classes, riders counted as persons, score >= 0.5)
    n["errBoxes"] = num(err["ground_truth_boxes"])
    n["errPredPerImage"], n["errGtPerImage"] = f1(err["predictions_per_image"]), f1(err["ground_truth_per_image"])
    n["errRecall"] = f1(err["recall"])
    kinds = err["prediction_kinds"]
    n["errCorrect"], n["errPartial"] = f1(kinds["correct"]["share"]), f1(kinds["partial overlap"]["share"])
    n["errBackground"], n["errWrongClass"] = f1(kinds["nothing labeled there"]["share"]), f1(kinds["wrong class"]["share"])
    n["errDuplicate"] = f1(kinds["duplicate"]["share"])
    assert abs(sum(k["share"] for k in kinds.values()) - 100) < 1e-6
    at = res["at_score_threshold"]
    for s, ss in (("small", "S"), ("medium", "M"), ("large", "L")):
        n[f"errRecall{ss}"] = f1(at[s]["all classes"]["recall"])
    bins = err["recall_by_size"]
    assert [b["size_px"] for b in bins] == ["< 8", "8-16", "16-32", "32-64", "64-96", "96-192", "> 192"]
    tiny = bins[:2]
    n["tinyShare"] = f1(100 * sum(b["boxes"] for b in tiny) / err["ground_truth_boxes"])
    n["tinyRecall"] = f0(100 * sum(b["found"] for b in tiny) / sum(b["boxes"] for b in tiny))
    n["recallMidLow"], n["recallMidHigh"] = f0(bins[2]["recall"]), f0(bins[3]["recall"])
    n["recallBig"] = f0(min(b["recall"] for b in bins[5:]))
    truck = extra["truck_on_car"]
    n["truckPreds"] = num(truck["truck_predictions"])
    n["truckPrecision"] = f0(100 * err["prediction_kinds_by_class"]["truck"]["correct"] / truck["truck_predictions"])
    n["truckOnCar"] = num(truck["truck_predictions_on_a_labeled_car"])
    n["truckOnCarBoth"] = num(truck["of_those_the_car_also_has_a_car_prediction"])
    hood = extra["hood_boxes"]
    n["hoodImages"] = num(hood["images_with_one"])
    n["hoodShare"] = f0(100 * hood["images_with_one"] / hood["images"])
    nms = extra["nms"]
    n["nmsNone"] = f"{nms['no NMS (DETR as it is)']['AP']:.2f}"
    n["nmsSeven"] = f"{nms['NMS per class, IoU 0.7']['AP']:.2f}"
    n["nmsFive"] = f"{nms['NMS per class, IoU 0.5']['AP']:.2f}"
    n["nmsAgnostic"] = f"{nms['NMS across classes, IoU 0.7']['AP']:.2f}"
    weather = [g["AP"] for k, g in res["groups"]["weather@timeofday=daytime"].items() if k != "undefined"]
    n["weatherMin"], n["weatherMax"] = f1(min(weather)), f1(max(weather))
    n["weatherDay"] = f1(res["groups"]["timeofday"]["daytime"]["AP"])
    n["weatherNight"] = f1(res["groups"]["timeofday"]["night"]["AP"])

    for tag, name in (("exKitti", "KITTI"), ("exBdd", "BDD100K")):
        ex = examples[name]
        n[f"{tag}Labels"] = str(len(ex["labels"]))
        n[f"{tag}Detr"], n[f"{tag}Frcnn"] = str(sum(ex["found"]["detr"])), str(sum(ex["found"]["fasterrcnn"]))
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--skip-examples", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "poster"))
    import make_poster_content as pc     # the same loaders and the same "found" rule as the poster

    kim = root / "Final project - Kim"
    paper = root / "paper"
    gen, figs = paper / "generated", paper / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    kitti = pc.load_run(root / "team_drive" / "char_kitti" / "Char")
    kitti_t = pc.load_run(kim / "runs" / "kitti_full")
    bdd = pc.load_run(kim / "runs" / "bdd_full")
    bdd8 = pc.load_run(kim / "runs" / "bdd_more_full")
    bdd_t = pc.load_run(kim / "runs" / "bdd_timing_check")
    for run in (kitti, kitti_t, bdd):
        assert [c["name"] for c in run["info"]["categories"]] == ["person", "car", "truck"]
    prepared = {"KITTI": kim / "prepared" / "kitti_val.json", "BDD100K": kim / "prepared" / "bdd_val.json"}
    shares = {k: pc.size_counts(v) for k, v in prepared.items()}
    cond = read_json(root / "results" / "bdd100k_team" / "conditions.json")
    stages = read_json(root / "results" / "team_check" / "time_stages.json")
    cyc = read_json(root / "results" / "team_check" / "kitti_cyclist_check.json")
    err = read_json(root / "results" / "bdd100k" / "errors.json")
    extra = read_json(root / "results" / "bdd100k" / "extra_checks.json")
    res = read_json(root / "results" / "bdd100k" / "results.json")
    image_dirs = {"KITTI": root / "data" / "kitti" / "training" / "image_2",
                  "BDD100K": root / "data" / "bdd100k" / "val" / "images"}

    cache = gen / "examples.json"
    cache_f = gen / "failure_examples.json"
    if args.skip_examples and cache.is_file() and cache_f.is_file():
        examples = read_json(cache)
        failures = read_json(cache_f)
    else:
        failures = failure_cases(pc, kim / "runs" / "bdd_full", prepared["BDD100K"], kim / "prepared" / "bdd_val_more.json")
        cache_f.write_text(json.dumps(failures, indent=1), encoding="utf-8")
        picked = read_json(root / "poster" / "assets" / "examples.json")
        run_dirs = {"KITTI": kim / "runs" / "kitti_full", "BDD100K": kim / "runs" / "bdd_full"}
        examples = {k: example_boxes(pc, run_dirs[k], prepared[k], picked[k]["image"]) for k in run_dirs}
        for k in examples:      # must be the same counts as on the poster
            assert {m: sum(examples[k]["found"][m]) for m in MODELS} == picked[k]["found"], k
            assert len(examples[k]["labels"]) == picked[k]["labels"], k
        cache.write_text(json.dumps(examples, indent=1), encoding="utf-8")

    paper_style()
    fig_sizes(pc, kitti, bdd, shares, figs)
    fig_recall(err["recall_by_size"], figs)
    fig_failures(failures, image_dirs["BDD100K"], figs)
    print("failure cases:", {k: (v["file"], [(b[0], round(b[2], 2)) for b in v["boxes"]]) for k, v in failures.items()})
    shown = fig_examples(examples, image_dirs, figs)
    for name, ex in examples.items():      # the crop must not hide a label
        y0, y1 = shown[name]["rows_shown"]
        assert all(b[1] >= y0 and b[1] + b[3] <= y1 for b in ex["labels"]), name
    print("figures written; rows shown:", json.dumps(shown))

    night_share = 100 * cond["timeofday"]["night"]["images"] / sum(g["images"] for g in cond["timeofday"].values())
    tables = {
        "table_main.tex": table_main(pc, kitti, kitti_t, bdd),
        "table_datasets.tex": table_datasets(kitti, bdd, shares, night_share),
        "table_classes.tex": table_classes(kitti, bdd),
        "table_daynight.tex": table_daynight(cond),
    }
    for name, text in tables.items():
        (gen / name).write_text(text, encoding="utf-8")

    n = numbers(pc, kitti, kitti_t, bdd, bdd8, bdd_t, shares, cond, stages, cyc, err, extra, res, examples)
    lines = ["% Written by make_paper_assets.py from the result files. Do not edit by hand."]
    for key in sorted(n):
        assert key.isalpha(), key
        lines.append(f"\\newcommand{{\\{key}}}{{{n[key]}}}")
    (gen / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(tables)} tables and {len(n)} numbers")
    for key in sorted(n):
        print(f"  {key} = {n[key]}")


if __name__ == "__main__":
    main()
