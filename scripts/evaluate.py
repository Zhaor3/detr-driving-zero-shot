"""Score DETR detections against a COCO-style ground-truth file.

Uses pycocotools, the standard COCO evaluation (the same tool the DETR paper uses), so
AP means "AP averaged over IoU 0.50:0.95" and small / medium / large are the COCO size
bins: box area below 32x32 px, between 32x32 and 96x96 px, and above 96x96 px.

Works for any dataset that has a COCO-style ground-truth file (BDD100K, KITTI, ...).

Usage:
    python evaluate.py --gt <coco_json> --dets <detections.npz> --out <output_dir>
                       [--group-by timeofday weather scene] [--score-thr 0.5]

Output in <output_dir>:
    results.json   every number
    results.md     the same numbers as tables
"""
import argparse
import contextlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

AREAS = ["all", "small", "medium", "large"]  # same order as pycocotools


def size_bin(area):
    if area < 32 ** 2:
        return "small"
    if area < 96 ** 2:
        return "medium"
    return "large"


def coco_eval(gt, dt, cat_ids, img_ids, quiet=False):
    E = COCOeval(gt, dt, "bbox")
    E.params.catIds = list(cat_ids)
    E.params.imgIds = list(img_ids)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf if quiet else None) if quiet else contextlib.nullcontext():
        E.evaluate()
        E.accumulate()
        E.summarize()
    return E


def ap(E, k=None, area="all", iou=None):
    """AP from the precision table. k = class index, iou = 0.5 / 0.75 / None (0.50:0.95)."""
    prec = E.eval["precision"][:, :, :, AREAS.index(area), -1]  # IoU x recall x class
    if iou is not None:
        prec = prec[np.isclose(E.params.iouThrs, iou)]
    if k is not None:
        prec = prec[:, :, k]
    prec = prec[prec > -1]
    return float(prec.mean()) * 100 if prec.size else None


def ar(E, k=None, area="all"):
    rec = E.eval["recall"][:, :, AREAS.index(area), -1]  # IoU x class
    if k is not None:
        rec = rec[:, k]
    rec = rec[rec > -1]
    return float(rec.mean()) * 100 if rec.size else None


def summary(E, k=None):
    return {
        "AP": ap(E, k), "AP50": ap(E, k, iou=0.5), "AP75": ap(E, k, iou=0.75),
        "AP_small": ap(E, k, "small"), "AP_medium": ap(E, k, "medium"),
        "AP_large": ap(E, k, "large"),
        "AR100": ar(E, k), "AR_small": ar(E, k, "small"), "AR_medium": ar(E, k, "medium"),
        "AR_large": ar(E, k, "large"),
    }


def operating_point(gt, dets, cat_ids, img_ids, thr, names):
    """Recall and precision at IoU 0.5 when only predictions with score >= thr are kept."""
    keep = dets[:, 5] >= thr
    dt = gt.loadRes(dets[keep])
    E = COCOeval(gt, dt, "bbox")
    E.params.catIds = list(cat_ids)
    E.params.imgIds = list(img_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
    rng_name = {tuple(r): n for r, n in zip(E.params.areaRng, AREAS)}
    c = Counter()
    for e in E.evalImgs:
        if e is None:
            continue
        a = rng_name[tuple(e["aRng"])]
        cls = names[e["category_id"]]
        gt_ok = ~np.asarray(e["gtIgnore"], dtype=bool)
        dt_ok = ~np.asarray(e["dtIgnore"][0], dtype=bool)
        n_gt = int(gt_ok.sum())
        hit = int(((np.asarray(e["gtMatches"][0]) > 0) & gt_ok).sum())
        n_dt = int(dt_ok.sum())
        tp = int(((np.asarray(e["dtMatches"][0]) > 0) & dt_ok).sum())
        for key in ((a, "all classes"), (a, cls)):
            c[key + ("n_gt",)] += n_gt
            c[key + ("found",)] += hit
            c[key + ("n_dt",)] += n_dt
            c[key + ("tp",)] += tp
    out = {}
    for a in AREAS:
        out[a] = {}
        for cls in ["all classes"] + [names[k] for k in cat_ids]:
            n_gt, found = c[(a, cls, "n_gt")], c[(a, cls, "found")]
            n_dt, tp = c[(a, cls, "n_dt")], c[(a, cls, "tp")]
            out[a][cls] = {
                "n_gt": n_gt, "found": found,
                "recall": 100 * found / n_gt if n_gt else None,
                "n_dt": n_dt,
                "precision": 100 * tp / n_dt if n_dt else None,
            }
    return out


def fmt(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def pct(v):
    return "-" if v is None else f"{v:.1f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--group-by", nargs="*", default=[],
                   help="image fields in the ground-truth file to split the results by")
    p.add_argument("--score-thr", type=float, default=0.5)
    p.add_argument("--title", default="DETR")
    args = p.parse_args()

    gt = COCO(args.gt)
    cat_ids = sorted(gt.getCatIds())
    names = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}

    d = np.load(args.dets)
    img_ids = sorted(set(d["image_id"].tolist()))
    keep = np.isin(d["category_id"], cat_ids)
    dets = np.column_stack([d["image_id"][keep], d["bbox"][keep], d["score"][keep],
                            d["category_id"][keep]]).astype(np.float64)
    dt = gt.loadRes(dets)

    results = {
        "images": len(img_ids),
        "predictions_per_image": int(len(d["image_id"]) / len(img_ids)),
        "predictions_in_evaluated_classes": int(keep.sum()),
        "classes": [names[k] for k in cat_ids],
    }

    # ground-truth boxes: how many, and how big
    anns = gt.loadAnns(gt.getAnnIds(imgIds=img_ids))
    counts = Counter()
    for a in anns:
        counts[("all classes", size_bin(a["area"]))] += 1
        counts[(names[a["category_id"]], size_bin(a["area"]))] += 1
    results["gt_boxes"] = {}
    for cls in ["all classes"] + [names[k] for k in cat_ids]:
        n = {s: counts[(cls, s)] for s in AREAS[1:]}
        n["total"] = sum(n.values())
        results["gt_boxes"][cls] = n

    # main numbers
    print(f"=== {args.title}: all {len(cat_ids)} classes, {len(img_ids)} images")
    E = coco_eval(gt, dt, cat_ids, img_ids)
    results["overall"] = summary(E)
    results["per_class"] = {names[k]: summary(E, i) for i, k in enumerate(cat_ids)}

    # the same, leaving out classes with very few boxes (their AP is mostly noise)
    rare = [k for k in cat_ids if results["gt_boxes"][names[k]]["total"] < 100]
    if rare:
        idx = [i for i, k in enumerate(cat_ids) if k not in rare]
        prec = E.eval["precision"]
        E.eval["precision"] = prec[:, :, idx]
        rec = E.eval["recall"]
        E.eval["recall"] = rec[:, idx]
        results["overall_without_rare_classes"] = summary(E)
        results["rare_classes"] = [names[k] for k in rare]
        E.eval["precision"], E.eval["recall"] = prec, rec

    # split by image attribute (time of day, weather, ...)
    results["groups"] = {}
    # "weather" splits all images by weather; "weather@timeofday=daytime" does the same
    # but only looks at the daytime images.
    # Rare classes are left out here: a group that happens to have no box of a rare class
    # would otherwise be averaged over fewer classes, and the groups could not be compared.
    # The AP of the most common class alone is reported too, as the most stable number.
    group_cats = [k for k in cat_ids if k not in rare]
    top_cat = max(group_cats, key=lambda k: results["gt_boxes"][names[k]]["total"])
    results["group_classes"] = [names[k] for k in group_cats]
    results["group_top_class"] = names[top_cat]
    for spec in args.group_by:
        field, _, cond = spec.partition("@")
        pool = gt.loadImgs(img_ids)
        if cond:
            cond_field, cond_value = cond.split("=")
            pool = [im for im in pool if im.get(cond_field) == cond_value]
        groups = Counter(im.get(field, "?") for im in pool)
        results["groups"][spec] = {}
        for value, n_img in groups.most_common():
            ids = [im["id"] for im in pool if im.get(field, "?") == value]
            n_box = len(gt.getAnnIds(imgIds=ids))
            if n_img < 50:
                continue
            Eg = coco_eval(gt, dt, group_cats, ids, quiet=True)
            results["groups"][spec][value] = {"images": n_img, "boxes": n_box, **summary(Eg),
                                              "AP_top_class": ap(Eg, group_cats.index(top_cat))}
            print(f"{spec} = {value}: {n_img} images, AP {fmt(results['groups'][spec][value]['AP'])}")

    # fixed score threshold
    results["score_threshold"] = args.score_thr
    results["at_score_threshold"] = operating_point(gt, dets, cat_ids, img_ids,
                                                    args.score_thr, names)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # markdown tables
    L = [f"# {args.title}", ""]
    L += [f"{results['images']} images, {results['gt_boxes']['all classes']['total']} "
          f"ground-truth boxes, {len(cat_ids)} classes.", ""]
    L += ["## Detection accuracy", "",
          "| | AP | AP50 | AP75 | AP small | AP medium | AP large |", "|---|---|---|---|---|---|---|"]
    rows = [("All classes", results["overall"])]
    if rare:
        rows.append((f"Without {', '.join(results['rare_classes'])}",
                     results["overall_without_rare_classes"]))
    for name, r in rows:
        L.append(f"| {name} | {fmt(r['AP'])} | {fmt(r['AP50'])} | {fmt(r['AP75'])} | "
                 f"{fmt(r['AP_small'])} | {fmt(r['AP_medium'])} | {fmt(r['AP_large'])} |")
    L += ["", "## By class", "",
          "| Class | Boxes | Small | Medium | Large | AP | AP50 | AP small | AP medium | AP large |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cls, r in results["per_class"].items():
        n = results["gt_boxes"][cls]
        L.append(f"| {cls} | {n['total']} | {n['small']} | {n['medium']} | {n['large']} | "
                 f"{fmt(r['AP'])} | {fmt(r['AP50'])} | {fmt(r['AP_small'])} | "
                 f"{fmt(r['AP_medium'])} | {fmt(r['AP_large'])} |")
    n = results["gt_boxes"]["all classes"]
    L += ["", "## Object sizes in the ground truth", "",
          "| Size | Boxes | Share |", "|---|---|---|"]
    for s in AREAS[1:]:
        L.append(f"| {s} | {n[s]} | {100 * n[s] / n['total']:.1f}% |")
    op = results["at_score_threshold"]
    L += ["", f"## Keeping only predictions with score >= {args.score_thr} (IoU 0.5)", "",
          "| Size | Boxes | Found | Recall | Precision |", "|---|---|---|---|---|"]
    for s in AREAS:
        r = op[s]["all classes"]
        L.append(f"| {s} | {r['n_gt']} | {r['found']} | {pct(r['recall'])} | "
                 f"{pct(r['precision'])} |")
    L += ["", "| Class | Recall (all sizes) | Recall small | Recall medium | Recall large | Precision |",
          "|---|---|---|---|---|---|"]
    for k in cat_ids:
        c = names[k]
        L.append(f"| {c} | {pct(op['all'][c]['recall'])} | {pct(op['small'][c]['recall'])} | "
                 f"{pct(op['medium'][c]['recall'])} | {pct(op['large'][c]['recall'])} | "
                 f"{pct(op['all'][c]['precision'])} |")
    for field, groups in results["groups"].items():
        field = field.replace("@", " (only images with ").replace("=", " = ") + (")" if "@" in field else "")
        L += ["", f"## By {field}", "",
              f"AP here is the mean over {len(results['group_classes'])} classes"
              + (f" (without {', '.join(results['rare_classes'])})." if rare else "."), "",
              f"| | Images | Boxes | AP | AP50 | AP small | AP medium | AP large | "
              f"AP {results['group_top_class']} only |",
              "|---|---|---|---|---|---|---|---|---|"]
        for value, r in groups.items():
            L.append(f"| {value} | {r['images']} | {r['boxes']} | {fmt(r['AP'])} | "
                     f"{fmt(r['AP50'])} | {fmt(r['AP_small'])} | {fmt(r['AP_medium'])} | "
                     f"{fmt(r['AP_large'])} | {fmt(r['AP_top_class'])} |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
