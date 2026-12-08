"""A closer look at what DETR finds, misses and gets wrong.

Keeps only predictions with score >= threshold, matches them to the ground truth
(same class, IoU >= 0.5, best score first) and then reports:

  * recall for finer object-size steps than small / medium / large
  * what the wrong predictions are: a second box on an object that was already found
    (a duplicate, the thing NMS normally removes), the right place but the wrong class,
    a box that only partly covers an object, or a box where nothing is labeled
  * which classes get mixed up

Usage:
    python analyze_errors.py --gt <coco_json> --dets <detections.npz> --out <output_dir>
                             [--score-thr 0.5]

Output in <output_dir>: errors.json and errors.md
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# object size = square root of the box area, in pixels
SIZE_EDGES = [0, 8, 16, 32, 64, 96, 192, 1e9]
SIZE_NAMES = ["< 8", "8-16", "16-32", "32-64", "64-96", "96-192", "> 192"]


def iou_matrix(a, b):
    """IoU between boxes a (n, 4) and b (m, 4), both as x, y, w, h."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--score-thr", type=float, default=0.5)
    args = p.parse_args()

    with open(args.gt, encoding="utf-8") as f:
        gt = json.load(f)
    names = {c["id"]: c["name"] for c in gt["categories"]}
    cat_ids = sorted(names)
    gt_by_img = defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    d = np.load(args.dets)
    all_ids = sorted(set(d["image_id"].tolist()))
    keep = (d["score"] >= args.score_thr) & np.isin(d["category_id"], cat_ids)
    ids, boxes, cls, score = d["image_id"][keep], d["bbox"][keep], d["category_id"][keep], d["score"][keep]
    order = np.argsort(ids, kind="stable")
    ids, boxes, cls, score = ids[order], boxes[order], cls[order], score[order]

    size_total, size_found = Counter(), Counter()
    kinds = Counter()             # what each prediction turned out to be
    kinds_by_class = defaultdict(Counter)
    confusion = Counter()         # (predicted class, true class) for wrong-class boxes
    n_gt = n_found = 0

    for image_id in all_ids:
        anns = gt_by_img.get(image_id, [])
        gb = np.array([a["bbox"] for a in anns], float).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in anns], int)
        s, e = np.searchsorted(ids, image_id), np.searchsorted(ids, image_id, side="right")
        db, dc, ds = boxes[s:e].astype(float), cls[s:e].astype(int), score[s:e]

        found = np.zeros(len(gb), bool)
        if len(gb) and len(db):
            iou = iou_matrix(db, gb)
            same = dc[:, None] == gc[None]
            for i in np.argsort(-ds):
                name = names[dc[i]]
                free = np.where(same[i] & ~found, iou[i], 0)
                g = int(free.argmax())
                if free[g] >= 0.5:
                    found[g] = True
                    kind = "correct"
                elif (iou[i] * same[i]).max() >= 0.5:
                    kind = "duplicate"          # the object was already found by a better box
                elif (iou[i] * ~same[i]).max() >= 0.5:
                    kind = "wrong class"
                    confusion[(name, names[gc[int((iou[i] * ~same[i]).argmax())]])] += 1
                elif (iou[i] * same[i]).max() >= 0.1:
                    kind = "partial overlap"    # right class, but IoU only between 0.1 and 0.5
                else:
                    kind = "nothing labeled there"
                kinds[kind] += 1
                kinds_by_class[name][kind] += 1
        else:
            for i in range(len(db)):
                kinds["nothing labeled there"] += 1
                kinds_by_class[names[dc[i]]]["nothing labeled there"] += 1

        if len(gb):
            side = np.sqrt(gb[:, 2] * gb[:, 3])
            b = np.digitize(side, SIZE_EDGES) - 1
            for k in range(len(SIZE_NAMES)):
                size_total[k] += int((b == k).sum())
                size_found[k] += int((found & (b == k)).sum())
        n_gt += len(gb)
        n_found += int(found.sum())

    n_pred = sum(kinds.values())
    order_kinds = ["correct", "duplicate", "wrong class", "partial overlap", "nothing labeled there"]
    res = {
        "score_threshold": args.score_thr,
        "images": len(all_ids),
        "ground_truth_boxes": n_gt,
        "ground_truth_per_image": n_gt / len(all_ids),
        "predictions": n_pred,
        "predictions_per_image": n_pred / len(all_ids),
        "objects_found": n_found,
        "recall": 100 * n_found / n_gt,
        "precision": 100 * kinds["correct"] / n_pred,
        "prediction_kinds": {k: {"count": kinds[k], "share": 100 * kinds[k] / n_pred}
                             for k in order_kinds},
        "prediction_kinds_by_class": {
            c: {k: v[k] for k in order_kinds} for c, v in kinds_by_class.items()},
        "wrong_class_pairs": [{"predicted": a, "labeled": b, "count": n}
                              for (a, b), n in confusion.most_common(10)],
        "recall_by_size": [{"size_px": SIZE_NAMES[k], "boxes": size_total[k],
                            "share": 100 * size_total[k] / n_gt, "found": size_found[k],
                            "recall": 100 * size_found[k] / size_total[k] if size_total[k] else None}
                           for k in range(len(SIZE_NAMES))],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "errors.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    L = [f"# Error analysis (predictions with score >= {args.score_thr}, IoU 0.5)", "",
         f"{res['images']} images. Ground truth: {n_gt} boxes ({res['ground_truth_per_image']:.1f} per image). "
         f"Predictions kept: {n_pred} ({res['predictions_per_image']:.1f} per image).", "",
         f"Objects found: {n_found} of {n_gt} ({res['recall']:.1f}%). "
         f"Correct predictions: {kinds['correct']} of {n_pred} ({res['precision']:.1f}%).", "",
         "## Recall by object size", "",
         "Size is the square root of the box area, in pixels of the 1280x720 image.", "",
         "| Size (px) | Boxes | Share of all boxes | Found | Recall |", "|---|---|---|---|---|"]
    for r in res["recall_by_size"]:
        L.append(f"| {r['size_px']} | {r['boxes']} | {r['share']:.1f}% | {r['found']} | "
                 f"{r['recall']:.1f}% |")
    L += ["", "## What the predictions are", "", "| Kind | Count | Share |", "|---|---|---|"]
    for k in order_kinds:
        L.append(f"| {k} | {kinds[k]} | {100 * kinds[k] / n_pred:.1f}% |")
    L += ["", "| Predicted class | Predictions | Correct | Duplicate | Wrong class | Partial overlap | Nothing labeled there |",
          "|---|---|---|---|---|---|---|"]
    for c in [names[k] for k in cat_ids]:
        v = kinds_by_class[c]
        t = sum(v.values())
        if t:
            L.append(f"| {c} | {t} | " + " | ".join(f"{100 * v[k] / t:.1f}%" for k in order_kinds) + " |")
    L += ["", "## Most common class mix-ups", "", "| DETR says | Label says | Count |", "|---|---|---|"]
    for r in res["wrong_class_pairs"]:
        L.append(f"| {r['predicted']} | {r['labeled']} | {r['count']} |")
    (out / "errors.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
