"""COCO scoring, CSV reports, and optional detection overlays."""

import csv
import io
from collections import Counter
from contextlib import redirect_stdout

from PIL import Image, ImageDraw


METRIC_NAMES = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
)


def metric(value):
    return round(float(value), 6) if value >= 0 else None


def evaluate_boxes(gt, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    reference = COCO()
    reference.dataset = gt
    with redirect_stdout(io.StringIO()) as transcript:
        reference.createIndex()
        if predictions:
            detected = reference.loadRes(predictions)
        else:
            # COCO.loadRes assumes the first result exists.
            detected = COCO()
            detected.dataset = {**gt, "annotations": []}
            detected.createIndex()
        evaluator = COCOeval(reference, detected, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    summary = dict(zip(METRIC_NAMES, map(metric, evaluator.stats), strict=True))
    precision = evaluator.eval["precision"]  # IoU, recall, category, area, maxDet
    by_id = {category["id"]: category["name"] for category in gt["categories"]}
    counts = Counter((ann["category_id"], ann["iscrowd"]) for ann in gt["annotations"])
    sizes = evaluator.params.areaRngLbl

    def ap(values):
        observed = values[values >= 0]
        return metric(observed.mean()) if observed.size else None

    rows = []
    for index, category_id in enumerate(evaluator.params.catIds):
        category_precision = precision[:, :, index, :, -1]
        rows.append({
            "category": by_id[category_id],
            "positive_boxes": counts[category_id, 0],
            "ignored_boxes": counts[category_id, 1],
            "AP": ap(category_precision[:, :, sizes.index("all")]),
            "AP50": ap(category_precision[0, :, sizes.index("all")]),
            **{f"AP_{size}": ap(category_precision[:, :, sizes.index(size)])
               for size in ("small", "medium", "large")},
        })
    return summary, rows, transcript.getvalue()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_overlay(image, truth, predictions, categories, minimum_score):
    # Draw at original coordinates before scaling each panel to fit.
    def panel(boxes, color, heading):
        result = image.copy()
        draw = ImageDraw.Draw(result)
        for ann in boxes:
            x, y, width, height = ann["bbox"]
            tint = "#ffc34d" if ann.get("iscrowd") else color
            label = categories[ann["category_id"]]
            if "score" in ann:
                label = f"{label} {ann['score']:.2f}"
            elif ann.get("iscrowd"):
                label += " (ignore)"
            draw.rectangle((x, y, x + width, y + height), outline=tint, width=2)
            draw.text((x + 2, y + 2), label, fill=tint, stroke_width=1, stroke_fill="black")
        result.thumbnail((960, 700), Image.Resampling.LANCZOS)
        return heading, result

    views = [
        panel(truth, "#5aff8a", "Ground truth"),
        panel(
            [ann for ann in predictions if ann["score"] >= minimum_score],
            "#68c9ff", f"Predictions (score >= {minimum_score:g})",
        ),
    ]
    width, height = views[0][1].size
    margin, title = 8, 24
    sheet = Image.new("RGB", (2 * width + 3 * margin, title + height + margin), "#18212c")
    draw = ImageDraw.Draw(sheet)
    for index, (heading, view) in enumerate(views):
        x = margin + index * (width + margin)
        sheet.paste(view, (x, title))
        draw.text((x, 6), heading, fill="white")
    return sheet

