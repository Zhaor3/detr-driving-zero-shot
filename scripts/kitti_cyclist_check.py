"""How much does the KITTI "Cyclist" rule change the KITTI person score?

Usage:
    python kitti_cyclist_check.py <run_dir> <prepared_json> <kitti_label_2_dir> <out_json>

In the team code a BDD100K "rider" is an ignored region for the class person: a person box
on a rider is not counted as right or wrong. A KITTI "Cyclist" is dropped: a person box on
a cyclist counts as a mistake. COCO-trained models do put person boxes on cyclists, so the
two datasets are not scored quite the same way for person.

This script does not change the team code or its results. It scores the saved KITTI
predictions twice with pycocotools:
    1. with the team's label file as it is (must give the numbers in comparison.csv)
    2. with every Cyclist box added as an ignored region for person (the BDD100K rule)
The difference shows how much of the KITTI person score depends on this rule.
"""
import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PERSON = 1


def score(dataset, predictions):
    with redirect_stdout(io.StringIO()):
        ref = COCO()
        ref.dataset = dataset
        ref.createIndex()
        ev = COCOeval(ref, ref.loadRes(predictions), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    cat_ids = list(ev.params.catIds)
    precision = ev.eval["precision"][:, :, cat_ids.index(PERSON), 0, -1]   # all IoUs, all areas, 100 dets
    person = float(precision[precision > -1].mean())
    return {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1]), "person_AP": person}


def main():
    run_dir, prepared, label_dir, out_path = map(Path, sys.argv[1:5])
    gt = json.loads(prepared.read_text(encoding="utf-8-sig"))

    with_ignore = json.loads(prepared.read_text(encoding="utf-8-sig"))
    next_id = max(a["id"] for a in gt["annotations"]) + 1
    cyclists = 0
    for im in gt["images"]:
        w, h = im["width"], im["height"]
        for row in (label_dir / (Path(im["file_name"]).stem + ".txt")).read_text(encoding="utf-8-sig").splitlines():
            f = row.split()
            if f and f[0].lower() == "cyclist":
                x1, y1, x2, y2 = (float(v) for v in f[4:8])
                x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
                y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
                if x2 > x1 and y2 > y1:                  # same clipping as the team code
                    with_ignore["annotations"].append({
                        "id": next_id, "image_id": im["id"], "category_id": PERSON,
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 1})
                    next_id += 1
                    cyclists += 1

    with open(run_dir / "comparison.csv", newline="", encoding="utf-8") as f:
        reported = {r["model"]: r for r in csv.DictReader(f)}
    pedestrians = sum(1 for a in gt["annotations"] if a["category_id"] == PERSON and not a["iscrowd"])
    out = {"run": run_dir.name, "cyclist_boxes": cyclists, "pedestrian_boxes": pedestrians, "models": {}}
    print(f"{cyclists} Cyclist boxes, {pedestrians} Pedestrian boxes in {len(gt['images'])} images")
    for model in reported:
        preds = json.loads((run_dir / model / "predictions.json").read_text(encoding="utf-8"))
        team = score(gt, preds)
        assert abs(team["AP"] - float(reported[model]["AP"])) < 2e-6, "first scoring must match comparison.csv"
        ignored = score(with_ignore, preds)
        out["models"][model] = {"team_rule": team, "cyclist_ignored": ignored}
        print(f"{model:10s} person AP {100 * team['person_AP']:.1f} -> {100 * ignored['person_AP']:.1f}   "
              f"AP (3 classes) {100 * team['AP']:.1f} -> {100 * ignored['AP']:.1f}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
