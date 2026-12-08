"""Score a BDD100K run of the team code again, split by time of day and by weather.

Usage:
    python team_conditions.py <run_dir> <prepared_json> <bdd100k_native_labels_json> <out_json>

<run_dir>        folder written by the team code (Kim's run.py evaluate) with
                 detr/predictions.json and fasterrcnn/predictions.json
<prepared_json>  the label file the run was scored against (run.py prepare)
<bdd100k_native_labels_json>  BDD100K's own label file; only the image attributes
                 (timeofday, weather) are read from it

Nothing is detected again. The saved predictions are scored with pycocotools, the same
way as in the team code, but only on the images of one group at a time (for example all
night images). The check at the start scores all images and must give the AP that is
already in comparison.csv.
"""
import csv
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]


def score(ref, det, image_ids):
    with redirect_stdout(io.StringIO()):
        ev = COCOeval(ref, det, "bbox")
        ev.params.imgIds = sorted(image_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {k: float(v) for k, v in zip(KEYS, ev.stats[:6])}


def main():
    run_dir, prepared, native, out_path = map(Path, sys.argv[1:5])
    gt = json.loads(prepared.read_text(encoding="utf-8-sig"))
    frames = {fr["name"]: fr["attributes"] for fr in json.loads(native.read_text(encoding="utf-8"))}
    with redirect_stdout(io.StringIO()):
        ref = COCO()
        ref.dataset = gt
        ref.createIndex()

    all_ids = [im["id"] for im in gt["images"]]
    attrs = {im["id"]: frames[Path(im["file_name"]).name] for im in gt["images"]}
    boxes = Counter(a["image_id"] for a in gt["annotations"] if not a["iscrowd"])
    with open(run_dir / "comparison.csv", newline="", encoding="utf-8") as f:
        reported = {r["model"]: r for r in csv.DictReader(f)}

    dets = {}
    for model in reported:
        preds = json.loads((run_dir / model / "predictions.json").read_text(encoding="utf-8"))
        with redirect_stdout(io.StringIO()):
            dets[model] = ref.loadRes(preds)
        again = score(ref, dets[model], all_ids)
        worst = max(abs(again[k] - float(reported[model][k])) for k in KEYS)
        print(f"check {model}: all images AP {again['AP']:.6f}, comparison.csv {float(reported[model]['AP']):.6f}, "
              f"largest difference {worst:.1e}")
        assert worst < 2e-6, "scoring all images again does not give the numbers in comparison.csv"

    out = {"run": str(run_dir.name), "classes": [c["name"] for c in gt["categories"]], "images": len(all_ids)}
    for attribute in ("timeofday", "weather"):
        out[attribute] = {}
        groups = Counter(attrs[i][attribute] for i in all_ids)
        for group, n in groups.most_common():
            ids = [i for i in all_ids if attrs[i][attribute] == group]
            entry = {"images": n, "boxes": sum(boxes[i] for i in ids)}
            if n >= 300:                      # too few images give a noisy AP
                for model in reported:
                    entry[model] = score(ref, dets[model], ids)
                print(f"{attribute:9s} {group:14s} {n:5d} images  " +
                      "  ".join(f"{m} AP {100 * entry[m]['AP']:.1f}" for m in reported))
            else:
                print(f"{attribute:9s} {group:14s} {n:5d} images  (not scored, fewer than 300 images)")
            out[attribute][group] = entry

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
