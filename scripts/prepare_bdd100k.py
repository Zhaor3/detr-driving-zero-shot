"""Turn the BDD100K validation labels into a COCO-style ground-truth file.

DETR was trained on COCO, so it can only predict COCO classes. We keep the BDD100K
classes that have a matching COCO class and give them the COCO class id:

    BDD100K          COCO
    person, rider -> person (1)      COCO labels people on bikes as "person" too
    bike          -> bicycle (2)
    car           -> car (3)
    motor         -> motorcycle (4)
    bus           -> bus (6)
    train         -> train (7)
    truck         -> truck (8)
    traffic light -> traffic light (10)
    traffic sign  -> (dropped)       COCO only has "stop sign", which is not the same thing

Usage:
    python prepare_bdd100k.py <val_dir> <output_json>

<val_dir> is the folder made by download_bdd100k_val.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

BDD_TO_COCO = {
    "person": 1,
    "rider": 1,
    "bike": 2,
    "car": 3,
    "motor": 4,
    "bus": 6,
    "train": 7,
    "truck": 8,
    "traffic light": 10,
}
COCO_NAMES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus",
              7: "train", 8: "truck", 10: "traffic light"}


def main():
    val_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    images, annotations = [], []
    kept, dropped = Counter(), Counter()
    missing = 0
    for meta in sorted(val_dir.glob("metadata_shard_*.jsonl")):
        with open(meta, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                img_path = val_dir / "images" / row["file_name"]
                if not img_path.exists():
                    missing += 1
                    continue
                with Image.open(img_path) as im:
                    width, height = im.size
                image_id = len(images) + 1
                images.append({
                    "id": image_id,
                    "file_name": row["file_name"],
                    "width": width,
                    "height": height,
                    "weather": row["weather"],
                    "scene": row["scene"],
                    "timeofday": row["timeofday"],
                })
                obj = row["objects"]
                for box, cat, occ, trunc in zip(obj["bbox"], obj["category"],
                                                obj["occluded"], obj["truncated"]):
                    x, y, w, h = box
                    if cat not in BDD_TO_COCO:
                        dropped[cat] += 1
                        continue
                    if w <= 0 or h <= 0:
                        dropped[cat + " (zero size)"] += 1
                        continue
                    kept[cat] += 1
                    annotations.append({
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": BDD_TO_COCO[cat],
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                        "bdd_category": cat,
                        "occluded": occ,
                        "truncated": trunc,
                    })

    coco = {
        "info": {"description": "BDD100K val, classes shared with COCO, COCO class ids"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for i, n in COCO_NAMES.items()],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    print(f"images: {len(images)}  (missing image files: {missing})")
    print(f"boxes kept: {len(annotations)}")
    for cat, n in kept.most_common():
        print(f"  {cat:15s} {n:7d} -> {COCO_NAMES[BDD_TO_COCO[cat]]}")
    print("boxes dropped:")
    for cat, n in dropped.most_common():
        print(f"  {cat:25s} {n:7d}")
    sizes = Counter((im["width"], im["height"]) for im in images)
    print("image sizes:", dict(sizes))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
