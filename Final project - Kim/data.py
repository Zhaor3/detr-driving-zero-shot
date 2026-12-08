"""Read native driving-dataset labels and write shared COCO box annotations."""

import json
import math
import re
from collections import Counter
from pathlib import Path

from PIL import Image


COCO_NAMES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus",
    7: "train", 8: "truck", 10: "traffic light",
}
COMMON_IDS = (1, 3, 8)
KITTI_MATCH = {"pedestrian": 1, "car": 3, "truck": 8}
KITTI_IGNORE = {"person_sitting": 1, "van": 3}
BDD_MATCH = {
    "pedestrian": 1, "person": 1, "bicycle": 2, "bike": 2, "car": 3,
    "motorcycle": 4, "motor": 4, "bus": 6, "train": 7, "truck": 8,
    "traffic light": 10,
}
PROTOCOL = "driving-coco-v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def image_path(root, name):
    relative = Path(name)
    if (
        relative.is_absolute() or relative.drive or ".." in relative.parts
        or "\\" in name or ":" in name or not relative.parts
    ):
        raise ValueError(f"Invalid relative image name: {name!r}")
    return root / relative


def clipped_box(box, width, height):
    """Clip an XYXY box to the image and return native-pixel COCO XYWH."""
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    left = max(0, min(width, x1))
    top = max(0, min(height, y1))
    right = max(0, min(width, x2))
    bottom = max(0, min(height, y2))
    if right <= left or bottom <= top:
        return None
    return [left, top, right - left, bottom - top]


def kitti_frames(labels_dir, split):
    if not labels_dir.is_dir():
        raise ValueError(f"KITTI requires a label_2 directory: {labels_dir}")
    seen = set()
    for line in split.read_text(encoding="utf-8-sig").splitlines():
        entry = line.split("#", maxsplit=1)[0].strip()
        if not entry:
            continue
        match = re.fullmatch(r"(\d{1,6})(?:\.png|\.txt)?", entry, flags=re.ASCII)
        if not match:
            raise ValueError(f"Invalid KITTI split entry: {entry!r}")
        stem = match[1].zfill(6)
        if stem in seen:
            raise ValueError(f"Duplicate KITTI split ID: {stem}")
        seen.add(stem)
        label_path = labels_dir / f"{stem}.txt"
        objects = []
        for number, row in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = row.split()
            if not fields:
                continue
            if len(fields) < 15:
                raise ValueError(f"Expected KITTI's 15 label fields in {label_path}:{number}")
            label = fields[0].lower()
            objects.append((label, fields[4:8], False))
        yield f"{stem}.png", objects


def bdd_frames(labels_file):
    frames = read_json(labels_file)
    if isinstance(frames, dict):
        frames = frames.get("frames")
    if not isinstance(frames, list):
        raise ValueError("BDD100K needs the native detection JSON (a frame list or a frames wrapper).")
    for frame in frames:
        name = frame["name"]
        objects = []
        for label in frame.get("labels") or []:
            box = label.get("box2d")
            if box is None:
                continue
            attrs = label.get("attributes") or {}
            ignored = any(
                label.get(key) in (True, 1) or attrs.get(key) in (True, 1)
                for key in ("ignore", "ignored", "crowd", "iscrowd")
            )
            category = " ".join(label["category"].strip().lower().replace("_", " ").split())
            objects.append((category, [box[key] for key in ("x1", "y1", "x2", "y2")], ignored))
        yield name, objects


def assignments(dataset, label, ignored, category_ids):
    if dataset == "kitti":
        if label == "dontcare":
            return [(category_id, True) for category_id in category_ids]
        if label in KITTI_IGNORE:
            category_id = KITTI_IGNORE[label]
            return [(category_id, True)] if category_id in category_ids else []
        category_id = KITTI_MATCH.get(label)
    else:
        if label == "rider":
            return [(1, True)]
        category_id = BDD_MATCH.get(label)
    return [(category_id, ignored)] if category_id in category_ids else []


def prepare(dataset, image_root, labels, split, class_set):
    if dataset == "kitti":
        if split is None or class_set != "common":
            raise ValueError("KITTI requires --split and uses --class-set common.")
        frames = kitti_frames(labels, split)
    else:
        if split is not None:
            raise ValueError("For BDD100K, the label JSON defines the split. Omit --split.")
        frames = bdd_frames(labels)
    category_ids = COMMON_IDS if class_set == "common" else tuple(COCO_NAMES)
    categories = [{"id": category_id, "name": COCO_NAMES[category_id]} for category_id in category_ids]
    images, annotations = [], []
    seen = set()
    dropped = Counter()
    for name, objects in frames:
        if name in seen:
            raise ValueError(f"Duplicate image name in labels: {name!r}")
        seen.add(name)
        with Image.open(image_path(image_root, name)) as image:
            width, height = image.size
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": name, "width": width, "height": height})
        for label, box, ignored in objects:
            targets = assignments(dataset, label, ignored, category_ids)
            if not targets:
                dropped["outside_class_set"] += 1
                continue
            bbox = clipped_box(box, width, height)
            if bbox is None:
                dropped["invalid_or_outside_image"] += 1
                continue
            for category_id, crowd in targets:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id,
                    "category_id": category_id, "bbox": bbox, "area": bbox[2] * bbox[3],
                    "iscrowd": int(crowd),
                })
    if not images or not any(not ann["iscrowd"] for ann in annotations):
        raise ValueError("The selected split has no images with positive boxes in the selected classes.")
    return {
        "info": {
            "protocol": PROTOCOL, "dataset": dataset, "class_set": class_set,
            "split_source": split.name if split else labels.name, "excluded_boxes": dict(dropped),
        },
        "images": images, "annotations": annotations, "categories": categories,
    }


def load_prepared(path, limit):
    gt = read_json(path)
    if gt.get("info", {}).get("protocol") != PROTOCOL:
        raise ValueError(f"Use the prepare command to create {path.name} for this protocol.")
    if limit is not None:
        gt["images"] = gt["images"][:limit]
        image_ids = {image["id"] for image in gt["images"]}
        gt["annotations"] = [ann for ann in gt["annotations"] if ann["image_id"] in image_ids]
    if not gt["images"] or not any(not ann["iscrowd"] for ann in gt["annotations"]):
        raise ValueError("This selection contains no positive evaluation boxes. Increase or omit --limit.")
    return gt

