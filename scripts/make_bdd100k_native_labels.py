"""Write the BDD100K validation labels in BDD100K's own JSON layout.

Kim's code (run.py prepare --dataset bdd100k) reads BDD100K's native label file: a list
of frames, each with a "name" and "labels", where a label has a "category" and a "box2d"
with x1, y1, x2, y2. The copy of BDD100K we downloaded from Hugging Face stores the same
boxes as one table row per image (x, y, width, height), so this script only rewrites them
into the native layout. No box is added, removed or changed.

Usage:
    python make_bdd100k_native_labels.py <val_dir> <output_json>

<val_dir> is the folder made by download_bdd100k_val.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    val_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    frames = []
    counts = Counter()
    for meta in sorted(val_dir.glob("metadata_shard_*.jsonl")):
        with open(meta, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                obj = row["objects"]
                labels = []
                for i, (box, cat) in enumerate(zip(obj["bbox"], obj["category"])):
                    x, y, w, h = box
                    labels.append({
                        "category": cat,
                        "attributes": {
                            "occluded": obj["occluded"][i],
                            "truncated": obj["truncated"][i],
                            "trafficLightColor": obj["traffic_light_color"][i],
                        },
                        "box2d": {"x1": x, "y1": y, "x2": x + w, "y2": y + h},
                    })
                    counts[cat] += 1
                frames.append({
                    "name": row["file_name"],
                    "attributes": {"weather": row["weather"], "scene": row["scene"],
                                   "timeofday": row["timeofday"]},
                    "labels": labels,
                })

    frames.sort(key=lambda fr: fr["name"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(frames, f)

    print(f"frames: {len(frames)}   boxes: {sum(counts.values())}")
    for cat, n in counts.most_common():
        print(f"  {cat:15s} {n:7d}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
