"""Check runs of the team code (Kim's run.py) for mistakes, and compare runs with each other.

Usage:
    python verify_team_results.py --run NAME RUN_DIR PREPARED_JSON [--run ...] [--rescore]

RUN_DIR has comparison.csv, run.json and one folder per model (per_class.csv, metrics.json,
coco_summary.txt, timing.csv, and maybe predictions.json). PREPARED_JSON is the label file
that "run.py prepare" wrote for that run.

For each run it checks:
  1. the label file is the one the run used (SHA-256 in run.json)
  2. image and box counts in the label file match run.json and per_class.csv
  3. comparison.csv, metrics.json and coco_summary.txt say the same numbers
  4. the overall AP numbers are the mean of the per-class numbers
  5. the timing numbers can be recomputed from timing.csv
  6. with --rescore and a predictions.json: scoring the predictions again with pycocotools
     gives the same AP (this does not use the team's scoring code)
Then it compares the settings of all runs (same protocol, classes, model files) and lists
what is different (computer, software, threads).

Every check prints PASS or FAIL. The exit code is 1 if anything failed.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

ACC = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
       "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
TIME = ["mean_ms", "median_ms", "p95_ms", "images_per_second"]
FAILS = []


def check(ok, text):
    print(("  PASS  " if ok else "  FAIL  ") + text)
    if not ok:
        FAILS.append(text)
    return ok


def note(text):
    print("  note  " + text)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def close(a, b, tol=1.5e-6):
    return abs(float(a) - float(b)) <= tol


def size_of(area):
    return "small" if area < 32 * 32 else ("medium" if area < 96 * 96 else "large")


def check_run(name, run_dir, prepared_path, rescore):
    print(f"\n=== {name}: {'/'.join(run_dir.parts[-2:])}")      # last two folders, not the full local path
    run = read_json(run_dir / "run.json")
    comparison = {r["model"]: r for r in read_csv(run_dir / "comparison.csv")}
    gt = read_json(prepared_path)
    out = {"run": run, "comparison": comparison, "models": {}}

    # 1. label file
    digest = hashlib.sha256(Path(prepared_path).read_bytes()).hexdigest()
    check(digest == run["annotation_sha256"], f"label file {Path(prepared_path).name} is the one the run used (SHA-256)")
    check(gt["info"]["protocol"] == run["protocol"] and gt["info"]["dataset"] == run["dataset"]
          and gt["info"]["class_set"] == run["class_set"], "label file and run agree on protocol, dataset, class set")

    # 2. counts in the label file
    names = {c["id"]: c["name"] for c in gt["categories"]}
    check(gt["categories"] == run["categories"], "same classes in label file and run.json: " + ", ".join(names.values()))
    check(len(gt["images"]) == run["images"], f"{len(gt['images'])} images in label file = images in run.json")
    counts = Counter((a["category_id"], a["iscrowd"]) for a in gt["annotations"])
    sizes = Counter(size_of(a["area"]) for a in gt["annotations"] if not a["iscrowd"])
    by_image = {im["id"]: im for im in gt["images"]}
    bad_boxes = 0
    for a in gt["annotations"]:
        im = by_image[a["image_id"]]
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 1e-6 or y + h > im["height"] + 1e-6:
            bad_boxes += 1
        if abs(a["area"] - w * h) > 1e-6:
            bad_boxes += 1
    check(bad_boxes == 0, "every label box is inside its image and has the right area")
    dims = Counter((im["width"], im["height"]) for im in gt["images"])
    out["sizes"] = sizes
    out["positives"] = sum(n for (c, crowd), n in counts.items() if not crowd)
    out["ignored"] = sum(n for (c, crowd), n in counts.items() if crowd)
    out["dims"] = dims
    note(f"positive boxes {out['positives']}: small {sizes['small']}, medium {sizes['medium']}, large {sizes['large']}; "
         f"ignored boxes {out['ignored']}; image sizes: " + ", ".join(f"{w}x{h} ({n})" for (w, h), n in dims.most_common(3)))

    for model, row in comparison.items():
        folder = run_dir / model
        metrics = read_json(folder / "metrics.json")
        per_class = read_csv(folder / "per_class.csv")
        out["models"][model] = {"row": row, "per_class": per_class}

        check(int(row["images"]) == run["images"], f"{model}: comparison.csv has {row['images']} images")

        # 2b. per_class.csv box counts
        ok = all(int(r["positive_boxes"]) == counts[cid, 0] and int(r["ignored_boxes"]) == counts[cid, 1]
                 for r, cid in zip(per_class, sorted(names)))
        check(ok and [r["category"] for r in per_class] == [names[c] for c in sorted(names)],
              f"{model}: box counts in per_class.csv match the label file")

        # 3. the three result files agree
        ok = all(close(row[k], metrics["accuracy"][k]) for k in ACC) and all(close(row[k], metrics["timing"][k], 1e-9) for k in TIME)
        check(ok, f"{model}: comparison.csv = metrics.json")
        summary = [float(l.rsplit("=", 1)[1]) for l in (folder / "coco_summary.txt").read_text(encoding="utf-8").splitlines()
                   if "Average" in l]
        check(len(summary) == 12 and all(abs(s - float(row[k])) <= 0.00051 for s, k in zip(summary, ACC)),
              f"{model}: coco_summary.txt = comparison.csv (3 decimals)")

        # 4. overall = mean over classes
        for key in ["AP", "AP50", "AP_small", "AP_medium", "AP_large"]:
            vals = [float(r[key]) for r in per_class if r[key] != ""]
            check(close(sum(vals) / len(vals), row[key], 2e-6), f"{model}: {key} {float(row[key]):.4f} = mean of the per-class {key}")

        # 5. timing
        timing = read_csv(folder / "timing.csv")
        lat = [float(t["latency_ms"]) for t in timing]
        mean = statistics.mean(lat)
        recomputed = {"mean_ms": mean, "median_ms": statistics.median(lat),
                      "p95_ms": sorted(lat)[math.ceil(0.95 * len(lat)) - 1], "images_per_second": 1000 / mean}
        check(len(timing) == run["images"] and all(abs(recomputed[k] - float(row[k])) <= 0.00051 for k in TIME),
              f"{model}: timing recomputed from timing.csv ({len(timing)} rows): mean {mean:.1f} ms, "
              f"median {recomputed['median_ms']:.1f}, p95 {recomputed['p95_ms']:.1f}")
        check([t["file_name"] for t in timing] == [im["file_name"] for im in gt["images"]],
              f"{model}: timing.csv lists the same images in the same order as the label file")
        out["models"][model]["first_100_ms"] = statistics.mean(lat[:100])
        out["models"][model]["rest_ms"] = statistics.mean(lat[100:])

        # 6. score the saved predictions again
        pred_path = folder / "predictions.json"
        if rescore and pred_path.is_file():
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            preds = read_json(pred_path)
            per_image = Counter(p["image_id"] for p in preds)
            inside = all(p["bbox"][0] >= 0 and p["bbox"][1] >= 0
                         and p["bbox"][0] + p["bbox"][2] <= by_image[p["image_id"]]["width"] + 1e-6
                         and p["bbox"][1] + p["bbox"][3] <= by_image[p["image_id"]]["height"] + 1e-6 for p in preds)
            check(max(per_image.values()) <= 100 and {p["category_id"] for p in preds} <= set(names)
                  and all(0 <= p["score"] <= 1 for p in preds) and inside,
                  f"{model}: {len(preds)} predictions, at most 100 per image, only scored classes, boxes inside the image")
            with redirect_stdout(io.StringIO()):
                ref = COCO()
                ref.dataset = read_json(prepared_path)
                ref.createIndex()
                det = ref.loadRes(preds)
                ev = COCOeval(ref, det, "bbox")
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            worst = max(abs(float(s) - float(row[k])) for s, k in zip(ev.stats, ACC))
            check(worst <= 1.5e-6, f"{model}: scored again with pycocotools: AP {ev.stats[0]:.6f}, AP50 {ev.stats[1]:.6f} "
                                   f"(largest difference over the 12 numbers: {worst:.1e})")
        elif rescore:
            note(f"{model}: no predictions.json in this folder, so AP could not be scored again")
    return out


def compare(results):
    print("\n=== settings across runs")
    names = list(results)
    runs = {n: results[n]["run"] for n in names}
    first = runs[names[0]]
    check(all(r["protocol"] == first["protocol"] for r in runs.values()), f"same protocol everywhere: {first['protocol']}")
    for model in first["models"]:
        same = all(r["models"][model]["checkpoint_sha256"] == first["models"][model]["checkpoint_sha256"] for r in runs.values())
        check(same, f"same {model} weight file everywhere ({first['models'][model]['checkpoint']}, SHA-256 equal)")
    check(all(r["models"]["detr"].get("source_commit") == first["models"]["detr"].get("source_commit") for r in runs.values()),
          "same DETR source commit everywhere")
    check(all(r["warmup_per_model"] == first["warmup_per_model"] and r["batch_size"] == first["batch_size"]
              and r["pycocotools"] == first["pycocotools"] for r in runs.values()),
          f"same warm-up ({first['warmup_per_model']}), batch size ({first['batch_size']}) and pycocotools ({first['pycocotools']})")
    common = [n for n in names if runs[n]["class_set"] == "common"]
    check(all(runs[n]["categories"] == runs[common[0]]["categories"] for n in common),
          "runs with the common class set score the same classes: " + ", ".join(common))
    for key in ["dataset", "class_set", "images", "hardware", "torch_threads", "python", "torch", "torchvision", "platform", "split_source"]:
        values = {n: runs[n][key] for n in names}
        if len(set(map(str, values.values()))) > 1:
            note(f"{key} differs: " + "; ".join(f"{n} = {v}" for n, v in values.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "RUN_DIR", "PREPARED_JSON"))
    p.add_argument("--rescore", action="store_true", help="score predictions.json again where it exists (slow)")
    args = p.parse_args()
    results = {name: check_run(name, Path(run_dir), Path(prepared), args.rescore) for name, run_dir, prepared in args.run}
    compare(results)
    print(f"\n{'ALL CHECKS PASSED' if not FAILS else str(len(FAILS)) + ' CHECK(S) FAILED'}")
    for f in FAILS:
        print("  FAILED: " + f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
