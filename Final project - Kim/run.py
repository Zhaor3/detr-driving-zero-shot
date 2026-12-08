"""Prepare KITTI/BDD100K and benchmark pretrained detectors."""

import argparse
import math
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from data import clipped_box, image_path, load_prepared, prepare, write_json
from detectors import MODEL_NAMES, configure_device, cpu_predictions, create_model, selected_models, sha256
from scoring import evaluate_boxes, make_overlay, write_csv


ROOT = Path(__file__).resolve().parent


def project_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise argparse.ArgumentTypeError("Use 1–80 letters, digits, hyphens or underscores.")
    # Windows reserves these names even when followed by a file extension.
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", value, flags=re.IGNORECASE):
        raise argparse.ArgumentTypeError("Choose a name that is not reserved on Windows.")
    return value


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.")
    return number


def positive(value):
    number = nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def probability(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Expected a number from 0 to 1.")
    return number


def model_options(parser):
    parser.add_argument("--model", choices=(*MODEL_NAMES, "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive, help="Number of PyTorch CPU threads.")


def command_line():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup_parser = sub.add_parser("setup", help="Download and smoke-test the official models.")
    model_options(setup_parser)

    prep_parser = sub.add_parser("prepare", help="Convert the dataset's native labels to project COCO JSON.")
    prep_parser.add_argument("--dataset", choices=("kitti", "bdd100k"), required=True)
    prep_parser.add_argument("--images", type=Path, required=True, help="Folder containing the evaluated images.")
    prep_parser.add_argument("--labels", type=Path, required=True, help="KITTI label_2 folder or BDD detection JSON.")
    prep_parser.add_argument("--split", type=Path, help="KITTI text file containing one validation ID per line.")
    prep_parser.add_argument("--class-set", choices=("common", "bdd-overlap"), default="common")
    prep_parser.add_argument("--name", type=project_name, required=True, help="Write prepared/NAME.json.")

    eval_parser = sub.add_parser("evaluate", help="Run detection and write AP, timing and predictions.")
    model_options(eval_parser)
    eval_parser.add_argument("--images", type=Path, required=True)
    eval_parser.add_argument("--annotations", type=Path, required=True, help="JSON produced by prepare.")
    eval_parser.add_argument("--name", type=project_name, required=True, help="Write runs/NAME/.")
    eval_parser.add_argument("--limit", type=positive, help="Evaluate the first N images for a smoke run.")
    eval_parser.add_argument("--warmup", type=nonnegative, default=5, help="Untimed passes per detector.")
    eval_parser.add_argument("--overlays", type=nonnegative, default=0, help="Save previews for the first N images.")
    eval_parser.add_argument("--overlay-score", type=probability, default=0.5, help="Threshold for previews only.")
    return parser.parse_args()


def setup(args):
    device, _ = configure_device(args.device, args.threads)
    sample = Image.new("RGB", (640, 384), (110, 130, 150))
    for name in selected_models(args.model):
        detector = create_model(name, device)
        boxes, scores, labels = cpu_predictions(detector, sample, device)
        valid = (
            0 < len(boxes) == len(scores) == len(labels) <= 100
            and all(len(box) == 4 and all(map(math.isfinite, box)) for box in boxes)
            and all(0 <= score <= 1 for score in scores)
        )
        if not valid or (name == "detr" and len(boxes) != 100):
            raise RuntimeError(f"{name} returned unexpected smoke-test outputs.")
        print(f"{name}: ready on {device}. Smoke-test ran and returned {len(boxes)} boxes.", flush=True)
        del detector


def prepare_annotations(args):
    folder = ROOT / "prepared"
    destination = folder / f"{args.name}.json"
    if destination.exists():
        raise ValueError(f"{destination} already exists. Choose a new --name.")
    dataset = prepare(args.dataset, args.images, args.labels, args.split, args.class_set)
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=folder) as temporary:
        staged = Path(temporary) / destination.name
        write_json(staged, dataset)
        # Reserve the destination without overwriting another conversion.
        with destination.open("xb"):
            pass
        try:
            staged.replace(destination)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    positives = sum(not ann["iscrowd"] for ann in dataset["annotations"])
    print(f"Prepared {len(dataset['images'])} images and {positives} positive boxes in {destination}")


def open_rgb(root, frame):
    with Image.open(image_path(root, frame["file_name"])) as source:
        if source.size != (frame["width"], frame["height"]):
            raise ValueError(f"Image dimensions changed since preparation: {frame['file_name']}")
        return source.convert("RGB")


def mapped_predictions(raw, frame, categories):
    boxes, scores, labels = raw
    detections = []
    for raw_box, score, label in zip(boxes, scores, labels, strict=True):
        if label not in categories:
            continue
        bbox = clipped_box(raw_box, frame["width"], frame["height"])
        if bbox is not None and math.isfinite(score):
            detections.append({
                "image_id": frame["id"], "category_id": label,
                "bbox": bbox, "score": score,
            })
    return detections


def run_model(name, detector, device, gt, args, destination):
    categories = {category["id"]: category["name"] for category in gt["categories"]}
    frames = gt["images"]
    first = open_rgb(args.images, frames[0])
    for _ in range(args.warmup):
        cpu_predictions(detector, first, device)
    previews = destination / "overlays"
    truth_by_id = defaultdict(list)
    if args.overlays:
        previews.mkdir()
        preview_ids = {frame["id"] for frame in frames[:args.overlays]}
        for ann in gt["annotations"]:
            if ann["image_id"] in preview_ids:
                truth_by_id[ann["image_id"]].append(ann)
    predictions, timings = [], []
    for index, frame in enumerate(frames, 1):
        image = first if index == 1 else open_rgb(args.images, frame)
        start = time.perf_counter()
        raw = cpu_predictions(detector, image, device)
        latency_ms = (time.perf_counter() - start) * 1000
        detections = mapped_predictions(raw, frame, categories)
        predictions.extend(detections)
        timings.append({
            "image_id": frame["id"], "file_name": frame["file_name"],
            "width": frame["width"], "height": frame["height"], "latency_ms": latency_ms,
        })
        if index <= args.overlays:
            preview = make_overlay(image, truth_by_id[frame["id"]], detections, categories, args.overlay_score)
            preview.save(previews / f"{frame['id']:06d}-{Path(frame['file_name']).stem}.jpg", quality=91)
        if index == 1 or index % 50 == 0 or index == len(frames):
            print(f"{name}: {index}/{len(frames)} images", flush=True)

    # COCO.loadRes may add internal fields to these records. Save the clean export first.
    write_json(destination / "predictions.json", predictions)
    write_csv(destination / "timing.csv", timings)
    metrics, per_class, report = evaluate_boxes(gt, predictions)
    latencies = [row["latency_ms"] for row in timings]
    mean_ms = statistics.mean(latencies)
    timing = {
        "mean_ms": round(mean_ms, 3), "median_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1], 3),
        "images_per_second": round(1000 / mean_ms, 3),
    }
    write_csv(destination / "per_class.csv", per_class)
    (destination / "coco_summary.txt").write_text(report, encoding="utf-8")
    write_json(destination / "metrics.json", {"accuracy": metrics, "timing": timing})
    return {"model": name, "images": len(frames), **metrics, **timing}


def evaluate(args):
    try:
        scoring_version = version("pycocotools")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(name="pycocotools") from error

    gt = load_prepared(args.annotations, args.limit)
    device, environment = configure_device(args.device, args.threads)
    base = ROOT / "runs"
    destination = base / args.name
    if destination.exists():
        raise ValueError(f"{destination} already exists. Choose a new --name.")
    base.mkdir(exist_ok=True)
    print(f"Evaluating {len(gt['images'])} images on {device}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".run-", dir=base) as temporary:
        stage = Path(temporary) / args.name
        stage.mkdir()
        manifest = {
            **gt["info"], **environment, "images": len(gt["images"]),
            "pycocotools": scoring_version, "box_format": "xywh in original image pixels",
            "categories": gt["categories"], "annotation_file": args.annotations.name,
            "annotation_sha256": sha256(args.annotations), "limit": args.limit,
            "warmup_per_model": args.warmup, "batch_size": 1, "overlays": args.overlays,
            "overlay_score": args.overlay_score, "models": {},
        }
        comparison = []
        for name in selected_models(args.model):
            folder = stage / name
            folder.mkdir()
            detector = create_model(name, device)
            manifest["models"][name] = detector.metadata
            comparison.append(run_model(name, detector, device, gt, args, folder))
            del detector
        write_csv(stage / "comparison.csv", comparison)
        write_json(stage / "run.json", manifest)
        stage.rename(destination)
    print(f"Saved {destination / 'comparison.csv'}")


if __name__ == "__main__":
    args = command_line()
    try:
        {"setup": setup, "prepare": prepare_annotations, "evaluate": evaluate}[args.command](args)
    except ModuleNotFoundError as error:
        sys.exit(f"Missing Python package: {error.name}. Follow the installation steps in README.md.")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(f"{type(error).__name__}: {error}")

