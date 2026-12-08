"""Measure DETR's inference time, with nothing else running.

The images are loaded and preprocessed first. Then the model is run on them one at a
time (batch size 1), back to back, and only the model's forward pass is timed. This is
the usual way to report a detector's speed (the DETR paper reports 28 FPS on a V100 GPU).
The time to load and resize an image, and to turn the output into boxes, is reported too.

Usage:
    python time_detr.py --images <image_dir> --gt <coco_json> --out <timing.json>
                        [--model detr_resnet50] [--weights <dir>] [--n 300] [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as F
from PIL import Image

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
WARMUP = 20


def detr_size(w, h, size=800, max_size=1333):
    """Same resize rule as datasets/transforms.py in the DETR repo. Returns (new_h, new_w)."""
    if max_size is not None:
        lo, hi = float(min(w, h)), float(max(w, h))
        if hi / lo * size > max_size:
            size = int(round(max_size * lo / hi))
    if (w <= h and w == size) or (h <= w and h == size):
        return h, w
    if w < h:
        return int(size * h / w), size
    return size, int(size * w / h)


def stats(ms):
    ms = np.asarray(ms)
    return {"mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)), "std_ms": float(ms.std())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="detr_resnet50")
    p.add_argument("--weights", default=None)
    p.add_argument("--n", type=int, default=300, help="number of images to time")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    with open(args.gt, encoding="utf-8") as f:
        images = json.load(f)["images"][:args.n + WARMUP]

    if args.weights:
        torch.hub.set_dir(args.weights)
    model, postprocess = torch.hub.load("facebookresearch/detr", args.model, pretrained=True,
                                        return_postprocessor=True, trust_repo=True)
    device = torch.device(args.device)
    model.to(device).eval()
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True

    def sync():
        if cuda:
            torch.cuda.synchronize()

    # 1) load and preprocess (timed on its own)
    tensors, sizes, t_pre = [], [], []
    for info in images:
        t0 = time.perf_counter()
        img = Image.open(Path(args.images) / info["file_name"]).convert("RGB")
        w, h = img.size
        new_h, new_w = detr_size(w, h)
        x = F.normalize(F.to_tensor(F.resize(img, [new_h, new_w])), MEAN, STD)
        t_pre.append((time.perf_counter() - t0) * 1000)
        tensors.append(x)
        sizes.append((h, w))

    # 2) model, one image at a time, back to back
    t_model, t_post = [], []
    with torch.inference_mode():
        for i, (x, (h, w)) in enumerate(zip(tensors, sizes)):
            x = x.to(device)[None]
            size = torch.tensor([[h, w]], device=device)
            sync()
            t0 = time.perf_counter()
            out = model(x)
            sync()
            t1 = time.perf_counter()
            postprocess(out, size)
            sync()
            t2 = time.perf_counter()
            if i >= WARMUP:
                t_model.append((t1 - t0) * 1000)
                t_post.append((t2 - t1) * 1000)
            elif i == WARMUP - 1 and cuda:
                torch.cuda.reset_peak_memory_stats()  # leave the warm-up out of the memory number

    m = stats(t_model)
    timing = {
        "model": args.model,
        "images_timed": len(t_model),
        "warmup_images_skipped": WARMUP,
        "batch_size": 1,
        "precision": "float32",
        "input_size_hw": list(tensors[0].shape[1:]),
        "model_forward": m,
        "fps_model_only": 1000 / m["mean_ms"],
        "postprocess": stats(t_post),
        "preprocess_cpu_load_resize_normalize": stats(t_pre[WARMUP:]),
        "fps_end_to_end": 1000 / (m["mean_ms"] + np.mean(t_post) + np.mean(t_pre[WARMUP:])),
        "parameters_million": sum(p.numel() for p in model.parameters()) / 1e6,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "gpu_memory_peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
