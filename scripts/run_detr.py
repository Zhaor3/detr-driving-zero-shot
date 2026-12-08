"""Run the original pretrained DETR on a set of images and time it.

The model code and weights come from the authors' repo (facebookresearch/detr) through
torch.hub. Preprocessing is the same as the paper's evaluation: resize so the short side
is 800 (long side at most 1333), then ImageNet normalization. One image at a time
(batch size 1). All 100 predictions per image are saved, with no score threshold.

Works for any dataset that has a COCO-style ground-truth file (BDD100K, KITTI, ...).

Usage:
    python run_detr.py --images <image_dir> --gt <coco_json> --out <output_dir>
                       [--model detr_resnet50] [--weights <dir>] [--limit N]
                       [--device cuda] [--amp]

Output in <output_dir>:
    detections.npz   image_id, category_id, score, bbox (x, y, w, h) for every prediction
    timing.json      inference time numbers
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
WARMUP = 20  # first images are slower (GPU warm-up), so they are left out of the timing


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


class Images(torch.utils.data.Dataset):
    def __init__(self, image_dir, images):
        self.image_dir = Path(image_dir)
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        t0 = time.perf_counter()
        img = Image.open(self.image_dir / info["file_name"]).convert("RGB")
        w, h = img.size
        new_h, new_w = detr_size(w, h)
        x = F.normalize(F.to_tensor(F.resize(img, [new_h, new_w])), MEAN, STD)
        return x, info["id"], h, w, time.perf_counter() - t0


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
    p.add_argument("--weights", default=None, help="folder for the downloaded code and weights")
    p.add_argument("--limit", type=int, default=0, help="only use the first N images")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true", help="mixed precision (not used in the paper)")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    with open(args.gt, encoding="utf-8") as f:
        images = json.load(f)["images"]
    if args.limit:
        images = images[:args.limit]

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

    loader = torch.utils.data.DataLoader(Images(args.images, images), batch_size=None,
                                         shuffle=False, num_workers=args.workers,
                                         pin_memory=cuda)

    ids, labels, scores, boxes = [], [], [], []
    t_pre, t_model, t_post = [], [], []
    input_sizes = set()
    t_start = time.perf_counter()
    with torch.inference_mode():
        for i, (x, image_id, h, w, pre) in enumerate(loader):
            x = x.to(device, non_blocking=True)[None]
            size = torch.tensor([[h, w]], device=device)
            sync()
            t0 = time.perf_counter()
            with torch.autocast(device.type, enabled=args.amp):
                out = model(x)
            sync()
            t1 = time.perf_counter()
            res = postprocess(out, size)[0]
            sync()
            t2 = time.perf_counter()

            if i >= WARMUP:
                t_pre.append(pre * 1000)
                t_model.append((t1 - t0) * 1000)
                t_post.append((t2 - t1) * 1000)
            input_sizes.add((int(x.shape[2]), int(x.shape[3])))

            b = res["boxes"].float().cpu().numpy()
            b[:, 2:] -= b[:, :2]  # x1 y1 x2 y2 -> x y w h
            boxes.append(b)
            scores.append(res["scores"].float().cpu().numpy())
            labels.append(res["labels"].cpu().numpy())
            ids.append(np.full(len(b), int(image_id)))

            if (i + 1) % 1000 == 0 or i + 1 == len(images):
                print(f"{i + 1}/{len(images)}  {time.perf_counter() - t_start:.0f} s  "
                      f"model {np.mean(t_model) if t_model else 0:.1f} ms/img", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "detections.npz",
                        image_id=np.concatenate(ids).astype(np.int32),
                        category_id=np.concatenate(labels).astype(np.int16),
                        score=np.concatenate(scores).astype(np.float32),
                        bbox=np.concatenate(boxes).astype(np.float32))

    m = stats(t_model)
    timing = {
        "model": args.model,
        "images_timed": len(t_model),
        "warmup_images_skipped": WARMUP,
        "batch_size": 1,
        "mixed_precision": args.amp,
        "input_sizes_hw": sorted(input_sizes),
        "model_forward": m,
        "fps_model_only": 1000 / m["mean_ms"],
        "postprocess": stats(t_post),
        "preprocess_cpu_load_resize_normalize": stats(t_pre),
        "fps_end_to_end_estimate": 1000 / (m["mean_ms"] + np.mean(t_post) + np.mean(t_pre)),
        "wall_clock_s_whole_run": time.perf_counter() - t_start,
        "parameters_million": sum(p.numel() for p in model.parameters()) / 1e6,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
