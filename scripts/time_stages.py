"""Split the team code's time per image into its steps, for KITTI and BDD100K images.

Usage (run with the Python of the team code, from any folder):
    python time_stages.py <team_code_dir> <out_json> NAME=<image_dir> [NAME=<image_dir> ...] [--n 300]

The team code (Kim's run.py) reports one number per image: resize and normalize the image
on the CPU, copy it to the GPU, run the model, turn the output into boxes, copy the boxes
back. This script uses the same model classes from the team code (nothing in the team code
is changed) and puts a stopwatch around each step, so we can see where the time goes and
why a KITTI image (half the pixels of a BDD100K image) does not take half the time.

The steps are timed one after another with a GPU sync in between, so the total here is a
little higher than the team code's number. Use it for the shares, not as a new headline.
"""
import json
import statistics
import sys
import time
from pathlib import Path


def main():
    args = sys.argv[1:]
    n = 300
    if "--n" in args:
        i = args.index("--n")
        n = int(args[i + 1])
        del args[i:i + 2]
    team_dir, out_path = Path(args[0]), Path(args[1])
    sets = dict(a.split("=", 1) for a in args[2:])

    sys.path.insert(0, str(team_dir))
    import torch
    from PIL import Image
    import detectors

    device, info = detectors.configure_device("cuda")
    sync = torch.cuda.synchronize
    out = {"hardware": info["hardware"], "torch": info["torch"], "torch_threads": info["torch_threads"],
           "images_per_set": n, "note": "median milliseconds per image", "sets": {}}

    for model_name in detectors.MODEL_NAMES:
        det = detectors.create_model(model_name, device)
        for set_name, folder in sets.items():
            files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".png"))[:n + 5]
            rows = []
            for k, path in enumerate(files):
                image = Image.open(path).convert("RGB")
                image.load()
                with torch.inference_mode():
                    sync()
                    t0 = time.perf_counter()
                    if model_name == "detr":
                        # same steps as Detr.predict in the team code
                        width, height = image.size
                        short, long = sorted((width, height))
                        target = max(1, min(800, round(1333 * short / long)))
                        resized = image
                        if short != target:
                            size = (target, int(target * height / width)) if width < height \
                                else (int(target * width / height), target)
                            resized = image.resize(size, Image.Resampling.BILINEAR)
                        tensor = det.normalize(resized)
                        t1 = time.perf_counter()
                        tensor = tensor.to(device)
                        sync()
                        t2 = time.perf_counter()
                        raw = det.model([tensor])
                        sync()
                        t3 = time.perf_counter()
                        result = det.postprocess(raw, torch.tensor([[height, width]], device=device))[0]
                    else:
                        # same steps as FasterRcnn.predict; the resize happens inside the model, on the GPU
                        tensor = det.transform(image)
                        t1 = time.perf_counter()
                        tensor = tensor.to(device)
                        sync()
                        t2 = time.perf_counter()
                        result = det.model([tensor])[0]
                        sync()
                        t3 = time.perf_counter()
                    boxes = result["boxes"].cpu().tolist()
                    scores = result["scores"].cpu().tolist()
                    labels = result["labels"].cpu().tolist()
                    sync()
                    t4 = time.perf_counter()
                if k >= 5:                                   # 5 warm-up images, as in the team code
                    rows.append([1000 * (b - a) for a, b in ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t0, t4))])
            med = [statistics.median(col) for col in zip(*rows)]
            entry = {"image_size": list(image.size), "images": len(rows),
                     "prepare_on_cpu_ms": med[0], "copy_to_gpu_ms": med[1], "model_ms": med[2],
                     "boxes_out_ms": med[3], "total_ms": med[4]}
            out["sets"].setdefault(set_name, {})[model_name] = entry
            print(f"{model_name:10s} {set_name:8s} {image.size}  prepare {med[0]:5.1f}  to GPU {med[1]:4.1f}  "
                  f"model {med[2]:5.1f}  boxes out {med[3]:4.1f}  total {med[4]:5.1f} ms", flush=True)
        del det
        torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
