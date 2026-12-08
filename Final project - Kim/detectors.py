"""Load the authors' original DETR and the torchvision Faster R-CNN baseline."""

import argparse
import hashlib
import importlib
import platform
import re
import shutil
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DETR_COMMIT = "29901c51d7fe8712168b8d0d64351170bc0f83e0"
DETR_SOURCE_URL = f"https://codeload.github.com/facebookresearch/detr/zip/{DETR_COMMIT}"
DETR_WEIGHT_URL = "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth"
MODEL_NAMES = ("detr", "fasterrcnn")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(url):
    filename = Path(urlparse(url).path).name
    prefix = re.search(r"-([0-9a-f]{8,64})\.(?:pth|pt)$", filename)[1]
    path = ASSETS / "torch" / "hub" / "checkpoints" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        import torch

        print(f"Downloading {filename} to assets/", flush=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=prefix, progress=True)
    digest = sha256(path)
    if not digest.startswith(prefix):
        raise ValueError(f"Checkpoint hash failed. Remove {path} and rerun setup.")
    return path, digest


def detr_source():
    source = ASSETS / "source" / f"detr-{DETR_COMMIT}"
    if (source / "hubconf.py").is_file():
        return source
    source.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the pinned original DETR source to assets/", flush=True)
    with tempfile.TemporaryDirectory(prefix=".detr-", dir=source.parent) as temporary:
        stage = Path(temporary)
        archive = stage / "detr.zip"
        request = Request(DETR_SOURCE_URL, headers={"User-Agent": "driving-detr-course-project"})
        with urlopen(request, timeout=60) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with zipfile.ZipFile(archive) as package:
            package.extractall(stage)
        candidate = stage / source.name
        if not (candidate / "hubconf.py").is_file():
            raise ValueError("The downloaded DETR archive did not contain the expected source tree.")
        try:
            candidate.rename(source)
        except OSError:
            if not (source / "hubconf.py").is_file():
                raise
    return source


@contextmanager
def on_import_path(path):
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path.remove(str(path))


class Detr:
    def __init__(self, device):
        import torch
        from torchvision import transforms

        source = detr_source()
        weights, digest = checkpoint(DETR_WEIGHT_URL)
        with on_import_path(source):
            hub = importlib.import_module("hubconf")
            backbone = importlib.import_module("models.backbone")
            if Path(hub.__file__).resolve() != source / "hubconf.py":
                raise RuntimeError("Another hubconf module is already loaded. Run this project in a fresh process.")
            # The original builder normally loads ImageNet first. The complete COCO
            # state below replaces every parameter, so skip that extra download.
            with patch.object(backbone, "is_main_process", return_value=False):
                self.model, self.postprocess = hub.detr_resnet50(return_postprocessor=True)
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(device).eval()
        self.postprocess.to(device).eval()
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.device = device
        self.metadata = {
            "name": "Original DETR R50 (500 epochs, COCO)",
            "source_commit": DETR_COMMIT, "checkpoint": weights.name,
            "checkpoint_url": DETR_WEIGHT_URL, "checkpoint_sha256": digest,
            "resize": "short side 800, long side at most 1333",
        }

    def predict(self, image):
        import torch
        from PIL import Image

        width, height = image.size
        short, long = sorted((width, height))
        target = min(800, round(1333 * short / long))
        target = max(1, target)
        if short != target:
            if width < height:
                resized = (target, int(target * height / width))
            else:
                resized = (int(target * width / height), target)
            image = image.resize(resized, Image.Resampling.BILINEAR)
        tensor = self.normalize(image).to(self.device)
        size = torch.tensor([[height, width]], device=self.device)
        return self.postprocess(self.model([tensor]), size)[0]


class FasterRcnn:
    def __init__(self, device):
        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        path, digest = checkpoint(weights.url)
        torch.hub.set_dir(str(ASSETS / "torch" / "hub"))
        self.model = fasterrcnn_resnet50_fpn_v2(
            weights=weights, box_score_thresh=0.0, box_detections_per_img=100,
        ).to(device).eval()
        self.transform = weights.transforms()
        self.device = device
        self.metadata = {
            "name": "Torchvision Faster R-CNN ResNet-50-FPN V2 (COCO_V1)",
            "checkpoint": path.name, "checkpoint_url": weights.url, "checkpoint_sha256": digest,
            "resize": "torchvision default short side 800, long side at most 1333",
        }

    def predict(self, image):
        tensor = self.transform(image).to(self.device)
        return self.model([tensor])[0]


def selected_models(selection):
    return MODEL_NAMES if selection == "both" else (selection,)


def create_model(name, device):
    return Detr(device) if name == "detr" else FasterRcnn(device)


def configure_device(requested, threads=None):
    import torch
    import torchvision

    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation. Use --device cpu.")
    if threads is not None:
        torch.set_num_threads(threads)
    return device, {
        "device": device, "hardware": torch.cuda.get_device_name(0) if device == "cuda"
        else platform.processor() or platform.machine(),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "torch_threads": torch.get_num_threads(),
    }


def cpu_predictions(detector, image, device):
    import torch

    with torch.inference_mode():
        output = detector.predict(image)
        boxes = output["boxes"].detach().cpu().tolist()
        scores = output["scores"].detach().cpu().tolist()
        labels = output["labels"].detach().cpu().tolist()
    if device == "cuda":
        torch.cuda.synchronize()
    return boxes, scores, labels

