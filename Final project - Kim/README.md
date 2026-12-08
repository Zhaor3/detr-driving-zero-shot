# DETR on KITTI and BDD100K

This project runs the original PyTorch DETR ResNet-50 from Carion et al. with the authors’ COCO checkpoint. The comparison model is torchvision Faster R-CNN ResNet-50-FPN V2 with its COCO_V1 checkpoint. Both models are evaluated zero-shot using their COCO weights, with no training or fine-tuning on the driving datasets.

## 1. Set up your computer

Use 64-bit Python 3.12. Open a terminal inside the extracted **Final project - Kim** folder. First-time setup downloads Python packages, the original DETR source at a fixed commit, and about 330 MB of combined model weights. The project stores source and weights in `assets/`. Once setup is complete, evaluation can run offline with local inputs.

### Windows PowerShell

`py -3.12 --version` should report Python 3.12. If needed, install Python 3.12. [Python downloads](https://www.python.org/downloads/)

```powershell
py -3.12 -m venv .venv
Set-Alias -Name python -Value (Join-Path $PWD '.venv\Scripts\python.exe')
python -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r requirements.txt
python run.py setup --device cpu
```

Run the `Set-Alias` line again when opening a new PowerShell window in this folder. For an NVIDIA GPU, use the official CUDA wheel index appropriate for the machine in place of the CPU index when creating a fresh `.venv`. For example, PyTorch 2.8.0 lists `https://download.pytorch.org/whl/cu126`. Use `--device cuda` for setup and evaluation after installing a CUDA wheel. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/#v280)

### Apple Silicon Mac

Use a native arm64 Python 3.12 installation. `python3.12 --version` checks the version. CPU mode uses the same execution path for both models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0
python -m pip install --no-cache-dir -r requirements.txt
python run.py setup --device cpu
```

Run `source .venv/bin/activate` again in each new terminal. The pinned macOS PyTorch wheel is for Apple Silicon. An Intel Mac can run the project using a compatible x64 Linux environment or by using a teammate’s Windows/Linux machine.

`setup` runs one synthetic image through each detector and prints `ready` when inference succeeds. Add `--model detr` to install and check only DETR. The evaluation command uses `--device auto` by default, which chooses CUDA if available and CPU otherwise.

## 2. Prepare the inputs

You can keep the data under `data/` inside this folder using the paths below. If you have the data elsewhere, substitute your own paths in quotes. The project reads the original files and writes converted labels under `prepared/`.

| Teammate | Inputs |
|---|---|
| KITTI lead | The labeled `training/image_2/` PNGs, the matching `training/label_2/` TXT files, and a validation split TXT with one image ID per line, such as `000123`. Use one agreed holdout list for both detectors. |
| BDD100K lead | The detection validation JPGs and matching native detection JSON, commonly `det_val.json` or `bdd100k_labels_images_val.json`. Each frame has a `name` and its detection labels use `category` and `box2d`. |
| Kim | Share these project files and agree on a common class set and a single machine and device for headline speed comparisons. |

KITTI validation comes from the labeled training release because the official test labels are held by the benchmark. BDD100K uses its labeled detection validation split. Keep each dataset’s exact split with the results. [KITTI 2D benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) · [BDD100K label format](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)

**KITTI**

```sh
python run.py prepare --dataset kitti --images "data/KITTI/training/image_2" --labels "data/KITTI/training/label_2" --split "data/KITTI/val.txt" --name kitti_val
```

**BDD100K**

```sh
python run.py prepare --dataset bdd100k --images "data/BDD100K/images/100k/val" --labels "data/BDD100K/labels/det_val.json" --name bdd_val
```

The default **common** class set uses these COCO IDs for both datasets.

| Output class | COCO ID | KITTI label | BDD100K label |
|---|---:|---|---|
| person | 1 | Pedestrian | pedestrian |
| car | 3 | Car | car |
| truck | 8 | Truck | truck |

KITTI `DontCare` regions become COCO crowd regions for all evaluated classes. `Van` and `Person_sitting` are ignored for car and person respectively. `Cyclist` has a combined rider-and-bicycle box and is outside this protocol. BDD100K `rider` is treated as an ignored region for person. Explicit BDD ignore or crowd flags are carried over for supported classes. This mapping uses COCO crowd overlap rules and includes all KITTI difficulty levels together.

For an expanded BDD100K experiment, add `--class-set bdd-overlap` and use a new `--name`, such as `bdd_val_more`. It adds bicycle, motorcycle, bus, train and traffic light. Generic traffic signs and rider are outside that score. Use the common class set for the main KITTI–BDD100K comparison.

## 3. Run both detectors

Start with 20 images to check your input paths and preview the reports. Both detectors evaluate the same frames. The first `--overlays` images get visual previews.

```sh
python run.py evaluate --model both --device cpu --images "data/KITTI/training/image_2" --annotations "prepared/kitti_val.json" --name kitti_check --limit 20 --overlays 5
python run.py evaluate --model both --device cpu --images "data/BDD100K/images/100k/val" --annotations "prepared/bdd_val.json" --name bdd_check --limit 20 --overlays 5
```

For the full experiment, omit `--limit` and use a new run name. `--model detr` or `--model fasterrcnn` runs a single detector.

```sh
python run.py evaluate --model both --device cpu --images "data/KITTI/training/image_2" --annotations "prepared/kitti_val.json" --name kitti_full --overlays 10
python run.py evaluate --model both --device cpu --images "data/BDD100K/images/100k/val" --annotations "prepared/bdd_val.json" --name bdd_full --overlays 10
```

Estimate full-run inference time from `mean_ms × image count ÷ 1000` for each detector, then allow for file reading and scoring. Use `--device cuda` in both commands on your configured NVIDIA machine if desired. If a smoke selection has no positive boxes, increase `--limit`. Choose a new name if a completed run already exists.

## 4. Read the output

| File in `runs/<name>/` | How to use it |
|---|---|
| `comparison.csv` | Open this first. Each model has one row with overall AP, AP by size, recall and timing. |
| `run.json` | Check the dataset, class set, image count, annotation SHA-256, model weights, hardware, software and warm-up count. |
| `<model>/per_class.csv` | Compare class-specific AP and positive box counts. Small counts make comparisons less stable. |
| `<model>/metrics.json` and `coco_summary.txt` | Use the machine-readable and standard evaluator summaries for plots and reproducibility. |
| `<model>/predictions.json` | COCO predictions with image ID, category ID, confidence and absolute `[x, y, width, height]`. Match image IDs to filenames in the prepared JSON. |
| `<model>/timing.csv` | Inspect per-image latency and dimensions. Compare the same image set on the same hardware. |
| `<model>/overlays/*.jpg` | Inspect annotated boxes on the left and predictions on the right. Green marks positive ground truth, amber marks ignored regions and blue marks predictions. The display threshold defaults to 0.5 and applies only to previews. |

**AP** is average precision across box IoU thresholds from 0.50 to 0.95. IoU is intersection area divided by union area. AP50 uses IoU 0.50 and AP75 uses 0.75. Higher is better. Multiply decimal AP by 100 for AP points. A change from 0.30 to 0.35 is +5 AP points. `AR100` summarizes recall over the same IoUs with COCO’s 100-detection setting. An empty CSV cell or JSON `null` indicates no eligible ground truth for that metric. [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

**AP by size** uses original-image box area. The COCO cutoffs are 32² and 96² pixels. Differences in image resolution and class mix can influence size-bin comparisons. Compare `AP_small`, `AP_medium` and `AP_large` within each dataset and inspect overlays for failure cases.

**Latency** is measured at batch size one after five untimed warm-up passes per model by default. It covers preprocessing after RGB decode, device transfer, the forward pass, model postprocessing and transfer of detections to CPU. File I/O, class filtering, scoring and preview export are outside the timing window. `p95_ms` is the 95th-percentile latency. `images_per_second` is 1000 divided by mean latency. Match hardware, device, thread count and split for direct timing comparisons.

Report **zero-shot COCO-style AP on KITTI and BDD100K** with the class set and split in the table caption. Official leaderboard scores use dataset-specific definitions. The Faster R-CNN result provides context for the experiment. The comparison reflects both model architecture and differences in training recipes.

## 5. Share with the group

Upload the project ZIP or the folder containing this README, `requirements.txt`, and the Python files. Each teammate should extract a local copy, create their own `.venv`, and run setup on their machine. Omit `.venv`, raw datasets and generated caches from a code-only upload. Setup retrieves the published model files again when needed.

Send back `comparison.csv`, `run.json`, and each model’s `per_class.csv` for the full run. Keep the prepared JSON and KITTI split list with the results so the group can reproduce them.

## References

- Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020. [Paper](https://arxiv.org/abs/2005.12872)
- Official DETR R50 and its 500-epoch COCO checkpoint. [Original repository](https://github.com/facebookresearch/detr) · [Pinned source](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0)
- Torchvision Faster R-CNN ResNet-50-FPN V2. [Model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

