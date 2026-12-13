<div align="center">

# Zero-Shot Evaluation of DETR on KITTI and BDD100K

**How well does the original, COCO-trained DETR detect road users in driving scenes it has never seen?**

DETR vs. Faster R-CNN &bull; Detection accuracy &bull; Inference time &bull; Object size &bull; Day and night &bull; Failure modes

[![Report](https://img.shields.io/badge/Report-PDF-B31B1B)](paper/ROB535_DETR_report.pdf)
[![Poster](https://img.shields.io/badge/Poster-PDF-00274C)](poster/ROB535_DETR_poster.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-{{torchVersion}}-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Datasets](https://img.shields.io/badge/Datasets-KITTI%20%7C%20BDD100K-FFCB05)](#datasets)
[![Setting](https://img.shields.io/badge/Setting-zero--shot-2F65A7)](#how-it-was-evaluated)

Final project for **ROB 535: Self-Driving Cars: Perception and Control**, University of Michigan, Fall 2026

Ruoxiang Zhao &bull; Chichung (Kim) Yiu &bull; Zhaorui (Char) Zhang

![Example detections of DETR and Faster R-CNN on one KITTI image and one BDD100K image](docs/examples.png)

<sub>Top: KITTI. Bottom: BDD100K. Left: DETR. Right: Faster R-CNN. Green boxes are labeled objects the model found (same class, score at least 0.5, IoU at least 0.5). Red dashed boxes are labeled objects it missed.</sub>

[Key results](#key-results) &bull; [Failure modes](#failure-modes-of-detr) &bull; [Method](#how-it-was-evaluated) &bull; [Reproduce](#reproducing-the-results) &bull; [Report and poster](#report-and-poster)

</div>

---

## Why

A self-driving car has to detect other road users early. That means detecting them while they are still far away and cover only a few pixels, and doing so at night.

DETR changed how detectors are built. It predicts a fixed set of boxes directly with a transformer and needs neither anchor boxes nor non-maximum suppression (NMS). The same query-based design is now used in camera-based 3D perception for driving. The DETR paper, however, reports results on COCO only.

This project measures what the pretrained model already does on driving data. We run the original DETR (ResNet-50) and a Faster R-CNN baseline **zero-shot**, with their public COCO weights and no training on driving data, on two datasets that are not in the DETR paper. We compare detection accuracy, inference time and accuracy across object sizes, and we look at where DETR fails.

---

## Key Results

> All numbers in this section come from one protocol for both models (the team code in [`Final project - Kim/`](Final%20project%20-%20Kim)): COCO weights, no training on driving data, and the classes person, car and truck.

| | KITTI | BDD100K |
|---|:---:|:---:|
| **DETR**, AP | {{kittiDetrAP}} | {{bddDetrAP}} |
| **Faster R-CNN**, AP | {{kittiFrcnnAP}} | {{bddFrcnnAP}} |
| Gap in AP points | {{gapKitti}} | {{gapBdd}} |
| DETR, time per image | {{msKittiDetr}} ms | {{msBddDetr}} ms |
| Faster R-CNN, time per image | {{msKittiFrcnn}} ms | {{msBddFrcnn}} ms |
| DETR on **large** objects, share of the baseline's AP | {{ratioKittiL}}% | {{ratioBddL}}% |
| DETR on **small** objects, share of the baseline's AP | {{ratioKittiS}}% | {{ratioBddS}}% |

- **Faster R-CNN is more accurate on both datasets**, by {{gapKitti}} AP on KITTI and by {{gapBdd}} AP on BDD100K.
- **DETR is {{speedMin}} to {{speedMax}} times faster** per image on the same GPU, at {{fpsDetrMin}} to {{fpsDetrMax}} images per second against about {{fpsFrcnn}}.
- **The gap is in the small objects.** On large objects DETR almost matches the baseline. On small BDD100K objects it reaches {{bddDetrAPs}} AP against {{bddFrcnnAPs}}.
- **Night is the second weak point.** From day to night DETR loses {{dropRelDetr}}% of its AP, Faster R-CNN {{dropRelFrcnn}}%.
- **DETR has three recurring failure modes** on BDD100K: missed distant objects, a second "truck" box on cars, and boxes on the hood of the recording car.

### Detection accuracy

<p align="center">
  <img src="poster_figures/poster_1_accuracy.png" alt="AP, AP50 and AP75 of DETR and Faster R-CNN on KITTI and BDD100K" width="85%">
</p>

{{table_main}}

AP in %, time per image in ms on one {{gpuName}} at batch size 1. Bold marks the better model on each dataset.

Both models are far below their COCO scores ({{cocoDetrAP}} AP for DETR and {{cocoFrcnnAP}} AP for Faster R-CNN, as published with the models and not measured by us). Zero-shot transfer to driving data is hard for both.

<details>
<summary><b>AP by class</b></summary>

<p align="center">
  <img src="poster_figures/poster_3_by_class.png" alt="AP by class on KITTI and BDD100K" width="85%">
</p>

{{table_classes}}

The order of the two models is the same for every class on both datasets. Truck is low on KITTI for both models. KITTI has few trucks and labels vans separately, whereas the COCO truck class includes pickup trucks, so this number likely reflects different label definitions more than detector quality.

With all eight classes that BDD100K shares with COCO, the order stays the same: {{eightDetr}} AP for DETR against {{eightFrcnn}} AP for Faster R-CNN.

</details>

### Accuracy by object size

<p align="center">
  <img src="poster_figures/poster_2_sizes.png" alt="AP for small, medium and large objects" width="59%">
  <img src="poster_figures/poster_5_size_gap.png" alt="DETR AP as a share of Faster R-CNN AP, by object size" width="39%">
</p>

DETR is closest to the baseline on large objects and furthest behind on small ones. BDD100K has far more small objects than KITTI ({{smallBdd}}% against {{smallKitti}}% of the scored boxes), which is one reason why the overall gap is larger there.

This pattern agrees with the design of the two models: DETR predicts from a single feature map with stride 32, and the baseline uses a feature pyramid. We did not run an ablation to confirm the cause.

### Inference time, and day against night

<p align="center">
  <img src="poster_figures/poster_4_time.png" alt="Time per image of both models on KITTI and BDD100K" width="45%">
  <img src="poster_figures/poster_6_day_night.png" alt="AP on BDD100K by time of day" width="50%">
</p>

**Inference time.** DETR needs {{msKittiDetr}} ms per image on KITTI and {{msBddDetr}} ms on BDD100K, Faster R-CNN {{msKittiFrcnn}} and {{msBddFrcnn}} ms. Repeated runs on the same images differ by up to {{timingSpread}} ms. The baseline is a heavy model (280 against 86 GFLOPs according to the model providers), so this result holds for these two models. It is not a general statement about transformers and CNNs.

**Day and night.** {{nightShare}}% of the BDD100K validation images are night scenes, and KITTI has none. Night is a second reason, besides object size, for the lower scores on BDD100K.

{{table_daynight}}

---

## Failure Modes of DETR

> This section uses a **second protocol**: DETR only, its confident predictions (score at least 0.5) on BDD100K, and the eight classes that BDD100K shares with COCO, with riders counted as persons ({{errBoxes}} labeled boxes). These numbers should not be mixed with the tables above.

<p align="center">
  <img src="docs/failures.png" alt="Two failure cases of DETR on BDD100K: a car box and a truck box on one car, and a box on the hood" width="85%">
</p>

| Failure mode | What we measured |
|---|---|
| **Missed small objects** | DETR finds {{errRecall}}% of the labeled objects: {{errRecallL}}% of the large ones, {{errRecallM}}% of the medium ones, but only {{errRecallS}}% of the small ones. Below 16 pixels it finds {{tinyRecall}}%, and these objects make up {{tinyShare}}% of all labels. |
| **A second "truck" box on cars** | Only {{truckPrecision}}% of the {{truckPreds}} confident truck predictions are correct. {{truckOnCar}} of them lie on a vehicle that is labeled as a car, and for {{truckOnCarBoth}} of these DETR also predicts a car box on the same vehicle. |
| **Boxes on the hood** | In {{hoodImages}} of the {{bddImages}} images ({{hoodShare}}%), DETR puts a confident vehicle box on the hood or dashboard of the recording car, which BDD100K does not label. |

<p align="center">
  <img src="docs/recall_by_size.png" alt="Share of labeled BDD100K objects that DETR finds, by object size" width="60%">
</p>

<p align="center"><sub>Share of the labeled BDD100K objects that DETR finds, by object size in pixels. The percentage under each size range is its share of all objects.</sub></p>

**NMS does not help.** DETR removes duplicate boxes of one class by design, but the second truck box has a different class. The AP is {{nmsNone}} without NMS, {{nmsSeven}} with class-wise NMS at an IoU threshold of 0.7, {{nmsFive}} at 0.5, and {{nmsAgnostic}} with NMS across classes. This matches the finding of the DETR paper that NMS is not needed.

**What the confident boxes are.** DETR outputs {{errPredPerImage}} confident boxes per image for {{errGtPerImage}} labeled objects.

| Correct | Right class, partial overlap | Nothing labeled there | Object of another class | Second box on a found object |
|:---:|:---:|:---:|:---:|:---:|
| {{errCorrect}}% | {{errPartial}}% | {{errBackground}}% | {{errWrongClass}}% | {{errDuplicate}}% |

**Label conventions also move the scores.** This test uses the team protocol on KITTI. A person box on a KITTI cyclist counts as an error there, because cyclists are dropped and not ignored. If cyclists are scored as ignore regions, the AP rises to {{cycDetrAP}} for DETR and {{cycFrcnnAP}} for Faster R-CNN, and the gap between the models stays about the same ({{cycGap}} AP). The person AP should therefore not be compared between the two datasets.

---

## How It Was Evaluated

```mermaid
flowchart LR
    K["KITTI validation<br/>{{kittiImages}} images"] --> D
    K --> F
    B["BDD100K validation<br/>{{bddImages}} images"] --> D
    B --> F
    D["DETR ResNet-50<br/>COCO weights"] --> P
    F["Faster R-CNN ResNet-50-FPN v2<br/>COCO weights"] --> P
    P["Up to 100 boxes per image<br/>keep person, car, truck"] --> S["COCO metrics<br/>AP, AP50, AP75, AP by size"]
```

| | Setting |
|---|---|
| **Models** | DETR ResNet-50 with the weights of its authors (41M parameters, 100 object queries). Faster R-CNN ResNet-50-FPN "v2" from torchvision (44M parameters). |
| **Training on driving data** | None. Both models keep their public COCO weights. |
| **Classes** | person, car and truck, the three classes that COCO, KITTI and BDD100K all label. |
| **Ignore regions** | KITTI `DontCare`, `Van` (for car) and `Person_sitting` (for person), and BDD100K `rider` (for person). A detection there counts neither as correct nor as wrong. |
| **Input size** | Shorter side 800 pixels, longer side at most 1333, the default of both models. |
| **Metrics** | COCO metrics with pycocotools: AP over IoU 0.50 to 0.95, AP50, AP75, and AP for small, medium and large boxes (under 32×32, between, over 96×96 pixels in the original image). |
| **Timing** | Wall-clock time per image at batch size 1, from resizing the image to the final boxes, after {{warmup}} warm-up images. Reading the file from disk is not included. One workstation: NVIDIA {{gpuName}}, PyTorch {{torchVersion}}. |
| **Check** | KITTI was evaluated on two computers. All COCO AP and AR values of both models agree within {{rerunMaxDiff}} points. |

### Datasets

{{table_datasets}}

Small boxes are under 32×32 pixels and large boxes over 96×96 pixels. The size shares are shares of the scored boxes.

### Two scoring protocols

| | Team protocol | DETR-only analysis |
|---|---|---|
| **Code** | [`Final project - Kim/`](Final%20project%20-%20Kim) (`run.py`) | [`scripts/`](scripts) |
| **Models** | DETR and Faster R-CNN | DETR |
| **Classes** | person, car, truck | the eight classes BDD100K shares with COCO |
| **Riders** | ignore region | counted as persons |
| **Used for** | every table and chart under [Key Results](#key-results) | [Failure Modes of DETR](#failure-modes-of-detr) |

The full check of all results, with every table, is in [TEAM_SUMMARY.md](TEAM_SUMMARY.md). The longer BDD100K write-up is in [BDD100K_results.md](BDD100K_results.md).

---

## Repository Layout

```
detr-driving-zero-shot/
├── Final project - Kim/     Team evaluation code (Kim): run.py, data.py, detectors.py, scoring.py
│   └── runs/                Small result files of each run (metrics, per-class AP, timing)
├── team_drive/char_kitti/   Char's KITTI result files, the KITTI numbers the team reports
├── scripts/                 BDD100K download and labels, DETR-only analysis, figure scripts
├── tools/                   Result checker, summary writers, and the script that writes this page
├── results/
│   ├── bdd100k_team/        BDD100K with the team code: result files, figures, day and night
│   ├── team_check/          Check of all runs, KITTI rerun, timing stages, cyclist test
│   └── bdd100k/             DETR-only analysis: numbers and figures
├── poster_figures/          The charts on this page
├── poster/                  Team poster (.pptx, .pdf) and the two scripts that build it
├── paper/                   Report: main.tex, references.bib, figures, generated numbers, PDF
├── docs/                    Images for this page
├── TEAM_SUMMARY.md          Check of everyone's results, with all tables
└── BDD100K_results.md       The longer BDD100K write-up
```

---

## Reproducing the Results

The commands are written for **Windows PowerShell** and an **NVIDIA GPU**, and are run from the repository folder.

```powershell
git clone https://github.com/Zhaor3/detr-driving-zero-shot.git
```

| Step | What it gives | Needs |
|---|---|---|
| 1. Set up | Two Python environments | Python 3.10 or newer, CUDA build of PyTorch |
| 2. Get the data | BDD100K and KITTI validation images and labels | About 600 MB and 3 GB of disk |
| 3. Team code on BDD100K | The BDD100K rows of the tables | About 30 minutes per full run |
| 4. Team check | The KITTI rerun, the timing, the checks, the charts, `TEAM_SUMMARY.md` | About 15 minutes for the KITTI run |
| 5. DETR-only analysis | The failure analysis | About 7 minutes for the DETR run |
| 6. Poster, report and this page | The PDF files and `README.md` | PowerPoint, pdfLaTeX |

The report PDF and this page can be built from the repository as it is (steps 6b and 6c). Steps 3 to 5 need the data of step 2.

<details>
<summary><b>1. Set up the two environments</b></summary>

**Team code** (`Final project - Kim/`). It has its own environment with PyTorch 2.8.0 and torchvision 0.23.0. These are Kim's setup steps, run from the repository folder:

```powershell
py -3.12 -m venv "Final project - Kim\.venv"
$kpy = "Final project - Kim\.venv\Scripts\python.exe"
& $kpy -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
& $kpy -m pip install -r "Final project - Kim\requirements.txt"
```

- Without an NVIDIA GPU, use the index `https://download.pytorch.org/whl/cpu` and `--device cpu` in the commands below.
- On our workstation the environment was made with `py -3.13` and the `cu128` index, because Python 3.12 was not installed and the RTX 5070 Ti needs the CUDA 12.8 build. The KITTI rerun shows that this does not change the accuracy.

**Analysis scripts** (`scripts/`, `tools/`, poster and report), in the repository folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy pillow scipy matplotlib pycocotools requests tqdm packaging
```

In the commands below, `-I` tells Python to ignore other folders.

</details>

<details>
<summary><b>2. Get the data</b></summary>

```powershell
$root = (Get-Location).Path
$apy  = "$root\.venv\Scripts\python.exe"     # the Python of the analysis scripts

# BDD100K validation: {{bddImages}} images and labels from Hugging Face, about 15 minutes
& $apy -I scripts\download_bdd100k_val.py data\bdd100k\val

# KITTI: the {{kittiImages}} validation images and their labels (only these, not the whole 12 GB file)
& $apy -I scripts\download_kitti_val.py "$root\team_drive\char_kitti\Char\val.txt" "$root\data\kitti"
```

The BDD100K labels are those of the original release. If you have `det_val.json` (the Detection 2020 labels), skip step 0 of the next part and give that file to `--labels`.

</details>

<details>
<summary><b>3. Team code on BDD100K</b></summary>

These commands follow Kim's instructions for the team code, with `--device cuda`. A run name can only be used once, so pick new names or delete the old folder in `runs/`.

```powershell
$root = (Get-Location).Path
$kim  = "$root\Final project - Kim"
$py   = "$kim\.venv\Scripts\python.exe"
$img  = "$root\data\bdd100k\val\images"
$lab  = "$root\data\bdd100k\labels\bdd100k_labels_images_val_hfmirror.json"

# 0. write our BDD100K labels in BDD100K's own JSON layout (only needed once)
& "$root\.venv\Scripts\python.exe" -I scripts\make_bdd100k_native_labels.py data\bdd100k\val $lab

# 1. check that both models work (downloads the model files the first time)
& $py "$kim\run.py" setup --device cuda

# 2. turn the labels into the file the code scores against
& $py "$kim\run.py" prepare --dataset bdd100k --images $img --labels $lab --name bdd_val
& $py "$kim\run.py" prepare --dataset bdd100k --images $img --labels $lab --class-set bdd-overlap --name bdd_val_more

# 3. quick check on 20 images, then the full runs (about 30 minutes each)
& $py "$kim\run.py" evaluate --model both --device cuda --images $img --annotations "$kim\prepared\bdd_val.json" --name bdd_check --limit 20 --overlays 5
& $py "$kim\run.py" evaluate --model both --device cuda --images $img --annotations "$kim\prepared\bdd_val.json" --name bdd_full --overlays 10
& $py "$kim\run.py" evaluate --model both --device cuda --images $img --annotations "$kim\prepared\bdd_val_more.json" --name bdd_more_full --overlays 10

# 4. draw the figures from a run
& "$root\.venv\Scripts\python.exe" -I scripts\make_team_figures.py "$kim\runs\bdd_full" results\bdd100k_team\figures --tag bdd_common --what "BDD100K val (person, car, truck)" --hardware "RTX 5070 Ti, includes resizing the image"
& "$root\.venv\Scripts\python.exe" -I scripts\make_team_figures.py "$kim\runs\bdd_more_full" results\bdd100k_team\figures --tag bdd_8class --what "BDD100K val (8 classes)" --hardware "RTX 5070 Ti, includes resizing the image"
```

</details>

<details>
<summary><b>4. Team check</b> (KITTI rerun, timing, checks, charts, summary)</summary>

This is how [TEAM_SUMMARY.md](TEAM_SUMMARY.md) and the charts in `poster_figures/` were made. Char's KITTI files in `team_drive\char_kitti\Char` are the KITTI numbers the team reports. KITTI was run a second time on the workstation, and it gives the same accuracy. The small result files of that rerun are in `results\team_check\kitti_rerun`.

```powershell
$root  = (Get-Location).Path
$kim   = "$root\Final project - Kim"
$py    = "$kim\.venv\Scripts\python.exe"     # the Python of the team code
$apy   = "$root\.venv\Scripts\python.exe"    # the Python of the analysis scripts
$char  = "$root\team_drive\char_kitti\Char"
$kitti = "$root\data\kitti"

# 1. run KITTI again with Char's commands
& $py "$kim\run.py" prepare --dataset kitti --images "$kitti\training\image_2" --labels "$kitti\training\label_2" --split "$char\val.txt" --name kitti_val
& $py "$kim\run.py" evaluate --model both --device cuda --images "$kitti\training\image_2" --annotations "$kim\prepared\kitti_val.json" --name kitti_full --overlays 20

# 2. short BDD100K timing check, and where the time per image goes
& $py "$kim\run.py" evaluate --model both --device cuda --images "$root\data\bdd100k\val\images" --annotations "$kim\prepared\bdd_val.json" --name bdd_timing_check --limit 1000 --overlays 0
& $py -I scripts\time_stages.py $kim results\team_check\time_stages.json "KITTI=$kitti\training\image_2" "BDD100K=$root\data\bdd100k\val\images" --n 300

# 3. check all runs (writes the list of checks)
& $apy -I tools\verify_team_results.py --run "KITTI (Char)" $char "$char\kitti_val.json" --run "KITTI rerun (Ruoxiang's GPU)" "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" --run "BDD100K 3 classes (Ruoxiang)" "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" --run "BDD100K 8 classes (Ruoxiang)" "$kim\runs\bdd_more_full" "$kim\prepared\bdd_val_more.json" --rescore | Tee-Object results\team_check\verification_log.txt

# 4. day and night scores with the team scoring, and the cyclist test
& $apy -I scripts\team_conditions.py "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" data\bdd100k\labels\bdd100k_labels_images_val_hfmirror.json results\bdd100k_team\conditions.json
& $apy -I scripts\kitti_cyclist_check.py "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" "$kitti\training\label_2" results\team_check\kitti_cyclist_check.json

# 5. charts (KITTI accuracy from Char's run, time from the rerun on the workstation)
& $apy -I scripts\make_poster_figures.py --kitti $char --kitti-labels "$char\kitti_val.json" --kitti-timing "$kim\runs\kitti_full" --bdd "$kim\runs\bdd_full" --bdd-labels "$kim\prepared\bdd_val.json" --conditions results\bdd100k_team\conditions.json --out poster_figures
& $apy -I scripts\make_poster_example.py "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" data\bdd100k\val\images poster_figures\poster_7_example_bdd100k.png --layout row --title "BDD100K"
& $apy -I scripts\make_poster_example.py "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" "$kitti\training\image_2" poster_figures\poster_8_example_kitti.png --layout column --min-labels 8 --min-small 3 --title "KITTI"

# 6. write TEAM_SUMMARY.md from the result files
& $apy -I tools\make_team_summary.py $root
```

Steps 3 and 5 also read Char's `kitti_val.json`, which is not stored here. Step 1 writes the same file as `Final project - Kim\prepared\kitti_val.json`. The two are byte-identical, so copy it into `team_drive\char_kitti\Char`.

</details>

<details>
<summary><b>5. DETR-only analysis on BDD100K</b> (failure modes)</summary>

```powershell
$py = ".\.venv\Scripts\python.exe"

# 1. turn the labels into a COCO-style file with COCO class ids
& $py -I scripts\prepare_bdd100k.py data\bdd100k\val data\bdd100k\annotations\bdd100k_val_coco.json

# 2. run DETR on every image (saves all 100 predictions per image), about 7 minutes on the GPU
& $py -I scripts\run_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k --weights weights

# 3. measure inference time on its own (GPU, then CPU)
& $py -I scripts\time_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k\timing_gpu.json --weights weights --n 500
& $py -I scripts\time_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k\timing_cpu.json --weights weights --n 30 --device cpu

# 4. compute AP (overall, by size, by class, by time of day, weather and scene)
& $py -I scripts\evaluate.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k --group-by timeofday weather "weather@timeofday=daytime" scene --title "DETR (ResNet-50) on BDD100K val"

# 5. what DETR misses and gets wrong, the NMS test, the truck and hood checks
& $py -I scripts\analyze_errors.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k
& $py -I scripts\extra_checks.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k

# 6. draw the figures
& $py -I scripts\make_figures.py --results results\bdd100k\results.json --errors results\bdd100k\errors.json --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --images data\bdd100k\val\images --out results\bdd100k\figures
```

`results\bdd100k\timing_during_full_run.json` is the timing measured inside step 2, while the image-loading workers were also running. The clean numbers are from step 3.

Steps 2 to 6 work on any dataset that has a COCO-style label file with the COCO class ids. `scripts/prepare_bdd100k.py` is the example for writing one.

</details>

<details>
<summary><b>6a. Poster</b></summary>

The poster is `poster\ROB535_DETR_poster.pptx` (48 x 36 in, landscape) with a PDF copy. Small text changes are easiest in PowerPoint itself: open the `.pptx`, edit, then File > Export > PDF.

To build it again from the result files (needs Microsoft PowerPoint, about 2 minutes):

```powershell
$root = (Get-Location).Path
$apy  = "$root\.venv\Scripts\python.exe"

# 1. charts, example pictures and all text with the numbers -> poster\assets and poster\poster_spec.json
#    (add --skip-examples to keep the example pictures; reading the predictions takes a minute)
& $apy -I poster\make_poster_content.py $root

# 2. the PowerPoint file, the PDF and the preview picture
.\poster\build_poster.ps1
```

- Every number on the poster is read from the result files by `make_poster_content.py`. Change the text in that script, not in `poster_spec.json`.
- `build_poster.ps1` places the blocks under each other and prints how full each column is.
- Building again overwrites the `.pptx`, so changes made by hand in PowerPoint are lost.
- Colors: Michigan Blue `#00274C` and Maize `#FFCB05` for the layout. The charts use a lighter blue (`#2F65A7`, DETR) and a darker gold (`#E0A800`, Faster R-CNN).
- The two U-M logos in `poster\assets` are taken from the course's poster templates.

</details>

<details>
<summary><b>6b. Report</b></summary>

The report is `paper\main.tex`. It uses the IEEE conference template that the syllabus names, the `ieeeconf` class from [ras.papercept.net](https://ras.papercept.net/conferences/support/tex.php) (`\documentclass[letterpaper, 10pt, conference]{ieeeconf}`). The class file `paper\ieeeconf.cls` is in this repository.

```powershell
$root = (Get-Location).Path
$apy  = "$root\.venv\Scripts\python.exe"

# 1. the figures, the tables and the file with all numbers -> paper\figures and paper\generated
#    (add --skip-examples to keep the example pictures; reading the predictions takes a minute)
& $apy -I paper\make_paper_assets.py $root

# 2. the PDF (needs pdflatex and bibtex, for example from MiKTeX), and the page-limit check
.\paper\build_paper.ps1
```

- No number is typed in `main.tex`. Step 1 reads every number from the result files and writes it to `paper\generated\numbers.tex`, and the text uses these names (for example `\bddDetrAP`).
- Step 1 needs the results of the parts above. Step 2 only needs the `paper` folder, so the PDF can be built from this repository as it is.
- `build_paper.ps1` prints the page on which the text ends. The limit is four pages, not counting the references. It also checks that the `ieeeconf` class was used, and writes `paper\ROB535_DETR_report_source.zip` with only the files `main.tex` needs.
- Without a LaTeX installation: upload the `paper` folder to Overleaf and compile `main.tex` there (pdfLaTeX). The page count was only checked with MiKTeX.

</details>

<details>
<summary><b>6c. This page</b></summary>

`README.md` is written by a script, so do not edit it by hand. The text is in `tools\readme_template.md`. The script fills in every number and table from `paper\generated\`, makes the images in `docs\` from the report figures and the poster preview, and checks that every link and image on the page exists.

```powershell
& ".\.venv\Scripts\python.exe" -I tools\make_readme.py (Get-Location).Path
```

Add `--skip-images` to keep the images in `docs\` (making them needs Windows).

</details>

<details>
<summary><b>Team Drive folder</b> (not part of this repository)</summary>

For the course, the same material was also collected in a folder `final upload` next to the project folder: `FINAL_SUMMARY.md`, a copy of `poster\` and `paper\`, the analysis part without the large files, and Char's KITTI files. `FINAL_SUMMARY.md` is put together by a script from `TEAM_SUMMARY.md` and `BDD100K_results.md`, so no number is typed again:

```powershell
$root = (Get-Location).Path
& "$root\.venv\Scripts\python.exe" -I tools\make_final_summary.py $root "$root\..\final upload"
```

The script also checks that every link in the file points to a file that is in the folder. It does not copy anything.

`tools\make_word_copy.ps1` makes the Word and PDF copies of the two write-ups (needs Microsoft Word), for example `.\tools\make_word_copy.ps1 -Name TEAM_SUMMARY`.

</details>

---

## Report and Poster

<p align="center">
  <a href="poster/ROB535_DETR_poster.pdf"><img src="docs/poster_preview.png" alt="The team poster" width="85%"></a>
</p>

- **Report**: [paper/ROB535_DETR_report.pdf](paper/ROB535_DETR_report.pdf), four pages plus references in the IEEE conference format (`ieeeconf` class). LaTeX source: [paper/main.tex](paper/main.tex).
- **Poster**: [poster/ROB535_DETR_poster.pdf](poster/ROB535_DETR_poster.pdf), 48 x 36 in. Editable file: [poster/ROB535_DETR_poster.pptx](poster/ROB535_DETR_poster.pptx).
- **All team results**: [TEAM_SUMMARY.md](TEAM_SUMMARY.md), with every table, the checks that were run, and the issues that were found and fixed.
- **BDD100K write-up**: [BDD100K_results.md](BDD100K_results.md), with the team-code run and the DETR-only analysis in detail.

---

## Team

| | Part |
|---|---|
| **Chichung (Kim) Yiu** | The DETR and Faster R-CNN setup, the evaluation code and the scoring rules ([`Final project - Kim/`](Final%20project%20-%20Kim)) |
| **Zhaorui (Char) Zhang** | The KITTI runs and results ([`team_drive/char_kitti/Char/`](team_drive/char_kitti/Char)) |
| **Ruoxiang Zhao** | The BDD100K runs, the failure analysis ([`scripts/`](scripts)), the check of all results ([`tools/`](tools)), and the scripts that build the poster and the report |

---

## Limitations

- We test zero-shot transfer only, and only the ResNet-50 DETR, not the DC5 or ResNet-101 variants.
- The baseline is a heavier checkpoint trained with a different recipe, so we compare two checkpoints and not two architectures.
- The main results cover three classes.
- The BDD100K labels are those of the original release, not the later detection labels.
- Object size is the box area, whereas COCO uses the mask area.
- Time was measured on one desktop GPU. An embedded platform in a car would be slower.

---

## Not in This Repository

To keep the repository small, and because the datasets are not ours to share, these are left out. The steps above download or make all of them again.

- The dataset images and labels (`data/`), and the label files made from them (`Final project - Kim/prepared/`, Char's `kitti_val.json`).
- The model files (`weights/`, `Final project - Kim/assets/`) and the Python environments.
- The raw model output: `predictions.json` in each run folder and `results/bdd100k/detections.npz` (a few hundred MB), and the example pictures the team code draws (`overlays/`).
- The other Team Drive files, the Word and PDF copies of the two write-ups, and the run logs.

---

## Acknowledgments

- **DETR**: code and weights from [facebookresearch/detr](https://github.com/facebookresearch/detr) (Apache 2.0). **Faster R-CNN**: from [torchvision](https://github.com/pytorch/vision). Neither model's code or weights are stored here.
- **Datasets**: [KITTI](https://www.cvlibs.net/datasets/kitti/) is shared under CC BY-NC-SA 3.0, and [BDD100K](https://www.vis.xyz/bdd100k/) under the BDD100K license of UC Berkeley. Both are for non-commercial use. The example pictures on this page, on the poster and in the report show images from these datasets, which belong to the dataset owners.
- **Scoring**: [pycocotools](https://github.com/cocodataset/cocoapi).

## References

1. N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, S. Zagoruyko. *End-to-End Object Detection with Transformers.* ECCV 2020. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)
2. S. Ren, K. He, R. Girshick, J. Sun. *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.* NeurIPS 2015. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497)
3. A. Geiger, P. Lenz, R. Urtasun. *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite.* CVPR 2012.
4. F. Yu et al. *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020. [arXiv:1805.04687](https://arxiv.org/abs/1805.04687)
5. T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)

The full list of {{refCount}} references is in [paper/references.bib](paper/references.bib).
