# Zero-shot evaluation of DETR on KITTI and BDD100K

Final project for ROB 535 (Self-Driving Cars: Perception and Control), University of
Michigan, Fall 2026, by Chichung (Kim) Yiu, Zhaorui (Char) Zhang and Ruoxiang Zhao.

We take the original DETR (ResNet-50, trained on COCO) and run it on two driving datasets,
KITTI and BDD100K, without training it on them. A Faster R-CNN is run the same way for
comparison. We look at detection accuracy, inference time, and accuracy for small, medium
and large objects.

- The report: [paper/ROB535_DETR_report.pdf](paper/ROB535_DETR_report.pdf) (LaTeX source in `paper/`)
- The poster: [poster/ROB535_DETR_poster.pdf](poster/ROB535_DETR_poster.pdf)
- All numbers of the team and how they were checked: [TEAM_SUMMARY.md](TEAM_SUMMARY.md)
- The longer BDD100K write-up: [BDD100K_results.md](BDD100K_results.md)

Who did what:

- **Kim**: the DETR and Faster R-CNN setup and the evaluation code (`Final project - Kim/`).
- **Char**: the KITTI runs (`team_drive/char_kitti/Char/`).
- **Ruoxiang**: the BDD100K runs, the extra analysis (`scripts/`), the check of all results
  (`tools/`), and the scripts that build the poster and the report from the result files.

To get the numbers again, follow the sections below from top to bottom: "How to run the team
code again" and "Team check" give the tables of the report, "How to run my own scripts again"
gives the failure analysis, and "Paper" builds the report. The commands are written for
Windows PowerShell and an NVIDIA GPU. The rest of this file was written by Ruoxiang, so "my"
means Ruoxiang's part.

## What is not in this repository

To keep the repository small, and because the datasets are not ours to share, these are left
out. The commands below download or make all of them again.

- The dataset images and labels (`data/`), and the label files made from them
  (`Final project - Kim/prepared/`, Char's `kitti_val.json`).
- The model files (`weights/`, `Final project - Kim/assets/`) and the Python environments.
- The raw model output: `predictions.json` in each run folder and `results/bdd100k/detections.npz`
  (a few hundred MB), and the example pictures the team code draws (`overlays/`).
- The other Team Drive files, the Word and PDF copies of the two write-ups, and the run logs.

The example pictures in the figures, the poster and the report show images from KITTI and
BDD100K. These images belong to the dataset owners: KITTI is shared under CC BY-NC-SA 3.0,
BDD100K under the BDD100K license of UC Berkeley. Both are for non-commercial use.
DETR comes from https://github.com/facebookresearch/detr (Apache 2.0) and Faster R-CNN from
torchvision. Neither model's code or weights are stored here.

## This folder

This folder started as the BDD100K part (Ruoxiang). The results and the write-up are in
[BDD100K_results.md](BDD100K_results.md).

It also has the check of the whole team's results (Kim's code, Char's KITTI run, the
BDD100K run) in [TEAM_SUMMARY.md](TEAM_SUMMARY.md), the figures for the poster in
`poster_figures/`, the team poster in `poster/`, and the report in `paper/`.

There are two ways the data was run:

- **The team code** (Kim's `run.py`): DETR and Faster R-CNN, scored the team's way. These
  are the numbers for the poster and report (Part A of the write-up).
- **My own scripts** in `scripts/`: DETR only, with the extra analysis (night/day, weather,
  NMS, error types). This is Part B of the write-up.

## What is here

| Folder / file | What it is |
|---|---|
| `BDD100K_results.md` | The results write-up: tables, figures, and what they mean |
| `BDD100K_results.docx`, `.pdf` | The same write-up as a Word file (opens in Google Docs) and as a PDF. Made from the `.md` with `.\tools\make_word_copy.ps1` (needs Microsoft Word). Run it again after changing the `.md` |
| `TEAM_SUMMARY.md`, `.docx`, `.pdf` | The check of everyone's results and the combined tables for the poster. Written by `tools\make_team_summary.py`, so do not edit it by hand (see "Team check" below) |
| `poster_figures/` | The figures for the poster, KITTI and BDD100K in one style |
| `poster/` | The team poster: `ROB535_DETR_poster.pptx` (48 x 36 in, can be edited in PowerPoint), the same as `.pdf`, and a preview picture. Made by two scripts in the same folder (see "Poster" below) |
| `paper/` | The report: `main.tex` and `references.bib` (IEEE conference template), the figures and the tables with the numbers in `figures/` and `generated/`, and the finished `ROB535_DETR_report.pdf` (see "Paper" below) |
| `tools/` | The checker, the scripts that write the team summary and the final summary (see "Final upload folder" below), and the script that makes the Word and PDF copies |
| `Final project - Kim/` | The team code, not changed. Its own `.venv` (Python 3.13, PyTorch 2.8.0 + CUDA), model files in `assets/`, prepared labels in `prepared/`, results in `runs/` |
| `results/bdd100k_team/` | From the team code: `for_team/` has the small result files to send back, `figures/` has the DETR vs. Faster R-CNN figures, `conditions.json` has day / night / weather |
| `results/team_check/` | Output of the team check: the list of checks, the KITTI rerun, where the time goes, the cyclist test |
| `results/bdd100k/` | From my scripts: all numbers (`results.json`, `results.md`, `timing_*.json`), the raw DETR output (`detections.npz`) and the figures |
| `scripts/` | My code (below) |
| `data/bdd100k/` | BDD100K validation images and labels (downloaded, about 600 MB) |
| `data/kitti/` | The 3,769 KITTI validation images and their labels (downloaded for the rerun, about 3 GB) |
| `team_drive/` | The files from the team Drive (workflow PDF, proposal, paper, the zip with Kim's code, Char's KITTI files in `char_kitti/`) |
| `weights/` | DETR code and pretrained weights for my scripts (downloaded by torch.hub) |
| `.venv/` | Python environment for my scripts (Python 3.10, PyTorch 2.11 + CUDA 12.8) |

## How to run the team code again

Run these from this folder in PowerShell. They follow Kim's README, with `--device cuda`.
A run name can only be used once, so pick new names (or delete the old folder in `runs/`).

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

If a teammate shares `det_val.json` (the Detection 2020 labels that the workflow PDF asks
for), skip step 0 and give that file to `--labels` in step 2, with new names.

To set up Kim's environment on another computer, follow `Final project - Kim/README.md`.
Here it was made with `py -3.13 -m venv .venv` and the `cu128` PyTorch index, because
Python 3.12 is not installed and the RTX 5070 Ti needs the CUDA 12.8 build.

## How to run my own scripts again

Run these from this folder in PowerShell. `-I` just tells Python to ignore other folders.

```powershell
$py = ".\.venv\Scripts\python.exe"

# 1. download BDD100K val (10,000 images + labels) from Hugging Face, about 15 minutes
& $py -I scripts\download_bdd100k_val.py data\bdd100k\val

# 2. turn the labels into a COCO-style file with COCO class ids
& $py -I scripts\prepare_bdd100k.py data\bdd100k\val data\bdd100k\annotations\bdd100k_val_coco.json

# 3. run DETR on every image (saves all 100 predictions per image), about 7 minutes on the GPU
& $py -I scripts\run_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k --weights weights

# 4. measure inference time on its own (GPU, then CPU)
& $py -I scripts\time_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k\timing_gpu.json --weights weights --n 500
& $py -I scripts\time_detr.py --images data\bdd100k\val\images --gt data\bdd100k\annotations\bdd100k_val_coco.json --out results\bdd100k\timing_cpu.json --weights weights --n 30 --device cpu

# 5. compute AP (overall, by size, by class, by time of day / weather / scene)
& $py -I scripts\evaluate.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k --group-by timeofday weather "weather@timeofday=daytime" scene --title "DETR (ResNet-50) on BDD100K val"

# 6. what DETR misses and gets wrong, the NMS test, the truck/car and hood checks
& $py -I scripts\analyze_errors.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k
& $py -I scripts\extra_checks.py --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --out results\bdd100k

# 7. draw the figures
& $py -I scripts\make_figures.py --results results\bdd100k\results.json --errors results\bdd100k\errors.json --gt data\bdd100k\annotations\bdd100k_val_coco.json --dets results\bdd100k\detections.npz --images data\bdd100k\val\images --out results\bdd100k\figures
```

`results\bdd100k\timing_during_full_run.json` is the timing measured inside step 3, while
the image-loading workers were also running. The clean numbers are from step 4.

## Team check

This is how [TEAM_SUMMARY.md](TEAM_SUMMARY.md) and the poster figures were made. Char's
KITTI files are in `team_drive\char_kitti\Char`. Steps 1 and 2 need about 3 GB of disk
and 15 minutes. The other steps take a few minutes together.

```powershell
$root  = (Get-Location).Path
$kim   = "$root\Final project - Kim"
$py    = "$kim\.venv\Scripts\python.exe"     # the team code's Python
$mypy  = "$root\.venv\Scripts\python.exe"    # my Python
$char  = "$root\team_drive\char_kitti\Char"
$kitti = "$root\data\kitti"

# 1. download the 3,769 KITTI validation images and labels (only these, not the whole 12 GB file)
& $mypy -I scripts\download_kitti_val.py "$char\val.txt" $kitti

# 2. run KITTI again on this computer with Char's commands
& $py "$kim\run.py" prepare --dataset kitti --images "$kitti\training\image_2" --labels "$kitti\training\label_2" --split "$char\val.txt" --name kitti_val
& $py "$kim\run.py" evaluate --model both --device cuda --images "$kitti\training\image_2" --annotations "$kim\prepared\kitti_val.json" --name kitti_full --overlays 20

# 3. short BDD100K timing check, and where the time per image goes
& $py "$kim\run.py" evaluate --model both --device cuda --images "$root\data\bdd100k\val\images" --annotations "$kim\prepared\bdd_val.json" --name bdd_timing_check --limit 1000 --overlays 0
& $py -I scripts\time_stages.py $kim results\team_check\time_stages.json "KITTI=$kitti\training\image_2" "BDD100K=$root\data\bdd100k\val\images" --n 300

# 4. check all runs (writes the list of checks)
& $mypy -I tools\verify_team_results.py --run "KITTI (Char)" $char "$char\kitti_val.json" --run "KITTI rerun (Ruoxiang's GPU)" "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" --run "BDD100K 3 classes (Ruoxiang)" "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" --run "BDD100K 8 classes (Ruoxiang)" "$kim\runs\bdd_more_full" "$kim\prepared\bdd_val_more.json" --rescore | Tee-Object results\team_check\verification_log.txt

# 5. day / night scores with the team scoring, and the cyclist test
& $mypy -I scripts\team_conditions.py "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" data\bdd100k\labels\bdd100k_labels_images_val_hfmirror.json results\bdd100k_team\conditions.json
& $mypy -I scripts\kitti_cyclist_check.py "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" "$kitti\training\label_2" results\team_check\kitti_cyclist_check.json

# 6. poster figures (KITTI accuracy from Char's run, time from the rerun on this computer)
& $mypy -I scripts\make_poster_figures.py --kitti $char --kitti-labels "$char\kitti_val.json" --kitti-timing "$kim\runs\kitti_full" --bdd "$kim\runs\bdd_full" --bdd-labels "$kim\prepared\bdd_val.json" --conditions results\bdd100k_team\conditions.json --out poster_figures
& $mypy -I scripts\make_poster_example.py "$kim\runs\bdd_full" "$kim\prepared\bdd_val.json" data\bdd100k\val\images poster_figures\poster_7_example_bdd100k.png --layout row --title "BDD100K"
& $mypy -I scripts\make_poster_example.py "$kim\runs\kitti_full" "$kim\prepared\kitti_val.json" "$kitti\training\image_2" poster_figures\poster_8_example_kitti.png --layout column --min-labels 8 --min-small 3 --title "KITTI"

# 7. write TEAM_SUMMARY.md from the result files, then the Word and PDF copies
& $mypy -I tools\make_team_summary.py $root
.\tools\make_word_copy.ps1 -Name TEAM_SUMMARY
```

## Poster

The poster is `poster\ROB535_DETR_poster.pptx` (48 x 36 in, landscape, the size of the
course's `RSS_poster_v3.pptx` template) with a PDF copy for Canvas. Small text changes are
easiest in PowerPoint itself: open the `.pptx`, edit, then File > Export > PDF.

To build it again from the result files (needs Microsoft PowerPoint, about 2 minutes):

```powershell
$root = (Get-Location).Path
$mypy = "$root\.venv\Scripts\python.exe"

# 1. charts, example pictures and all text with the numbers -> poster\assets and poster\poster_spec.json
#    (add --skip-examples to keep the example pictures; reading the predictions takes a minute)
& $mypy -I poster\make_poster_content.py $root

# 2. the PowerPoint file, the PDF and the preview picture
.\poster\build_poster.ps1
```

- Every number on the poster is read from the result files by `make_poster_content.py`
  (KITTI accuracy from Char's run, time per image from the runs on the RTX 5070 Ti, day and
  night from `results\bdd100k_team\conditions.json`). Change the text in that script, not in
  `poster_spec.json`.
- `build_poster.ps1` places the blocks under each other and prints how full each column is.
  If it warns that a column is too long, shorten text or move a section to another column.
- Building again overwrites the `.pptx`, so changes made by hand in PowerPoint are lost.
- Colors: Michigan Blue `#00274C` and Maize `#FFCB05` for the layout. The charts use a lighter
  blue (`#2F65A7`, DETR) and a darker gold (`#E0A800`, Faster R-CNN), because the two brand
  colors are too dark and too light to read well as bars.
- The two U-M logos in `poster\assets` are taken from the course's poster templates.

## Paper

The report is `paper\main.tex`, written in the standard IEEE conference template
(`\documentclass[conference]{IEEEtran}`). The finished PDF is `paper\ROB535_DETR_report.pdf`.

To build it again from the result files:

```powershell
$root = (Get-Location).Path
$mypy = "$root\.venv\Scripts\python.exe"

# 1. the figures, the tables and the file with all numbers -> paper\figures and paper\generated
#    (add --skip-examples to keep the example pictures; reading the predictions takes a minute)
& $mypy -I paper\make_paper_assets.py $root

# 2. the PDF (needs pdflatex and bibtex, for example from MiKTeX), and the page-limit check
.\paper\build_paper.ps1
```

- No number is typed in `main.tex`. Step 1 reads every number from the result files and
  writes it to `paper\generated\numbers.tex`, and the text uses these names (for example
  `\bddDetrAP`). KITTI accuracy is from Char's run, time per image from the runs on the
  RTX 5070 Ti, as on the poster.
- Step 1 needs the results of the sections above (the runs with their `predictions.json`,
  the prepared label files and the images for the example pictures). Step 2 only needs the
  `paper` folder, so the PDF can be built from this repository as it is.
- `build_paper.ps1` prints the page on which the text ends. The limit is four pages, not
  counting the references.
- It also writes `paper\ROB535_DETR_report_source.zip` with only the files `main.tex` needs.
  This zip is the LaTeX source to hand in on Canvas together with the PDF. It is not stored
  in the repository, because the same files are in `paper/`.
- Without a LaTeX installation: upload that zip (or the `paper` folder) to Overleaf and
  compile `main.tex` there (pdfLaTeX). The page count was only checked with MiKTeX on this
  computer.
- The two COCO scores in the report (42.0 and 46.7 AP) are the published ones. We did not
  measure them.

## Final upload folder

The folder `final upload` (next to this project folder) is what goes on the team Drive. It has:

- `FINAL_SUMMARY.md`: all results, the reviews and the poster in one file.
- `poster\`: a copy of the poster folder.
- `paper\`: a copy of the paper folder (without the LaTeX build files) and the source zip.
- `ruoxiang_bdd100k\`: this project folder without the images, the environments, the weights,
  Kim's code and the big prediction files.
- `char_kitti\`: Char's KITTI files, not changed.

`FINAL_SUMMARY.md` is put together by a script from `TEAM_SUMMARY.md` and
`BDD100K_results.md`, so no number is typed again. After changing one of the two write-ups,
write it again:

```powershell
$root = (Get-Location).Path
& "$root\.venv\Scripts\python.exe" -I tools\make_final_summary.py $root "$root\..\final upload"
```

The script also checks that every link in the file points to a file that is in the folder.
It does not copy anything: changed write-ups, results or poster files have to be copied into
`final upload` by hand.

## KITTI

Char ran KITTI with the team code. Char's result files are in `team_drive\char_kitti\Char`
and are the KITTI numbers the team reports. For the team check KITTI was run a second time
on this computer (steps 1 and 2 above); it gives the same accuracy. The small result files
of that rerun are in `results\team_check\kitti_rerun`.

My own scripts can also be used for the extra analysis on KITTI. Steps 3 to 7 work on any
dataset that has a COCO-style label file, so KITTI only needs its own version of step 2:
a small script that writes the KITTI labels as a COCO-style JSON (`images`, `annotations`
with `bbox` as x, y, width, height in pixels and `area`, and `categories`), using the COCO
class ids (person 1, bicycle 2, car 3, motorcycle 4, bus 6, train 7, truck 8, traffic
light 10). `scripts/prepare_bdd100k.py` is the example.

## Setup of my environment on another computer

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy pillow scipy matplotlib pycocotools requests tqdm packaging
```
