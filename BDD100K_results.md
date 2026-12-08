# DETR on BDD100K: results

Ruoxiang's part of the ROB 535 final project. Run on 2026-12-03.

There are two sets of numbers in this file.

- **Part A (use these for the poster and report):** the rerun with the team code (Kim's `run.py`). It runs DETR and Faster R-CNN on the same images, and it scores BDD100K the same way the KITTI part is scored.
- **Part B (extra analysis):** an earlier run with separate scripts (`scripts/`), DETR only. The night/day, weather, NMS and error-type numbers come from here.

The two runs agree with each other. DETR's AP for car (28.9) and for truck (19.4) is the same in both, and the 8-class AP is 15.3 in Part A against 15.4 in Part B. The small difference is how "rider" is handled.

The check of the whole team's results (Kim's code, Char's KITTI run and this BDD100K run), the tables with KITTI and BDD100K side by side, and the poster figures are in [TEAM_SUMMARY.md](TEAM_SUMMARY.md).

## Short version

- **Accuracy (person, car, truck):** DETR gets **22.6 AP**. Faster R-CNN gets **34.7 AP** on the same images.
- **Sizes:** DETR is fairly close to Faster R-CNN on large objects (51.3 against 61.8 AP) and far behind on small ones (4.5 against 13.4 AP). 43% of the boxes are small.
- **Speed:** DETR needs **42 to 48 ms per image (21 to 24 images per second)**. Faster R-CNN needs 95 to 100 ms (about 10 images per second). So DETR is about twice as fast here, but less accurate.
- **All 8 shared classes:** DETR 15.3 AP, Faster R-CNN 24.3 AP. Faster R-CNN is ahead in every class.
- **Night (Part B):** DETR's accuracy at night is about half of daytime. Weather makes little difference in daytime.
- **NMS (Part B):** adding NMS does not improve DETR's AP, as the paper says. But DETR often puts a "car" box and a "truck" box on the same vehicle.

---

# Part A. Rerun with the team code

## A0. What was run

| | |
|---|---|
| Code | Kim's `run.py` (the team code in the folder `Final project - Kim`), not changed. The code calls its protocol `driving-coco-v1`. |
| Models | Original DETR ResNet-50 (the authors' code at a fixed commit, COCO weights) and torchvision Faster R-CNN ResNet-50-FPN V2 (COCO weights). Neither was trained on BDD100K. |
| Data | BDD100K validation split: 10,000 images, 1280×720. |
| Classes | Main run: person, car, truck. This is the team's common set for KITTI and BDD100K. Second run: the 8 classes that BDD100K shares with COCO. |
| Predictions | Up to 100 boxes per image for each model, with no score threshold. |
| Scoring | pycocotools (standard COCO evaluation). |
| Computer | NVIDIA RTX 5070 Ti (16 GB), AMD Ryzen 9 5950X, PyTorch 2.8.0 with CUDA, Python 3.13, Windows 11. |

Boxes in the main run:

| BDD100K class | How it is used | Boxes |
|---|---|---|
| car | scored as car | 102,506 |
| person | scored as person | 13,262 |
| truck | scored as truck | 4,245 |
| rider | ignored region for "person": a person box there is not counted as right or wrong | 649 |
| traffic sign, traffic light, bus, bike, motor, train | not scored in the main run | 64,877 |

That is 120,013 scored boxes. 39 boxes with no width or height were removed by the code.

### Two things that are different from Kim's workflow PDF

1. **The label file.** The workflow asks for `det_val.json` (the BDD100K "Detection 2020" labels). It could not be downloaded: one download server did not answer, and the file on the other one (`bdd100k_det_20_labels.zip`) only had sample images in it, no labels. So this run uses the labels we already had for the same 10,000 validation images, from the Hugging Face copy named in our proposal (dronefreak/BDD100K). These are the older 2018-style labels. Kim's README accepts this kind of file too (`bdd100k_labels_images_val.json`). They were rewritten into BDD100K's own JSON layout with `scripts/make_bdd100k_native_labels.py`. No box was changed. If a teammate has `det_val.json`, the run should be repeated with it. The 2020 file is a revised version of the labels, so the numbers may move a little.
2. **Python 3.13 instead of 3.12**, because 3.12 is not installed on this computer. The package versions are the ones in `requirements.txt`. PyTorch is the CUDA build, which the README allows.

## A1. Detection accuracy (person, car, truck)

![accuracy](results/bdd100k_team/figures/fig_bdd_common_accuracy.png)

| Model | AP | AP50 | AP75 | AR100 |
|---|---|---|---|---|
| DETR | 22.6 | 44.3 | 20.2 | 38.1 |
| Faster R-CNN | 34.7 | 61.8 | 33.4 | 49.8 |

AR100 is recall: roughly, the share of objects a model can find at all with its 100 boxes.

- Faster R-CNN is 12 AP ahead of DETR on these images.
- On COCO the two are much closer: 42.0 AP for DETR (the paper) and 46.7 for this Faster R-CNN (torchvision's model page). So DETR loses more than Faster R-CNN when both are moved to driving images. This is not a like-for-like comparison, because COCO is 80 classes and this is 3.

### By class

![by class](results/bdd100k_team/figures/fig_bdd_common_by_class.png)

| Class | Boxes | DETR AP | Faster R-CNN AP | DETR AP50 | Faster R-CNN AP50 |
|---|---|---|---|---|---|
| car | 102,506 | 28.9 | 39.2 | 56.5 | 71.3 |
| person | 13,262 | 19.5 | 30.3 | 46.0 | 63.6 |
| truck | 4,245 | 19.4 | 34.7 | 30.5 | 50.4 |

- Truck is where DETR is furthest behind. Part B shows that DETR often puts a "truck" box on a vehicle that BDD100K labels "car" (vans, pickups). We did not check how often Faster R-CNN does the same.

## A2. Performance across object sizes

Sizes are the COCO ones: small is a box under 32×32 pixels, large is over 96×96 pixels.

| Size | Share of boxes | DETR AP | Faster R-CNN AP | DETR recall (AR) | Faster R-CNN recall (AR) |
|---|---|---|---|---|---|
| small | 43.4% | 4.5 | 13.4 | 13.6 | 28.1 |
| medium | 38.7% | 25.5 | 38.3 | 41.7 | 55.1 |
| large | 17.9% | 51.3 | 61.8 | 69.2 | 74.6 |

- On large objects DETR reaches 83% of Faster R-CNN's AP. On medium objects 67%. On small objects only 34%.
- So most of the gap between the two models comes from small and medium objects. This matches the paper, which says DETR is weaker on small objects. Faster R-CNN uses a feature pyramid (several image scales), and DETR uses one coarse feature map.
- It is the same inside each class. Small cars: 7.3 AP for DETR, 17.6 for Faster R-CNN. Small people: 5.3 and 14.9. Small trucks: 1.1 and 7.8.

## A3. Inference time

![time](results/bdd100k_team/figures/fig_bdd_common_time.png)

| Model | Mean | Median | Slowest 5% take more than | Images per second |
|---|---|---|---|---|
| DETR | 47.5 ms | 47.7 ms | 51.5 ms | 21.0 |
| Faster R-CNN | 99.8 ms | 99.7 ms | 108.3 ms | 10.0 |

The 8-class run used the same models and images, so it is a second timing measurement:

| Model | Mean | Median | Slowest 5% take more than | Images per second |
|---|---|---|---|---|
| DETR | 41.6 ms | 40.5 ms | 47.8 ms | 24.0 |
| Faster R-CNN | 94.7 ms | 92.9 ms | 106.1 ms | 10.6 |

- **What is timed:** one image at a time on the GPU, after 5 warm-up images. It includes resizing and normalizing the image, moving it to the GPU, the model, turning the output into boxes, and moving the boxes back. It does not include reading the JPEG from disk or the scoring.
- **DETR is about twice as fast as this Faster R-CNN.** Two things to say with that number. First, this Faster R-CNN is torchvision's "V2", which is heavier than the Faster R-CNN in the DETR paper (about 280 GFLOPs by torchvision's numbers, against 86 for DETR in the paper), and it runs with a score threshold of 0, so it has to push many more boxes through NMS. The paper reports DETR and its own Faster R-CNN as about equal (28 and 26 FPS). Second, the timing changed by 5 to 12% between the two runs.
- **Compared with Part B:** there the model alone took 30 to 33 ms. The team number is higher because it also counts resizing and normalizing the image.
- The whole main run (both models, 10,000 images, scoring) took 29 minutes. The 8-class run took 27 minutes.

## A4. All 8 shared classes

Same code with `--class-set bdd-overlap`. This adds bicycle, motorcycle, bus, train and traffic light. There are 149,969 scored boxes: 51.0% small, 34.1% medium, 15.0% large.

![8 classes](results/bdd100k_team/figures/fig_bdd_8class_accuracy.png)

| Model | AP | AP50 | AP75 | AP small | AP medium | AP large | AR100 |
|---|---|---|---|---|---|---|---|
| DETR | 15.3 | 31.1 | 13.4 | 3.0 | 15.6 | 35.9 | 28.2 |
| Faster R-CNN | 24.3 | 45.3 | 22.5 | 8.6 | 26.0 | 45.0 | 40.5 |

![8 classes by class](results/bdd100k_team/figures/fig_bdd_8class_by_class.png)

| Class | Boxes | DETR AP | Faster R-CNN AP |
|---|---|---|---|
| car | 102,506 | 28.9 | 39.2 |
| traffic light | 26,885 | 6.2 | 14.5 |
| person | 13,262 | 19.5 | 30.3 |
| truck | 4,245 | 19.4 | 34.7 |
| bus | 1,597 | 26.3 | 36.7 |
| bicycle | 1,007 | 10.8 | 18.8 |
| motorcycle | 452 | 10.4 | 18.9 |
| train | 15 | 1.2 | 1.8 |

- Faster R-CNN is ahead in every class.
- Traffic lights are hard for both models (88% of them are small), and DETR gets less than half of Faster R-CNN's AP there.
- "Train" has only 15 boxes, so its AP is mostly noise for both models. It pulls both averages down.

## A5. Files

- Result files to send to the team (what Kim's README asks for): [results/bdd100k_team/for_team](results/bdd100k_team/for_team). `bdd_full` is the main run, `bdd_more_full` is the 8-class run. Each has `comparison.csv`, `run.json`, and for each model `per_class.csv`, `metrics.json`, `coco_summary.txt`, the per-image `timing.csv` and 10 example pictures in `overlays` (labels on the left, predictions on the right).
- Everything the code wrote, including all predictions (about 95 MB per model and run, so they stay on Ruoxiang's computer): `Final project - Kim/runs/bdd_full` and `Final project - Kim/runs/bdd_more_full`.
- The prepared label files that the code scored against: `Final project - Kim/prepared/bdd_val.json` and `bdd_val_more.json`.
- Figures: [results/bdd100k_team/figures](results/bdd100k_team/figures).
- How to run it again: [README.md](README.md).

---

# Part B. Extra analysis with separate scripts (DETR only)

This is the earlier run. It is scored a little differently from Part A:

- 8 classes, and riders are counted as "person" (in Part A they are an ignored region).
- The time is for the model alone (Part A also counts resizing the image).
- "Found" means DETR has a box of the right class with score at least 0.5 that overlaps the object with IoU at least 0.5.

Do not put Part A and Part B numbers in the same table.

## B0. What was run

| | |
|---|---|
| Model | Original DETR, ResNet-50, 41.5M parameters. Code and pretrained COCO weights from the authors' repo (facebookresearch/detr) through torch.hub. |
| Training on BDD100K | None. The model has only ever seen COCO. |
| Data | BDD100K validation split: 10,000 images, 1280×720. |
| Preprocessing | Same as the paper: resize (here to 1333×750), ImageNet normalization, one image at a time. |
| Predictions | All 100 per image are scored, with no score threshold. |
| Scoring | pycocotools (standard COCO evaluation, the tool the paper uses). |
| Computer | NVIDIA RTX 5070 Ti (16 GB), AMD Ryzen 9 5950X, PyTorch 2.11, Windows 11. |

### Classes

DETR can only predict COCO classes, so we score the 8 classes that both datasets have.

| BDD100K class | Scored as | Boxes |
|---|---|---|
| car | car | 102,506 |
| traffic light | traffic light | 26,885 |
| person + rider | person | 13,911 |
| truck | truck | 4,245 |
| bus | bus | 1,597 |
| bike | bicycle | 1,007 |
| motor | motorcycle | 452 |
| train | train | 15 |
| traffic sign | not scored (COCO only has "stop sign") | 34,915 dropped |

That leaves 150,618 boxes. Riders are counted as "person" because COCO labels a person on a bike as a person. 45 boxes with zero width or height were removed.

## B1. Detection accuracy

![accuracy](results/bdd100k/figures/fig_accuracy.png)

| | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---|---|---|---|---|---|
| DETR on BDD100K (our run, 8 classes) | 15.4 | 31.1 | 13.4 | 3.0 | 15.6 | 35.8 |
| Same, without "train" (7 classes) | 17.4 | 35.3 | 15.2 | 3.4 | 17.8 | 40.6 |
| DETR on COCO (paper, 80 classes) | 42.0 | 62.4 | 44.2 | 20.5 | 45.8 | 61.1 |

"Train" has only 15 boxes in 10,000 images, so its AP (1.2) is mostly noise and it pulls the average down. The row without it is the fairer number.

### By class

![by class](results/bdd100k/figures/fig_by_class.png)

| Class | Boxes | AP | AP50 | AP small | AP medium | AP large |
|---|---|---|---|---|---|---|
| car | 102,506 | 28.9 | 56.5 | 7.3 | 35.1 | 64.5 |
| bus | 1,597 | 26.3 | 36.2 | 0.5 | 11.1 | 50.2 |
| person | 13,911 | 19.7 | 46.3 | 5.2 | 27.9 | 54.5 |
| truck | 4,245 | 19.4 | 30.5 | 1.1 | 13.6 | 33.9 |
| bicycle | 1,007 | 10.9 | 29.3 | 2.3 | 10.7 | 28.7 |
| motorcycle | 452 | 10.4 | 26.6 | 2.9 | 10.5 | 23.8 |
| traffic light | 26,885 | 6.2 | 21.7 | 4.5 | 15.7 | 28.9 |
| train | 15 | 1.2 | 1.9 | 0.0 | 0.0 | 2.1 |

- Large cars get 64.5 AP, about the same as DETR's large-object AP on COCO (61.1). So on big, close vehicles the model carries over well.
- Traffic lights are the worst common class (6.2 AP). 88% of them are small.

## B2. Performance across object sizes

Sizes are the COCO ones: small is a box under 32×32 pixels, large is over 96×96 pixels.

![sizes](results/bdd100k/figures/fig_sizes.png)

| Size | Share of BDD100K objects | AP | Objects found |
|---|---|---|---|
| small | 50.9% | 3.0 | 33.5% |
| medium | 34.1% | 15.6 | 71.8% |
| large | 15.0% | 35.8 | 86.5% |
| all | 100% | 15.4 | 54.5% |

For comparison, COCO has about 41% small, 34% medium and 24% large objects (from the COCO website). BDD100K has more small objects and fewer large ones.

The same thing in finer steps (size = square root of the box area):

![recall by size](results/bdd100k/figures/fig_recall_by_size.png)

| Object size | Share of objects | Found |
|---|---|---|
| under 8 px | 0.8% | 1.1% |
| 8 to 16 px | 17.7% | 17.1% |
| 16 to 32 px | 32.4% | 43.1% |
| 32 to 64 px | 24.8% | 68.8% |
| 64 to 96 px | 9.3% | 79.6% |
| 96 to 192 px | 9.6% | 86.2% |
| over 192 px | 5.4% | 86.9% |

DETR is reliable once an object is about 64 pixels or bigger. Below 16 pixels it finds very little, and that is almost one in five objects.

## B3. Inference time (model alone)

One image at a time, 32-bit floats, input 1333×750. Only the model is timed unless it says otherwise.

| | Time per image | FPS |
|---|---|---|
| Model on GPU (RTX 5070 Ti) | 30 to 33 ms | 30 to 34 |
| Model on CPU (Ryzen 9 5950X) | 607 ms | 1.6 |
| Loading and resizing the image (CPU) | 16 ms | |
| Turning the output into boxes | 0.5 ms | |
| Everything together, GPU | 46 to 50 ms | 20 to 22 |
| Paper (V100 GPU, COCO images) | 36 ms | 28 |

- The GPU number is a range because it changed between runs: 33.3 ms and 29.6 ms in two separate 500-image timing runs, and 33.4 ms during the full 10,000-image run. The median was 25 to 32 ms and the slowest 5% of images took about 47 ms.
- The model needs about 0.5 GB of GPU memory once it is warmed up.
- The whole validation set took 6.4 minutes.
- BDD100K video is 30 FPS, so the model alone is just about real time on this desktop GPU. With image loading and resizing it is not (see A3). A car's computer is much weaker than this GPU.
- Mixed precision made it slower in a quick test (34 ms against 26 ms), so it is not used.

## B4. Driving conditions

AP here is the mean over 7 classes (without "train"). "Car only" is the most stable number because cars are in almost every image.

![conditions](results/bdd100k/figures/fig_conditions.png)

| Time of day | Images | AP | AP small | AP large | AP car only |
|---|---|---|---|---|---|
| daytime | 5,258 | 20.1 | 4.3 | 46.5 | 34.1 |
| dawn/dusk | 778 | 17.3 | 3.2 | 44.9 | 32.2 |
| night | 3,929 | 11.3 | 2.2 | 24.7 | 19.8 |

| Weather (daytime only) | Images | AP | AP car only |
|---|---|---|---|
| clear | 1,764 | 20.2 | 33.2 |
| overcast | 1,039 | 18.7 | 34.7 |
| partly cloudy | 638 | 20.9 | 33.5 |
| snowy | 422 | 19.9 | 33.2 |
| rainy | 396 | 18.9 | 33.2 |

| Scene | Images | AP | AP car only |
|---|---|---|---|
| residential | 1,253 | 19.8 | 32.2 |
| city street | 6,112 | 17.8 | 29.1 |
| highway | 2,499 | 13.5 | 26.0 |

- Night is the big one: AP drops from 20.1 to 11.3, and even large objects drop from 46.5 to 24.7.
- The same day and night split was later scored with the team code as well (person, car, truck, both models): DETR goes from 25.7 AP in daytime to 14.9 at night, Faster R-CNN from 37.9 to 26.0. Use those numbers on the poster. They are in the team summary, section 4.5.
- In daytime, weather hardly matters. Car AP stays between 33 and 35 in clear, rainy and snowy images.
- Weather is shown for daytime only because most night images are tagged "clear", which makes "clear" look bad if night is mixed in. Images with no weather tag are left out of the table.

## B5. What goes wrong

Looking only at confident predictions (score at least 0.5): DETR makes 19.9 boxes per image and the labels have 15.1 objects per image.

| What the prediction is | Share |
|---|---|
| Correct | 41.2% |
| Right class, but only partly on an object (IoU 0.1 to 0.5) | 28.2% |
| Nothing labeled there | 19.4% |
| On an object, but the wrong class | 6.1% |
| Second box on an object that was already found | 5.0% |

Three things stand out:

1. **Car and truck on the same vehicle.** Only 16% of DETR's "truck" boxes are correct. 9,634 of them sit on something BDD100K labels "car", and in 8,505 of those cases DETR also put a "car" box on it. So DETR gives one vehicle two boxes with two different classes.
2. **Our own hood.** In 2,560 of the 10,000 images (26%), DETR puts a vehicle box on the hood or dashboard of the car that is filming. BDD100K does not label it, so these count as wrong. (Counted as: a confident car, bus or truck box that touches the bottom edge and is wider than 60% of the image.)
3. **NMS does not help.** This matches the paper.

| | AP | AP50 |
|---|---|---|
| DETR as it is (no NMS) | 15.36 | 31.12 |
| + NMS per class, IoU 0.7 | 15.36 | 31.26 |
| + NMS per class, IoU 0.5 | 15.15 | 30.92 |
| + NMS across classes, IoU 0.7 | 14.89 | 30.56 |

### Examples

One typical image of each kind (the one with the median share of objects found).

![examples](results/bdd100k/figures/fig_examples.png)

---

# What it means for self-driving

- **Strength:** large, close vehicles and people are found reliably (86.5% of large objects in Part B), with no anchors and no NMS, and DETR was about twice as fast as the Faster R-CNN we compared it with.
- **Limitation 1, small objects:** the paper's weakness on small objects is much bigger on driving data. Almost half of the objects are small, and those are the far-away cars, pedestrians and traffic lights a car needs to see early. On small objects DETR gets about a third of Faster R-CNN's AP.
- **Limitation 2, night:** accuracy is about half at night.
- **Limitation 3, labels do not match:** a COCO model disagrees with driving labels (car or truck, rider or person, the car's own hood). It would need training on driving data before use.
- **The trade-off:** on this computer DETR is faster, and Faster R-CNN is more accurate at every size and in every class.

# Things to keep in mind

- **The comparison with COCO is not like for like.** COCO is 80 classes that both models were trained on. BDD100K here is 3 or 8 classes they were never trained on.
- **Faster R-CNN is context, not a clean architecture test.** The two models were trained with different recipes, and this Faster R-CNN is a newer and heavier version than the one in the DETR paper. So "DETR is worse than Faster R-CNN on BDD100K" is true for these two checkpoints. It does not prove that transformers are worse.
- **The labels are the 2018-style BDD100K labels**, not the Detection 2020 file the team workflow names (see A0).
- **"Correct" depends on the labels.** Boxes counted as "nothing labeled there" can be real objects that BDD100K did not label, like the hood. So the 41% in B5 is a lower bound on how many boxes are reasonable.
- **Small-object sizes use box area.** COCO uses mask area, which is a bit smaller, so the size groups are close to COCO's but not identical.
- **Only DETR ResNet-50 was run.** The higher-resolution DC5 version, which the paper says is better on small objects, was not.
- **Timing changes by about 10%** from run to run on this computer, and other programs were open.
- **Person is not scored quite the same way on KITTI.** In the team code a BDD100K "rider" is ignored, but a KITTI "Cyclist" is dropped, so a person box on a KITTI cyclist counts as a mistake. Do not compare person AP between the two datasets (team summary, issue 4). Comparing DETR with Faster R-CNN on one dataset is fine.

# Files for Part B

- All numbers: [results.md](results/bdd100k/results.md), [errors.md](results/bdd100k/errors.md), and the `.json` files next to them.
- Figures: [results/bdd100k/figures](results/bdd100k/figures).
- Code and how to run it again: [README.md](README.md).
