# ROB 535 final project: team check and summary

Kim, Char and Ruoxiang. Written on December 4, 2026, before the poster deadline. The check was done on Ruoxiang's computer with the files from the team Drive.

This file answers three questions: are the three of us working on the same thing, are the results correct, and what goes on the poster. Every number in the tables is read from the result files by `tools/make_team_summary.py`, so nothing was typed by hand.

## 1. Short version

1. **We are on the same page.** Char (KITTI) and Ruoxiang (BDD100K) both ran Kim's code with the same settings: the same two models with the same weight files, the same three classes (person, car, truck), no training, and the same scoring.
2. **The results check out.** 126 automatic checks were run on the result files and all passed. Ruoxiang also ran KITTI again on a second computer and got Char's numbers (largest difference 0.06 AP points).
3. **Main result.** Faster R-CNN is more accurate than DETR on both datasets, and DETR is about 2.1 to 2.3 times faster. The accuracy gap is small on KITTI (3.0 AP points) and large on BDD100K (12.1 AP points). DETR loses the most on small objects.
4. **Six issues were found.** Three are fixed (timing on two different computers, no way to re-score Char's run, two figure styles). Three cannot be fixed by us and are written down so the poster does not claim too much (section 6).

| Dataset | Model | AP | AP50 | AP75 | AP small | AP medium | AP large | Time per image |
|---|---|---|---|---|---|---|---|---|
| KITTI | DETR | 24.7 | 48.0 | 22.5 | 16.4 | 22.2 | 35.0 | 40 ms |
| KITTI | Faster R-CNN | 27.8 | 51.5 | 27.4 | 20.5 | 26.0 | 35.2 | 93 ms |
| BDD100K | DETR | 22.6 | 44.3 | 20.2 | 4.5 | 25.5 | 51.3 | 48 ms |
| BDD100K | Faster R-CNN | 34.7 | 61.8 | 33.4 | 13.4 | 38.3 | 61.8 | 100 ms |

KITTI: 3,769 validation images, accuracy from Char's run. BDD100K: 10,000 validation images, Ruoxiang's run. Time per image is on one computer (RTX 5070 Ti) for both datasets.

## 2. Who did what

| Person | Part | What was checked here |
|---|---|---|
| Kim | The code and the rules for scoring (`run.py`, `data.py`, `detectors.py`, `scoring.py`, README, workflow PDF) | Read all of the code. The copy that was run is byte-for-byte the same as `Final-project-Kim.zip` on the Drive |
| Char | KITTI run, summary PDF, one figure, one example picture | All result files checked against each other; KITTI run again on a second computer; PDF numbers compared with the CSV files |
| Ruoxiang | BDD100K run (3 classes and 8 classes), extra analysis, this check | All result files checked against each other; saved predictions scored again without the team's scoring code |

## 3. Are we working on the same thing?

| Setting | Char (KITTI) | Ruoxiang (BDD100K) | Same? |
|---|---|---|---|
| Rules for scoring (protocol) | driving-coco-v1 | driving-coco-v1 | yes |
| DETR | Original DETR R50 (500 epochs, COCO) | Original DETR R50 (500 epochs, COCO) | yes (same weight file, SHA-256 equal) |
| DETR code version | 29901c51d7 | 29901c51d7 | yes |
| Faster R-CNN | Torchvision Faster R-CNN ResNet-50-FPN V2 (COCO_V1) | Torchvision Faster R-CNN ResNet-50-FPN V2 (COCO_V1) | yes (same weight file, SHA-256 equal) |
| Classes | person, car, truck | person, car, truck | yes |
| Training on the driving data | none (COCO weights) | none (COCO weights) | yes |
| Warm-up images / batch size | 5 / 1 | 5 / 1 | yes |
| Scoring library | pycocotools 2.0.10 | pycocotools 2.0.10 | yes |
| Images | 3,769 (the usual KITTI validation list) | 10,000 (BDD100K validation set) | different datasets |
| Computer | RTX 4070 Laptop GPU, 4 CPU threads | RTX 5070 Ti, 16 CPU threads | **no**, see issue 1 |
| Software | Python 3.12.14, PyTorch 2.8.0+cu126 | Python 3.13.15, PyTorch 2.8.0+cu128 | different builds, no effect on accuracy (see section 5) |

So the accuracy numbers of the two datasets come from the same method. Only the computer was different, and that matters for time, not for accuracy.

## 4. Results

All numbers in this section use the team code and the classes person, car and truck, unless it says otherwise. AP is the COCO-style AP in percent. Both models use their COCO weights with no training on driving data.

### 4.1 Detection accuracy

| Dataset | Model | AP | AP50 | AP75 |
|---|---|---|---|---|
| KITTI | DETR | 24.7 | 48.0 | 22.5 |
| KITTI | Faster R-CNN | 27.8 | 51.5 | 27.4 |
| BDD100K | DETR | 22.6 | 44.3 | 20.2 |
| BDD100K | Faster R-CNN | 34.7 | 61.8 | 33.4 |

- Faster R-CNN is ahead on both datasets: by 3.0 AP points on KITTI and by 12.1 on BDD100K.
- For comparison, on COCO (the data both models were trained on) the published numbers are 42.0 AP for DETR and 46.7 AP for this Faster R-CNN, a gap of 4.7. We did not measure these two COCO numbers ourselves, and they are over all 80 COCO classes, so this is only a rough comparison.
- So on KITTI the gap is no bigger than on COCO, and on BDD100K it is much bigger.

![Accuracy on KITTI and BDD100K](poster_figures/poster_1_accuracy.png)

### 4.2 Object sizes

| Dataset | Size | Labeled boxes | DETR AP | Faster R-CNN AP | DETR as a share of Faster R-CNN |
|---|---|---|---|---|---|
| KITTI | small | 2,817 (16%) | 16.4 | 20.5 | 80% |
| KITTI | medium | 8,921 (52%) | 22.2 | 26.0 | 86% |
| KITTI | large | 5,533 (32%) | 35.0 | 35.2 | 99% |
| BDD100K | small | 52,050 (43%) | 4.5 | 13.4 | 34% |
| BDD100K | medium | 46,436 (39%) | 25.5 | 38.3 | 67% |
| BDD100K | large | 21,527 (18%) | 51.3 | 61.8 | 83% |

Small means the box is under 32×32 pixels, large means over 96×96 pixels (the COCO rule).

- On both datasets DETR is closest to Faster R-CNN on large objects and furthest behind on small ones (KITTI: 99% on large, 80% on small. BDD100K: 83% on large, 34% on small).
- BDD100K has many more small objects (43% of its boxes, KITTI 16%). This is one reason the overall gap is bigger on BDD100K.
- DETR's AP on small BDD100K objects is only 4.5.

![AP by object size](poster_figures/poster_2_sizes.png)

![DETR's AP as a share of Faster R-CNN's AP, by object size](poster_figures/poster_5_size_gap.png)

### 4.3 By class

| Dataset | Class | Labeled boxes | DETR AP | Faster R-CNN AP | DETR AP50 | Faster R-CNN AP50 |
|---|---|---|---|---|---|---|
| KITTI | person | 2,280 | 19.3 | 22.3 | 45.8 | 52.1 |
| KITTI | car | 14,385 | 46.1 | 50.5 | 83.2 | 86.4 |
| KITTI | truck | 606 | 8.8 | 10.5 | 14.9 | 16.0 |
| BDD100K | person | 13,262 | 19.5 | 30.3 | 46.0 | 63.6 |
| BDD100K | car | 102,506 | 28.9 | 39.2 | 56.5 | 71.3 |
| BDD100K | truck | 4,245 | 19.4 | 34.7 | 30.5 | 50.4 |

- Car is the best class on KITTI for both models.
- Truck is very low on KITTI for both models. KITTI's "Truck" and COCO's "truck" do not mean quite the same vehicles (for example, COCO's truck class includes pickup trucks), and KITTI has few trucks. Do not read much into this number.
- Person and truck AP should not be compared between the two datasets (issue 4 in section 6).

![AP by class](poster_figures/poster_3_by_class.png)

### 4.4 Inference time

| Run | Computer | Images | DETR | Faster R-CNN | Faster R-CNN ÷ DETR |
|---|---|---|---|---|---|
| KITTI, Char's run | RTX 4070 Laptop GPU, 4 threads | 3,769 | 59.4 ms | 125.0 ms | 2.10 |
| KITTI, rerun | RTX 5070 Ti, 16 threads | 3,769 | 40.3 ms | 93.3 ms | 2.31 |
| BDD100K, person / car / truck run | RTX 5070 Ti, 16 threads | 10,000 | 47.5 ms | 99.8 ms | 2.10 |
| BDD100K, 8-class run (same images) | RTX 5070 Ti, 16 threads | 10,000 | 41.6 ms | 94.7 ms | 2.28 |
| BDD100K, short check right after the KITTI rerun | RTX 5070 Ti, 16 threads | 1,000 | 45.8 ms | 101.5 ms | 2.22 |

Mean time for one image, one image at a time. It includes resizing the image, the model, and turning the output into boxes. It does not include reading the image file from disk.

- DETR is 2.1 to 2.3 times faster than this Faster R-CNN in every run, on both computers.
- On the RTX 5070 Ti: DETR takes 40 ms on KITTI and 42 to 48 ms on BDD100K. Faster R-CNN takes 93 ms on KITTI and 95 to 102 ms on BDD100K.
- The same BDD100K images gave 47.5 ms in one run and 41.6 ms in another, so a difference of a few ms between runs means nothing.
- Do not compare Char's times with Ruoxiang's times. They are from different computers.

Where the time goes (median per image, 300 images, measured step by step):

| Model | Dataset | Image size | Prepare image (CPU) | Model (GPU) | Other | Total |
|---|---|---|---|---|---|---|
| DETR | KITTI | 1242×375 | 6.7 ms | 30.7 ms | 1.2 ms | 38.7 ms |
| DETR | BDD100K | 1280×720 | 12.5 ms | 30.2 ms | 1.6 ms | 44.6 ms |
| Faster R-CNN | KITTI | 1242×375 | 1.3 ms | 90.2 ms | 0.7 ms | 92.3 ms |
| Faster R-CNN | BDD100K | 1280×720 | 2.4 ms | 96.1 ms | 1.2 ms | 99.8 ms |

A KITTI image has about half the pixels of a BDD100K image, but DETR's model step takes the same time for both (31 ms and 30 ms). The difference between the datasets comes from resizing the bigger BDD100K image on the CPU (12 ms against 7 ms).

![Time per image](poster_figures/poster_4_time.png)

### 4.5 More from BDD100K

**Day and night** (team code, person / car / truck, the saved predictions scored again for each group of images):

| Time of day | Images | DETR AP | Faster R-CNN AP | DETR AP small | Faster R-CNN AP small |
|---|---|---|---|---|---|
| daytime | 5,258 | 25.7 | 37.9 | 5.4 | 15.2 |
| dawn/dusk | 778 | 23.2 | 35.6 | 5.1 | 14.3 |
| night | 3,929 | 14.9 | 26.0 | 2.5 | 8.3 |

Both models lose about the same number of AP points at night (DETR 10.8, Faster R-CNN 11.9). For DETR that is a bigger share of its score.

![BDD100K by time of day](poster_figures/poster_6_day_night.png)

**All 8 classes that BDD100K shares with COCO** (a separate run, BDD100K only, because KITTI does not have these classes):

| Class | Labeled boxes | DETR AP | Faster R-CNN AP |
|---|---|---|---|
| person | 13,262 | 19.5 | 30.3 |
| bicycle | 1,007 | 10.8 | 18.8 |
| car | 102,506 | 28.9 | 39.2 |
| motorcycle | 452 | 10.4 | 18.9 |
| bus | 1,597 | 26.3 | 36.7 |
| train | 15 | 1.2 | 1.8 |
| truck | 4,245 | 19.4 | 34.7 |
| traffic light | 26,885 | 6.2 | 14.5 |
| **all 8 classes** |  | **15.3** | **24.3** |

Ruoxiang's write-up [BDD100K_results.md](BDD100K_results.md) has more (weather, error types, an NMS test). Its Part B uses Ruoxiang's own scripts and a slightly different way of scoring, so do not put Part B numbers in the same table as the numbers here.

### 4.6 Example pictures

One picture per dataset. The script picked the pictures, not a person: it takes the busy picture where each model finds a share of the labels closest to its average. Green boxes are labels the model found, red boxes are labels it missed.

![BDD100K example](poster_figures/poster_7_example_bdd100k.png)

![KITTI example](poster_figures/poster_8_example_kitti.png)

Char also made a close-up of one small KITTI car that DETR misses and Faster R-CNN finds (`KITTI_Small_Car_Example.jpg` in Char's folder on the Drive). It is a good picture for the small-object point.

## 5. How the results were checked

`tools/verify_team_results.py` was run on four runs: Char's KITTI run, the KITTI rerun, and the two BDD100K runs. Result: 126 checks passed, 0 failed. The full list is in [results/team_check/verification_log.txt](results/team_check/verification_log.txt). The checks are:

1. The label file is the one the run really used (its SHA-256 is stored in the run).
2. The number of images and boxes in the label file matches the result files, and every box lies inside its image.
3. The three result files of each model (`comparison.csv`, `metrics.json`, `coco_summary.txt`) say the same numbers.
4. The overall AP is the mean of the per-class AP.
5. The timing numbers can be computed again from the per-image times.
6. Where the predictions were saved, they were scored again with pycocotools directly, without the team's scoring code. This gave the same AP to 6 decimals for the KITTI rerun and both BDD100K runs.
7. All runs used the same protocol, the same weight files and the same DETR code version.

**KITTI was run twice, on two computers.** Ruoxiang downloaded the KITTI validation images and ran Char's three commands again.

- The prepared label file is byte-for-byte the same as Char's (same SHA-256).
- The accuracy is the same: the largest difference over the 12 overall numbers of both models is 0.06 AP points, and over the per-class numbers 0.07. Differences this small come from the different graphics cards.

| KITTI | DETR, Char | DETR, rerun | Faster R-CNN, Char | Faster R-CNN, rerun |
|---|---|---|---|---|
| AP | 24.74 | 24.75 | 27.76 | 27.76 |
| AP50 | 47.97 | 47.97 | 51.51 | 51.51 |
| AP75 | 22.54 | 22.54 | 27.43 | 27.43 |
| AP small | 16.37 | 16.40 | 20.52 | 20.51 |
| AP medium | 22.23 | 22.24 | 25.99 | 25.99 |
| AP large | 35.01 | 35.01 | 35.24 | 35.24 |

Char's summary PDF and figure were also compared with Char's CSV files. All numbers match.

## 6. Issues found

**Fixed:**

- **Issue 1. Time was measured on two different computers.** Char used the RTX 4070 Laptop GPU with 4 CPU threads, Ruoxiang the RTX 5070 Ti with 16. Putting the KITTI and BDD100K times next to each other would have compared the computers, not the datasets. Fix: KITTI was run again on the RTX 5070 Ti, and the poster time figure uses only that computer.
- **Issue 2. Char's upload has no saved predictions**, so Char's AP could not be scored again from the outside. Fix: the KITTI rerun gives the same label file and the same AP, and its predictions were scored again.
- **Issue 3. Two figure styles.** Char's figure and Ruoxiang's figures used different colors and layouts. Fix: one script (`scripts/make_poster_figures.py`) now draws all poster charts for both datasets in one style, straight from the CSV files. Day and night was only available for DETR with a different scoring, so it was scored again with the team scoring for both models.

**Not fixable by us, keep in mind for the poster:**

- **Issue 4. Person is not scored the same way on the two datasets.** On BDD100K a "rider" is ignored: a person box on a rider is neither right nor wrong. On KITTI a "Cyclist" is dropped: a person box on a cyclist counts as a mistake. KITTI validation has 893 cyclists and 2,280 pedestrians, so this matters. As a test, the KITTI predictions were scored again with cyclists ignored: person AP goes from 19.3 to 24.1 for DETR and from 22.3 to 26.2 for Faster R-CNN, and the 3-class AP from 24.7 to 26.4 and from 27.8 to 29.1. The gap between the models stays about the same (3.0 and 2.7 AP points), so the comparison of DETR with Faster R-CNN is not affected. The official KITTI numbers were not changed. If Kim wants the two datasets to follow one rule, the change is one line in `data.py` (add cyclist to the ignored KITTI labels for person).
- **Issue 5. BDD100K label file.** The workflow asks for `det_val.json` (the 2020 labels). It could not be downloaded, so the run uses the 2018-style labels of the same 10,000 images. If someone has `det_val.json`, the BDD100K run should be repeated with it (about 30 minutes).
- **Issue 6. The Faster R-CNN here is torchvision's V2 model**, which is bigger and more accurate than the Faster R-CNN in the DETR paper. "DETR is about twice as fast" is true for these two models on our computers. It is not a general statement about transformers and CNNs.

**Checked, no problem found:**

- Kim's code: the DETR resize rule, the strict loading of the weights, the handling of ignored regions, the per-class AP and the timing window were read line by line.
- Different Python and PyTorch builds on the two computers (Python 3.12 and 3.13, CUDA 12.6 and 12.8): the KITTI rerun shows this does not change the accuracy.
- Char's PDF and figure: all numbers match the CSV files.

## 7. What the poster can say

These statements are supported by the numbers:

- Without any training on driving data, DETR reaches 24.7 AP on KITTI and 22.6 AP on BDD100K (person, car, truck). Faster R-CNN reaches 27.8 and 34.7.
- DETR is about 2.1 to 2.3 times faster per image than torchvision's Faster R-CNN V2 (about 40 to 48 ms against 93 to 102 ms on the RTX 5070 Ti).
- DETR is weakest on small objects: on BDD100K its AP on small objects is 4.5 against 13.4 for Faster R-CNN. On large objects it is close (99% of Faster R-CNN's AP on KITTI, 83% on BDD100K).
- BDD100K is the harder dataset for DETR: 43% of its objects are small and 39% of its images are at night, where DETR drops from 25.7 to 14.9 AP.

Better not to say:

- "KITTI is faster than BDD100K" using Char's and Ruoxiang's original times (different computers).
- "Person (or truck) is detected better on one dataset than on the other" (the labels do not mean the same thing, issue 4 and section 4.3).
- "Transformers are faster than CNNs" (issue 6).

## 8. Poster figures

All in the folder `poster_figures`, 300 dpi, DETR in blue and Faster R-CNN in gray.

| File | What it shows | Numbers from |
|---|---|---|
| `poster_1_accuracy.png` | AP, AP50, AP75 on both datasets | Char's KITTI run, Ruoxiang's BDD100K run |
| `poster_2_sizes.png` | AP for small, medium and large objects | same |
| `poster_3_by_class.png` | AP for person, car, truck | same |
| `poster_4_time.png` | Time per image on one computer | KITTI rerun and BDD100K run, both on the RTX 5070 Ti |
| `poster_5_size_gap.png` | DETR's AP as a share of Faster R-CNN's AP, by object size | Char's KITTI run, Ruoxiang's BDD100K run |
| `poster_6_day_night.png` | BDD100K by time of day | BDD100K run, scored again per group |
| `poster_7_example_bdd100k.png` | One BDD100K picture: labels, DETR, Faster R-CNN | BDD100K run |
| `poster_8_example_kitti.png` | One KITTI picture: labels, DETR, Faster R-CNN | KITTI rerun |

## 9. Files and how to repeat the check

| File | What it is |
|---|---|
| `tools/verify_team_results.py` | The checker (section 5) |
| `tools/make_team_summary.py` | Writes this file from the result files |
| `scripts/make_poster_figures.py`, `scripts/make_poster_example.py` | Draw the poster figures |
| `scripts/team_conditions.py` | Scores the BDD100K predictions again by time of day and weather |
| `scripts/time_stages.py` | Measures where the time per image goes |
| `scripts/kitti_cyclist_check.py` | The cyclist test in issue 4 |
| `scripts/download_kitti_val.py` | Downloads only the 3,769 KITTI validation images (3 GB instead of 12 GB) |
| `results/team_check/` | Output of the checks: `verification_log.txt`, `time_stages.json`, `kitti_cyclist_check.json` |
| `results/team_check/kitti_rerun/` | Result files of the KITTI rerun |
| `results/bdd100k_team/` | BDD100K result files and `conditions.json` (day, night, weather) |

The exact commands are in the README, in the part "Team check".
