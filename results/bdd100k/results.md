# DETR (ResNet-50) on BDD100K val

10000 images, 150618 ground-truth boxes, 8 classes.

## Detection accuracy

| | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---|---|---|---|---|---|
| All classes | 15.4 | 31.1 | 13.4 | 3.0 | 15.6 | 35.8 |
| Without train | 17.4 | 35.3 | 15.2 | 3.4 | 17.8 | 40.6 |

## By class

| Class | Boxes | Small | Medium | Large | AP | AP50 | AP small | AP medium | AP large |
|---|---|---|---|---|---|---|---|---|---|
| person | 13911 | 6640 | 6416 | 855 | 19.7 | 46.3 | 5.2 | 27.9 | 54.5 |
| bicycle | 1007 | 251 | 607 | 149 | 10.9 | 29.3 | 2.3 | 10.7 | 28.7 |
| car | 102506 | 44907 | 38493 | 19106 | 28.9 | 56.5 | 7.3 | 35.1 | 64.5 |
| motorcycle | 452 | 135 | 223 | 94 | 10.4 | 26.6 | 2.9 | 10.5 | 23.8 |
| bus | 1597 | 267 | 658 | 672 | 26.3 | 36.2 | 0.5 | 11.1 | 50.2 |
| train | 15 | 1 | 5 | 9 | 1.2 | 1.9 | 0.0 | 0.0 | 2.1 |
| truck | 4245 | 744 | 1835 | 1666 | 19.4 | 30.5 | 1.1 | 13.6 | 33.9 |
| traffic light | 26885 | 23707 | 3165 | 13 | 6.2 | 21.7 | 4.5 | 15.7 | 28.9 |

## Object sizes in the ground truth

| Size | Boxes | Share |
|---|---|---|
| small | 76652 | 50.9% |
| medium | 51402 | 34.1% |
| large | 22564 | 15.0% |

## Keeping only predictions with score >= 0.5 (IoU 0.5)

| Size | Boxes | Found | Recall | Precision |
|---|---|---|---|---|
| all | 150618 | 82015 | 54.5% | 41.2% |
| small | 76652 | 25671 | 33.5% | 26.4% |
| medium | 51402 | 36904 | 71.8% | 53.3% |
| large | 22564 | 19509 | 86.5% | 60.0% |

| Class | Recall (all sizes) | Recall small | Recall medium | Recall large | Precision |
|---|---|---|---|---|---|
| person | 56.3% | 36.3% | 73.1% | 86.8% | 32.8% |
| bicycle | 37.4% | 15.5% | 41.5% | 59.7% | 40.2% |
| car | 59.2% | 34.1% | 74.4% | 88.2% | 51.6% |
| motorcycle | 35.4% | 13.3% | 39.5% | 57.4% | 33.5% |
| bus | 37.9% | 1.5% | 25.5% | 64.4% | 51.1% |
| train | 13.3% | 0.0% | 0.0% | 22.2% | 3.0% |
| truck | 56.2% | 9.3% | 53.6% | 80.1% | 16.4% |
| traffic light | 36.9% | 33.0% | 65.9% | 61.5% | 24.8% |

## By timeofday

AP here is the mean over 7 classes (without train).

| | Images | Boxes | AP | AP50 | AP small | AP medium | AP large | AP car only |
|---|---|---|---|---|---|---|---|---|
| daytime | 5258 | 85913 | 20.1 | 40.0 | 4.3 | 22.6 | 46.5 | 34.1 |
| night | 3929 | 52110 | 11.3 | 25.0 | 2.2 | 9.7 | 24.7 | 19.8 |
| dawn/dusk | 778 | 12408 | 17.3 | 34.6 | 3.2 | 20.1 | 44.9 | 32.2 |

## By weather

AP here is the mean over 7 classes (without train).

| | Images | Boxes | AP | AP50 | AP small | AP medium | AP large | AP car only |
|---|---|---|---|---|---|---|---|---|
| clear | 5346 | 76157 | 15.4 | 31.7 | 3.4 | 16.0 | 37.3 | 25.2 |
| overcast | 1239 | 20695 | 18.8 | 39.0 | 4.2 | 22.6 | 42.0 | 34.6 |
| undefined | 1157 | 19405 | 22.1 | 42.4 | 4.8 | 21.8 | 42.2 | 35.9 |
| snowy | 769 | 11569 | 18.5 | 35.9 | 3.4 | 20.6 | 53.2 | 30.0 |
| rainy | 738 | 10656 | 16.4 | 32.3 | 3.0 | 16.0 | 42.6 | 28.0 |
| partly cloudy | 738 | 11954 | 20.4 | 40.7 | 4.6 | 22.7 | 52.7 | 33.1 |

## By weather (only images with timeofday = daytime)

AP here is the mean over 7 classes (without train).

| | Images | Boxes | AP | AP50 | AP small | AP medium | AP large | AP car only |
|---|---|---|---|---|---|---|---|---|
| clear | 1764 | 27766 | 20.2 | 39.6 | 4.9 | 24.9 | 52.4 | 33.2 |
| overcast | 1039 | 17697 | 18.7 | 39.2 | 4.4 | 23.0 | 39.4 | 34.7 |
| undefined | 994 | 17407 | 22.7 | 43.2 | 4.9 | 22.7 | 43.1 | 36.4 |
| partly cloudy | 638 | 10315 | 20.9 | 41.7 | 4.8 | 23.3 | 53.0 | 33.5 |
| snowy | 422 | 6599 | 19.9 | 38.9 | 4.1 | 25.7 | 54.0 | 33.2 |
| rainy | 396 | 6061 | 18.9 | 37.7 | 3.8 | 20.3 | 49.3 | 33.2 |

## By scene

AP here is the mean over 7 classes (without train).

| | Images | Boxes | AP | AP50 | AP small | AP medium | AP large | AP car only |
|---|---|---|---|---|---|---|---|---|
| city street | 6112 | 104107 | 17.8 | 36.0 | 3.4 | 17.2 | 41.9 | 29.1 |
| highway | 2499 | 27100 | 13.5 | 26.8 | 3.0 | 18.0 | 35.5 | 26.0 |
| residential | 1253 | 18038 | 19.8 | 39.2 | 4.1 | 22.9 | 44.6 | 32.2 |
| undefined | 53 | 452 | 14.8 | 31.4 | 1.5 | 10.6 | 36.8 | 15.8 |
