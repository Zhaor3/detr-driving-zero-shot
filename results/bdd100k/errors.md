# Error analysis (predictions with score >= 0.5, IoU 0.5)

10000 images. Ground truth: 150618 boxes (15.1 per image). Predictions kept: 198831 (19.9 per image).

Objects found: 82015 of 150618 (54.5%). Correct predictions: 82015 of 198831 (41.2%).

## Recall by object size

Size is the square root of the box area, in pixels of the 1280x720 image.

| Size (px) | Boxes | Share of all boxes | Found | Recall |
|---|---|---|---|---|
| < 8 | 1160 | 0.8% | 13 | 1.1% |
| 8-16 | 26694 | 17.7% | 4573 | 17.1% |
| 16-32 | 48798 | 32.4% | 21054 | 43.1% |
| 32-64 | 37385 | 24.8% | 25711 | 68.8% |
| 64-96 | 14017 | 9.3% | 11160 | 79.6% |
| 96-192 | 14441 | 9.6% | 12445 | 86.2% |
| > 192 | 8123 | 5.4% | 7059 | 86.9% |

## What the predictions are

| Kind | Count | Share |
|---|---|---|
| correct | 82015 | 41.2% |
| duplicate | 9905 | 5.0% |
| wrong class | 12177 | 6.1% |
| partial overlap | 56153 | 28.2% |
| nothing labeled there | 38581 | 19.4% |

| Predicted class | Predictions | Correct | Duplicate | Wrong class | Partial overlap | Nothing labeled there |
|---|---|---|---|---|---|---|
| person | 23859 | 32.8% | 6.1% | 1.0% | 24.7% | 35.4% |
| bicycle | 937 | 40.2% | 6.8% | 3.1% | 22.1% | 27.7% |
| car | 117720 | 51.6% | 6.2% | 1.1% | 30.9% | 10.2% |
| motorcycle | 477 | 33.5% | 3.8% | 12.6% | 10.7% | 39.4% |
| bus | 1183 | 51.1% | 1.4% | 28.9% | 3.0% | 15.6% |
| train | 66 | 3.0% | 0.0% | 37.9% | 0.0% | 59.1% |
| truck | 14525 | 16.4% | 0.9% | 70.2% | 2.5% | 9.9% |
| traffic light | 40064 | 24.8% | 2.2% | 0.1% | 32.9% | 40.0% |

## Most common class mix-ups

| DETR says | Label says | Count |
|---|---|---|
| truck | car | 9604 |
| car | truck | 857 |
| truck | bus | 583 |
| car | bus | 259 |
| bus | car | 196 |
| person | car | 170 |
| bus | truck | 146 |
| car | person | 70 |
| car | motorcycle | 39 |
| traffic light | car | 38 |
