"""Two extra checks on the DETR output.

1. Does NMS help? The paper says DETR does not need NMS. Here NMS is applied to DETR's
   predictions anyway and AP is computed again, to see if that is also true on this data.
2. The truck / car mix-up: when DETR puts a "truck" box on something labeled "car", did it
   also put a "car" box on it (two boxes, two classes) or only the "truck" box?
3. How often DETR puts a vehicle box on the hood of our own car (BDD100K does not label it).

Usage:
    python extra_checks.py --gt <coco_json> --dets <detections.npz> --out <output_dir>
"""
import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms, box_iou


def evaluate(gt, dets, cat_ids, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.catIds = cat_ids
        E.params.imgIds = img_ids
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats * 100
    return {"AP": s[0], "AP50": s[1], "AP75": s[2], "AP_small": s[3], "AP_medium": s[4],
            "AP_large": s[5], "predictions": int(len(dets))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--score-thr", type=float, default=0.5)
    args = p.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(args.gt)
    cat_ids = sorted(gt.getCatIds())
    names = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    d = np.load(args.dets)
    img_ids = sorted(set(d["image_id"].tolist()))
    keep = np.isin(d["category_id"], cat_ids)
    dets = np.column_stack([d["image_id"][keep], d["bbox"][keep], d["score"][keep],
                            d["category_id"][keep]]).astype(np.float64)

    # ---- 1. NMS
    xyxy = torch.tensor(dets[:, 1:5])
    xyxy[:, 2:] += xyxy[:, :2]
    score = torch.tensor(dets[:, 5])
    img = torch.tensor(dets[:, 0]).long()
    cls = torch.tensor(dets[:, 6]).long()
    res = {"nms": {"no NMS (DETR as it is)": evaluate(gt, dets, cat_ids, img_ids)}}
    for label, thr, groups in [
        ("NMS per class, IoU 0.7", 0.7, img * 1000 + cls),
        ("NMS per class, IoU 0.5", 0.5, img * 1000 + cls),
        ("NMS across classes, IoU 0.7", 0.7, img),
    ]:
        kept = batched_nms(xyxy, score, groups, thr).numpy()
        res["nms"][label] = evaluate(gt, dets[kept], cat_ids, img_ids)
    for label, r in res["nms"].items():
        print(f"{label:30s} AP {r['AP']:.2f}  AP50 {r['AP50']:.2f}  AP75 {r['AP75']:.2f}  "
              f"small {r['AP_small']:.2f}  medium {r['AP_medium']:.2f}  large {r['AP_large']:.2f}  "
              f"({r['predictions']} predictions)")

    # ---- 2. truck boxes on cars
    car, truck = 3, 8
    gt_by_img = defaultdict(list)
    for a in gt.dataset["annotations"]:
        if a["category_id"] == car:
            gt_by_img[a["image_id"]].append(a["bbox"])
    conf = dets[dets[:, 5] >= args.score_thr]
    order = np.argsort(conf[:, 0], kind="stable")
    conf = conf[order]
    n_truck_on_car = n_also_car = n_truck = 0
    for image_id in img_ids:
        s, e = np.searchsorted(conf[:, 0], image_id), np.searchsorted(conf[:, 0], image_id, side="right")
        rows = conf[s:e]
        trucks = rows[rows[:, 6] == truck]
        n_truck += len(trucks)
        if not len(trucks) or not gt_by_img[image_id]:
            continue
        g = torch.tensor(gt_by_img[image_id], dtype=torch.float64)
        g[:, 2:] += g[:, :2]
        t = torch.tensor(trucks[:, 1:5])
        t[:, 2:] += t[:, :2]
        cars = rows[rows[:, 6] == car]
        c = torch.tensor(cars[:, 1:5]).reshape(-1, 4)
        c[:, 2:] += c[:, :2]
        iou_t = box_iou(t, g)                       # truck predictions x labeled cars
        best_iou, best_g = iou_t.max(1)
        hit = best_iou >= 0.5
        n_truck_on_car += int(hit.sum())
        if len(c) and hit.any():
            car_found = (box_iou(c, g) >= 0.5).any(0)  # labeled car also has a "car" prediction
            n_also_car += int(car_found[best_g[hit]].sum())
    res["truck_on_car"] = {
        "score_threshold": args.score_thr,
        "truck_predictions": n_truck,
        "truck_predictions_on_a_labeled_car": n_truck_on_car,
        "of_those_the_car_also_has_a_car_prediction": n_also_car,
        "of_those_truck_is_the_only_prediction": n_truck_on_car - n_also_car,
    }
    print(json.dumps(res["truck_on_car"], indent=2))

    # ---- 3. boxes on the hood of our own car
    # a confident vehicle box that touches the bottom of the image and is wider than 60% of it
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt.dataset["images"]}
    all_gt = defaultdict(list)
    for a in gt.dataset["annotations"]:
        all_gt[a["image_id"]].append(a["bbox"])
    vehicle = np.isin(conf[:, 6], [3, 6, 8])  # car, bus, truck
    w_img = np.array([sizes[int(i)][0] for i in conf[:, 0]])
    h_img = np.array([sizes[int(i)][1] for i in conf[:, 0]])
    hood = vehicle & (conf[:, 2] + conf[:, 4] >= 0.97 * h_img) & (conf[:, 3] >= 0.6 * w_img)
    labeled = 0
    for row in conf[hood]:
        g = torch.tensor(all_gt[int(row[0])], dtype=torch.float64).reshape(-1, 4)
        g[:, 2:] += g[:, :2]
        b = torch.tensor(row[1:5])[None].clone()
        b[:, 2:] += b[:, :2]
        if len(g) and box_iou(b, g).max() >= 0.5:
            labeled += 1
    res["hood_boxes"] = {
        "score_threshold": args.score_thr,
        "boxes": int(hood.sum()),
        "images_with_one": int(len(set(conf[hood, 0].tolist()))),
        "images": len(img_ids),
        "boxes_that_match_a_labeled_object": labeled,
    }
    print(json.dumps(res["hood_boxes"], indent=2))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "extra_checks.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
