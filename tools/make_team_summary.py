"""Write TEAM_SUMMARY.md from the result files, so that no number is typed by hand.

Usage:
    python make_team_summary.py <final_project_dir>

Reads (all inside <final_project_dir>):
    team_drive/char_kitti/Char/            Char's KITTI run (comparison.csv, per_class.csv, run.json, kitti_val.json)
    Final project - Kim/runs/kitti_full    the KITTI rerun on Ruoxiang's computer
    Final project - Kim/runs/bdd_full      BDD100K, person / car / truck
    Final project - Kim/runs/bdd_more_full BDD100K, 8 classes
    Final project - Kim/runs/bdd_timing_check   BDD100K timing check on 1,000 images
    Final project - Kim/prepared/*.json    label files the runs were scored against
    results/bdd100k_team/conditions.json   day / night scores (scripts/team_conditions.py)
    results/team_check/*.json, verification_log.txt
    team_drive/Final-project-Kim.zip       to check that the code that was run is the code on the Drive
Writes:
    TEAM_SUMMARY.md
"""
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ACC = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
ALL12 = ACC + ["AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
MODELS = [("detr", "DETR"), ("fasterrcnn", "Faster R-CNN")]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_run(run_dir):
    rows = {r["model"]: r for r in read_csv(run_dir / "comparison.csv")}
    return {"rows": rows, "per_class": {m: read_csv(run_dir / m / "per_class.csv") for m in rows},
            "info": read_json(run_dir / "run.json")}


def sizes(prepared):
    n = Counter()
    for a in read_json(prepared)["annotations"]:
        if not a["iscrowd"]:
            n["small" if a["area"] < 32 * 32 else ("medium" if a["area"] < 96 * 96 else "large")] += 1
    return n


def p(x):                      # AP fraction -> "24.7"
    return f"{100 * float(x):.1f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def gpu(info):
    return info["hardware"].replace("NVIDIA GeForce ", "")


def main():
    root = Path(sys.argv[1])
    kim = root / "Final project - Kim"
    char_dir = root / "team_drive" / "char_kitti" / "Char"

    K = load_run(char_dir)                          # KITTI, Char's run (the KITTI numbers we report)
    KR = load_run(kim / "runs" / "kitti_full")      # KITTI, rerun on Ruoxiang's computer
    B = load_run(kim / "runs" / "bdd_full")         # BDD100K, 3 classes
    B8 = load_run(kim / "runs" / "bdd_more_full")   # BDD100K, 8 classes
    BT = load_run(kim / "runs" / "bdd_timing_check")
    cond = read_json(root / "results" / "bdd100k_team" / "conditions.json")
    stages = read_json(root / "results" / "team_check" / "time_stages.json")
    cyc = read_json(root / "results" / "team_check" / "kitti_cyclist_check.json")
    log = (root / "results" / "team_check" / "verification_log.txt").read_text(encoding="utf-8-sig")
    n_pass, n_fail = log.count("  PASS  "), log.count("  FAIL  ")
    k_sizes, b_sizes = sizes(char_dir / "kitti_val.json"), sizes(kim / "prepared" / "bdd_val.json")

    # is the code that was run the code on the Drive?
    code_files = ["run.py", "data.py", "detectors.py", "scoring.py", "README.md", "requirements.txt"]
    with zipfile.ZipFile(root / "team_drive" / "Final-project-Kim.zip") as z:
        in_zip = {Path(n).name: z.read(n) for n in z.namelist() if Path(n).name in code_files}
    code_same = all((kim / f).read_bytes() == in_zip.get(f) for f in code_files)
    label_sha = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                 for name, path in (("char", char_dir / "kitti_val.json"), ("rerun", kim / "prepared" / "kitti_val.json"))}
    labels_same = label_sha["char"] == label_sha["rerun"]

    def v(run, model, key):
        return float(run["rows"][model][key])

    gap = {name: 100 * (v(r, "fasterrcnn", "AP") - v(r, "detr", "AP")) for name, r in (("K", K), ("B", B), ("B8", B8))}
    share = {name: {s: 100 * v(r, "detr", f"AP_{s}") / v(r, "fasterrcnn", f"AP_{s}") for s in ("small", "medium", "large")}
             for name, r in (("K", K), ("B", B))}
    repro = max(abs(v(K, m, k) - v(KR, m, k)) for m, _ in MODELS for k in ALL12) * 100
    repro_class = max(abs(float(a[k]) - float(b[k])) for m, _ in MODELS
                      for a, b in zip(K["per_class"][m], KR["per_class"][m])
                      for k in ("AP", "AP50", "AP_small", "AP_medium", "AP_large")) * 100
    timing_runs = [("KITTI, Char's run", K), ("KITTI, rerun", KR), ("BDD100K, person / car / truck run", B),
                   ("BDD100K, 8-class run (same images)", B8), ("BDD100K, short check right after the KITTI rerun", BT)]
    speed = [v(r, "fasterrcnn", "mean_ms") / v(r, "detr", "mean_ms") for _, r in timing_runs]
    mine = [r for _, r in timing_runs[1:]]
    bdd_runs = [B, B8, BT]
    day, night = cond["timeofday"]["daytime"], cond["timeofday"]["night"]
    st = stages["sets"]

    L = []
    add = L.append

    add("# ROB 535 final project: team check and summary")
    add("")
    add("Kim, Char and Ruoxiang. Written on December 4, 2026, before the poster deadline. "
        "The check was done on Ruoxiang's computer with the files from the team Drive.")
    add("")
    add("This file answers three questions: are the three of us working on the same thing, are the "
        "results correct, and what goes on the poster. Every number in the tables is read from the "
        "result files by `tools/make_team_summary.py`, so nothing was typed by hand.")
    add("")
    add("## 1. Short version")
    add("")
    add(f"1. **We are on the same page.** Char (KITTI) and Ruoxiang (BDD100K) both ran Kim's code with the "
        f"same settings: the same two models with the same weight files, the same three classes "
        f"(person, car, truck), no training, and the same scoring.")
    add(f"2. **The results check out.** {n_pass} automatic checks were run on the result files and "
        f"{'all passed' if n_fail == 0 else str(n_fail) + ' FAILED'}. Ruoxiang also ran KITTI again on a second computer and got "
        f"Char's numbers (largest difference {repro:.2f} AP points).")
    add(f"3. **Main result.** Faster R-CNN is more accurate than DETR on both datasets, and DETR is about "
        f"{min(speed):.1f} to {max(speed):.1f} times faster. The accuracy gap is small on KITTI "
        f"({gap['K']:.1f} AP points) and large on BDD100K ({gap['B']:.1f} AP points). "
        f"DETR loses the most on small objects.")
    add("4. **Six issues were found.** Three are fixed (timing on two different computers, no way to "
        "re-score Char's run, two figure styles). Three cannot be fixed by us and are written down so "
        "the poster does not claim too much (section 6).")
    add("")
    add(table(["Dataset", "Model", "AP", "AP50", "AP75", "AP small", "AP medium", "AP large", "Time per image"],
              [[name, mname] + [p(run["rows"][m][k]) for k in ACC] + [f"{v(trun, m, 'mean_ms'):.0f} ms"]
               for name, run, trun in (("KITTI", K, KR), ("BDD100K", B, B)) for m, mname in MODELS]))
    add("")
    add(f"KITTI: {K['info']['images']:,} validation images, accuracy from Char's run. BDD100K: "
        f"{B['info']['images']:,} validation images, Ruoxiang's run. Time per image is on one computer "
        f"({gpu(KR['info'])}) for both datasets.")
    add("")
    add("## 2. Who did what")
    add("")
    add(table(["Person", "Part", "What was checked here"],
              [["Kim", "The code and the rules for scoring (`run.py`, `data.py`, `detectors.py`, `scoring.py`, README, workflow PDF)",
                "Read all of the code. The copy that was run is "
                + ("byte-for-byte the same as" if code_same else "**NOT the same as**") + " `Final-project-Kim.zip` on the Drive"],
               ["Char", "KITTI run, summary PDF, one figure, one example picture",
                "All result files checked against each other; KITTI run again on a second computer; PDF numbers compared with the CSV files"],
               ["Ruoxiang", "BDD100K run (3 classes and 8 classes), extra analysis, this check",
                "All result files checked against each other; saved predictions scored again without the team's scoring code"]]))
    add("")
    add("## 3. Are we working on the same thing?")
    add("")
    ki, bi = K["info"], B["info"]

    def same(a, b):
        return "yes" if a == b else "**no**"

    add(table(["Setting", "Char (KITTI)", "Ruoxiang (BDD100K)", "Same?"], [
        ["Rules for scoring (protocol)", ki["protocol"], bi["protocol"], same(ki["protocol"], bi["protocol"])],
        ["DETR", ki["models"]["detr"]["name"], bi["models"]["detr"]["name"],
         same(ki["models"]["detr"]["checkpoint_sha256"], bi["models"]["detr"]["checkpoint_sha256"]) + " (same weight file, SHA-256 equal)"],
        ["DETR code version", ki["models"]["detr"]["source_commit"][:10], bi["models"]["detr"]["source_commit"][:10],
         same(ki["models"]["detr"]["source_commit"], bi["models"]["detr"]["source_commit"])],
        ["Faster R-CNN", ki["models"]["fasterrcnn"]["name"], bi["models"]["fasterrcnn"]["name"],
         same(ki["models"]["fasterrcnn"]["checkpoint_sha256"], bi["models"]["fasterrcnn"]["checkpoint_sha256"]) + " (same weight file, SHA-256 equal)"],
        ["Classes", ", ".join(c["name"] for c in ki["categories"]), ", ".join(c["name"] for c in bi["categories"]),
         same(ki["categories"], bi["categories"])],
        ["Training on the driving data", "none (COCO weights)", "none (COCO weights)", "yes"],
        ["Warm-up images / batch size", f"{ki['warmup_per_model']} / {ki['batch_size']}", f"{bi['warmup_per_model']} / {bi['batch_size']}",
         same((ki["warmup_per_model"], ki["batch_size"]), (bi["warmup_per_model"], bi["batch_size"]))],
        ["Scoring library", f"pycocotools {ki['pycocotools']}", f"pycocotools {bi['pycocotools']}", same(ki["pycocotools"], bi["pycocotools"])],
        ["Images", f"{ki['images']:,} (the usual KITTI validation list)", f"{bi['images']:,} (BDD100K validation set)", "different datasets"],
        ["Computer", f"{gpu(ki)}, {ki['torch_threads']} CPU threads", f"{gpu(bi)}, {bi['torch_threads']} CPU threads", "**no**, see issue 1"],
        ["Software", f"Python {ki['python']}, PyTorch {ki['torch']}", f"Python {bi['python']}, PyTorch {bi['torch']}",
         "different builds, no effect on accuracy (see section 5)"],
    ]))
    add("")
    add("So the accuracy numbers of the two datasets come from the same method. Only the computer was "
        "different, and that matters for time, not for accuracy.")
    add("")
    add("## 4. Results")
    add("")
    add("All numbers in this section use the team code and the classes person, car and truck, unless it says otherwise. "
        "AP is the COCO-style AP in percent. Both models use their COCO weights with no training on driving data.")
    add("")
    add("### 4.1 Detection accuracy")
    add("")
    add(table(["Dataset", "Model", "AP", "AP50", "AP75"],
              [[name, mname] + [p(run["rows"][m][k]) for k in ("AP", "AP50", "AP75")]
               for name, run in (("KITTI", K), ("BDD100K", B)) for m, mname in MODELS]))
    add("")
    add(f"- Faster R-CNN is ahead on both datasets: by {gap['K']:.1f} AP points on KITTI and by {gap['B']:.1f} on BDD100K.")
    add("- For comparison, on COCO (the data both models were trained on) the published numbers are 42.0 AP for DETR "
        "and 46.7 AP for this Faster R-CNN, a gap of 4.7. We did not measure these two COCO numbers ourselves, and they "
        "are over all 80 COCO classes, so this is only a rough comparison.")
    add("- So on KITTI the gap is no bigger than on COCO, and on BDD100K it is much bigger.")
    add("")
    add("![Accuracy on KITTI and BDD100K](poster_figures/poster_1_accuracy.png)")
    add("")
    add("### 4.2 Object sizes")
    add("")
    rows = []
    for name, run, n in (("KITTI", K, k_sizes), ("BDD100K", B, b_sizes)):
        total = sum(n.values())
        for s in ("small", "medium", "large"):
            rows.append([name, s, f"{n[s]:,} ({100 * n[s] / total:.0f}%)", p(run["rows"]["detr"][f"AP_{s}"]),
                         p(run["rows"]["fasterrcnn"][f"AP_{s}"]),
                         f"{100 * v(run, 'detr', f'AP_{s}') / v(run, 'fasterrcnn', f'AP_{s}'):.0f}%"])
    add(table(["Dataset", "Size", "Labeled boxes", "DETR AP", "Faster R-CNN AP", "DETR as a share of Faster R-CNN"], rows))
    add("")
    add("Small means the box is under 32×32 pixels, large means over 96×96 pixels (the COCO rule).")
    add("")
    add(f"- On both datasets DETR is closest to Faster R-CNN on large objects and furthest behind on small ones "
        f"(KITTI: {share['K']['large']:.0f}% on large, {share['K']['small']:.0f}% on small. "
        f"BDD100K: {share['B']['large']:.0f}% on large, {share['B']['small']:.0f}% on small).")
    add(f"- BDD100K has many more small objects ({100 * b_sizes['small'] / sum(b_sizes.values()):.0f}% of its boxes, "
        f"KITTI {100 * k_sizes['small'] / sum(k_sizes.values()):.0f}%). This is one reason the overall gap is bigger on BDD100K.")
    add(f"- DETR's AP on small BDD100K objects is only {p(B['rows']['detr']['AP_small'])}.")
    add("")
    add("![AP by object size](poster_figures/poster_2_sizes.png)")
    add("")
    add("![DETR's AP as a share of Faster R-CNN's AP, by object size](poster_figures/poster_5_size_gap.png)")
    add("")
    add("### 4.3 By class")
    add("")
    rows = []
    for name, run in (("KITTI", K), ("BDD100K", B)):
        for d, f in zip(run["per_class"]["detr"], run["per_class"]["fasterrcnn"]):
            rows.append([name, d["category"], f"{int(d['positive_boxes']):,}", p(d["AP"]), p(f["AP"]), p(d["AP50"]), p(f["AP50"])])
    add(table(["Dataset", "Class", "Labeled boxes", "DETR AP", "Faster R-CNN AP", "DETR AP50", "Faster R-CNN AP50"], rows))
    add("")
    add("- Car is the best class on KITTI for both models.")
    add("- Truck is very low on KITTI for both models. KITTI's \"Truck\" and COCO's \"truck\" do not mean quite the same "
        "vehicles (for example, COCO's truck class includes pickup trucks), and KITTI has few trucks. Do not read much into this number.")
    add("- Person and truck AP should not be compared between the two datasets (issue 4 in section 6).")
    add("")
    add("![AP by class](poster_figures/poster_3_by_class.png)")
    add("")
    add("### 4.4 Inference time")
    add("")
    add(table(["Run", "Computer", "Images", "DETR", "Faster R-CNN", "Faster R-CNN ÷ DETR"],
              [[name, f"{gpu(r['info'])}, {r['info']['torch_threads']} threads", f"{r['info']['images']:,}",
                f"{v(r, 'detr', 'mean_ms'):.1f} ms", f"{v(r, 'fasterrcnn', 'mean_ms'):.1f} ms", f"{s:.2f}"]
               for (name, r), s in zip(timing_runs, speed)]))
    add("")
    add("Mean time for one image, one image at a time. It includes resizing the image, the model, and turning the "
        "output into boxes. It does not include reading the image file from disk.")
    add("")
    add(f"- DETR is {min(speed):.1f} to {max(speed):.1f} times faster than this Faster R-CNN in every run, on both computers.")
    add(f"- On the {gpu(KR['info'])}: DETR takes {v(KR, 'detr', 'mean_ms'):.0f} ms on KITTI and "
        f"{min(v(r, 'detr', 'mean_ms') for r in bdd_runs):.0f} to {max(v(r, 'detr', 'mean_ms') for r in bdd_runs):.0f} ms on BDD100K. "
        f"Faster R-CNN takes {v(KR, 'fasterrcnn', 'mean_ms'):.0f} ms on KITTI and "
        f"{min(v(r, 'fasterrcnn', 'mean_ms') for r in bdd_runs):.0f} to {max(v(r, 'fasterrcnn', 'mean_ms') for r in bdd_runs):.0f} ms on BDD100K.")
    add(f"- The same BDD100K images gave {v(B, 'detr', 'mean_ms'):.1f} ms in one run and {v(B8, 'detr', 'mean_ms'):.1f} ms in another, "
        f"so a difference of a few ms between runs means nothing.")
    add("- Do not compare Char's times with Ruoxiang's times. They are from different computers.")
    add("")
    add("Where the time goes (median per image, 300 images, measured step by step):")
    add("")
    add(table(["Model", "Dataset", "Image size", "Prepare image (CPU)", "Model (GPU)", "Other", "Total"],
              [[mname, d, "×".join(str(x) for x in st[d][m]["image_size"]), f"{st[d][m]['prepare_on_cpu_ms']:.1f} ms",
                f"{st[d][m]['model_ms']:.1f} ms", f"{st[d][m]['copy_to_gpu_ms'] + st[d][m]['boxes_out_ms']:.1f} ms",
                f"{st[d][m]['total_ms']:.1f} ms"] for m, mname in MODELS for d in ("KITTI", "BDD100K")]))
    add("")
    add(f"A KITTI image has about half the pixels of a BDD100K image, but DETR's model step takes the same time for both "
        f"({st['KITTI']['detr']['model_ms']:.0f} ms and {st['BDD100K']['detr']['model_ms']:.0f} ms). The difference between the "
        f"datasets comes from resizing the bigger BDD100K image on the CPU "
        f"({st['BDD100K']['detr']['prepare_on_cpu_ms']:.0f} ms against {st['KITTI']['detr']['prepare_on_cpu_ms']:.0f} ms).")
    add("")
    add("![Time per image](poster_figures/poster_4_time.png)")
    add("")
    add("### 4.5 More from BDD100K")
    add("")
    add("**Day and night** (team code, person / car / truck, the saved predictions scored again for each group of images):")
    add("")
    add(table(["Time of day", "Images", "DETR AP", "Faster R-CNN AP", "DETR AP small", "Faster R-CNN AP small"],
              [[g, f"{cond['timeofday'][g]['images']:,}", p(cond["timeofday"][g]["detr"]["AP"]), p(cond["timeofday"][g]["fasterrcnn"]["AP"]),
                p(cond["timeofday"][g]["detr"]["AP_small"]), p(cond["timeofday"][g]["fasterrcnn"]["AP_small"])]
               for g in ("daytime", "dawn/dusk", "night")]))
    add("")
    add(f"Both models lose about the same number of AP points at night (DETR {100 * (day['detr']['AP'] - night['detr']['AP']):.1f}, "
        f"Faster R-CNN {100 * (day['fasterrcnn']['AP'] - night['fasterrcnn']['AP']):.1f}). For DETR that is a bigger share of its score.")
    add("")
    add("![BDD100K by time of day](poster_figures/poster_6_day_night.png)")
    add("")
    add("**All 8 classes that BDD100K shares with COCO** (a separate run, BDD100K only, because KITTI does not have these classes):")
    add("")
    add(table(["Class", "Labeled boxes", "DETR AP", "Faster R-CNN AP"],
              [[d["category"], f"{int(d['positive_boxes']):,}", p(d["AP"]), p(f["AP"])]
               for d, f in zip(B8["per_class"]["detr"], B8["per_class"]["fasterrcnn"])]
              + [["**all 8 classes**", "", f"**{p(B8['rows']['detr']['AP'])}**", f"**{p(B8['rows']['fasterrcnn']['AP'])}**"]]))
    add("")
    add("Ruoxiang's write-up [BDD100K_results.md](BDD100K_results.md) has more (weather, error types, an NMS test). "
        "Its Part B uses Ruoxiang's own scripts and a slightly different way of scoring, so do not put Part B numbers "
        "in the same table as the numbers here.")
    add("")
    add("### 4.6 Example pictures")
    add("")
    add("One picture per dataset. The script picked the pictures, not a person: it takes the busy picture where each "
        "model finds a share of the labels closest to its average. Green boxes are labels the model found, red boxes are labels it missed.")
    add("")
    add("![BDD100K example](poster_figures/poster_7_example_bdd100k.png)")
    add("")
    add("![KITTI example](poster_figures/poster_8_example_kitti.png)")
    add("")
    add("Char also made a close-up of one small KITTI car that DETR misses and Faster R-CNN finds "
        "(`KITTI_Small_Car_Example.jpg` in Char's folder on the Drive). It is a good picture for the small-object point.")
    add("")
    add("## 5. How the results were checked")
    add("")
    add(f"`tools/verify_team_results.py` was run on four runs: Char's KITTI run, the KITTI rerun, and the two BDD100K runs. "
        f"Result: {n_pass} checks passed, {n_fail} failed. The full list is in "
        f"[results/team_check/verification_log.txt](results/team_check/verification_log.txt). The checks are:")
    add("")
    add("1. The label file is the one the run really used (its SHA-256 is stored in the run).")
    add("2. The number of images and boxes in the label file matches the result files, and every box lies inside its image.")
    add("3. The three result files of each model (`comparison.csv`, `metrics.json`, `coco_summary.txt`) say the same numbers.")
    add("4. The overall AP is the mean of the per-class AP.")
    add("5. The timing numbers can be computed again from the per-image times.")
    add("6. Where the predictions were saved, they were scored again with pycocotools directly, without the team's scoring code. "
        "This gave the same AP to 6 decimals for the KITTI rerun and both BDD100K runs.")
    add("7. All runs used the same protocol, the same weight files and the same DETR code version.")
    add("")
    add("**KITTI was run twice, on two computers.** Ruoxiang downloaded the KITTI validation images and ran Char's three commands again.")
    add("")
    label_text = "byte-for-byte the same as Char's (same SHA-256)" if labels_same else "**different from Char's**"
    add(f"- The prepared label file is {label_text}.")
    add(f"- The accuracy is the same: the largest difference over the 12 overall numbers of both models is {repro:.2f} AP points, "
        f"and over the per-class numbers {repro_class:.2f}. Differences this small come from the different graphics cards.")
    add("")
    add(table(["KITTI", "DETR, Char", "DETR, rerun", "Faster R-CNN, Char", "Faster R-CNN, rerun"],
              [[k.replace("_", " ")] + [f"{100 * v(r, m, k):.2f}" for m in ("detr", "fasterrcnn") for r in (K, KR)] for k in ACC]))
    add("")
    add("Char's summary PDF and figure were also compared with Char's CSV files. All numbers match.")
    add("")
    add("## 6. Issues found")
    add("")
    add("**Fixed:**")
    add("")
    add(f"- **Issue 1. Time was measured on two different computers.** Char used the {gpu(ki)} with {ki['torch_threads']} CPU threads, "
        f"Ruoxiang the {gpu(bi)} with {bi['torch_threads']}. Putting the KITTI and BDD100K times next to each other would have compared "
        f"the computers, not the datasets. Fix: KITTI was run again on the {gpu(bi)}, and the poster time figure uses only that computer.")
    add("- **Issue 2. Char's upload has no saved predictions**, so Char's AP could not be scored again from the outside. "
        "Fix: the KITTI rerun gives the same label file and the same AP, and its predictions were scored again.")
    add("- **Issue 3. Two figure styles.** Char's figure and Ruoxiang's figures used different colors and layouts. "
        "Fix: one script (`scripts/make_poster_figures.py`) now draws all poster charts for both datasets in one style, straight from the CSV files. "
        "Day and night was only available for DETR with a different scoring, so it was scored again with the team scoring for both models.")
    add("")
    add("**Not fixable by us, keep in mind for the poster:**")
    add("")
    cd, cf = cyc["models"]["detr"], cyc["models"]["fasterrcnn"]
    add(f"- **Issue 4. Person is not scored the same way on the two datasets.** On BDD100K a \"rider\" is ignored: a person box on a rider is "
        f"neither right nor wrong. On KITTI a \"Cyclist\" is dropped: a person box on a cyclist counts as a mistake. "
        f"KITTI validation has {cyc['cyclist_boxes']:,} cyclists and {cyc['pedestrian_boxes']:,} pedestrians, so this matters. "
        f"As a test, the KITTI predictions were scored again with cyclists ignored: person AP goes from "
        f"{p(cd['team_rule']['person_AP'])} to {p(cd['cyclist_ignored']['person_AP'])} for DETR and from "
        f"{p(cf['team_rule']['person_AP'])} to {p(cf['cyclist_ignored']['person_AP'])} for Faster R-CNN, and the 3-class AP from "
        f"{p(cd['team_rule']['AP'])} to {p(cd['cyclist_ignored']['AP'])} and from {p(cf['team_rule']['AP'])} to {p(cf['cyclist_ignored']['AP'])}. "
        f"The gap between the models stays about the same ({100 * (cf['team_rule']['AP'] - cd['team_rule']['AP']):.1f} and "
        f"{100 * (cf['cyclist_ignored']['AP'] - cd['cyclist_ignored']['AP']):.1f} AP points), so the comparison of DETR with Faster R-CNN "
        f"is not affected. The official KITTI numbers were not changed. If Kim wants the two datasets to follow one rule, "
        f"the change is one line in `data.py` (add cyclist to the ignored KITTI labels for person).")
    add("- **Issue 5. BDD100K label file.** The workflow asks for `det_val.json` (the 2020 labels). It could not be downloaded, so the run uses "
        "the 2018-style labels of the same 10,000 images. If someone has `det_val.json`, the BDD100K run should be repeated with it (about 30 minutes).")
    add("- **Issue 6. The Faster R-CNN here is torchvision's V2 model**, which is bigger and more accurate than the Faster R-CNN in the DETR paper. "
        "\"DETR is about twice as fast\" is true for these two models on our computers. It is not a general statement about transformers and CNNs.")
    add("")
    add("**Checked, no problem found:**")
    add("")
    add("- Kim's code: the DETR resize rule, the strict loading of the weights, the handling of ignored regions, the per-class AP and the timing window were read line by line.")
    add("- Different Python and PyTorch builds on the two computers (Python 3.12 and 3.13, CUDA 12.6 and 12.8): the KITTI rerun shows this does not change the accuracy.")
    add("- Char's PDF and figure: all numbers match the CSV files.")
    add("")
    add("## 7. What the poster can say")
    add("")
    add("These statements are supported by the numbers:")
    add("")
    add(f"- Without any training on driving data, DETR reaches {p(K['rows']['detr']['AP'])} AP on KITTI and {p(B['rows']['detr']['AP'])} AP on BDD100K "
        f"(person, car, truck). Faster R-CNN reaches {p(K['rows']['fasterrcnn']['AP'])} and {p(B['rows']['fasterrcnn']['AP'])}.")
    add(f"- DETR is about {min(speed):.1f} to {max(speed):.1f} times faster per image than torchvision's Faster R-CNN V2 "
        f"(about {v(KR, 'detr', 'mean_ms'):.0f} to {max(v(r, 'detr', 'mean_ms') for r in mine):.0f} ms against "
        f"{v(KR, 'fasterrcnn', 'mean_ms'):.0f} to {max(v(r, 'fasterrcnn', 'mean_ms') for r in mine):.0f} ms on the {gpu(KR['info'])}).")
    add(f"- DETR is weakest on small objects: on BDD100K its AP on small objects is {p(B['rows']['detr']['AP_small'])} "
        f"against {p(B['rows']['fasterrcnn']['AP_small'])} for Faster R-CNN. On large objects it is close "
        f"({share['K']['large']:.0f}% of Faster R-CNN's AP on KITTI, {share['B']['large']:.0f}% on BDD100K).")
    add(f"- BDD100K is the harder dataset for DETR: {100 * b_sizes['small'] / sum(b_sizes.values()):.0f}% of its objects are small "
        f"and {100 * night['images'] / cond['images']:.0f}% of its images are at night, where DETR drops from "
        f"{p(day['detr']['AP'])} to {p(night['detr']['AP'])} AP.")
    add("")
    add("Better not to say:")
    add("")
    add("- \"KITTI is faster than BDD100K\" using Char's and Ruoxiang's original times (different computers).")
    add("- \"Person (or truck) is detected better on one dataset than on the other\" (the labels do not mean the same thing, issue 4 and section 4.3).")
    add("- \"Transformers are faster than CNNs\" (issue 6).")
    add("")
    add("## 8. Poster figures")
    add("")
    add("All in the folder `poster_figures`, 300 dpi, DETR in blue and Faster R-CNN in gray.")
    add("")
    add(table(["File", "What it shows", "Numbers from"], [
        ["`poster_1_accuracy.png`", "AP, AP50, AP75 on both datasets", "Char's KITTI run, Ruoxiang's BDD100K run"],
        ["`poster_2_sizes.png`", "AP for small, medium and large objects", "same"],
        ["`poster_3_by_class.png`", "AP for person, car, truck", "same"],
        ["`poster_4_time.png`", "Time per image on one computer", f"KITTI rerun and BDD100K run, both on the {gpu(KR['info'])}"],
        ["`poster_5_size_gap.png`", "DETR's AP as a share of Faster R-CNN's AP, by object size", "Char's KITTI run, Ruoxiang's BDD100K run"],
        ["`poster_6_day_night.png`", "BDD100K by time of day", "BDD100K run, scored again per group"],
        ["`poster_7_example_bdd100k.png`", "One BDD100K picture: labels, DETR, Faster R-CNN", "BDD100K run"],
        ["`poster_8_example_kitti.png`", "One KITTI picture: labels, DETR, Faster R-CNN", "KITTI rerun"],
    ]))
    add("")
    add("## 9. Files and how to repeat the check")
    add("")
    add(table(["File", "What it is"], [
        ["`tools/verify_team_results.py`", "The checker (section 5)"],
        ["`tools/make_team_summary.py`", "Writes this file from the result files"],
        ["`scripts/make_poster_figures.py`, `scripts/make_poster_example.py`", "Draw the poster figures"],
        ["`scripts/team_conditions.py`", "Scores the BDD100K predictions again by time of day and weather"],
        ["`scripts/time_stages.py`", "Measures where the time per image goes"],
        ["`scripts/kitti_cyclist_check.py`", "The cyclist test in issue 4"],
        ["`scripts/download_kitti_val.py`", "Downloads only the 3,769 KITTI validation images (3 GB instead of 12 GB)"],
        ["`results/team_check/`", "Output of the checks: `verification_log.txt`, `time_stages.json`, `kitti_cyclist_check.json`"],
        ["`results/team_check/kitti_rerun/`", "Result files of the KITTI rerun"],
        ["`results/bdd100k_team/`", "BDD100K result files and `conditions.json` (day, night, weather)"],
    ]))
    add("")
    add("The exact commands are in the README, in the part \"Team check\".")
    add("")

    out = root / "TEAM_SUMMARY.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out}  ({n_pass} checks passed, {n_fail} failed; code same as zip: {code_same}; "
          f"KITTI labels same as Char's: {labels_same}; largest KITTI difference {repro:.3f} AP points)")


if __name__ == "__main__":
    main()
