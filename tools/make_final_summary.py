"""Write FINAL_SUMMARY.md for the "final upload" folder.

Usage:
    python make_final_summary.py <final_project_dir> <final_upload_dir>

The final upload folder has four parts:
    poster/             the team poster
    paper/              the final report (PDF, LaTeX source, source zip)
    ruoxiang_bdd100k/   Ruoxiang's part (a copy of the folder "Final project - Ruoxiang")
    char_kitti/         Char's KITTI files

The result tables and the text around them are not typed again. They are cut out of
TEAM_SUMMARY.md (written from the result files by make_team_summary.py) and BDD100K_results.md,
and only the links and the section numbers are changed to fit the new folder. The connecting
text is written here. At the end every link in the new file is checked.
"""
import re
import sys
from pathlib import Path

MINE = "ruoxiang_bdd100k"
CHAR = "char_kitti"
REPO = "https://github.com/Zhaor3/detr-driving-zero-shot"


def read(path):
    return path.read_text(encoding="utf-8").splitlines()


def cut(lines, heading):
    """The lines under `heading` up to the next heading of the same or a higher level."""
    start = lines.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    out = []
    for line in lines[start + 1:]:
        if line.startswith("#") and len(line) - len(line.lstrip("#")) <= level:
            break
        out.append(line)
    while out and out[0].strip() == "":
        out.pop(0)
    while out and out[-1].strip() in ("", "---"):
        out.pop()
    return out


def deeper(lines, n):
    """Make every heading n levels deeper."""
    return [("#" * n + line) if line.startswith("#") else line for line in lines]


def swap(lines, pairs):
    """Replace text. Stops if a text that should be replaced is not there (so nothing is missed)."""
    text = "\n".join(lines)
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f"text to replace was not found: {old!r}")
        text = text.replace(old, new)
    return text.split("\n")


def relink(lines):
    """Links that pointed into Ruoxiang's folder now need the folder name in front."""
    pattern = re.compile(r"\]\((poster_figures/|results/|BDD100K_results\.md|README\.md|TEAM_SUMMARY\.md)")
    return [pattern.sub(lambda m: f"]({MINE}/{m.group(1)}", line) for line in lines]


def main():
    project, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    team = read(project / "TEAM_SUMMARY.md")
    bdd = read(project / "BDD100K_results.md")

    doc = []
    add = doc.extend

    # ------------------------------------------------------------------ top
    add("""# ROB 535 final project: final summary

**Zero-shot evaluation of DETR on KITTI and BDD100K.** Team: Chichung (Kim) Yiu, Zhaorui (Char) Zhang, Ruoxiang Zhao. Written on December 4, 2026. Updated on December 8, 2026, when the report was added (sections 1, 10 and 11), and on December 11, 2026, when the report was moved to the `ieeeconf` template (section 1).

This file puts everything in one place: what is in this folder, the main result, all result tables, how the results were checked (the reviews), the poster, the report, and what is still open.

The tables are copied by a script from Ruoxiang's two write-ups (`TEAM_SUMMARY.md` and `BDD100K_results.md`). Those were written from the result files, so no number in the tables was typed by hand.

Sections:

1. What is in this folder
2. The project in short
3. Main result
4. All results with the team code (KITTI and BDD100K)
5. More BDD100K results (DETR only)
6. Reviews: how everything was checked
7. The poster
8. What it means for self-driving
9. Things to keep in mind
10. Still open
11. Where to find things

## 1. What is in this folder

| Folder / file | What it is | From |
|---|---|---|
| `FINAL_SUMMARY.md` | This file | Ruoxiang |
| [poster/](poster) | The team poster: [ROB535_DETR_poster.pdf](poster/ROB535_DETR_poster.pdf) for Canvas and printing, [ROB535_DETR_poster.pptx](poster/ROB535_DETR_poster.pptx) (the same poster, can be edited in PowerPoint), a preview picture, and the two scripts and the pictures it is built from | Ruoxiang |
| [paper/](paper) | The final report: [ROB535_DETR_report.pdf](paper/ROB535_DETR_report.pdf) (4 pages of text plus references, IEEE conference template), its LaTeX source ([main.tex](paper/main.tex), `ieeeconf.cls`, `references.bib`, `figures/`, `generated/`), the same source as one zip for Canvas ([ROB535_DETR_report_source.zip](paper/ROB535_DETR_report_source.zip)), and the two scripts it is built with | Ruoxiang |
| [ruoxiang_bdd100k/](ruoxiang_bdd100k) | Ruoxiang's part: the BDD100K runs and write-up, the check of the whole team's results, single figures, all scripts and result files. [START_HERE.txt](ruoxiang_bdd100k/START_HERE.txt) explains that folder | Ruoxiang |
| [char_kitti/](char_kitti) | Char's KITTI part, the new version: result files, summary PDF, figure, example picture | Char |

- **Which version of Char's files.** They are the files in `Char-20261204T220444Z-1-001.zip`, downloaded from the team Drive on December 4, 2026 at 5:04 pm. The files inside are dated December 3. They are byte-for-byte the files that the checks in section 6 were run on, and nothing in them was changed. If Char uploads something newer, this folder needs to be replaced and the check run again.
- **The report.** Every number in it is read from the result files by `paper/make_paper_assets.py`, like on the poster. It uses the IEEE conference template that the syllabus names: the `ieeeconf` class from https://ras.papercept.net/conferences/support/tex.php. The class file `ieeeconf.cls` is in the `paper` folder and in the source zip. Until December 11, 2026, the report used the newer `IEEEtran` class; it was moved to `ieeeconf` on that day, and Ruoxiang asked to be first in the author list. The text and the numbers did not change. The text ends on page 4 and the references are on page 5. It was built with pdfLaTeX (MiKTeX), and the source zip was compiled on its own as a test. It was not tried on Overleaf.
- **Kim's code is not in this folder.** It is `Final-project-Kim.zip` on the team Drive. The copy that was run is identical to it. It is also in the GitHub repository that the report links to (section 10).
- **Also not in this folder:** the images (KITTI 3 GB, BDD100K 554 MB), the model weight files, the Python environments and the full prediction files (530 MB). They are on Ruoxiang's computer, and the README in Ruoxiang's folder says how to get them again.
- **Paths in this file.** A path written like `tools/...`, `scripts/...` or `results/...` is inside `ruoxiang_bdd100k/`.

## 2. The project in short

**Question.** How well does the original DETR, trained on COCO only, detect objects in driving scenes, compared with a standard CNN detector? This is project option 2 of the course: run an existing algorithm on at least two datasets that are not in its paper, and discuss its strengths and limitations.

**What we measure** (from our proposal): detection accuracy, inference time, and accuracy across object sizes.

**How:**

- Two driving datasets: KITTI (3,769 validation images, Char) and BDD100K (10,000 validation images, Ruoxiang).
- Two models: the original DETR with ResNet-50, and torchvision's Faster R-CNN ResNet-50-FPN V2 as the baseline.
- Zero-shot: both models use their public COCO weights. Nothing is trained on driving data.
- Classes: person, car and truck, the classes that COCO, KITTI and BDD100K all label.
- Accuracy: COCO-style AP with pycocotools. Small objects are under 32×32 pixels, large objects over 96×96 pixels.
- Time: one image at a time, from resizing the image to the final boxes, after 5 warm-up images.
- One code base (Kim's `run.py`) and the same settings for both datasets.

**Who did what:**
""".split("\n"))
    add(cut(team, "## 2. Who did what"))

    # ------------------------------------------------------------------ main result
    add(["", "## 3. Main result", ""])
    add(swap(cut(team, "## 1. Short version"), [("(section 6)", "(section 6.3)")]))

    # ------------------------------------------------------------------ all team-code results
    add(["", "## 4. All results with the team code (KITTI and BDD100K)", ""])
    results = swap(relink(cut(team, "## 4. Results")), [
        ("(issue 4 in section 6)", "(issue 4 in section 6.3)"),
        (f"Ruoxiang's write-up [BDD100K_results.md]({MINE}/BDD100K_results.md) has more (weather, error types, an NMS test). "
         "Its Part B uses Ruoxiang's own scripts and a slightly different way of scoring, so do not put Part B numbers "
         "in the same table as the numbers here.",
         "Section 5 has more from BDD100K (weather, error types, an NMS test). It uses Ruoxiang's own scripts and a "
         "slightly different way of scoring, so do not put section 5 numbers in the same table as the numbers here."),
        ("(`KITTI_Small_Car_Example.jpg` in Char's folder on the Drive). It is a good picture for the small-object point.",
         f"(below, from `{CHAR}/`). It is a good picture for the small-object point.\n\n"
         f"![Char's close-up of a small KITTI car]({CHAR}/KITTI_Small_Car_Example.jpg)"),
    ])
    add(results)

    # ------------------------------------------------------------------ extra BDD100K analysis
    add(["", "## 5. More BDD100K results (Ruoxiang's own scripts, DETR only)", ""])
    part_b = deeper(relink(cut(bdd, "# Part B. Extra analysis with separate scripts (DETR only)")), 1)
    part_b = swap(part_b, [
        ("It is scored a little differently from Part A:", "It is scored a little differently from section 4:"),
        ("(in Part A they are an ignored region)", "(in section 4 they are an ignored region)"),
        ("(Part A also counts resizing the image)", "(section 4 also counts resizing the image)"),
        ("Do not put Part A and Part B numbers in the same table.",
         "Do not put numbers from section 4 and section 5 in the same table."),
        ("### B0. What was run", "### 5.1 What was run"),
        ("### B1. Detection accuracy", "### 5.2 Detection accuracy"),
        ("### B2. Performance across object sizes", "### 5.3 Performance across object sizes"),
        ("### B3. Inference time (model alone)", "### 5.4 Inference time (model alone)"),
        ("### B4. Driving conditions", "### 5.5 Driving conditions"),
        ("### B5. What goes wrong", "### 5.6 What goes wrong"),
        ("With image loading and resizing it is not (see A3).", "With image loading and resizing it is not (see section 4.4)."),
        ("They are in the team summary, section 4.5.", "They are in section 4.5."),
    ])
    add(part_b)

    # ------------------------------------------------------------------ reviews
    add("""
## 6. Reviews: how everything was checked

Four things were reviewed: whether the three of us used the same method, whether the result files are correct, Char's files, and the poster.

### 6.1 Did we all use the same method?
""".split("\n"))
    add(swap(cut(team, "## 3. Are we working on the same thing?"), [("(see section 5)", "(see section 6.2)")]))

    add(["", "### 6.2 Checks of the result files", ""])
    add(relink(cut(team, "## 5. How the results were checked")))

    add(["", "### 6.3 Issues found", ""])
    add(cut(team, "## 6. Issues found"))

    add(f"""
### 6.4 Review of Char's files

All files in [{CHAR}/]({CHAR}) were looked at. Nothing wrong was found in them.

| File | What it is | What the review found |
|---|---|---|
| `comparison.csv`, `run.json`, `detr/`, `fasterrcnn/` | The KITTI result files of both models (accuracy, per class, time per image) | Part of the automatic checks in section 6.2: the files agree with each other, the overall AP is the mean of the per-class AP, the time numbers can be computed again from `timing.csv` |
| `kitti_val.json` | The label file the run was scored against | Byte-for-byte the same as the label file of the rerun on Ruoxiang's computer |
| `val.txt` | The list of the 3,769 validation images | Used for the rerun |
| `KITTI_Evaluation_Summary.pdf` (also in `pdf/`) | Char's summary of the KITTI run | All numbers match the CSV files |
| `KITTI_AP_and_Latency.png` | Char's figure | Numbers match the CSV files. The time in it is from Char's laptop (RTX 4070 Laptop GPU), so do not put it next to the BDD100K time (issue 1) |
| `KITTI_Small_Car_Example.jpg` | Close-up of a small car that DETR misses and Faster R-CNN finds | Shown in section 4.6 |
| `Reproduce.txt` | The commands Char ran | The rerun followed these commands on a second computer and got the same accuracy |
| `KITTI_Team_Results.zip` | A zip of the same files | Every file inside is identical to the loose files |

- Not in Char's files: the saved predictions (`predictions.json`). That is why Char's accuracy was confirmed by running KITTI again (issue 2) and not by scoring Char's own output again.
- The poster and the tables here use Char's accuracy numbers, and the time from the rerun on the RTX 5070 Ti.

### 6.5 Review of the poster

- **Numbers.** Every number on the poster is read from the result files by `poster/make_poster_content.py`. None was typed by hand. They are the same numbers as in sections 3 and 4.
- **Layout.** The PDF is one page, 48 × 36 inches. It was turned into a picture and checked close up for text that is cut off or overlaps. The build script reports how full each column is and gave no warning.
- **Colors.** The two chart colors were checked with a palette checker: they can be told apart with color-blind vision. Every bar also has its number on it.
- **Example pictures.** A script picked them (the busy picture where each model finds a share of the labels closest to its average), not a person.
- **Two sentences on the poster are our reading, not a measurement.** "The missed objects are small and far away, or hidden behind other cars" describes the two example pictures. "Likely reason: DETR predicts from one coarse feature map" is the usual explanation (DETR has no feature pyramid). We did not test it.
- **Wording.** The poster follows section 7: it says the speed result is for these two models, and it does not compare person or truck between the two datasets.

### 6.6 What was not reviewed

- Kim and Char have not read the poster, the report and this summary yet. Please check your names and your parts.
- The two COCO numbers used for comparison (42.0 and 46.7 AP) are the published ones. We did not measure them.
- The poster was not printed, and its size was not checked against the size guideline on Canvas (section 10).
- Char's own predictions could not be scored again, because they were not uploaded (issue 2).

## 7. The poster

![The poster](poster/ROB535_DETR_poster_preview.png)

- **Files:** [ROB535_DETR_poster.pdf](poster/ROB535_DETR_poster.pdf) and [ROB535_DETR_poster.pptx](poster/ROB535_DETR_poster.pptx), 48 × 36 inches, landscape.
- **Title:** Zero-Shot Evaluation of DETR on KITTI and BDD100K.
- **Style:** the course's own poster templates (University of Michigan blue and maize, three columns, Arial). The two U-M logos come from those templates.
- **Sections:** Motivation, Approach, Datasets, Detection accuracy, Accuracy by object size, Inference time, Day and night, Examples, Strengths and limitations, Conclusion and next steps, References.
- **To change it:** small text changes are easiest in PowerPoint (then File > Export > PDF). To build it again from the result files, see the part "Poster" in [README.md]({MINE}/README.md). Building again overwrites changes made by hand.

What the poster says, and what it leaves out on purpose:
""".split("\n"))
    add(swap(cut(team, "## 7. What the poster can say"), [
        ("(the labels do not mean the same thing, issue 4 and section 4.3)",
         "(the labels do not mean the same thing, issue 4 in section 6.3 and section 4.3)"),
    ]))

    # ------------------------------------------------------------------ meaning and limits
    add(["", "## 8. What it means for self-driving", ""])
    add(swap(cut(bdd, "# What it means for self-driving"), [
        ("(86.5% of large objects in Part B)", "(86.5% of large objects in section 5)"),
    ]))

    add(["", "## 9. Things to keep in mind", ""])
    add(swap(cut(bdd, "# Things to keep in mind"), [
        ("not the Detection 2020 file the team workflow names (see A0).",
         "not the Detection 2020 file the team workflow names (issue 5 in section 6.3)."),
        ("So the 41% in B5 is a lower bound", "So the 41% in section 5.6 is a lower bound"),
        ("(team summary, issue 4)", "(issue 4 in section 6.3)"),
    ]))

    # ------------------------------------------------------------------ open points and file guide
    add(f"""
## 10. Still open

This list was updated on December 8, 2026.

- **The report is written but not submitted.** It is [paper/ROB535_DETR_report.pdf](paper/ROB535_DETR_report.pdf). It is due Friday, December 11, on Canvas. One team member submits the PDF together with the LaTeX source, [paper/ROB535_DETR_report_source.zip](paper/ROB535_DETR_report_source.zip). The course only grades reports that come with their `.tex` source.
- **Kim and Char:** read the report, the poster and this file, and check your names and your parts. The author block of the report has the three names, the university and the course, and no e-mail addresses.
- **GitHub repository.** The report has to link to a repository from which the results can be made again. The link is {REPO}. It is public and on Ruoxiang's account. It holds Kim's code, Char's KITTI result files, Ruoxiang's scripts and the small result files, and no images, weights or large prediction files. Kim and Char: say so if something of yours should not be public.
- **Question for Kim:** should KITTI cyclists be ignored like BDD100K riders (issue 4)? It is a one-line change and a KITTI rerun. It does not change which model is better. The report describes the cyclist test and keeps the team numbers.
- **BDD100K labels:** if someone has `det_val.json`, the BDD100K run should be repeated with it (issue 5, about 30 minutes).
- **Not run:** DETR-DC5 and DETR-R101, and no training on driving data.
- **Poster (these points are from December 4 and were not updated):** the poster was not submitted then. Canvas listed it as due Friday, December 4, 11:59 pm, and the poster session was Monday, December 7. The size, 48 × 36 inches, is the size of the course template `RSS_poster_v3.pptx` and was not checked against the size guideline on Canvas.
- **Upload:** when this file was written, nothing in this folder had been uploaded to the team Drive or to Canvas. The only thing online is the GitHub repository.

## 11. Where to find things

| What | Where |
|---|---|
| The poster | [poster/ROB535_DETR_poster.pdf](poster/ROB535_DETR_poster.pdf), [poster/ROB535_DETR_poster.pptx](poster/ROB535_DETR_poster.pptx) |
| The scripts that build the poster | [poster/make_poster_content.py](poster/make_poster_content.py), [poster/build_poster.ps1](poster/build_poster.ps1) |
| The report | [paper/ROB535_DETR_report.pdf](paper/ROB535_DETR_report.pdf), source [paper/main.tex](paper/main.tex), source zip [paper/ROB535_DETR_report_source.zip](paper/ROB535_DETR_report_source.zip) |
| The scripts that build the report | [paper/make_paper_assets.py](paper/make_paper_assets.py), [paper/build_paper.ps1](paper/build_paper.ps1) |
| The public repository (code and small result files) | {REPO} |
| The team check, full text | [{MINE}/TEAM_SUMMARY.md]({MINE}/TEAM_SUMMARY.md) (also `.docx` and `.pdf`) |
| The BDD100K write-up, full text | [{MINE}/BDD100K_results.md]({MINE}/BDD100K_results.md) (also `.docx` and `.pdf`) |
| How every run, check and figure was made | [{MINE}/README.md]({MINE}/README.md) |
| The list of the 126 checks | [{MINE}/results/team_check/verification_log.txt]({MINE}/results/team_check/verification_log.txt) |
| KITTI result files, Char's run | [{CHAR}/comparison.csv]({CHAR}/comparison.csv), [{CHAR}/detr]({CHAR}/detr), [{CHAR}/fasterrcnn]({CHAR}/fasterrcnn) |
| KITTI result files, rerun on the RTX 5070 Ti | [{MINE}/results/team_check/kitti_rerun]({MINE}/results/team_check/kitti_rerun) |
| BDD100K result files, team code | [{MINE}/results/bdd100k_team/for_team]({MINE}/results/bdd100k_team/for_team) |
| BDD100K day, night and weather scores | [{MINE}/results/bdd100k_team/conditions.json]({MINE}/results/bdd100k_team/conditions.json) |
| BDD100K extra analysis (section 5) | [{MINE}/results/bdd100k]({MINE}/results/bdd100k) |
| Single figures in the earlier blue and gray style | [{MINE}/poster_figures]({MINE}/poster_figures) |
| All scripts | [{MINE}/scripts]({MINE}/scripts), [{MINE}/tools]({MINE}/tools) |

The scripts behind the checks (all inside `{MINE}/`):
""".split("\n"))
    add(swap(cut(team, "## 9. Files and how to repeat the check"), [
        ("The checker (section 5)", "The checker (section 6.2)"),
        ("Writes this file from the result files", "Writes `TEAM_SUMMARY.md` from the result files"),
        ("The cyclist test in issue 4", "The cyclist test in issue 4 (section 6.3)"),
    ]))
    add(["", f"This file is written by `tools/make_final_summary.py`. Change the text there, not here.", ""])

    out = out_dir / "FINAL_SUMMARY.md"
    out.write_text("\n".join(doc), encoding="utf-8")

    # ------------------------------------------------------------------ check the result
    text = "\n".join(doc)
    missing = [t for t in re.findall(r"\]\(([^)#]+)\)", text)
               if not t.startswith("http") and not (out_dir / t).exists()]
    leftovers = [w for w in ("Part A", "Part B", "(see A", "team summary, ") if w in text]
    n_links = text.count("](")
    print(f"wrote {out.name}: {len(text.splitlines())} lines, {n_links} links")
    print("links that do not resolve:", missing or "none")
    print("old cross-references left:", leftovers or "none")
    if missing or leftovers:
        sys.exit(1)


if __name__ == "__main__":
    main()
