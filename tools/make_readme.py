"""Write README.md, the front page of the GitHub repository.

Usage:
    python make_readme.py <final_project_dir> [--skip-images]

The text is in readme_template.md, next to this script. No result number is typed there:
    {{name}}          a number from paper/generated/numbers.tex, for example {{bddDetrAP}}
                      (make_paper_assets.py writes that file from the result files)
    {{table_main}}    one of the four tables in paper/generated/table_*.tex, as a Markdown table
    {{refCount}}      the number of entries in paper/references.bib

The images in docs/ are made here too, from files that are already in the repository:
    examples.png, failures.png, recall_by_size.png   the report figures, PDF -> PNG with
                                                     tools/pdf_to_png.ps1 (needs Windows)
    poster_preview.png                               the poster preview, made smaller

At the end every link, image and #anchor of the new README is checked.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

FIGURES = {"examples": "fig_examples", "failures": "fig_failures", "recall_by_size": "fig_recall"}
FIGURE_WIDTH = 2000      # pixels
POSTER_WIDTH = 1600      # pixels
MODELS = ("DETR", "Faster R-CNN")


# ---------------------------------------------------------------- numbers and tables
def read_numbers(path):
    found = re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", path.read_text(encoding="utf-8"))
    numbers = dict(found)
    assert len(numbers) == len(found) and numbers, path
    return numbers


def tex_rows(path):
    """The rows of a generated LaTeX table: every line that ends with a row break."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line[:-2] for line in lines if line.endswith(r"\\")]


def clean(cell):
    c = re.sub(r"\\cite\{[^}]*\}", "", cell)
    c = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", c)
    c = re.sub(r"\\textit\{([^{}]*)\}", r"\1", c)
    for tex, text in ((r"$\times$", "×"), (r"\,\%", "%"), (r"\quad", ""), ("~", " ")):
        c = c.replace(tex, text)
    c = c.strip()
    assert not re.search(r"[\\${}|]", c), f"LaTeX left in a table cell: {cell!r}"
    return c


def cells_of(row):
    return [clean(c) for c in row.split("&")]


def markdown_table(header, body, first="---"):
    assert all(len(r) == len(header) for r in body), body
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join([first] + [":---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def table_main(path):
    body, dataset = [], None
    for row in tex_rows(path):
        if row.startswith(r"\multicolumn"):
            dataset = re.search(r"\\textit\{(\w+)\}", row).group(1)
        elif row.split("&")[0].strip() in MODELS:
            body.append([dataset] + cells_of(row))
    assert [r[0] for r in body] == ["KITTI", "KITTI", "BDD100K", "BDD100K"], body
    header = ["Dataset", "Model", "AP", "AP<sub>50</sub>", "AP<sub>75</sub>", "AP<sub>S</sub>", "AP<sub>M</sub>",
              "AP<sub>L</sub>", "Time (ms)"]
    return markdown_table(header, body)


def table_classes(path):
    body = [cells_of(r) for r in tex_rows(path) if r.split("&")[0].strip() in ("person", "car", "truck")]
    assert len(body) == 3, body
    return markdown_table(["Class", "KITTI: DETR", "KITTI: Faster R-CNN", "BDD100K: DETR", "BDD100K: Faster R-CNN"], body)


def table_daynight(path):
    body = [cells_of(r) for r in tex_rows(path) if r.split("&")[0].strip() in ("daytime", "dawn/dusk", "night")]
    assert len(body) == 3, body
    header = ["Time of day", "Images", "AP: DETR", "AP: Faster R-CNN", "AP<sub>S</sub>: DETR", "AP<sub>S</sub>: Faster R-CNN"]
    return markdown_table(header, body)


def table_datasets(path):
    rows = [cells_of(r) for r in tex_rows(path)]
    assert rows[0] == ["", "KITTI", "BDD100K"] and len(rows) == 7, rows
    return markdown_table(rows[0], rows[1:])


# ---------------------------------------------------------------- images
def make_images(root):
    from PIL import Image

    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, figure in FIGURES.items():
            subprocess.run(["powershell", "-NoProfile", "-File", str(root / "tools" / "pdf_to_png.ps1"),
                            "-Pdf", str(root / "paper" / "figures" / f"{figure}.pdf"), "-OutDir", tmp,
                            "-Width", str(FIGURE_WIDTH)], check=True, stdout=subprocess.DEVNULL)
            Image.open(Path(tmp) / f"{figure}_page1.png").convert("RGB").save(docs / f"{name}.png", optimize=True)
    poster = Image.open(root / "poster" / "ROB535_DETR_poster_preview.png").convert("RGB")
    size = (POSTER_WIDTH, round(poster.height * POSTER_WIDTH / poster.width))
    poster.resize(size, Image.LANCZOS).save(docs / "poster_preview.png", optimize=True)
    for path in sorted(docs.glob("*.png")):
        print(f"  docs/{path.name}  {path.stat().st_size / 1024:,.0f} KB")


# ---------------------------------------------------------------- checks
def slug(heading):
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def check_links(root, text):
    outside_code = re.sub(r"```.*?```", "", text, flags=re.S)
    anchors = {slug(h) for h in re.findall(r"^#{1,6} (.+)$", outside_code, flags=re.M)}
    targets = re.findall(r"\]\(([^)\s]+)\)", outside_code) + re.findall(r'(?:src|href)="([^"]+)"', outside_code)
    local, bad = set(), []
    for target in targets:
        if target.startswith(("http://", "https://")):
            continue
        if target.startswith("#"):
            if target[1:] not in anchors:
                bad.append(target)
            continue
        local.add(unquote(target))
    bad += [t for t in sorted(local) if not (root / t).exists()]
    if (root / ".git").exists():        # a file that git ignores would be a broken link on GitHub
        for target in sorted(local):
            if subprocess.run(["git", "-C", str(root), "check-ignore", "-q", target]).returncode == 0:
                bad.append(f"{target} (ignored by git)")
    return len(targets), bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--skip-images", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    gen = root / "paper" / "generated"

    values = read_numbers(gen / "numbers.tex")
    values["refCount"] = str(len(re.findall(r"^@\w+\{", (root / "paper" / "references.bib").read_text(encoding="utf-8"), flags=re.M)))
    for name, make in (("table_main", table_main), ("table_classes", table_classes),
                       ("table_daynight", table_daynight), ("table_datasets", table_datasets)):
        values[name] = make(gen / f"{name}.tex")

    template = (Path(__file__).parent / "readme_template.md").read_text(encoding="utf-8")
    used = re.findall(r"\{\{(\w+)\}\}", template)
    missing = sorted(set(used) - set(values))
    if missing:
        sys.exit("not in numbers.tex or the tables: " + ", ".join(missing))
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], template)
    assert "{{" not in text and "}}" not in text
    text = "<!-- Written by tools/make_readme.py from tools/readme_template.md. Do not edit this file by hand. -->\n" + text

    if not args.skip_images:
        make_images(root)
    (root / "README.md").write_text(text, encoding="utf-8", newline="\n")
    links, bad = check_links(root, text)
    print(f"wrote README.md: {len(text.splitlines())} lines, {len(used)} numbers and tables filled in "
          f"({len(set(used))} different), {links} links and images")
    print("links that do not resolve:", ", ".join(bad) if bad else "none")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
