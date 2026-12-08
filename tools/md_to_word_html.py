"""Turn the results write-up (Markdown) into one HTML file that Word can open.

Usage:
    python md_to_word_html.py <write-up.md> <output.html>

It only handles what the write-up uses: headings, paragraphs, bullet and numbered lists,
tables, pictures, **bold**, `code`, links and "---" lines. Pictures are pointed to by
their full path so Word can find them. Links to files become plain text, because a link
to a file on this computer would not work for anyone else.

make_word_copy.ps1 runs this and then lets Word save the result as .docx and .pdf.
"""
import html
import re
import struct
import sys
from pathlib import Path
from urllib.parse import unquote

PAGE_WIDTH_IN = 6.3          # widest a picture may be on a Letter page with 1 inch margins
FIGURE_SCALE = 0.66          # figures are saved at 200 px per inch; show them a bit smaller

CSS = """
body { font-family: Arial, sans-serif; font-size: 11pt; color: #191919; }
h1 { font-family: Arial, sans-serif; font-size: 18pt; margin-top: 18pt; margin-bottom: 6pt; }
h2 { font-family: Arial, sans-serif; font-size: 14pt; margin-top: 14pt; margin-bottom: 4pt; }
h3 { font-family: Arial, sans-serif; font-size: 12pt; margin-top: 10pt; margin-bottom: 3pt; }
p { margin-top: 0; margin-bottom: 6pt; }
li { margin-bottom: 3pt; }
table { border-collapse: collapse; margin-bottom: 8pt; }
td, th { border: 1px solid #999999; padding: 2pt 5pt; font-family: Arial, sans-serif;
         font-size: 9.5pt; vertical-align: top; text-align: left; }
th { background: #eeeeee; }
span.code { font-family: Consolas, monospace; font-size: 9.5pt; }
p.rule { border-bottom: 1px solid #999999; font-size: 4pt; margin-top: 10pt; margin-bottom: 10pt; }
p.gap { font-size: 5pt; margin-top: 0; margin-bottom: 0; }
"""


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def link(match):
    text, target = match.group(1), unquote(match.group(2))
    if target.startswith("http"):
        return f'<a href="{target}">{text}</a>'
    path = f'<span class="code">{html.escape(target)}</span>'
    if text == target or text == target.rsplit("/", 1)[-1]:
        return path
    return f"{text} ({path})"


def inline(text):
    out = []
    for part in re.split(r"(`[^`]+`)", text):
        if len(part) > 2 and part.startswith("`") and part.endswith("`"):
            out.append(f'<span class="code">{html.escape(part[1:-1])}</span>')
        else:
            s = html.escape(part, quote=False)
            s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
            s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)
            out.append(s)
    return "".join(out)


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


SPACER = '<p class="gap">&nbsp;</p>'     # a little room around tables


def table(lines):
    header, rows = cells(lines[0]), [cells(l) for l in lines[2:]]
    out = ['<table border="1" cellspacing="0" cellpadding="4">']
    has_header = any(header)
    if has_header:
        # an empty cell gets a space, or Word treats it as part of the list above
        out.append("<tr>" + "".join(f"<th>{inline(c) or '&nbsp;'}</th>" for c in header) + "</tr>")
    for row in rows:
        tds = []
        for i, c in enumerate(row):
            text = inline(c) or "&nbsp;"
            if not has_header and i == 0:      # two-column "name | value" table
                text = f"<b>{text}</b>"
            tds.append(f"<td>{text}</td>")
        out.append("<tr>" + "".join(tds) + "</tr>")
    out.append("</table>")
    out.append(SPACER)
    return "\n".join(out)


def picture(base, alt, target):
    path = (base / unquote(target)).resolve()
    w, h = png_size(path)
    width_in = min(PAGE_WIDTH_IN, w / 200 * FIGURE_SCALE)
    width_px = round(width_in * 96)
    height_px = round(width_px * h / w)
    return (f'<p><img src="{path.as_uri()}" alt="{html.escape(alt)}" '
            f'width="{width_px}" height="{height_px}"></p>')


def convert(md_path):
    base = md_path.parent
    lines = md_path.read_text(encoding="utf-8").splitlines()
    out, para, items, kind = [], [], [], None

    def flush():
        nonlocal para, items, kind
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para = []
        if items:
            out.append(f"<{kind}>" + "".join(f"<li>{inline(i)}</li>" for i in items) + f"</{kind}>")
            items, kind = [], None

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped == "---":
            flush()
            out.append('<p class="rule">&nbsp;</p>')
        elif m := re.match(r"(#{1,3}) (.+)", stripped):
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
        elif m := re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped):
            flush()
            out.append(picture(base, m.group(1), m.group(2)))
        elif stripped.startswith("|"):
            after_list = bool(items)
            flush()
            if after_list:
                out.append(SPACER)
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
            continue
        elif m := re.match(r"(-|\d+\.) (.+)", stripped):
            new_kind = "ul" if m.group(1) == "-" else "ol"
            if para or (items and kind != new_kind):
                flush()
            kind = new_kind
            items.append(m.group(2))
        else:
            if items:
                flush()
            para.append(stripped)
        i += 1
    flush()

    title = next((l[2:] for l in lines if l.startswith("# ")), md_path.stem)
    return ("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{CSS}</style></head>\n<body>\n"
            + "\n".join(out) + "\n</body></html>\n")


def main():
    md_path, out_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out_path.write_text(convert(md_path), encoding="utf-8-sig")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
